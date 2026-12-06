//! w4c_fused - safe Rust wrappers for the "fused" operator group.
//!
//! One file per porting task: the FFI declarations and the wrappers live here,
//! so groups never edit the same source.
//!
//! Upstream modules (DeepInfer `deepinfer/model_executor/layers/tilelang_ops/cuda`):
//!   - `sum_smaller_probs.py::sum_smaller_probs_tl(vocab_size)`
//!     -> [`sum_smaller_probs`]
//!   - `structure_output.py::apply_token_bitmask_by_step_inplace_tl(vocab_size, has_ftp)`
//!     -> [`apply_token_bitmask_by_step`]
//!   - `fused_sample.py::fused_sample_tl(vocab_size, do_sample, do_reject_sampling)`
//!     -> [`fused_sample`]
//!
//! ABI contract: `csrc/d41f_abi_w4c_fused.h` (read it first). Three conventions
//! shape this module:
//!
//!   - factory arguments (`vocab_size`, `has_ftp`, `step`, the two booleans) are
//!     runtime scalars, validated here and again in the shim before the first
//!     write;
//!   - `fused_sample`'s device RNG (`T.rng_init`/`T.rng_rand`) lives in TileLang,
//!     which is not part of this tree, so the entry consumes **pre-drawn** u64
//!     words in kernel order (see the header's RNG note);
//!   - a mask is `u8` (dtype 6) with values exactly 0 or 1.
//!
//! Every wrapper checks its slice lengths and strides before it builds a
//! descriptor, so a rejected call never reaches the shim.

#![allow(dead_code)]

#[cfg(not(ds41f_shim_stub))]
use core::ffi::c_void;

#[cfg(not(ds41f_shim_stub))]
use ds41f_sys::abi::{dtype, Tensor};

/// `fused_sample` factory bit: `do_sample`.
pub const FUSED_SAMPLE_DO_SAMPLE: u32 = 1;
/// `fused_sample` factory bit: `do_reject_sampling`.
pub const FUSED_SAMPLE_DO_REJECT_SAMPLING: u32 = 2;

#[cfg(not(ds41f_shim_stub))]
mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        #[link_name = "d41f_sum_smaller_probs"]
        pub fn d41f_sum_smaller_probs_impl(
            logprobs: *const Tensor,
            sample_results: *const Tensor,
            output: *mut Tensor,
            vocab_size: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_apply_token_bitmask_by_step"]
        pub fn d41f_apply_token_bitmask_by_step_impl(
            logits: *const Tensor,
            bitmask: *const Tensor,
            indices: *const Tensor,
            ftp: *const Tensor,
            vocab_size: i32,
            has_ftp: i32,
            step: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_fused_sample"]
        pub fn d41f_fused_sample_impl(args: *const FusedSampleArgs, stream: *mut c_void) -> i32;

        // The host oracles. Always compiled; the dispatching names above are the
        // strong CUDA definitions under DS41F_WITH_CUDA_OPS=1 and weak aliases of
        // these otherwise. Unit tests bind the oracles directly, so a `cargo test`
        // run on a GPU host never launches a kernel; the parity tests compare the
        // two sides through these two names.
        #[link_name = "d41f_sum_smaller_probs_ref"]
        pub fn d41f_sum_smaller_probs_ref(
            logprobs: *const Tensor,
            sample_results: *const Tensor,
            output: *mut Tensor,
            vocab_size: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_apply_token_bitmask_by_step_ref"]
        pub fn d41f_apply_token_bitmask_by_step_ref(
            logits: *const Tensor,
            bitmask: *const Tensor,
            indices: *const Tensor,
            ftp: *const Tensor,
            vocab_size: i32,
            has_ftp: i32,
            step: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_fused_sample_ref"]
        pub fn d41f_fused_sample_ref(args: *const FusedSampleArgs, stream: *mut c_void) -> i32;

        // nvcc-compiled probes: the CUDA build flag, the bound-variant count and
        // the variant the last call on this thread selected.
        pub fn d41f_cuda_ops_active() -> u32;
        pub fn d41f_cuda_w4c_fused_variant_count() -> i32;
        pub fn d41f_cuda_w4c_fused_last_variant() -> *const core::ffi::c_char;
    }

    // The safe wrappers below call `ffi::d41f_<op>`. In a test build that name is
    // the host oracle (so a CPU-only `cargo test` on a GPU host launches nothing);
    // everywhere else it is the dispatching entry. The parity tests call `_impl`
    // and `_ref` explicitly.
    #[cfg(test)]
    pub use d41f_apply_token_bitmask_by_step_ref as d41f_apply_token_bitmask_by_step;
    #[cfg(not(test))]
    pub use d41f_apply_token_bitmask_by_step_impl as d41f_apply_token_bitmask_by_step;
    #[cfg(test)]
    pub use d41f_fused_sample_ref as d41f_fused_sample;
    #[cfg(not(test))]
    pub use d41f_fused_sample_impl as d41f_fused_sample;
    #[cfg(test)]
    pub use d41f_sum_smaller_probs_ref as d41f_sum_smaller_probs;
    #[cfg(not(test))]
    pub use d41f_sum_smaller_probs_impl as d41f_sum_smaller_probs;

    /// `d41f_fused_sample_args` from `csrc/d41f_abi_w4c_fused.h`, field for field.
    #[repr(C)]
    pub struct FusedSampleArgs {
        pub logits: *const Tensor,
        pub temperatures: *const Tensor,
        pub top_p: *const Tensor,
        pub top_k: *const Tensor,
        pub sample_positions: *const Tensor,
        pub seq_seeds: *const Tensor,
        pub is_verify: *const Tensor,
        pub logprobs: *mut Tensor,
        pub candidate_token_ids: *mut Tensor,
        pub last_nextn_token_logprobs: *const Tensor,
        pub mtp_info_read_rows: *const Tensor,
        pub last_next_n_token_ids: *const Tensor,
        pub accept_result_verify: *mut Tensor,
        pub draft_selected_logprobs: *mut Tensor,
        pub accept_probs: *mut Tensor,
        pub lse_workspace: *mut Tensor,
        pub rng_uniforms: *const Tensor,
        pub vocab_size: i32,
        pub seed_offset: i32,
        pub flags: u32,
        pub rng_draws: i64,
    }
}

#[cfg(not(ds41f_shim_stub))]
fn matrix(buffer: &[f32], rows: usize, cols: usize, row_stride: usize) -> Tensor {
    Tensor {
        data: buffer.as_ptr() as *mut c_void,
        shape: [rows as i64, cols as i64, 0, 0],
        stride: [row_stride as i64, 1, 0, 0],
        ndim: 2,
        dtype: dtype::F32,
    }
}

#[cfg(not(ds41f_shim_stub))]
fn vector(buffer: &[f32], len: usize, stride: usize) -> Tensor {
    Tensor {
        data: buffer.as_ptr() as *mut c_void,
        shape: [len as i64, 0, 0, 0],
        stride: [stride as i64, 0, 0, 0],
        ndim: 1,
        dtype: dtype::F32,
    }
}

#[cfg(not(ds41f_shim_stub))]
fn i32_vector(buffer: &[i32], len: usize, stride: usize) -> Tensor {
    Tensor {
        data: buffer.as_ptr() as *mut c_void,
        shape: [len as i64, 0, 0, 0],
        stride: [stride as i64, 0, 0, 0],
        ndim: 1,
        dtype: dtype::I32,
    }
}

#[cfg(not(ds41f_shim_stub))]
fn u8_vector(buffer: &[u8], len: usize) -> Tensor {
    Tensor {
        data: buffer.as_ptr() as *mut c_void,
        shape: [len as i64, 0, 0, 0],
        stride: [1, 0, 0, 0],
        ndim: 1,
        dtype: dtype::U8,
    }
}

/// `sum_smaller_probs.py::sum_smaller_probs_tl(vocab_size)`.
///
/// `logprobs` is `num_tokens` rows of `vocab_size` live columns, `row_stride`
/// elements apart (`row_stride % 8 == 0`, upstream `T.assume`); the pad columns
/// are never read. `sample_results[row] < 0` yields `0.0`.
///
/// Per row the output is `sum(exp(logprob))` over the columns that satisfy
/// `value < limit || (value == limit && col <= sample_result)`, where `limit` is
/// the sampled column's logprob. The sum runs in ascending column order in f32
/// from zero; the tie rule is what makes the truncated distribution's mass match
/// `top_p` exactly.
pub fn sum_smaller_probs(
    logprobs: &[f32],
    row_stride: usize,
    vocab_size: usize,
    sample_results: &[i32],
    output: &mut [f32],
) -> Result<(), String> {
    if vocab_size == 0 {
        return Err("vocab_size must be positive".to_string());
    }
    if vocab_size > i32::MAX as usize {
        return Err("vocab_size must fit in i32".to_string());
    }
    if row_stride < vocab_size || !row_stride.is_multiple_of(8) {
        return Err(format!(
            "row_stride {row_stride} must be a multiple of 8 and at least vocab_size {vocab_size}"
        ));
    }
    if logprobs.is_empty() || !logprobs.len().is_multiple_of(row_stride) {
        return Err("logprobs must hold a whole number of rows".to_string());
    }
    let num_tokens = logprobs.len() / row_stride;
    if sample_results.len() != num_tokens {
        return Err(format!(
            "sample_results must hold {num_tokens} rows, got {}",
            sample_results.len()
        ));
    }
    if output.len() != num_tokens {
        return Err(format!(
            "output must hold {num_tokens} rows, got {}",
            output.len()
        ));
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_logprobs = matrix(logprobs, num_tokens, vocab_size, row_stride);
        let t_samples = i32_vector(sample_results, num_tokens, 1);
        let mut t_output = vector(output, num_tokens, 1);
        // SAFETY: the descriptors borrow the caller's buffers for the whole call;
        // the shim reads `logprobs`/`sample_results` and writes only `output`.
        let code = unsafe {
            ffi::d41f_sum_smaller_probs(
                &t_logprobs,
                &t_samples,
                &mut t_output,
                vocab_size as i32,
                crate::stream::entry_or_refuse("d41f_sum_smaller_probs"),
            )
        };
        crate::status_result(code).map_err(|message| format!("sum_smaller_probs: {message}"))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (logprobs, row_stride, sample_results, output);
        Err("shim not built".to_string())
    }
}

/// `structure_output.py::apply_token_bitmask_by_step_inplace_tl(vocab_size, has_ftp)`.
///
/// `logits` is `logits_rows` rows of `vocab_size` live columns `row_stride`
/// elements apart and is masked **in place**: every column whose mask bit is
/// clear becomes `-inf`, every other column keeps its bit pattern.
///
/// `bitmask` is `bitmask_rows` rows of `ceil(vocab_size / 32)` i32 words
/// (`bitmask_stride` apart); `indices[row]` names the request of output row
/// `row`, and with `ftp` the logits row is `ftp[request] + step` while the mask
/// row stays `request`.
pub fn apply_token_bitmask_by_step(
    logits: &mut [f32],
    row_stride: usize,
    logits_rows: usize,
    vocab_size: usize,
    bitmask: &[i32],
    bitmask_stride: usize,
    indices: &[i32],
    ftp: Option<&[i32]>,
    step: i32,
) -> Result<(), String> {
    if vocab_size == 0 || vocab_size > i32::MAX as usize {
        return Err("vocab_size must be positive and fit in i32".to_string());
    }
    let words_per_row = vocab_size.div_ceil(32);
    if row_stride < vocab_size {
        return Err(format!(
            "row_stride {row_stride} is smaller than vocab_size {vocab_size}"
        ));
    }
    if logits_rows == 0 || !logits.len().is_multiple_of(row_stride) {
        return Err("logits must hold a whole number of rows".to_string());
    }
    if logits.len() / row_stride < logits_rows {
        return Err(format!(
            "logits holds {} rows, expected at least {logits_rows}",
            logits.len() / row_stride
        ));
    }
    if bitmask_stride < words_per_row || !bitmask.len().is_multiple_of(bitmask_stride) {
        return Err(format!(
            "bitmask must hold whole rows of at least {words_per_row} words (stride {bitmask_stride})"
        ));
    }
    let bitmask_rows = bitmask.len() / bitmask_stride;
    if indices.is_empty() {
        return Err("indices must name at least one row".to_string());
    }
    if ftp.is_some() && step < 0 {
        return Err("step must be >= 0 when ftp is present".to_string());
    }
    if ftp.is_none() && step != 0 {
        return Err("step is only meaningful with ftp".to_string());
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_logits = Tensor {
            data: logits.as_mut_ptr() as *mut c_void,
            shape: [logits_rows as i64, vocab_size as i64, 0, 0],
            stride: [row_stride as i64, 1, 0, 0],
            ndim: 2,
            dtype: dtype::F32,
        };
        let t_bitmask = Tensor {
            data: bitmask.as_ptr() as *mut c_void,
            shape: [bitmask_rows as i64, words_per_row as i64, 0, 0],
            stride: [bitmask_stride as i64, 1, 0, 0],
            ndim: 2,
            dtype: dtype::I32,
        };
        let t_indices = i32_vector(indices, indices.len(), 1);
        let t_ftp = ftp.map(|table| i32_vector(table, table.len(), 1));
        let ftp_ptr = t_ftp
            .as_ref()
            .map_or(core::ptr::null(), |tensor| tensor as *const Tensor);
        // SAFETY: `logits` is `&mut`, so no other reference to it is live; the
        // shim writes only the masked columns of the rows `indices` names.
        let code = unsafe {
            ffi::d41f_apply_token_bitmask_by_step(
                &t_logits,
                &t_bitmask,
                &t_indices,
                ftp_ptr,
                vocab_size as i32,
                i32::from(ftp.is_some()),
                step,
                crate::stream::entry_or_refuse("d41f_apply_token_bitmask_by_step"),
            )
        };
        crate::status_result(code)
            .map_err(|message| format!("apply_token_bitmask_by_step: {message}"))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            logits,
            row_stride,
            bitmask,
            bitmask_stride,
            indices,
            ftp,
            step,
        );
        Err("shim not built".to_string())
    }
}

/// Inputs of [`fused_sample`]: the two launches of
/// `fused_sample.py::fused_sample_tl(vocab_size, do_sample, do_reject_sampling)`.
pub struct FusedSampleInputs<'a> {
    pub do_sample: bool,
    pub do_reject_sampling: bool,
    pub vocab_size: usize,
    /// `[total_q, vocab_size]` f32, `logits_stride` elements per row.
    pub logits: &'a [f32],
    pub logits_stride: usize,
    pub temperatures: &'a [f32],
    pub temperature_stride: usize,
    pub top_p: &'a [f32],
    pub top_p_stride: usize,
    pub top_k: &'a [i32],
    pub top_k_stride: usize,
    pub sample_positions: &'a [i32],
    pub seq_seeds: &'a [u64],
    pub is_verify: &'a [u8],
    /// `[pool_rows, vocab_size]` f32; required when `do_reject_sampling`.
    pub last_nextn_token_logprobs: Option<(&'a [f32], usize)>,
    pub mtp_info_read_rows: Option<&'a [i32]>,
    pub last_next_n_token_ids: Option<&'a [i32]>,
    /// Pre-drawn u64 words, consumed in kernel order (see the header RNG note).
    pub rng_uniforms: &'a [u64],
    pub seed_offset: i32,
}

/// Outputs of [`fused_sample`].
pub struct FusedSampleOutputs<'a> {
    pub logprobs: &'a mut [f32],
    pub logprobs_stride: usize,
    pub candidate_token_ids: &'a mut [i32],
    pub accept_result_verify: &'a mut [u8],
    pub draft_selected_logprobs: &'a mut [f32],
    pub accept_probs: &'a mut [f32],
    pub lse_workspace: &'a mut [f32],
}

/// `fused_sample.py::fused_sample_tl(...)`: the LSE pass plus the select/sample
/// pass, as one call.
///
/// The LSE is stored in `lse_workspace` as `(-log(sum_exp), -max_logit)` per
/// row. A row is masked to its top-p/top-k retained set (`-inf` for a dropped
/// column), its logprobs are renormalised by `-log(mass)`, and `do_sample`
/// resolves one token from the two-level fixed-point CDF. With
/// `do_reject_sampling` a verify row first tests the draft token and either
/// reports `accept_probs` (accepted) or resamples from the residual
/// distribution (rejected).
pub fn fused_sample(
    inputs: FusedSampleInputs<'_>,
    outputs: FusedSampleOutputs<'_>,
) -> Result<(), String> {
    let vocab_size = inputs.vocab_size;
    if vocab_size < 32 {
        return Err("vocab_size must be >= 32 (upstream assert)".to_string());
    }
    if vocab_size > i32::MAX as usize {
        return Err("vocab_size must fit in i32".to_string());
    }
    if inputs.do_reject_sampling && !inputs.do_sample {
        return Err("do_reject_sampling requires do_sample".to_string());
    }
    let stride = inputs.logits_stride;
    if stride < vocab_size || !stride.is_multiple_of(8) {
        return Err(format!(
            "logits_stride {stride} must be a multiple of 8 and at least vocab_size {vocab_size}"
        ));
    }
    if inputs.logits.is_empty() || !inputs.logits.len().is_multiple_of(stride) {
        return Err("logits must hold a whole number of rows".to_string());
    }
    let total_q = inputs.logits.len() / stride;
    if outputs.logprobs_stride < vocab_size || !outputs.logprobs_stride.is_multiple_of(8) {
        return Err("logprobs_stride must be a multiple of 8 and at least vocab_size".to_string());
    }
    if outputs.logprobs.len() < total_q * outputs.logprobs_stride {
        return Err(format!(
            "logprobs must hold {total_q} rows of stride {}",
            outputs.logprobs_stride
        ));
    }
    if inputs.temperatures.len() < total_q
        || inputs.top_p.len() < total_q
        || inputs.top_k.len() < total_q
        || inputs.sample_positions.len() != total_q
        || inputs.seq_seeds.len() != total_q
        || inputs.is_verify.len() != total_q
        || outputs.candidate_token_ids.len() != total_q
        || outputs.lse_workspace.len() != total_q * 2
    {
        return Err("per-row inputs and outputs must hold total_q entries".to_string());
    }
    if inputs.temperature_stride == 0
        || inputs.top_p_stride == 0
        || inputs.top_k_stride == 0
        || inputs.top_k_stride > total_q
        || inputs.temperature_stride > total_q
        || inputs.top_p_stride > total_q
    {
        return Err("strided per-row inputs need a positive stride within total_q".to_string());
    }
    let reject = inputs.do_reject_sampling;
    if reject
        && (inputs.last_nextn_token_logprobs.is_none()
            || inputs.mtp_info_read_rows.is_none()
            || inputs.last_next_n_token_ids.is_none()
            || outputs.accept_result_verify.len() != total_q
            || outputs.draft_selected_logprobs.len() != total_q
            || outputs.accept_probs.len() != total_q)
    {
        return Err("do_reject_sampling needs the draft pool and its three outputs".to_string());
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_logits = matrix(inputs.logits, total_q, vocab_size, stride);
        let mut t_logprobs = Tensor {
            data: outputs.logprobs.as_mut_ptr() as *mut c_void,
            shape: [total_q as i64, vocab_size as i64, 0, 0],
            stride: [outputs.logprobs_stride as i64, 1, 0, 0],
            ndim: 2,
            dtype: dtype::F32,
        };
        let t_temperatures = vector(inputs.temperatures, total_q, inputs.temperature_stride);
        let t_top_p = vector(inputs.top_p, total_q, inputs.top_p_stride);
        let t_top_k = i32_vector(inputs.top_k, total_q, inputs.top_k_stride);
        let t_positions = i32_vector(inputs.sample_positions, total_q, 1);
        let seed_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(inputs.seq_seeds.as_ptr().cast::<u8>(), total_q * 8)
        };
        let t_seeds = u8_vector(seed_bytes, total_q * 8);
        let t_verify = u8_vector(inputs.is_verify, total_q);
        let mut t_candidates = i32_vector(outputs.candidate_token_ids, total_q, 1);
        let mut t_lse = vector(outputs.lse_workspace, total_q * 2, 1);
        let rng_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(
                inputs.rng_uniforms.as_ptr().cast::<u8>(),
                inputs.rng_uniforms.len() * 8,
            )
        };
        let t_rng = u8_vector(rng_bytes, rng_bytes.len());

        let mut t_pool: Option<Tensor> = None;
        let mut t_mtp: Option<Tensor> = None;
        let mut t_last_ids: Option<Tensor> = None;
        let mut t_accept: Option<Tensor> = None;
        let mut t_draft: Option<Tensor> = None;
        let mut t_probs: Option<Tensor> = None;
        if reject {
            let (pool, pool_stride) = inputs.last_nextn_token_logprobs.expect("checked above");
            let pool_rows = pool.len() / pool_stride;
            t_pool = Some(matrix(pool, pool_rows, vocab_size, pool_stride));
            let rows = inputs.mtp_info_read_rows.expect("checked above");
            t_mtp = Some(i32_vector(rows, total_q, 1));
            let ids = inputs.last_next_n_token_ids.expect("checked above");
            t_last_ids = Some(i32_vector(ids, ids.len(), 1));
            t_accept = Some(Tensor {
                data: outputs.accept_result_verify.as_mut_ptr() as *mut c_void,
                shape: [total_q as i64, 0, 0, 0],
                stride: [1, 0, 0, 0],
                ndim: 1,
                dtype: dtype::U8,
            });
            t_draft = Some(Tensor {
                data: outputs.draft_selected_logprobs.as_mut_ptr() as *mut c_void,
                shape: [total_q as i64, 0, 0, 0],
                stride: [1, 0, 0, 0],
                ndim: 1,
                dtype: dtype::F32,
            });
            t_probs = Some(Tensor {
                data: outputs.accept_probs.as_mut_ptr() as *mut c_void,
                shape: [total_q as i64, 0, 0, 0],
                stride: [1, 0, 0, 0],
                ndim: 1,
                dtype: dtype::F32,
            });
        }

        let mut flags = 0u32;
        if inputs.do_sample {
            flags |= FUSED_SAMPLE_DO_SAMPLE;
        }
        if reject {
            flags |= FUSED_SAMPLE_DO_REJECT_SAMPLING;
        }
        let args = ffi::FusedSampleArgs {
            logits: &t_logits,
            temperatures: &t_temperatures,
            top_p: &t_top_p,
            top_k: &t_top_k,
            sample_positions: &t_positions,
            seq_seeds: &t_seeds,
            is_verify: &t_verify,
            logprobs: &mut t_logprobs,
            candidate_token_ids: &mut t_candidates,
            last_nextn_token_logprobs: t_pool
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            mtp_info_read_rows: t_mtp
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            last_next_n_token_ids: t_last_ids
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            accept_result_verify: t_accept
                .as_ref()
                .map_or(core::ptr::null_mut(), |tensor| {
                    tensor as *const Tensor as *mut Tensor
                }),
            draft_selected_logprobs: t_draft
                .as_ref()
                .map_or(core::ptr::null_mut(), |tensor| {
                    tensor as *const Tensor as *mut Tensor
                }),
            accept_probs: t_probs
                .as_ref()
                .map_or(core::ptr::null_mut(), |tensor| {
                    tensor as *const Tensor as *mut Tensor
                }),
            lse_workspace: &mut t_lse,
            rng_uniforms: &t_rng,
            vocab_size: vocab_size as i32,
            seed_offset: inputs.seed_offset,
            flags,
            rng_draws: inputs.rng_uniforms.len() as i64,
        };
        // SAFETY: every descriptor borrows a live buffer for the whole call; the
        // shim writes only the output tensors declared above.
        let code = unsafe { ffi::d41f_fused_sample(&args, crate::stream::entry_or_refuse("d41f_fused_sample")) };
        crate::status_result(code).map_err(|message| format!("fused_sample: {message}"))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (inputs, outputs);
        Err("shim not built".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEG_INF: u32 = 0xFF80_0000;
    const SENTINEL: f32 = 12345.0;
    /// random_sampling.py::Config.scale, 2**31.
    const SCALE: f32 = 2147483648.0;
    const VOCAB_BIG: usize = 8192;

    fn bits(value: f32) -> u32 {
        value.to_bits()
    }

    fn fixed(probability: f32) -> u32 {
        (probability * SCALE) as u32
    }

    fn big_row(logits: &mut [f32], row: usize, stride: usize, entries: &[(usize, f32)]) {
        for col in 0..VOCAB_BIG {
            logits[row * stride + col] = -3000.0;
        }
        for (col, value) in entries {
            logits[row * stride + col] = *value;
        }
    }

    // ------------------------------------------------------------ sum_smaller ---

    #[test]
    fn sum_smaller_probs_sums_the_truncated_mass_and_keeps_the_tie() {
        const VOCAB: usize = 8;
        const STRIDE: usize = 16;
        let mut logprobs = vec![0.0f32; 2 * STRIDE];
        // Row 0: exact 1.0 terms at columns 0, 2, 3 and 4; the rest is -inf
        // (which contributes exp(-inf) == 0).
        let row0 = [
            0.0f32,
            f32::NEG_INFINITY,
            0.0,
            0.0,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for (col, value) in row0.iter().enumerate() {
            logprobs[col] = *value;
        }
        // Row 1 is the "no sample" branch.
        let samples = [3i32, -1i32];
        let mut output = [SENTINEL; 2];
        sum_smaller_probs(&logprobs, STRIDE, VOCAB, &samples, &mut output).expect("sum");

        // limit == 0.0, so every zero column with col <= 3 contributes 1.0: a
        // `<` would keep two terms and a `>` would keep all four zeros.
        assert_eq!(bits(output[0]), bits(3.0));
        assert_eq!(output[0], 3.0);
        assert_eq!(output[1], 0.0);
        assert_eq!(bits(output[1]), 0);
    }

    #[test]
    fn sum_smaller_probs_rejects_a_sample_outside_the_row_and_writes_nothing() {
        let logprobs = [0.0f32; 16];
        let samples = [8i32];
        let mut output = [SENTINEL; 1];
        let error = sum_smaller_probs(&logprobs, 8, 8, &samples, &mut output).unwrap_err();
        assert!(error.contains("sample_result"), "{error}");
        assert_eq!(bits(output[0]), bits(SENTINEL));
    }

    #[test]
    fn sum_smaller_probs_rejects_a_row_stride_that_is_not_a_multiple_of_8() {
        let logprobs = [0.0f32; 20];
        let samples = [0i32];
        let mut output = [SENTINEL; 1];
        let error = sum_smaller_probs(&logprobs, 10, 8, &samples, &mut output).unwrap_err();
        assert!(error.contains("multiple of 8"), "{error}");
    }

    // ------------------------------------------------------------ bitmask ---

    #[test]
    fn token_bitmask_masks_exactly_the_clear_bits() {
        const VOCAB: usize = 40; // two 32-bit words, the second one partial
        const STRIDE: usize = 48;
        const ROWS: usize = 3;
        let mut logits = vec![7.5f32; ROWS * STRIDE];
        // The mask keeps even columns only.
        let words_per_row = VOCAB.div_ceil(32);
        let mut bitmask = vec![0i32; 2 * words_per_row];
        for request in 0..2 {
            for col in (0..VOCAB).step_by(2) {
                bitmask[request * words_per_row + col / 32] |= 1 << (col % 32);
            }
        }
        let indices = [1i32, 0, 1];
        apply_token_bitmask_by_step(
            &mut logits, STRIDE, ROWS, VOCAB, &bitmask, words_per_row, &indices, None, 0,
        )
        .expect("bitmask");

        // `indices` names request 1, 0, 1, so only logits rows 0 and 1 are
        // addressed; row 2 is not named by any output row and must stay intact.
        for (row, request) in [1usize, 0].iter().enumerate() {
            for col in 0..VOCAB {
                let wanted = if col % 2 == 0 { bits(7.5) } else { NEG_INF };
                assert_eq!(
                    bits(logits[row * STRIDE + col]),
                    wanted,
                    "row {row} col {col} (request {request})"
                );
            }
            // The pad columns are never touched.
            for col in VOCAB..STRIDE {
                assert_eq!(bits(logits[row * STRIDE + col]), bits(7.5), "pad {col}");
            }
        }
        for col in 0..STRIDE {
            assert_eq!(bits(logits[2 * STRIDE + col]), bits(7.5), "row 2 untouched");
        }
    }

    #[test]
    fn token_bitmask_uses_the_ftp_row_for_logits_and_the_request_row_for_the_mask() {
        const VOCAB: usize = 32;
        const STRIDE: usize = 32;
        const LOGITS_ROWS: usize = 6;
        let mut logits = vec![0.0f32; LOGITS_ROWS * STRIDE];
        for row in 0..LOGITS_ROWS {
            logits[row * STRIDE] = row as f32;
        }
        // Request 1's mask keeps only column 0; ftp says request 1 owns logits
        // rows 4..6, so `step = 1` masks row 5.
        let mut bitmask = vec![0i32; 2 * 2];
        bitmask[2] = 1;
        let indices = [1i32, 1];
        let ftp = [0i32, 4, 6];
        apply_token_bitmask_by_step(
            &mut logits, STRIDE, LOGITS_ROWS, VOCAB, &bitmask, 2, &indices, Some(&ftp), 1,
        )
        .expect("bitmask");
        // Row 5 (ftp[1] + 1): column 0 keeps its value, column 1 becomes -inf.
        assert_eq!(bits(logits[5 * STRIDE]), bits(5.0));
        assert_eq!(bits(logits[5 * STRIDE + 1]), NEG_INF);
        // Every other row is untouched, including row 4 (the other request's).
        for row in [0usize, 1, 2, 3, 4] {
            assert_eq!(bits(logits[row * STRIDE + 1]), bits(0.0), "row {row}");
        }

        // The ftp guard: request 1 spans rows [4, 6), so step 3 addresses row 7
        // which is past `end` -> the row is skipped instead of written.
        apply_token_bitmask_by_step(
            &mut logits, STRIDE, LOGITS_ROWS, VOCAB, &bitmask, 2, &indices, Some(&ftp), 3,
        )
        .expect("bitmask skip");
        assert_eq!(bits(logits[1]), bits(0.0), "a skipped row keeps its logits");
    }

    #[test]
    fn token_bitmask_rejects_a_mask_with_the_wrong_word_count_and_writes_nothing() {
        // vocab 40 needs two words per row, the descriptor carries one.
        let mut logits = vec![SENTINEL; 48];
        let bitmask = [0i32; 1];
        let indices = [0i32];
        let error =
            apply_token_bitmask_by_step(&mut logits, 48, 1, 40, &bitmask, 1, &indices, None, 0)
                .unwrap_err();
        assert!(error.contains("bitmask"), "{error}");
        for col in 0..40 {
            assert_eq!(bits(logits[col]), bits(SENTINEL), "col {col}");
        }
    }

    // ------------------------------------------------------------ fused_sample ---

    #[test]
    fn fused_sample_selects_the_right_token_on_every_element() {
        const ROWS: usize = 6;
        let mut logits = vec![0.0f32; ROWS * VOCAB_BIG];
        // Row 0: mass on columns 0 (0.0) and 2048 (-1.0); both live in lane 0,
        // so the coarse offset is 0 and the fine pass resolves the column.
        big_row(&mut logits, 0, VOCAB_BIG, &[(0, 0.0), (2048, -1.0)]);
        // Row 1: temperature 2.0, all mass on column 3.
        big_row(&mut logits, 1, VOCAB_BIG, &[(3, 0.0)]);
        // Row 2: top_k = 2 with three equal logits -> the tie budget keeps the
        // first two columns in ascending order and drops column 2.
        big_row(&mut logits, 2, VOCAB_BIG, &[(0, 0.0), (1, 0.0), (2, 0.0)]);
        // Row 3: top_p = 0.5 -> the threshold lands on the -1.0 run and the
        // count cap keeps exactly one tie.
        big_row(
            &mut logits,
            3,
            VOCAB_BIG,
            &[(0, 0.0), (1, -1.0), (2, -1.0), (3, -1.0)],
        );
        // Rows 4 and 5 are the reject-sampling rows.
        big_row(&mut logits, 4, VOCAB_BIG, &[(5, 0.0)]);
        big_row(&mut logits, 5, VOCAB_BIG, &[(5, 0.0)]);

        let temperatures = [1.0f32, 2.0, 1.0, 1.0, 1.0, 1.0];
        let top_p = [1.0f32, 1.0, 1.0, 0.5, 1.0, 1.0];
        let top_k = [-1i32, -1, 2, -1, -1, -1];
        let positions = [0i32, 1, 2, 3, 4, 5];
        let seq_seeds = [7u64; ROWS];
        let is_verify = [0u8, 0, 0, 0, 1, 1];

        // Draft pool: row 0 drafts token 5, row 1 drafts token 2.
        let mut pool = vec![-3000.0f32; 2 * VOCAB_BIG];
        pool[5] = 0.0;
        pool[VOCAB_BIG + 2] = 0.0;
        let mtp_rows = [0i32, 0, 0, 0, 0, 1];
        let last_ids = [5i32, 2];

        // Row 0 pins the fine-pass boundary at exactly fixed(exp(logprob[0])).
        let sum_v = 1.0f32 + (-1.0f32).exp();
        let lse0 = -sum_v.ln();
        let p0 = lse0.exp();
        let p1 = (-1.0f32 + lse0).exp();
        let fixed0 = fixed(p0);
        assert!(fixed(p1) > 0, "the second slot must carry mass");
        // Draws in kernel order: row 0's boundary, rows 1-3 any value, row 4 the
        // accept draw, row 5 the accept draw and then the resample.
        let draws = [u64::from(fixed0), 0, 0, 0, 0, 0, 0];

        let mut logprobs = vec![SENTINEL; ROWS * VOCAB_BIG];
        let mut candidates = [0i32; ROWS];
        let mut accept = [9u8; ROWS];
        let mut draft_selected = [SENTINEL; ROWS];
        let mut accept_probs = [SENTINEL; ROWS];
        let mut lse = [SENTINEL; ROWS * 2];
        fused_sample(
            FusedSampleInputs {
                do_sample: true,
                do_reject_sampling: true,
                vocab_size: VOCAB_BIG,
                logits: &logits,
                logits_stride: VOCAB_BIG,
                temperatures: &temperatures,
                temperature_stride: 1,
                top_p: &top_p,
                top_p_stride: 1,
                top_k: &top_k,
                top_k_stride: 1,
                sample_positions: &positions,
                seq_seeds: &seq_seeds,
                is_verify: &is_verify,
                last_nextn_token_logprobs: Some((&pool, VOCAB_BIG)),
                mtp_info_read_rows: Some(&mtp_rows),
                last_next_n_token_ids: Some(&last_ids),
                rng_uniforms: &draws,
                seed_offset: 0,
            },
            FusedSampleOutputs {
                logprobs: &mut logprobs,
                logprobs_stride: VOCAB_BIG,
                candidate_token_ids: &mut candidates,
                accept_result_verify: &mut accept,
                draft_selected_logprobs: &mut draft_selected,
                accept_probs: &mut accept_probs,
                lse_workspace: &mut lse,
            },
        )
        .expect("fused sample");

        // --- LSE: exact for rows 0-3 (one term each is a whole 1.0) ----------
        assert_eq!(bits(lse[0]), bits(lse0), "row 0 lse0");
        assert_eq!(bits(lse[1]), bits(-0.0f32), "row 0 lse1");
        assert_eq!(bits(lse[2]), bits(-0.0f32), "row 1 lse0");
        assert_eq!(bits(lse[3]), bits(-0.0f32), "row 1 lse1");

        // --- candidate tokens ----------------------------------------------
        assert_eq!(candidates[0], 2048, "two-level: offset 0, fine slot 1");
        assert_eq!(candidates[1], 3, "temperature scaling");
        assert_eq!(candidates[2], 0, "top_k tie budget");
        assert_eq!(candidates[3], 0, "top_p threshold");
        assert_eq!(candidates[4], 5, "accepted draft token");
        assert_eq!(candidates[5], 5, "rejected draft resample");

        // --- logprobs: bit exact where the values are exact -----------------
        assert_eq!(bits(logprobs[0]), bits(lse0));
        assert_eq!(bits(logprobs[2048]), bits(-1.0f32 + lse0));
        // Row 1: (x + 0) * 0.5 + (-0.0) == x * 0.5 exactly.
        assert_eq!(bits(logprobs[VOCAB_BIG + 3]), 0, "row 1 col 3 is +0.0");
        assert_eq!(bits(logprobs[VOCAB_BIG]), bits(-1500.0f32), "row 1 col 0");
        // Row 2: the tie budget drops column 2 and keeps 0 and 1.
        let row2 = 2 * VOCAB_BIG;
        assert_eq!(bits(logprobs[row2]), bits(logprobs[row2 + 1]), "ties equal");
        assert_eq!(bits(logprobs[row2 + 2]), NEG_INF, "col 2 dropped");
        assert_eq!(bits(logprobs[row2 + 3]), NEG_INF, "col 3 dropped");
        assert_ne!(bits(logprobs[row2]), NEG_INF);
        // Row 3: top_p keeps the x == 0 column and exactly one -1.0 tie.
        let row3 = 3 * VOCAB_BIG;
        assert_ne!(bits(logprobs[row3]), NEG_INF, "col 0 kept");
        assert_ne!(bits(logprobs[row3 + 1]), NEG_INF, "the first tie is kept");
        assert_eq!(bits(logprobs[row3 + 2]), NEG_INF, "the second tie is dropped");
        assert_eq!(bits(logprobs[row3 + 3]), NEG_INF, "the third tie is dropped");

        // --- reject path ---------------------------------------------------
        assert_eq!(accept[4], 1, "the draft is accepted when accept_lp is 0");
        assert_eq!(bits(draft_selected[4]), bits(0.0f32));
        let residual = fixed(1.0f32 - (-5e-5f32).exp());
        let expected_prob = (1.0f32 - residual as f32 / SCALE).max(0.0);
        assert_eq!(bits(accept_probs[4]), bits(expected_prob), "accepted mass");
        assert_eq!(accept[5], 0, "the draft is rejected when exp(accept_lp) is 0");
        assert_eq!(bits(accept_probs[5]), bits(0.0f32), "full residual mass");
        assert_eq!(bits(draft_selected[5]), bits(0.0f32));
        // Non-verify rows report the sampled path.
        for row in 0..4 {
            assert_eq!(accept[row], 1, "row {row}");
            assert_eq!(bits(accept_probs[row]), bits(1.0f32), "row {row}");
        }
    }

    #[test]
    fn fused_sample_rejects_vocab_below_32() {
        let mut logprobs = [SENTINEL; 64];
        let mut candidates = [0i32; 1];
        let mut accept = [0u8; 1];
        let mut draft = [SENTINEL; 1];
        let mut probs = [SENTINEL; 1];
        let mut lse = [SENTINEL; 2];
        let logits = [0.0f32; 16];
        let one = [1.0f32];
        let k = [-1i32];
        let pos = [0i32];
        let seeds = [0u64];
        let verify = [0u8];
        let draws = [0u64];
        let error = fused_sample(
            FusedSampleInputs {
                do_sample: true,
                do_reject_sampling: false,
                vocab_size: 16,
                logits: &logits,
                logits_stride: 16,
                temperatures: &one,
                temperature_stride: 1,
                top_p: &one,
                top_p_stride: 1,
                top_k: &k,
                top_k_stride: 1,
                sample_positions: &pos,
                seq_seeds: &seeds,
                is_verify: &verify,
                last_nextn_token_logprobs: None,
                mtp_info_read_rows: None,
                last_next_n_token_ids: None,
                rng_uniforms: &draws,
                seed_offset: 0,
            },
            FusedSampleOutputs {
                logprobs: &mut logprobs,
                logprobs_stride: 16,
                candidate_token_ids: &mut candidates,
                accept_result_verify: &mut accept,
                draft_selected_logprobs: &mut draft,
                accept_probs: &mut probs,
                lse_workspace: &mut lse,
            },
        )
        .unwrap_err();
        assert!(error.contains("vocab_size"), "{error}");
        assert_eq!(bits(logprobs[0]), bits(SENTINEL));
    }

    #[test]
    fn fused_sample_rejects_an_exhausted_rng_stream_and_writes_nothing() {
        const ROWS: usize = 2;
        let mut logits = vec![-3000.0f32; ROWS * VOCAB_BIG];
        logits[5] = 0.0;
        logits[VOCAB_BIG + 5] = 0.0;
        let one = [1.0f32; ROWS];
        let k = [-1i32; ROWS];
        let pos = [0i32; ROWS];
        let seeds = [0u64; ROWS];
        let verify = [0u8; ROWS];
        let mut logprobs = vec![SENTINEL; ROWS * VOCAB_BIG];
        let mut candidates = [0i32; ROWS];
        let mut accept = [9u8; ROWS];
        let mut draft = [SENTINEL; ROWS];
        let mut probs = [SENTINEL; ROWS];
        let mut lse = [SENTINEL; ROWS * 2];
        let error = fused_sample(
            FusedSampleInputs {
                do_sample: true,
                do_reject_sampling: false,
                vocab_size: VOCAB_BIG,
                logits: &logits,
                logits_stride: VOCAB_BIG,
                temperatures: &one,
                temperature_stride: 1,
                top_p: &one,
                top_p_stride: 1,
                top_k: &k,
                top_k_stride: 1,
                sample_positions: &pos,
                seq_seeds: &seeds,
                is_verify: &verify,
                last_nextn_token_logprobs: None,
                mtp_info_read_rows: None,
                last_next_n_token_ids: None,
                rng_uniforms: &[0u64],
                seed_offset: 0,
            },
            FusedSampleOutputs {
                logprobs: &mut logprobs,
                logprobs_stride: VOCAB_BIG,
                candidate_token_ids: &mut candidates,
                accept_result_verify: &mut accept,
                draft_selected_logprobs: &mut draft,
                accept_probs: &mut probs,
                lse_workspace: &mut lse,
            },
        )
        .unwrap_err();
        assert!(error.contains("pre-drawn RNG"), "{error}");
        assert_eq!(bits(logprobs[0]), bits(SENTINEL), "logprobs untouched");
        assert_eq!(bits(lse[0]), bits(SENTINEL), "lse untouched");
        assert_eq!(candidates[0], 0, "candidates untouched");
    }
}

/// Launch geometry of the first fused batch, re-derived from the export.
///
/// The table in `csrc/d41f_w4c_fused_launch_table.h` is the single source of the
/// (threads, smem) pair the launcher uses, and this gate reverse-solves the same
/// pair from every variant's `host.c` launch stack. It needs no GPU, so it runs
/// in the sandbox; a table edit the export does not support turns it red.
#[cfg(test)]
mod geometry {
    use std::collections::BTreeMap;

    struct Launch {
        id: String,
        threads: i64,
        smem: i64,
        grid_dims: i64,
        kernel: usize,
        host: String,
    }

    fn table() -> Vec<Launch> {
        let text = include_str!("../csrc/d41f_w4c_fused_launch_table.h");
        let mut rows = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            let Some(rest) = line.strip_prefix("D41F_W4C_FUSED_LAUNCH(") else {
                continue;
            };
            let body = rest.strip_suffix(')').expect("row ends with )");
            let fields: Vec<&str> = body.split(',').map(str::trim).collect();
            assert_eq!(fields.len(), 6, "row needs 6 fields: {body}");
            rows.push(Launch {
                id: fields[0].to_string(),
                threads: fields[1].parse().expect("threads"),
                smem: fields[2].parse().expect("smem"),
                grid_dims: fields[3].parse().expect("grid dims"),
                kernel: fields[4].parse().expect("kernel index"),
                host: fields[5].trim_matches('"').to_string(),
            });
        }
        assert!(!rows.is_empty(), "no rows parsed from the launch table");
        rows
    }

    struct HostStack {
        slots: i64,
        literals: BTreeMap<i64, i64>,
    }

    /// Splits one `host.c` into per-launch stacks and reverse-solves the k-th one.
    fn host_stack(path: &std::path::Path, kernel: usize) -> HostStack {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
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

    /// Parameter count of the k-th kernel, from the manifest's `params_cu_order`
    /// (the argument list the export emitted; only its `dyn_smem` / `smem` fields
    /// are untrusted, not this one).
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

    #[test]
    fn launcher_geometry_matches_the_exported_host_stack() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vendor/TileLang/kernels");
        let rows = table();
        assert_eq!(rows.len(), 9, "the table must cover 9 kernels");
        for row in &rows {
            let host_path = root.join(&row.host);
            let variant_dir = host_path.parent().expect("host.c has a parent").to_path_buf();
            let n_params = param_count(&variant_dir, row.kernel);
            let stack = host_stack(&host_path, row.kernel);

            // args + grid dims + block.xyz, then optionally smem, then the stream.
            let base = n_params + row.grid_dims + 3;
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
                    "{}: {} stack slots do not fit the documented layout (n_params {} + {} grid \
                     dims => {} or {})",
                    row.id,
                    stack.slots,
                    n_params,
                    row.grid_dims,
                    base + 1,
                    base + 2
                )
            };
            let threads = stack
                .literals
                .get(&(n_params + row.grid_dims))
                .copied()
                .unwrap_or_else(|| {
                    panic!(
                        "{}: block.x slot {} is not a literal in {} (kernel #{})",
                        row.id,
                        n_params + row.grid_dims,
                        row.host,
                        row.kernel
                    )
                });
            assert_eq!(
                (row.threads, row.smem),
                (threads, smem),
                "{}: launcher table says (threads {}, smem {}) but host.c reverse-solves to \
                 (threads {threads}, smem {smem}) [{rule}, n_params {n_params}, {} slots, \
                 kernel #{}]",
                row.id,
                row.threads,
                row.smem,
                stack.slots,
                row.kernel
            );
        }
    }
}

/// Parity of the three fused entries against their host oracles on a B200.
///
/// `#[ignore]`d: every test needs `DS41F_WITH_CUDA_OPS=1` and a device. The
/// fixtures are chosen so the comparison is byte-exact:
///
///   - sum_smaller_probs: `logprobs == 0` makes every `expf` exactly 1, so the
///     block reduction's order cannot change the sum;
///   - apply_token_bitmask: integer masking, bit exact by construction;
///   - fused_sample: one finite logit per row (`-inf` elsewhere) makes the LSE
///     `max + log(1) = max` exactly and every logprob an exact subtraction.
///     The candidate id of a one-hot row is RNG-independent (the CDF interval
///     covers the whole draw range), which is what lets the sampled column be
///     compared even though the device draws through curand and the oracle
///     through `rng_uniforms` (see the launcher header).
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::ffi;
    use core::ffi::c_void;
    use ds41f_sys::abi::{dtype, status, Tensor};

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;
    const VOCAB: usize = 4096;

    /// One `cudaMalloc` block sliced into 256-byte aligned sub-buffers.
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
            Arena { base: ptr.cast::<u8>(), used: 0, bytes }
        }

        /// Reserves room for `values` and copies it in. An empty slice reserves a
        /// single byte and copies nothing: `Vec::<T>::new().as_ptr()` is the
        /// dangling alignment pointer, so copying even one byte from it faults.
        fn push<T: Copy>(&mut self, values: &[T]) -> *mut c_void {
            let bytes = core::mem::size_of_val(values);
            let len = bytes.max(1);
            let offset = self.used.div_ceil(256) * 256;
            assert!(offset + len <= self.bytes, "arena overflow");
            let ptr = unsafe { self.base.add(offset) };
            if bytes > 0 {
                let rc = unsafe { cudaMemcpy(ptr.cast(), values.as_ptr().cast(), bytes, H2D) };
                assert_eq!(rc, 0, "cudaMemcpy H2D");
            }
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

    fn t1(ptr: *mut c_void, len: i64, code: i32) -> Tensor {
        Tensor { data: ptr, shape: [len, 0, 0, 0], stride: [1, 0, 0, 0], ndim: 1, dtype: code }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, row_stride: i64, code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [row_stride, 1, 0, 0],
            ndim: 2,
            dtype: code,
        }
    }

    fn t3(ptr: *mut c_void, d0: i64, d1: i64, d2: i64, code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [d0, d1, d2, 0],
            stride: [d1 * d2, d2, 1, 0],
            ndim: 3,
            dtype: code,
        }
    }

    fn image<T: Copy>(values: &[T]) -> Vec<u8> {
        let bytes = core::mem::size_of_val(values);
        let mut out = vec![0u8; bytes];
        unsafe {
            core::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), out.as_mut_ptr(), bytes);
        }
        out
    }

    fn assert_same_bytes(role: &str, got: &[u8], want: &[u8]) {
        assert_eq!(got.len(), want.len(), "{role}: length differs");
        if got != want {
            let index = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
            panic!(
                "{role}: first difference at byte {index}: device {:#04x} vs oracle {:#04x}",
                got[index], want[index]
            );
        }
    }

    fn assert_cuda_path() {
        assert_eq!(unsafe { ffi::d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { ffi::d41f_cuda_w4c_fused_variant_count() },
            6,
            "launcher variant count"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { ffi::d41f_cuda_w4c_fused_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }.to_str().expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    /// `-inf` everywhere except `hot[row]`, which is 1.0.
    fn one_hot(rows: usize, hot: &[usize]) -> Vec<f32> {
        let mut values = vec![f32::NEG_INFINITY; rows * VOCAB];
        for row in 0..rows {
            values[row * VOCAB + hot[row]] = 1.0;
        }
        values
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_sum_smaller_probs() {
        assert_cuda_path();
        let (num_tokens, vocab) = (3usize, VOCAB);
        let logprobs = vec![0.0f32; num_tokens * vocab];
        let sample_results = [1i32, 4095, 0];
        let mut a = Arena::new(num_tokens * vocab * 4 + (1 << 16));
        let p_log = a.push(&logprobs);
        let p_res = a.push(&sample_results);
        let p_out = a.push(&vec![0.0f32; num_tokens]);
        let mut t_log = t2(p_log, num_tokens as i64, vocab as i64, vocab as i64, dtype::F32);
        let t_res = t1(p_res, num_tokens as i64, dtype::I32);
        let mut t_out = t1(p_out, num_tokens as i64, dtype::F32);
        let code = unsafe {
            ffi::d41f_sum_smaller_probs_impl(
                &t_log,
                &t_res,
                &mut t_out,
                vocab as i32,
                crate::stream::entry_or_refuse("d41f_sum_smaller_probs_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("sum_smaller_probs_tl/v4096");
        let mut device = vec![0.0f32; num_tokens];
        a.get(p_out, &mut device);

        let mut oracle = vec![0.0f32; num_tokens];
        let h_log = t2(logprobs.as_ptr() as *mut c_void, num_tokens as i64, vocab as i64,
                       vocab as i64, dtype::F32);
        let h_res = t1(sample_results.as_ptr() as *mut c_void, num_tokens as i64, dtype::I32);
        let mut h_out = t1(oracle.as_mut_ptr().cast(), num_tokens as i64, dtype::F32);
        let code = unsafe {
            ffi::d41f_sum_smaller_probs_ref(
                &h_log,
                &h_res,
                &mut h_out,
                vocab as i32,
                crate::stream::entry_or_refuse("d41f_sum_smaller_probs_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        assert_same_bytes("output", &image(&device), &image(&oracle));
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_apply_token_bitmask_by_step() {
        assert_cuda_path();
        let vocab = VOCAB;
        let words = vocab / 32;
        let logits_rows = 4usize;
        let mut logits = vec![0.0f32; logits_rows * vocab];
        for (index, value) in logits.iter_mut().enumerate() {
            *value = (index % 97) as f32 * 0.5 - 12.0;
        }
        // Keep the even columns only, with a different phase per row.
        let mut bitmask = vec![0u32; 3 * words];
        for row in 0..3usize {
            for word in 0..words {
                bitmask[row * words + word] = if row % 2 == 0 { 0x5555_5555 } else { 0xAAAA_AAAA };
            }
        }
        let bitmask: Vec<i32> = bitmask.into_iter().map(|word| word as i32).collect();
        let indices = [0i32, 1, 2];
        let ftp = [0i32, 2, 3];

        for has_ftp in [0i32, 1] {
            let mut a = Arena::new(logits.len() * 4 + bitmask.len() * 4 + (1 << 16));
            let p_logits = a.push(&logits);
            let p_mask = a.push(&bitmask);
            let p_idx = a.push(&indices);
            let p_ftp = a.push(&ftp);
            let mut t_logits =
                t2(p_logits, logits_rows as i64, vocab as i64, vocab as i64, dtype::F32);
            let t_mask = t2(p_mask, 3, words as i64, words as i64, dtype::I32);
            let t_idx = t1(p_idx, 3, dtype::I32);
            let t_ftp = t1(p_ftp, 3, dtype::I32);
            let ftp_ptr = if has_ftp != 0 { &t_ftp } else { core::ptr::null() };
            let code = unsafe {
                ffi::d41f_apply_token_bitmask_by_step_impl(
                    &t_logits,
                    &t_mask,
                    &t_idx,
                    ftp_ptr,
                    vocab as i32,
                    has_ftp,
                    0,
                    crate::stream::entry_or_refuse("d41f_apply_token_bitmask_by_step_impl"),
                )
            };
            assert_eq!(code, status::OK, "has_ftp {has_ftp}: {}", crate::last_error());
            assert_variant(if has_ftp != 0 {
                "apply_token_bitmask_by_step_inplace_tl/v4096_ftp1"
            } else {
                "apply_token_bitmask_by_step_inplace_tl/v4096_ftp0"
            });
            let mut device = vec![0.0f32; logits.len()];
            a.get(p_logits, &mut device);

            let mut oracle = logits.clone();
            let h_logits =
                t2(oracle.as_mut_ptr().cast(), logits_rows as i64, vocab as i64, vocab as i64,
                   dtype::F32);
            let h_mask = t2(bitmask.as_ptr() as *mut c_void, 3, words as i64, words as i64,
                            dtype::I32);
            let h_idx = t1(indices.as_ptr() as *mut c_void, 3, dtype::I32);
            let h_ftp = t1(ftp.as_ptr() as *mut c_void, 3, dtype::I32);
            let code = unsafe {
                ffi::d41f_apply_token_bitmask_by_step_ref(
                    &h_logits,
                    &h_mask,
                    &h_idx,
                    if has_ftp != 0 { &h_ftp } else { core::ptr::null() },
                    vocab as i32,
                    has_ftp,
                    0,
                    crate::stream::entry_or_refuse("d41f_apply_token_bitmask_by_step_ref"),
                )
            };
            assert_eq!(code, status::OK, "ref: {}", crate::last_error());
            assert_same_bytes("logits", &image(&device), &image(&oracle));
        }
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_fused_sample() {
        assert_cuda_path();
        let (total_q, vocab) = (2usize, VOCAB);
        let hot = [7usize, 4000usize];
        let logits = one_hot(total_q, &hot);
        let logprobs_seed = vec![f32::NAN; total_q * vocab];
        let temperatures = [1.0f32, 1.0];
        let top_p = [1.0f32, 1.0];
        // 4096 == vocab_size deactivates the top-k mask: a smaller top_k makes the
        // kernel store -inf in the masked logprob columns while the oracle stores
        // the unmasked log-softmax.
        let top_k = [VOCAB as i32, VOCAB as i32];
        let positions = [0i32, 0];
        let seeds = [0u64, 0u64];
        let verify = [1u8, 1u8];
        let uniforms = [0u64; 8];
        let mtp_rows = [0i32, 1];
        let last_ids = [7i32, 4000];
        let variants: [(u32, &str); 3] = [
            (0, "fused_sample_tl/v4096_s0_r0"),
            (super::FUSED_SAMPLE_DO_SAMPLE, "fused_sample_tl/v4096_s1_r0"),
            (
                super::FUSED_SAMPLE_DO_SAMPLE | super::FUSED_SAMPLE_DO_REJECT_SAMPLING,
                "fused_sample_tl/v4096_s1_r1",
            ),
        ];
        for (flags, variant) in variants {
            let reject = (flags & super::FUSED_SAMPLE_DO_REJECT_SAMPLING) != 0;
            let mut a = Arena::new(4 * total_q * vocab * 4 + (1 << 18));
            let p_logits = a.push(&logits);
            let p_logprobs = a.push(&vec![0.0f32; total_q * vocab]);
            let p_lse = a.push(&vec![0.0f32; total_q * 2]);
            let p_temps = a.push(&temperatures);
            let p_top_p = a.push(&top_p);
            let p_top_k = a.push(&top_k);
            let p_positions = a.push(&positions);
            let p_seeds = a.push(&seeds);
            let p_verify = a.push(&verify);
            let p_uniforms = a.push(&uniforms);
            let p_candidates = a.push(&vec![0i32; total_q]);
            // last_nextn_token_logprobs is a *log-probability* pool: -inf makes
            // accept_lp = min(target - draft, 0) = 0, so the accept decision is
            // forced and the draft-corrected residual is exactly 2^31.
            let p_pool = a.push(&vec![f32::NEG_INFINITY; total_q * vocab]);
            let p_mtp = a.push(&mtp_rows);
            let p_last_ids = a.push(&last_ids);
            let p_accept = a.push(&vec![0u8; total_q]);
            let p_draft = a.push(&vec![0.0f32; total_q]);
            let p_probs = a.push(&vec![0.0f32; total_q]);

            let mut t_logits = t2(p_logits, total_q as i64, vocab as i64, vocab as i64, dtype::F32);
            let mut t_logprobs =
                t2(p_logprobs, total_q as i64, vocab as i64, vocab as i64, dtype::F32);
            let mut t_lse = t1(p_lse, (total_q * 2) as i64, dtype::F32);
            let t_temps = t1(p_temps, total_q as i64, dtype::F32);
            let t_top_p = t1(p_top_p, total_q as i64, dtype::F32);
            let t_top_k = t1(p_top_k, total_q as i64, dtype::I32);
            let t_positions = t1(p_positions, total_q as i64, dtype::I32);
            let t_seeds = t1(p_seeds, (total_q * 8) as i64, dtype::U8);
            let t_verify = t1(p_verify, total_q as i64, dtype::U8);
            let t_uniforms = t1(p_uniforms, 64, dtype::U8);
            let mut t_candidates = t1(p_candidates, total_q as i64, dtype::I32);
            let t_pool = t2(p_pool, total_q as i64, vocab as i64, vocab as i64, dtype::F32);
            let t_mtp = t1(p_mtp, total_q as i64, dtype::I32);
            let t_last_ids = t1(p_last_ids, total_q as i64, dtype::I32);
            let mut t_accept = t1(p_accept, total_q as i64, dtype::U8);
            let mut t_draft = t1(p_draft, total_q as i64, dtype::F32);
            let mut t_probs = t1(p_probs, total_q as i64, dtype::F32);

            let mut args = ffi::FusedSampleArgs {
                logits: &t_logits,
                temperatures: &t_temps,
                top_p: &t_top_p,
                top_k: &t_top_k,
                sample_positions: &t_positions,
                seq_seeds: &t_seeds,
                is_verify: &t_verify,
                logprobs: &mut t_logprobs,
                candidate_token_ids: &mut t_candidates,
                last_nextn_token_logprobs: core::ptr::null(),
                mtp_info_read_rows: core::ptr::null(),
                last_next_n_token_ids: core::ptr::null(),
                accept_result_verify: core::ptr::null_mut(),
                draft_selected_logprobs: core::ptr::null_mut(),
                accept_probs: core::ptr::null_mut(),
                lse_workspace: &mut t_lse,
                rng_uniforms: &t_uniforms,
                vocab_size: vocab as i32,
                seed_offset: 0,
                flags,
                rng_draws: 8,
            };
            if reject {
                args.last_nextn_token_logprobs = &t_pool;
                args.mtp_info_read_rows = &t_mtp;
                args.last_next_n_token_ids = &t_last_ids;
                args.accept_result_verify = &mut t_accept;
                args.draft_selected_logprobs = &mut t_draft;
                args.accept_probs = &mut t_probs;
            }
            let code = unsafe { ffi::d41f_fused_sample_impl(&args, crate::stream::entry_or_refuse("d41f_fused_sample_impl")) };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            assert_variant(variant);
            let mut device_lse = vec![0.0f32; total_q * 2];
            let mut device_logprobs = vec![0.0f32; total_q * vocab];
            let mut device_candidates = vec![0i32; total_q];
            a.get(p_lse, &mut device_lse);
            a.get(p_logprobs, &mut device_logprobs);
            a.get(p_candidates, &mut device_candidates);

            let mut oracle_lse = vec![0.0f32; total_q * 2];
            let mut oracle_logprobs = logprobs_seed.clone();
            let mut oracle_candidates = vec![0i32; total_q];
            let mut oracle_accept = vec![0u8; total_q];
            let mut oracle_draft = vec![0.0f32; total_q];
            let mut oracle_probs = vec![0.0f32; total_q];
            let mut oracle_candidates_t = t1(oracle_candidates.as_mut_ptr().cast(),
                                            total_q as i64, dtype::I32);
            let h_logits = t2(logits.as_ptr() as *mut c_void, total_q as i64, vocab as i64,
                              vocab as i64, dtype::F32);
            let mut h_logprobs = t2(oracle_logprobs.as_mut_ptr().cast(), total_q as i64,
                                    vocab as i64, vocab as i64, dtype::F32);
            let mut h_lse = t1(oracle_lse.as_mut_ptr().cast(), (total_q * 2) as i64, dtype::F32);
            let h_temps = t1(temperatures.as_ptr() as *mut c_void, total_q as i64, dtype::F32);
            let h_top_p = t1(top_p.as_ptr() as *mut c_void, total_q as i64, dtype::F32);
            let h_top_k = t1(top_k.as_ptr() as *mut c_void, total_q as i64, dtype::I32);
            let h_positions = t1(positions.as_ptr() as *mut c_void, total_q as i64, dtype::I32);
            let h_seeds = t1(seeds.as_ptr() as *mut c_void, (total_q * 8) as i64, dtype::U8);
            let h_verify = t1(verify.as_ptr() as *mut c_void, total_q as i64, dtype::U8);
            let h_uniforms = t1(uniforms.as_ptr() as *mut c_void, 64, dtype::U8);
            let h_pool_values = vec![f32::NEG_INFINITY; total_q * vocab];
            let h_pool = t2(h_pool_values.as_ptr() as *mut c_void, total_q as i64, vocab as i64,
                            vocab as i64, dtype::F32);
            let h_mtp = t1(mtp_rows.as_ptr() as *mut c_void, total_q as i64, dtype::I32);
            let h_last_ids = t1(last_ids.as_ptr() as *mut c_void, total_q as i64, dtype::I32);
            let mut h_accept = t1(oracle_accept.as_mut_ptr().cast(), total_q as i64, dtype::U8);
            let mut h_draft = t1(oracle_draft.as_mut_ptr().cast(), total_q as i64, dtype::F32);
            let mut h_probs = t1(oracle_probs.as_mut_ptr().cast(), total_q as i64, dtype::F32);
            let mut h_args = ffi::FusedSampleArgs {
                logits: &h_logits,
                temperatures: &h_temps,
                top_p: &h_top_p,
                top_k: &h_top_k,
                sample_positions: &h_positions,
                seq_seeds: &h_seeds,
                is_verify: &h_verify,
                logprobs: &mut h_logprobs,
                candidate_token_ids: &mut oracle_candidates_t,
                last_nextn_token_logprobs: core::ptr::null(),
                mtp_info_read_rows: core::ptr::null(),
                last_next_n_token_ids: core::ptr::null(),
                accept_result_verify: core::ptr::null_mut(),
                draft_selected_logprobs: core::ptr::null_mut(),
                accept_probs: core::ptr::null_mut(),
                lse_workspace: &mut h_lse,
                rng_uniforms: &h_uniforms,
                vocab_size: vocab as i32,
                seed_offset: 0,
                flags,
                rng_draws: 8,
            };
            if reject {
                h_args.last_nextn_token_logprobs = &h_pool;
                h_args.mtp_info_read_rows = &h_mtp;
                h_args.last_next_n_token_ids = &h_last_ids;
                h_args.accept_result_verify = &mut h_accept;
                h_args.draft_selected_logprobs = &mut h_draft;
                h_args.accept_probs = &mut h_probs;
            }
            let code = unsafe { ffi::d41f_fused_sample_ref(&h_args, crate::stream::entry_or_refuse("d41f_fused_sample_ref")) };
            assert_eq!(code, status::OK, "ref {variant}: {}", crate::last_error());
            assert_same_bytes("lse_workspace", &image(&device_lse), &image(&oracle_lse));
            assert_same_bytes("logprobs", &image(&device_logprobs), &image(&oracle_logprobs));
            // A one-hot row's CDF interval covers every draw, so the sampled column
            // does not depend on which RNG produced the draw. The s0_r0 variant does
            // not sample at all and leaves candidate_token_ids untouched.
            if flags & super::FUSED_SAMPLE_DO_SAMPLE != 0 {
                assert_same_bytes(
                    "candidate_token_ids",
                    &image(&device_candidates),
                    &image(&oracle_candidates),
                );
                assert_eq!(device_candidates[0], hot[0] as i32);
                assert_eq!(device_candidates[1], hot[1] as i32);
            }
        }
    }
}

/// Fixture validity for the CUDA parity module, checkable without a GPU.
///
/// `_ref` validates values the launcher cannot read (seeds, positions, the RNG
/// bookkeeping) and its arithmetic is the parity target, so the exact fixture of
/// `cuda_parity::cuda_parity_fused_sample` is asserted here against the oracle in
/// the sandbox. A failure prints the oracle's rejection verbatim; the value
/// assertions pin the property the device comparison relies on (one finite logit
/// per row makes the LSE exact and the sampled column RNG-independent). Keep this
/// in lockstep with the parity module.
#[cfg(test)]
mod fixture_check {
    use core::ffi::c_void;

    use ds41f_sys::abi::{dtype, status, Tensor};

    use super::ffi;

    fn t1(ptr: *mut c_void, len: i64, code: i32) -> Tensor {
        Tensor { data: ptr, shape: [len, 0, 0, 0], stride: [1, 0, 0, 0], ndim: 1, dtype: code }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, row_stride: i64, code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [row_stride, 1, 0, 0],
            ndim: 2,
            dtype: code,
        }
    }

    fn bits(value: f32) -> u32 {
        value.to_bits()
    }

    const VOCAB: usize = 4096;

    #[test]
    fn fused_sample_parity_fixture_is_accepted_by_the_oracle() {
        let (total_q, vocab) = (2usize, VOCAB);
        let hot = [7usize, 4000usize];
        let mut logits = vec![f32::NEG_INFINITY; total_q * vocab];
        for row in 0..total_q {
            logits[row * vocab + hot[row]] = 1.0;
        }
        // The pool holds *log-probabilities*; -inf everywhere forces the accept
        // path (accept_lp = min(0 - (-inf), 0) = 0) and makes the draft-corrected
        // residual exactly 2^31, so no output depends on the sampled uniform.
        let pool = vec![f32::NEG_INFINITY; total_q * vocab];
        let temperatures = [1.0f32, 1.0];
        let top_p = [1.0f32, 1.0];
        // 4096 == vocab_size deactivates the mask, so the kernel writes the full
        // log-softmax exactly like the oracle (a smaller top_k masks logprobs).
        let top_k = [VOCAB as i32, VOCAB as i32];
        let positions = [0i32, 0];
        let seeds = [0u64, 0u64];
        let verify = [1u8, 1u8];
        let uniforms = [0u64; 8];
        let mtp_rows = [0i32, 1];
        let last_ids = [hot[0] as i32, hot[1] as i32];
        let flags_list = [
            (0u32, "s0_r0"),
            (super::FUSED_SAMPLE_DO_SAMPLE, "s1_r0"),
            (
                super::FUSED_SAMPLE_DO_SAMPLE | super::FUSED_SAMPLE_DO_REJECT_SAMPLING,
                "s1_r1",
            ),
        ];
        for (flags, label) in flags_list {
            let reject = (flags & super::FUSED_SAMPLE_DO_REJECT_SAMPLING) != 0;
            let mut logprobs = vec![f32::NAN; total_q * vocab];
            let mut lse = vec![f32::NAN; total_q * 2];
            let mut candidates = vec![-1i32; total_q];
            let mut accept = vec![0u8; total_q];
            let mut draft = vec![f32::NAN; total_q];
            let mut probs = vec![f32::NAN; total_q];
            let h_logits = t2(logits.as_ptr() as *mut c_void, total_q as i64, vocab as i64,
                              vocab as i64, dtype::F32);
            let mut h_logprobs = t2(logprobs.as_mut_ptr().cast(), total_q as i64, vocab as i64,
                                    vocab as i64, dtype::F32);
            let mut h_lse = t1(lse.as_mut_ptr().cast(), (total_q * 2) as i64, dtype::F32);
            let h_temps = t1(temperatures.as_ptr() as *mut c_void, total_q as i64, dtype::F32);
            let h_top_p = t1(top_p.as_ptr() as *mut c_void, total_q as i64, dtype::F32);
            let h_top_k = t1(top_k.as_ptr() as *mut c_void, total_q as i64, dtype::I32);
            let h_positions = t1(positions.as_ptr() as *mut c_void, total_q as i64, dtype::I32);
            let h_seeds = t1(seeds.as_ptr() as *mut c_void, (total_q * 8) as i64, dtype::U8);
            let h_verify = t1(verify.as_ptr() as *mut c_void, total_q as i64, dtype::U8);
            let h_uniforms = t1(uniforms.as_ptr() as *mut c_void, 64, dtype::U8);
            let h_pool = t2(pool.as_ptr() as *mut c_void, total_q as i64, vocab as i64,
                            vocab as i64, dtype::F32);
            let h_mtp = t1(mtp_rows.as_ptr() as *mut c_void, total_q as i64, dtype::I32);
            let h_last_ids = t1(last_ids.as_ptr() as *mut c_void, total_q as i64, dtype::I32);
            let mut h_accept = t1(accept.as_mut_ptr().cast(), total_q as i64, dtype::U8);
            let mut h_draft = t1(draft.as_mut_ptr().cast(), total_q as i64, dtype::F32);
            let mut h_probs = t1(probs.as_mut_ptr().cast(), total_q as i64, dtype::F32);
            let mut h_candidates = t1(candidates.as_mut_ptr().cast(), total_q as i64, dtype::I32);
            let mut args = ffi::FusedSampleArgs {
                logits: &h_logits,
                temperatures: &h_temps,
                top_p: &h_top_p,
                top_k: &h_top_k,
                sample_positions: &h_positions,
                seq_seeds: &h_seeds,
                is_verify: &h_verify,
                logprobs: &mut h_logprobs,
                candidate_token_ids: &mut h_candidates,
                last_nextn_token_logprobs: core::ptr::null(),
                mtp_info_read_rows: core::ptr::null(),
                last_next_n_token_ids: core::ptr::null(),
                accept_result_verify: core::ptr::null_mut(),
                draft_selected_logprobs: core::ptr::null_mut(),
                accept_probs: core::ptr::null_mut(),
                lse_workspace: &mut h_lse,
                rng_uniforms: &h_uniforms,
                vocab_size: vocab as i32,
                seed_offset: 0,
                flags,
                rng_draws: 8,
            };
            if reject {
                args.last_nextn_token_logprobs = &h_pool;
                args.mtp_info_read_rows = &h_mtp;
                args.last_next_n_token_ids = &h_last_ids;
                args.accept_result_verify = &mut h_accept;
                args.draft_selected_logprobs = &mut h_draft;
                args.accept_probs = &mut h_probs;
            }
            let code = unsafe { ffi::d41f_fused_sample_ref(&args, core::ptr::null_mut()) };
            assert_eq!(code, status::OK, "{label}: oracle rejects the fixture: {}",
                       crate::last_error());
            for row in 0..total_q {
                assert_eq!(bits(lse[row * 2]), 0x8000_0000u32,
                           "{label}: row {row} lse0 is {:e} (expected -0.0)", lse[row * 2]);
                assert_eq!(lse[row * 2 + 1], -1.0f32, "{label}: row {row} lse1");
                for col in 0..vocab {
                    let want = if col == hot[row] { 0.0f32 } else { f32::NEG_INFINITY };
                    let got = logprobs[row * vocab + col];
                    assert_eq!(bits(got), bits(want),
                               "{label}: logprobs[{row}, {col}] = {got:e}");
                }
                if flags & super::FUSED_SAMPLE_DO_SAMPLE != 0 {
                    assert_eq!(candidates[row], hot[row] as i32, "{label}: candidate {row}");
                }
            }
            if reject {
                for row in 0..total_q {
                    assert_eq!(accept[row], 1, "{label}: accept flag {row}");
                    assert_eq!(bits(probs[row]), 0u32, "{label}: accept_probs {row}");
                    assert_eq!(bits(draft[row]), 0xff80_0000u32,
                               "{label}: draft_selected_logprobs {row}");
                }
            }
        }
    }
}
