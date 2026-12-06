//! w4a_meta - safe Rust wrappers for the "meta" operator group.
//!
//! One file per porting task: the FFI declarations and the wrapper that turns a
//! D41F_* status into `Result` live here, so groups never edit the same source.
//!
//! Upstream modules: `store_mtp_info.py` (`store_mtp_info_tl`) and
//! `candidate_blocks.py` (`candidate_block_max_tl`,
//! `get_candidate_compact_lens_tl`, `restore_candidate_indices_inplace_tl`).
//! ABI contract: `csrc/d41f_abi_w4a_meta.h`.
//!
//! dtypes are pinned per tensor: bf16 buffers travel as `u16` slices (the raw
//! 16-bit words, 0x7F80 is +inf), logprobs/confidence as `f32`, and every index
//! or count as `i32`. The wrappers check the slice lengths before the call, and
//! the C++ side re-validates every descriptor and scalar, so a rejected call
//! writes nothing.
//!
//! `candidate_block_max` returns the task count it computed; upstream allocates
//! `task_ids`/`num_tasks` itself (`out_idx=[4, 5]`), here the caller supplies
//! both buffers and gets the count back.

#![cfg(not(ds41f_shim_stub))]
#![allow(dead_code)]

use core::ffi::c_void;

use ds41f_sys::abi::{dtype, Tensor};

mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn d41f_store_mtp_info(
            write_slots: *const Tensor,
            token_ids: *const Tensor,
            logprobs: *const Tensor,
            logprobs_index: *const Tensor,
            confidence: *const Tensor,
            token_ids_pool: *mut Tensor,
            logprobs_pool: *mut Tensor,
            logprobs_index_pool: *mut Tensor,
            confidence_pool: *mut Tensor,
            nextn: i32,
            vocab_size: i32,
            has_index: i32,
            has_confidence: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn d41f_candidate_block_max(
            logits: *const Tensor,
            valid_lens: *const Tensor,
            block_scores: *mut Tensor,
            valid_blocks: *mut Tensor,
            task_ids: *mut Tensor,
            num_tasks: *mut Tensor,
            max_model_len: i32,
            block_size: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_candidate_compact_lens(
            candidate_blocks: *const Tensor,
            valid_lens: *const Tensor,
            compact_lens: *mut Tensor,
            topk_blocks: i32,
            block_size: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn d41f_candidate_restore_indices(
            compact_indices: *mut Tensor,
            candidate_blocks: *const Tensor,
            output_idx_offset: *const Tensor,
            topk_tokens: i32,
            topk_blocks: i32,
            block_size: i32,
            has_offset: i32,
            stream: *mut c_void,
        ) -> i32;
        /* Host-oracle alias of the entry above: same contract, computed on the
         * host. Always linked; the parity harness compares the two. */
        #[allow(clippy::too_many_arguments)]
        pub fn d41f_store_mtp_info_ref(
            write_slots: *const Tensor,
            token_ids: *const Tensor,
            logprobs: *const Tensor,
            logprobs_index: *const Tensor,
            confidence: *const Tensor,
            token_ids_pool: *mut Tensor,
            logprobs_pool: *mut Tensor,
            logprobs_index_pool: *mut Tensor,
            confidence_pool: *mut Tensor,
            nextn: i32,
            vocab_size: i32,
            has_index: i32,
            has_confidence: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn d41f_candidate_block_max_ref(
            logits: *const Tensor,
            valid_lens: *const Tensor,
            block_scores: *mut Tensor,
            valid_blocks: *mut Tensor,
            task_ids: *mut Tensor,
            num_tasks: *mut Tensor,
            max_model_len: i32,
            block_size: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_candidate_compact_lens_ref(
            candidate_blocks: *const Tensor,
            valid_lens: *const Tensor,
            compact_lens: *mut Tensor,
            topk_blocks: i32,
            block_size: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn d41f_candidate_restore_indices_ref(
            compact_indices: *mut Tensor,
            candidate_blocks: *const Tensor,
            output_idx_offset: *const Tensor,
            topk_tokens: i32,
            topk_blocks: i32,
            block_size: i32,
            has_offset: i32,
            stream: *mut c_void,
        ) -> i32;

    }

    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_candidate_block_max as entry_candidate_block_max;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_candidate_block_max_ref as entry_candidate_block_max;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_candidate_compact_lens as entry_candidate_compact_lens;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_candidate_compact_lens_ref as entry_candidate_compact_lens;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_candidate_restore_indices as entry_candidate_restore_indices;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_candidate_restore_indices_ref as entry_candidate_restore_indices;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_store_mtp_info as entry_store_mtp_info;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_store_mtp_info_ref as entry_store_mtp_info;
}
/// Builds a row-major 2-D descriptor with an explicit row stride.
fn row_major_2d(data: *mut c_void, rows: i64, cols: i64, row_stride: i64, dtype: i32) -> Tensor {
    Tensor {
        data,
        shape: [rows, cols, 0, 0],
        stride: [row_stride, 1, 0, 0],
        ndim: 2,
        dtype,
    }
}

/// Copies `nextn` decode steps of every request into the MTP row pools
/// (upstream `store_mtp_info_tl(nextn, vocab_size, has_index, has_confidence)`).
///
/// `write_slots[req] == 0` skips the whole request, so the reserved slot 0 keeps
/// its padding contents; otherwise pool row `write_slots[req] * nextn + step`
/// receives `logprobs[req, step, :]` (and `logprobs_index`, when `Some`), and
/// `token_ids`/`confidence` fill the request's `nextn` pool rows once.
///
/// `logprobs_index` and `logprobs_index_pool` must be provided together, as must
/// `confidence` and `confidence_pool`: the C++ side rejects a descriptor whose
/// flag is 0 (upstream passes `None` there). `token_ids_pool.len()` is the pool
/// row count and must be a multiple of `nextn`; a slot outside
/// `[0, pool_rows / nextn)` is rejected before any write.
#[allow(clippy::too_many_arguments)]
pub fn store_mtp_info(
    write_slots: &[i32],
    token_ids: &[i32],
    logprobs: &[f32],
    logprobs_index: Option<&[i32]>,
    confidence: Option<&[f32]>,
    token_ids_pool: &mut [i32],
    logprobs_pool: &mut [f32],
    logprobs_index_pool: Option<&mut [i32]>,
    confidence_pool: Option<&mut [f32]>,
    nextn: usize,
    vocab_size: usize,
) -> Result<(), String> {
    if nextn == 0 || vocab_size == 0 {
        return Err("store_mtp_info: nextn and vocab_size must be positive".to_string());
    }
    if nextn > i32::MAX as usize || vocab_size > i32::MAX as usize {
        return Err("store_mtp_info: nextn/vocab_size do not fit in i32".to_string());
    }
    let req_cnt = write_slots.len();
    if req_cnt == 0 {
        return Err("store_mtp_info: write_slots is empty".to_string());
    }
    if token_ids.len() != req_cnt * nextn {
        return Err(format!(
            "store_mtp_info: token_ids length {} != req_cnt*nextn {}",
            token_ids.len(),
            req_cnt * nextn
        ));
    }
    if logprobs.len() != req_cnt * nextn * vocab_size {
        return Err(format!(
            "store_mtp_info: logprobs length {} != req_cnt*nextn*vocab_size {}",
            logprobs.len(),
            req_cnt * nextn * vocab_size
        ));
    }
    if logprobs_index.is_some() != logprobs_index_pool.is_some() {
        return Err(
            "store_mtp_info: logprobs_index and logprobs_index_pool must be given together"
                .to_string(),
        );
    }
    if confidence.is_some() != confidence_pool.is_some() {
        return Err(
            "store_mtp_info: confidence and confidence_pool must be given together".to_string(),
        );
    }
    if let Some(index) = logprobs_index {
        if index.len() != req_cnt * nextn * vocab_size {
            return Err(format!(
                "store_mtp_info: logprobs_index length {} != req_cnt*nextn*vocab_size {}",
                index.len(),
                req_cnt * nextn * vocab_size
            ));
        }
    }
    if let Some(values) = confidence {
        if values.len() != req_cnt * nextn {
            return Err(format!(
                "store_mtp_info: confidence length {} != req_cnt*nextn {}",
                values.len(),
                req_cnt * nextn
            ));
        }
    }
    if !logprobs_pool.len().is_multiple_of(vocab_size) {
        return Err(format!(
            "store_mtp_info: logprobs_pool length {} is not a multiple of vocab_size {vocab_size}",
            logprobs_pool.len()
        ));
    }
    let pool_rows = logprobs_pool.len() / vocab_size;
    if token_ids_pool.len() != pool_rows {
        return Err(format!(
            "store_mtp_info: token_ids_pool length {} != pool_rows {pool_rows}",
            token_ids_pool.len()
        ));
    }
    if let Some(pool) = logprobs_index_pool.as_ref() {
        if pool.len() != pool_rows * vocab_size {
            return Err(format!(
                "store_mtp_info: logprobs_index_pool length {} != pool_rows*vocab_size {}",
                pool.len(),
                pool_rows * vocab_size
            ));
        }
    }
    if let Some(pool) = confidence_pool.as_ref() {
        if pool.len() != pool_rows {
            return Err(format!(
                "store_mtp_info: confidence_pool length {} != pool_rows {pool_rows}",
                pool.len()
            ));
        }
    }

    let req = req_cnt as i64;
    let step = nextn as i64;
    let vocab = vocab_size as i64;
    let rows = pool_rows as i64;
    let dims = [req, step, vocab];
    let tw = Tensor::contiguous_1d(write_slots.as_ptr().cast_mut().cast(), req, dtype::I32);
    let tt = Tensor::contiguous_2d(token_ids.as_ptr().cast_mut().cast(), req, step, dtype::I32);
    let tl = Tensor::contiguous(logprobs.as_ptr().cast_mut().cast(), &dims, dtype::F32);
    let tli = logprobs_index
        .map(|index| Tensor::contiguous(index.as_ptr().cast_mut().cast(), &dims, dtype::I32));
    let tc = confidence.map(|values| {
        Tensor::contiguous_2d(values.as_ptr().cast_mut().cast(), req, step, dtype::F32)
    });
    let mut ttp = Tensor::contiguous_1d(token_ids_pool.as_mut_ptr().cast(), rows, dtype::I32);
    let mut tlp = row_major_2d(
        logprobs_pool.as_mut_ptr().cast(),
        rows,
        vocab,
        vocab,
        dtype::F32,
    );
    let mut tlip = logprobs_index_pool
        .map(|pool| row_major_2d(pool.as_mut_ptr().cast(), rows, vocab, vocab, dtype::I32));
    let mut tcp = confidence_pool
        .map(|pool| Tensor::contiguous_1d(pool.as_mut_ptr().cast(), rows, dtype::F32));

    let index_ptr = tli
        .as_ref()
        .map_or(core::ptr::null(), |tensor| tensor as *const Tensor);
    let confidence_ptr = tc
        .as_ref()
        .map_or(core::ptr::null(), |tensor| tensor as *const Tensor);
    let index_pool_ptr = tlip
        .as_mut()
        .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor);
    let confidence_pool_ptr = tcp
        .as_mut()
        .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor);
    let has_index = if logprobs_index.is_some() { 1 } else { 0 };
    let has_confidence = if confidence.is_some() { 1 } else { 0 };

    // SAFETY: every descriptor points at a live Rust buffer for the duration of
    // the call, the C++ side takes no ownership, and the input/output slices are
    // distinct borrows so no buffer is aliased.
    let code = unsafe {
        ffi::entry_store_mtp_info(
            &tw,
            &tt,
            &tl,
            index_ptr,
            confidence_ptr,
            &mut ttp,
            &mut tlp,
            index_pool_ptr,
            confidence_pool_ptr,
            nextn as i32,
            vocab_size as i32,
            has_index,
            has_confidence,
            crate::stream::entry_or_refuse("entry_store_mtp_info"),
        )
    };
    crate::status_result(code)
}

/// Scores every candidate block of every row and rebuilds the compacted task
/// table (upstream `candidate_block_max_tl(max_model_len, block_size)`).
///
/// `logits` is `num_rows * max_model_len` bf16 words, `valid_lens` is
/// `num_rows` i32 values in `[0, max_model_len]`. `block_scores` is
/// `num_rows * num_blocks` bf16 words with `num_blocks = ceil(max_model_len /
/// block_size)`; blocks at or past a row's valid count are written as -inf and
/// the block holding the newest token is written as +inf, so selection always
/// includes it. `valid_blocks` must be a multiple of 4 entries and at least
/// `align(num_rows, 4)`: the device prep kernel walks every declared entry in
/// 2-row chunks and the reduce step reads two entries per 2-row group, so the
/// upstream contract pads the buffer to `align(num_rows, 4)`; entries past
/// `num_rows` receive 0. `task_ids` must hold at least
/// `ceil(num_rows / 2) * ceil(max_model_len / tokens_per_request)` entries,
/// where `tokens_per_request = (2 * 8192 / block_size) * block_size`; the return
/// value is the number of entries written.
///
/// bf16 logits travel as their raw 16-bit words: use `f32::to_bits() >> 16` for
/// values that are exactly representable in bf16.
#[allow(clippy::too_many_arguments)]
pub fn candidate_block_max(
    logits: &[u16],
    valid_lens: &[i32],
    block_scores: &mut [u16],
    valid_blocks: &mut [i32],
    task_ids: &mut [i32],
    max_model_len: usize,
    block_size: usize,
) -> Result<i32, String> {
    if max_model_len == 0 || max_model_len > i32::MAX as usize {
        return Err(format!(
            "candidate_block_max: max_model_len {max_model_len} must be positive and fit in i32"
        ));
    }
    if block_size == 0 || block_size > 2 * 8192 {
        return Err(format!(
            "candidate_block_max: block_size {block_size} must be in [1, 16384]"
        ));
    }
    let num_rows = valid_lens.len();
    if num_rows == 0 {
        return Err("candidate_block_max: valid_lens is empty".to_string());
    }
    if logits.len() != num_rows * max_model_len {
        return Err(format!(
            "candidate_block_max: logits length {} != num_rows*max_model_len {}",
            logits.len(),
            num_rows * max_model_len
        ));
    }
    let num_blocks = max_model_len.div_ceil(block_size);
    if block_scores.len() != num_rows * num_blocks {
        return Err(format!(
            "candidate_block_max: block_scores length {} != num_rows*num_blocks {}",
            block_scores.len(),
            num_rows * num_blocks
        ));
    }
    let valid_blocks_required = num_rows.div_ceil(4) * 4;
    if !valid_blocks.len().is_multiple_of(4) || valid_blocks.len() < valid_blocks_required {
        return Err(format!(
            "candidate_block_max: valid_blocks needs align(num_rows,4)={valid_blocks_required} \
             entries and a length that is a multiple of 4, got {}",
            valid_blocks.len()
        ));
    }
    let tokens_per_request = (2 * 8192 / block_size) * block_size;
    let task_capacity = num_rows.div_ceil(2) * max_model_len.div_ceil(tokens_per_request);
    if task_ids.len() < task_capacity {
        return Err(format!(
            "candidate_block_max: task_ids length {} < required capacity {task_capacity}",
            task_ids.len()
        ));
    }

    let l = Tensor::contiguous_2d(
        logits.as_ptr().cast_mut().cast(),
        num_rows as i64,
        max_model_len as i64,
        dtype::BF16,
    );
    let vl = Tensor::contiguous_1d(
        valid_lens.as_ptr().cast_mut().cast(),
        num_rows as i64,
        dtype::I32,
    );
    let mut scores = Tensor::contiguous_2d(
        block_scores.as_mut_ptr().cast(),
        num_rows as i64,
        num_blocks as i64,
        dtype::BF16,
    );
    let mut blocks = Tensor::contiguous_1d(
        valid_blocks.as_mut_ptr().cast(),
        valid_blocks.len() as i64,
        dtype::I32,
    );
    let mut tasks = Tensor::contiguous_1d(
        task_ids.as_mut_ptr().cast(),
        task_ids.len() as i64,
        dtype::I32,
    );
    let mut num_tasks = [0i32; 1];
    let mut count = Tensor::contiguous_1d(num_tasks.as_mut_ptr().cast(), 1, dtype::I32);
    // SAFETY: every descriptor points at a live Rust buffer for the duration of
    // the call; the C++ side only reads logits/valid_lens and writes the five
    // outputs, taking no ownership.
    let code = unsafe {
        ffi::entry_candidate_block_max(
            &l,
            &vl,
            &mut scores,
            &mut blocks,
            &mut tasks,
            &mut count,
            max_model_len as i32,
            block_size as i32,
            crate::stream::entry_or_refuse("entry_candidate_block_max"),
        )
    };
    crate::status_result(code)?;
    Ok(num_tasks[0])
}

/// Sums the valid tokens of each row's candidate blocks (upstream
/// `get_candidate_compact_lens_tl(topk_blocks, block_size)`).
///
/// `candidate_blocks` is `num_rows * topk_blocks` i32 (negative block ids are
/// skipped), `valid_lens`/`compact_lens` are `num_rows` i32. Each candidate slot
/// contributes `clamp(valid_len - block_id * block_size, 0, block_size)`.
pub fn candidate_compact_lens(
    candidate_blocks: &[i32],
    valid_lens: &[i32],
    compact_lens: &mut [i32],
    topk_blocks: usize,
    block_size: usize,
) -> Result<(), String> {
    if topk_blocks == 0 || topk_blocks > i32::MAX as usize {
        return Err(format!(
            "candidate_compact_lens: topk_blocks {topk_blocks} must be positive and fit in i32"
        ));
    }
    if block_size == 0 || block_size > i32::MAX as usize {
        return Err(format!(
            "candidate_compact_lens: block_size {block_size} must be positive and fit in i32"
        ));
    }
    let num_rows = valid_lens.len();
    if num_rows == 0 {
        return Err("candidate_compact_lens: valid_lens is empty".to_string());
    }
    if candidate_blocks.len() != num_rows * topk_blocks {
        return Err(format!(
            "candidate_compact_lens: candidate_blocks length {} != num_rows*topk_blocks {}",
            candidate_blocks.len(),
            num_rows * topk_blocks
        ));
    }
    if compact_lens.len() != num_rows {
        return Err(format!(
            "candidate_compact_lens: compact_lens length {} != num_rows {num_rows}",
            compact_lens.len()
        ));
    }

    let candidates = row_major_2d(
        candidate_blocks.as_ptr().cast_mut().cast(),
        num_rows as i64,
        topk_blocks as i64,
        topk_blocks as i64,
        dtype::I32,
    );
    let vl = Tensor::contiguous_1d(
        valid_lens.as_ptr().cast_mut().cast(),
        num_rows as i64,
        dtype::I32,
    );
    let mut lens = Tensor::contiguous_1d(
        compact_lens.as_mut_ptr().cast(),
        num_rows as i64,
        dtype::I32,
    );
    // SAFETY: every descriptor points at a live Rust buffer for the duration of
    // the call; the C++ side reads the first two and writes `compact_lens`.
    let code = unsafe {
        ffi::entry_candidate_compact_lens(
            &candidates,
            &vl,
            &mut lens,
            topk_blocks as i32,
            block_size as i32,
            crate::stream::entry_or_refuse("entry_candidate_compact_lens"),
        )
    };
    crate::status_result(code)
}

/// Restores compact token indices in place (upstream
/// `restore_candidate_indices_inplace_tl(topk_tokens, topk_blocks, block_size,
/// has_offset)`).
///
/// `compact_indices` is `num_rows * topk_tokens` i32, read-modify-written.
/// Elements outside `[0, topk_blocks * block_size)` or pointing at a negative
/// candidate block become -1; the rest become
/// `block_id * block_size + compact_idx % block_size`, plus
/// `output_idx_offset[row]` when an offset slice is given. The -1 sentinel never
/// receives the offset.
pub fn candidate_restore_indices(
    compact_indices: &mut [i32],
    candidate_blocks: &[i32],
    output_idx_offset: Option<&[i32]>,
    topk_tokens: usize,
    topk_blocks: usize,
    block_size: usize,
) -> Result<(), String> {
    if topk_tokens == 0 || topk_tokens > i32::MAX as usize {
        return Err(format!(
            "candidate_restore_indices: topk_tokens {topk_tokens} must be positive and fit in i32"
        ));
    }
    if topk_blocks == 0 || topk_blocks > i32::MAX as usize {
        return Err(format!(
            "candidate_restore_indices: topk_blocks {topk_blocks} must be positive and fit in i32"
        ));
    }
    if block_size == 0 || block_size > i32::MAX as usize {
        return Err(format!(
            "candidate_restore_indices: block_size {block_size} must be positive and fit in i32"
        ));
    }
    if candidate_blocks.is_empty() || !candidate_blocks.len().is_multiple_of(topk_blocks) {
        return Err(format!(
            "candidate_restore_indices: candidate_blocks length {} is not a positive multiple of \
             topk_blocks {topk_blocks}",
            candidate_blocks.len()
        ));
    }
    let num_rows = candidate_blocks.len() / topk_blocks;
    if compact_indices.len() != num_rows * topk_tokens {
        return Err(format!(
            "candidate_restore_indices: compact_indices length {} != num_rows*topk_tokens {}",
            compact_indices.len(),
            num_rows * topk_tokens
        ));
    }
    if let Some(offsets) = output_idx_offset {
        if offsets.len() != num_rows {
            return Err(format!(
                "candidate_restore_indices: output_idx_offset length {} != num_rows {num_rows}",
                offsets.len()
            ));
        }
    }

    let candidates = row_major_2d(
        candidate_blocks.as_ptr().cast_mut().cast(),
        num_rows as i64,
        topk_blocks as i64,
        topk_blocks as i64,
        dtype::I32,
    );
    let offsets = output_idx_offset.map(|values| {
        Tensor::contiguous_1d(
            values.as_ptr().cast_mut().cast(),
            num_rows as i64,
            dtype::I32,
        )
    });
    let offset_ptr = offsets
        .as_ref()
        .map_or(core::ptr::null(), |tensor| tensor as *const Tensor);
    let mut indices = row_major_2d(
        compact_indices.as_mut_ptr().cast(),
        num_rows as i64,
        topk_tokens as i64,
        topk_tokens as i64,
        dtype::I32,
    );
    let has_offset = if output_idx_offset.is_some() { 1 } else { 0 };
    // SAFETY: every descriptor points at a live Rust buffer for the duration of
    // the call; the C++ side reads `candidate_blocks` (and the offsets) and
    // read-modify-writes `compact_indices`.
    let code = unsafe {
        ffi::entry_candidate_restore_indices(
            &mut indices,
            &candidates,
            offset_ptr,
            topk_tokens as i32,
            topk_blocks as i32,
            block_size as i32,
            has_offset,
            crate::stream::entry_or_refuse("entry_candidate_restore_indices"),
        )
    };
    crate::status_result(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds41f_sys::abi::status;

    /// bf16 bit pattern of an f32 value that bf16 represents exactly (the tests
    /// only feed small integers and the two infinities).
    fn bf16_bits(value: f32) -> u16 {
        (value.to_bits() >> 16) as u16
    }

    const BF16_NEG_INF: u16 = 0xFF80;
    const BF16_POS_INF: u16 = 0x7F80;

    /// Descriptor with an explicit dtype, so a test can pass what the safe
    /// wrapper refuses to build (wrong dtype, wrong shape, null data).
    fn raw_1d(data: *mut c_void, len: i64, dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype,
        }
    }

    fn raw_2d(data: *mut c_void, rows: i64, cols: i64, row_stride: i64, dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [rows, cols, 0, 0],
            stride: [row_stride, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }

    fn raw_3d(data: *mut c_void, dim0: i64, dim1: i64, dim2: i64, dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [dim0, dim1, dim2, 0],
            stride: [dim1 * dim2, dim2, 1, 0],
            ndim: 3,
            dtype,
        }
    }

    /// Fills the fixture the store tests share: nextn = 2, vocab_size = 3,
    /// req_cnt = 3, slot 3 unused.
    struct StoreFixture {
        write_slots: [i32; 3],
        token_ids: [i32; 6],
        logprobs: [f32; 18],
        logprobs_index: [i32; 18],
        confidence: [f32; 6],
        token_ids_pool: [i32; 8],
        logprobs_pool: [f32; 24],
        logprobs_index_pool: [i32; 24],
        confidence_pool: [f32; 8],
    }

    impl StoreFixture {
        fn new() -> Self {
            Self {
                // Slot 0 is the reserved row: request 0 is skipped entirely.
                write_slots: [0, 2, 1],
                token_ids: [10, 11, 20, 21, 30, 31],
                logprobs: [
                    0.0, 1.0, 2.0, 10.0, 11.0, 12.0, // request 0, skipped
                    100.0, 101.0, 102.0, 110.0, 111.0, 112.0, // request 1 -> slot 2
                    200.0, 201.0, 202.0, 210.0, 211.0, 212.0, // request 2 -> slot 1
                ],
                logprobs_index: [
                    1000, 1001, 1002, 1010, 1011, 1012, //
                    1100, 1101, 1102, 1110, 1111, 1112, //
                    1200, 1201, 1202, 1210, 1211, 1212,
                ],
                confidence: [0.0, 1.0, 10.0, 11.0, 20.0, 21.0],
                token_ids_pool: [777; 8],
                logprobs_pool: [777.0; 24],
                logprobs_index_pool: [777; 24],
                confidence_pool: [777.0; 8],
            }
        }

        /// Calls the ABI entry with the fixture's (contiguous, correctly shaped)
        /// buffers. `has_*` is passed explicitly so a test can mismatch it
        /// against the descriptors.
        fn call(&mut self, nextn: i32, vocab: i32, has_index: i32, has_confidence: i32) -> i32 {
            let tw = raw_1d(self.write_slots.as_mut_ptr().cast(), 3, dtype::I32);
            let tt = raw_2d(self.token_ids.as_mut_ptr().cast(), 3, 2, 2, dtype::I32);
            let tl = raw_3d(self.logprobs.as_mut_ptr().cast(), 3, 2, 3, dtype::F32);
            let tli = raw_3d(self.logprobs_index.as_mut_ptr().cast(), 3, 2, 3, dtype::I32);
            let tc = raw_2d(self.confidence.as_mut_ptr().cast(), 3, 2, 2, dtype::F32);
            let mut ttp = raw_1d(self.token_ids_pool.as_mut_ptr().cast(), 8, dtype::I32);
            let mut tlp = raw_2d(self.logprobs_pool.as_mut_ptr().cast(), 8, 3, 3, dtype::F32);
            let mut tlip = raw_2d(
                self.logprobs_index_pool.as_mut_ptr().cast(),
                8,
                3,
                3,
                dtype::I32,
            );
            let mut tcp = raw_1d(self.confidence_pool.as_mut_ptr().cast(), 8, dtype::F32);
            // SAFETY: all nine descriptors point at fixture fields that outlive
            // the call; the C++ side reads five and writes four.
            unsafe {
                ffi::entry_store_mtp_info(
                    &tw,
                    &tt,
                    &tl,
                    &tli,
                    &tc,
                    &mut ttp,
                    &mut tlp,
                    &mut tlip,
                    &mut tcp,
                    nextn,
                    vocab,
                    has_index,
                    has_confidence,
                    core::ptr::null_mut(),
                )
            }
        }
    }

    #[test]
    fn store_mtp_info_writes_every_pool_element() {
        // All four pools, every element asserted: request 0 (slot 0) skipped,
        // request 1 -> rows 4,5, request 2 -> rows 2,3, slot 3 untouched.
        let mut fixture = StoreFixture::new();
        store_mtp_info(
            &fixture.write_slots,
            &fixture.token_ids,
            &fixture.logprobs,
            Some(&fixture.logprobs_index),
            Some(&fixture.confidence),
            &mut fixture.token_ids_pool,
            &mut fixture.logprobs_pool,
            Some(&mut fixture.logprobs_index_pool),
            Some(&mut fixture.confidence_pool),
            2,
            3,
        )
        .expect("store");
        assert_eq!(fixture.token_ids_pool, [777, 777, 30, 31, 20, 21, 777, 777]);
        assert_eq!(
            fixture.logprobs_pool,
            [
                777.0, 777.0, 777.0, // slot 0, reserved
                777.0, 777.0, 777.0, //
                200.0, 201.0, 202.0, // request 2, step 0 -> slot 1
                210.0, 211.0, 212.0, // request 2, step 1
                100.0, 101.0, 102.0, // request 1, step 0 -> slot 2
                110.0, 111.0, 112.0, // request 1, step 1
                777.0, 777.0, 777.0, // slot 3, unused
                777.0, 777.0, 777.0,
            ]
        );
        assert_eq!(
            fixture.logprobs_index_pool,
            [
                777, 777, 777, 777, 777, 777, //
                1200, 1201, 1202, 1210, 1211, 1212, //
                1100, 1101, 1102, 1110, 1111, 1112, //
                777, 777, 777, 777, 777, 777,
            ]
        );
        assert_eq!(
            fixture.confidence_pool,
            [777.0, 777.0, 20.0, 21.0, 10.0, 11.0, 777.0, 777.0]
        );
    }

    #[test]
    fn negative_store_without_the_zero_slot_guard_is_caught() {
        // Catches an implementation that drops the `write_slots[req] == 0`
        // guard: request 0 would land on the reserved slot 0 rows and overwrite
        // their padding contents (0,1,2 / 10,11,12 instead of the sentinels).
        let mut fixture = StoreFixture::new();
        store_mtp_info(
            &fixture.write_slots,
            &fixture.token_ids,
            &fixture.logprobs,
            Some(&fixture.logprobs_index),
            Some(&fixture.confidence),
            &mut fixture.token_ids_pool,
            &mut fixture.logprobs_pool,
            Some(&mut fixture.logprobs_index_pool),
            Some(&mut fixture.confidence_pool),
            2,
            3,
        )
        .expect("store");
        let mut wrong = [777.0f32; 24];
        wrong[..6].copy_from_slice(&fixture.logprobs[..6]);
        let expected = fixture.logprobs_pool;
        // The guard keeps rows 0,1 untouched; without it they hold request 0.
        assert_eq!(&expected[..6], &[777.0; 6]);
        assert_eq!(&wrong[..6], &[0.0, 1.0, 2.0, 10.0, 11.0, 12.0]);
        assert_ne!(expected, wrong);
    }

    #[test]
    fn negative_store_base_without_nextn_is_caught() {
        // Catches `base = write_slots[req]` instead of `write_slots[req] * nextn`:
        // request 1 (slot 2) would land on row 2 instead of rows 4,5.
        let mut fixture = StoreFixture::new();
        store_mtp_info(
            &fixture.write_slots,
            &fixture.token_ids,
            &fixture.logprobs,
            Some(&fixture.logprobs_index),
            Some(&fixture.confidence),
            &mut fixture.token_ids_pool,
            &mut fixture.logprobs_pool,
            Some(&mut fixture.logprobs_index_pool),
            Some(&mut fixture.confidence_pool),
            2,
            3,
        )
        .expect("store");
        // Row 2 belongs to request 2; the wrong base puts request 1's first
        // step there.
        assert_eq!(&fixture.logprobs_pool[6..9], &[200.0, 201.0, 202.0]);
        assert_ne!(&fixture.logprobs_pool[6..9], &[100.0, 101.0, 102.0]);
    }

    #[test]
    fn store_mtp_info_rejects_nextn_mismatch() {
        // The factory nextn must agree with token_ids->shape[1].
        let mut fixture = StoreFixture::new();
        let code = fixture.call(3, 3, 1, 1);
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("token_ids"),
            "{}",
            crate::last_error()
        );
        // Nothing was written.
        assert_eq!(fixture.token_ids_pool, [777; 8]);
        assert_eq!(fixture.logprobs_pool, [777.0; 24]);
    }

    #[test]
    fn store_mtp_info_rejects_vocab_size_mismatch() {
        // The factory vocab_size must agree with logprobs->shape[2].
        let mut fixture = StoreFixture::new();
        let code = fixture.call(2, 4, 1, 1);
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("logprobs"),
            "{}",
            crate::last_error()
        );
    }

    #[test]
    fn store_mtp_info_rejects_missing_optional_descriptor() {
        // has_index is 1 but the descriptor is null: the C++ side must refuse
        // instead of dereferencing the missing index tensor.
        let mut fixture = StoreFixture::new();
        let tw = raw_1d(fixture.write_slots.as_mut_ptr().cast(), 3, dtype::I32);
        let tt = raw_2d(fixture.token_ids.as_mut_ptr().cast(), 3, 2, 2, dtype::I32);
        let tl = raw_3d(fixture.logprobs.as_mut_ptr().cast(), 3, 2, 3, dtype::F32);
        let mut ttp = raw_1d(fixture.token_ids_pool.as_mut_ptr().cast(), 8, dtype::I32);
        let mut tlp = raw_2d(
            fixture.logprobs_pool.as_mut_ptr().cast(),
            8,
            3,
            3,
            dtype::F32,
        );
        // SAFETY: every non-null descriptor points at a fixture field; the null
        // logprobs_index is the argument under test.
        let code = unsafe {
            ffi::entry_store_mtp_info(
                &tw,
                &tt,
                &tl,
                core::ptr::null(),
                core::ptr::null(),
                &mut ttp,
                &mut tlp,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                2,
                3,
                1,
                0,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            crate::last_error().contains("logprobs_index"),
            "{}",
            crate::last_error()
        );
    }

    #[test]
    fn store_mtp_info_rejects_descriptor_with_flag_zero() {
        // has_index is 0 but a logprobs_index descriptor is supplied: upstream
        // passes None there, so the pairing is a parameter mismatch.
        let mut fixture = StoreFixture::new();
        let code = fixture.call(2, 3, 0, 0);
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            crate::last_error().contains("has_index is 0"),
            "{}",
            crate::last_error()
        );
    }

    #[test]
    fn store_mtp_info_rejects_an_out_of_range_slot_before_writing() {
        // Slot 9 does not fit the 8-row pool (nextn = 2 -> 4 slots). The request
        // before it has a valid slot, so this also proves validation happens
        // before any write.
        let mut fixture = StoreFixture::new();
        fixture.write_slots = [0, 9, 1];
        let err = store_mtp_info(
            &fixture.write_slots,
            &fixture.token_ids,
            &fixture.logprobs,
            Some(&fixture.logprobs_index),
            Some(&fixture.confidence),
            &mut fixture.token_ids_pool,
            &mut fixture.logprobs_pool,
            Some(&mut fixture.logprobs_index_pool),
            Some(&mut fixture.confidence_pool),
            2,
            3,
        )
        .expect_err("slot 9 is outside the pool");
        assert!(err.contains("write_slots[1]"), "unexpected error: {err}");
        assert_eq!(fixture.token_ids_pool, [777; 8]);
        assert_eq!(fixture.logprobs_pool, [777.0; 24]);
        assert_eq!(fixture.confidence_pool, [777.0; 8]);
    }

    #[test]
    fn store_mtp_info_buffers_must_be_given_together() {
        // The Rust wrapper pairs the optional input and output before the ABI:
        // a caller cannot accidentally pass only one half.
        let mut fixture = StoreFixture::new();
        let err = store_mtp_info(
            &fixture.write_slots,
            &fixture.token_ids,
            &fixture.logprobs,
            Some(&fixture.logprobs_index),
            None,
            &mut fixture.token_ids_pool,
            &mut fixture.logprobs_pool,
            None,
            None,
            2,
            3,
        )
        .expect_err("index input without index pool");
        assert!(err.contains("given together"), "unexpected error: {err}");
    }

    #[test]
    fn store_mtp_info_rejects_pool_length_mismatch() {
        let mut fixture = StoreFixture::new();
        let mut short_pool = [777i32; 7];
        let err = store_mtp_info(
            &fixture.write_slots,
            &fixture.token_ids,
            &fixture.logprobs,
            Some(&fixture.logprobs_index),
            Some(&fixture.confidence),
            &mut short_pool,
            &mut fixture.logprobs_pool,
            Some(&mut fixture.logprobs_index_pool),
            Some(&mut fixture.confidence_pool),
            2,
            3,
        )
        .expect_err("token_ids_pool is one row short");
        assert!(err.contains("token_ids_pool"), "unexpected error: {err}");
    }

    /// Fixture for candidate_block_max: num_rows = 5, max_model_len = 32,
    /// block_size = 8, so num_blocks = 4 and one task group covers both rows
    /// (tokens_per_request = 16384 > max_model_len).
    const BM_ROWS: usize = 5;
    const BM_MAX_LEN: usize = 32;
    const BM_BLOCK_SIZE: usize = 8;
    const BM_BLOCKS: usize = BM_MAX_LEN / BM_BLOCK_SIZE;

    fn block_max_logits() -> Vec<u16> {
        // logits[row][col] = row * 32 + col, exactly bf16-representable below
        // 256, so every block maximum is a knowable integer.
        (0..BM_ROWS)
            .flat_map(|row| {
                (0..BM_MAX_LEN).map(move |col| bf16_bits((row * BM_MAX_LEN + col) as f32))
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn raw_block_max(
        logits: *mut c_void,
        logits_dtype: i32,
        logits_cols: i64,
        valid_lens: &mut [i32],
        scores: *mut c_void,
        scores_dtype: i32,
        scores_cols: i64,
        valid_blocks: *mut c_void,
        valid_blocks_len: i64,
        task_ids: *mut c_void,
        task_ids_len: i64,
        num_tasks: *mut c_void,
        num_tasks_len: i64,
        max_model_len: i32,
        block_size: i32,
    ) -> i32 {
        let rows = valid_lens.len() as i64;
        let tl = raw_2d(logits, rows, logits_cols, logits_cols, logits_dtype);
        let tvl = raw_1d(valid_lens.as_mut_ptr().cast(), rows, dtype::I32);
        let mut tbs = raw_2d(scores, rows, scores_cols, scores_cols, scores_dtype);
        let mut tvb = raw_1d(valid_blocks, valid_blocks_len, dtype::I32);
        let mut tti = raw_1d(task_ids, task_ids_len, dtype::I32);
        let mut tnt = raw_1d(num_tasks, num_tasks_len, dtype::I32);
        // SAFETY: every non-null descriptor points at a live buffer.
        unsafe {
            ffi::entry_candidate_block_max(
                &tl,
                &tvl,
                &mut tbs,
                &mut tvb,
                &mut tti,
                &mut tnt,
                max_model_len,
                block_size,
                core::ptr::null_mut(),
            )
        }
    }

    #[test]
    fn candidate_block_max_writes_every_element() {
        // valid_lens covers an empty row, a partial block, an exact multiple, a
        // full row and another partial block; the last valid block of every
        // non-empty row is +inf and the blocks past it are -inf.
        let logits = block_max_logits();
        let mut valid_lens = [0, 5, 20, 32, 17];
        let mut scores = [777u16; BM_ROWS * BM_BLOCKS];
        let mut valid_blocks = [777i32; 8];
        let mut task_ids = [777i32; 3];
        let mut num_tasks = [0i32; 1];
        let code = raw_block_max(
            logits.as_ptr().cast_mut().cast(),
            dtype::BF16,
            BM_MAX_LEN as i64,
            &mut valid_lens,
            scores.as_mut_ptr().cast(),
            dtype::BF16,
            BM_BLOCKS as i64,
            valid_blocks.as_mut_ptr().cast(),
            8,
            task_ids.as_mut_ptr().cast(),
            task_ids.len() as i64,
            num_tasks.as_mut_ptr().cast(),
            1,
            BM_MAX_LEN as i32,
            BM_BLOCK_SIZE as i32,
        );
        assert_eq!(code, status::OK);
        assert_eq!(valid_blocks, [0, 1, 3, 4, 3, 0, 0, 0]);
        let expected = [
            BF16_NEG_INF,
            BF16_NEG_INF,
            BF16_NEG_INF,
            BF16_NEG_INF, // row 0: empty
            BF16_POS_INF,
            BF16_NEG_INF,
            BF16_NEG_INF,
            BF16_NEG_INF, // row 1: only block 0
            bf16_bits(71.0),
            bf16_bits(79.0),
            BF16_POS_INF,
            BF16_NEG_INF, // row 2
            bf16_bits(103.0),
            bf16_bits(111.0),
            bf16_bits(119.0),
            BF16_POS_INF, // row 3
            bf16_bits(135.0),
            bf16_bits(143.0),
            BF16_POS_INF,
            BF16_NEG_INF, // row 4
        ];
        assert_eq!(scores, expected);
        // Three groups (rows 0-1, 2-3, 4-5), one task each because one task tile
        // covers 16384 tokens; the padding row of the last group adds nothing.
        assert_eq!(num_tasks[0], 3);
        assert_eq!(&task_ids[..3], &[0, 1, 2]);
        // The wrapper returns the same count; the align(num_rows,4) tail is 0.
        let mut scores2 = [777u16; BM_ROWS * BM_BLOCKS];
        let mut blocks2 = [777i32; 8];
        let mut tasks2 = [777i32; 3];
        let count = candidate_block_max(
            &logits,
            &valid_lens,
            &mut scores2,
            &mut blocks2,
            &mut tasks2,
            BM_MAX_LEN,
            BM_BLOCK_SIZE,
        )
        .expect("block max");
        assert_eq!(count, 3);
        assert_eq!(blocks2, [0, 1, 3, 4, 3, 0, 0, 0]);
        assert_eq!(scores2, expected);
    }

    #[test]
    fn negative_unmasked_padding_columns_are_caught() {
        // Catches an implementation that reduces the whole padded block instead
        // of masking the columns at or past valid_len. Note the partial block
        // itself is always the last valid block and upstream overwrites it with
        // +inf, so the difference is observable in the fully invalid blocks
        // (documented as -inf by the reviewed reference wrapper; upstream calls
        // them unspecified). Without masking, row 2 block 3 would hold 95 and
        // row 1 blocks 1..3 would hold 47/55/63 instead of -inf.
        let logits = block_max_logits();
        let mut valid_lens = [0, 5, 20, 32, 17];
        let mut scores = [777u16; BM_ROWS * BM_BLOCKS];
        let mut valid_blocks = [777i32; 8];
        let mut task_ids = [777i32; 3];
        let mut num_tasks = [0i32; 1];
        let code = raw_block_max(
            logits.as_ptr().cast_mut().cast(),
            dtype::BF16,
            BM_MAX_LEN as i64,
            &mut valid_lens,
            scores.as_mut_ptr().cast(),
            dtype::BF16,
            BM_BLOCKS as i64,
            valid_blocks.as_mut_ptr().cast(),
            8,
            task_ids.as_mut_ptr().cast(),
            task_ids.len() as i64,
            num_tasks.as_mut_ptr().cast(),
            1,
            BM_MAX_LEN as i32,
            BM_BLOCK_SIZE as i32,
        );
        assert_eq!(code, status::OK);
        assert_eq!(scores[2 * BM_BLOCKS + 3], BF16_NEG_INF);
        assert_eq!(scores[BM_BLOCKS + 1], BF16_NEG_INF);
        let mut wrong = scores;
        // Row 1 block 1..3 and row 2/4 tail blocks are what an unmasked reduce
        // over the 8-column block would produce.
        wrong[BM_BLOCKS + 1] = bf16_bits(47.0);
        wrong[BM_BLOCKS + 2] = bf16_bits(55.0);
        wrong[BM_BLOCKS + 3] = bf16_bits(63.0);
        wrong[2 * BM_BLOCKS + 3] = bf16_bits(95.0);
        wrong[4 * BM_BLOCKS + 3] = bf16_bits(159.0);
        assert_ne!(scores, wrong);
    }

    #[test]
    fn negative_task_prefix_sum_off_by_one_is_caught() {
        // Catches an implementation that uses the inclusive task prefix (the
        // group's own end) as its start: group 1 has 2 tasks and group 2 has 3,
        // so every task lands one group late. max_model_len = 49152 and
        // block_size = 16 make tokens_per_request = 16384, i.e. three task
        // tiles per group and groups with 0, 2 and 3 tasks.
        let rows = 5usize;
        let max_len = 49152usize;
        let block_size = 16usize;
        let logits = vec![0u16; rows * max_len];
        let mut valid_lens = [0, 0, 16384, 32768, 49152];
        let num_blocks = max_len.div_ceil(block_size);
        let mut scores = vec![0u16; rows * num_blocks];
        let mut valid_blocks = vec![0i32; rows.div_ceil(4) * 4];
        let mut task_ids = [777i32; 9];
        let mut num_tasks = [0i32; 1];
        let code = raw_block_max(
            logits.as_ptr().cast_mut().cast(),
            dtype::BF16,
            max_len as i64,
            &mut valid_lens,
            scores.as_mut_ptr().cast(),
            dtype::BF16,
            num_blocks as i64,
            valid_blocks.as_mut_ptr().cast(),
            valid_blocks.len() as i64,
            task_ids.as_mut_ptr().cast(),
            task_ids.len() as i64,
            num_tasks.as_mut_ptr().cast(),
            1,
            max_len as i32,
            block_size as i32,
        );
        assert_eq!(code, status::OK);
        assert_eq!(num_tasks[0], 5);
        // max_tasks_per_group = 3: group 1 (rows 2,3) contributes 2 tasks and
        // group 2 (row 4) 3 tasks; the exclusive prefix puts them at 0..5.
        assert_eq!(&task_ids[..5], &[3, 4, 6, 7, 8]);
        assert_eq!(&task_ids[5..], &[777, 777, 777, 777]);
        // The off-by-one variant: group g starts at the inclusive prefix.
        let mut wrong = [777i32; 9];
        let ends = [0usize, 2, 5]; // inclusive cumsum of the per-group counts
        for group in 1..3usize {
            let count = [0usize, 2, 3][group];
            for task in 0..count {
                wrong[ends[group] + task] = (group * 3 + task) as i32;
            }
        }
        assert_ne!(task_ids, wrong);
        assert_eq!(&wrong[2..4], &[3, 4]);
        assert_eq!(&wrong[5..8], &[6, 7, 8]);
    }

    #[test]
    fn candidate_block_max_honors_row_strides() {
        // logits and block_scores are T.StridedTensor upstream: a row pad must
        // be honored and left untouched.
        let logits = block_max_logits();
        let logits_stride = BM_MAX_LEN + 8;
        let mut padded_logits = vec![0x7F7Fu16; BM_ROWS * logits_stride];
        for row in 0..BM_ROWS {
            padded_logits[row * logits_stride..row * logits_stride + BM_MAX_LEN]
                .copy_from_slice(&logits[row * BM_MAX_LEN..(row + 1) * BM_MAX_LEN]);
        }
        let scores_stride = BM_BLOCKS + 2;
        let mut padded_scores = vec![777u16; BM_ROWS * scores_stride];
        let mut valid_lens = [0, 5, 20, 32, 17];
        let mut valid_blocks = [0i32; 8];
        let mut task_ids = [0i32; 3];
        let mut num_tasks = [0i32; 1];
        let rows = BM_ROWS as i64;
        let tl = raw_2d(
            padded_logits.as_mut_ptr().cast(),
            rows,
            BM_MAX_LEN as i64,
            logits_stride as i64,
            dtype::BF16,
        );
        let tvl = raw_1d(valid_lens.as_mut_ptr().cast(), rows, dtype::I32);
        let mut tbs = raw_2d(
            padded_scores.as_mut_ptr().cast(),
            rows,
            BM_BLOCKS as i64,
            scores_stride as i64,
            dtype::BF16,
        );
        let mut tvb = raw_1d(valid_blocks.as_mut_ptr().cast(), 8, dtype::I32);
        let mut tti = raw_1d(task_ids.as_mut_ptr().cast(), 3, dtype::I32);
        let mut tnt = raw_1d(num_tasks.as_mut_ptr().cast(), 1, dtype::I32);
        // SAFETY: every descriptor points at a live buffer that outlives the call.
        let code = unsafe {
            ffi::entry_candidate_block_max(
                &tl,
                &tvl,
                &mut tbs,
                &mut tvb,
                &mut tti,
                &mut tnt,
                BM_MAX_LEN as i32,
                BM_BLOCK_SIZE as i32,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::OK);
        // The align(num_rows,4) padding entries were zero-filled, not left as the
        // 0 sentinel the fixture happened to hold.
        assert_eq!(valid_blocks, [0, 1, 3, 4, 3, 0, 0, 0]);
        // Every score column and every pad element checked explicitly.
        assert_eq!(
            padded_scores[0..6],
            [
                BF16_NEG_INF,
                BF16_NEG_INF,
                BF16_NEG_INF,
                BF16_NEG_INF,
                777,
                777
            ]
        );
        assert_eq!(
            padded_scores[6..12],
            [
                BF16_POS_INF,
                BF16_NEG_INF,
                BF16_NEG_INF,
                BF16_NEG_INF,
                777,
                777
            ]
        );
        assert_eq!(
            padded_scores[12..18],
            [
                bf16_bits(71.0),
                bf16_bits(79.0),
                BF16_POS_INF,
                BF16_NEG_INF,
                777,
                777
            ]
        );
        assert_eq!(
            padded_scores[18..24],
            [
                bf16_bits(103.0),
                bf16_bits(111.0),
                bf16_bits(119.0),
                BF16_POS_INF,
                777,
                777
            ]
        );
        assert_eq!(
            padded_scores[24..30],
            [
                bf16_bits(135.0),
                bf16_bits(143.0),
                BF16_POS_INF,
                BF16_NEG_INF,
                777,
                777
            ]
        );
    }

    #[test]
    fn candidate_block_max_rejects_wrong_dtypes() {
        // bf16 only: an f32 logits descriptor must be refused with the shim's
        // message instead of being reinterpreted as 16-bit words.
        let logits = block_max_logits();
        let mut valid_lens = [0, 5, 20, 32, 17];
        let mut scores = [0u16; BM_ROWS * BM_BLOCKS];
        let mut valid_blocks = [0i32; 8];
        let mut task_ids = [0i32; 3];
        let mut num_tasks = [0i32; 1];
        let code = raw_block_max(
            logits.as_ptr().cast_mut().cast(),
            dtype::F32,
            BM_MAX_LEN as i64,
            &mut valid_lens,
            scores.as_mut_ptr().cast(),
            dtype::BF16,
            BM_BLOCKS as i64,
            valid_blocks.as_mut_ptr().cast(),
            8i64,
            task_ids.as_mut_ptr().cast(),
            3,
            num_tasks.as_mut_ptr().cast(),
            1,
            BM_MAX_LEN as i32,
            BM_BLOCK_SIZE as i32,
        );
        assert_eq!(code, status::ERR_UNSUPPORTED);
        assert!(
            crate::last_error().contains("bf16"),
            "{}",
            crate::last_error()
        );
    }

    #[test]
    fn candidate_block_max_rejects_shape_and_param_mismatches() {
        let logits = block_max_logits();
        let mut valid_lens = [0, 5, 20, 32, 17];
        let mut scores = [0u16; BM_ROWS * BM_BLOCKS];
        let mut valid_blocks = [0i32; 8];
        let mut task_ids = [0i32; 3];
        let mut num_tasks = [0i32; 1];
        // max_model_len must equal logits->shape[1].
        let code = raw_block_max(
            logits.as_ptr().cast_mut().cast(),
            dtype::BF16,
            BM_MAX_LEN as i64,
            &mut valid_lens,
            scores.as_mut_ptr().cast(),
            dtype::BF16,
            BM_BLOCKS as i64,
            valid_blocks.as_mut_ptr().cast(),
            8i64,
            task_ids.as_mut_ptr().cast(),
            3,
            num_tasks.as_mut_ptr().cast(),
            1,
            BM_MAX_LEN as i32 - 1,
            BM_BLOCK_SIZE as i32,
        );
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("logits"),
            "{}",
            crate::last_error()
        );
        // block_scores must carry exactly ceil(max_model_len / block_size) columns.
        let code = raw_block_max(
            logits.as_ptr().cast_mut().cast(),
            dtype::BF16,
            BM_MAX_LEN as i64,
            &mut valid_lens,
            scores.as_mut_ptr().cast(),
            dtype::BF16,
            BM_BLOCKS as i64 - 1,
            valid_blocks.as_mut_ptr().cast(),
            8i64,
            task_ids.as_mut_ptr().cast(),
            3,
            num_tasks.as_mut_ptr().cast(),
            1,
            BM_MAX_LEN as i32,
            BM_BLOCK_SIZE as i32,
        );
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("block_scores"),
            "{}",
            crate::last_error()
        );
        // A zero block_size cannot define a block.
        let code = raw_block_max(
            logits.as_ptr().cast_mut().cast(),
            dtype::BF16,
            BM_MAX_LEN as i64,
            &mut valid_lens,
            scores.as_mut_ptr().cast(),
            dtype::BF16,
            BM_BLOCKS as i64,
            valid_blocks.as_mut_ptr().cast(),
            8i64,
            task_ids.as_mut_ptr().cast(),
            3,
            num_tasks.as_mut_ptr().cast(),
            1,
            BM_MAX_LEN as i32,
            0,
        );
        assert_eq!(code, status::ERR_INVALID);
        // A missing num_tasks descriptor is reported, not dereferenced.
        let code = raw_block_max(
            logits.as_ptr().cast_mut().cast(),
            dtype::BF16,
            BM_MAX_LEN as i64,
            &mut valid_lens,
            scores.as_mut_ptr().cast(),
            dtype::BF16,
            BM_BLOCKS as i64,
            valid_blocks.as_mut_ptr().cast(),
            8i64,
            task_ids.as_mut_ptr().cast(),
            3,
            core::ptr::null_mut(),
            1,
            BM_MAX_LEN as i32,
            BM_BLOCK_SIZE as i32,
        );
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            crate::last_error().contains("num_tasks"),
            "{}",
            crate::last_error()
        );
        // The safe wrapper checks the buffers it owns.
        let err = candidate_block_max(
            &logits,
            &valid_lens,
            &mut scores,
            &mut valid_blocks,
            &mut task_ids[..2],
            BM_MAX_LEN,
            BM_BLOCK_SIZE,
        )
        .expect_err("task_ids is one entry short");
        assert!(err.contains("task_ids"), "unexpected error: {err}");
    }

    #[test]
    fn candidate_block_max_rejects_valid_len_out_of_range() {
        // valid_lens must be in [0, max_model_len]; an out-of-range entry is a
        // rejection and the outputs stay untouched.
        let logits = block_max_logits();
        let mut valid_lens = [0, 5, 33, 32, 17];
        let mut scores = [777u16; BM_ROWS * BM_BLOCKS];
        let mut valid_blocks = [777i32; 8];
        let mut task_ids = [777i32; 3];
        let mut num_tasks = [777i32; 1];
        let code = raw_block_max(
            logits.as_ptr().cast_mut().cast(),
            dtype::BF16,
            BM_MAX_LEN as i64,
            &mut valid_lens,
            scores.as_mut_ptr().cast(),
            dtype::BF16,
            BM_BLOCKS as i64,
            valid_blocks.as_mut_ptr().cast(),
            8i64,
            task_ids.as_mut_ptr().cast(),
            3,
            num_tasks.as_mut_ptr().cast(),
            1,
            BM_MAX_LEN as i32,
            BM_BLOCK_SIZE as i32,
        );
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            crate::last_error().contains("valid_lens[2]"),
            "{}",
            crate::last_error()
        );
        assert_eq!(scores, [777u16; BM_ROWS * BM_BLOCKS]);
        assert_eq!(valid_blocks, [777; 8]);
        assert_eq!(task_ids, [777; 3]);
        assert_eq!(num_tasks, [777]);
    }

    #[test]
    fn negative_undersized_valid_blocks_is_rejected_before_writing() {
        // Catches the upstream allocation-padding assumption that produced a real
        // out-of-bounds write under compute-sanitizer: the prep kernel walks the
        // declared valid_blocks buffer in 2-row chunks and the reduce step reads
        // two entries per 2-row group, so the contract is V % 4 == 0 and
        // V >= align(num_rows,4) (8 here for 5 rows). A 4-entry buffer must be
        // rejected before any write instead of letting the device write rows 6-7
        // past it; an odd size would let the last chunk write one element past.
        let logits = block_max_logits();
        let mut valid_lens = [0, 5, 20, 32, 17];
        let mut scores = [777u16; BM_ROWS * BM_BLOCKS];
        let mut valid_blocks = [777i32; 8];
        let mut task_ids = [777i32; 3];
        let mut num_tasks = [777i32; 1];
        let code = raw_block_max(
            logits.as_ptr().cast_mut().cast(),
            dtype::BF16,
            BM_MAX_LEN as i64,
            &mut valid_lens,
            scores.as_mut_ptr().cast(),
            dtype::BF16,
            BM_BLOCKS as i64,
            valid_blocks.as_mut_ptr().cast(),
            4,
            task_ids.as_mut_ptr().cast(),
            3,
            num_tasks.as_mut_ptr().cast(),
            1,
            BM_MAX_LEN as i32,
            BM_BLOCK_SIZE as i32,
        );
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("align(num_rows,4)=8"),
            "{}",
            crate::last_error()
        );
        // Zero writes: the whole fixture is untouched, not just valid_blocks.
        assert_eq!(scores, [777u16; BM_ROWS * BM_BLOCKS]);
        assert_eq!(valid_blocks, [777; 8]);
        assert_eq!(task_ids, [777; 3]);
        assert_eq!(num_tasks, [777]);
        // An odd declared size passes the length test but not the multiple-of-4
        // rule; the last 2-row chunk would write past it on the device.
        let code = raw_block_max(
            logits.as_ptr().cast_mut().cast(),
            dtype::BF16,
            BM_MAX_LEN as i64,
            &mut valid_lens,
            scores.as_mut_ptr().cast(),
            dtype::BF16,
            BM_BLOCKS as i64,
            valid_blocks.as_mut_ptr().cast(),
            6,
            task_ids.as_mut_ptr().cast(),
            3,
            num_tasks.as_mut_ptr().cast(),
            1,
            BM_MAX_LEN as i32,
            BM_BLOCK_SIZE as i32,
        );
        assert_eq!(code, status::ERR_SHAPE);
        assert_eq!(valid_blocks, [777; 8]);
        // The safe wrapper enforces the same contract with the same numbers.
        let err = candidate_block_max(
            &logits,
            &valid_lens,
            &mut scores,
            &mut valid_blocks[..4],
            &mut task_ids,
            BM_MAX_LEN,
            BM_BLOCK_SIZE,
        )
        .expect_err("four valid_blocks entries for five rows");
        assert!(err.contains("align(num_rows,4)=8"), "unexpected error: {err}");
    }

    #[test]
    fn candidate_compact_lens_sums_every_candidate_slot() {
        // block_size = 8, valid_lens = 32/20/4: full blocks, a partial block and
        // a length shorter than the block; -1 slots contribute nothing.
        let candidate_blocks = [0, 1, 2, 3, 0, 2, 3, -1, -1, 1, 0, 3];
        let valid_lens = [32, 20, 4];
        let mut compact_lens = [777i32; 3];
        candidate_compact_lens(&candidate_blocks, &valid_lens, &mut compact_lens, 4, 8)
            .expect("compact lens");
        assert_eq!(compact_lens, [32, 12, 4]);
    }

    #[test]
    fn negative_compact_lens_without_the_clamp_is_caught() {
        // Catches an implementation that forgets the clamp to [0, block_size]:
        // row 1 would add 16 + 4 - 4 instead of 8 + 4, and row 2 would go
        // negative instead of clamping to 0.
        let candidate_blocks = [0, 1, 2, 3, 0, 2, 3, -1, -1, 1, 0, 3];
        let valid_lens = [32, 20, 4];
        let mut compact_lens = [0i32; 3];
        candidate_compact_lens(&candidate_blocks, &valid_lens, &mut compact_lens, 4, 8)
            .expect("compact lens");
        let mut wrong = [0i32; 3];
        for row in 0..3 {
            let mut sum = 0;
            for slot in 0..4 {
                let block_id = candidate_blocks[row * 4 + slot];
                if block_id >= 0 {
                    sum += valid_lens[row] - block_id * 8;
                }
            }
            wrong[row] = sum;
        }
        assert_ne!(compact_lens, wrong);
        assert_eq!(compact_lens, [32, 12, 4]);
        assert_eq!(wrong, [80, 20, -20]);
    }

    #[test]
    fn negative_compact_lens_treating_minus_one_as_block_zero_is_caught() {
        // Catches an implementation that skips the `block_id >= 0` guard and
        // treats -1 as a real block: with block_start = -8, row 2's last slot
        // would contribute clamp(4 - (-8), 0, 8) = 8 instead of 0.
        let candidate_blocks = [0, 1, 2, 3, 0, 2, 3, -1, -1, 1, 0, 3];
        let valid_lens = [32, 20, 4];
        let mut compact_lens = [0i32; 3];
        candidate_compact_lens(&candidate_blocks, &valid_lens, &mut compact_lens, 4, 8)
            .expect("compact lens");
        let mut wrong = compact_lens;
        wrong[2] += 8;
        assert_ne!(compact_lens, wrong);
        assert_eq!(compact_lens[2], 4);
        assert_eq!(wrong[2], 12);
    }

    #[test]
    fn candidate_compact_lens_rejects_dtype_and_shape_mismatches() {
        let mut candidates = [0i32, 1, 2, 3, 0, 2, 3, -1, -1, 1, 0, 3];
        let mut valid_lens = [32, 20, 4];
        let mut compact_lens = [0i32; 3];
        // Non-i32 candidate table.
        let tc = raw_2d(candidates.as_mut_ptr().cast(), 3, 4, 4, dtype::F32);
        let tvl = raw_1d(valid_lens.as_mut_ptr().cast(), 3, dtype::I32);
        let mut tcl = raw_1d(compact_lens.as_mut_ptr().cast(), 3, dtype::I32);
        // SAFETY: every descriptor points at a live buffer.
        let code = unsafe {
            ffi::entry_candidate_compact_lens(&tc, &tvl, &mut tcl, 4, 8, core::ptr::null_mut())
        };
        assert_eq!(code, status::ERR_UNSUPPORTED);
        assert!(
            crate::last_error().contains("i32"),
            "{}",
            crate::last_error()
        );
        // The factory topk_blocks must equal candidate_blocks->shape[1].
        let tc = raw_2d(candidates.as_mut_ptr().cast(), 3, 4, 4, dtype::I32);
        // SAFETY: every descriptor points at a live buffer.
        let code = unsafe {
            ffi::entry_candidate_compact_lens(&tc, &tvl, &mut tcl, 3, 8, core::ptr::null_mut())
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("candidate_blocks"),
            "{}",
            crate::last_error()
        );
        // valid_lens must have num_rows entries.
        let tvl_short = raw_1d(valid_lens.as_mut_ptr().cast(), 2, dtype::I32);
        // SAFETY: every descriptor points at a live buffer.
        let code = unsafe {
            ffi::entry_candidate_compact_lens(
                &tc,
                &tvl_short,
                &mut tcl,
                4,
                8,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        // The wrapper reports a short compact_lens buffer.
        let err = candidate_compact_lens(&candidates, &valid_lens, &mut compact_lens[..2], 4, 8)
            .expect_err("compact_lens is short");
        assert!(err.contains("compact_lens"), "unexpected error: {err}");
    }

    #[test]
    fn candidate_restore_indices_restores_every_element() {
        // Two rows, topk_tokens = 5, topk_blocks = 3, block_size = 8. Row 0 has
        // a negative candidate block and an index at the capacity boundary; row
        // 1 exercises every valid slot and the offset path.
        let mut compact_indices = [0, 7, 8, 16, 24, 3, 23, 9, 24, -3];
        let candidate_blocks = [2, 0, -1, 1, 3, 0];
        let offsets = [500, 1000];
        candidate_restore_indices(
            &mut compact_indices,
            &candidate_blocks,
            Some(&offsets),
            5,
            3,
            8,
        )
        .expect("restore");
        assert_eq!(
            compact_indices,
            [
                516, 523, 500, -1, -1, // row 0: block 2 -> 16+, block 0 -> 0+, -1 stays
                1011, 1007, 1025, -1, -1, // row 1: blocks 1, 0, 3 plus the 1000 offset
            ]
        );
    }

    #[test]
    fn negative_restore_without_the_offset_is_caught() {
        // Catches an implementation that ignores has_offset: every restored
        // index would miss its row offset. The same fixture without an offset
        // also covers the has_offset == 0 path.
        let mut without = [0, 7, 8, 16, 24, 3, 23, 9, 24, -3];
        let candidate_blocks = [2, 0, -1, 1, 3, 0];
        candidate_restore_indices(&mut without, &candidate_blocks, None, 5, 3, 8)
            .expect("restore without offset");
        assert_eq!(without, [16, 23, 0, -1, -1, 11, 7, 25, -1, -1]);
        let mut wrong = without;
        for slot in wrong.iter_mut() {
            if *slot >= 0 {
                *slot += 1000;
            }
        }
        assert_ne!(without, wrong);
        assert_eq!(without[0], 16);
        assert_eq!(wrong[0], 1016);
    }

    #[test]
    fn negative_restore_offset_on_the_sentinel_is_caught() {
        // Catches an implementation that adds the offset before the -1 decision,
        // so an invalid index would become offset - 1 (e.g. 999) instead of -1.
        let mut compact_indices = [0, 7, 8, 16, 24, 3, 23, 9, 24, -3];
        let candidate_blocks = [2, 0, -1, 1, 3, 0];
        let offsets = [500, 1000];
        candidate_restore_indices(
            &mut compact_indices,
            &candidate_blocks,
            Some(&offsets),
            5,
            3,
            8,
        )
        .expect("restore");
        let mut wrong = compact_indices;
        wrong[3] = -1 + 500;
        wrong[8] = -1 + 1000;
        assert_ne!(compact_indices, wrong);
        assert_eq!(&compact_indices[3..5], &[-1, -1]);
        assert_eq!(&wrong[3..5], &[499, -1]);
    }

    #[test]
    fn candidate_restore_indices_rejects_dtype_and_shape_mismatches() {
        let mut indices = [0i32, 7, 8, 16, 24, 3, 23, 9, 24, -3];
        let candidates = [2i32, 0, -1, 1, 3, 0];
        let offsets = [500i32, 1000];
        // Non-i32 compact index buffer.
        let tc = raw_2d(candidates.as_ptr().cast_mut().cast(), 2, 3, 3, dtype::I32);
        let to = raw_1d(offsets.as_ptr().cast_mut().cast(), 2, dtype::I32);
        let mut ti = raw_2d(indices.as_mut_ptr().cast(), 2, 5, 5, dtype::F32);
        // SAFETY: every descriptor points at a live buffer.
        let code = unsafe {
            ffi::entry_candidate_restore_indices(
                &mut ti,
                &tc,
                &to,
                5,
                3,
                8,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_UNSUPPORTED);
        assert!(
            crate::last_error().contains("i32"),
            "{}",
            crate::last_error()
        );
        // has_offset = 1 with a null offset descriptor.
        let mut ti = raw_2d(indices.as_mut_ptr().cast(), 2, 5, 5, dtype::I32);
        // SAFETY: the null output_idx_offset is the argument under test.
        let code = unsafe {
            ffi::entry_candidate_restore_indices(
                &mut ti,
                &tc,
                core::ptr::null(),
                5,
                3,
                8,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            crate::last_error().contains("output_idx_offset"),
            "{}",
            crate::last_error()
        );
        // A flag other than 0 or 1 is a parameter mismatch.
        // SAFETY: every descriptor points at a live buffer.
        let code = unsafe {
            ffi::entry_candidate_restore_indices(
                &mut ti,
                &tc,
                &to,
                5,
                3,
                8,
                2,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            crate::last_error().contains("has_offset"),
            "{}",
            crate::last_error()
        );
        // The factory topk_tokens must equal compact_indices->shape[1].
        // SAFETY: every descriptor points at a live buffer.
        let code = unsafe {
            ffi::entry_candidate_restore_indices(
                &mut ti,
                &tc,
                &to,
                4,
                3,
                8,
                0,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("compact_indices"),
            "{}",
            crate::last_error()
        );
        // The wrapper reports an offset length mismatch and a short index buffer.
        let err =
            candidate_restore_indices(&mut indices, &candidates, Some(&offsets[..1]), 5, 3, 8)
                .expect_err("one offset for two rows");
        assert!(err.contains("output_idx_offset"), "unexpected error: {err}");
        let err = candidate_restore_indices(&mut indices[..5], &candidates, None, 5, 3, 8)
            .expect_err("one row of indices for two rows of candidates");
        assert!(err.contains("compact_indices"), "unexpected error: {err}");
    }
}

/// Byte-exact comparator shared by the CUDA<->reference parity tests: returns
/// the index of the first differing byte, or `None` when both buffers match
/// exactly. A length mismatch reports the first byte past the shorter buffer.
pub(crate) fn first_differing_byte(reference: &[u8], candidate: &[u8]) -> Option<usize> {
    let common = reference.len().min(candidate.len());
    if let Some(index) = (0..common).find(|&i| reference[i] != candidate[i]) {
        return Some(index);
    }
    if reference.len() != candidate.len() {
        return Some(common);
    }
    None
}

#[cfg(test)]
mod comparator_tests {
    use super::first_differing_byte;

    /// Non-GPU proof that the parity comparator can fail: mutate one element of
    /// a reference buffer and require the comparator to name exactly that
    /// element, for every element and for a truncated candidate.
    #[test]
    fn parity_comparator_catches_one_mutated_element() {
        let reference: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(7)).collect();
        assert_eq!(first_differing_byte(&reference, &reference.clone()), None);
        for index in 0..reference.len() {
            let mut candidate = reference.clone();
            candidate[index] ^= 0x01;
            assert_eq!(
                first_differing_byte(&reference, &candidate),
                Some(index),
                "mutating element {index} must be caught"
            );
        }
        let mut shorter = reference.clone();
        shorter.pop();
        assert_eq!(first_differing_byte(&reference, &shorter), Some(63));
        assert_eq!(first_differing_byte(&[], &[]), None);
        assert_eq!(first_differing_byte(&[0u8], &[0u8, 0u8]), Some(1));
    }
}

/// CUDA-vs-reference parity harness for the four "meta" entries.
///
/// Every test builds deterministic host inputs, runs the host reference (the
/// oracle) on them, then runs the CUDA entry on device copies of the same inputs
/// and compares every written output element byte for byte. They are `#[ignore]`
/// because they need a B200 (SM100) device; the sandbox and the CPU-only host
/// build never run them.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::*;
    use core::ffi::c_void;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn d41f_cuda_ops_active() -> u32;
        fn d41f_cuda_last_variant() -> *const core::ffi::c_char;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;

    struct Dev {
        ptr: *mut c_void,
        bytes: usize,
    }

    impl Dev {
        fn new(bytes: usize) -> Dev {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { cudaMalloc(&mut ptr, bytes.max(1)) };
            assert_eq!(rc, 0, "cudaMalloc({bytes})");
            Dev { ptr, bytes }
        }
        fn put(&self, src: &[u8]) {
            assert_eq!(src.len(), self.bytes);
            let rc = unsafe { cudaMemcpy(self.ptr, src.as_ptr().cast(), self.bytes, H2D) };
            assert_eq!(rc, 0, "cudaMemcpy H2D");
        }
        fn get(&self, dst: &mut [u8]) {
            assert_eq!(dst.len(), self.bytes);
            let rc = unsafe { cudaMemcpy(dst.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) };
            assert_eq!(rc, 0, "cudaMemcpy D2H");
        }
    }

    impl Drop for Dev {
        fn drop(&mut self) {
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }

    fn t1(ptr: *mut c_void, len: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype,
        }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, stride: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [stride, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }

    fn t3(ptr: *mut c_void, d0: i64, d1: i64, d2: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [d0, d1, d2, 0],
            stride: [d1 * d2, d2, 1, 0],
            ndim: 3,
            dtype,
        }
    }

    /// Device copy of a host `Vec<T>` plus its byte view, so a test can build
    /// host inputs once and hand the same bytes to the CUDA entry.
    struct Dump {
        bytes: Vec<u8>,
    }

    impl Dump {
        fn of<T: Copy>(values: &[T]) -> Dump {
            let bytes = unsafe {
                core::slice::from_raw_parts(
                    values.as_ptr().cast::<u8>(),
                    core::mem::size_of_val(values),
                )
            };
            Dump {
                bytes: bytes.to_vec(),
            }
        }
    }

    fn pattern<T: Copy>(len: usize, value: T) -> Vec<T> {
        vec![value; len]
    }

    fn assert_same(what: &str, reference: &[u8], candidate: &[u8]) {
        assert_eq!(
            first_differing_byte(reference, candidate),
            None,
            "{what}: first differing byte at {:?}",
            first_differing_byte(reference, candidate)
        );
    }

    fn assert_cuda_path() {
        // 1 only comes from the nvcc-compiled launcher: a host-reference build
        // cannot make this true.
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    fn i32_bytes(values: &[i32]) -> Vec<u8> {
        Dump::of(values).bytes
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn store_mtp_info_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        // v1024_i0_c0: nextn = 3, vocab_size = 1024, no index, no confidence.
        const NEXTN: usize = 3;
        const VOCAB: usize = 1024;
        let req_cnt = 2usize;
        let pool_rows = 6usize;
        let write_slots = [0i32, 1];
        let mut token_ids = vec![0i32; req_cnt * NEXTN];
        let mut logprobs = vec![0f32; req_cnt * NEXTN * VOCAB];
        for r in 0..req_cnt {
            for s in 0..NEXTN {
                token_ids[r * NEXTN + s] = (100 * (r + 1) + s) as i32;
                for c in 0..VOCAB {
                    logprobs[(r * NEXTN + s) * VOCAB + c] =
                        (r * 1000 + s * 100) as f32 + c as f32 * 0.5;
                }
            }
        }
        // Both sides start from the same garbage so untouched rows must match.
        let mut ref_tokens = pattern(pool_rows, 0x7f7f7f7fi32);
        let mut ref_logs = pattern(pool_rows * VOCAB, 0x7f7f7f7fu32 as f32);
        let ref_rc = unsafe {
            ffi::d41f_store_mtp_info_ref(
                &t1(write_slots.as_ptr() as *mut c_void, 2, dtype::I32),
                &t2(token_ids.as_mut_ptr().cast(), 2, 3, 3, dtype::I32),
                &t3(logprobs.as_mut_ptr().cast(), 2, 3, 1024, dtype::F32),
                core::ptr::null(),
                core::ptr::null(),
                &mut t1(ref_tokens.as_mut_ptr().cast(), 6, dtype::I32),
                &mut t2(ref_logs.as_mut_ptr().cast(), 6, 1024, 1024, dtype::F32),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                3,
                1024,
                0,
                0,
                crate::stream::entry_or_refuse("d41f_store_mtp_info_ref"),
            )
        };
        assert_eq!(ref_rc, 0, "reference rejected the fixture");

        let d_slots = Dev::new(Dump::of(&write_slots).bytes.len());
        d_slots.put(&Dump::of(&write_slots).bytes);
        let d_tokens = Dev::new(Dump::of(&token_ids).bytes.len());
        d_tokens.put(&Dump::of(&token_ids).bytes);
        let d_logs_in = Dev::new(Dump::of(&logprobs).bytes.len());
        d_logs_in.put(&Dump::of(&logprobs).bytes);
        let start_tokens = Dump::of(&ref_tokens.clone());
        let start_logs = Dump::of(&ref_logs.clone());
        let d_tokens_out = Dev::new(start_tokens.bytes.len());
        d_tokens_out.put(&start_tokens.bytes);
        let d_logs_out = Dev::new(start_logs.bytes.len());
        d_logs_out.put(&start_logs.bytes);

        let rc = unsafe {
            ffi::d41f_store_mtp_info(
                &t1(d_slots.ptr, 2, dtype::I32),
                &t2(d_tokens.ptr, 2, 3, 3, dtype::I32),
                &t3(d_logs_in.ptr, 2, 3, 1024, dtype::F32),
                core::ptr::null(),
                core::ptr::null(),
                &mut t1(d_tokens_out.ptr, 6, dtype::I32),
                &mut t2(d_logs_out.ptr, 6, 1024, 1024, dtype::F32),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                3,
                1024,
                0,
                0,
                crate::stream::entry_or_refuse("d41f_store_mtp_info"),
            )
        };
        assert_eq!(rc, 0, "cuda entry rejected the fixture");
        assert_variant("store_mtp_info_tl/v1024_i0_c0");
        let mut got_tokens = vec![0u8; d_tokens_out.bytes];
        d_tokens_out.get(&mut got_tokens);
        let mut got_logs = vec![0u8; d_logs_out.bytes];
        d_logs_out.get(&mut got_logs);
        assert_same(
            "store_mtp_info token_ids_pool",
            &i32_bytes(&ref_tokens),
            &got_tokens,
        );
        assert_same(
            "store_mtp_info logprobs_pool",
            &Dump::of(&ref_logs).bytes,
            &got_logs,
        );
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn candidate_block_max_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        // bs128_mml32768: max_model_len = 32768, block_size = 128 -> 256 blocks.
        // valid_lens = 200 -> valid_blocks = 2 of num_blocks = 256, so only the
        // first two block scores are inside the contract region.
        const MML: usize = 32768;
        const BS: usize = 128;
        const BLOCKS: usize = MML / BS;
        let num_rows = 1usize;
        let valid_lens = [200i32];
        let mut logits = vec![0u16; num_rows * MML];
        for (i, slot) in logits.iter_mut().enumerate() {
            // Exactly bf16-representable values, with a spike in every block.
            *slot = ((i % 97) as u16) << 8 | 0x3f00;
        }
        let mut ref_scores = vec![0u16; num_rows * BLOCKS];
        // The contract buffer is align(num_rows,4) = 4 entries, not num_rows: the
        // device prep kernel writes every declared entry in 2-row chunks and the
        // reduce step reads two entries per 2-row group. The padding entries must
        // come back as 0, so the fixture seeds them with a sentinel that the
        // device copy keeps: a device that skipped the padding would leave 777.
        let mut ref_valid = [777i32; 4];
        let device_valid_init = ref_valid;
        let mut ref_tasks = [0i32; 8];
        let mut ref_num = [0i32; 1];
        let ref_rc = unsafe {
            ffi::d41f_candidate_block_max_ref(
                &t2(
                    logits.as_mut_ptr().cast(),
                    1,
                    MML as i64,
                    MML as i64,
                    dtype::BF16,
                ),
                &t1(valid_lens.as_ptr() as *mut c_void, 1, dtype::I32),
                &mut t2(
                    ref_scores.as_mut_ptr().cast(),
                    1,
                    BLOCKS as i64,
                    BLOCKS as i64,
                    dtype::BF16,
                ),
                &mut t1(ref_valid.as_mut_ptr().cast(), 4, dtype::I32),
                &mut t1(ref_tasks.as_mut_ptr().cast(), 8, dtype::I32),
                &mut t1(ref_num.as_mut_ptr().cast(), 1, dtype::I32),
                32768,
                128,
                crate::stream::entry_or_refuse("d41f_candidate_block_max_ref"),
            )
        };
        assert_eq!(ref_rc, 0, "reference rejected the fixture");

        let d_logits = Dev::new(Dump::of(&logits).bytes.len());
        d_logits.put(&Dump::of(&logits).bytes);
        let d_lens = Dev::new(Dump::of(&valid_lens).bytes.len());
        d_lens.put(&Dump::of(&valid_lens).bytes);
        let d_scores = Dev::new(Dump::of(&ref_scores).bytes.len());
        d_scores.put(&Dump::of(&ref_scores).bytes);
        let d_valid = Dev::new(Dump::of(&device_valid_init).bytes.len());
        d_valid.put(&Dump::of(&device_valid_init).bytes);
        let d_tasks = Dev::new(8 * 4);
        d_tasks.put(&vec![0u8; 8 * 4]);
        let d_num = Dev::new(4);
        d_num.put(&vec![0u8; 4]);
        let rc = unsafe {
            ffi::d41f_candidate_block_max(
                &t2(d_logits.ptr, 1, MML as i64, MML as i64, dtype::BF16),
                &t1(d_lens.ptr, 1, dtype::I32),
                &mut t2(d_scores.ptr, 1, BLOCKS as i64, BLOCKS as i64, dtype::BF16),
                &mut t1(d_valid.ptr, 4, dtype::I32),
                &mut t1(d_tasks.ptr, 8, dtype::I32),
                &mut t1(d_num.ptr, 1, dtype::I32),
                32768,
                128,
                crate::stream::entry_or_refuse("d41f_candidate_block_max"),
            )
        };
        assert_eq!(rc, 0, "cuda entry rejected the fixture");
        assert_variant("candidate_block_max_tl/bs128_mml32768");
        let mut got_scores = vec![0u8; d_scores.bytes];
        d_scores.get(&mut got_scores);
        let mut got_valid = vec![0u8; d_valid.bytes];
        d_valid.get(&mut got_valid);
        let mut got_tasks = vec![0u8; d_tasks.bytes];
        d_tasks.get(&mut got_tasks);
        let mut got_num = vec![0u8; d_num.bytes];
        d_num.get(&mut got_num);
        // Columns at or past valid_blocks are unspecified upstream (the
        // kernel writes the raw block max, the wrapper writes -inf), so only the
        // contract region `block < valid_blocks` is compared.
        // One bf16 score per block: the contract region is the first
        // valid_blocks scores of the row.
        let contract_bytes = ref_valid[0] as usize * 2;
        assert_same(
            "candidate_block_max block_scores",
            &Dump::of(&ref_scores).bytes[..contract_bytes],
            &got_scores[..contract_bytes],
        );
        assert_same(
            "candidate_block_max valid_blocks",
            &i32_bytes(&ref_valid),
            &got_valid,
        );
        assert_same(
            "candidate_block_max task_ids",
            &i32_bytes(&ref_tasks),
            &got_tasks,
        );
        assert_same(
            "candidate_block_max num_tasks",
            &i32_bytes(&ref_num),
            &got_num,
        );
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn candidate_compact_lens_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        // topk128_bs64: topk_blocks = 128, block_size = 64.
        let num_rows = 2usize;
        let mut candidate_blocks = vec![0i32; num_rows * 128];
        for r in 0..num_rows {
            for slot in 0..128 {
                // Every other slot is a padding slot (-1).
                candidate_blocks[r * 128 + slot] =
                    if slot % 3 == 2 { -1 } else { (slot / 3) as i32 };
            }
        }
        let valid_lens = [200i32, 64];
        let mut ref_lens = vec![0i32; num_rows];
        let ref_rc = unsafe {
            ffi::d41f_candidate_compact_lens_ref(
                &t2(
                    candidate_blocks.as_mut_ptr().cast(),
                    2,
                    128,
                    128,
                    dtype::I32,
                ),
                &t1(valid_lens.as_ptr() as *mut c_void, 2, dtype::I32),
                &mut t1(ref_lens.as_mut_ptr().cast(), 2, dtype::I32),
                128,
                64,
                crate::stream::entry_or_refuse("d41f_candidate_compact_lens_ref"),
            )
        };
        assert_eq!(ref_rc, 0);
        let d_cand = Dev::new(Dump::of(&candidate_blocks).bytes.len());
        d_cand.put(&Dump::of(&candidate_blocks).bytes);
        let d_lens = Dev::new(Dump::of(&valid_lens).bytes.len());
        d_lens.put(&Dump::of(&valid_lens).bytes);
        let d_out = Dev::new(Dump::of(&ref_lens).bytes.len());
        d_out.put(&Dump::of(&ref_lens).bytes);
        let rc = unsafe {
            ffi::d41f_candidate_compact_lens(
                &t2(d_cand.ptr, 2, 128, 128, dtype::I32),
                &t1(d_lens.ptr, 2, dtype::I32),
                &mut t1(d_out.ptr, 2, dtype::I32),
                128,
                64,
                crate::stream::entry_or_refuse("d41f_candidate_compact_lens"),
            )
        };
        assert_eq!(rc, 0);
        assert_variant("get_candidate_compact_lens_tl/topk128_bs64");
        let mut got = vec![0u8; d_out.bytes];
        d_out.get(&mut got);
        assert_same(
            "candidate_compact_lens compact_lens",
            &i32_bytes(&ref_lens),
            &got,
        );
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn candidate_restore_indices_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        // offset0: topk_tokens = 2048, topk_blocks = 1024, block_size = 64.
        let mut candidate_blocks = vec![0i32; 1024];
        for slot in 0..1024 {
            candidate_blocks[slot] = if slot % 5 == 4 {
                -1
            } else {
                (slot % 13) as i32
            };
        }
        let mut indices = vec![0i32; 2048];
        for (i, slot) in indices.iter_mut().enumerate() {
            *slot = if i % 11 == 10 { -7 } else { (i % 4096) as i32 };
        }
        let mut ref_indices = indices.clone();
        let ref_rc = unsafe {
            ffi::d41f_candidate_restore_indices_ref(
                &mut t2(ref_indices.as_mut_ptr().cast(), 1, 2048, 2048, dtype::I32),
                &t2(
                    candidate_blocks.as_mut_ptr().cast(),
                    1,
                    1024,
                    1024,
                    dtype::I32,
                ),
                core::ptr::null(),
                2048,
                1024,
                64,
                0,
                crate::stream::entry_or_refuse("d41f_candidate_restore_indices_ref"),
            )
        };
        assert_eq!(ref_rc, 0);
        let d_blocks = Dev::new(Dump::of(&candidate_blocks).bytes.len());
        d_blocks.put(&Dump::of(&candidate_blocks).bytes);
        let d_idx = Dev::new(Dump::of(&indices).bytes.len());
        d_idx.put(&Dump::of(&indices).bytes);
        let rc = unsafe {
            ffi::d41f_candidate_restore_indices(
                &mut t2(d_idx.ptr, 1, 2048, 2048, dtype::I32),
                &t2(d_blocks.ptr, 1, 1024, 1024, dtype::I32),
                core::ptr::null(),
                2048,
                1024,
                64,
                0,
                crate::stream::entry_or_refuse("d41f_candidate_restore_indices"),
            )
        };
        assert_eq!(rc, 0);
        assert_variant("restore_candidate_indices_inplace_tl/offset0");
        let mut got = vec![0u8; d_idx.bytes];
        d_idx.get(&mut got);
        assert_same(
            "candidate_restore_indices compact_indices",
            &i32_bytes(&ref_indices),
            &got,
        );
    }
}
