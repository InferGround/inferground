//! w4b_gather - safe Rust wrappers for the "gather" operator group.
//!
//! One file per porting task: the FFI declarations and the wrapper that turns a
//! D41F_* status into `Result` live here, so groups never edit the same source.
//!
//! Upstream modules: `gather.py`, `gather_engram_tokens_zos.py` and
//! `gather_input_ids_zos.py`. ABI contract: `csrc/d41f_abi_w4b_gather.h`.
//!
//! Three things the header fixes and these wrappers preserve:
//!
//!   * [`gather`] is a BYTE gather: upstream flattens both operands with
//!     `_flat_dense_int8`, so `d` counts bytes, the slices are `&[u8]`, and the
//!     element dtype never reaches the kernel;
//!   * the two ZOS entries take `cu_seqlens_q` as the n_seq-element INCLUSIVE
//!     prefix of `seqlens_q` (`q_base(s) = cu[s-1]`, 0 for s == 0) and the shim
//!     re-derives that prefix, so a stale table is rejected instead of read;
//!   * every entry validates before its first write, so an `Err` here means the
//!     output buffers are untouched.

#![allow(dead_code)]

#[cfg(not(ds41f_shim_stub))]
use core::ffi::c_void;

#[cfg(not(ds41f_shim_stub))]
use ds41f_sys::abi::{dtype, Tensor};

#[cfg(not(ds41f_shim_stub))]
mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        // The dispatching entries (strong CUDA definitions when
        // DS41F_WITH_CUDA_OPS=1, weak host-reference fallbacks otherwise).
        #[link_name = "d41f_gather"]
        pub fn d41f_gather_impl(
            x: *const Tensor,
            index: *const Tensor,
            y: *mut Tensor,
            d: i32,
            threads: i32,
            stream: *mut c_void,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_gather_engram_tokens_zos"]
        pub fn d41f_gather_engram_tokens_zos_impl(
            win_compressed: *const Tensor,
            curr_fresh: *const Tensor,
            prev_sampled_token_ids: *const Tensor,
            prev_predict_token_ids: *const Tensor,
            prev_num_accepted_tokens: *const Tensor,
            remap: *const Tensor,
            lookup_table: *const Tensor,
            seqlens_q: *const Tensor,
            cu_seqlens_q: *const Tensor,
            out_ngram_token_ids: *mut Tensor,
            max_seqlen_q: i32,
            max_ngram_size: i32,
            engram_compressed_pad_token: i32,
            image_sentinel: i32,
            stream: *mut c_void,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_gather_input_ids_zos"]
        pub fn d41f_gather_input_ids_zos_impl(
            fresh_tokens: *const Tensor,
            prev_sampled_token_ids: *const Tensor,
            prev_predict_token_ids: *const Tensor,
            remap: *const Tensor,
            seqlens_q: *const Tensor,
            cu_seqlens_q: *const Tensor,
            out_input_ids: *mut Tensor,
            max_seqlen_q: i32,
            stream: *mut c_void,
        ) -> i32;

        // Always-compiled host oracles (see csrc/d41f_abi_w4b_gather.h). The
        // CUDA parity tests compare the dispatching entry against these.
        #[link_name = "d41f_gather_ref"]
        pub fn d41f_gather_ref(
            x: *const Tensor,
            index: *const Tensor,
            y: *mut Tensor,
            d: i32,
            threads: i32,
            stream: *mut c_void,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_gather_engram_tokens_zos_ref"]
        pub fn d41f_gather_engram_tokens_zos_ref(
            win_compressed: *const Tensor,
            curr_fresh: *const Tensor,
            prev_sampled_token_ids: *const Tensor,
            prev_predict_token_ids: *const Tensor,
            prev_num_accepted_tokens: *const Tensor,
            remap: *const Tensor,
            lookup_table: *const Tensor,
            seqlens_q: *const Tensor,
            cu_seqlens_q: *const Tensor,
            out_ngram_token_ids: *mut Tensor,
            max_seqlen_q: i32,
            max_ngram_size: i32,
            engram_compressed_pad_token: i32,
            image_sentinel: i32,
            stream: *mut c_void,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_gather_input_ids_zos_ref"]
        pub fn d41f_gather_input_ids_zos_ref(
            fresh_tokens: *const Tensor,
            prev_sampled_token_ids: *const Tensor,
            prev_predict_token_ids: *const Tensor,
            remap: *const Tensor,
            seqlens_q: *const Tensor,
            cu_seqlens_q: *const Tensor,
            out_input_ids: *mut Tensor,
            max_seqlen_q: i32,
            stream: *mut c_void,
        ) -> i32;
    }

    /// What the safe wrappers call. Unit tests pin the host oracle, because the
    /// oracle tests use shapes that no exported variant covers; the dispatching
    /// entry is exercised by the (ignored) `cuda_parity` tests on a GPU host.
    #[cfg(test)]
    pub use d41f_gather_engram_tokens_zos_ref as d41f_gather_engram_tokens_zos;
    #[cfg(not(test))]
    pub use d41f_gather_engram_tokens_zos_impl as d41f_gather_engram_tokens_zos;
    #[cfg(test)]
    pub use d41f_gather_input_ids_zos_ref as d41f_gather_input_ids_zos;
    #[cfg(not(test))]
    pub use d41f_gather_input_ids_zos_impl as d41f_gather_input_ids_zos;
    #[cfg(test)]
    pub use d41f_gather_ref as d41f_gather;
    #[cfg(not(test))]
    pub use d41f_gather_impl as d41f_gather;
}

/// Builds a row-major 2-D descriptor with an explicit row stride and dtype.
#[cfg(not(ds41f_shim_stub))]
fn row_major_2d(
    data: *mut c_void,
    rows: i64,
    cols: i64,
    row_stride: i64,
    dtype_code: i32,
) -> Tensor {
    Tensor {
        data,
        shape: [rows, cols, 0, 0],
        stride: [row_stride, 1, 0, 0],
        ndim: 2,
        dtype: dtype_code,
    }
}

/// Row gather of `x` by `index`, zero-filling out-of-range indices (upstream
/// `gather(x, index)`).
///
/// `x` holds `n * x_stride` BYTES, of which the first `d` of every row are data
/// and the rest is row padding; `y` holds `index.len() * d` bytes and is written
/// densely. `y[i, b] = x[index[i], b]` when `0 <= index[i] < n`, and zero
/// otherwise, so `index` may hold `-1` or `n`.
///
/// `x_stride` must be at least `d`, and `x.len()` must be a positive multiple of
/// it; `d` must be positive. `threads` is the device CTA width (a multiple of 32
/// in [32, 1024]); the shim rejects anything else.
pub fn gather(
    x: &[u8],
    index: &[i32],
    y: &mut [u8],
    d: usize,
    x_stride: usize,
    threads: i32,
) -> Result<(), String> {
    if d == 0 {
        return Err("gather: d must be positive".to_string());
    }
    if d > i32::MAX as usize {
        return Err(format!("gather: d {d} does not fit in i32"));
    }
    if x_stride < d {
        return Err(format!("gather: x_stride {x_stride} must cover d {d}"));
    }
    if x.is_empty() || !x.len().is_multiple_of(x_stride) {
        return Err(format!(
            "gather: x length {} is not a positive multiple of x_stride {x_stride}",
            x.len()
        ));
    }
    if index.is_empty() {
        return Err("gather: index is empty (upstream returns early)".to_string());
    }
    if y.len() != index.len() * d {
        return Err(format!(
            "gather: y length {} != index.len() * d {}",
            y.len(),
            index.len() * d
        ));
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let n = (x.len() / x_stride) as i64;
        let m = index.len() as i64;
        let width = d as i64;
        let tx = row_major_2d(
            x.as_ptr().cast_mut().cast(),
            n,
            width,
            x_stride as i64,
            dtype::U8,
        );
        let ti = Tensor::contiguous_1d(index.as_ptr().cast_mut().cast(), m, dtype::I32);
        let mut ty = row_major_2d(y.as_mut_ptr().cast(), m, width, width, dtype::U8);
        // SAFETY: the descriptors point at live Rust buffers for the duration of
        // the call; the shim reads `x`/`index`, writes exactly `y`'s elements and
        // takes no ownership.
        let code =
            unsafe { ffi::d41f_gather(&tx, &ti, &mut ty, d as i32, threads, crate::stream::entry_or_refuse("d41f_gather")) };
        crate::status_result(code)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (x, index, y, d, x_stride, threads);
        Err("shim not built".to_string())
    }
}

/// Builds the ngram lookback rows for the ZOS decode step (upstream
/// `gather_engram_tokens_zos_tl(max_seqlen_q, max_ngram_size,
/// engram_compressed_pad_token, image_sentinel)`).
///
/// `win_compressed` is `n_seq * window_size` int32 with
/// `window_size = (max_seqlen_q - 1) + max_ngram_size - 1`; `curr_fresh` is
/// `n_seq * max_seqlen_q`; the `prev_*` arrays describe the previous batch
/// (`prev_n_seq` rows; `prev_predict_token_ids` is `prev_n_seq * (max_seqlen_q-1)`
/// and the other two are `prev_n_seq` long); `remap`, `seqlens_q` and
/// `cu_seqlens_q` are `n_seq` long, with `cu_seqlens_q` the inclusive prefix of
/// `seqlens_q`; `lookup_table` is `vocab` long and permutes the previous batch's
/// compressed ids. `out_ngram_token_ids` is `total_q * max_ngram_size` and must
/// satisfy `total_q == cu_seqlens_q[n_seq - 1]`.
///
/// Every `(seq, token, lookback)` element is written; an image sentinel seen at a
/// lower lookback pads that element and every higher one with
/// `engram_compressed_pad_token`.
#[allow(clippy::too_many_arguments)]
pub fn gather_engram_tokens_zos(
    win_compressed: &[i32],
    curr_fresh: &[i32],
    prev_sampled_token_ids: &[i32],
    prev_predict_token_ids: &[i32],
    prev_num_accepted_tokens: &[i32],
    remap: &[i32],
    lookup_table: &[i32],
    seqlens_q: &[i32],
    cu_seqlens_q: &[i32],
    out_ngram_token_ids: &mut [i32],
    max_seqlen_q: i32,
    max_ngram_size: i32,
    engram_compressed_pad_token: i32,
    image_sentinel: i32,
) -> Result<(), String> {
    if max_seqlen_q < 1 {
        return Err(format!(
            "gather_engram_tokens_zos: max_seqlen_q {max_seqlen_q} must be >= 1"
        ));
    }
    if max_ngram_size < 1 {
        return Err(format!(
            "gather_engram_tokens_zos: max_ngram_size {max_ngram_size} must be >= 1"
        ));
    }
    let nextn = max_seqlen_q as usize - 1;
    let window_size = nextn + max_ngram_size as usize - 1;
    let n_seq = remap.len();
    if n_seq == 0 {
        return Err("gather_engram_tokens_zos: remap is empty".to_string());
    }
    if seqlens_q.len() != n_seq || cu_seqlens_q.len() != n_seq {
        return Err(format!(
            "gather_engram_tokens_zos: seqlens_q ({}) / cu_seqlens_q ({}) must be n_seq ({n_seq})",
            seqlens_q.len(),
            cu_seqlens_q.len()
        ));
    }
    if win_compressed.len() != n_seq * window_size {
        return Err(format!(
            "gather_engram_tokens_zos: win_compressed length {} != n_seq * window_size {}",
            win_compressed.len(),
            n_seq * window_size
        ));
    }
    if curr_fresh.len() != n_seq * max_seqlen_q as usize {
        return Err(format!(
            "gather_engram_tokens_zos: curr_fresh length {} != n_seq * max_seqlen_q {}",
            curr_fresh.len(),
            n_seq * max_seqlen_q as usize
        ));
    }
    let n_prev_seq = prev_sampled_token_ids.len();
    if prev_num_accepted_tokens.len() != n_prev_seq {
        return Err(format!(
            "gather_engram_tokens_zos: prev_num_accepted_tokens length {} != prev_n_seq {}",
            prev_num_accepted_tokens.len(),
            n_prev_seq
        ));
    }
    if prev_predict_token_ids.len() != n_prev_seq * nextn {
        return Err(format!(
            "gather_engram_tokens_zos: prev_predict_token_ids length {} != prev_n_seq * nextn {}",
            prev_predict_token_ids.len(),
            n_prev_seq * nextn
        ));
    }
    if lookup_table.is_empty() {
        return Err("gather_engram_tokens_zos: lookup_table is empty".to_string());
    }
    if out_ngram_token_ids.is_empty()
        || !out_ngram_token_ids
            .len()
            .is_multiple_of(max_ngram_size as usize)
    {
        return Err(format!(
            "gather_engram_tokens_zos: out_ngram_token_ids length {} is not a positive multiple \
             of max_ngram_size {max_ngram_size}",
            out_ngram_token_ids.len()
        ));
    }
    let total_q = out_ngram_token_ids.len() / max_ngram_size as usize;

    #[cfg(not(ds41f_shim_stub))]
    {
        let n_seq_i = n_seq as i64;
        let n_prev_i = n_prev_seq as i64;
        let t_win = row_major_2d(
            win_compressed.as_ptr().cast_mut().cast(),
            n_seq_i,
            window_size as i64,
            window_size as i64,
            dtype::I32,
        );
        let t_curr = row_major_2d(
            curr_fresh.as_ptr().cast_mut().cast(),
            n_seq_i,
            max_seqlen_q as i64,
            max_seqlen_q as i64,
            dtype::I32,
        );
        let t_sampled = Tensor::contiguous_1d(
            prev_sampled_token_ids.as_ptr().cast_mut().cast(),
            n_prev_i,
            dtype::I32,
        );
        let t_predict = row_major_2d(
            prev_predict_token_ids.as_ptr().cast_mut().cast(),
            n_prev_i,
            nextn as i64,
            nextn as i64,
            dtype::I32,
        );
        let t_nacc = Tensor::contiguous_1d(
            prev_num_accepted_tokens.as_ptr().cast_mut().cast(),
            n_prev_i,
            dtype::I32,
        );
        let t_remap = Tensor::contiguous_1d(remap.as_ptr().cast_mut().cast(), n_seq_i, dtype::I32);
        let t_lookup = Tensor::contiguous_1d(
            lookup_table.as_ptr().cast_mut().cast(),
            lookup_table.len() as i64,
            dtype::I32,
        );
        let t_seqlens =
            Tensor::contiguous_1d(seqlens_q.as_ptr().cast_mut().cast(), n_seq_i, dtype::I32);
        let t_cu =
            Tensor::contiguous_1d(cu_seqlens_q.as_ptr().cast_mut().cast(), n_seq_i, dtype::I32);
        let mut t_out = row_major_2d(
            out_ngram_token_ids.as_mut_ptr().cast(),
            total_q as i64,
            max_ngram_size as i64,
            max_ngram_size as i64,
            dtype::I32,
        );
        // SAFETY: every descriptor points at a live Rust buffer for the duration
        // of the call; the shim reads the nine inputs, writes exactly `t_out`'s
        // elements and takes no ownership.
        let code = unsafe {
            ffi::d41f_gather_engram_tokens_zos(
                &t_win,
                &t_curr,
                &t_sampled,
                &t_predict,
                &t_nacc,
                &t_remap,
                &t_lookup,
                &t_seqlens,
                &t_cu,
                &mut t_out,
                max_seqlen_q,
                max_ngram_size,
                engram_compressed_pad_token,
                image_sentinel,
                crate::stream::entry_or_refuse("d41f_gather_engram_tokens_zos"),
            )
        };
        crate::status_result(code)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            win_compressed,
            curr_fresh,
            prev_sampled_token_ids,
            prev_predict_token_ids,
            prev_num_accepted_tokens,
            remap,
            lookup_table,
            seqlens_q,
            cu_seqlens_q,
            out_ngram_token_ids,
            max_seqlen_q,
            max_ngram_size,
            engram_compressed_pad_token,
            image_sentinel,
        );
        Err("shim not built".to_string())
    }
}

/// Materialises the current decode step's token ids (upstream
/// `gather_input_ids_zos_tl(max_seqlen_q)`).
///
/// `fresh_tokens` is `n_seq * max_seqlen_q` int32, `prev_predict_token_ids` is
/// `prev_n_seq * (max_seqlen_q - 1)`, `prev_sampled_token_ids` is `prev_n_seq`
/// long, and `remap` / `seqlens_q` / `cu_seqlens_q` are `n_seq` long with
/// `cu_seqlens_q` the inclusive prefix of `seqlens_q`. `out_input_ids` is
/// `total_q` long and must satisfy `total_q == cu_seqlens_q[n_seq - 1]`.
///
/// A fresh sequence (`remap < 0`) copies `fresh_tokens`; a remapped one takes
/// `prev_sampled_token_ids[remap]` for `j == 0` and
/// `prev_predict_token_ids[remap, j - 1]` otherwise. `prev_n_seq == 0` is legal
/// when every `remap` entry is `-1`, and `max_seqlen_q == 1` makes
/// `prev_predict_token_ids` empty.
#[allow(clippy::too_many_arguments)]
pub fn gather_input_ids_zos(
    fresh_tokens: &[i32],
    prev_sampled_token_ids: &[i32],
    prev_predict_token_ids: &[i32],
    remap: &[i32],
    seqlens_q: &[i32],
    cu_seqlens_q: &[i32],
    out_input_ids: &mut [i32],
    max_seqlen_q: i32,
) -> Result<(), String> {
    if max_seqlen_q < 1 {
        return Err(format!(
            "gather_input_ids_zos: max_seqlen_q {max_seqlen_q} must be >= 1"
        ));
    }
    let nextn = max_seqlen_q as usize - 1;
    let n_seq = remap.len();
    if n_seq == 0 {
        return Err("gather_input_ids_zos: remap is empty".to_string());
    }
    if seqlens_q.len() != n_seq || cu_seqlens_q.len() != n_seq {
        return Err(format!(
            "gather_input_ids_zos: seqlens_q ({}) / cu_seqlens_q ({}) must be n_seq ({n_seq})",
            seqlens_q.len(),
            cu_seqlens_q.len()
        ));
    }
    if fresh_tokens.len() != n_seq * max_seqlen_q as usize {
        return Err(format!(
            "gather_input_ids_zos: fresh_tokens length {} != n_seq * max_seqlen_q {}",
            fresh_tokens.len(),
            n_seq * max_seqlen_q as usize
        ));
    }
    let n_prev_seq = prev_sampled_token_ids.len();
    if prev_predict_token_ids.len() != n_prev_seq * nextn {
        return Err(format!(
            "gather_input_ids_zos: prev_predict_token_ids length {} != prev_n_seq * nextn {}",
            prev_predict_token_ids.len(),
            n_prev_seq * nextn
        ));
    }
    if out_input_ids.is_empty() {
        return Err("gather_input_ids_zos: out_input_ids is empty".to_string());
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let n_seq_i = n_seq as i64;
        let n_prev_i = n_prev_seq as i64;
        let t_fresh = row_major_2d(
            fresh_tokens.as_ptr().cast_mut().cast(),
            n_seq_i,
            max_seqlen_q as i64,
            max_seqlen_q as i64,
            dtype::I32,
        );
        let t_sampled = Tensor::contiguous_1d(
            prev_sampled_token_ids.as_ptr().cast_mut().cast(),
            n_prev_i,
            dtype::I32,
        );
        let t_predict = row_major_2d(
            prev_predict_token_ids.as_ptr().cast_mut().cast(),
            n_prev_i,
            nextn as i64,
            nextn as i64,
            dtype::I32,
        );
        let t_remap = Tensor::contiguous_1d(remap.as_ptr().cast_mut().cast(), n_seq_i, dtype::I32);
        let t_seqlens =
            Tensor::contiguous_1d(seqlens_q.as_ptr().cast_mut().cast(), n_seq_i, dtype::I32);
        let t_cu =
            Tensor::contiguous_1d(cu_seqlens_q.as_ptr().cast_mut().cast(), n_seq_i, dtype::I32);
        let mut t_out = Tensor::contiguous_1d(
            out_input_ids.as_mut_ptr().cast(),
            out_input_ids.len() as i64,
            dtype::I32,
        );
        // SAFETY: every descriptor points at a live Rust buffer for the duration
        // of the call; the shim reads the six inputs, writes exactly `t_out`'s
        // elements and takes no ownership.
        let code = unsafe {
            ffi::d41f_gather_input_ids_zos(
                &t_fresh,
                &t_sampled,
                &t_predict,
                &t_remap,
                &t_seqlens,
                &t_cu,
                &mut t_out,
                max_seqlen_q,
                crate::stream::entry_or_refuse("d41f_gather_input_ids_zos"),
            )
        };
        crate::status_result(code)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            fresh_tokens,
            prev_sampled_token_ids,
            prev_predict_token_ids,
            remap,
            seqlens_q,
            cu_seqlens_q,
            out_input_ids,
            max_seqlen_q,
        );
        Err("shim not built".to_string())
    }
}

#[cfg(all(test, not(ds41f_shim_stub)))]
mod tests {
    use super::*;
    use crate::last_error;
    use ds41f_sys::abi::status;

    // ---- gather.py fixture -------------------------------------------------
    //
    // Four-byte rows with a two-byte row pad (0xEE), so reading with `d` as the
    // row stride lands on the pad and gives a different answer than reading with
    // x_stride.
    const GATHER_D: usize = 4;
    const GATHER_STRIDE: usize = 6;
    const GATHER_X: [u8; 18] = [
        1, 2, 3, 4, 0xEE, 0xEE, 5, 6, 7, 8, 0xEE, 0xEE, 9, 10, 11, 12, 0xEE, 0xEE,
    ];
    // Two out-of-range indices (-1 and 3) mixed into the valid ones.
    const GATHER_INDEX: [i32; 5] = [2, -1, 0, 3, 1];
    const GATHER_EXPECTED: [u8; 20] = [
        9, 10, 11, 12, 0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 0, 5, 6, 7, 8,
    ];

    // ---- gather_engram_tokens_zos.py fixture -------------------------------
    //
    // n_seq = 3, max_seqlen_q = 3 (nextn = 2), max_ngram_size = 4,
    // window_size = 2 + 4 - 1 = 5, seqlens_q = [1,2,3], cu = [1,3,6],
    // total_q = 6. remap = [-1, 0, -1]: sequence 1 continues previous row 0,
    // which accepted one token (base = 5 - (2 - 1) = 4 instead of 3).
    const ENGRAM_MAX_SEQLEN_Q: i32 = 3;
    const ENGRAM_MAX_NGRAM: i32 = 4;
    const ENGRAM_PAD: i32 = 7;
    const ENGRAM_SENTINEL: i32 = -1;
    const ENGRAM_WIN: [i32; 15] = [
        1, -1, 3, 4, 5, // sentinel at column 1, reachable from j = 0, r = 2
        5, 6, 7, 8, 9, 9, 10, 11, 12, 13,
    ];
    const ENGRAM_CURR: [i32; 9] = [
        20, 21, 22, // fresh row 0
        23, 24, 25, // unused: sequence 1 is remapped
        30, -1, 32, // sentinel at j = 1, so j = 1 and j = 2 cascade
    ];
    const ENGRAM_SAMPLED: [i32; 1] = [10];
    const ENGRAM_PREDICT: [i32; 2] = [11, 12];
    const ENGRAM_NACC: [i32; 1] = [1];
    const ENGRAM_REMAP: [i32; 3] = [-1, 0, -1];
    const ENGRAM_SEQLENS: [i32; 3] = [1, 2, 3];
    const ENGRAM_CU: [i32; 3] = [1, 3, 6];
    /// lookup_table[i] = 200 + i, so the previous batch's ids 10/11/12 map to
    /// 210/211/212 and a missing lookup step is visible.
    const ENGRAM_LOOKUP: [i32; 16] = [
        200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215,
    ];
    /// All 24 elements, hand-computed from the kernel body in the header.
    const ENGRAM_EXPECTED: [i32; 24] = [
        20, 3, 7, 7, // q0: curr[0,0], then the window, then the sentinel cascade
        210, 8, 7, 6, // q1: remapped j0 -> sampled -> lookup, window at base = 4
        211, 210, 8, 7, // q2: remapped j1 -> predict, then sampled, then window
        30, 11, 10, 9, // q3: fresh j0 of sequence 2
        7, 7, 7, 7, // q4: curr[2,1] is the sentinel, so every lookback pads
        32, 7, 7, 7, // q5: curr[2,2], then the sentinel cascade
    ];

    // ---- gather_input_ids_zos.py fixture -----------------------------------
    //
    // Same sequence layout: n_seq = 3, max_seqlen_q = 3 (nextn = 2),
    // seqlens_q = [1,2,3], cu = [1,3,6], total_q = 6, remap = [-1, 0, -1].
    const INPUT_MAX_SEQLEN_Q: i32 = 3;
    const INPUT_FRESH: [i32; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];
    const INPUT_SAMPLED: [i32; 1] = [10];
    const INPUT_PREDICT: [i32; 2] = [11, 12];
    const INPUT_REMAP: [i32; 3] = [-1, 0, -1];
    const INPUT_SEQLENS: [i32; 3] = [1, 2, 3];
    const INPUT_CU: [i32; 3] = [1, 3, 6];
    const INPUT_EXPECTED: [i32; 6] = [1, 10, 11, 7, 8, 9];

    fn run_engram(out: &mut [i32]) -> Result<(), String> {
        gather_engram_tokens_zos(
            &ENGRAM_WIN,
            &ENGRAM_CURR,
            &ENGRAM_SAMPLED,
            &ENGRAM_PREDICT,
            &ENGRAM_NACC,
            &ENGRAM_REMAP,
            &ENGRAM_LOOKUP,
            &ENGRAM_SEQLENS,
            &ENGRAM_CU,
            out,
            ENGRAM_MAX_SEQLEN_Q,
            ENGRAM_MAX_NGRAM,
            ENGRAM_PAD,
            ENGRAM_SENTINEL,
        )
    }

    fn run_input_ids(out: &mut [i32]) -> Result<(), String> {
        gather_input_ids_zos(
            &INPUT_FRESH,
            &INPUT_SAMPLED,
            &INPUT_PREDICT,
            &INPUT_REMAP,
            &INPUT_SEQLENS,
            &INPUT_CU,
            out,
            INPUT_MAX_SEQLEN_Q,
        )
    }

    fn raw_1d(buf: &mut [i32], len: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: buf.as_mut_ptr().cast(),
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype: dtype_code,
        }
    }

    fn raw_2d(buf: &mut [i32], rows: i64, cols: i64, row_stride: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: buf.as_mut_ptr().cast(),
            shape: [rows, cols, 0, 0],
            stride: [row_stride, 1, 0, 0],
            ndim: 2,
            dtype: dtype_code,
        }
    }

    /// One raw engram call: the descriptor shapes come from the arguments, not
    /// from the buffers, so a test can hand the shim a descriptor that disagrees
    /// with the factory scalars (which is exactly what has to be rejected).
    #[allow(clippy::too_many_arguments)]
    fn engram_raw(
        win: &mut [i32],
        win_cols: i64,
        curr: &mut [i32],
        sampled: &mut [i32],
        predict: &mut [i32],
        nacc: &mut [i32],
        remap: &mut [i32],
        lookup: &mut [i32],
        seqlens: &mut [i32],
        cu: &mut [i32],
        out: &mut [i32],
        max_seqlen_q: i32,
        max_ngram_size: i32,
        dtype_code: i32,
    ) -> i32 {
        let n_seq = remap.len() as i64;
        let n_prev = sampled.len() as i64;
        let nextn = max_seqlen_q as i64 - 1;
        let out_rows = out.len() as i64 / max_ngram_size as i64;
        let t_win = raw_2d(win, n_seq, win_cols, win_cols, dtype_code);
        let t_curr = raw_2d(
            curr,
            n_seq,
            max_seqlen_q as i64,
            max_seqlen_q as i64,
            dtype_code,
        );
        let t_sampled = raw_1d(sampled, n_prev, dtype_code);
        let t_predict = raw_2d(predict, n_prev, nextn, nextn, dtype_code);
        let t_nacc = raw_1d(nacc, n_prev, dtype_code);
        let t_remap = raw_1d(remap, n_seq, dtype_code);
        let t_lookup = raw_1d(lookup, lookup.len() as i64, dtype_code);
        let t_seqlens = raw_1d(seqlens, n_seq, dtype_code);
        let t_cu = raw_1d(cu, n_seq, dtype_code);
        let mut t_out = raw_2d(
            out,
            out_rows,
            max_ngram_size as i64,
            max_ngram_size as i64,
            dtype_code,
        );
        // SAFETY: every descriptor points at a live buffer for the call; the shim
        // validates before reading or writing anything.
        unsafe {
            ffi::d41f_gather_engram_tokens_zos(
                &t_win,
                &t_curr,
                &t_sampled,
                &t_predict,
                &t_nacc,
                &t_remap,
                &t_lookup,
                &t_seqlens,
                &t_cu,
                &mut t_out,
                max_seqlen_q,
                max_ngram_size,
                ENGRAM_PAD,
                ENGRAM_SENTINEL,
                core::ptr::null_mut(),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn input_ids_raw(
        fresh: &mut [i32],
        sampled: &mut [i32],
        predict: &mut [i32],
        remap: &mut [i32],
        seqlens: &mut [i32],
        cu: &mut [i32],
        out: &mut [i32],
        max_seqlen_q: i32,
        dtype_code: i32,
    ) -> i32 {
        let n_seq = remap.len() as i64;
        let n_prev = sampled.len() as i64;
        let nextn = max_seqlen_q as i64 - 1;
        let t_fresh = raw_2d(
            fresh,
            n_seq,
            max_seqlen_q as i64,
            max_seqlen_q as i64,
            dtype_code,
        );
        let t_sampled = raw_1d(sampled, n_prev, dtype_code);
        let t_predict = raw_2d(predict, n_prev, nextn, nextn, dtype_code);
        let t_remap = raw_1d(remap, n_seq, dtype_code);
        let t_seqlens = raw_1d(seqlens, n_seq, dtype_code);
        let t_cu = raw_1d(cu, n_seq, dtype_code);
        let mut t_out = raw_1d(out, out.len() as i64, dtype_code);
        // SAFETY: every descriptor points at a live buffer for the call; the shim
        // validates before reading or writing anything.
        unsafe {
            ffi::d41f_gather_input_ids_zos(
                &t_fresh,
                &t_sampled,
                &t_predict,
                &t_remap,
                &t_seqlens,
                &t_cu,
                &mut t_out,
                max_seqlen_q,
                core::ptr::null_mut(),
            )
        }
    }

    // ---- gather: positive and negatives ------------------------------------

    #[test]
    fn gather_copies_every_byte_and_zero_fills_out_of_range() {
        let mut y = [0xAAu8; 20];
        gather(
            &GATHER_X,
            &GATHER_INDEX,
            &mut y,
            GATHER_D,
            GATHER_STRIDE,
            256,
        )
        .expect("byte gather");
        assert_eq!(y, GATHER_EXPECTED, "every one of the 20 bytes is asserted");
        // The two out-of-range rows must be zeroed, not left at the fill byte and
        // not clamped onto a real row.
        assert_eq!(&y[4..8], &[0, 0, 0, 0]);
        assert_eq!(&y[12..16], &[0, 0, 0, 0]);
    }

    #[test]
    fn negative_gather_clamping_out_of_range_indices_is_caught() {
        // Catches an implementation that clamps the index instead of zero-filling
        // (index -1 -> row 0, index 3 -> the last row).
        let mut y = [0xAAu8; 20];
        gather(
            &GATHER_X,
            &GATHER_INDEX,
            &mut y,
            GATHER_D,
            GATHER_STRIDE,
            256,
        )
        .expect("gather");
        let mut wrong = GATHER_EXPECTED;
        wrong[4..8].copy_from_slice(&[1, 2, 3, 4]); // row 0 instead of zeros
        wrong[12..16].copy_from_slice(&[9, 10, 11, 12]); // last row instead of zeros
        assert_ne!(y, wrong);
        assert_eq!(&y[4..8], &[0, 0, 0, 0]);
        assert_eq!(&wrong[4..8], &[1, 2, 3, 4]);
    }

    #[test]
    fn negative_gather_ignoring_the_row_pad_is_caught() {
        // Catches an implementation that uses d as the row stride: row 1 would
        // start at byte 4 and read the pad.
        let mut y = [0xAAu8; 20];
        gather(
            &GATHER_X,
            &GATHER_INDEX,
            &mut y,
            GATHER_D,
            GATHER_STRIDE,
            256,
        )
        .expect("gather");
        let mut wrong = GATHER_EXPECTED;
        wrong[16..20].copy_from_slice(&[4, 0xEE, 0xEE, 5]); // bytes 16..20 of x
        assert_ne!(y, wrong);
        assert_eq!(&y[16..20], &[5, 6, 7, 8]);
    }

    #[test]
    fn gather_rejects_widened_descriptors() {
        // Upstream flattens both operands to int8, so `d` counts bytes. An f32
        // descriptor means the caller thinks in elements: reject instead of
        // copying 4x the bytes.
        let mut x = [0u8; 18];
        let mut index = GATHER_INDEX;
        let mut y = [0u8; 20];
        let tx = Tensor {
            data: x.as_mut_ptr().cast(),
            shape: [3, 4, 0, 0],
            stride: [6, 1, 0, 0],
            ndim: 2,
            dtype: dtype::F32,
        };
        let ti = raw_1d(&mut index, 5, dtype::I32);
        let mut ty = Tensor {
            data: y.as_mut_ptr().cast(),
            shape: [5, 4, 0, 0],
            stride: [4, 1, 0, 0],
            ndim: 2,
            dtype: dtype::U8,
        };
        // SAFETY: all three descriptors point at live buffers; the shim rejects
        // before reading them.
        let code = unsafe { ffi::d41f_gather(&tx, &ti, &mut ty, 4, 256, core::ptr::null_mut()) };
        assert_eq!(code, status::ERR_UNSUPPORTED);
        assert!(last_error().contains("u8"), "{}", last_error());
        assert_eq!(y, [0u8; 20], "a rejected call writes nothing");

        // The ABI has no int64 dtype code, so an int64-shaped index descriptor is
        // rejected too rather than read as pairs of int32.
        let mut x = GATHER_X;
        let ti = raw_1d(&mut index, 5, dtype::F32);
        let tx = Tensor {
            data: x.as_mut_ptr().cast(),
            shape: [3, 4, 0, 0],
            stride: [6, 1, 0, 0],
            ndim: 2,
            dtype: dtype::U8,
        };
        // SAFETY: as above.
        let code = unsafe { ffi::d41f_gather(&tx, &ti, &mut ty, 4, 256, core::ptr::null_mut()) };
        assert_eq!(code, status::ERR_UNSUPPORTED);
        assert!(last_error().contains("index"), "{}", last_error());
        assert_eq!(y, [0u8; 20]);
    }

    #[test]
    fn gather_rejects_d_and_threads_mismatches() {
        let mut y = [0xAAu8; 20];
        let err = gather(&GATHER_X, &GATHER_INDEX, &mut y, 5, GATHER_STRIDE, 256)
            .expect_err("d disagrees with the buffers");
        assert!(err.contains("y length"), "unexpected error: {err}");

        let mut x = GATHER_X;
        let mut index = GATHER_INDEX;
        let mut y = [0xAAu8; 20];
        let tx = Tensor {
            data: x.as_mut_ptr().cast(),
            shape: [3, 4, 0, 0],
            stride: [6, 1, 0, 0],
            ndim: 2,
            dtype: dtype::U8,
        };
        let ti = raw_1d(&mut index, 5, dtype::I32);
        let mut ty = Tensor {
            data: y.as_mut_ptr().cast(),
            shape: [5, 4, 0, 0],
            stride: [4, 1, 0, 0],
            ndim: 2,
            dtype: dtype::U8,
        };
        // SAFETY: the descriptors point at live buffers; a rejected scalar means
        // the shim never touches them.
        let code = unsafe { ffi::d41f_gather(&tx, &ti, &mut ty, 4, 33, core::ptr::null_mut()) };
        assert_eq!(code, status::ERR_INVALID);
        assert!(last_error().contains("threads"), "{}", last_error());
        // SAFETY: as above.
        let code = unsafe { ffi::d41f_gather(&tx, &ti, &mut ty, 4, 0, core::ptr::null_mut()) };
        assert_eq!(code, status::ERR_INVALID);
        assert_eq!(y, [0xAAu8; 20], "a rejected call writes nothing");

        // d must agree with both shapes.
        // SAFETY: as above.
        let code = unsafe { ffi::d41f_gather(&tx, &ti, &mut ty, 5, 256, core::ptr::null_mut()) };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(last_error().contains("d 5"), "{}", last_error());
        assert_eq!(y, [0xAAu8; 20]);
    }

    // ---- gather_engram_tokens_zos: positive and negatives -----------------

    #[test]
    fn gather_engram_tokens_zos_matches_hand_computation() {
        // 999 cannot be produced by the kernel, so every element must change.
        let mut out = [999i32; 24];
        run_engram(&mut out).expect("engram gather");
        assert_eq!(out, ENGRAM_EXPECTED, "all 24 elements are asserted");
        assert!(
            !out.contains(&999),
            "the kernel writes every (token, lookback) element"
        );
        assert!(
            !out.contains(&ENGRAM_SENTINEL),
            "the image sentinel never reaches the output"
        );
    }

    #[test]
    fn negative_engram_ignoring_the_remap_branch_is_caught() {
        // Catches an implementation that always takes the fresh path: sequence 1
        // would read curr_fresh row 1 (23/24) instead of the previous batch.
        let mut out = [999i32; 24];
        run_engram(&mut out).expect("engram gather");
        let mut wrong = ENGRAM_EXPECTED;
        wrong[4..8].copy_from_slice(&[23, 7, 6, 5]);
        wrong[8..12].copy_from_slice(&[24, 23, 7, 6]);
        assert_ne!(out, wrong);
        assert_eq!(&out[4..8], &[210, 8, 7, 6]);
        assert_eq!(&wrong[4..8], &[23, 7, 6, 5]);
    }

    #[test]
    fn negative_engram_ignoring_accepted_tokens_is_caught() {
        // Catches an implementation that always uses base = window_size - nextn
        // and drops the prev_num_accepted_tokens shift.
        let mut out = [999i32; 24];
        run_engram(&mut out).expect("engram gather");
        let mut wrong = ENGRAM_EXPECTED;
        wrong[4..8].copy_from_slice(&[210, 7, 6, 5]);
        wrong[8..12].copy_from_slice(&[211, 210, 7, 6]);
        assert_ne!(out, wrong);
        assert_eq!(&out[4..8], &[210, 8, 7, 6]);
    }

    #[test]
    fn negative_engram_dropping_the_image_cascade_is_caught() {
        // Catches an implementation that writes the sentinel and keeps walking
        // lookbacks instead of padding the rest of the row.
        let mut out = [999i32; 24];
        run_engram(&mut out).expect("engram gather");
        let mut wrong = ENGRAM_EXPECTED;
        wrong[0..4].copy_from_slice(&[20, 3, -1, 1]);
        wrong[16..20].copy_from_slice(&[-1, 30, 11, 10]);
        wrong[20..24].copy_from_slice(&[32, -1, 30, 12]);
        assert_ne!(out, wrong);
        assert!(!out.contains(&ENGRAM_SENTINEL));
        assert!(wrong.contains(&ENGRAM_SENTINEL));
        assert_eq!(&out[16..20], &[7, 7, 7, 7]);
    }

    #[test]
    fn negative_engram_leaving_the_last_lookback_unwritten_is_caught() {
        // Catches an r loop that stops one short of max_ngram_size: the last
        // column would keep the fill value.
        let mut out = [999i32; 24];
        run_engram(&mut out).expect("engram gather");
        let mut wrong = ENGRAM_EXPECTED;
        for row in 0..6 {
            wrong[row * 4 + 3] = 999;
        }
        assert_ne!(out, wrong);
        assert_eq!(out[3], 7);
        assert_eq!(wrong[3], 999);
    }

    #[test]
    fn gather_engram_tokens_zos_rejects_stale_cu_seqlens_before_writing() {
        // cu_seqlens_q must be the inclusive prefix of seqlens_q. A stale entry is
        // rejected, and the output stays at its fill value.
        let mut win = ENGRAM_WIN;
        let mut curr = ENGRAM_CURR;
        let mut sampled = ENGRAM_SAMPLED;
        let mut predict = ENGRAM_PREDICT;
        let mut nacc = ENGRAM_NACC;
        let mut remap = ENGRAM_REMAP;
        let mut lookup = ENGRAM_LOOKUP;
        let mut seqlens = ENGRAM_SEQLENS;
        let mut cu = [1, 4, 6];
        let mut out = [999i32; 24];
        let code = engram_raw(
            &mut win,
            5,
            &mut curr,
            &mut sampled,
            &mut predict,
            &mut nacc,
            &mut remap,
            &mut lookup,
            &mut seqlens,
            &mut cu,
            &mut out,
            ENGRAM_MAX_SEQLEN_Q,
            ENGRAM_MAX_NGRAM,
            dtype::I32,
        );
        assert_eq!(code, status::ERR_SHAPE);
        assert!(last_error().contains("cu_seqlens_q"), "{}", last_error());
        assert_eq!(out, [999i32; 24]);

        // total_q (5 rows) must equal cu_seqlens_q[2] (6).
        let mut cu = ENGRAM_CU;
        let mut out = [999i32; 20];
        let code = engram_raw(
            &mut win,
            5,
            &mut curr,
            &mut sampled,
            &mut predict,
            &mut nacc,
            &mut remap,
            &mut lookup,
            &mut seqlens,
            &mut cu,
            &mut out,
            ENGRAM_MAX_SEQLEN_Q,
            ENGRAM_MAX_NGRAM,
            dtype::I32,
        );
        assert_eq!(code, status::ERR_SHAPE);
        assert!(last_error().contains("total_q"), "{}", last_error());
        assert_eq!(out, [999i32; 20]);
    }

    #[test]
    fn gather_engram_tokens_zos_rejects_out_of_range_remap_and_accepted() {
        // remap[s] indexes the previous batch: 5 is out of range with
        // prev_n_seq = 1.
        let mut win = ENGRAM_WIN;
        let mut curr = ENGRAM_CURR;
        let mut sampled = ENGRAM_SAMPLED;
        let mut predict = ENGRAM_PREDICT;
        let mut nacc = ENGRAM_NACC;
        let mut remap = [-1, 5, -1];
        let mut lookup = ENGRAM_LOOKUP;
        let mut seqlens = ENGRAM_SEQLENS;
        let mut cu = ENGRAM_CU;
        let mut out = [999i32; 24];
        let code = engram_raw(
            &mut win,
            5,
            &mut curr,
            &mut sampled,
            &mut predict,
            &mut nacc,
            &mut remap,
            &mut lookup,
            &mut seqlens,
            &mut cu,
            &mut out,
            ENGRAM_MAX_SEQLEN_Q,
            ENGRAM_MAX_NGRAM,
            dtype::I32,
        );
        assert_eq!(code, status::ERR_INVALID);
        assert!(last_error().contains("remap[1]"), "{}", last_error());
        assert_eq!(out, [999i32; 24]);

        // prev_num_accepted_tokens must stay inside [0, nextn]: 3 would push
        // `base` past the window.
        let mut remap = ENGRAM_REMAP;
        let mut nacc = [3];
        let code = engram_raw(
            &mut win,
            5,
            &mut curr,
            &mut sampled,
            &mut predict,
            &mut nacc,
            &mut remap,
            &mut lookup,
            &mut seqlens,
            &mut cu,
            &mut out,
            ENGRAM_MAX_SEQLEN_Q,
            ENGRAM_MAX_NGRAM,
            dtype::I32,
        );
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            last_error().contains("prev_num_accepted_tokens"),
            "{}",
            last_error()
        );
        assert_eq!(out, [999i32; 24]);
    }

    #[test]
    fn gather_engram_tokens_zos_rejects_out_of_range_lookup_index() {
        // The previous batch's token ids are lookup_table indices; 16 is one past
        // a 16-entry table, and the rejection happens before any write.
        let mut win = ENGRAM_WIN;
        let mut curr = ENGRAM_CURR;
        let mut sampled = [16];
        let mut predict = ENGRAM_PREDICT;
        let mut nacc = ENGRAM_NACC;
        let mut remap = ENGRAM_REMAP;
        let mut lookup = ENGRAM_LOOKUP;
        let mut seqlens = ENGRAM_SEQLENS;
        let mut cu = ENGRAM_CU;
        let mut out = [999i32; 24];
        let code = engram_raw(
            &mut win,
            5,
            &mut curr,
            &mut sampled,
            &mut predict,
            &mut nacc,
            &mut remap,
            &mut lookup,
            &mut seqlens,
            &mut cu,
            &mut out,
            ENGRAM_MAX_SEQLEN_Q,
            ENGRAM_MAX_NGRAM,
            dtype::I32,
        );
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            last_error().contains("prev_sampled_token_ids[0]"),
            "{}",
            last_error()
        );
        assert_eq!(out, [999i32; 24]);

        // The predicted ids are looked up the same way. Sequence 1 has
        // seqlens_q = 2, so only predict[0, 0] is read: the bad id goes first.
        let mut sampled = ENGRAM_SAMPLED;
        let mut predict = [99, 12];
        let code = engram_raw(
            &mut win,
            5,
            &mut curr,
            &mut sampled,
            &mut predict,
            &mut nacc,
            &mut remap,
            &mut lookup,
            &mut seqlens,
            &mut cu,
            &mut out,
            ENGRAM_MAX_SEQLEN_Q,
            ENGRAM_MAX_NGRAM,
            dtype::I32,
        );
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            last_error().contains("prev_predict_token_ids"),
            "{}",
            last_error()
        );
        assert_eq!(out, [999i32; 24]);
    }

    #[test]
    fn gather_engram_tokens_zos_rejects_window_and_dtype_mismatches() {
        // max_ngram_size 3 implies window_size 4, but win_compressed is 5 wide.
        let mut win = ENGRAM_WIN;
        let mut curr = ENGRAM_CURR;
        let mut sampled = ENGRAM_SAMPLED;
        let mut predict = ENGRAM_PREDICT;
        let mut nacc = ENGRAM_NACC;
        let mut remap = ENGRAM_REMAP;
        let mut lookup = ENGRAM_LOOKUP;
        let mut seqlens = ENGRAM_SEQLENS;
        let mut cu = ENGRAM_CU;
        let mut out = [999i32; 18];
        let code = engram_raw(
            &mut win,
            5,
            &mut curr,
            &mut sampled,
            &mut predict,
            &mut nacc,
            &mut remap,
            &mut lookup,
            &mut seqlens,
            &mut cu,
            &mut out,
            ENGRAM_MAX_SEQLEN_Q,
            3,
            dtype::I32,
        );
        assert_eq!(code, status::ERR_SHAPE);
        assert!(last_error().contains("window_size"), "{}", last_error());
        assert_eq!(out, [999i32; 18]);

        // Every value tensor is int32; a float descriptor is not reinterpreted.
        let mut out = [999i32; 24];
        let code = engram_raw(
            &mut win,
            5,
            &mut curr,
            &mut sampled,
            &mut predict,
            &mut nacc,
            &mut remap,
            &mut lookup,
            &mut seqlens,
            &mut cu,
            &mut out,
            ENGRAM_MAX_SEQLEN_Q,
            ENGRAM_MAX_NGRAM,
            dtype::F32,
        );
        assert_eq!(code, status::ERR_UNSUPPORTED);
        assert!(last_error().contains("int32"), "{}", last_error());
        assert_eq!(out, [999i32; 24]);
    }

    // ---- gather_input_ids_zos: positive and negatives ---------------------

    #[test]
    fn gather_input_ids_zos_matches_hand_computation() {
        let mut out = [999i32; 6];
        run_input_ids(&mut out).expect("input ids");
        assert_eq!(out, INPUT_EXPECTED, "all 6 elements are asserted");
        assert!(!out.contains(&999), "every token row is written");
    }

    #[test]
    fn negative_input_ids_ignoring_the_remap_branch_is_caught() {
        // Catches an implementation that always copies fresh_tokens: sequence 1
        // would come out as 4, 5 instead of 10, 11.
        let mut out = [999i32; 6];
        run_input_ids(&mut out).expect("input ids");
        let wrong = [1, 4, 5, 7, 8, 9];
        assert_ne!(out, wrong);
        assert_eq!(out, INPUT_EXPECTED);
        assert_eq!(&wrong[1..3], &[4, 5]);
    }

    #[test]
    fn negative_input_ids_using_j_instead_of_j_minus_one_is_caught() {
        // Catches predict[pidx, j] instead of predict[pidx, j-1]: token 2 of
        // sequence 1 would be 12 instead of 11.
        let mut out = [999i32; 6];
        run_input_ids(&mut out).expect("input ids");
        let mut wrong = INPUT_EXPECTED;
        wrong[2] = 12;
        assert_ne!(out, wrong);
        assert_eq!(out[2], 11);
        assert_eq!(wrong[2], 12);
    }

    #[test]
    fn negative_input_ids_using_the_inclusive_base_is_caught() {
        // Catches q_base(s) = cu_seqlens_q[s] instead of cu_seqlens_q[s-1]: every
        // sequence would start one sequence later, and the last one would run
        // past total_q.
        let mut out = [999i32; 6];
        run_input_ids(&mut out).expect("input ids");
        let wrong = [0i32, 1, 0, 10, 11, 0, 7, 8, 9];
        assert_ne!(&out[..6], &wrong[..6]);
        assert_eq!(out[0], 1);
        assert_eq!(wrong[0], 0);
        assert_eq!(out[1], 10);
        assert_eq!(wrong[1], 1);
        assert_eq!(&out[3..5], &[7, 8]);
        assert_eq!(&wrong[3..5], &[10, 11]);
        assert_eq!(&wrong[6..9], &[7, 8, 9]);
    }

    #[test]
    fn gather_input_ids_zos_accepts_an_empty_previous_batch() {
        // max_seqlen_q == 1 means nextn == 0, so prev_predict_token_ids is [0, 0]
        // and prev_sampled is empty; every remap entry is -1. Upstream's reference
        // wrapper has an explicit path for this shape.
        let fresh = [5i32, 6];
        let sampled: [i32; 0] = [];
        let predict: [i32; 0] = [];
        let remap = [-1i32, -1];
        let seqlens = [1i32, 1];
        let cu = [1i32, 2];
        let mut out = [999i32; 2];
        gather_input_ids_zos(
            &fresh, &sampled, &predict, &remap, &seqlens, &cu, &mut out, 1,
        )
        .expect("empty previous batch");
        assert_eq!(out, [5, 6]);
    }

    #[test]
    fn gather_input_ids_zos_rejects_stale_cu_and_bad_remap_before_writing() {
        // total_q (4) is shorter than cu_seqlens_q[2] (6).
        let mut fresh = INPUT_FRESH;
        let mut sampled = INPUT_SAMPLED;
        let mut predict = INPUT_PREDICT;
        let mut remap = INPUT_REMAP;
        let mut seqlens = INPUT_SEQLENS;
        let mut cu = INPUT_CU;
        let mut out = [999i32; 4];
        let code = input_ids_raw(
            &mut fresh,
            &mut sampled,
            &mut predict,
            &mut remap,
            &mut seqlens,
            &mut cu,
            &mut out,
            INPUT_MAX_SEQLEN_Q,
            dtype::I32,
        );
        assert_eq!(code, status::ERR_SHAPE);
        assert!(last_error().contains("total_q"), "{}", last_error());
        assert_eq!(out, [999i32; 4]);

        // remap[1] = 3 is out of range for prev_n_seq = 1.
        let mut remap = [-1, 3, -1];
        let mut out = [999i32; 6];
        let code = input_ids_raw(
            &mut fresh,
            &mut sampled,
            &mut predict,
            &mut remap,
            &mut seqlens,
            &mut cu,
            &mut out,
            INPUT_MAX_SEQLEN_Q,
            dtype::I32,
        );
        assert_eq!(code, status::ERR_INVALID);
        assert!(last_error().contains("remap[1]"), "{}", last_error());
        assert_eq!(out, [999i32; 6]);

        // A seqlens_q entry above max_seqlen_q would leave token rows unwritten,
        // so it is rejected as well.
        let mut remap = INPUT_REMAP;
        let mut seqlens = [4, 2, 3];
        let mut cu = [4, 6, 9];
        let mut out = [999i32; 9];
        let code = input_ids_raw(
            &mut fresh,
            &mut sampled,
            &mut predict,
            &mut remap,
            &mut seqlens,
            &mut cu,
            &mut out,
            INPUT_MAX_SEQLEN_Q,
            dtype::I32,
        );
        assert_eq!(code, status::ERR_INVALID);
        assert!(last_error().contains("seqlens_q[0]"), "{}", last_error());
        assert_eq!(out, [999i32; 9]);
    }

    #[test]
    fn wrappers_reject_slice_length_mismatches() {
        // The safe wrappers check slice arithmetic before touching the ABI, so a
        // caller that miscomputes a shape gets a Rust-side error naming the
        // buffer.
        let mut y = [0u8; 19];
        let err = gather(
            &GATHER_X,
            &GATHER_INDEX,
            &mut y,
            GATHER_D,
            GATHER_STRIDE,
            256,
        )
        .expect_err("short y");
        assert!(err.contains("y length"), "unexpected error: {err}");

        let mut out = [0i32; 18];
        let err = gather_engram_tokens_zos(
            &ENGRAM_WIN,
            &ENGRAM_CURR,
            &ENGRAM_SAMPLED,
            &ENGRAM_PREDICT,
            &ENGRAM_NACC,
            &ENGRAM_REMAP,
            &ENGRAM_LOOKUP,
            &ENGRAM_SEQLENS,
            &ENGRAM_CU,
            &mut out,
            ENGRAM_MAX_SEQLEN_Q,
            ENGRAM_MAX_NGRAM,
            ENGRAM_PAD,
            ENGRAM_SENTINEL,
        )
        .expect_err("18 is not a multiple of max_ngram_size 4");
        assert!(err.contains("out_ngram_token_ids"), "unexpected error: {err}");

        let mut out = [0i32; 6];
        let err = gather_input_ids_zos(
            &INPUT_FRESH,
            &INPUT_SAMPLED,
            &INPUT_PREDICT,
            &INPUT_REMAP,
            &INPUT_SEQLENS,
            &INPUT_CU,
            &mut out,
            4,
        )
        .expect_err("fresh_tokens is 9 long, not 3 * 4 = 12");
        assert!(err.contains("fresh_tokens"), "unexpected error: {err}");
    }
}

/// Guard for the comparison the CUDA parity tests rely on: a mutated copy is
/// never equal, so a byte-exact assertion cannot pass by accident. Runs in the
/// sandbox (no CUDA, no `#[ignore]`).
#[cfg(test)]
mod parity_guard {
    fn det(len: usize, seed: u32) -> Vec<i32> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 8) & 0x3fff) as i32
            })
            .collect()
    }

    #[test]
    fn parity_helper_detects_a_mutated_buffer() {
        let oracle = det(64, 3);
        let mut cuda = oracle.clone();
        assert_eq!(oracle, cuda, "identical buffers must compare equal");
        cuda[17] = cuda[17].wrapping_add(1);
        assert_ne!(oracle, cuda, "a mutated buffer must be detected");
    }
}

/// CUDA vs host-oracle parity for this group's dispatching entries.
///
/// Compiled only in a `DS41F_WITH_CUDA_OPS=1` test build, so the sandbox reports
/// zero of these tests even under `--ignored`. On a GPU host run:
/// `cargo test -p ds41f-shim -- --ignored cuda_parity`.
///
/// Every test asserts `d41f_cuda_ops_active() == 1` first (that value can only
/// come from an nvcc-compiled launcher), then after each dispatch asserts the
/// variant name recorded by the launcher, so a host-reference fallback cannot
/// masquerade as a CUDA run. Inputs and outputs live in `cudaMalloc` memory:
/// the kernels are device code, so passing host pointers would fault on the
/// B200 instead of comparing anything. The oracle side is `d41f_<op>_ref`, run
/// on host copies of the same inputs.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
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
        fn d41f_cuda_w4b_gather_kvcache_variant_count() -> i32;
        fn d41f_cuda_w4b_gather_kvcache_last_variant() -> *const core::ffi::c_char;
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

        fn put<T: Copy>(&self, values: &[T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "put size");
            let rc = unsafe { cudaMemcpy(self.ptr, values.as_ptr().cast(), self.bytes, H2D) };
            assert_eq!(rc, 0, "cudaMemcpy H2D");
        }

        fn get<T: Copy>(&self, values: &mut [T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "get size");
            let rc = unsafe { cudaMemcpy(values.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) };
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

    fn det(len: usize, seed: u32) -> Vec<i32> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 8) & 0x3fff) as i32
            })
            .collect()
    }

    fn assert_cuda_path() {
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { d41f_cuda_w4b_gather_kvcache_variant_count() },
            10,
            "launcher variant count"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_w4b_gather_kvcache_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_gather() {
        assert_cuda_path();
        // Bound variant: gather_tl/bf16_i32_d128, used as a 256-byte row copy.
        let (n, m, d) = (9i64, 40i64, 256i64);
        let mut x = vec![0u8; (n * d) as usize];
        for (i, byte) in x.iter_mut().enumerate() {
            *byte = ((i * 37 + 11) & 0xff) as u8;
        }
        let mut index = det(m as usize, 7);
        for value in index.iter_mut() {
            *value = *value % (n as i32 + 4) - 1; // [-1, n+2]
        }
        index[3] = -7; // negative, zero-filled
        index[5] = n as i32; // one past the last row, zero-filled
        index[7] = 12345; // far out of range, zero-filled
        let mut cuda_y = vec![0x5Au8; (m * d) as usize];
        let mut ref_y = cuda_y.clone();

        let d_x = Dev::new(x.len());
        d_x.put(&x);
        let d_index = Dev::new(core::mem::size_of_val(&index[..]));
        d_index.put(&index);
        let d_y = Dev::new(cuda_y.len());
        d_y.put(&cuda_y);
        let tx = t2(d_x.ptr, n, d, d, dtype::U8);
        let ti = t1(d_index.ptr, m, dtype::I32);
        let mut ty = t2(d_y.ptr, m, d, d, dtype::U8);
        let code = unsafe {
            ffi::d41f_gather_impl(&tx, &ti, &mut ty, d as i32, 256, crate::stream::entry_or_refuse("d41f_gather_impl"))
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("gather_tl/bf16_i32_d128");
        d_y.get(&mut cuda_y);

        let tx = t2(x.as_mut_ptr().cast(), n, d, d, dtype::U8);
        let ti = t1(index.as_mut_ptr().cast(), m, dtype::I32);
        let mut ty = t2(ref_y.as_mut_ptr().cast(), m, d, d, dtype::U8);
        let code = unsafe {
            ffi::d41f_gather_ref(&tx, &ti, &mut ty, d as i32, 256, crate::stream::entry_or_refuse("d41f_gather_ref"))
        };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        assert_eq!(cuda_y, ref_y, "byte mismatch");
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_gather_engram_tokens_zos() {
        assert_cuda_path();
        // Bound variant: gather_engram_tokens_zos_tl/q4_ng3.
        let n_seq = 5i64;
        let (max_seqlen_q, max_ngram_size) = (4i32, 3i32);
        let pad_token = 128i32;
        let sentinel = -100i32;
        let seqlens = [4i32, 2, 3, 0, 1];
        let cu = [4i32, 6, 9, 9, 10];
        let total_q = 10i64;
        let n_prev = 2i64;
        let sampled = [7i32, 11];
        let predict = [1i32, 2, 3, 4, 5, 6];
        let nacc = [1i32, 3];
        let remap = [0i32, -1, 1, 0, -1];
        let vocab = 16i64;
        let mut lookup = vec![0i32; vocab as usize];
        for (i, entry) in lookup.iter_mut().enumerate() {
            *entry = 100 + i as i32;
        }
        lookup[7] = sentinel; // sampled[0] -> image sentinel cascade
        let mut win = vec![0i32; (n_seq * 5) as usize];
        for (i, value) in win.iter_mut().enumerate() {
            *value = ((i * 13 + 7) % 23) as i32;
        }
        win[6] = sentinel; // (s=1, j=0, r=1) reads win[1,1]
        win[14] = sentinel; // (s=2, j=0, r=1) reads win[2,4]
        let mut fresh = vec![0i32; (n_seq * max_seqlen_q as i64) as usize];
        for (i, value) in fresh.iter_mut().enumerate() {
            *value = 200 + i as i32;
        }
        let mut cuda_out = vec![0x5A5A_5A5Ai32; (total_q * 3) as usize];
        let mut ref_out = cuda_out.clone();

        let d_win = Dev::new(core::mem::size_of_val(&win[..]));
        d_win.put(&win);
        let d_fresh = Dev::new(core::mem::size_of_val(&fresh[..]));
        d_fresh.put(&fresh);
        let d_sampled = Dev::new(core::mem::size_of_val(&sampled[..]));
        d_sampled.put(&sampled);
        let d_predict = Dev::new(core::mem::size_of_val(&predict[..]));
        d_predict.put(&predict);
        let d_nacc = Dev::new(core::mem::size_of_val(&nacc[..]));
        d_nacc.put(&nacc);
        let d_remap = Dev::new(core::mem::size_of_val(&remap[..]));
        d_remap.put(&remap);
        let d_lookup = Dev::new(core::mem::size_of_val(&lookup[..]));
        d_lookup.put(&lookup);
        let d_seqlens = Dev::new(core::mem::size_of_val(&seqlens[..]));
        d_seqlens.put(&seqlens);
        let d_cu = Dev::new(core::mem::size_of_val(&cu[..]));
        d_cu.put(&cu);
        let d_out = Dev::new(core::mem::size_of_val(&cuda_out[..]));
        d_out.put(&cuda_out);

        let t_win = t2(d_win.ptr, n_seq, 5, 5, dtype::I32);
        let t_fresh = t2(d_fresh.ptr, n_seq, max_seqlen_q as i64, 4, dtype::I32);
        let t_sampled = t1(d_sampled.ptr, n_prev, dtype::I32);
        let t_predict = t2(d_predict.ptr, n_prev, 3, 3, dtype::I32);
        let t_nacc = t1(d_nacc.ptr, n_prev, dtype::I32);
        let t_remap = t1(d_remap.ptr, n_seq, dtype::I32);
        let t_lookup = t1(d_lookup.ptr, vocab, dtype::I32);
        let t_seqlens = t1(d_seqlens.ptr, n_seq, dtype::I32);
        let t_cu = t1(d_cu.ptr, n_seq, dtype::I32);
        let mut t_out = t2(d_out.ptr, total_q, 3, 3, dtype::I32);
        let code = unsafe {
            ffi::d41f_gather_engram_tokens_zos_impl(
                &t_win,
                &t_fresh,
                &t_sampled,
                &t_predict,
                &t_nacc,
                &t_remap,
                &t_lookup,
                &t_seqlens,
                &t_cu,
                &mut t_out,
                max_seqlen_q,
                max_ngram_size,
                pad_token,
                sentinel,
                crate::stream::entry_or_refuse("d41f_gather_engram_tokens_zos_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("gather_engram_tokens_zos_tl/q4_ng3");
        d_out.get(&mut cuda_out);

        let t_win = t2(win.as_mut_ptr().cast(), n_seq, 5, 5, dtype::I32);
        let t_fresh = t2(fresh.as_mut_ptr().cast(), n_seq, 4, 4, dtype::I32);
        let t_sampled = t1(sampled.as_ptr() as *mut c_void, n_prev, dtype::I32);
        let t_predict = t2(predict.as_ptr() as *mut c_void, n_prev, 3, 3, dtype::I32);
        let t_nacc = t1(nacc.as_ptr() as *mut c_void, n_prev, dtype::I32);
        let t_remap = t1(remap.as_ptr() as *mut c_void, n_seq, dtype::I32);
        let t_lookup = t1(lookup.as_mut_ptr().cast(), vocab, dtype::I32);
        let t_seqlens = t1(seqlens.as_ptr() as *mut c_void, n_seq, dtype::I32);
        let t_cu = t1(cu.as_ptr() as *mut c_void, n_seq, dtype::I32);
        let mut t_out = t2(ref_out.as_mut_ptr().cast(), total_q, 3, 3, dtype::I32);
        let code = unsafe {
            ffi::d41f_gather_engram_tokens_zos_ref(
                &t_win,
                &t_fresh,
                &t_sampled,
                &t_predict,
                &t_nacc,
                &t_remap,
                &t_lookup,
                &t_seqlens,
                &t_cu,
                &mut t_out,
                max_seqlen_q,
                max_ngram_size,
                pad_token,
                sentinel,
                crate::stream::entry_or_refuse("d41f_gather_engram_tokens_zos_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        assert_eq!(cuda_out, ref_out, "element mismatch");
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_gather_input_ids_zos() {
        assert_cuda_path();
        // Bound variant: gather_input_ids_zos_tl/q4.
        let n_seq = 5i64;
        let max_seqlen_q = 4i32;
        let seqlens = [4i32, 2, 3, 0, 1];
        let cu = [4i32, 6, 9, 9, 10];
        let total_q = 10i64;
        let n_prev = 2i64;
        let sampled = [7i32, 11];
        let predict = [1i32, 2, 3, 4, 5, 6];
        let remap = [0i32, -1, 1, 0, -1];
        let mut fresh = vec![0i32; (n_seq * max_seqlen_q as i64) as usize];
        for (i, value) in fresh.iter_mut().enumerate() {
            *value = 300 + i as i32;
        }
        let mut cuda_out = vec![0x5A5A_5A5Ai32; total_q as usize];
        let mut ref_out = cuda_out.clone();

        let d_fresh = Dev::new(core::mem::size_of_val(&fresh[..]));
        d_fresh.put(&fresh);
        let d_sampled = Dev::new(core::mem::size_of_val(&sampled[..]));
        d_sampled.put(&sampled);
        let d_predict = Dev::new(core::mem::size_of_val(&predict[..]));
        d_predict.put(&predict);
        let d_remap = Dev::new(core::mem::size_of_val(&remap[..]));
        d_remap.put(&remap);
        let d_seqlens = Dev::new(core::mem::size_of_val(&seqlens[..]));
        d_seqlens.put(&seqlens);
        let d_cu = Dev::new(core::mem::size_of_val(&cu[..]));
        d_cu.put(&cu);
        let d_out = Dev::new(core::mem::size_of_val(&cuda_out[..]));
        d_out.put(&cuda_out);

        let t_fresh = t2(d_fresh.ptr, n_seq, max_seqlen_q as i64, 4, dtype::I32);
        let t_sampled = t1(d_sampled.ptr, n_prev, dtype::I32);
        let t_predict = t2(d_predict.ptr, n_prev, 3, 3, dtype::I32);
        let t_remap = t1(d_remap.ptr, n_seq, dtype::I32);
        let t_seqlens = t1(d_seqlens.ptr, n_seq, dtype::I32);
        let t_cu = t1(d_cu.ptr, n_seq, dtype::I32);
        let mut t_out = t1(d_out.ptr, total_q, dtype::I32);
        let code = unsafe {
            ffi::d41f_gather_input_ids_zos_impl(
                &t_fresh,
                &t_sampled,
                &t_predict,
                &t_remap,
                &t_seqlens,
                &t_cu,
                &mut t_out,
                max_seqlen_q,
                crate::stream::entry_or_refuse("d41f_gather_input_ids_zos_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("gather_input_ids_zos_tl/q4");
        d_out.get(&mut cuda_out);

        let t_fresh = t2(fresh.as_mut_ptr().cast(), n_seq, 4, 4, dtype::I32);
        let t_sampled = t1(sampled.as_ptr() as *mut c_void, n_prev, dtype::I32);
        let t_predict = t2(predict.as_ptr() as *mut c_void, n_prev, 3, 3, dtype::I32);
        let t_remap = t1(remap.as_ptr() as *mut c_void, n_seq, dtype::I32);
        let t_seqlens = t1(seqlens.as_ptr() as *mut c_void, n_seq, dtype::I32);
        let t_cu = t1(cu.as_ptr() as *mut c_void, n_seq, dtype::I32);
        let mut t_out = t1(ref_out.as_mut_ptr().cast(), total_q, dtype::I32);
        let code = unsafe {
            ffi::d41f_gather_input_ids_zos_ref(
                &t_fresh,
                &t_sampled,
                &t_predict,
                &t_remap,
                &t_seqlens,
                &t_cu,
                &mut t_out,
                max_seqlen_q,
                crate::stream::entry_or_refuse("d41f_gather_input_ids_zos_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        assert_eq!(cuda_out, ref_out, "element mismatch");
    }
}
