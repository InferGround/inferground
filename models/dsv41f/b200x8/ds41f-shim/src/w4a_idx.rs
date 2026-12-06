//! w4a_idx - safe Rust wrappers for the "w4a_idx" operator group.
//!
//! One file per porting task: the FFI declarations and the wrapper that turns a
//! D41F_* status into `Result` live here, so groups never edit the same source.
//!
//! Upstream modules: `swa_index.py`, `compute_seqlens_k_zos.py` and
//! `kv_index_cat.py`. The contract is `csrc/d41f_abi_w4a_idx.h`.
//! Every entry takes int32 slices only: the
//! TileLang kernels are instantiated for int32 and the host reference reproduces
//! the device's int32 wraparound arithmetic, so a slice length or sentinel
//! mismatch surfaces as the shim's message instead of a silent truncation.

#![allow(dead_code)]

use core::ffi::c_void;

use ds41f_sys::abi::{dtype, Tensor};

mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        // The dispatching entries (strong CUDA definitions when
        // DS41F_WITH_CUDA_OPS=1, weak host-reference fallbacks otherwise).
        #[link_name = "d41f_swa_index_expand"]
        pub fn d41f_swa_index_expand_impl(
            pivots: *const Tensor,
            output: *mut Tensor,
            width: i32,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_kv_index_cat"]
        pub fn d41f_kv_index_cat_impl(
            kv_index: *const Tensor,
            kv_ca_index: *const Tensor,
            kv_index_out: *mut Tensor,
            kv_ca_index_out: *mut Tensor,
            total_k_swa: i32,
            total_k: i32,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_seqlens_k_zos"]
        pub fn d41f_seqlens_k_zos_impl(
            seqlens_k: *mut Tensor,
            seqlens_q: *const Tensor,
            remap: *const Tensor,
            prev_num_accepted_tokens: *const Tensor,
            nextn: i32,
            stream: *mut c_void,
        ) -> i32;

        // Always-compiled host oracles (see csrc/d41f_abi_w4a_idx.h).
        #[link_name = "d41f_swa_index_expand_ref"]
        pub fn d41f_swa_index_expand_ref(
            pivots: *const Tensor,
            output: *mut Tensor,
            width: i32,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_kv_index_cat_ref"]
        pub fn d41f_kv_index_cat_ref(
            kv_index: *const Tensor,
            kv_ca_index: *const Tensor,
            kv_index_out: *mut Tensor,
            kv_ca_index_out: *mut Tensor,
            total_k_swa: i32,
            total_k: i32,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_seqlens_k_zos_ref"]
        pub fn d41f_seqlens_k_zos_ref(
            seqlens_k: *mut Tensor,
            seqlens_q: *const Tensor,
            remap: *const Tensor,
            prev_num_accepted_tokens: *const Tensor,
            nextn: i32,
            stream: *mut c_void,
        ) -> i32;
    }

    /// What the safe wrappers call. Unit tests pin the host oracle, because the
    /// oracle tests use shapes that no exported variant covers; the dispatching
    /// entry is exercised by the (ignored) `cuda_parity` tests on a GPU host.
    #[cfg(test)]
    pub use d41f_swa_index_expand_ref as d41f_swa_index_expand;
    #[cfg(not(test))]
    pub use d41f_swa_index_expand_impl as d41f_swa_index_expand;
    #[cfg(test)]
    pub use d41f_kv_index_cat_ref as d41f_kv_index_cat;
    #[cfg(not(test))]
    pub use d41f_kv_index_cat_impl as d41f_kv_index_cat;
    #[cfg(test)]
    pub use d41f_seqlens_k_zos_ref as d41f_seqlens_k_zos;
    #[cfg(not(test))]
    pub use d41f_seqlens_k_zos_impl as d41f_seqlens_k_zos;
}

/// Builds an int32 row-major descriptor with an explicit row stride.
fn row_major_2d(data: *mut c_void, rows: i64, cols: i64, row_stride: i64) -> Tensor {
    Tensor {
        data,
        shape: [rows, cols, 0, 0],
        stride: [row_stride, 1, 0, 0],
        ndim: 2,
        dtype: dtype::I32,
    }
}

/// Expands the two sliding-window segments of every `pivots` row into a dense
/// index row (upstream `expand_swa_index_tl(width)`).
///
/// `pivots` is `n * 4` int32 laid out as `(offset1, len1, offset2, len2)` per
/// row; `output` is exactly `n * width` int32. Columns past `len1 + len2` become
/// `-1`. Returns the shim's message when the C++ side rejects the call.
pub fn swa_index_expand(pivots: &[i32], width: usize, output: &mut [i32]) -> Result<(), String> {
    if pivots.is_empty() {
        return Err("swa_index_expand: pivots is empty".to_string());
    }
    if !pivots.len().is_multiple_of(4) {
        return Err(format!(
            "swa_index_expand: pivots length {} is not a multiple of 4",
            pivots.len()
        ));
    }
    if width == 0 {
        return Err("swa_index_expand: width must be positive".to_string());
    }
    if width > i32::MAX as usize {
        return Err(format!("swa_index_expand: width {width} does not fit in i32"));
    }
    let rows = pivots.len() / 4;
    if output.len() != rows * width {
        return Err(format!(
            "swa_index_expand: output length {} != rows*width {}",
            output.len(),
            rows * width
        ));
    }

    let tp = Tensor::contiguous_2d(pivots.as_ptr().cast_mut().cast(), rows as i64, 4, dtype::I32);
    let mut to = Tensor::contiguous_2d(
        output.as_mut_ptr().cast(),
        rows as i64,
        width as i64,
        dtype::I32,
    );
    // SAFETY: both descriptors point at live Rust buffers for the duration of the
    // call; the shim only reads `pivots` and writes `output`, and takes no
    // ownership of either.
    let code = unsafe { ffi::d41f_swa_index_expand(&tp, &mut to, width as i32, crate::stream::entry_or_refuse("d41f_swa_index_expand")) };
    crate::status_result(code)
}

/// Copies the SWA index block and the rebased CA index block into two strided
/// outputs (upstream `kv_index_cat_tl(dtype, window_size, topk_tokens, out_stride)`).
///
/// `kv_index` is `total_q * window_size` int32, `kv_ca_index` is
/// `(total_q * topk_tokens)`. Both outputs use `out_stride` as their row stride,
/// so a caller can fill two column blocks of one row-padded buffer; the row pad
/// and any tail beyond the last row are left untouched. CA entries that are not
/// `-1` gain `total_k + total_k_swa`, `-1` stays `-1`.
#[allow(clippy::too_many_arguments)]
pub fn kv_index_cat(
    kv_index: &[i32],
    kv_ca_index: &[i32],
    kv_index_out: &mut [i32],
    kv_ca_index_out: &mut [i32],
    window_size: usize,
    topk_tokens: usize,
    out_stride: usize,
    total_k_swa: i32,
    total_k: i32,
) -> Result<(), String> {
    if window_size == 0 || topk_tokens == 0 {
        return Err("kv_index_cat: window_size and topk_tokens must be positive".to_string());
    }
    if out_stride < window_size.max(topk_tokens) {
        return Err(format!(
            "kv_index_cat: out_stride {out_stride} must cover max(window_size {window_size}, \
             topk_tokens {topk_tokens})"
        ));
    }
    if kv_index.is_empty() || !kv_index.len().is_multiple_of(window_size) {
        return Err(format!(
            "kv_index_cat: kv_index length {} is not a positive multiple of window_size {window_size}",
            kv_index.len()
        ));
    }
    let total_q = kv_index.len() / window_size;
    if kv_ca_index.len() != total_q * topk_tokens {
        return Err(format!(
            "kv_index_cat: kv_ca_index length {} != total_q*topk_tokens {}",
            kv_ca_index.len(),
            total_q * topk_tokens
        ));
    }
    let swa_needed = (total_q - 1) * out_stride + window_size;
    if kv_index_out.len() < swa_needed {
        return Err(format!(
            "kv_index_cat: kv_index_out length {} < {swa_needed}",
            kv_index_out.len()
        ));
    }
    let ca_needed = (total_q - 1) * out_stride + topk_tokens;
    if kv_ca_index_out.len() < ca_needed {
        return Err(format!(
            "kv_index_cat: kv_ca_index_out length {} < {ca_needed}",
            kv_ca_index_out.len()
        ));
    }

    let ti_swa = Tensor::contiguous_2d(
        kv_index.as_ptr().cast_mut().cast(),
        total_q as i64,
        window_size as i64,
        dtype::I32,
    );
    let ti_ca = Tensor::contiguous_2d(
        kv_ca_index.as_ptr().cast_mut().cast(),
        total_q as i64,
        topk_tokens as i64,
        dtype::I32,
    );
    let mut to_swa = row_major_2d(
        kv_index_out.as_mut_ptr().cast(),
        total_q as i64,
        window_size as i64,
        out_stride as i64,
    );
    let mut to_ca = row_major_2d(
        kv_ca_index_out.as_mut_ptr().cast(),
        total_q as i64,
        topk_tokens as i64,
        out_stride as i64,
    );
    // SAFETY: the four descriptors point at live Rust buffers for the duration of
    // the call; the shim reads the two inputs, writes the two outputs and takes no
    // ownership.
    let code = unsafe {
        ffi::d41f_kv_index_cat(
            &ti_swa,
            &ti_ca,
            &mut to_swa,
            &mut to_ca,
            total_k_swa,
            total_k,
            crate::stream::entry_or_refuse("d41f_kv_index_cat"),
        )
    };
    crate::status_result(code)
}

/// Recomputes `seqlens_k` for the ZOS decode step, in place (upstream
/// `compute_seqlens_k_zos_tl(nextn)`).
///
/// `seqlens_k[i] += seqlens_q[i]`, plus
/// `prev_num_accepted_tokens[remap[i]] - nextn` when `remap[i] != -1`. A rejected
/// call leaves `seqlens_k` unchanged: the shim validates every `remap` entry
/// before it writes.
pub fn seqlens_k_zos(
    seqlens_k: &mut [i32],
    seqlens_q: &[i32],
    remap: &[i32],
    prev_num_accepted_tokens: &[i32],
    nextn: i32,
) -> Result<(), String> {
    if seqlens_k.is_empty() {
        return Err("seqlens_k_zos: seqlens_k is empty".to_string());
    }
    if seqlens_q.len() != seqlens_k.len() || remap.len() != seqlens_k.len() {
        return Err(format!(
            "seqlens_k_zos: seqlens_q ({}), remap ({}) and seqlens_k ({}) must have the same length",
            seqlens_q.len(),
            remap.len(),
            seqlens_k.len()
        ));
    }
    if prev_num_accepted_tokens.is_empty() {
        return Err("seqlens_k_zos: prev_num_accepted_tokens is empty".to_string());
    }
    if nextn < 1 {
        return Err(format!("seqlens_k_zos: nextn {nextn} must be >= 1"));
    }

    let n_seq = seqlens_k.len() as i64;
    let n_prev_seq = prev_num_accepted_tokens.len() as i64;
    let mut tk = Tensor::contiguous_1d(seqlens_k.as_mut_ptr().cast(), n_seq, dtype::I32);
    let tq = Tensor::contiguous_1d(seqlens_q.as_ptr().cast_mut().cast(), n_seq, dtype::I32);
    let tr = Tensor::contiguous_1d(remap.as_ptr().cast_mut().cast(), n_seq, dtype::I32);
    let tp = Tensor::contiguous_1d(
        prev_num_accepted_tokens.as_ptr().cast_mut().cast(),
        n_prev_seq,
        dtype::I32,
    );
    // SAFETY: the descriptors point at live Rust buffers for the duration of the
    // call; `seqlens_k` is read-modify-written in place and the other three are
    // read only.
    let code = unsafe {
        ffi::d41f_seqlens_k_zos(&mut tk, &tq, &tr, &tp, nextn, crate::stream::entry_or_refuse("d41f_seqlens_k_zos"))
    };
    crate::status_result(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds41f_sys::abi::status;

    /// Three rows covering the three clipping shapes the spec calls out: a tail
    /// of `-1`, an exact `len1 + len2 == width`, and a second segment that runs
    /// past `width`.
    const PIVOTS: [i32; 12] = [
        10, 3, 100, 2, // partial row
        20, 5, 50, 3,  // exactly width
        7, 0, 30, 10,  // second segment longer than width
    ];

    /// Hand-computed expansion of PIVOTS at width 8, all 24 elements listed so a
    /// drifting implementation cannot hide in the middle of a row.
    const SWA_EXPECTED: [i32; 24] = [
        10, 11, 12, 100, 101, -1, -1, -1, // offset1 + col, then offset2 - len1 + col, then -1
        20, 21, 22, 23, 24, 50, 51, 52, // len1 = 5, len2 = 3 covers the row exactly
        30, 31, 32, 33, 34, 35, 36, 37, // len1 = 0, so only the clipped second segment shows
    ];

    /// Descriptor with an explicit dtype, so a test can pass what the safe
    /// wrapper refuses to build (wrong dtype, wrong shape, null data).
    fn raw_2d(data: *mut c_void, rows: i64, cols: i64, row_stride: i64, dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [rows, cols, 0, 0],
            stride: [row_stride, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }

    fn raw_1d(data: *mut c_void, len: i64, dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype,
        }
    }

    #[test]
    fn swa_index_expand_matches_hand_computation() {
        let mut output = [0i32; 3 * 8];
        swa_index_expand(&PIVOTS, 8, &mut output).expect("expand");
        assert_eq!(output, SWA_EXPECTED);
    }

    #[test]
    fn swa_index_expand_wraps_like_the_device() {
        // The upstream oracle feeds offset1 = 2147483645 with width 128, so
        // offset1 + col overflows on purpose. The host reference must wrap in
        // int32 like the kernel instead of saturating or widening to int64.
        let pivots = [i32::MAX, 4, -100, 0];
        let mut output = [7i32; 4];
        swa_index_expand(&pivots, 4, &mut output).expect("expand");
        assert_eq!(output, [i32::MAX, i32::MIN, i32::MIN + 1, i32::MIN + 2]);
    }

    #[test]
    fn negative_second_segment_without_len1_shift_is_caught() {
        // Catches an implementation that expands the second segment as
        // `offset2 + col` and drops the `- len1` rebase: the wrong values land in
        // columns 3..4 of row 0, so the parity gate goes red.
        let mut output = [0i32; 3 * 8];
        swa_index_expand(&PIVOTS, 8, &mut output).expect("expand");
        let mut wrong = SWA_EXPECTED;
        for (col, slot) in wrong[..8].iter_mut().enumerate() {
            let col = col as i32;
            *slot = if col < PIVOTS[1] {
                PIVOTS[0] + col
            } else {
                PIVOTS[2] + col
            };
        }
        assert_ne!(output, wrong);
        assert_eq!(&output[3..5], &[100, 101]);
        assert_eq!(&wrong[3..5], &[103, 104]);
    }

    #[test]
    fn negative_missing_tail_sentinel_is_caught() {
        // Catches an implementation that leaves the out-of-window columns at their
        // previous value instead of writing -1: row 0 has three such columns.
        let mut output = [0i32; 3 * 8];
        swa_index_expand(&PIVOTS, 8, &mut output).expect("expand");
        let mut wrong = SWA_EXPECTED;
        for slot in wrong[..8].iter_mut().skip(5) {
            *slot = 0;
        }
        assert_ne!(output, wrong);
        assert_eq!(&output[5..8], &[-1, -1, -1]);
    }

    #[test]
    fn swa_index_expand_rejects_non_i32_pivots() {
        // The kernels are int32 only: a float descriptor must be rejected with the
        // shim's message rather than reinterpreted as bits.
        let mut pivots = PIVOTS;
        let mut output = [0i32; 24];
        let tp = raw_2d(pivots.as_mut_ptr().cast(), 3, 4, 4, dtype::F32);
        let mut to = raw_2d(output.as_mut_ptr().cast(), 3, 8, 8, dtype::I32);
        // SAFETY: both descriptors point at live buffers that outlive the call.
        let code = unsafe { ffi::d41f_swa_index_expand(&tp, &mut to, 8, core::ptr::null_mut()) };
        assert_eq!(code, status::ERR_UNSUPPORTED);
        assert!(crate::last_error().contains("int32"), "{}", crate::last_error());
    }

    #[test]
    fn swa_index_expand_rejects_width_mismatch() {
        // The factory argument must agree with the output descriptor: here the
        // buffer is 8 wide but the caller asks for 7.
        let mut pivots = PIVOTS;
        let mut output = [0i32; 24];
        let tp = raw_2d(pivots.as_mut_ptr().cast(), 3, 4, 4, dtype::I32);
        let mut to = raw_2d(output.as_mut_ptr().cast(), 3, 8, 8, dtype::I32);
        // SAFETY: both descriptors point at live buffers that outlive the call.
        let code = unsafe { ffi::d41f_swa_index_expand(&tp, &mut to, 7, core::ptr::null_mut()) };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(crate::last_error().contains("width"), "{}", crate::last_error());
    }

    #[test]
    fn seqlens_k_zos_matches_hand_computation() {
        // n_seq = 5 is not a multiple of the kernel's 128-thread block, and remap
        // mixes hits with -1 so both branches of the lane are exercised.
        let mut seqlens_k = [100, 200, 300, 400, 500];
        let seqlens_q = [1, 2, 3, 4, 5];
        let remap = [-1, 0, -1, 2, 1];
        let prev_num_accepted_tokens = [7, 9, 5]; // n_prev_seq = 3
        let nextn = 3;
        seqlens_k_zos(
            &mut seqlens_k,
            &seqlens_q,
            &remap,
            &prev_num_accepted_tokens,
            nextn,
        )
        .expect("zos");
        // i0: 100 + 1                          = 101
        // i1: 200 + 2 + (7 - 3)                = 206
        // i2: 300 + 3                          = 303
        // i3: 400 + 4 + (5 - 3)                = 406
        // i4: 500 + 5 + (9 - 3)                = 511
        assert_eq!(seqlens_k, [101, 206, 303, 406, 511]);
    }

    #[test]
    fn negative_ignoring_the_remap_branch_is_caught() {
        // Catches an implementation that only does `seqlens_k += seqlens_q` and
        // never applies the previous batch's accepted-token correction.
        let mut seqlens_k = [100, 200, 300, 400, 500];
        let seqlens_q = [1, 2, 3, 4, 5];
        let remap = [-1, 0, -1, 2, 1];
        let prev_num_accepted_tokens = [7, 9, 5];
        seqlens_k_zos(
            &mut seqlens_k,
            &seqlens_q,
            &remap,
            &prev_num_accepted_tokens,
            3,
        )
        .expect("zos");
        let mut wrong = [100, 200, 300, 400, 500];
        for i in 0..wrong.len() {
            wrong[i] += seqlens_q[i];
        }
        assert_ne!(seqlens_k, wrong);
        assert_eq!(seqlens_k, [101, 206, 303, 406, 511]);
        assert_eq!(wrong, [101, 202, 303, 404, 505]);
    }

    #[test]
    fn negative_plus_nextn_instead_of_minus_is_caught() {
        // Catches `+ nextn` where the ZOS correction needs `- nextn`: the two
        // differ by 2 * nextn on every remapped sequence.
        let mut seqlens_k = [100, 200, 300, 400, 500];
        let seqlens_q = [1, 2, 3, 4, 5];
        let remap = [-1, 0, -1, 2, 1];
        let prev_num_accepted_tokens = [7, 9, 5];
        seqlens_k_zos(
            &mut seqlens_k,
            &seqlens_q,
            &remap,
            &prev_num_accepted_tokens,
            3,
        )
        .expect("zos");
        let mut wrong = [100, 200, 300, 400, 500];
        for i in 0..wrong.len() {
            wrong[i] += seqlens_q[i];
            if remap[i] != -1 {
                wrong[i] += prev_num_accepted_tokens[remap[i] as usize] + 3;
            }
        }
        assert_ne!(seqlens_k, wrong);
        assert_eq!(wrong, [101, 212, 303, 412, 517]);
    }

    #[test]
    fn seqlens_k_zos_rejects_mismatched_lengths() {
        // A seqlens_q longer than seqlens_k would make the kernel read past its
        // row: the shim must refuse before any lane runs.
        let mut seqlens_k = [1, 2, 3];
        let seqlens_q = [1, 1, 1, 1];
        let remap = [-1, -1, -1];
        let prev_num_accepted_tokens = [0];
        let mut tk = raw_1d(seqlens_k.as_mut_ptr().cast(), 3, dtype::I32);
        let tq = raw_1d(seqlens_q.as_ptr().cast_mut().cast(), 4, dtype::I32);
        let tr = raw_1d(remap.as_ptr().cast_mut().cast(), 3, dtype::I32);
        let tp = raw_1d(prev_num_accepted_tokens.as_ptr().cast_mut().cast(), 1, dtype::I32);
        // SAFETY: the descriptors point at live buffers that outlive the call.
        let code = unsafe {
            ffi::d41f_seqlens_k_zos(&mut tk, &tq, &tr, &tp, 3, core::ptr::null_mut())
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("elements"),
            "{}",
            crate::last_error()
        );
    }

    #[test]
    fn seqlens_k_zos_rejects_out_of_range_remap_before_writing() {
        // remap[i] is a load index into prev_num_accepted_tokens; an out-of-range
        // entry must be rejected, and seqlens_k must come back untouched.
        let mut seqlens_k = [1, 2, 3];
        let seqlens_q = [1, 1, 1];
        let remap = [-1, 5, -1];
        let prev_num_accepted_tokens = [7, 9];
        let err = seqlens_k_zos(&mut seqlens_k, &seqlens_q, &remap, &prev_num_accepted_tokens, 3)
            .expect_err("remap 5 is out of range");
        assert!(err.contains("remap[1]"), "unexpected error: {err}");
        assert_eq!(seqlens_k, [1, 2, 3]);
    }

    #[test]
    fn kv_index_cat_matches_hand_computation() {
        // total_q = 2, window_size = 4, topk_tokens = 3, out_stride = 8: one pad
        // column beyond the 7 concatenated indices, so the strided write and the
        // untouched pad are both visible.
        let kv_index = [5, 6, 7, 8, 9, 10, 11, 12];
        let kv_ca_index = [0, -1, 1, -1, 2, -1];
        let total_k_swa = 100;
        let total_k = 1000;
        let mut kv_index_out = [777i32; 2 * 8];
        let mut kv_ca_index_out = [777i32; 2 * 8];
        kv_index_cat(
            &kv_index,
            &kv_ca_index,
            &mut kv_index_out,
            &mut kv_ca_index_out,
            4,
            3,
            8,
            total_k_swa,
            total_k,
        )
        .expect("cat");
        assert_eq!(
            kv_index_out,
            [
                5, 6, 7, 8, 777, 777, 777, 777, // copied verbatim, pad untouched
                9, 10, 11, 12, 777, 777, 777, 777,
            ]
        );
        // shift = total_k + total_k_swa = 1100; -1 keeps the sentinel.
        assert_eq!(
            kv_ca_index_out,
            [
                1100, -1, 1101, 777, 777, 777, 777, 777, // row 0: 0 -> 1100, 1 -> 1101
                -1, 1102, -1, 777, 777, 777, 777, 777, // row 1: 2 -> 1102
            ]
        );
    }

    #[test]
    fn negative_kv_offset_without_total_k_is_caught() {
        // Catches a rebase that adds only `total_k` (or only `total_k_swa`): the
        // CA indices would point into the SWA block instead of past it.
        let kv_index = [5, 6, 7, 8, 9, 10, 11, 12];
        let kv_ca_index = [0, -1, 1, -1, 2, -1];
        let mut kv_index_out = [777i32; 16];
        let mut kv_ca_index_out = [777i32; 16];
        kv_index_cat(
            &kv_index,
            &kv_ca_index,
            &mut kv_index_out,
            &mut kv_ca_index_out,
            4,
            3,
            8,
            100,
            1000,
        )
        .expect("cat");
        let mut wrong = [777i32; 16];
        for row in 0..2 {
            for col in 0..3 {
                let value = kv_ca_index[row * 3 + col];
                wrong[row * 8 + col] = if value == -1 { -1 } else { value + 1000 };
            }
        }
        assert_ne!(kv_ca_index_out, wrong);
        assert_eq!(kv_ca_index_out[0], 1100);
        assert_eq!(wrong[0], 1000);
    }

    #[test]
    fn negative_kv_sentinel_rebased_is_caught() {
        // Catches a rebase that also adds the offset to the -1 sentinel: row 0
        // column 1 would become 1099 instead of staying -1.
        let kv_index = [5, 6, 7, 8, 9, 10, 11, 12];
        let kv_ca_index = [0, -1, 1, -1, 2, -1];
        let mut kv_index_out = [777i32; 16];
        let mut kv_ca_index_out = [777i32; 16];
        kv_index_cat(
            &kv_index,
            &kv_ca_index,
            &mut kv_index_out,
            &mut kv_ca_index_out,
            4,
            3,
            8,
            100,
            1000,
        )
        .expect("cat");
        let mut wrong = kv_ca_index_out;
        for row in 0..2 {
            for col in 0..3 {
                if kv_ca_index[row * 3 + col] == -1 {
                    wrong[row * 8 + col] = -1 + 1100;
                }
            }
        }
        assert_ne!(kv_ca_index_out, wrong);
        assert_eq!(kv_ca_index_out[1], -1);
        assert_eq!(wrong[1], 1099);
    }

    #[test]
    fn negative_kv_compact_layout_is_caught() {
        // Catches an implementation that ignores out_stride and packs both blocks
        // at their own row width: row 1 would start at index 4 instead of 8.
        let kv_index = [5, 6, 7, 8, 9, 10, 11, 12];
        let kv_ca_index = [0, -1, 1, -1, 2, -1];
        let mut kv_index_out = [777i32; 16];
        let mut kv_ca_index_out = [777i32; 16];
        kv_index_cat(
            &kv_index,
            &kv_ca_index,
            &mut kv_index_out,
            &mut kv_ca_index_out,
            4,
            3,
            8,
            100,
            1000,
        )
        .expect("cat");
        let mut compact = [777i32; 16];
        compact[..8].copy_from_slice(&kv_index);
        assert_ne!(kv_index_out, compact);
        assert_eq!(kv_index_out[8], 9);
        assert_eq!(compact[8], 777);
    }

    #[test]
    fn kv_index_cat_rejects_null_descriptor() {
        // A missing input must be reported, not dereferenced.
        let kv_index = [5, 6, 7, 8];
        let kv_ca_index = [0, -1, 1];
        let mut kv_index_out = [0i32; 4];
        let ti_swa = raw_2d(kv_index.as_ptr().cast_mut().cast(), 1, 4, 4, dtype::I32);
        let ti_ca = raw_2d(kv_ca_index.as_ptr().cast_mut().cast(), 1, 3, 3, dtype::I32);
        let mut to_swa = raw_2d(kv_index_out.as_mut_ptr().cast(), 1, 4, 4, dtype::I32);
        // SAFETY: every non-null descriptor points at a live buffer; the null one
        // is the argument under test and the shim only checks it.
        let code = unsafe {
            ffi::d41f_kv_index_cat(
                &ti_swa,
                &ti_ca,
                &mut to_swa,
                core::ptr::null_mut(),
                0,
                0,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            crate::last_error().contains("null"),
            "{}",
            crate::last_error()
        );
    }

    #[test]
    fn wrappers_reject_buffer_length_mismatches() {
        // The safe wrappers check slice lengths before touching the ABI, so a
        // caller that miscomputes a shape gets a Rust-side error naming the buffer.
        let mut output = [0i32; 7];
        let err = swa_index_expand(&PIVOTS, 8, &mut output).expect_err("short output");
        assert!(err.contains("output length"), "unexpected error: {err}");

        let mut kv_index_out = [0i32; 8];
        let mut kv_ca_index_out = [0i32; 8];
        let err = kv_index_cat(
            &[5, 6, 7, 8, 9, 10, 11, 12],
            &[0, -1, 1, -1, 2, -1],
            &mut kv_index_out,
            &mut kv_ca_index_out,
            4,
            3,
            3,
            100,
            1000,
        )
        .expect_err("out_stride 3 cannot hold the 4-wide SWA row");
        assert!(err.contains("out_stride"), "unexpected error: {err}");

        let mut seqlens_k = [1, 2, 3];
        let err = seqlens_k_zos(&mut seqlens_k, &[1, 1], &[-1, -1, -1], &[0], 3)
            .expect_err("length mismatch");
        assert!(err.contains("same length"), "unexpected error: {err}");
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
/// B200 instead of comparing anything.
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
        fn d41f_cuda_w4a_idx_kv_variant_count() -> i32;
        fn d41f_cuda_w4a_idx_kv_last_variant() -> *const core::ffi::c_char;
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
            let rc = unsafe {
                cudaMemcpy(
                    self.ptr,
                    values.as_ptr().cast(),
                    self.bytes,
                    H2D,
                )
            };
            assert_eq!(rc, 0, "cudaMemcpy H2D");
        }

        fn get<T: Copy>(&self, values: &mut [T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "get size");
            let rc = unsafe {
                cudaMemcpy(
                    values.as_mut_ptr().cast(),
                    self.ptr,
                    self.bytes,
                    D2H,
                )
            };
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

    fn t1(ptr: *mut c_void, len: i64) -> Tensor {
        Tensor {
            data: ptr,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype: dtype::I32,
        }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, stride: i64) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [stride, 1, 0, 0],
            ndim: 2,
            dtype: dtype::I32,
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
            unsafe { d41f_cuda_w4a_idx_kv_variant_count() },
            13,
            "launcher variant count"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_w4a_idx_kv_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_swa_index_expand() {
        assert_cuda_path();
        // Bound variants: expand_swa_index_tl/{width64,width1024,width4096}.
        let rows = 8i64;
        for (width, variant) in [
            (64i64, "expand_swa_index_tl/width64"),
            (1024, "expand_swa_index_tl/width1024"),
            (4096, "expand_swa_index_tl/width4096"),
        ] {
            let mut pivots = det((rows * 4) as usize, 11);
            // A wrapping row: the device and the oracle both compute in int32.
            pivots[4] = 2147483645;
            pivots[5] = 4;
            let mut cuda_out = vec![0i32; (rows * width) as usize];
            let mut ref_out = vec![0i32; (rows * width) as usize];

            let d_piv = Dev::new(core::mem::size_of_val(&pivots[..]));
            d_piv.put(&pivots);
            let d_out = Dev::new(core::mem::size_of_val(&cuda_out[..]));
            d_out.put(&cuda_out);
            let tp = t2(d_piv.ptr, rows, 4, 4);
            let mut to = t2(d_out.ptr, rows, width, width);
            let code = unsafe {
                ffi::d41f_swa_index_expand_impl(
                    &tp,
                    &mut to,
                    width as i32,
                    crate::stream::entry_or_refuse("d41f_swa_index_expand_impl"),
                )
            };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            assert_variant(variant);
            d_out.get(&mut cuda_out);

            let tp = t2(pivots.as_mut_ptr().cast(), rows, 4, 4);
            let mut to = t2(ref_out.as_mut_ptr().cast(), rows, width, width);
            let code = unsafe {
                ffi::d41f_swa_index_expand_ref(
                    &tp,
                    &mut to,
                    width as i32,
                    crate::stream::entry_or_refuse("d41f_swa_index_expand_ref"),
                )
            };
            assert_eq!(code, status::OK, "ref {variant}: {}", crate::last_error());
            assert_eq!(cuda_out, ref_out, "{variant}: element mismatch");
        }
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_kv_index_cat() {
        assert_cuda_path();
        // Bound variants: w128_t128_s128, w512_t512_s640, w2048_t1024_s2176.
        let total_q = 8i64;
        for (window, topk, out_stride, variant) in [
            (128i64, 128i64, 128i64, "kv_index_cat_tl/w128_t128_s128"),
            (512, 512, 640, "kv_index_cat_tl/w512_t512_s640"),
            (2048, 1024, 2176, "kv_index_cat_tl/w2048_t1024_s2176"),
        ] {
            let mut swa = det((total_q * window) as usize, 21);
            let mut ca = det((total_q * topk) as usize, 22);
            for i in (0..ca.len()).step_by(7) {
                ca[i] = -1;
            }
            let total_k = 1000i32;
            let total_k_swa = 200i32;
            let mut cuda_swa_out = vec![0x5a5a_5a5ai32; (total_q * out_stride) as usize];
            let mut cuda_ca_out = vec![0x5a5a_5a5ai32; (total_q * out_stride) as usize];
            let mut ref_swa_out = cuda_swa_out.clone();
            let mut ref_ca_out = cuda_ca_out.clone();

            let d_swa = Dev::new(core::mem::size_of_val(&swa[..]));
            d_swa.put(&swa);
            let d_ca = Dev::new(core::mem::size_of_val(&ca[..]));
            d_ca.put(&ca);
            let sbytes = core::mem::size_of_val(&cuda_swa_out[..]);
            let d_swa_out = Dev::new(sbytes);
            d_swa_out.put(&cuda_swa_out);
            let d_ca_out = Dev::new(core::mem::size_of_val(&cuda_ca_out[..]));
            d_ca_out.put(&cuda_ca_out);

            let ti_swa = t2(d_swa.ptr, total_q, window, window);
            let ti_ca = t2(d_ca.ptr, total_q, topk, topk);
            let mut to_swa = t2(d_swa_out.ptr, total_q, window, out_stride);
            let mut to_ca = t2(d_ca_out.ptr, total_q, topk, out_stride);
            let code = unsafe {
                ffi::d41f_kv_index_cat_impl(
                    &ti_swa,
                    &ti_ca,
                    &mut to_swa,
                    &mut to_ca,
                    total_k_swa,
                    total_k,
                    crate::stream::entry_or_refuse("d41f_kv_index_cat_impl"),
                )
            };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            assert_variant(variant);
            d_swa_out.get(&mut cuda_swa_out);
            d_ca_out.get(&mut cuda_ca_out);

            let ti_swa = t2(swa.as_mut_ptr().cast(), total_q, window, window);
            let ti_ca = t2(ca.as_mut_ptr().cast(), total_q, topk, topk);
            let mut to_swa = t2(ref_swa_out.as_mut_ptr().cast(), total_q, window, out_stride);
            let mut to_ca = t2(ref_ca_out.as_mut_ptr().cast(), total_q, topk, out_stride);
            let code = unsafe {
                ffi::d41f_kv_index_cat_ref(
                    &ti_swa,
                    &ti_ca,
                    &mut to_swa,
                    &mut to_ca,
                    total_k_swa,
                    total_k,
                    crate::stream::entry_or_refuse("d41f_kv_index_cat_ref"),
                )
            };
            assert_eq!(code, status::OK, "ref {variant}: {}", crate::last_error());
            assert_eq!(cuda_swa_out, ref_swa_out, "{variant}: swa element mismatch");
            assert_eq!(cuda_ca_out, ref_ca_out, "{variant}: ca element mismatch");
        }
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_seqlens_k_zos() {
        assert_cuda_path();
        // Bound variants: compute_seqlens_k_zos_tl/{nextn1,nextn3}.
        let n_seq = 130i64;
        let n_prev = 5i64;
        for (nextn, variant) in [
            (1i32, "compute_seqlens_k_zos_tl/nextn1"),
            (3, "compute_seqlens_k_zos_tl/nextn3"),
        ] {
            let seeded = det(n_seq as usize, 31);
            let seqlens_q = det(n_seq as usize, 32);
            let mut remap = det(n_seq as usize, 33);
            for value in remap.iter_mut() {
                *value = match *value % 6 {
                    5 => -1,
                    other => other,
                };
            }
            let prev = det(n_prev as usize, 34);
            let mut cuda_k = seeded.clone();
            let mut ref_k = seeded.clone();

            let d_k = Dev::new(core::mem::size_of_val(&cuda_k[..]));
            d_k.put(&cuda_k);
            let d_q = Dev::new(core::mem::size_of_val(&seqlens_q[..]));
            d_q.put(&seqlens_q);
            let d_remap = Dev::new(core::mem::size_of_val(&remap[..]));
            d_remap.put(&remap);
            let d_prev = Dev::new(core::mem::size_of_val(&prev[..]));
            d_prev.put(&prev);

            let mut tk = t1(d_k.ptr, n_seq);
            let tq = t1(d_q.ptr, n_seq);
            let tr = t1(d_remap.ptr, n_seq);
            let tp = t1(d_prev.ptr, n_prev);
            let code = unsafe {
                ffi::d41f_seqlens_k_zos_impl(&mut tk, &tq, &tr, &tp, nextn, crate::stream::entry_or_refuse("d41f_seqlens_k_zos_impl"))
            };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            assert_variant(variant);
            d_k.get(&mut cuda_k);

            let mut tk = t1(ref_k.as_mut_ptr().cast(), n_seq);
            let tq = t1(seqlens_q.as_ptr().cast_mut().cast(), n_seq);
            let tr = t1(remap.as_ptr().cast_mut().cast(), n_seq);
            let tp = t1(prev.as_ptr().cast_mut().cast(), n_prev);
            let code = unsafe {
                ffi::d41f_seqlens_k_zos_ref(&mut tk, &tq, &tr, &tp, nextn, crate::stream::entry_or_refuse("d41f_seqlens_k_zos_ref"))
            };
            assert_eq!(code, status::OK, "ref {variant}: {}", crate::last_error());
            assert_eq!(cuda_k, ref_k, "{variant}: element mismatch");
        }
    }
}
