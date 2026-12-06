//! The prefill attention operand assembly, device-side.
//!
//! Contract: `csrc/d41f_abi_prefill_attn.h`. The reference builds a prefill
//! layer's attention index with two TileLang calls (`expand_swa_index_tl` over
//! the window pivots and `kv_index_cat_tl` over the window and compressed
//! blocks). The export bound neither this window width nor this
//! `(window, top-k, stride)` tuple, and the tilelang generator is not installed
//! on this host, so the fallback entry writes the complete packed row in one
//! kernel: 128 window columns expanded from the pivots, `topk_cols` compressed
//! columns rebased by `total_k + total_k_swa` with `-1` preserved, any tail
//! `-1`, and the row pad left untouched.
//!
//! Two bodies exist and a build links exactly one: the host oracle in
//! `csrc/prefill_attn_ops.cpp` and the row-per-CTA launcher in
//! `csrc/cuda/prefill_attn_cuda.cu`. [`dispatch_kind`] reports which one this
//! build linked. The production descriptors are int32 `[rows,4]` pivots, int32
//! `[rows,512]` top-k and int32 `[rows,640]` index (row stride 640); a device
//! caller that holds them can pass `Buffer::ptr()` / `Buffer::out_ptr()`
//! directly.

#![allow(dead_code)]

use core::ffi::c_void;

use ds41f_sys::abi::Tensor;

extern "C" {
    fn d41f_prefill_attn_index(
        pivots: *const Tensor,
        topk: *const Tensor,
        index: *mut Tensor,
        out_stride: i32,
        total_k_swa: i32,
        total_k: i32,
        stream: *mut c_void,
    ) -> i32;
    fn d41f_prefill_attn_index_ref(
        pivots: *const Tensor,
        topk: *const Tensor,
        index: *mut Tensor,
        out_stride: i32,
        total_k_swa: i32,
        total_k: i32,
        stream: *mut c_void,
    ) -> i32;
    fn d41f_prefill_attn_index_dispatch_kind() -> i32;
}

/// Whether the compiled device body is linked (`1`) or the host oracle (`0`).
pub fn dispatch_kind() -> i32 {
    // SAFETY: the shim exports this symbol in every build; it returns a constant.
    unsafe { d41f_prefill_attn_index_dispatch_kind() }
}

/// The port's packed index buffer is a `[rows,1,cols]` view of the same bytes
/// (`Buffer::strided([n,1,cols], [padded,cols,1])`), while the ABI entry takes a
/// two-dimensional `[rows,cols]` row-major descriptor. Collapsing the unit axis
/// here keeps the caller from having to mint a second view, and a descriptor of
/// any other rank is passed through so the shared gate names it.
fn index_2d(index: *const Tensor) -> Tensor {
    // SAFETY: the caller passes a live descriptor; `Tensor` is POD and the copy
    // is only used for the duration of the call.
    let mut out = unsafe { *index };
    if out.ndim == 3 && out.shape[1] == 1 {
        out.shape[1] = out.shape[2];
        out.shape[2] = 0;
        out.stride[1] = 1;
        out.stride[2] = 0;
        out.ndim = 2;
    }
    out
}

/// Writes the complete packed attention index row for every row of `index` on
/// the forward's stream.
///
/// `pivots` is `[rows,4]` int32 `(offset1, len1, offset2, len2)`; `topk` is
/// `[rows,topk_cols]` int32 selection (`-1` is the causal pad); `index` is
/// `[rows,cols]` int32 with `cols >= 128 + topk_cols`, row stride `out_stride`,
/// and its row pad is left untouched. `total_k_swa` is the cached SWA prefix and
/// `total_k` the current SWA row count; their sum rebases a compressed index,
/// modulo int32. The call is refused when no device stream is installed.
///
/// # Safety
///
/// Every descriptor must point at a live tensor whose storage outlives the call;
/// the shim reads the two inputs and writes `index`, and retains no pointer.
#[allow(clippy::too_many_arguments)]
pub unsafe fn prefill_attn_index_dev(
    pivots: *const Tensor,
    topk: *const Tensor,
    index: *mut Tensor,
    out_stride: i32,
    total_k_swa: i32,
    total_k: i32,
) -> Result<(), String> {
    let mut out = index_2d(index);
    let stream = crate::stream::entry_or_refuse("d41f_prefill_attn_index");
    // SAFETY: see the function contract; `out` is a stack copy of the caller's
    // descriptor, and the shim does not retain it past the call.
    let code = unsafe {
        d41f_prefill_attn_index(
            pivots,
            topk,
            &mut out,
            out_stride,
            total_k_swa,
            total_k,
            stream,
        )
    };
    crate::status_result(code)
}

/// Host oracle: the same bytes, written by the CPU. The stream is inert, so the
/// oracle can be driven without a device or an installed stream.
///
/// # Safety
///
/// Same descriptor lifetime rule as [`prefill_attn_index_dev`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn prefill_attn_index_ref(
    pivots: *const Tensor,
    topk: *const Tensor,
    index: *mut Tensor,
    out_stride: i32,
    total_k_swa: i32,
    total_k: i32,
) -> Result<(), String> {
    let mut out = index_2d(index);
    // SAFETY: see the function contract; the oracle reads the two inputs and
    // writes `index` on the CPU, and takes no ownership.
    let code = unsafe {
        d41f_prefill_attn_index_ref(
            pivots,
            topk,
            &mut out,
            out_stride,
            total_k_swa,
            total_k,
            core::ptr::null_mut(),
        )
    };
    crate::status_result(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds41f_sys::abi::dtype;

    const PAD: i32 = 0x5A5A_5A5A;

    fn matrix(data: *mut c_void, rows: i64, cols: i64, stride: i64) -> Tensor {
        Tensor {
            data,
            shape: [rows, cols, 0, 0],
            stride: [stride, 1, 0, 0],
            ndim: 2,
            dtype: dtype::I32,
        }
    }

    #[test]
    fn window_topk_and_row_pad_match_the_reference_semantics() {
        let rows = 2usize;
        let topk_cols = 4usize;
        let cols = 128 + topk_cols;
        let stride = 136usize; // four columns of row pad
        let mut pivots = [100, 3, 200, 2, 7, 0, 30, 200];
        let mut topk = [5, -1, 7, 9, -1, -1, -1, -1];
        let mut out = vec![PAD; rows * stride];

        let p = matrix(pivots.as_mut_ptr().cast(), 2, 4, 4);
        let t = matrix(
            topk.as_mut_ptr().cast(),
            2,
            topk_cols as i64,
            topk_cols as i64,
        );
        // The port's packed index is a [rows,1,cols] view of the same bytes; the
        // wrapper must collapse it to the [rows,cols] descriptor the ABI takes.
        let mut o = Tensor {
            data: out.as_mut_ptr().cast(),
            shape: [2, 1, cols as i64, 0],
            stride: [stride as i64, cols as i64, 1, 0],
            ndim: 3,
            dtype: dtype::I32,
        };

        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        unsafe { prefill_attn_index_ref(&p, &t, &mut o, stride as i32, 128, 512) }.expect("prefill index");

        // Row 0: three columns of offset1 + col, two columns of the second
        // segment rebased by -len1, then -1; the top-k block is shifted by
        // total_k + total_k_swa = 640, with -1 preserved.
        assert_eq!(&out[0..5], &[100, 101, 102, 200, 201]);
        assert!(out[5..128].iter().all(|&v| v == -1));
        assert_eq!(&out[128..132], &[645, -1, 647, 649]);
        assert!(out[132..136].iter().all(|&v| v == PAD), "row 0 pad written");

        // Row 1: len1 = 0, so the whole window is the clipped second segment.
        assert_eq!(&out[stride..stride + 4], &[30, 31, 32, 33]);
        assert_eq!(out[stride + 127], 157);
        assert_eq!(&out[stride + 128..stride + 132], &[-1, -1, -1, -1]);
        assert!(
            out[stride + 132..stride + 136].iter().all(|&v| v == PAD),
            "row 1 pad written"
        );
    }

    #[test]
    fn rejects_an_index_narrower_than_window_plus_topk() {
        let mut pivots = [0i32; 8];
        let mut topk = [0i32; 8];
        let mut out = [0i32; 2 * 128];
        let p = matrix(pivots.as_mut_ptr().cast(), 2, 4, 4);
        let t = matrix(topk.as_mut_ptr().cast(), 2, 4, 4);
        let mut o = matrix(out.as_mut_ptr().cast(), 2, 128, 128);
        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        let error = unsafe { prefill_attn_index_ref(&p, &t, &mut o, 128, 0, 0) }.unwrap_err();
        assert!(error.contains("window"), "{error}");
    }

    #[test]
    fn rebase_wraps_in_int32_like_the_device() {
        // total_k + total_k_swa overflows on purpose; the device body adds the
        // two scalars modulo 2^32 and so must the oracle.
        let mut pivots = [0i32; 4];
        let mut topk = [5i32; 4];
        let topk_cols = 4usize;
        let cols = 128 + topk_cols;
        let mut out = vec![0i32; cols];
        let p = matrix(pivots.as_mut_ptr().cast(), 1, 4, 4);
        let t = matrix(
            topk.as_mut_ptr().cast(),
            1,
            topk_cols as i64,
            topk_cols as i64,
        );
        let mut o = matrix(out.as_mut_ptr().cast(), 1, cols as i64, cols as i64);
        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        unsafe { prefill_attn_index_ref(&p, &t, &mut o, cols as i32, 1, i32::MAX) }.expect("prefill index");
        assert_eq!(&out[128..132], &[i32::MIN + 5; 4]);
    }

    #[cfg(not(ds41f_cuda_ops))]
    #[test]
    fn mock_dispatcher_is_the_host_body() {
        // Without the device translation unit the dispatching entry is the host
        // oracle. Referencing it here is also the link-time check that exactly
        // one body of the symbol exists in the archive.
        assert_eq!(dispatch_kind(), 0);
        let mut pivots = [0i32; 4];
        let mut topk = [7i32; 1];
        let cols = 128 + 1;
        let mut out = vec![0i32; cols];
        let p = matrix(pivots.as_mut_ptr().cast(), 1, 4, 4);
        let t = matrix(topk.as_mut_ptr().cast(), 1, 1, 1);
        let mut o = matrix(out.as_mut_ptr().cast(), 1, cols as i64, cols as i64);
        // SAFETY: the descriptors and their buffers outlive the call.
        let code = unsafe {
            d41f_prefill_attn_index(&p, &t, &mut o, cols as i32, 0, 0, core::ptr::null_mut())
        };
        assert_eq!(code, 0, "{}", crate::last_error());
        assert_eq!(out[127], -1);
        assert_eq!(out[128], 7);
    }
}
