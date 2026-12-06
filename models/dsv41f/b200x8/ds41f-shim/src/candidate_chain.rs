//! One decode row's whole candidate chain, device-side.
//!
//! Contract: `csrc/d41f_abi_candidate_chain.h`. The chain is block max over the
//! indexer's score row, the block top-k, the compact layout, the token top-k and
//! the restore of the compact indices to token positions -- the host chain the
//! decode step runs today, which starts with a full score-row read-back. The
//! entry exists so a captured 512-token decode step has no read-back here.

use core::ffi::c_void;

use ds41f_sys::abi::Tensor;

extern "C" {
    fn d41f_candidate_chain_decode(scores: *const Tensor, valid_lens: *const Tensor,
                                   blocks: *mut Tensor,
                                   valid_blocks: *mut Tensor, indices: *mut Tensor,
                                   selected: *mut Tensor, extra_len: *mut Tensor, mode: i32,
                                   block_size: i32, topk_blocks: i32, top_k: i32,
                                   workspace: *mut c_void, workspace_bytes: i64,
                                   stream: *mut c_void) -> i32;
    fn d41f_candidate_chain_dispatch_kind() -> i32;
}

/// Whether the compiled device body is linked (`1`) or the host composition (`0`).
pub fn dispatch_kind() -> i32 {
    // SAFETY: the shim exports this symbol in every build; it returns a constant.
    unsafe { d41f_candidate_chain_dispatch_kind() }
}

/// The chain over one row, writing `blocks`/`valid_blocks` (mode 0 only),
/// `indices`, `selected` and `extra_len` as the contract describes. Mode 1 reads
/// `blocks`/`valid_blocks` as the source's published set. `workspace` is device
/// scratch for a compact row wider than 1024 columns (the prefill's 2048-slot
/// rows); a null pointer is fine for the decode's 512-token shape.
///
/// # Safety
///
/// Every descriptor and `workspace` (when non-null, `workspace_bytes` long) must point
/// at live storage that outlives the call on `stream`; the entry validates the
/// descriptors before it writes and retains no pointer.
#[allow(clippy::too_many_arguments)]
pub unsafe fn candidate_chain_decode(
    scores: *const Tensor,
    valid_lens: *const Tensor,
    blocks: *mut Tensor,
    valid_blocks: *mut Tensor,
    indices: *mut Tensor,
    selected: *mut Tensor,
    extra_len: *mut Tensor,
    mode: i32,
    block_size: i32,
    topk_blocks: i32,
    top_k: i32,
    workspace: *mut c_void,
    workspace_bytes: i64,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: the callers pass live descriptors; the entry validates them before
    // it writes and does not retain the pointers.
    unsafe {
        d41f_candidate_chain_decode(scores, valid_lens, blocks, valid_blocks, indices, selected,
                                    extra_len, mode, block_size, topk_blocks, top_k, workspace,
                                    workspace_bytes, stream)
    }
}
