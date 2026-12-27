//! Host FFI and CPU reference for Hy4f SWA 576-slot circular ring buffer kernels.

#[cfg(not(hy4f_no_cuda))]
use crate::error::check_rt;
use crate::error::Result;
use crate::host::Stream;

pub const SWA_WINDOW: usize = 512;
pub const SWA_RING_SLOTS: usize = 576;
pub const SWA_RING_PAGES: usize = 9;
pub const PAGE_TOKENS: usize = 64;

#[cfg(not(hy4f_no_cuda))]
extern "C" {
    fn hy4f_swa_ring_write_slots(
        positions: *const i32,
        req_indices: *const i32,
        ring_pages: *const i32,
        out_write_slots: *mut i32,
        num_tokens: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;

    fn hy4f_swa_ring_window_indices(
        positions: *const i32,
        req_indices: *const i32,
        ring_pages: *const i32,
        out_indices: *mut i32,
        num_tokens: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}

/// Compute physical KV write slots in each request's 576-slot ring buffer.
///
/// # Safety
/// Device pointers must be valid for `num_tokens` entries (`ring_pages`: `[num_reqs, 9]`).
pub unsafe fn launch_swa_ring_write_slots(
    positions: *const i32,
    req_indices: *const i32,
    ring_pages: *const i32,
    out_write_slots: *mut i32,
    num_tokens: i32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_swa_ring_write_slots(
                positions,
                req_indices,
                ring_pages,
                out_write_slots,
                num_tokens,
                stream.as_raw(),
            ),
            "hy4f_swa_ring_write_slots",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (positions, req_indices, ring_pages, out_write_slots, num_tokens, stream);
        Ok(())
    }
}

/// Build `[num_tokens, 512]` physical KV slot indices for SWA causal attention.
///
/// # Safety
/// Device pointers must be valid for `num_tokens` tokens (`out_indices`: `[num_tokens, 512]`).
pub unsafe fn launch_swa_ring_window_indices(
    positions: *const i32,
    req_indices: *const i32,
    ring_pages: *const i32,
    out_indices: *mut i32,
    num_tokens: i32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_swa_ring_window_indices(
                positions,
                req_indices,
                ring_pages,
                out_indices,
                num_tokens,
                stream.as_raw(),
            ),
            "hy4f_swa_ring_window_indices",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (positions, req_indices, ring_pages, out_indices, num_tokens, stream);
        Ok(())
    }
}

/// CPU reference: map logical token position `pos` to physical slot in the 576-slot ring.
#[inline]
pub fn ring_physical_slot_host(ring_pages: &[i32; SWA_RING_PAGES], pos: i32) -> i32 {
    let r = (pos as usize) % SWA_RING_SLOTS;
    ring_pages[r / PAGE_TOKENS] * (PAGE_TOKENS as i32) + (r % PAGE_TOKENS) as i32
}

/// CPU reference: build `[512]` causal window physical slots for `pos`.
pub fn swa_window_indices_host(ring_pages: &[i32; SWA_RING_PAGES], pos: i32) -> [i32; SWA_WINDOW] {
    let mut out = [-1i32; SWA_WINDOW];
    if pos < 0 {
        return out;
    }
    let lo = (pos - (SWA_WINDOW as i32 - 1)).max(0);
    let len = (pos - lo + 1) as usize;
    for (i, slot) in out.iter_mut().enumerate().take(len) {
        *slot = ring_physical_slot_host(ring_pages, lo + i as i32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_survives_dfly_block6_rollback_without_overwriting_active_window() {
        let pages = [10, 11, 12, 13, 14, 15, 16, 17, 18];
        let anchor = 10_000;
        let active = swa_window_indices_host(&pages, anchor - 1);
        let active_set: std::collections::BTreeSet<i32> = active.iter().copied().collect();
        assert_eq!(active_set.len(), SWA_WINDOW);
        // Speculative verify writes 6 tokens at anchor..anchor+5; none may collide with active window!
        for k in 0..6 {
            let wslot = ring_physical_slot_host(&pages, anchor + k);
            assert!(!active_set.contains(&wslot), "draft k={k} collided with active window");
        }
    }
}
