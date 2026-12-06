//! R3 probes and expert placement helpers: bindings of `cuda/pro_r3_probe.cu`.
//!
//! `local_route_on` rewrites prefill expert routes so that no token leaves its
//! rank; it exists to time the cross-rank share of the fused MoE kernel and
//! makes the model output wrong. `route_log_on` copies the expert ids of a
//! decode MegaMoE call into a device ring for offline replay, and `route_hist_on`
//! accumulates per-layer prefill expert counts; neither changes the model. `expert_remap_on`
//! maps the router's logical expert ids to placed physical ids (a static placement table, used to
//! measure what a balanced placement buys).
//! A no-CUDA build has no fallback.

use crate::DeviceBuf;
use std::ffi::c_void;

#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_r3_local_route_on(ids: *mut c_void, rows: u32, first: i32, local: i32, stream: *mut c_void) -> i32;
    fn ig_pro_r3_route_log_on(
        ids: *const c_void, rows: u32, ring: *mut c_void, ring_rows: *mut c_void, counter: *mut c_void, steps: u32,
        layer: u32, stream: *mut c_void,
    ) -> i32;
    fn ig_pro_r3_route_hist_on(ids: *const c_void, rows: u32, hist: *mut c_void, layer: u32, stream: *mut c_void) -> i32;
    fn ig_pro_r3_expert_remap_on(
        src: *const c_void, dst: *mut c_void, rows: u32, table: *const c_void, layer: u32, stream: *mut c_void,
    ) -> i32;
    fn ig_pro_r3_checksum_on(data: *const c_void, bytes: u64, base: u64, out: *mut c_void, stream: *mut c_void) -> i32;
    fn ig_pro_r3_copy_on(dst: *mut c_void, src: *const c_void, bytes: u64, stream: *mut c_void) -> i32;
    fn ig_pro_r3_zero_on(dst: *mut c_void, bytes: u64, stream: *mut c_void) -> i32;
    fn ig_pro_r3_swap_on(a: *mut c_void, b: *mut c_void, bytes: u64, stream: *mut c_void) -> i32;
    fn ig_pro_r3_row_checksums_on(data: *const c_void, rows: u32, words: u32, out: *mut c_void, stream: *mut c_void) -> i32;
}

/// R3 online expert balance: swap two disjoint device spans of `bytes` (a multiple of four).
///
/// # Safety
/// Both spans are resident on the current device, disjoint, and otherwise unused until `stream`
/// has executed the launch.
pub unsafe fn swap_on(a: *mut c_void, b: *mut c_void, bytes: usize, stream: *mut c_void) -> Result<(), String> {
    if a.is_null() || b.is_null() || bytes == 0 || bytes % 4 != 0 || stream.is_null() {
        return Err("Pro R3 device swap geometry differs".into());
    }
    #[cfg(ig_no_cuda)]
    return Err("Pro R3 device swap requires a CUDA build".into());
    #[cfg(not(ig_no_cuda))]
    match unsafe { ig_pro_r3_swap_on(a, b, bytes as u64, stream) } {
        0 => Ok(()),
        code => Err(format!("Pro R3 device swap CUDA status {code}")),
    }
}

/// R3 online expert balance: position-weighted checksums of the `rows` rows of `row_bytes`
/// each at `data`, written as U64 to `out` from byte `offset` (a multiple of eight).
///
/// # Safety
/// `data` addresses `rows * row_bytes` resident device bytes that nothing writes until `stream`
/// has executed the launch; `out` stays resident as long.
pub unsafe fn row_checksums_on(
    data: *const c_void, rows: usize, row_bytes: usize, out: &mut DeviceBuf, offset: usize, stream: *mut c_void,
) -> Result<(), String> {
    if data.is_null() || rows == 0 || row_bytes == 0 || row_bytes % 4 != 0 || offset % 8 != 0
        || out.bytes() < offset + rows * 8 || stream.is_null()
    {
        return Err("Pro R3 row checksum geometry differs".into());
    }
    #[cfg(ig_no_cuda)]
    return Err("Pro R3 row checksums require a CUDA build".into());
    #[cfg(not(ig_no_cuda))]
    match unsafe { ig_pro_r3_row_checksums_on(data, rows as u32, (row_bytes / 4) as u32, out.ptr_mut_at(offset), stream) } {
        0 => Ok(()),
        code => Err(format!("Pro R3 row checksums CUDA status {code}")),
    }
}

/// R3 online expert balance: zero `bytes` (a multiple of eight) at `dst` with a kernel on `stream`.
///
/// # Safety
/// The range is addressable by kernels of the current device and otherwise unused until
/// `stream` has executed the launch.
pub unsafe fn zero_on(dst: *mut c_void, bytes: usize, stream: *mut c_void) -> Result<(), String> {
    if dst.is_null() || bytes == 0 || bytes % 8 != 0 || stream.is_null() {
        return Err("Pro R3 device zero geometry differs".into());
    }
    #[cfg(ig_no_cuda)]
    return Err("Pro R3 device zero requires a CUDA build".into());
    #[cfg(not(ig_no_cuda))]
    match unsafe { ig_pro_r3_zero_on(dst, bytes as u64, stream) } {
        0 => Ok(()),
        code => Err(format!("Pro R3 device zero CUDA status {code}")),
    }
}

/// R3 online expert balance: add the position-weighted checksum of `bytes` device bytes at
/// `data` to the U64 at `out[index]`; `base` offsets the word positions.
///
/// # Safety
/// `data` addresses `bytes` resident device bytes (a multiple of four) that nothing writes
/// until `stream` has executed the launch; `out` stays resident as long.
pub unsafe fn checksum_on(
    data: *const c_void, bytes: usize, base: u64, out: &mut DeviceBuf, index: usize, stream: *mut c_void,
) -> Result<(), String> {
    if data.is_null() || bytes == 0 || bytes % 4 != 0 || out.bytes() < (index + 1) * 8 || stream.is_null() {
        return Err("Pro R3 checksum geometry differs".into());
    }
    #[cfg(ig_no_cuda)]
    return Err("Pro R3 checksum requires a CUDA build".into());
    #[cfg(not(ig_no_cuda))]
    match unsafe { ig_pro_r3_checksum_on(data, bytes as u64, base, out.ptr_mut_at(index * 8), stream) } {
        0 => Ok(()),
        code => Err(format!("Pro R3 checksum CUDA status {code}")),
    }
}

/// R3 online expert balance: copy `bytes` (a multiple of eight) from `src` to `dst` with a
/// kernel on `stream`; either range may lie in a peer's mapped MegaMoE workspace.
///
/// # Safety
/// Both ranges are addressable by kernels of the current device, do not overlap, and stay
/// valid and otherwise unused until `stream` has executed the copy.
pub unsafe fn copy_on(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> Result<(), String> {
    if dst.is_null() || src.is_null() || bytes == 0 || bytes % 8 != 0 || stream.is_null() {
        return Err("Pro R3 device copy geometry differs".into());
    }
    #[cfg(ig_no_cuda)]
    return Err("Pro R3 device copy requires a CUDA build".into());
    #[cfg(not(ig_no_cuda))]
    match unsafe { ig_pro_r3_copy_on(dst, src, bytes as u64, stream) } {
        0 => Ok(()),
        code => Err(format!("Pro R3 device copy CUDA status {code}")),
    }
}

/// Experts per MoE layer (matches `cuda/pro_r3_probe.cu`).
pub const ROUTE_EXPERTS: usize = 384;

/// Byte extent of the prefill expert histogram (`ROUTE_LAYERS` x 384 U32).
pub const fn route_hist_bytes() -> usize {
    ROUTE_LAYERS * ROUTE_EXPERTS * 4
}

/// R3 measurement: add one prefill call's `rows` x 6 expert ids to `hist[layer]`.
///
/// # Safety
/// The buffers stay resident until `stream` has executed the launch.
pub unsafe fn route_hist_on(
    ids: &DeviceBuf, rows: usize, hist: &mut DeviceBuf, layer: usize, stream: *mut c_void,
) -> Result<(), String> {
    if rows == 0 || layer >= ROUTE_LAYERS || ids.bytes() < rows * 6 * 4 || hist.bytes() < route_hist_bytes()
        || stream.is_null()
    {
        return Err("Pro R3 route histogram geometry differs".into());
    }
    #[cfg(ig_no_cuda)]
    return Err("Pro R3 route histogram requires a CUDA build".into());
    #[cfg(not(ig_no_cuda))]
    match unsafe { ig_pro_r3_route_hist_on(ids.ptr(), rows as u32, hist.ptr_mut(), layer as u32, stream) } {
        0 => Ok(()),
        code => Err(format!("Pro R3 route histogram CUDA status {code}")),
    }
}

/// R3 measurement: the same counts into `hist[step][layer]` of a `steps` x `ROUTE_LAYERS` x 384 U32
/// buffer, so the prefill expert load can be read step by step.
///
/// # Safety
/// The buffers stay resident until `stream` has executed the launch.
pub unsafe fn route_hist_step_on(
    ids: &DeviceBuf, rows: usize, hist: &mut DeviceBuf, step: usize, steps: usize, layer: usize, stream: *mut c_void,
) -> Result<(), String> {
    if rows == 0 || layer >= ROUTE_LAYERS || step >= steps || ids.bytes() < rows * 6 * 4
        || hist.bytes() < steps * route_hist_bytes() || stream.is_null()
    {
        return Err("Pro R3 route step histogram geometry differs".into());
    }
    #[cfg(ig_no_cuda)]
    return Err("Pro R3 route histogram requires a CUDA build".into());
    #[cfg(not(ig_no_cuda))]
    match unsafe {
        let base = (hist.ptr_mut() as *mut u8).add(step * route_hist_bytes()) as *mut c_void;
        ig_pro_r3_route_hist_on(ids.ptr(), rows as u32, base, layer as u32, stream)
    } {
        0 => Ok(()),
        code => Err(format!("Pro R3 route histogram CUDA status {code}")),
    }
}

/// R3 expert placement: `dst[i] = table[layer][src[i]]` for the `rows` x 6 routed
/// ids (masked ids pass through). `table` holds `ROUTE_LAYERS` x 384 I32.
///
/// # Safety
/// The buffers stay resident (and at fixed addresses under graph capture)
/// until `stream` has executed the launch; `dst` does not alias `src`.
pub unsafe fn expert_remap_on(
    src: &DeviceBuf, dst: &mut DeviceBuf, rows: usize, table: &DeviceBuf, layer: usize, stream: *mut c_void,
) -> Result<(), String> {
    if layer >= ROUTE_LAYERS || src.bytes() < rows * 6 * 4 || dst.bytes() < rows * 6 * 4
        || table.bytes() < ROUTE_LAYERS * ROUTE_EXPERTS * 4 || stream.is_null()
    {
        return Err("Pro R3 expert remap geometry differs".into());
    }
    #[cfg(ig_no_cuda)]
    return Err("Pro R3 expert remap requires a CUDA build".into());
    #[cfg(not(ig_no_cuda))]
    match unsafe {
        ig_pro_r3_expert_remap_on(src.ptr(), dst.ptr_mut(), rows as u32, table.ptr(), layer as u32, stream)
    } {
        0 => Ok(()),
        code => Err(format!("Pro R3 expert remap CUDA status {code}")),
    }
}

/// Layers and rows per step the route ring holds (matches `cuda/pro_r3_probe.cu`).
pub const ROUTE_LAYERS: usize = 64;
pub const ROUTE_ROWS: usize = 64;

/// Byte extents of a route ring of `steps` steps: (ids ring, row counts).
pub fn route_ring_bytes(steps: usize) -> (usize, usize) {
    (steps * ROUTE_LAYERS * ROUTE_ROWS * 6 * 4, steps * ROUTE_LAYERS * 4)
}

/// Record `rows` rows of six I32 expert ids for `layer` into the route ring.
///
/// # Safety
/// All buffers stay resident (and at fixed addresses under graph capture)
/// until `stream` has executed the launch.
#[allow(clippy::too_many_arguments)]
pub unsafe fn route_log_on(
    ids: &DeviceBuf, rows: usize, ring: &mut DeviceBuf, ring_rows: &mut DeviceBuf, counter: &mut DeviceBuf,
    steps: usize, layer: usize, stream: *mut c_void,
) -> Result<(), String> {
    let (ring_bytes, rows_bytes) = route_ring_bytes(steps);
    if rows == 0 || rows > ROUTE_ROWS || layer >= ROUTE_LAYERS || ids.bytes() < rows * 6 * 4
        || ring.bytes() < ring_bytes || ring_rows.bytes() < rows_bytes || counter.bytes() < 4 || stream.is_null()
    {
        return Err("Pro R3 route log geometry differs".into());
    }
    #[cfg(ig_no_cuda)]
    return Err("Pro R3 route log requires a CUDA build".into());
    #[cfg(not(ig_no_cuda))]
    match unsafe {
        ig_pro_r3_route_log_on(
            ids.ptr(), rows as u32, ring.ptr_mut(), ring_rows.ptr_mut(), counter.ptr_mut(), steps as u32,
            layer as u32, stream,
        )
    } {
        0 => Ok(()),
        code => Err(format!("Pro R3 route log CUDA status {code}")),
    }
}

/// Reroute `rows` rows of six I32 expert ids to six distinct experts of
/// `first .. first + local`, in place, on `stream`.
///
/// # Safety
/// `ids` stays resident and unread by other streams until `stream` reaches
/// this launch; the caller routes the same rows through the MoE afterwards.
pub unsafe fn local_route_on(
    ids: &DeviceBuf, rows: usize, first: usize, local: usize, stream: *mut c_void,
) -> Result<(), String> {
    if ids.bytes() < rows * 6 * 4 || ids.is_pinned() || ids.ptr().is_null() || stream.is_null() {
        return Err("Pro R3 local route needs resident I32 routes and a stream".into());
    }
    let (rows, first, local) = (
        u32::try_from(rows).map_err(|e| e.to_string())?,
        i32::try_from(first).map_err(|e| e.to_string())?,
        i32::try_from(local).map_err(|e| e.to_string())?,
    );
    #[cfg(ig_no_cuda)]
    return { let _ = (rows, first, local); Err("Pro R3 local route requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    match unsafe { ig_pro_r3_local_route_on(ids.ptr().cast_mut(), rows, first, local, stream) } {
        0 => Ok(()),
        code => Err(format!("Pro R3 local route CUDA status {code}")),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn route_ring_extents() {
        assert_eq!(super::route_ring_bytes(1), (64 * 64 * 6 * 4, 64 * 4));
        assert_eq!(super::route_ring_bytes(1024).0, 100_663_296);
    }

    /// The kernel's target rule: six distinct experts of the rank for every
    /// base, and every local expert equally often over all bases.
    #[test]
    fn local_route_targets_are_distinct_in_range_and_balanced() {
        let (first, local) = (5 * 48, 48);
        let mut hits = [0usize; 48];
        for base in 0..local {
            let targets: Vec<i32> = (0..6).map(|slot| first + (base + 7 * slot) % local).collect();
            for (index, target) in targets.iter().enumerate() {
                assert!((first..first + local).contains(target));
                assert!(!targets[..index].contains(target));
                hits[(target - first) as usize] += 1;
            }
        }
        assert!(hits.iter().all(|&count| count == 6));
    }
}
