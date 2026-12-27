//! Mega MoE (behind its switch, off by default in hy4f-serve): the gate/up interleave of the
//! routed experts' bank and the CUDA IPC mappings of the symmetric buffer that DeepGEMM's Mega MoE kernel
//! reads and writes.
//!
//! Copied from GLM-5.3's kernels crate, its module `megamoe.rs` (the same DeepGEMM kernel at the
//! same MoE shape), without its shared-expert scale copy: Hy4f's shared expert is BF16 and runs
//! outside the kernel, so this module adds no device kernel.
//!
//! The routed experts' gate/up weights take Mega MoE's order in place: gate and up rows
//! interleaved in runs of 8. [`interleave_plan`] lists the strided copies that produce it; the
//! host tests apply the same list to host bytes and compare with the row map.

#[cfg(not(hy4f_no_cuda))]
use crate::error::check_rt;
use crate::error::{Error, Result};
use crate::host::{DeviceBuf, Stream, d2d_2d_async};
use std::ffi::c_void;
use std::ptr::NonNull;

/// Hidden size of the Hy4f LatentMoE routed-expert input (post `routed_expert_down_proj`).
pub const HIDDEN: usize = 1536;
/// UE8M0 scales cover 32 elements each and pack four to an int32 word: 12 words per token.
pub const SF_WORDS: usize = HIDDEN / (32 * 4);
/// Bytes of a `cudaIpcMemHandle_t`.
pub const IPC_HANDLE_BYTES: usize = 64;
/// Rows per run of the gate/up interleave.
pub const INTERLEAVE_RUN: usize = 8;

/// Source row of row `row` of a gate/up matrix of `rows` rows once interleaved: row
/// 16 * j + i is gate row 8 * j + i, row 16 * j + 8 + i is up row 8 * j + i (i < 8).
pub fn interleaved_source_row(row: usize, rows: usize) -> usize {
    let (run, half, i) = (row / (2 * INTERLEAVE_RUN), (row / INTERLEAVE_RUN) % 2, row % INTERLEAVE_RUN);
    half * (rows / 2) + run * INTERLEAVE_RUN + i
}

/// One strided copy: `height` rows of `width` bytes, read `src_pitch` bytes apart from byte
/// `src` and written `dst_pitch` bytes apart from byte `dst` (offsets into the two buffers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copy2d {
    pub dst: usize,
    pub dst_pitch: usize,
    pub src: usize,
    pub src_pitch: usize,
    pub width: usize,
    pub height: usize,
}

/// The copies that interleave `groups` consecutive matrices of `rows` rows of `row_bytes`
/// bytes (gate rows first, then up rows) into a separate buffer: two per matrix, one for its
/// gate half and one for its up half.
pub fn interleave_plan(groups: usize, rows: usize, row_bytes: usize) -> Result<Vec<Copy2d>> {
    if groups == 0 || row_bytes == 0 || rows == 0 || !rows.is_multiple_of(2 * INTERLEAVE_RUN) {
        return Err(Error("megamoe: interleave needs whole runs of 8 gate and 8 up rows"));
    }
    let run = INTERLEAVE_RUN * row_bytes;
    let matrix = rows * row_bytes;
    let mut plan = Vec::with_capacity(groups * 2);
    for group in 0..groups {
        for half in 0..2 {
            plan.push(Copy2d {
                dst: group * matrix + half * run,
                dst_pitch: 2 * run,
                src: group * matrix + half * (matrix / 2),
                src_pitch: run,
                width: run,
                height: rows / (2 * INTERLEAVE_RUN),
            });
        }
    }
    Ok(plan)
}

/// Write the interleaved order of `source` (as [`interleave_plan`] describes it) into
/// `destination` on `stream`. The two buffers must not overlap; an in-place interleave goes
/// through a copy of the source.
pub fn interleave_async(
    stream: &Stream,
    destination: &DeviceBuf,
    source: &DeviceBuf,
    groups: usize,
    rows: usize,
    row_bytes: usize,
) -> Result {
    let bytes = groups
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(row_bytes))
        .ok_or(Error("megamoe: interleave extent overflows"))?;
    if destination.bytes() < bytes || source.bytes() < bytes {
        return Err(Error("megamoe: interleave buffers are smaller than the matrices"));
    }
    let (dst, src) = (destination.ptr() as usize, source.ptr() as usize);
    if dst < src + bytes && src < dst + bytes {
        return Err(Error("megamoe: interleave source and destination overlap"));
    }
    for copy in interleave_plan(groups, rows, row_bytes)? {
        // Safety: every row of the plan lies inside the first `bytes` bytes of both buffers
        // (checked above and by the plan tests), which the caller keeps alive on `stream`.
        unsafe {
            d2d_2d_async(
                stream,
                destination.ptr_at(copy.dst).cast_mut(),
                copy.dst_pitch,
                source.ptr_at(copy.src),
                copy.src_pitch,
                copy.width,
                copy.height,
            )?;
        }
    }
    Ok(())
}

/// A `cudaIpcMemHandle_t`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct IpcHandle(pub [u8; IPC_HANDLE_BYTES]);

/// The IPC handle of a device allocation of this process (its base address).
pub fn ipc_handle(buffer: &DeviceBuf) -> Result<IpcHandle> {
    if !buffer.owns_device_storage() {
        return Err(Error("megamoe: an IPC handle needs an owned device allocation"));
    }
    #[cfg(not(hy4f_no_cuda))]
    {
        let mut handle = IpcHandle([0; IPC_HANDLE_BYTES]);
        check_rt(
            unsafe { cudaIpcGetMemHandle(&mut handle, buffer.ptr().cast_mut()) },
            "cudaIpcGetMemHandle",
        )?;
        Ok(handle)
    }
    #[cfg(hy4f_no_cuda)]
    Err(Error("megamoe: CUDA build required"))
}

/// Another process's allocation mapped into this one; unmapped on drop.
pub struct PeerMapping {
    ptr: NonNull<c_void>,
}

// The mapping is a device address; the runtime calls on it are thread-safe.
unsafe impl Send for PeerMapping {}

impl PeerMapping {
    pub fn ptr(&self) -> *mut c_void {
        self.ptr.as_ptr()
    }
}

impl Drop for PeerMapping {
    fn drop(&mut self) {
        #[cfg(not(hy4f_no_cuda))]
        unsafe {
            cudaIpcCloseMemHandle(self.ptr.as_ptr());
        }
    }
}

/// Map a peer's allocation into the current device (peer access enabled lazily).
pub fn ipc_open(handle: &IpcHandle) -> Result<PeerMapping> {
    #[cfg(not(hy4f_no_cuda))]
    {
        const LAZY_ENABLE_PEER_ACCESS: u32 = 1;
        let mut ptr = std::ptr::null_mut();
        check_rt(
            unsafe { cudaIpcOpenMemHandle(&mut ptr, *handle, LAZY_ENABLE_PEER_ACCESS) },
            "cudaIpcOpenMemHandle",
        )?;
        NonNull::new(ptr)
            .map(|ptr| PeerMapping { ptr })
            .ok_or(Error("megamoe: cudaIpcOpenMemHandle returned no address"))
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = handle;
        Err(Error("megamoe: CUDA build required"))
    }
}

/// `cudaMemsetAsync` of `bytes` bytes at `ptr` on `stream`.
pub fn memset_async(stream: &Stream, ptr: *mut c_void, value: u8, bytes: usize) -> Result {
    if ptr.is_null() {
        return Err(Error("megamoe: memset of a null address"));
    }
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            unsafe { cudaMemsetAsync(ptr, i32::from(value), bytes, stream.as_raw()) },
            "cudaMemsetAsync",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (stream, value, bytes);
        Err(Error("megamoe: CUDA build required"))
    }
}

#[cfg(not(hy4f_no_cuda))]
extern "C" {
    fn cudaIpcGetMemHandle(handle: *mut IpcHandle, ptr: *mut c_void) -> i32;
    fn cudaIpcOpenMemHandle(ptr: *mut *mut c_void, handle: IpcHandle, flags: u32) -> i32;
    fn cudaIpcCloseMemHandle(ptr: *mut c_void) -> i32;
    fn cudaMemsetAsync(ptr: *mut c_void, value: i32, bytes: usize, stream: *mut c_void) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Apply a copy plan to host bytes, as the device copies would.
    fn apply(plan: &[Copy2d], destination: &mut [u8], source: &[u8]) {
        for copy in plan {
            for row in 0..copy.height {
                let (d, s) = (copy.dst + row * copy.dst_pitch, copy.src + row * copy.src_pitch);
                destination[d..d + copy.width].copy_from_slice(&source[s..s + copy.width]);
            }
        }
    }

    #[test]
    fn the_interleave_plan_moves_every_row_to_its_place() {
        // The weights of two experts with rows shrunk to 3 bytes, scale lines, and a small
        // matrix; then the plan sizes of the real weights.
        for (groups, rows, row_bytes) in [(2, 4096, 3), (12, 4096, 4), (3, 32, 5)] {
            let bytes = groups * rows * row_bytes;
            let source: Vec<u8> = (0..bytes).map(|i| (i * 7 + i / 251) as u8).collect();
            let mut destination = vec![0xa5u8; bytes];
            let plan = interleave_plan(groups, rows, row_bytes).unwrap();
            assert_eq!(plan.len(), groups * 2);
            apply(&plan, &mut destination, &source);
            for group in 0..groups {
                for row in 0..rows {
                    let from = interleaved_source_row(row, rows);
                    let d = (group * rows + row) * row_bytes;
                    let s = (group * rows + from) * row_bytes;
                    assert_eq!(destination[d..d + row_bytes], source[s..s + row_bytes], "group {group} row {row}");
                }
            }
        }
        assert_eq!(interleave_plan(32, 4096, HIDDEN).unwrap().len(), 64);
        assert_eq!(
            interleave_plan(1, 4096, HIDDEN).unwrap()[1],
            Copy2d { dst: 8 * HIDDEN, dst_pitch: 16 * HIDDEN, src: 2048 * HIDDEN, src_pitch: 8 * HIDDEN, width: 8 * HIDDEN, height: 256 }
        );
    }

    #[test]
    fn the_row_map_matches_mega_moe() {
        // DeepGEMM's `_interleave_weights` (granularity 8) for rows 0..16 of an expert with
        // 4,096 gate/up rows.
        let first: Vec<usize> = (0..16).map(|row| interleaved_source_row(row, 4096)).collect();
        assert_eq!(first, [0, 1, 2, 3, 4, 5, 6, 7, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055]);
        let mut seen = vec![false; 4096];
        for row in 0..4096 {
            let from = interleaved_source_row(row, 4096);
            assert!(!seen[from]);
            seen[from] = true;
        }
        assert!(interleave_plan(1, 24, 4).is_err());
        assert!(interleave_plan(0, 32, 4).is_err());
    }

    #[test]
    fn sizes_are_the_runtime_s() {
        assert_eq!(SF_WORDS, 12);
        assert_eq!(std::mem::size_of::<IpcHandle>(), 64);
    }
}
