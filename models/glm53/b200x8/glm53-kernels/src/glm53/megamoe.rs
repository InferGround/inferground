//! Mega MoE (verify steps, and extend steps behind their switch): the shared expert's
//! input-scale copy and the CUDA IPC mappings of the symmetric buffer that DeepGEMM's Mega
//! MoE kernel reads and writes.
//!
//! The shared expert reads its activations from the dispatch rows of the symmetric buffer,
//! but its UE8M0 scales from a separate region: paged by BLOCK_M (each page rounded up to
//! 128 rows) and transposed 4x32 within every 128 rows for UTCCP. [`shared_sf_row`] is that
//! mapping (DeepGEMM `transform_sf_token_idx` / `get_shared_sf_row_idx`); the device copy
//! (`cuda/glm53_megamoe.cu`) reads a table built from it, so the host tests below check the
//! very indices the kernel uses.
//!
//! The routed experts' gate/up weights (and their scales) take Mega MoE's order in place: gate
//! and up rows interleaved in runs of 8. [`interleave_plan`] lists the strided copies that
//! produce it; the host tests apply the same list to host bytes and compare with the row map.

#[cfg(not(glm53_no_cuda))]
use crate::error::check_rt;
use crate::error::{Error, Result};
use crate::host::{DeviceBuf, Stream, d2d_2d_async};
use std::ffi::c_void;
use std::ptr::NonNull;

/// Hidden size of the GLM-5.3 MoE input.
pub const HIDDEN: usize = 6144;
/// UE8M0 scales cover 32 elements each and pack four to an int32 word: 48 words per token.
pub const SF_WORDS: usize = HIDDEN / (32 * 4);
/// Bytes of a `cudaIpcMemHandle_t`.
pub const IPC_HANDLE_BYTES: usize = 64;

/// Rows of the shared expert's scale region for a buffer of `max_tokens` tokens per rank
/// (DeepGEMM `get_num_max_shared_sf_tokens`): 30,720 for 1,920 tokens.
pub fn shared_sf_capacity(max_tokens: usize) -> usize {
    max_tokens.div_ceil(8) * 128
}

/// Row of `token` in the shared expert's scale region when the Mega MoE kernel runs with
/// `block_m`: the page of the token times the page rows (BLOCK_M rounded up to 128), plus
/// the 4x32 transpose of the token's index within its page.
pub fn shared_sf_row(token: usize, block_m: usize) -> usize {
    let page_rows = block_m.div_ceil(128) * 128;
    let i = token % block_m;
    token / block_m * page_rows + (i & !127) + (i & 31) * 4 + ((i >> 5) & 3)
}

/// The row table the device copy reads: `shared_sf_row` for tokens `0..tokens`.
pub fn shared_sf_rows(tokens: usize, block_m: usize) -> Result<Vec<u32>> {
    if tokens == 0 || block_m == 0 || block_m % 16 != 0 {
        return Err(Error("megamoe: shared scale rows need tokens and a BLOCK_M multiple of 16"));
    }
    (0..tokens)
        .map(|t| u32::try_from(shared_sf_row(t, block_m)).map_err(|_| Error("megamoe: row overflow")))
        .collect()
}

/// Copy the `tokens` x [`SF_WORDS`] input scales pre-dispatch wrote at `x_sf` into the shared
/// expert's scale region at `shared_sf` (`sf_rows` rows per word) on `stream`, at the rows
/// `rows_table` holds (a device copy of [`shared_sf_rows`]; only its first `tokens` entries
/// are read, so one table built for the most tokens serves every smaller call with the same
/// BLOCK_M). Launched with programmatic dependent launch; recordable into a CUDA graph.
pub fn copy_shared_sf(
    stream: &Stream,
    x_sf: *const c_void,
    shared_sf: *mut c_void,
    rows_table: &DeviceBuf,
    tokens: usize,
    sf_rows: usize,
) -> Result {
    if x_sf.is_null()
        || shared_sf.is_null()
        || tokens == 0
        || rows_table.bytes() < tokens * 4
        || sf_rows < tokens
        || u32::try_from(sf_rows).is_err()
    {
        return Err(Error("megamoe: invalid shared scale copy geometry"));
    }
    #[cfg(not(glm53_no_cuda))]
    {
        check_rt(
            unsafe {
                glm53_megamoe_shared_sf(
                    x_sf,
                    shared_sf,
                    rows_table.ptr(),
                    tokens as u32,
                    SF_WORDS as u32,
                    sf_rows as u32,
                    stream.as_raw(),
                )
            },
            "megamoe shared scale copy",
        )
    }
    #[cfg(glm53_no_cuda)]
    {
        let _ = stream;
        Err(Error("megamoe: CUDA build required"))
    }
}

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
/// gate half and one for its up half. For the gate/up weights a row is one output row of
/// the projection; for their scales (int32 `[expert][k / 512][n]`) a matrix is one `(expert,
/// word)` line and a row is one 4-byte word.
pub fn interleave_plan(groups: usize, rows: usize, row_bytes: usize) -> Result<Vec<Copy2d>> {
    if groups == 0 || row_bytes == 0 || rows == 0 || rows % (2 * INTERLEAVE_RUN) != 0 {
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
    #[cfg(not(glm53_no_cuda))]
    {
        let mut handle = IpcHandle([0; IPC_HANDLE_BYTES]);
        check_rt(
            unsafe { cudaIpcGetMemHandle(&mut handle, buffer.ptr().cast_mut()) },
            "cudaIpcGetMemHandle",
        )?;
        Ok(handle)
    }
    #[cfg(glm53_no_cuda)]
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
        #[cfg(not(glm53_no_cuda))]
        unsafe {
            cudaIpcCloseMemHandle(self.ptr.as_ptr());
        }
    }
}

/// Map a peer's allocation into the current device (peer access enabled lazily).
pub fn ipc_open(handle: &IpcHandle) -> Result<PeerMapping> {
    #[cfg(not(glm53_no_cuda))]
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
    #[cfg(glm53_no_cuda)]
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
    #[cfg(not(glm53_no_cuda))]
    {
        check_rt(
            unsafe { cudaMemsetAsync(ptr, i32::from(value), bytes, stream.as_raw()) },
            "cudaMemsetAsync",
        )
    }
    #[cfg(glm53_no_cuda)]
    {
        let _ = (stream, value, bytes);
        Err(Error("megamoe: CUDA build required"))
    }
}

#[cfg(not(glm53_no_cuda))]
extern "C" {
    fn glm53_megamoe_shared_sf(
        x_sf: *const c_void,
        shared_sf: *mut c_void,
        rows_table: *const c_void,
        tokens: u32,
        words: u32,
        sf_rows: u32,
        stream: *mut c_void,
    ) -> i32;
    fn cudaIpcGetMemHandle(handle: *mut IpcHandle, ptr: *mut c_void) -> i32;
    fn cudaIpcOpenMemHandle(ptr: *mut *mut c_void, handle: IpcHandle, flags: u32) -> i32;
    fn cudaIpcCloseMemHandle(ptr: *mut c_void) -> i32;
    fn cudaMemsetAsync(ptr: *mut c_void, value: i32, bytes: usize, stream: *mut c_void) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv1a64(rows: &[u32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in rows.iter().flat_map(|r| r.to_le_bytes()) {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// (BLOCK_M, tokens, FNV-1a 64 of the little-endian table, largest row), exported from
    /// the reference implementation the Mega MoE microbenchmark validated on B200
    /// (calc_diff 1.0e-4 for verify, 9.6e-5 for mixed steps with it).
    const REFERENCE: [(usize, usize, u64, u32); 20] = [
        (64, 1, 0x4d25767f9dce13f5, 0),
        (64, 31, 0x78158a4b55cf2929, 120),
        (64, 32, 0xcc6f6a1dd949d525, 124),
        (64, 63, 0x47a85a0d23ab7a28, 124),
        (64, 64, 0xdcbf93e4038fb625, 125),
        (64, 65, 0x73dbcc07ccb09f75, 128),
        (64, 127, 0xde2e107488540da8, 252),
        (64, 128, 0xc5b0e2a841fef925, 253),
        (64, 4095, 0xde88a6b7093dfc2d, 8188),
        (64, 4096, 0x6116c0b8f3ecf325, 8189),
        (240, 1, 0x4d25767f9dce13f5, 0),
        (240, 31, 0x78158a4b55cf2929, 120),
        (240, 32, 0xcc6f6a1dd949d525, 124),
        (240, 63, 0x47a85a0d23ab7a28, 124),
        (240, 64, 0xdcbf93e4038fb625, 125),
        (240, 65, 0xb67b1fed5e3dd017, 125),
        (240, 127, 0xfb80c2b12f88712a, 126),
        (240, 128, 0x77f9b93e241b9d25, 127),
        (240, 4095, 0x60b5e7536ac560b6, 4408),
        (240, 4096, 0xb4ea39437bab1a25, 4412),
    ];

    #[test]
    fn rows_match_the_reference_tables() {
        for (block_m, tokens, digest, largest) in REFERENCE {
            let rows = shared_sf_rows(tokens, block_m).unwrap();
            assert_eq!(fnv1a64(&rows), digest, "BLOCK_M {block_m}, {tokens} tokens");
            assert_eq!(rows.iter().copied().max(), Some(largest));
        }
        let sampled: Vec<usize> = (0..128).step_by(9).map(|t| shared_sf_row(t, 64)).collect();
        assert_eq!(sampled, [0, 36, 72, 108, 17, 53, 89, 125, 160, 196, 232, 141, 177, 213, 249]);
    }

    #[test]
    fn every_word_lands_once_inside_the_region() {
        // The verify buffer (1,920 tokens, 30,720 rows) and the mixed-step one (5,760).
        for (max_tokens, sf_rows) in [(1920, 30720), (5760, 92160)] {
            assert_eq!(shared_sf_capacity(max_tokens), sf_rows);
            for block_m in [64, 240] {
                for tokens in [1, 31, 32, 63, 64, 65, 127, 128, 4095, 4096] {
                    if tokens > max_tokens {
                        continue;
                    }
                    let rows = shared_sf_rows(tokens, block_m).unwrap();
                    let mut seen = vec![false; sf_rows * SF_WORDS];
                    for (token, &row) in rows.iter().enumerate() {
                        for word in 0..SF_WORDS {
                            let at = word * sf_rows + row as usize;
                            assert!(at < seen.len(), "token {token} word {word} outside");
                            assert!(!seen[at], "token {token} word {word} written twice");
                            seen[at] = true;
                        }
                    }
                }
            }
        }
    }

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
        // The weights of two experts with rows shrunk to 3 bytes, the scale lines of one
        // expert, and a small matrix; then the plan sizes of the real weights and scales.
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
        assert_eq!(interleave_plan(32 * 12, 4096, 4).unwrap().len(), 768);
        assert_eq!(
            interleave_plan(1, 4096, HIDDEN).unwrap()[1],
            Copy2d { dst: 8 * HIDDEN, dst_pitch: 16 * HIDDEN, src: 2048 * HIDDEN, src_pitch: 8 * HIDDEN, width: 8 * HIDDEN, height: 256 }
        );
    }

    #[test]
    fn the_row_map_matches_mega_moe() {
        // DeepGEMM's _interleave_weights (gran 8), as the Mega MoE microbenchmark recorded it
        // for rows 0..16 of an expert with 4,096 gate/up rows.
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
    fn bad_geometry_is_refused() {
        assert!(shared_sf_rows(0, 64).is_err());
        assert!(shared_sf_rows(128, 0).is_err());
        assert!(shared_sf_rows(128, 72).is_err());
        assert_eq!(SF_WORDS, 48);
        assert_eq!(std::mem::size_of::<IpcHandle>(), 64);
    }
}
