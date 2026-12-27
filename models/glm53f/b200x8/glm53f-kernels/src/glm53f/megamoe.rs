//! Mega MoE (verify steps, and extend steps behind their switch): the shared expert's
//! input-scale copy and the CUDA IPC mappings of the symmetric buffer that DeepGEMM's Mega
//! MoE kernel reads and writes.
//!
//! The shared expert reads its activations from the dispatch rows of the symmetric buffer,
//! but its UE8M0 scales from a separate region: paged by BLOCK_M (each page rounded up to
//! 128 rows) and transposed 4x32 within every 128 rows for UTCCP. [`shared_sf_row`] is that
//! mapping (DeepGEMM `transform_sf_token_idx` / `get_shared_sf_row_idx`); the device copy
//! (`cuda/glm53f_megamoe.cu`) reads a table built from it, so the host tests below check the
//! very indices the kernel uses.
//!
//! The routed experts' gate/up weights (and their scales) take Mega MoE's order in place: gate
//! and up rows interleaved in runs of 8. [`interleave_plan`] lists the strided copies that
//! produce it; the host tests apply the same list to host bytes and compare with the row map.

#[cfg(not(glm53f_no_cuda))]
use crate::error::check_rt;
use crate::error::{Error, Result};
use crate::host::{DeviceBuf, Stream, d2d_2d_async};
use std::ffi::c_void;
use std::ptr::NonNull;

/// Hidden size of the GLM-5.3-Flash MoE input.
pub const HIDDEN: usize = 4096;
/// UE8M0 scales cover 32 elements each and pack four to an int32 word: 32 words per token.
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
    #[cfg(not(glm53f_no_cuda))]
    {
        check_rt(
            unsafe {
                glm53f_megamoe_shared_sf(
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
    #[cfg(glm53f_no_cuda)]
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

/// Physical UTCCP scale row for logical (interleaved) weight row `logical_row` (inverse of
/// `utccp_source_row(r) = (r / 128) * 128 + (r % 4) * 32 + (r % 128) / 4`).
pub fn utccp_dst_row(logical_row: usize) -> usize {
    (logical_row & !127) + (logical_row & 31) * 4 + ((logical_row >> 5) & 3)
}

/// Host reference twin of `pack_mxfp8_1x32_async`: requantizes a checkpoint block-FP8 matrix
/// (`src_w [rows, cols]` E4M3 + `src_scales [rows/128, cols/128]` FP32) directly to SM100 Mega
/// MoE MXFP8 (1x32 UE8M0 scales in UTCCP order `[cols/128, rows]` and optional 8-row gate/up
/// interleaved E4M3 weights).
pub fn pack_mxfp8_1x32_host(
    src_w: &[u8],
    src_scales: &[f32],
    rows: usize,
    cols: usize,
    interleave: bool,
) -> Result<(Vec<u8>, Vec<u32>)> {
    if rows == 0 || cols == 0 || rows % 128 != 0 || cols % 128 != 0 {
        return Err(Error("megamoe: pack_mxfp8_1x32 needs rows and cols in multiples of 128"));
    }
    let words = cols / 128;
    if src_w.len() != rows * cols || src_scales.len() != (rows / 128) * words {
        return Err(Error("megamoe: pack_mxfp8_1x32 source extent mismatch"));
    }
    let mut dst_w = vec![0u8; rows * cols];
    let mut dst_scales = vec![0u32; words * rows];
    for dst_row in 0..rows {
        let src_row = if interleave { interleaved_source_row(dst_row, rows) } else { dst_row };
        let utccp_r = utccp_dst_row(dst_row);
        for word in 0..words {
            let s128 = src_scales[(src_row / 128) * words + word];
            let mut packed_word = 0u32;
            for sg in 0..4 {
                let col_base = word * 128 + sg * 32;
                let mut vals = [0.0f32; 32];
                let mut amax = 0.0f32;
                for i in 0..32 {
                    let v = super::dequant::e4m3_to_f32(src_w[src_row * cols + col_base + i]) * s128;
                    vals[i] = v;
                    amax = amax.max(v.abs());
                }
                let ratio = amax.max(1e-12f32) / 448.0f32;
                let bits = ratio.to_bits();
                let mut exp = ((bits >> 23) & 0xFF) as i32;
                if (bits & 0x7F_FFFF) != 0 {
                    exp += 1;
                }
                let sb = exp.clamp(1, 253) as u32;
                let inv_scale = f32::from_bits((254u32 - sb) << 23);
                for i in 0..32 {
                    dst_w[dst_row * cols + col_base + i] =
                        super::dequant::f32_to_e4m3_rne(vals[i] * inv_scale);
                }
                packed_word |= sb << (8 * sg);
            }
            dst_scales[word * rows + utccp_r] = packed_word;
        }
    }
    Ok((dst_w, dst_scales))
}

/// Requantize one checkpoint block-FP8 matrix (`src_w [rows, cols]` E4M3 +
/// `src_scales [rows/128, cols/128]` FP32) directly on `stream` into Mega MoE MXFP8 layout
/// (`dst_w [rows, cols]` E4M3, optionally 8-row gate/up interleaved, and
/// `dst_mega_scales [cols/128, rows]` UTCCP-ordered 1x32 UE8M0 u32 words).
#[allow(clippy::too_many_arguments)]
pub fn pack_mxfp8_1x32_async(
    stream: &Stream,
    src_w: &DeviceBuf,
    src_scales: &DeviceBuf,
    dst_w: &DeviceBuf,
    dst_mega_scales: &DeviceBuf,
    rows: usize,
    cols: usize,
    interleave: bool,
) -> Result {
    if rows == 0 || cols == 0 || rows % 128 != 0 || cols % 128 != 0 {
        return Err(Error("megamoe: pack_mxfp8_1x32 needs rows and cols in multiples of 128"));
    }
    let words = cols / 128;
    if src_w.bytes() < rows * cols
        || src_scales.bytes() < (rows / 128) * words * 4
        || dst_w.bytes() < rows * cols
        || dst_mega_scales.bytes() < words * rows * 4
    {
        return Err(Error("megamoe: pack_mxfp8_1x32 buffer smaller than matrix geometry"));
    }
    #[cfg(not(glm53f_no_cuda))]
    {
        check_rt(
            unsafe {
                glm53f_megamoe_pack_1x32(
                    src_w.ptr(),
                    src_scales.ptr(),
                    dst_w.ptr().cast_mut(),
                    dst_mega_scales.ptr().cast_mut(),
                    rows as u32,
                    cols as u32,
                    i32::from(interleave),
                    stream.as_raw(),
                )
            },
            "megamoe pack_mxfp8_1x32",
        )
    }
    #[cfg(glm53f_no_cuda)]
    {
        let _ = (stream, src_w, src_scales, dst_w, dst_mega_scales, interleave);
        Err(Error("megamoe: CUDA build required"))
    }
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
    #[cfg(not(glm53f_no_cuda))]
    {
        let mut handle = IpcHandle([0; IPC_HANDLE_BYTES]);
        check_rt(
            unsafe { cudaIpcGetMemHandle(&mut handle, buffer.ptr().cast_mut()) },
            "cudaIpcGetMemHandle",
        )?;
        Ok(handle)
    }
    #[cfg(glm53f_no_cuda)]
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
        #[cfg(not(glm53f_no_cuda))]
        unsafe {
            cudaIpcCloseMemHandle(self.ptr.as_ptr());
        }
    }
}

/// Map a peer's allocation into the current device (peer access enabled lazily).
pub fn ipc_open(handle: &IpcHandle) -> Result<PeerMapping> {
    #[cfg(not(glm53f_no_cuda))]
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
    #[cfg(glm53f_no_cuda)]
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
    #[cfg(not(glm53f_no_cuda))]
    {
        check_rt(
            unsafe { cudaMemsetAsync(ptr, i32::from(value), bytes, stream.as_raw()) },
            "cudaMemsetAsync",
        )
    }
    #[cfg(glm53f_no_cuda)]
    {
        let _ = (stream, value, bytes);
        Err(Error("megamoe: CUDA build required"))
    }
}

#[cfg(not(glm53f_no_cuda))]
extern "C" {
    fn glm53f_megamoe_shared_sf(
        x_sf: *const c_void,
        shared_sf: *mut c_void,
        rows_table: *const c_void,
        tokens: u32,
        words: u32,
        sf_rows: u32,
        stream: *mut c_void,
    ) -> i32;
    fn glm53f_megamoe_pack_1x32(
        src_w: *const c_void,
        src_scales: *const c_void,
        dst_w: *mut c_void,
        dst_mega_scales: *mut c_void,
        rows: u32,
        cols: u32,
        interleave: i32,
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
    fn utccp_dst_row_is_exact_inverse_of_utccp_source_row() {
        let utccp_source_row = |row: usize| row / 128 * 128 + (row % 4) * 32 + (row % 128) / 4;
        for logical in 0..4096 {
            let phys = utccp_dst_row(logical);
            assert_eq!(utccp_source_row(phys), logical, "logical={logical} phys={phys}");
        }
    }

    #[test]
    fn pack_mxfp8_1x32_host_improves_accuracy_and_preserves_interleave_utccp() {
        let (rows, cols) = (128, 256);
        let words = cols / 128;
        let mut src_w = vec![0u8; rows * cols];
        let mut src_s = vec![0.0f32; (rows / 128) * words];
        // Non-power-of-2 FP32 block scales representative of GLM-5.3-Flash checkpoint weights.
        src_s[0] = 0.000226702;
        src_s[1] = 0.000191825;
        let mut state = 0x1234_5678_9abc_def0u64;
        for r in 0..rows {
            // Row 0 is an outlier in the 128x128 tile; rows 1..128 hold small values that
            // underflow into E4M3 subnormals / zero under coarse 128x128 UE8M0 but preserve
            // full 3-bit E4M3 precision under per-row 1x32 MXFP8.
            let row_gain = if r == 0 { 1.0f32 } else { 1.0e-5f32 };
            for c in 0..cols {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
                let code = super::super::dequant::f32_to_e4m3_rne(u * 400.0 * row_gain);
                src_w[r * cols + c] = code;
            }
        }
        for interleave in [false, true] {
            let (dst_w, dst_s) = pack_mxfp8_1x32_host(&src_w, &src_s, rows, cols, interleave).unwrap();
            let mut small_mse_1x32 = 0.0f64;
            let mut small_mse_128 = 0.0f64;
            let mut blk_max = vec![0.0f32; words];
            for r in 0..rows {
                for w in 0..words {
                    for c in (w * 128)..((w + 1) * 128) {
                        let v = super::super::dequant::e4m3_to_f32(src_w[r * cols + c]) * src_s[w];
                        blk_max[w] = blk_max[w].max(v.abs());
                    }
                }
            }
            for dst_r in 0..rows {
                let src_r = if interleave { interleaved_source_row(dst_r, rows) } else { dst_r };
                let utccp_r = utccp_dst_row(dst_r);
                for w in 0..words {
                    let word_val = dst_s[w * rows + utccp_r];
                    let s128_ue8m0 = {
                        let ratio = blk_max[w].max(1e-4) / 448.0;
                        let bits = ratio.to_bits();
                        let exp = ((bits >> 23) & 0xFF) + u32::from((bits & 0x7F_FFFF) != 0);
                        f32::from_bits(exp.clamp(1, 254) << 23)
                    };
                    for sg in 0..4 {
                        let sb = (word_val >> (8 * sg)) & 0xFF;
                        let scale_32 = f32::from_bits(sb << 23);
                        for i in 0..32 {
                            let c = w * 128 + sg * 32 + i;
                            let orig =
                                super::super::dequant::e4m3_to_f32(src_w[src_r * cols + c]) * src_s[w];
                            let rec32 =
                                super::super::dequant::e4m3_to_f32(dst_w[dst_r * cols + c]) * scale_32;
                            let q128 = super::super::dequant::f32_to_e4m3_rne(orig / s128_ue8m0);
                            let rec128 = super::super::dequant::e4m3_to_f32(q128) * s128_ue8m0;
                            if src_r == 0 {
                                assert!(
                                    (orig - rec32).abs() <= orig.abs() * 0.08 + 1e-6,
                                    "outlier row mismatch at ({dst_r},{c}): orig={orig} rec32={rec32}"
                                );
                            } else {
                                small_mse_1x32 += f64::from(orig - rec32).powi(2);
                                small_mse_128 += f64::from(orig - rec128).powi(2);
                            }
                        }
                    }
                }
            }
            assert!(
                small_mse_1x32 * 50.0 < small_mse_128,
                "expected 1x32 MXFP8 small-row MSE ({small_mse_1x32:e}) to be >50x smaller than 128x128 ({small_mse_128:e})"
            );
        }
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
        assert_eq!(SF_WORDS, 32);
        assert_eq!(std::mem::size_of::<IpcHandle>(), 64);
    }
}
