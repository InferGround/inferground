//! R2 D-3d: stream-explicit bindings for the in-graph NextN draft (MTP).
//!
//! Every launch takes the capture stream, so a graph capture records it. The
//! norm and BF16 conversions are the default-stream kernels of `lib.rs` on an
//! explicit stream; the accept, row select and HC4 combine live in
//! `cuda/pro_nextn.cu`. A no-CUDA build has no fallback.

use crate::{DeviceBuf, SideStream};

#[cfg(not(ig_no_cuda))]
use std::ffi::c_void;

#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pack_bf16_on(out: *mut c_void, inp: *const c_void, n: u32, stream: *mut c_void) -> i32;
    fn ig_unpack_bf16_on(out: *mut c_void, inp: *const c_void, n: u32, stream: *mut c_void) -> i32;
    fn ig_rms_norm_on(
        out: *mut c_void, x: *const c_void, w: *const c_void, n: u32, rows: u32, eps: f32, stream: *mut c_void,
    ) -> i32;
    fn ig_pro_hc4_broadcast_add_on(hidden: *mut c_void, embed: *const c_void, rows: u32, stream: *mut c_void) -> i32;
    fn ig_pro_mtp_accept_on(
        pairs_a: *const c_void, pairs_b: *const c_void, drafts: *const c_void, b_of_a: *const c_void,
        counts: *const c_void, accept: *mut c_void, next_bonus: *mut c_void, select: *mut c_void,
        tokens_a: *mut c_void, tokens_b: *mut c_void, status: *mut c_void, stream: *mut c_void,
    ) -> i32;
    fn ig_pro_mtp_accept_lanes_on(
        pairs: *const *const c_void, drafts: *const *const c_void, tokens: *const *mut c_void, lanes: u32,
        lane_of: *const c_void, counts: *const c_void, accept: *mut c_void, next_bonus: *mut c_void,
        select: *mut c_void, status: *mut c_void, stream: *mut c_void,
    ) -> i32;
    fn ig_pro_select_rows_on(
        input: *const c_void, output: *mut c_void, select: *const c_void, rows: u32, input_rows: u32,
        row_bytes: u64, stream: *mut c_void,
    ) -> i32;
}

/// Rows of the accept kernel: one 32-row verify lane.
pub const MTP_LANE_ROWS: usize = 32;
const PAIR_BYTES: usize = 8;

fn resident(buffer: &DeviceBuf, bytes: usize) -> Result<(), String> {
    if buffer.bytes() < bytes || buffer.is_pinned() || buffer.ptr().is_null() {
        return Err("Pro NextN graph operand is not a resident extent".into());
    }
    Ok(())
}

#[cfg(not(ig_no_cuda))]
fn status(code: i32, what: &str) -> Result<(), String> {
    if code != 0 {
        return Err(format!("Pro NextN graph {what} CUDA status {code}"));
    }
    Ok(())
}

/// `out = bf16(input)` for `n` F32 values on `stream`.
///
/// # Safety
/// Keep both owners until the stream drains or the captured graph is destroyed.
pub unsafe fn pack_bf16_on(out: &mut DeviceBuf, input: &DeviceBuf, n: usize, stream: &SideStream) -> Result<(), String> {
    resident(out, n * 2)?;
    resident(input, n * 4)?;
    #[cfg(ig_no_cuda)]
    return { let _ = stream; Err("Pro NextN graph requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    status(unsafe { ig_pack_bf16_on(out.ptr_mut(), input.ptr(), u32::try_from(n).map_err(|e| e.to_string())?, stream.raw()) }, "pack")
}

/// `out = f32(input)` for `n` BF16 values on `stream`.
///
/// # Safety
/// As [`pack_bf16_on`].
pub unsafe fn unpack_bf16_on(out: &mut DeviceBuf, input: &DeviceBuf, n: usize, stream: &SideStream) -> Result<(), String> {
    resident(out, n * 4)?;
    resident(input, n * 2)?;
    #[cfg(ig_no_cuda)]
    return { let _ = stream; Err("Pro NextN graph requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    status(unsafe { ig_unpack_bf16_on(out.ptr_mut(), input.ptr(), u32::try_from(n).map_err(|e| e.to_string())?, stream.raw()) }, "unpack")
}

/// F32 RMSNorm of `rows` rows of width `n` with an F32 weight, on `stream`.
///
/// # Safety
/// As [`pack_bf16_on`]; `out` must not alias `x` or `weight`.
pub unsafe fn rms_norm_on(
    out: &mut DeviceBuf, x: &DeviceBuf, weight: &DeviceBuf, n: usize, rows: usize, eps: f32, stream: &SideStream,
) -> Result<(), String> {
    resident(out, n * rows * 4)?;
    resident(x, n * rows * 4)?;
    resident(weight, n * 4)?;
    #[cfg(ig_no_cuda)]
    return { let _ = (stream, eps); Err("Pro NextN graph requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    status(unsafe {
        ig_rms_norm_on(out.ptr_mut(), x.ptr(), weight.ptr(), n as u32, rows as u32, eps, stream.raw())
    }, "RMSNorm")
}

/// `hidden[row, lane] = bf16(embed[row] + hidden[row, lane])` over four mHC
/// lanes of width 7168 for `rows` rows, on `stream`.
///
/// # Safety
/// As [`pack_bf16_on`].
pub unsafe fn hc4_broadcast_add_on(
    hidden: &mut DeviceBuf, embed: &DeviceBuf, rows: usize, stream: &SideStream,
) -> Result<(), String> {
    resident(hidden, rows * 4 * 7168 * 2)?;
    resident(embed, rows * 7168 * 2)?;
    #[cfg(ig_no_cuda)]
    return { let _ = stream; Err("Pro NextN graph requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    status(unsafe { ig_pro_hc4_broadcast_add_on(hidden.ptr_mut(), embed.ptr(), rows as u32, stream.raw()) }, "HC4 combine")
}

/// The accept kernel's resident operands (see `cuda/pro_nextn.cu`).
pub struct MtpAccept<'a> {
    pub pairs_a: &'a DeviceBuf,
    pub pairs_b: &'a DeviceBuf,
    pub drafts: &'a DeviceBuf,
    pub b_of_a: &'a DeviceBuf,
    /// `[rows_a, rows_b]` as i32, staged every step.
    pub counts: &'a DeviceBuf,
    pub accept: &'a mut DeviceBuf,
    pub next_bonus: &'a mut DeviceBuf,
    pub select: &'a mut DeviceBuf,
    pub tokens_a: &'a mut DeviceBuf,
    pub tokens_b: &'a mut DeviceBuf,
    pub status: &'a mut DeviceBuf,
}

/// Device-side EAGLE 1-1-2 acceptance over one 32-row verify cohort. The row
/// counts are read from `counts`, so a captured graph serves every step.
///
/// # Safety
/// As [`pack_bf16_on`].
pub unsafe fn mtp_accept_on(operands: MtpAccept<'_>, stream: &SideStream) -> Result<(), String> {
    let lane = MTP_LANE_ROWS;
    for (buffer, bytes) in [(operands.pairs_a, lane * PAIR_BYTES), (operands.pairs_b, lane * PAIR_BYTES),
        (operands.drafts, lane * 4), (operands.b_of_a, lane * 4), (operands.counts, 8)]
    {
        resident(buffer, bytes)?;
    }
    for (buffer, bytes) in [(&*operands.accept, lane * 4), (&*operands.next_bonus, lane * 4),
        (&*operands.select, lane * 4), (&*operands.tokens_a, lane * 4), (&*operands.tokens_b, lane * 4),
        (&*operands.status, 4)]
    {
        resident(buffer, bytes)?;
    }
    #[cfg(ig_no_cuda)]
    return { let _ = stream; Err("Pro NextN graph requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    status(unsafe {
        ig_pro_mtp_accept_on(
            operands.pairs_a.ptr(), operands.pairs_b.ptr(), operands.drafts.ptr(), operands.b_of_a.ptr(),
            operands.counts.ptr(), operands.accept.ptr_mut(), operands.next_bonus.ptr_mut(), operands.select.ptr_mut(),
            operands.tokens_a.ptr_mut(), operands.tokens_b.ptr_mut(), operands.status.ptr_mut(), stream.raw(),
        )
    }, "accept")
}

/// The multi-lane accept kernel's resident operands (see `cuda/pro_nextn.cu`).
pub struct MtpAcceptLanes<'a> {
    /// One argmax pair buffer per lane, bonus lane first.
    pub pairs: &'a [&'a DeviceBuf],
    /// The staged draft tokens of lanes 1.., one buffer per draft lane.
    pub drafts: &'a [&'a DeviceBuf],
    /// `[lanes - 1][32]` i32: span i's row in each draft lane, or -1.
    pub lane_of: &'a DeviceBuf,
    /// One i32 row count per lane, staged every step.
    pub counts: &'a DeviceBuf,
    pub accept: &'a mut DeviceBuf,
    pub next_bonus: &'a mut DeviceBuf,
    pub select: &'a mut DeviceBuf,
    /// One NextN input token buffer per lane.
    pub tokens: &'a mut [DeviceBuf],
    pub status: &'a mut DeviceBuf,
}

/// R3 9.38: device-side acceptance over up to four 32-row verify lanes: each
/// span accepts its staged drafts until the first mismatch.
///
/// # Safety
/// As [`pack_bf16_on`].
pub unsafe fn mtp_accept_lanes_on(operands: MtpAcceptLanes<'_>, stream: &SideStream) -> Result<(), String> {
    let lane = MTP_LANE_ROWS;
    let lanes = operands.pairs.len();
    if !(2..=4).contains(&lanes) || operands.drafts.len() != lanes - 1 || operands.tokens.len() != lanes {
        return Err("Pro NextN graph accept takes two to four lanes".into());
    }
    for buffer in operands.pairs {
        resident(buffer, lane * PAIR_BYTES)?;
    }
    for buffer in operands.drafts {
        resident(buffer, lane * 4)?;
    }
    for buffer in operands.tokens.iter() {
        resident(buffer, lane * 4)?;
    }
    for (buffer, bytes) in [(operands.lane_of, (lanes - 1) * lane * 4), (operands.counts, lanes * 4),
        (&*operands.accept, lane * 4), (&*operands.next_bonus, lane * 4), (&*operands.select, lane * 4),
        (&*operands.status, 4)]
    {
        resident(buffer, bytes)?;
    }
    #[cfg(ig_no_cuda)]
    return { let _ = stream; Err("Pro NextN graph requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    {
        let pairs: Vec<*const c_void> = operands.pairs.iter().map(|buffer| buffer.ptr().cast()).collect();
        let drafts: Vec<*const c_void> = operands.drafts.iter().map(|buffer| buffer.ptr().cast()).collect();
        let tokens: Vec<*mut c_void> = operands.tokens.iter_mut().map(|buffer| buffer.ptr_mut().cast()).collect();
        status(unsafe {
            ig_pro_mtp_accept_lanes_on(
                pairs.as_ptr(), drafts.as_ptr(), tokens.as_ptr(), lanes as u32, operands.lane_of.ptr(),
                operands.counts.ptr(), operands.accept.ptr_mut(), operands.next_bonus.ptr_mut(),
                operands.select.ptr_mut(), operands.status.ptr_mut(), stream.raw(),
            )
        }, "lane accept")
    }
}

/// `output[i] = input[select[i]]` for `rows` rows of `row_bytes`.
///
/// # Safety
/// As [`pack_bf16_on`].
pub unsafe fn select_rows_on(
    input: &DeviceBuf, input_rows: usize, output: &mut DeviceBuf, select: &DeviceBuf, rows: usize,
    row_bytes: usize, stream: &SideStream,
) -> Result<(), String> {
    resident(input, input_rows * row_bytes)?;
    resident(output, rows * row_bytes)?;
    resident(select, rows * 4)?;
    #[cfg(ig_no_cuda)]
    return { let _ = stream; Err("Pro NextN graph requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    status(unsafe {
        ig_pro_select_rows_on(input.ptr(), output.ptr_mut(), select.ptr(), rows as u32, input_rows as u32,
            row_bytes as u64, stream.raw())
    }, "row select")
}
