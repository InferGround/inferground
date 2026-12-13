//! Bindings of `cuda/pro_layout_switch.cu`: the faster in-place layout switches between the Pro
//! decode and full-prefill weight layouts (routed gate/up W4A8 <-> W4A4, attention WQ_B rows and
//! WoA columns). Same permutations as the bridge's conversion and [`crate::pro_r3_mega_layout`].

use crate::DeviceBuf;
use std::ffi::c_void;

#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_l1_layout_switch(
        gate_up: *mut c_void, gate_up_bytes: u64, gate_up_scale: *mut c_void, gate_up_scale_bytes: u64,
        experts: u32, to_mode: i32, stream: *mut c_void,
    ) -> i32;
    fn ig_pro_r3_q_b_rows_in_place(
        data: *mut c_void, row_bytes: u32, planes: u32, plane_bytes: u64, inverse: i32, stream: *mut c_void,
    ) -> i32;
    fn ig_pro_r3_woa_columns_x4(weight: *mut c_void, rows: u32, inverse: i32, stream: *mut c_void) -> i32;
}

#[cfg(not(ig_no_cuda))]
fn status(code: i32, what: &str) -> Result<(), String> {
    if code == 0 { Ok(()) } else { Err(format!("{what} CUDA status {code}")) }
}

/// Enqueue the routed gate/up layout switch of one layer's `experts` resident experts to
/// `to_w4a4` (W4A4) or W4A8.
///
/// # Safety
/// The pointers are live device allocations of exactly the given sizes on the current device,
/// and no other work reads or writes them until `stream` has executed the launches.
pub unsafe fn enqueue_l1(
    gate_up: *mut c_void, gate_up_bytes: u64, gate_up_scale: *mut c_void, gate_up_scale_bytes: u64, experts: u32,
    to_w4a4: bool, stream: *mut c_void,
) -> Result<(), String> {
    #[cfg(ig_no_cuda)]
    return {
        let _ = (gate_up, gate_up_bytes, gate_up_scale, gate_up_scale_bytes, experts, to_w4a4, stream);
        Err("Pro layout switch requires a CUDA build".into())
    };
    #[cfg(not(ig_no_cuda))]
    status(
        unsafe {
            ig_pro_l1_layout_switch(
                gate_up, gate_up_bytes, gate_up_scale, gate_up_scale_bytes, experts, to_w4a4 as i32, stream,
            )
        },
        "Pro routed layout switch",
    )
}

/// Enqueue the in-place WQ_B row permutation of `planes` planes of `plane_bytes` (rows of
/// `row_bytes`), natural -> mega, or back with `inverse`.
///
/// # Safety
/// `data` stays live and unread by other streams until `stream` has executed the launch.
pub unsafe fn enqueue_q_b_rows(
    data: &mut DeviceBuf, row_bytes: usize, planes: usize, plane_bytes: usize, inverse: bool, stream: *mut c_void,
) -> Result<(), String> {
    let total = planes.checked_mul(plane_bytes).ok_or("WQ_B layout extent overflows")?;
    if row_bytes == 0 || row_bytes > u32::MAX as usize || planes == 0 || planes > u32::MAX as usize
        || plane_bytes < crate::pro_r3_mega_layout::Q_ROWS * row_bytes || plane_bytes % 16 != 0
        || data.bytes() < total || data.is_pinned()
    {
        return Err("Pro R3 WQ_B in-place layout operands differ".into());
    }
    #[cfg(ig_no_cuda)]
    return { let _ = (inverse, stream); Err("Pro R3 WQ_B layout requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    status(
        unsafe {
            ig_pro_r3_q_b_rows_in_place(data.ptr_mut(), row_bytes as u32, planes as u32, plane_bytes as u64, inverse as i32, stream)
        },
        "Pro R3 WQ_B in-place layout",
    )
}

/// Enqueue the in-place WoA column permutation of `rows` 4096-byte rows (four rows per CTA).
///
/// # Safety
/// As [`crate::pro_r3_mega_layout::enqueue_woa_columns`].
pub unsafe fn enqueue_woa_columns(weight: &mut DeviceBuf, rows: usize, inverse: bool, stream: *mut c_void)
    -> Result<(), String>
{
    if rows == 0 || rows > u32::MAX as usize || weight.bytes() < rows * crate::pro_r3_mega_layout::WOA_ROW_BYTES
        || weight.is_pinned()
    {
        return Err("Pro R3 WoA layout operands differ".into());
    }
    #[cfg(ig_no_cuda)]
    return { let _ = (inverse, stream); Err("Pro R3 WoA layout requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    status(unsafe { ig_pro_r3_woa_columns_x4(weight.ptr_mut(), rows as u32, inverse as i32, stream) }, "Pro R3 WoA layout")
}

/// CPU model of the in-place WQ_B cycle walk (the kernel's algorithm, segment granularity):
/// `segments[out] = segments[source(out)]` for every segment, following each cycle from its
/// smallest member.
pub fn q_b_cycles_reference<T: Clone>(segments: &mut [T], inverse: bool) {
    let source = |out: usize| {
        let (heads, segs) = (crate::pro_r3_mega_layout::Q_HEADS, crate::pro_r3_mega_layout::Q_SEGMENTS);
        if !inverse { (out % heads) * segs + out / heads } else { (out % segs) * heads + out / segs }
    };
    for leader in 0..segments.len() {
        let mut s = source(leader);
        if s == leader {
            continue;
        }
        let mut smallest = true;
        while s != leader {
            if s < leader { smallest = false; break; }
            s = source(s);
        }
        if !smallest {
            continue;
        }
        let held = segments[leader].clone();
        let mut cur = leader;
        loop {
            let src = source(cur);
            if src == leader {
                segments[cur] = held;
                break;
            }
            segments[cur] = segments[src].clone();
            cur = src;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro_r3_mega_layout::{q_b_row, Q_ROWS};

    #[test]
    fn q_b_cycle_walk_matches_the_scratch_permutation_both_ways() {
        let natural: Vec<usize> = (0..Q_ROWS / 16).collect();
        let mut mega = natural.clone();
        q_b_cycles_reference(&mut mega, false);
        for (out_segment, &in_segment) in mega.iter().enumerate() {
            // The scratch kernel moves natural row r to mega row q_b_row(r).
            assert_eq!(q_b_row(in_segment * 16, false), out_segment * 16);
        }
        let mut back = mega.clone();
        q_b_cycles_reference(&mut back, true);
        assert_eq!(back, natural);
    }

    #[test]
    fn q_b_cycles_are_at_most_twelve_long() {
        let source = |out: usize| (out % 128) * 32 + out / 128;
        for start in 0..Q_ROWS / 16 {
            let (mut s, mut len) = (source(start), 1);
            while s != start { s = source(s); len += 1; }
            assert!(len <= 12, "cycle from {start} is {len} long");
        }
    }
}
