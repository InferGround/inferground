//! Build packed SWA/C128 metadata from caller-owned resident decode inputs.
use crate::DeviceBuf;
use std::ffi::c_void;

const SWA_WIDTH: usize = 128;
const SWA_PAGE_TOKENS: usize = 256;
const C128_RATIO: usize = 128;
const C128_ALIGNMENT: usize = 64;

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ProDecodeMetaShape {
    pub rows: u32,
    pub max_context: u32,
    pub swa_pages: u32,
    /// Zero selects SWA-only metadata and leaves C128 destinations masked.
    pub c128_pages: u32,
}

impl ProDecodeMetaShape {
    /// Bytes in the SWA input rows, C128 input table, I64 position output,
    /// any scalar I32 output, SWA index output, and C128 index output.
    pub fn bytes(self) -> Result<[usize; 6], String> {
        // R2 D-4a-3: the 64-row MTP verify pass stages [bonus | draft] rows;
        // R3 9.38: 128 rows with four lanes.
        if !(1..=128).contains(&self.rows)
            || !(128..=16_384).contains(&self.max_context)
            || !self.max_context.is_multiple_of(128)
            || !(1..=160).contains(&self.swa_pages)
            || self.c128_pages > 2048
        {
            return Err("Invalid Pro packed decode metadata geometry".into());
        }
        let scalar = self.rows as usize * size_of::<i32>();
        let ctx = self.max_context as usize;
        let extra_width = (ctx / C128_RATIO).div_ceil(C128_ALIGNMENT) * C128_ALIGNMENT;
        Ok([scalar * 4, scalar * ctx.div_ceil(SWA_PAGE_TOKENS), scalar * 2,
            scalar, scalar * SWA_WIDTH, scalar * extra_width])
    }
}

pub struct ProDecodeMetaInputs<'a> {
    pub swa_rows: &'a DeviceBuf,
    pub c128_page_table: &'a DeviceBuf,
}

pub struct ProDecodeMetaOutputs<'a> {
    pub positions: &'a mut DeviceBuf,
    pub swa_write_slots: &'a mut DeviceBuf,
    pub swa_indices: &'a mut DeviceBuf,
    pub swa_lengths: &'a mut DeviceBuf,
    pub c128_write_slots: &'a mut DeviceBuf,
    pub c128_indices: &'a mut DeviceBuf,
    pub c128_lengths: &'a mut DeviceBuf,
    pub status: &'a mut DeviceBuf,
}

#[cfg(not(ig_no_cuda))]
#[repr(C)]
struct RawInputs {
    swa_rows: *const i32,
    c128_page_table: *const i32,
}

#[cfg(not(ig_no_cuda))]
#[repr(C)]
struct RawOutputs {
    positions: *mut i64,
    swa_write_slots: *mut i32,
    swa_indices: *mut i32,
    swa_lengths: *mut i32,
    c128_write_slots: *mut i32,
    c128_indices: *mut i32,
    c128_lengths: *mut i32,
    status: *mut i32,
}

#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_decode_metadata_on_stream(
        input: *const RawInputs,
        output: *const RawOutputs,
        shape: *const ProDecodeMetaShape,
        stream: *mut c_void,
    ) -> i32;
}

fn admit(shape: ProDecodeMetaShape, stream: *mut c_void) -> Result<[usize; 6], String> {
    if matches!(stream as usize, 0..=2) {
        return Err("Pro decode metadata requires a real CUDA side stream".into());
    }
    shape.bytes()
}

/// Build fixed-width packed decode indexes and write slots without a host wait.
/// Idle position -1 and invalid input produce no valid destination slots.
/// C128 write slots are valid only on a rollover. The current unmasked extra
/// writer requires those rows to be selected before it is called.
///
/// # Safety
/// The stream must belong to the selected device. All spans must remain valid
/// through capture, replay, and drain. Stage valid PagedKv ownership and page
/// tables before launch, with nonnegative write destinations unique across
/// rows. A nonzero per-row status rejects the step before page commit.
pub unsafe fn launch_on_stream(
    input: ProDecodeMetaInputs<'_>,
    output: ProDecodeMetaOutputs<'_>,
    shape: ProDecodeMetaShape,
    stream: *mut c_void,
) -> Result<(), String> {
    let [main, table, position, scalar, swa, extra] = admit(shape, stream)?;
    let spans = [
        (input.swa_rows, main, 4),
        (input.c128_page_table, table, 4),
        (&*output.positions, position, 8),
        (&*output.swa_write_slots, scalar, 4),
        (&*output.swa_indices, swa, 4),
        (&*output.swa_lengths, scalar, 4),
        (&*output.c128_write_slots, scalar, 4),
        (&*output.c128_indices, extra, 4),
        (&*output.c128_lengths, scalar, 4),
        (&*output.status, scalar, 4),
    ];
    if spans.iter().any(|(b, bytes, align)| b.bytes() != *bytes || b.ptr().is_null()
                        || !(b.ptr() as usize).is_multiple_of(*align)) {
        return Err("Pro decode metadata buffers differ from the fixed geometry".into());
    }
    #[cfg(ig_no_cuda)]
    {
        Err("Pro decode metadata requires a real CUDA build".into())
    }
    #[cfg(not(ig_no_cuda))]
    {
        let device = crate::get_device();
        for (i, &(a, bytes, _)) in spans.iter().enumerate() {
            let start = a.ptr() as usize;
            let end = start.checked_add(bytes).ok_or("Pro decode metadata pointer overflow")?;
            if a.device() != device || a.is_pinned() {
                return Err("Pro decode metadata requires resident buffers on the selected device".into());
            }
            for &(b, bytes, _) in &spans[..i] {
                let other = b.ptr() as usize;
                let other_end = other.checked_add(bytes).ok_or("Pro decode metadata pointer overflow")?;
                if start < other_end && other < end {
                    return Err("Pro decode metadata buffers overlap".into());
                }
            }
        }
        let raw_inputs = RawInputs {
            swa_rows: input.swa_rows.ptr().cast(),
            c128_page_table: input.c128_page_table.ptr().cast(),
        };
        let raw_outputs = RawOutputs {
            positions: output.positions.ptr_mut().cast(),
            swa_write_slots: output.swa_write_slots.ptr_mut().cast(),
            swa_indices: output.swa_indices.ptr_mut().cast(),
            swa_lengths: output.swa_lengths.ptr_mut().cast(),
            c128_write_slots: output.c128_write_slots.ptr_mut().cast(),
            c128_indices: output.c128_indices.ptr_mut().cast(),
            c128_lengths: output.c128_lengths.ptr_mut().cast(),
            status: output.status.ptr_mut().cast(),
        };
        let code = unsafe { ig_pro_decode_metadata_on_stream(&raw_inputs, &raw_outputs, &shape, stream) };
        if code != 0 {
            return Err(format!("Pro decode metadata CUDA status {code}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_geometry_matches_both_c128_index_widths() {
        let shape = ProDecodeMetaShape { rows: 8, max_context: 8192, swa_pages: 25, c128_pages: 256 };
        assert_eq!(size_of::<ProDecodeMetaShape>(), 16);
        assert_eq!(shape.bytes().unwrap(), [128, 1024, 64, 32, 4096, 2048]);
        assert_eq!(ProDecodeMetaShape { max_context: 9472, ..shape }.bytes().unwrap(),
                   [128, 1184, 64, 32, 4096, 4096]);
        let swa = ProDecodeMetaShape { rows: 32, max_context: 9472, c128_pages: 0, ..shape };
        assert_eq!(swa.bytes().unwrap(), [512, 4736, 256, 128, 16384, 16384]);
        // R2 D-4a-3: the 64-row MTP verify pass; every extent scales with the rows.
        assert_eq!(ProDecodeMetaShape { rows: 64, ..shape }.bytes().unwrap(),
                   shape.bytes().unwrap().map(|bytes| bytes * 8));
        // R3 9.38: the four-lane verify pass has 128 rows.
        assert_eq!(ProDecodeMetaShape { rows: 128, ..shape }.bytes().unwrap(),
                   shape.bytes().unwrap().map(|bytes| bytes * 16));
        assert!(ProDecodeMetaShape { rows: 129, ..shape }.bytes().is_err());
        assert!(ProDecodeMetaShape { max_context: 9473, ..shape }.bytes().is_err());
        assert!(ProDecodeMetaShape { c128_pages: 2049, ..shape }.bytes().is_err());
        for raw in 0..=2 {
            assert!(admit(shape, raw as *mut c_void).is_err());
        }
    }
}
