//! Fixed-row transport over the qualified TRT block-strided copy mapping.
use super::sym::{SymSeg, SymSlotTable};
use crate::error::{Error, Result};
use crate::host::DeviceBuf;

const ROW_BYTES: u64 = 6144 * 4;
const TABLE_BYTES: usize = 8 * 4 * 8;
const MAX_SEGMENTS: usize = 64;

fn admit(segments: &[SymSeg], capacities: &[usize; 32]) -> Result {
    admit_limit(segments, capacities, MAX_SEGMENTS)
}

fn admit_limit(segments: &[SymSeg], capacities: &[usize; 32], limit: usize) -> Result {
    if segments.is_empty() || segments.len() > limit {
        return Err(Error(if limit == MAX_SEGMENTS {
            "r4-copy: segment count must be one through 64"
        } else {
            "r4-copy: explicit matrix count must be one through 4096"
        }));
    }
    let table = SymSlotTable::new(8).map_err(|_| Error("r4-copy: invalid table"))?;
    let direction = (segments[0].src_slot, segments[0].dst_slot);
    if !matches!(direction, (0, 1) | (2, 3)) {
        return Err(Error("r4-copy: unsupported slot direction"));
    }
    let mut writes = Vec::with_capacity(segments.len());
    for segment in segments {
        segment
            .validate(&table)
            .map_err(|_| Error("r4-copy: invalid card or slot"))?;
        if (segment.src_slot, segment.dst_slot) != direction
            || segment.bytes != ROW_BYTES
            || segment.src_off % ROW_BYTES != 0
            || segment.dst_off % ROW_BYTES != 0
        {
            return Err(Error(
                "r4-copy: expected aligned F32 row and one slot direction",
            ));
        }
        let source_end = segment
            .src_off
            .checked_add(ROW_BYTES)
            .ok_or(Error("r4-copy: source extent overflow"))?;
        let destination_end = segment
            .dst_off
            .checked_add(ROW_BYTES)
            .ok_or(Error("r4-copy: destination extent overflow"))?;
        let source_index = segment.src_card as usize * 4 + segment.src_slot as usize;
        let destination_index = segment.dst_card as usize * 4 + segment.dst_slot as usize;
        if source_end > capacities[source_index] as u64
            || destination_end > capacities[destination_index] as u64
        {
            return Err(Error("r4-copy: segment exceeds its actual slot storage"));
        }
        writes.push((destination_index, segment.dst_off, destination_end));
    }
    writes.sort_unstable();
    if writes
        .windows(2)
        .any(|pair| pair[0].0 == pair[1].0 && pair[1].1 < pair[0].2)
    {
        return Err(Error("r4-copy: overlapping destination rows"));
    }
    Ok(())
}

#[cfg(any(not(mimo26f_no_cuda), test))]
fn encode(segments: &[SymSeg]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(segments.len() * 48);
    for segment in segments {
        raw.extend_from_slice(&segment.src_card.to_le_bytes());
        raw.extend_from_slice(&segment.src_slot.to_le_bytes());
        raw.extend_from_slice(&segment.src_off.to_le_bytes());
        raw.extend_from_slice(&segment.dst_card.to_le_bytes());
        raw.extend_from_slice(&segment.dst_slot.to_le_bytes());
        raw.extend_from_slice(&[0; 8]);
        raw.extend_from_slice(&segment.dst_off.to_le_bytes());
        raw.extend_from_slice(&segment.bytes.to_le_bytes());
    }
    raw
}

/// All slot owners remain borrowed until the caller fences GPU0's PTDS.
pub fn copy(
    desc: &mut DeviceBuf,
    pointers: &DeviceBuf,
    segments: &[SymSeg],
    capacities: &[usize; 32],
) -> Result {
    admit(segments, capacities)?;
    if !desc.owns_device_storage()
        || !pointers.owns_device_storage()
        || desc.device() != 0
        || pointers.device() != 0
        || crate::host::current_device_index() != 0
        || pointers.bytes() != TABLE_BYTES
        || desc.bytes() < segments.len() * 48
    {
        return Err(Error(
            "r4-copy: GPU0 owned descriptor and complete table required",
        ));
    }
    #[cfg(not(mimo26f_no_cuda))]
    {
        desc.write(0, &encode(segments))?;
        crate::error::check(
            unsafe {
                mimo26f_r4_parallel_segments(desc.ptr(), pointers.ptr(), segments.len() as i32)
            },
            "r4-copy block-strided transport",
        )
    }
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-copy: CUDA build required"))
}

#[cfg(not(mimo26f_no_cuda))]
extern "C" {
    fn mimo26f_r4_parallel_segments(
        desc: *const core::ffi::c_void,
        pointers: *const core::ffi::c_void,
        count: i32,
    ) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row() -> SymSeg {
        SymSeg::dispatch(0, 0, 7, ROW_BYTES, ROW_BYTES)
    }
    fn capacities() -> [usize; 32] {
        [ROW_BYTES as usize * 8; 32]
    }

    #[test]
    fn original_row_mapping_and_shared_reads_are_admitted() {
        let mut rows = Vec::new();
        for card in 0..8 {
            for local in 0..8 {
                rows.push(SymSeg::dispatch(0, 0, card, local * ROW_BYTES, ROW_BYTES));
            }
        }
        admit(&rows, &capacities()).unwrap();
        admit(&[SymSeg::combine(7, 0, 0, 0, ROW_BYTES)], &capacities()).unwrap();
    }

    #[test]
    fn invalid_geometry_or_aliases_are_refused_before_launch() {
        let good = row();
        let caps = capacities();
        assert!(admit(&[], &caps).is_err());
        assert!(admit(&vec![good; 65], &caps).is_err());
        for variant in 0..9 {
            let mut bad = good;
            match variant {
                0 => bad.src_card = 8,
                1 => bad.dst_card = -1,
                2 => bad.src_slot = 1,
                3 => bad.dst_slot = 9,
                4 => bad.bytes = 31,
                5 => bad.src_off = 1,
                6 => bad.dst_off = 1,
                7 => bad.src_off = ROW_BYTES * 8,
                8 => bad.dst_off = ROW_BYTES * 8,
                _ => unreachable!(),
            }
            assert!(admit(&[bad], &caps).is_err(), "variant {variant}");
        }
        let mut overflow = good;
        overflow.src_off = u64::MAX / ROW_BYTES * ROW_BYTES;
        assert!(admit(&[overflow], &[usize::MAX; 32]).is_err());
        assert!(admit(&[good, good], &caps).is_err());
        assert!(admit(&[good, SymSeg::combine(0, 0, 0, 0, ROW_BYTES)], &caps).is_err());
        let mut short = caps;
        short[7 * 4 + 1] = (ROW_BYTES * 2 - 1) as usize;
        assert!(admit(&[good], &short).is_err());
    }

    #[test]
    fn explicit_wire_encoding_matches_the_48_byte_c_abi() {
        let mut segment = SymSeg::combine(7, ROW_BYTES * 2, 3, ROW_BYTES * 4, ROW_BYTES);
        segment._pad = -1;
        let raw = encode(&[segment]);
        assert_eq!(raw.len(), 48);
        assert_eq!(&raw[0..4], &7i32.to_le_bytes());
        assert_eq!(&raw[4..8], &2i32.to_le_bytes());
        assert_eq!(&raw[8..16], &(ROW_BYTES * 2).to_le_bytes());
        assert_eq!(&raw[16..20], &3i32.to_le_bytes());
        assert_eq!(&raw[20..24], &3i32.to_le_bytes());
        assert_eq!(&raw[24..32], &[0; 8]);
        assert_eq!(&raw[32..40], &(ROW_BYTES * 4).to_le_bytes());
        assert_eq!(&raw[40..48], &ROW_BYTES.to_le_bytes());
    }
}

/// Full explicit matrix plan; the original leaf still receives at most 64 rows.
/// All table, slot and descriptor owners survive the caller's final PTDS fence.
pub fn copy_bounded(
    desc: &mut DeviceBuf,
    pointers: &DeviceBuf,
    segments: &[SymSeg],
    capacities: &[usize; 32],
) -> Result {
    admit_limit(segments, capacities, 4096)?;
    if crate::host::CaptureGuard::active() || crate::host::Stream::per_thread().is_capturing()? {
        return Err(Error(
            "r4-copy: bounded transport refuses capture before descriptor upload",
        ));
    }
    if !desc.owns_device_storage()
        || !pointers.owns_device_storage()
        || desc.device() != 0
        || pointers.device() != 0
        || crate::host::current_device_index() != 0
        || pointers.bytes() != TABLE_BYTES
        || desc.bytes() < segments.len() * 48
    {
        return Err(Error(
            "r4-copy: bounded GPU0 descriptor and complete table required",
        ));
    }
    #[cfg(not(mimo26f_no_cuda))]
    {
        desc.write(0, &encode(segments))?;
        for start in (0..segments.len()).step_by(MAX_SEGMENTS) {
            let count = (segments.len() - start).min(MAX_SEGMENTS);
            crate::error::check(
                unsafe {
                    mimo26f_r4_parallel_segments(
                        desc.ptr_at(start * 48),
                        pointers.ptr(),
                        count as i32,
                    )
                },
                "r4-copy bounded block-strided transport",
            )?;
        }
        Ok(())
    }
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-copy: CUDA build required"))
}

#[cfg(test)]
mod bounded_tests {
    use super::*;
    fn rows(count: usize, combine: bool) -> Vec<SymSeg> {
        (0..count)
            .map(|i| {
                if combine {
                    SymSeg::combine(
                        (i % 8) as i32,
                        (i / 8) as u64 * ROW_BYTES,
                        ((i * 5 + 3) % 8) as i32,
                        (i / 8) as u64 * ROW_BYTES,
                        ROW_BYTES,
                    )
                } else {
                    SymSeg::dispatch(
                        (i % 8) as i32,
                        (i / 8) as u64 * ROW_BYTES,
                        ((i * 5 + 3) % 8) as i32,
                        (i / 8) as u64 * ROW_BYTES,
                        ROW_BYTES,
                    )
                }
            })
            .collect()
    }
    #[test]
    fn first_c8_failure_is_the_original_count_gate_not_a_driver_error() {
        let matrix = rows(24 * 8, false);
        let caps = [4096 * ROW_BYTES as usize; 32];
        assert_eq!(
            admit(&matrix, &caps).unwrap_err().0,
            "r4-copy: segment count must be one through 64"
        );
        admit_limit(&matrix, &caps, 4096).unwrap();
        assert!(admit(&rows(64, false), &caps).is_ok());
        assert!(admit(&rows(65, false), &caps).is_err());
    }
    #[test]
    fn complete_descriptor_bytes_are_covered_once_with_the_original_leaf_limit() {
        let caps = [4096 * ROW_BYTES as usize; 32];
        for count in [1, 63, 64, 65, 192, 511, 512, 4095, 4096] {
            for combine in [false, true] {
                let matrix = rows(count, combine);
                admit_limit(&matrix, &caps, 4096).unwrap();
                let encoded = encode(&matrix);
                let mut restored = Vec::new();
                let mut items = 0;
                for start in (0..count).step_by(64) {
                    let end = (start + 64).min(count);
                    assert!((1..=64).contains(&(end - start)));
                    let chunk = &encoded[start * 48..end * 48];
                    assert_eq!(chunk, encode(&matrix[start..end]));
                    restored.extend_from_slice(chunk);
                    items += end - start;
                }
                assert_eq!(items, count);
                assert_eq!(restored, encoded);
            }
        }
        assert!(admit_limit(&[], &caps, 4096).is_err());
        assert!(admit_limit(&rows(4097, false), &caps, 4096).is_err());
    }
    #[test]
    fn cross_chunk_write_alias_and_late_invalid_segments_are_rejected_globally() {
        let caps = [4096 * ROW_BYTES as usize; 32];
        let mut overlap = rows(192, false);
        overlap[64] = overlap[0];
        assert!(overlap.chunks(64).all(|part| admit(part, &caps).is_ok()));
        assert!(admit_limit(&overlap, &caps, 4096).is_err());
        for variant in 0..5 {
            let mut matrix = rows(4096, false);
            let last = matrix.last_mut().unwrap();
            match variant {
                0 => last.dst_off = 4096 * ROW_BYTES,
                1 => last.src_off = u64::MAX / ROW_BYTES * ROW_BYTES,
                2 => last.dst_slot = 3,
                3 => last.src_card = 8,
                _ => last.bytes = ROW_BYTES - 1,
            }
            assert!(admit_limit(&matrix, &caps, 4096).is_err());
        }
    }
    #[test]
    fn bounded_capture_refusal_precedes_any_descriptor_access() {
        if !crate::is_stub_build() {
            return;
        }
        let mut descriptor = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 0);
        let pointers = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 0);
        let caps = [4096 * ROW_BYTES as usize; 32];
        let matrix = rows(192, false);
        {
            let _guard = crate::host::CaptureGuard::enter();
            let failure = copy_bounded(&mut descriptor, &pointers, &matrix, &caps).unwrap_err();
            assert!(failure.0.contains("refuses capture before descriptor upload"));
        }
        let control = copy_bounded(&mut descriptor, &pointers, &matrix, &caps).unwrap_err();
        assert!(!control.0.contains("refuses capture before descriptor upload"));
    }
}

/// Submit exactly sixty-four cold or GPU-generated descriptors on GPU0's PTDS.
///
/// # Safety
/// The caller validates every peer span, descriptor endpoint and nonoverlapping
/// destination, and retains all peer/table/descriptor owners through a proven
/// complete GPU0 PTDS fence on every exit. GPU invalid records must emit safe
/// zero-byte descriptors. This function never uploads CPU metadata.
pub unsafe fn copy_fixed_device_descriptors(desc:&DeviceBuf,pointers:&DeviceBuf)->Result {
    if crate::host::current_device_index()!=0||[desc,pointers].iter().any(|b|!b.owns_device_storage()||b.device()!=0)
        ||desc.bytes()<64*48||pointers.bytes()!=TABLE_BYTES {
        return Err(Error("r4-copy: fixed GPU0 descriptor and complete pointer table required"));
    }
    super::r4_group_rows::disjoint(desc.ptr() as usize,pointers.ptr() as usize,64*48,TABLE_BYTES,desc.bytes(),pointers.bytes())?;
    #[cfg(not(mimo26f_no_cuda))]
    {crate::error::check(unsafe{mimo26f_r4_parallel_segments(desc.ptr(),pointers.ptr(),64)},"r4-copy fixed device descriptors")}
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-copy: CUDA build required"))
}

/// Submit the original sixty-four descriptors on the actual retained GPU0 stream.
///
/// # Safety
/// Preserve the original fixed descriptor/peer span admission and retain every
/// actual table, descriptor, source and destination allocation until this exact
/// stream has truly completed, including Err/panic and every captured replay.
/// A PTDS or unrelated capture-stream fence cannot retire these readers.
pub unsafe fn copy_fixed_device_descriptors_on_stream(
    stream:&crate::Stream,desc:&DeviceBuf,pointers:&DeviceBuf,
)->Result {
    if stream.as_raw().is_null() || crate::host::current_device_index()!=0
        || [desc,pointers].iter().any(|b|!b.owns_device_storage()||b.device()!=0)
        || desc.bytes()<64*48 || pointers.bytes()!=TABLE_BYTES {
        return Err(Error("r4-copy: actual stream, fixed GPU0 descriptor and complete pointer table required"));
    }
    super::r4_group_rows::disjoint(desc.ptr()as usize,pointers.ptr()as usize,
        64*48,TABLE_BYTES,desc.bytes(),pointers.bytes())?;
    #[cfg(not(mimo26f_no_cuda))]
    {
        unsafe extern "C" {
            fn mimo26f_r4_parallel_segments_on_stream(desc:*const core::ffi::c_void,
                pointers:*const core::ffi::c_void,count:i32,stream:*mut core::ffi::c_void)->i32;
        }
        crate::error::check(unsafe{mimo26f_r4_parallel_segments_on_stream(
            desc.ptr(),pointers.ptr(),64,stream.as_raw())},"r4-copy fixed descriptors on actual stream")
    }
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-copy: actual stream transport requires CUDA"))
}

#[cfg(test)]
mod actual_stream_tests {
    use super::*;
    #[test]
    fn foreign_views_and_incomplete_tables_are_refused_before_enqueue() {
        if !crate::is_stub_build(){return;}
        let stream=crate::Stream::per_thread();
        for (desc_bytes,table_bytes)in [(0,0),(3071,256),(3072,255),(3072,256)] {
            let desc=DeviceBuf::from_dev_ptr(0x10000usize as *mut _,desc_bytes);
            let table=DeviceBuf::from_dev_ptr(0x20000usize as *mut _,table_bytes);
            let before=crate::test_hooks::alloc_calls();
            assert!(unsafe{copy_fixed_device_descriptors_on_stream(&stream,&desc,&table)}.is_err());
            assert_eq!(before,crate::test_hooks::alloc_calls());
        }
    }
}
