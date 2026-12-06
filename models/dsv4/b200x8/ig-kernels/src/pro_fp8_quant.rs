//! Pro BF16 activation producer, using the approved DG/official semantics.
//! The native kernel ports the existing per-row reduction/packing closure.
use crate::DeviceBuf;

#[derive(Clone, Copy, Debug)]
pub struct ProFp8QuantGeometry {
    pub groups: u32,
    pub rows: u32,
    pub cols: u32,
}
impl ProFp8QuantGeometry {
    /// E4M3 activation, packed scale and input BF16 lengths, respectively.
    pub fn bytes(self) -> std::result::Result<(usize, usize, usize), String> {
        let full_prefill = self.rows == 8192 && matches!(self.cols, 1536 | 7168 | 16384);
        if self.groups == 0
            || self.groups > 48
            || self.rows == 0
            || (self.rows > 128 && (self.groups != 1 || (!matches!(self.rows, 256 | 512 | 1024) && !full_prefill)))
            || self.cols == 0
            || self.cols > 16384
            || !self.cols.is_multiple_of(128)
        {
            return Err("Pro FP8 quantization geometry is outside the qualified bounds".into());
        }
        let activation = self.groups as usize * self.rows as usize * self.cols as usize;
        let scales = self.groups as usize
            * (self.rows as usize).div_ceil(4)
            * 4
            * (self.cols as usize / 128).div_ceil(4)
            * 4;
        Ok((activation, scales, activation * 2))
    }
}

#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_fp8_quant_bf16(
        output: *mut std::ffi::c_void,
        scales: *mut std::ffi::c_void,
        input: *const std::ffi::c_void,
        invalid: *mut std::ffi::c_void,
        groups: u32,
        rows: u32,
        cols: u32,
    ) -> i32;
    fn ig_pro_fp8_quant_m8192(
        output: *mut std::ffi::c_void,
        scales: *mut std::ffi::c_void,
        input: *const std::ffi::c_void,
        invalid: *mut std::ffi::c_void,
        cols: u32,
    ) -> i32;
    fn ig_pro_fp8_quant_decode_on_stream(
        output: *mut std::ffi::c_void,
        scales: *mut std::ffi::c_void,
        input: *const std::ffi::c_void,
        invalid: *mut std::ffi::c_void,
        rows: u32,
        cols: u32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    #[cfg(not(ig_no_cuda))]
    fn ig_pro_fp8_quant_rows_on_stream(
        output: *mut std::ffi::c_void,
        scales: *mut std::ffi::c_void,
        input: *const std::ffi::c_void,
        invalid: *mut std::ffi::c_void,
        rows: u32,
        cols: u32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    #[cfg(all(test, not(ig_no_cuda)))]
    fn ig_pro_fp8_quant_general_on_stream(
        output: *mut std::ffi::c_void,
        scales: *mut std::ffi::c_void,
        input: *const std::ffi::c_void,
        invalid: *mut std::ffi::c_void,
        rows: u32,
        cols: u32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    #[cfg(all(test, not(ig_no_cuda)))]
    fn ig_pro_fp8_quant_decode_reference_on_stream(
        output: *mut std::ffi::c_void,
        scales: *mut std::ffi::c_void,
        input: *const std::ffi::c_void,
        invalid: *mut std::ffi::c_void,
        rows: u32,
        cols: u32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}

/// Eager qualification boundary: resident distinct owners, exact BF16 input,
/// official nonfinite refusal, and a completed per-thread stream on return.
pub fn quantize(
    activation: &mut DeviceBuf,
    scales: &mut DeviceBuf,
    input: &DeviceBuf,
    shape: ProFp8QuantGeometry,
) -> std::result::Result<(), String> {
    let (act_bytes, scale_bytes, in_bytes) = shape.bytes()?;
    if activation.bytes() < act_bytes || scales.bytes() < scale_bytes || input.bytes() < in_bytes {
        return Err("Pro FP8 producer buffer is shorter than its geometry".into());
    }
    #[cfg(ig_no_cuda)]
    {
        Err("Pro FP8 activation production requires a real CUDA build".into())
    }
    #[cfg(not(ig_no_cuda))]
    {
        let device = crate::get_device();
        for owner in [&*activation, &*scales, input] {
            if owner.device() != device || owner.is_pinned() {
                return Err(
                    "Pro FP8 producer requires resident owners on the selected device".into(),
                );
            }
        }
        let separate = |a: &DeviceBuf, alen: usize, b: &DeviceBuf, blen: usize| {
            let ap = a.ptr() as usize;
            let bp = b.ptr() as usize;
            match (ap.checked_add(alen), bp.checked_add(blen)) {
                (Some(ae), Some(be)) => ae <= bp || be <= ap,
                _ => false,
            }
        };
        if !separate(activation, act_bytes, scales, scale_bytes)
            || !separate(activation, act_bytes, input, in_bytes)
            || !separate(scales, scale_bytes, input, in_bytes)
        {
            return Err("Pro FP8 producer owners overlap".into());
        }
        // Inside a relaxed-sync scope the nonfinite flag lives in the resident
        // arena and is checked once when the scope finishes.
        let deferred = crate::device_pool::deferred_flag();
        let mut invalid = match deferred {
            Some(_) => None,
            None => Some(DeviceBuf::alloc(4).map_err(|e| e.to_string())?),
        };
        let flag_ptr = match (deferred, invalid.as_mut()) {
            (Some(slot), _) => slot.cast::<std::ffi::c_void>(),
            (None, Some(flag)) => flag.ptr_mut(),
            (None, None) => unreachable!("an eager flag is allocated when none is deferred"),
        };
        let status = unsafe {
            if shape.rows == 8192 {
                ig_pro_fp8_quant_m8192(
                    activation.ptr_mut(), scales.ptr_mut(), input.ptr(), flag_ptr, shape.cols,
                )
            } else {
                ig_pro_fp8_quant_bf16(
                    activation.ptr_mut(), scales.ptr_mut(), input.ptr(), flag_ptr,
                    shape.groups, shape.rows, shape.cols,
                )
            }
        };
        if status != 0 {
            let _ = crate::sync_per_thread();
            return Err(format!("Pro FP8 producer CUDA status {status}"));
        }
        let Some(invalid) = invalid else {
            return Ok(());
        };
        let completion = crate::sync_per_thread().map_err(|e| e.to_string());
        completion?;
        let mut flag = [0u8; 4];
        invalid.read(0, &mut flag).map_err(|e| e.to_string())?;
        if u32::from_le_bytes(flag) != 0 {
            return Err("Pro FP8 producer input contains nonfinite BF16 values".into());
        }
        Ok(())
    }
}

/// # Safety
/// The operands must be exclusive to the stream until completion and fixed
/// through graph destruction. Check the invalid flag before publishing a step.
pub unsafe fn enqueue_decode_bucket(
    activation: &mut DeviceBuf, scales: &mut DeviceBuf, input: &DeviceBuf,
    invalid: &mut DeviceBuf, rows: u32, cols: u32, stream: *mut std::ffi::c_void,
) -> Result<(), String> {
    if !matches!(rows, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32)
        || !matches!(cols, 1536 | 7168 | 16384) || stream.is_null()
    {
        return Err("Pro decode FP8 quantization requires a physical bucket and valid columns".into());
    }
    let (a, s, x) = (ProFp8QuantGeometry { groups: 1, rows, cols }).bytes()?;
    let device = crate::get_device();
    let spans = [(&*activation, a), (&*scales, s), (input, x), (&*invalid, 4)];
    for (index, (buffer, bytes)) in spans.iter().copied().enumerate() {
        if buffer.bytes() != bytes || buffer.device() != device || buffer.is_pinned() {
            return Err("Pro decode FP8 quantization needs exact resident extents".into());
        }
        let start = buffer.ptr() as usize;
        let end = start.checked_add(bytes).ok_or("Pro decode FP8 address overflow")?;
        for (earlier, size) in spans[..index].iter().copied() {
            let base = earlier.ptr() as usize;
            let limit = base.checked_add(size).ok_or("Pro decode FP8 address overflow")?;
            if start < limit && base < end {
                return Err("Pro decode FP8 operands overlap".into());
            }
        }
    }
    #[cfg(ig_no_cuda)]
    return Err("Pro decode FP8 quantization requires a CUDA build".into());
    #[cfg(not(ig_no_cuda))]
    {
        let status = unsafe {
            ig_pro_fp8_quant_decode_on_stream(
                activation.ptr_mut(), scales.ptr_mut(), input.ptr(), invalid.ptr_mut(), rows, cols, stream,
            )
        };
        if status != 0 {
            return Err(format!("Pro decode FP8 quantization CUDA status {status}"));
        }
        Ok(())
    }
}

/// R2 D-3d: the single-pass producer for any row count on `stream`, with
/// exact resident extents (byte-identical to the general producer).
///
/// # Safety
/// Keep the spans disjoint and resident until the owning graph drains.
pub unsafe fn enqueue_rows(
    activation: &mut DeviceBuf, scales: &mut DeviceBuf, input: &DeviceBuf,
    invalid: &mut DeviceBuf, rows: u32, cols: u32, stream: *mut std::ffi::c_void,
) -> Result<(), String> {
    let (a, s, x) = (ProFp8QuantGeometry { groups: 1, rows, cols }).bytes()?;
    for (buffer, bytes) in [(&*activation, a), (&*scales, s), (input, x), (&*invalid, 4)] {
        if buffer.bytes() != bytes || buffer.is_pinned() {
            return Err("Pro FP8 rows quantization needs exact resident extents".into());
        }
    }
    if stream.is_null() || !matches!(cols, 1536 | 7168 | 16384) {
        return Err("Pro FP8 rows quantization needs a stream and valid columns".into());
    }
    #[cfg(ig_no_cuda)]
    return Err("Pro FP8 rows quantization requires a CUDA build".into());
    #[cfg(not(ig_no_cuda))]
    {
        let status = unsafe {
            ig_pro_fp8_quant_rows_on_stream(activation.ptr_mut(), scales.ptr_mut(), input.ptr(), invalid.ptr_mut(), rows, cols, stream)
        };
        if status != 0 {
            return Err(format!("Pro FP8 rows quantization CUDA status {status}"));
        }
        Ok(())
    }
}

/// R2 D-4a-3: a captured attention's producer: the decode-bucket kernel for
/// the B32 buckets, the rows kernel (byte-identical to the general producer)
/// for the 64-row MTP verify attention.
///
/// # Safety
/// Keep the spans disjoint and resident until the owning graph drains.
pub unsafe fn enqueue_graph_rows(
    activation: &mut DeviceBuf, scales: &mut DeviceBuf, input: &DeviceBuf,
    invalid: &mut DeviceBuf, rows: u32, cols: u32, stream: *mut std::ffi::c_void,
) -> Result<(), String> {
    match rows {
        64 => unsafe { enqueue_rows(activation, scales, input, invalid, rows, cols, stream) },
        _ => unsafe { enqueue_decode_bucket(activation, scales, input, invalid, rows, cols, stream) },
    }
}

/// # Safety
/// Keep the spans disjoint and resident until the owning graph drains.
pub unsafe fn enqueue_wo_b_b32(
    activation: &mut DeviceBuf, scales: &mut DeviceBuf, input: &DeviceBuf,
    invalid: &mut DeviceBuf, stream: *mut std::ffi::c_void,
) -> Result<(), String> {
    unsafe { enqueue_decode_bucket(activation, scales, input, invalid, 32, 16384, stream) }
}

/// # Safety
/// Keep the spans disjoint and resident until the owning graph drains.
pub unsafe fn enqueue_attention_b32(
    activation: &mut DeviceBuf, scales: &mut DeviceBuf, input: &DeviceBuf,
    invalid: &mut DeviceBuf, cols: u32, stream: *mut std::ffi::c_void,
) -> Result<(), String> {
    if !matches!(cols, 7168 | 1536) {
        return Err("Pro B32 attention FP8 quantization has invalid columns".into());
    }
    unsafe { enqueue_decode_bucket(activation, scales, input, invalid, 32, cols, stream) }
}

#[cfg(all(test, not(ig_no_cuda)))]
mod gpu_tests {
    use super::*;
    use crate::{DeviceBuf, SideStream};

    /// R2 E: the decode-bucket kernel matches the general producer byte for
    /// byte, including NaN, infinities, zeros, subnormal and saturating rows.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn decode_bucket_matches_general_producer() {
        let stream = SideStream::new().unwrap();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for rows in [1u32, 2, 4, 8, 12, 16, 24, 32] {
            for cols in [1536u32, 7168, 16384] {
                let (a, s, x) = ProFp8QuantGeometry { groups: 1, rows, cols }.bytes().unwrap();
                let mut host = vec![0u16; x / 2];
                for (index, value) in host.iter_mut().enumerate() {
                    let group = index / 128;
                    let random = next();
                    *value = match group % 7 {
                        0 => 0,
                        1 => (random as u16) & 0x807f,
                        2 => (random as u16) | 0x7000,
                        _ => {
                            let magnitude = 0x3000 + (random % 0x1800) as u16;
                            magnitude | (((random >> 32) as u16) & 0x8000)
                        }
                    };
                    if random % 4093 == 0 {
                        *value = [0x7fc0, 0x7f80, 0xff80][(random % 3) as usize];
                    }
                }
                let bytes: Vec<u8> = host.iter().flat_map(|value| value.to_ne_bytes()).collect();
                let mut input = DeviceBuf::alloc(x).unwrap();
                input.write(0, &bytes).unwrap();
                let run = |reference: bool| {
                    let mut out = DeviceBuf::alloc(a).unwrap();
                    let mut scales = DeviceBuf::alloc(s).unwrap();
                    let mut invalid = DeviceBuf::alloc(4).unwrap();
                    out.write(0, &vec![0xa5; a]).unwrap();
                    scales.write(0, &vec![0x5a; s]).unwrap();
                    invalid.write(0, &[7, 7, 7, 7]).unwrap();
                    let call = if reference {
                        ig_pro_fp8_quant_decode_reference_on_stream
                    } else {
                        ig_pro_fp8_quant_decode_on_stream
                    };
                    let status = unsafe {
                        call(out.ptr_mut(), scales.ptr_mut(), input.ptr(), invalid.ptr_mut(), rows, cols, stream.raw())
                    };
                    assert_eq!(status, 0);
                    stream.synchronize().unwrap();
                    let mut result = (vec![0u8; a], vec![0u8; s], vec![0u8; 4]);
                    out.read(0, &mut result.0).unwrap();
                    scales.read(0, &mut result.1).unwrap();
                    invalid.read(0, &mut result.2).unwrap();
                    result
                };
                let (expected, actual) = (run(true), run(false));
                assert!(expected.0 == actual.0, "codes differ at rows {rows} cols {cols}");
                assert!(expected.1 == actual.1, "scales differ at rows {rows} cols {cols}");
                assert_eq!(expected.2, actual.2, "nonfinite flag differs at rows {rows} cols {cols}");
            }
        }
    }
}

#[cfg(all(test, not(ig_no_cuda)))]
mod prefill_gpu_tests {
    use super::*;
    use crate::{DeviceBuf, XTimeEvent};
    const STREAM_PER_THREAD: *mut std::ffi::c_void = 0x2 as *mut std::ffi::c_void;

    /// R2 E: the rows kernel matches the general producer byte for byte at
    /// prefill and padded row counts; prints both kernels' mean time per call.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn rows_kernel_matches_and_times_general_producer() {
        for rows in [8192u32, 1024, 102, 37] {
            for cols in [1536u32, 7168, 16384] {
                let (a, s, x) = ProFp8QuantGeometry { groups: 1, rows, cols }.bytes().unwrap();
                let mut state = 0x2545_f491_4f6c_dd1du64 ^ ((rows as u64) << 32) ^ cols as u64;
                let bytes: Vec<u8> = (0..x / 2).flat_map(|index| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let value: u16 = if state % 5003 == 0 {
                        [0x7f80, 0xff80, 0x7fc0][(state % 3) as usize]
                    } else if (index / 128) % 9 == 0 {
                        0
                    } else if (index / 128) % 9 == 1 {
                        (state as u16) & 0x807f
                    } else {
                        (0x3000 + (state % 0x1800) as u16) | (((state >> 40) as u16) & 0x8000)
                    };
                    value.to_ne_bytes()
                }).collect();
                let mut input = DeviceBuf::alloc(x).unwrap();
                input.write(0, &bytes).unwrap();
                let run = |general: bool| {
                    let mut out = DeviceBuf::alloc(a).unwrap();
                    let mut scales = DeviceBuf::alloc(s).unwrap();
                    let mut invalid = DeviceBuf::alloc(4).unwrap();
                    scales.write(0, &vec![0x5a; s]).unwrap();
                    invalid.write(0, &[7, 7, 7, 7]).unwrap();
                    let call = if general { ig_pro_fp8_quant_general_on_stream } else { ig_pro_fp8_quant_rows_on_stream };
                    let launch = |out: &mut DeviceBuf, scales: &mut DeviceBuf, invalid: &mut DeviceBuf| unsafe {
                        call(out.ptr_mut(), scales.ptr_mut(), input.ptr(), invalid.ptr_mut(), rows, cols, STREAM_PER_THREAD)
                    };
                    assert_eq!(launch(&mut out, &mut scales, &mut invalid), 0);
                    crate::sync_per_thread().unwrap();
                    let mut result = (vec![0u8; a], vec![0u8; s], vec![0u8; 4]);
                    out.read(0, &mut result.0).unwrap();
                    scales.read(0, &mut result.1).unwrap();
                    invalid.read(0, &mut result.2).unwrap();
                    let (start, end) = (XTimeEvent::new().unwrap(), XTimeEvent::new().unwrap());
                    start.record().unwrap();
                    for _ in 0..50 {
                        assert_eq!(launch(&mut out, &mut scales, &mut invalid), 0);
                    }
                    end.record().unwrap();
                    end.synchronize().unwrap();
                    (result, end.elapsed(&start).unwrap() / 50.0)
                };
                let ((expected, general), (actual, fast)) = (run(true), run(false));
                eprintln!("FP8_QUANT_ROWS rows {rows} cols {cols}: general {general:.1} us, rows kernel {fast:.1} us");
                assert!(expected.0 == actual.0, "codes differ at rows {rows} cols {cols}");
                assert!(expected.1 == actual.1, "scales differ at rows {rows} cols {cols}");
                assert_eq!(expected.2, actual.2, "nonfinite flag differs at rows {rows} cols {cols}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_pro_dense_and_local_expert_geometry() {
        assert_eq!(
            ProFp8QuantGeometry {
                groups: 1,
                rows: 1,
                cols: 7168
            }
            .bytes()
            .unwrap(),
            (7168, 224, 14336)
        );
        assert_eq!(
            ProFp8QuantGeometry {
                groups: 48,
                rows: 128,
                cols: 3072
            }
            .bytes()
            .unwrap(),
            (18874368, 147456, 37748736)
        );
        assert_eq!(
            ProFp8QuantGeometry { groups: 1, rows: 1024, cols: 7168 }.bytes().unwrap(),
            (7_340_032, 57_344, 14_680_064),
        );
        assert!(ProFp8QuantGeometry { groups: 2, rows: 1024, cols: 7168 }.bytes().is_err());
        for cols in [1536, 7168, 16384] {
            let shape = ProFp8QuantGeometry { groups: 1, rows: 8192, cols };
            let (activation, scales, input) = shape.bytes().unwrap();
            assert_eq!(activation, 8192 * cols as usize);
            assert_eq!(scales, activation / 128);
            assert_eq!(input, activation * 2);
            assert!(ProFp8QuantGeometry { groups: 2, ..shape }.bytes().is_err());
            assert!(ProFp8QuantGeometry { rows: 8193, ..shape }.bytes().is_err());
        }
        assert!(ProFp8QuantGeometry { groups: 1, rows: 8192, cols: 512 }.bytes().is_err());
        for shape in [
            ProFp8QuantGeometry {
                groups: 0,
                rows: 8,
                cols: 7168,
            },
            ProFp8QuantGeometry {
                groups: 49,
                rows: 8,
                cols: 7168,
            },
            ProFp8QuantGeometry {
                groups: 1,
                rows: 0,
                cols: 7168,
            },
            ProFp8QuantGeometry {
                groups: 1,
                rows: 129,
                cols: 7168,
            },
            ProFp8QuantGeometry {
                groups: 1,
                rows: 8,
                cols: 7167,
            },
            ProFp8QuantGeometry {
                groups: 1,
                rows: 8,
                cols: u32::MAX,
            },
        ] {
            assert!(shape.bytes().is_err());
        }
    }
}
