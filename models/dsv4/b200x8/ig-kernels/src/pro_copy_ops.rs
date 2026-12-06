//! Checked resident F32 row windows through CUDA's existing 2D D2D copy API.
//! Used for the approved Pro layout adapters; no arithmetic or host fallback.
use crate::DeviceBuf;

/// Rows one pitched copy may cover: the largest packed block (an 8192-row long prefill block or
/// the M8192 prompt). Every copy also checks its owners' byte lengths, so the bound only refuses
/// a geometry no caller has.
pub const MAX_ROW_COPY_ROWS: usize = 8192;

#[derive(Clone, Copy, Debug)]
pub struct ProF32RowCopy {
    pub rows: usize,
    pub width: usize,
    pub src_pitch: usize,
    pub dst_pitch: usize,
    pub src_column: usize,
}
impl ProF32RowCopy {
    pub fn bytes(self) -> Result<(usize, usize), String> {
        if self.rows == 0
            || self.rows > MAX_ROW_COPY_ROWS
            || self.width == 0
            || self.width > 28672
            || self.src_pitch > 57344
            || self.dst_pitch > 57344
            || self.dst_pitch < self.width
            || self
                .src_column
                .checked_add(self.width)
                .is_none_or(|end| end > self.src_pitch)
        {
            return Err("Pro row copy geometry is outside its resident bounds".into());
        }
        Ok((
            ((self.rows - 1) * self.dst_pitch + self.width) * 4,
            ((self.rows - 1) * self.src_pitch + self.src_column + self.width) * 4,
        ))
    }
}
#[cfg(not(ig_no_cuda))]
extern "C" {
    fn cudaMemcpy2DAsync(
        dst: *mut std::ffi::c_void,
        dpitch: usize,
        src: *const std::ffi::c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}
pub fn copy_rows(
    output: &mut DeviceBuf,
    input: &DeviceBuf,
    shape: ProF32RowCopy,
) -> Result<(), String> {
    let copied = copy_row_words_async(output, 0, input, shape);
    let drained = crate::sync_per_thread().map_err(|e| e.to_string());
    copied?;
    drained
}

fn destination_word_offset(shape: ProF32RowCopy, column: usize) -> Result<usize, String> {
    if column.checked_add(shape.width).is_none_or(|end| end > shape.dst_pitch) {
        return Err("Pro row copy destination column exceeds its pitch".into());
    }
    Ok(column * 4)
}

/// Enqueue a pitched row copy of raw four-byte words. Two BF16 elements
/// form one word; no interpretation or arithmetic is performed.
/// The caller must retain the owners until the per-thread stream drains.
pub fn copy_row_words_async(
    output: &mut DeviceBuf,
    dst_column: usize,
    input: &DeviceBuf,
    shape: ProF32RowCopy,
) -> Result<(), String> {
    let (out_bytes, in_bytes) = shape.bytes()?;
    let dst_offset = destination_word_offset(shape, dst_column)?;
    let out_bytes = out_bytes + dst_offset;
    if output.bytes() < out_bytes || input.bytes() < in_bytes {
        return Err("Pro row copy buffer is too short".into());
    }
    #[cfg(ig_no_cuda)]
    {
        Err("Pro resident row copy requires a real CUDA build".into())
    }
    #[cfg(not(ig_no_cuda))]
    {
        let device = crate::get_device();
        if output.device() != device
            || input.device() != device
            || output.is_pinned()
            || input.is_pinned()
        {
            return Err("Pro row copy requires resident owners on the selected device".into());
        }
        let op = output.ptr() as usize;
        let ip = input.ptr() as usize;
        if !(op.checked_add(out_bytes).is_some_and(|end| end <= ip)
            || ip.checked_add(in_bytes).is_some_and(|end| end <= op))
        {
            return Err("Pro row copy owners overlap".into());
        }
        let status = unsafe {
            cudaMemcpy2DAsync(
                output.ptr_at(dst_offset) as *mut _,
                shape.dst_pitch * 4,
                input.ptr_at(shape.src_column * 4),
                shape.src_pitch * 4,
                shape.width * 4,
                shape.rows,
                3,
                2usize as *mut std::ffi::c_void,
            )
        };
        if status != 0 {
            return Err(format!("Pro CUDA row copy status {status}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_gate_up_bf16_words_preserve_m32_and_m128_rows() {
        for rows in [32, 128] {
            let shape = ProF32RowCopy {
                rows, width: 1536, src_pitch: 1536, dst_pitch: 3072, src_column: 0,
            };
            let (first_end, input) = shape.bytes().unwrap();
            assert_eq!(input, rows * 3072 * 2);
            assert_eq!(destination_word_offset(shape, 0).unwrap(), 0);
            assert_eq!(
                first_end + destination_word_offset(shape, 1536).unwrap(),
                rows * 6144 * 2,
            );
            assert!(destination_word_offset(shape, 1537).is_err());
            assert!(destination_word_offset(shape, usize::MAX).is_err());
        }
    }

    /// The copies an 8192-row packed block makes (the fused WQKV split, the compressor's
    /// [kv | score] rows, the shared expert gate|up, SwiGLU's gate and up) fit the bound, every
    /// geometry below 6144 rows keeps its bytes, and 8193 rows are refused.
    #[test]
    fn copies_of_an_8192_row_block_fit_the_bound() {
        let shapes = |rows| [
            ProF32RowCopy { rows, width: 1536, src_pitch: 1536, dst_pitch: 3072, src_column: 0 },
            ProF32RowCopy { rows, width: 1024, src_pitch: 1024, dst_pitch: 2048, src_column: 0 },
            ProF32RowCopy { rows, width: 1024, src_pitch: 2048, dst_pitch: 1024, src_column: 1024 },
            ProF32RowCopy { rows, width: 3072, src_pitch: 6144, dst_pitch: 3072, src_column: 3072 },
        ];
        for shape in shapes(MAX_ROW_COPY_ROWS) {
            let (output, input) = shape.bytes().unwrap();
            assert_eq!(output, ((shape.rows - 1) * shape.dst_pitch + shape.width) * 4);
            assert_eq!(input, ((shape.rows - 1) * shape.src_pitch + shape.src_column + shape.width) * 4);
        }
        for rows in [4096, 6144, 6145, 8191] {
            assert!(shapes(rows).iter().all(|shape| shape.bytes().is_ok()), "{rows}");
        }
        assert!(shapes(MAX_ROW_COPY_ROWS + 1).iter().all(|shape| shape.bytes().is_err()));
        assert_eq!(MAX_ROW_COPY_ROWS, 8192);
    }

    #[test]
    fn actual_head_padding_and_expert_gate_up_windows() {
        assert_eq!(
            ProF32RowCopy {
                rows: 128,
                width: 4,
                src_pitch: 4,
                dst_pitch: 24,
                src_column: 0
            }
            .bytes()
            .unwrap(),
            (12208, 2048)
        );
        assert_eq!(
            ProF32RowCopy {
                rows: 6144,
                width: 3072,
                src_pitch: 6144,
                dst_pitch: 3072,
                src_column: 3072
            }
            .bytes()
            .unwrap(),
            (75497472, 150994944)
        );
        for shape in [
            ProF32RowCopy {
                rows: 0,
                width: 4,
                src_pitch: 4,
                dst_pitch: 24,
                src_column: 0,
            },
            ProF32RowCopy {
                rows: 128,
                width: 4,
                src_pitch: 4,
                dst_pitch: 24,
                src_column: 1,
            },
            ProF32RowCopy {
                rows: 128,
                width: 24,
                src_pitch: 24,
                dst_pitch: 4,
                src_column: 0,
            },
            ProF32RowCopy {
                rows: usize::MAX,
                width: 4,
                src_pitch: 4,
                dst_pitch: 24,
                src_column: 0,
            },
        ] {
            assert!(shape.bytes().is_err());
        }
    }
}
