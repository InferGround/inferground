//! Lossless row layout glue over the existing asynchronous D2D primitive.
use crate::{Error, Result};
use mimo26f_kernels::mimo26f::r4_group_rows;
use mimo26f_kernels::host::{current_device_index, d2d_async, set_device, DeviceBuf, Event, Stream};

const LIMIT: usize = 32 << 20;
#[derive(Clone, Debug)]
pub struct CopyPlan {
    rows: Vec<(usize, usize, usize)>,
    source_end: usize,
    destination_end: usize,
    source_start: usize,
    destination_start: usize,
}
fn error(message: &str) -> Error {
    Error::new(format!("r4-layout: {message}"))
}
impl CopyPlan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        source_bytes: usize,
        destination_bytes: usize,
        source_offset: usize,
        destination_offset: usize,
        source_pitch: usize,
        destination_pitch: usize,
        width: usize,
        rows: usize,
    ) -> Result<Self> {
        if !matches!(rows, 1 | 3) {
            return Err(error("original row layout requires one or three rows"));
        }
        Self::build(source_bytes, destination_bytes, source_offset, destination_offset, source_pitch, destination_pitch, width, rows)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_matrix(
        source_bytes: usize,
        destination_bytes: usize,
        source_offset: usize,
        destination_offset: usize,
        source_pitch: usize,
        destination_pitch: usize,
        width: usize,
        rows: usize,
    ) -> Result<Self> {
        if !matches!(rows, 32 | 64) {
            return Err(error("matrix row layout requires thirty-two or sixty-four rows"));
        }
        Self::build(source_bytes, destination_bytes, source_offset, destination_offset, source_pitch, destination_pitch, width, rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        source_bytes: usize,
        destination_bytes: usize,
        source_offset: usize,
        destination_offset: usize,
        source_pitch: usize,
        destination_pitch: usize,
        width: usize,
        rows: usize,
    ) -> Result<Self> {
        if !matches!(rows, 1 | 3 | 32 | 64)
            || width == 0
            || width > LIMIT
            || source_pitch < width
            || destination_pitch < width
            || source_pitch > LIMIT
            || destination_pitch > LIMIT
            || [
                source_offset,
                destination_offset,
                source_pitch,
                destination_pitch,
                width,
            ]
            .iter()
            .any(|value| value % 16 != 0)
        {
            return Err(error(
                "row count, pitch, width or alignment refused before submission",
            ));
        }
        let mut offsets = Vec::with_capacity(rows);
        for row in 0..rows {
            let source = source_pitch
                .checked_mul(row)
                .and_then(|value| source_offset.checked_add(value))
                .ok_or_else(|| error("source row offset overflow"))?;
            let destination = destination_pitch
                .checked_mul(row)
                .and_then(|value| destination_offset.checked_add(value))
                .ok_or_else(|| error("destination row offset overflow"))?;
            if source
                .checked_add(width)
                .is_none_or(|end| end > source_bytes)
                || destination
                    .checked_add(width)
                    .is_none_or(|end| end > destination_bytes)
            {
                return Err(error("complete row rectangle exceeds its logical buffer"));
            }
            offsets.push((source, destination, width));
        }
        let last = offsets.last().expect("one or three validated rows");
        Ok(Self {
            source_end: last.0 + width,
            destination_end: last.1 + width,
            source_start: source_offset,
            destination_start: destination_offset,
            rows: offsets,
        })
    }
    fn addresses(&self, source: usize, destination: usize) -> Result<()> {
        if source == 0 || destination == 0 || source % 16 != 0 || destination % 16 != 0 {
            return Err(error("device pointer alignment or null refused"));
        }
        let (source_start, source_end) = (
            source.checked_add(self.source_start),
            source.checked_add(self.source_end),
        );
        let (destination_start, destination_end) = (
            destination.checked_add(self.destination_start),
            destination.checked_add(self.destination_end),
        );
        let (Some(source_start), Some(source_end), Some(destination_start), Some(destination_end)) =
            (source_start, source_end, destination_start, destination_end)
        else {
            return Err(error("device pointer interval overflow"));
        };
        if source_start < destination_end && destination_start < source_end {
            return Err(error("source and destination rectangles overlap"));
        }
        Ok(())
    }
}

struct DrainOnError<'a> {
    stream: &'a Stream,
    event: &'a Event,
    owner: i32,
    armed: bool,
}
impl Drop for DrainOnError<'_> {
    fn drop(&mut self) {
        if self.armed
            && set_device(self.owner)
                .and_then(|_| self.event.record(self.stream))
                .and_then(|_| self.event.sync())
                .is_err()
        {
            eprintln!(
                "r4-layout: failure drain could not complete; aborting with borrowed buffers live"
            );
            std::process::abort();
        }
    }
}

/// Enqueue pure byte copies; the batch owner retains both buffers through its final drain.
/// The preallocated failure event belongs to that same owner and thread.
pub fn enqueue(
    stream: &Stream,
    source: &DeviceBuf,
    destination: &mut DeviceBuf,
    plan: &CopyPlan,
    failure_event: &Event,
) -> Result<()> {
    let owner = current_device_index();
    if source.device() != owner
        || destination.device() != owner
        || source.bytes() < plan.source_end
        || destination.bytes() < plan.destination_end
    {
        return Err(error("device owner or prepared logical extent changed"));
    }
    plan.addresses(source.ptr() as usize, destination.ptr() as usize)?;
    r4_group_rows::validate_eager_stream(stream).map_err(|e| Error::new(e.to_string()))?;
    let mut guard = DrainOnError {
        stream,
        event: failure_event,
        owner,
        armed: true,
    };
    for &(input, output, bytes) in &plan.rows {
        // Complete rectangle and address validation precedes the first accepted copy.
        unsafe {
            d2d_async(
                stream,
                destination.ptr_at(output).cast_mut(),
                source.ptr_at(input),
                bytes,
            )
        }
        .map_err(|e| Error::new(e.to_string()))?;
    }
    guard.armed = false;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stub_stream_query_never_claims_eager() {
        if !mimo26f_kernels::is_stub_build() {
            return;
        }
        let stream = Stream::new_nonblocking().unwrap();
        assert!(r4_group_rows::validate_eager_stream(&stream)
            .unwrap_err()
            .to_string()
            .contains("actual capture query requires CUDA"));
    }

    #[test]
    fn kva_prefix_copy_preserves_every_u32_bit_and_rejects_naive_contiguous_read() {
        let input: Vec<u32> = (0u32..3 * 576)
            .map(|value| value.wrapping_mul(0x9e3779b9))
            .collect();
        let raw: Vec<u8> = input.iter().flat_map(|value| value.to_le_bytes()).collect();
        let plan =
            CopyPlan::new(raw.len(), 3 * 512 * 4, 0, 0, 576 * 4, 512 * 4, 512 * 4, 3).unwrap();
        let mut output = vec![0; 3 * 512 * 4];
        for &(source, destination, bytes) in &plan.rows {
            output[destination..destination + bytes].copy_from_slice(&raw[source..source + bytes]);
        }
        let expected: Vec<u8> = (0..3)
            .flat_map(|row| {
                input[row * 576..row * 576 + 512]
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
            })
            .collect();
        assert_eq!(output, expected);
        assert_eq!(output[..512 * 4], raw[..512 * 4]);
        assert_ne!(output[512 * 4..], raw[512 * 4..3 * 512 * 4]);
        let changed = output
            .chunks_exact(4)
            .zip(raw.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(changed, 1024);
    }
    #[test]
    fn halo_offsets_and_single_embedding_rows_do_not_touch_padding() {
        for rows in [1, 3] {
            let plan = CopyPlan::new(128, 160, 16, 32, 32, 48, 16, rows).unwrap();
            let source: Vec<u8> = (0..128).collect();
            let mut destination = vec![0x5a; 160];
            for &(input, output, bytes) in &plan.rows {
                destination[output..output + bytes].copy_from_slice(&source[input..input + bytes]);
            }
            for (index, &value) in destination.iter().enumerate() {
                let row = plan
                    .rows
                    .iter()
                    .find(|&&(_, output, bytes)| index >= output && index < output + bytes);
                assert_eq!(
                    value,
                    row.map_or(0x5a, |&(input, output, _)| source[input + index - output])
                );
            }
        }
        let plan = CopyPlan::new(
            154880 * 6144 * 2,
            3 * 6144 * 2,
            7 * 6144 * 2,
            2 * 6144 * 2,
            6144 * 2,
            6144 * 2,
            6144 * 2,
            1,
        )
        .unwrap();
        assert_eq!(plan.rows, vec![(7 * 6144 * 2, 2 * 6144 * 2, 6144 * 2)]);
    }
    #[test]
    fn malformed_complete_rectangles_and_absolute_intervals_are_refused() {
        for rows in [0, 2, 4, usize::MAX] {
            assert!(CopyPlan::new(8192, 8192, 0, 0, 2304, 2048, 2048, rows).is_err());
        }
        for (source, destination, spitch, dpitch, width) in [
            (6655, 6144, 2304, 2048, 2048),
            (6656, 6143, 2304, 2048, 2048),
            (8192, 8192, 2032, 2048, 2048),
            (8192, 8192, 2304, 2032, 2048),
            (8192, 8192, 2304, 2048, 2047),
            (usize::MAX, usize::MAX, LIMIT + 16, 2048, 2048),
        ] {
            assert!(CopyPlan::new(source, destination, 0, 0, spitch, dpitch, width, 3).is_err());
        }
        assert!(CopyPlan::new(usize::MAX, usize::MAX, usize::MAX - 15, 0, 32, 32, 32, 3).is_err());
        let plan = CopyPlan::new(6656, 6144, 0, 0, 2304, 2048, 2048, 3).unwrap();
        plan.addresses(0x10000, 0x20000).unwrap();
        for (source, destination) in [
            (0, 0x20000),
            (0x10001, 0x20000),
            (0x10000, 0x10010),
            (usize::MAX - 15, 0x20000),
        ] {
            assert!(plan.addresses(source, destination).is_err());
        }
    }
}

#[cfg(test)]
mod matrix_admission_tests {
    use super::*;
    #[test]
    fn matrix_rectangle_is_explicit_and_checks_the_last_row_before_submission() {
        for rows in [32, 64] {
            let bytes = rows * 6144 * 4;
            assert!(CopyPlan::new(bytes, bytes, 0, 0, 24576, 24576, 24576, rows).is_err());
            let plan = CopyPlan::new_matrix(bytes, bytes, 0, 0, 24576, 24576, 24576, rows).unwrap();
            assert_eq!(plan.rows.len(), rows);
            assert_eq!(plan.source_end, bytes);
            assert_eq!(plan.destination_end, bytes);
            assert!(CopyPlan::new_matrix(bytes - 1, bytes, 0, 0, 24576, 24576, 24576, rows).is_err());
            assert!(CopyPlan::new_matrix(bytes, bytes - 1, 0, 0, 24576, 24576, 24576, rows).is_err());
        }
        for rows in [0, 1, 3, 31, 33, 63, 65, usize::MAX] {
            assert!(CopyPlan::new_matrix(1 << 24, 1 << 24, 0, 0, 24576, 24576, 24576, rows).is_err());
        }
        assert!(CopyPlan::new(24576, 24576, 0, 0, 24576, 24576, 24576, 1).is_ok());
    }
}
