//! Checked Pro primitive bindings. No CPU or pinned-memory compute fallback.
//! BF16 gather is a contiguous specialization of the pinned llama.cpp kernel;
//! source/port accounting is in cuda/pro_bf16_gather.cu.

use crate::DeviceBuf;

#[cfg(not(ig_no_cuda))]
use std::ffi::c_void;

#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_get_rows_bf16(
        output: *mut c_void,
        weight: *const c_void,
        tokens: *const c_void,
        invalid: *mut c_void,
        hidden: u32,
        vocab: u32,
        count: u32,
    ) -> i32;
    fn ig_pro_decode_embedding_hc4(
        output: *mut c_void, bf16: *mut c_void, weight: *const c_void,
        tokens: *const c_void, invalid: *mut c_void, rows: u32, stream: *mut c_void,
    ) -> i32;
    fn ig_pro_hc4_broadcast(output: *mut c_void, input: *const c_void, rows: u32) -> i32;
    fn ig_pro_hc4_broadcast_add(hidden: *mut c_void, embed: *const c_void, rows: u32) -> i32;
}

const HC4_HIDDEN: usize = 7168;
const HC4_BROADCAST_MAX_ROWS: usize = 8192;

fn hc4_broadcast_bytes(rows: usize) -> Result<(usize, usize), String> {
    if !(1..=HC4_BROADCAST_MAX_ROWS).contains(&rows) {
        return Err("Pro HC4 broadcast rows are outside 1..8192".into());
    }
    let input_bytes = rows * HC4_HIDDEN * 2;
    Ok((input_bytes * 4, input_bytes))
}

/// Expand contiguous BF16 [rows, 7168] to [rows, 4, 7168] in one launch.
/// The worker must keep both device owners through the per-thread drain.
pub fn pro_broadcast_hc4_async(
    output: &mut DeviceBuf, input: &DeviceBuf, rows: usize,
) -> Result<(), String> {
    let (out_bytes, in_bytes) = hc4_broadcast_bytes(rows)?;
    if output.bytes() != out_bytes || input.bytes() != in_bytes {
        return Err("Pro HC4 broadcast requires exact BF16 input and output extents".into());
    }
    #[cfg(ig_no_cuda)]
    {
        Err("Pro HC4 broadcast requires a real CUDA build and device".into())
    }
    #[cfg(not(ig_no_cuda))]
    {
        let selected = crate::get_device();
        if output.device() != selected || input.device() != selected
            || output.is_pinned() || input.is_pinned()
        {
            return Err("Pro HC4 broadcast requires resident owners on the selected device".into());
        }
        let dst = output.ptr() as usize;
        let src = input.ptr() as usize;
        if !(dst.checked_add(out_bytes).is_some_and(|end| end <= src)
            || src.checked_add(in_bytes).is_some_and(|end| end <= dst))
        {
            return Err("Pro HC4 broadcast input and output overlap".into());
        }
        let status = unsafe { ig_pro_hc4_broadcast(output.ptr_mut(), input.ptr(), rows as u32) };
        if status != 0 {
            return Err(format!("Pro HC4 broadcast CUDA launch status {status}"));
        }
        Ok(())
    }
}

/// R2 D: `hidden[first + row, lane] = bf16(embed[row] + hidden[first + row, lane])`
/// over the four mHC lanes for `rows` rows, in place on the per-thread stream
/// (NextN input combine). The worker keeps both owners through the drain.
pub fn pro_hc4_broadcast_add_async(
    hidden: &mut DeviceBuf, first: usize, embed: &DeviceBuf, rows: usize,
) -> Result<(), String> {
    let (span_bytes, embed_bytes) = hc4_broadcast_bytes(rows)?;
    let offset = first.checked_mul(span_bytes / rows).ok_or("Pro HC4 broadcast add offset overflow")?;
    if offset.checked_add(span_bytes).is_none_or(|end| end > hidden.bytes()) || embed.bytes() < embed_bytes {
        return Err("Pro HC4 broadcast add requires in-bounds BF16 extents".into());
    }
    #[cfg(ig_no_cuda)]
    {
        Err("Pro HC4 broadcast add requires a real CUDA build and device".into())
    }
    #[cfg(not(ig_no_cuda))]
    {
        let selected = crate::get_device();
        if hidden.device() != selected || embed.device() != selected
            || hidden.is_pinned() || embed.is_pinned()
        {
            return Err("Pro HC4 broadcast add requires resident owners on the selected device".into());
        }
        let dst = hidden.ptr() as usize + offset;
        let src = embed.ptr() as usize;
        if !(dst.checked_add(span_bytes).is_some_and(|end| end <= src)
            || src.checked_add(embed.bytes()).is_some_and(|end| end <= dst))
        {
            return Err("Pro HC4 broadcast add operands overlap".into());
        }
        let target = unsafe { hidden.ptr_mut().cast::<u8>().add(offset).cast::<c_void>() };
        let status = unsafe { ig_pro_hc4_broadcast_add(target, embed.ptr(), rows as u32) };
        if status != 0 {
            return Err(format!("Pro HC4 broadcast add CUDA launch status {status}"));
        }
        Ok(())
    }
}

/// Physical decode bucket BF16 gather and HC4 broadcast on the capture stream.
///
/// # Safety
/// The caller must keep the resident buffers until the stream is drained
/// (or until the captured graph is destroyed) and owns the invalid-ID flag.
#[cfg(not(ig_no_cuda))]
pub unsafe fn pro_decode_embedding_hc4_on(
    output: &mut DeviceBuf,
    bf16: &mut DeviceBuf,
    weight: &DeviceBuf,
    tokens: &DeviceBuf,
    invalid: &mut DeviceBuf,
    rows: usize,
    stream: &crate::SideStream,
) -> Result<(), String> {
    if !matches!(rows, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32) {
        return Err("Pro graph embedding requires a physical decode bucket".into());
    }
    let (out_bytes, bf16_bytes) = hc4_broadcast_bytes(rows)?;
    let buffers = [
        (&*output, out_bytes),
        (&*bf16, bf16_bytes),
        (weight, 129280 * HC4_HIDDEN * 2),
        (tokens, rows * 4),
        (&*invalid, 4),
    ];
    let device = crate::get_device();
    for (index, (buffer, bytes)) in buffers.iter().copied().enumerate() {
        if buffer.is_pinned() || buffer.device() != device || buffer.bytes() != bytes {
            return Err("Pro B32 embedding requires exact resident extents".into());
        }
        let start = buffer.ptr() as usize;
        let end = start.checked_add(bytes).ok_or("Pro B32 embedding address overflow")?;
        for (other, len) in buffers[..index].iter().copied() {
            let base = other.ptr() as usize;
            let limit = base.checked_add(len).ok_or("Pro B32 embedding address overflow")?;
            if start < limit && base < end {
                return Err("Pro B32 embedding buffers overlap".into());
            }
        }
    }
    let status = unsafe {
        ig_pro_decode_embedding_hc4(
            output.ptr_mut(), bf16.ptr_mut(), weight.ptr(), tokens.ptr(),
            invalid.ptr_mut(), rows as u32, stream.raw(),
        )
    };
    if status != 0 {
        return Err(format!("Pro B32 embedding CUDA launch status {status}"));
    }
    Ok(())
}

#[cfg(ig_no_cuda)]
pub unsafe fn pro_decode_embedding_hc4_on(
    _output: &mut DeviceBuf,
    _bf16: &mut DeviceBuf,
    _weight: &DeviceBuf,
    _tokens: &DeviceBuf,
    _invalid: &mut DeviceBuf,
    _rows: usize,
    _stream: &crate::SideStream,
) -> Result<(), String> {
    Err("Pro B32 embedding requires real CUDA".into())
}

/// Required output/weight/token byte lengths, checked before a driver call.
pub fn pro_embedding_bytes(
    hidden: u32,
    vocab: u32,
    count: u32,
) -> std::result::Result<(usize, usize, usize), String> {
    if hidden == 0 || vocab == 0 || hidden > 65535 * 256 || count > i32::MAX as u32 {
        return Err("Pro gather dimensions exceed the qualified CUDA grid".into());
    }
    let bytes = |a: u32, b: u32, width: usize| {
        (a as usize)
            .checked_mul(b as usize)
            .and_then(|n| n.checked_mul(width))
            .ok_or_else(|| "Pro gather byte count overflow".to_string())
    };
    Ok((
        bytes(count, hidden, 4)?,
        bytes(vocab, hidden, 2)?,
        bytes(count, 1, 4)?,
    ))
}

/// Eager, blocking qualification primitive. The device invalid-ID flag is
/// read only after the per-thread stream completes, before output is usable.
pub fn pro_embed_bf16(
    output: &mut DeviceBuf,
    weight: &DeviceBuf,
    tokens: &DeviceBuf,
    hidden: u32,
    vocab: u32,
    count: u32,
) -> std::result::Result<(), String> {
    let (out_bytes, weight_bytes, token_bytes) = pro_embedding_bytes(hidden, vocab, count)?;
    if output.bytes() < out_bytes || weight.bytes() < weight_bytes || tokens.bytes() < token_bytes {
        return Err("Pro gather buffer is shorter than its declared shape".into());
    }
    if count == 0 {
        return Ok(());
    }
    #[cfg(ig_no_cuda)]
    {
        Err("Pro BF16 gather requires a real CUDA build and device".into())
    }
    #[cfg(not(ig_no_cuda))]
    {
        let selected = crate::get_device();
        if [output.device(), weight.device(), tokens.device()]
            .iter()
            .any(|device| *device != selected)
            || output.is_pinned()
            || weight.is_pinned()
            || tokens.is_pinned()
        {
            return Err("Pro gather requires resident owners on the selected device".into());
        }
        let disjoint = |source: &DeviceBuf| {
            let dst = output.ptr() as usize;
            let src = source.ptr() as usize;
            match (dst.checked_add(out_bytes), src.checked_add(source.bytes())) {
                (Some(dst_end), Some(src_end)) => dst_end <= src || src_end <= dst,
                _ => false,
            }
        };
        if !disjoint(weight) || !disjoint(tokens) {
            return Err("Pro gather output must not overlap a source owner".into());
        }
        let mut invalid = DeviceBuf::alloc(4).map_err(|error| error.to_string())?;
        let status = unsafe {
            ig_pro_get_rows_bf16(
                output.ptr_mut(),
                weight.ptr(),
                tokens.ptr(),
                invalid.ptr_mut(),
                hidden,
                vocab,
                count,
            )
        };
        if status != 0 {
            return Err(format!("Pro gather CUDA launch status {status}"));
        }
        let mut flag = [0u8; 4];
        invalid
            .read(0, &mut flag)
            .map_err(|error| error.to_string())?;
        if u32::from_le_bytes(flag) != 0 {
            return Err("Pro gather token ID is outside the vocabulary".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actual_pro_embedding_contract_and_grid_refusals() {
        assert_eq!(
            pro_embedding_bytes(7168, 129280, 8).unwrap(),
            (229376, 1853358080, 32)
        );
        assert_eq!(pro_embedding_bytes(7168, 129280, 0).unwrap().0, 0);
        for shape in [
            (0, 129280, 1),
            (7168, 0, 1),
            (u32::MAX, 1, 1),
            (7168, 129280, u32::MAX),
        ] {
            assert!(pro_embedding_bytes(shape.0, shape.1, shape.2).is_err());
        }
    }
}

/// Native BF16 matmul geometry. Groups use disjoint contiguous weight banks
/// and interleaved activation/output row slices (the official wo_a einsum).
#[derive(Clone, Copy, Debug)]
pub struct ProBf16Geometry {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub groups: u32,
}

impl ProBf16Geometry {
    /// Output F32, activation BF16, weight BF16 byte lengths, respectively.
    pub fn bytes(self) -> std::result::Result<(usize, usize, usize), String> {
        self.bytes_with_rows(128)
    }

    pub fn compressor_prefill_bytes(self) -> std::result::Result<(usize, usize, usize), String> {
        if self.groups != 1 || self.k != 7168 || !matches!(self.n, 256 | 512 | 1024) {
            return Err("Pro wide BF16 GEMM requires an official compressor projection".into());
        }
        self.bytes_with_rows(8192)
    }

    fn launch_rows(self) -> u32 {
        match (self.m, self.n, self.k, self.groups) {
            (32, 384, 7168, 1) => 32,
            _ => 16,
        }
    }

    fn bytes_with_rows(self, max_rows: u32) -> std::result::Result<(usize, usize, usize), String> {
        if self.m == 0
            || self.m > max_rows
            || self.n == 0
            || self.k == 0
            || !self.k.is_multiple_of(32)
            || self.groups == 0
            || self.groups > 16
        {
            return Err("Pro BF16 matmul geometry is outside qualification bounds".into());
        }
        let checked = |dims: &[u32], width: usize| {
            dims.iter()
                .try_fold(1usize, |a, b| a.checked_mul(*b as usize))
                .filter(|n| *n <= i32::MAX as usize)
                .and_then(|n| n.checked_mul(width))
                .ok_or_else(|| "Pro BF16 matmul footprint exceeds the checked ABI".to_string())
        };
        Ok((
            checked(&[self.m, self.groups, self.n], 4)?,
            checked(&[self.m, self.groups, self.k], 2)?,
            checked(&[self.groups, self.n, self.k], 2)?,
        ))
    }
}

pub fn pro_bf16_available() -> bool {
    #[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
    {
        crate::dense_lt_abi::bf16_available()
    }
    #[cfg(any(not(ig_dense_lt), ig_no_cuda))]
    {
        false
    }
}

/// Eager cuBLASLt BF16. The fixed B32 Pro router uses a single call. Other
/// batches use row tiles, with one disjoint weight bank per group.
pub fn pro_bf16_gemm(
    output: &mut DeviceBuf,
    activation: &DeviceBuf,
    weight: &DeviceBuf,
    shape: ProBf16Geometry,
) -> std::result::Result<(), String> {
    pro_bf16_gemm_with_bytes(output, activation, weight, shape, shape.bytes()?)
}

pub fn pro_bf16_compressor_gemm(
    output: &mut DeviceBuf,
    activation: &DeviceBuf,
    weight: &DeviceBuf,
    shape: ProBf16Geometry,
) -> std::result::Result<(), String> {
    let bytes = shape.compressor_prefill_bytes()?;
    pro_bf16_gemm_with_bytes(output, activation, weight, shape, bytes)
}

fn pro_bf16_gemm_with_bytes(
    output: &mut DeviceBuf,
    activation: &DeviceBuf,
    weight: &DeviceBuf,
    shape: ProBf16Geometry,
    (out_bytes, act_bytes, weight_bytes): (usize, usize, usize),
) -> std::result::Result<(), String> {
    if output.bytes() < out_bytes || activation.bytes() < act_bytes || weight.bytes() < weight_bytes
    {
        return Err("Pro BF16 matmul buffer is shorter than its geometry".into());
    }
    if !pro_bf16_available() {
        return Err("Pro BF16 matmul requires the real IG_DENSE_LT CUDA backend".into());
    }
    #[cfg(any(not(ig_dense_lt), ig_no_cuda))]
    {
        Err("Pro BF16 matmul backend was not compiled".into())
    }
    #[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
    {
        let selected = crate::get_device();
        for owner in [&*output, activation, weight] {
            if owner.device() != selected || owner.is_pinned() {
                return Err(
                    "Pro BF16 matmul requires resident owners on the selected device".into(),
                );
            }
        }
        let disjoint = |source: &DeviceBuf| {
            let dst = output.ptr() as usize;
            let src = source.ptr() as usize;
            match (dst.checked_add(out_bytes), src.checked_add(source.bytes())) {
                (Some(dst_end), Some(src_end)) => dst_end <= src || src_end <= dst,
                _ => false,
            }
        };
        if !disjoint(activation) || !disjoint(weight) {
            return Err("Pro BF16 matmul output overlaps a source owner".into());
        }
        let lda = shape.groups * shape.k;
        let ldd = shape.groups * shape.n;
        // All planning happens before the first launch. Plan/shape refusals
        // cannot leave a half-launched transient owner's buffers in flight.
        let tile = shape.launch_rows();
        let rows = (0..shape.m).step_by(tile as usize).map(|start| (start, (shape.m - start).min(tile)));
        for (_, count) in rows.clone() {
            crate::dense_lt_abi::bf16_warm(count, shape.n, shape.k, lda, ldd)?;
        }
        let launches = (|| {
            for (start, count) in rows {
                for group in 0..shape.groups {
                    let a =
                        ((start as usize * lda as usize) + (group as usize * shape.k as usize)) * 2;
                    let b = group as usize * shape.n as usize * shape.k as usize * 2;
                    let d =
                        ((start as usize * ldd as usize) + (group as usize * shape.n as usize)) * 4;
                    // The checked full footprints and the tile/group formulas
                    // bound each pointer, including the final partial tile.
                    unsafe {
                        crate::dense_lt_abi::bf16_gemm(
                            output.ptr_mut_at(d),
                            activation.ptr().byte_add(a),
                            weight.ptr().byte_add(b),
                            count,
                            shape.n,
                            shape.k,
                            lda,
                            ldd,
                        )?;
                    }
                }
            }
            Ok(())
        })();
        // Also drain after a late launch refusal: input owners may now drop.
        let completion = crate::sync_per_thread().map_err(|error| error.to_string());
        launches.and(completion)
    }
}

/// Warm the Pro vocabulary shard plan before any rank enters its step collectives.
pub fn pro_head_warm(rows: u32) -> std::result::Result<(), String> {
    // R2 E-21: up to 512 global rows (the 64-row MTP verify head); R3 9.38: 1024 (128 rows).
    if !(1..=1024).contains(&rows) {
        return Err("Pro TP8 head requires 1..1024 rows".into());
    }
    #[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
    { crate::dense_lt_abi::pro_head_warm(rows) }
    #[cfg(any(not(ig_dense_lt), ig_no_cuda))]
    { Err("Pro TP8 head requires IG_DENSE_LT=1 and CUDA".into()) }
}

/// Enqueue the BF16-output head GEMM on the per-thread stream.
pub fn pro_head_gemm(
    output: &mut DeviceBuf, activation: &DeviceBuf, weight: &DeviceBuf, rows: u32,
) -> std::result::Result<(), String> {
    validate_pro_head(output, activation, weight, rows)?;
    #[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
    // The runtime holds all resident buffers through the next PTDS gather.
    unsafe {
        crate::dense_lt_abi::pro_head_gemm(output.ptr_mut(), activation.ptr(), weight.ptr(), rows)
    }
    #[cfg(any(not(ig_dense_lt), ig_no_cuda))]
    { Err("Pro TP8 head requires IG_DENSE_LT=1 and CUDA".into()) }
}

/// # Safety
/// The warmed GEMM workspace and all three buffers are exclusive until drain.
pub unsafe fn pro_head_gemm_on_stream(
    output: &mut DeviceBuf, activation: &DeviceBuf, weight: &DeviceBuf,
    rows: u32, stream: *mut core::ffi::c_void,
) -> std::result::Result<(), String> {
    validate_pro_head(output, activation, weight, rows)?;
    if stream as usize <= 2 {
        return Err("Pro captured TP8 GEMM requires an explicit stream".into());
    }
    #[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
    unsafe {
        crate::dense_lt_abi::pro_head_gemm_on_stream(
            output.ptr_mut(), activation.ptr(), weight.ptr(), rows, stream,
        )
    }
    #[cfg(any(not(ig_dense_lt), ig_no_cuda))]
    { Err("Pro TP8 head requires IG_DENSE_LT=1 and CUDA".into()) }
}

fn validate_pro_head(
    output: &DeviceBuf, activation: &DeviceBuf, weight: &DeviceBuf, rows: u32,
) -> std::result::Result<(), String> {
    // R2 E-21: up to 512 global rows (the 64-row MTP verify head); R3 9.38: 1024 (128 rows).
    if !(1..=1024).contains(&rows) {
        return Err("Pro TP8 head requires 1..1024 rows".into());
    }
    let lengths = [rows as usize * 16160 * 2, rows as usize * 7168 * 2, 16160 * 7168 * 2];
    let buffers = [&*output, activation, weight];
    for (buffer, bytes) in buffers.iter().zip(lengths) {
        if buffer.bytes() < bytes || buffer.device() != crate::get_device() || buffer.is_pinned() {
            return Err("Pro TP8 head requires complete resident BF16 buffers".into());
        }
    }
    for (i, lhs) in buffers.iter().enumerate() {
        let a = lhs.ptr() as usize;
        for (j, rhs) in buffers.iter().enumerate().skip(i + 1) {
            let b = rhs.ptr() as usize;
            if !(a.checked_add(lengths[i]).is_some_and(|end| end <= b)
                || b.checked_add(lengths[j]).is_some_and(|end| end <= a))
            {
                return Err("Pro TP8 head buffers overlap".into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod bf16_tests {
    use super::*;
    #[test]
    fn wide_compressor_keeps_other_bf16_roles_bounded() {
        let shape = ProBf16Geometry { m: 8192, n: 1024, k: 7168, groups: 1 };
        assert_eq!(shape.compressor_prefill_bytes().unwrap(), (32 << 20, 112 << 20, 14 << 20));
        assert!(shape.bytes().is_err());
        assert!(ProBf16Geometry { m: 8193, ..shape }.compressor_prefill_bytes().is_err());
        assert!(ProBf16Geometry { n: 1536, ..shape }.compressor_prefill_bytes().is_err());
        assert!(ProBf16Geometry { groups: 16, ..shape }.compressor_prefill_bytes().is_err());
    }

    #[test]
    fn grouped_pro_woa_footprints_and_invalid_shapes() {
        let shape = ProBf16Geometry {
            m: 128,
            n: 1024,
            k: 4096,
            groups: 16,
        };
        assert_eq!(shape.bytes().unwrap(), (8388608, 16777216, 134217728));
        for bad in [
            ProBf16Geometry { m: 0, ..shape },
            ProBf16Geometry { m: 129, ..shape },
            ProBf16Geometry { k: 4095, ..shape },
            ProBf16Geometry { groups: 0, ..shape },
            ProBf16Geometry {
                groups: 17,
                ..shape
            },
            ProBf16Geometry {
                n: u32::MAX,
                ..shape
            },
        ] {
            assert!(bad.bytes().is_err());
        }
    }
}


#[cfg(test)]
mod hc4_broadcast_tests {
    use super::*;

    #[test]
    fn exact_hc4_broadcast_extents_for_prefill_and_decode() {
        for rows in [1, 8, 128, 8192] {
            let (out, input) = hc4_broadcast_bytes(rows).unwrap();
            assert_eq!(input, rows * 7168 * 2);
            assert_eq!(out, rows * 4 * 7168 * 2);
        }
        for rows in [0, 8193, usize::MAX] {
            assert!(hc4_broadcast_bytes(rows).is_err());
        }
    }
}
