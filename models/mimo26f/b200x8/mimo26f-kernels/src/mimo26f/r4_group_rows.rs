//! Caller-stream row permutation and BF16 expansion for the grouped MoE seam.
//! Input/output owners must survive the enclosing actor's complete round fence.
use crate::error::{Error, Result};
use crate::host::{current_device_index, set_device, DeviceBuf, Event, Stream};

const MAX_ROWS: usize = 4096;
/// The widest BF16 result of a step: `MAX_ROWS` rows of the 24,576-wide gate/up projection.
const MAX_VALUES: usize = MAX_ROWS * 24576;

fn extent(pointer: usize, bytes: usize) -> Result<(usize, usize)> {
    if pointer == 0 || pointer % 16 != 0 {
        return Err(Error("r4-rows: pointer must be nonnull and 16-byte aligned"));
    }
    Ok((pointer, pointer.checked_add(bytes).ok_or(Error("r4-rows: pointer extent overflow"))?))
}

fn overlaps(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn permutation(map: &[u32], columns: usize) -> Result<usize> {
    if map.len() > MAX_ROWS || !matches!(columns, 2048 | 6144) {
        return Err(Error("r4-rows: unsupported fixed width or row capacity"));
    }
    let mut seen = vec![false; map.len()];
    for &row in map {
        let seen = seen.get_mut(row as usize).ok_or(Error("r4-rows: row index exceeds the input"))?;
        if std::mem::replace(seen, true) {
            return Err(Error("r4-rows: repeated row identity"));
        }
    }
    map.len().checked_mul(columns).and_then(|n| n.checked_mul(4))
        .ok_or(Error("r4-rows: matrix size overflow"))
}

pub(crate) fn disjoint(input: usize, output: usize, input_bytes: usize, output_bytes: usize,
    input_capacity: usize, output_capacity: usize) -> Result {
    if input_bytes > input_capacity || output_bytes > output_capacity {
        return Err(Error("r4-rows: actual buffer capacity is too small"));
    }
    if overlaps(extent(input, input_bytes)?, extent(output, output_bytes)?) {
        return Err(Error("r4-rows: input and output overlap"));
    }
    Ok(())
}

fn widen_geometry(values: usize) -> Result<(usize, usize)> {
    if values > MAX_VALUES {
        return Err(Error("r4-rows: BF16 expansion capacity exceeded"));
    }
    Ok((values * 2, values * 4))
}

fn eager_metadata_admission() -> Result {
    if crate::CaptureGuard::active() {
        return Err(Error("r4-rows: host row-map preparation is illegal during graph capture"));
    }
    Ok(())
}

/// Own the index table and its last reader's completion event together.
/// Map updates wait for that reader, including when the caller changes streams.
pub struct RowMap {
    device: i32,
    capacity: usize,
    metadata: DeviceBuf,
    done: Event,
    pending: bool,
}

impl RowMap {
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 || capacity > MAX_ROWS {
            return Err(Error("r4-rows: invalid metadata capacity"));
        }
        if crate::is_stub_build() {
            return Err(Error("r4-rows: CUDA build required"));
        }
        Ok(Self {
            device: current_device_index(), capacity,
            metadata: DeviceBuf::alloc(capacity * 4)?,
            done: Event::new_disable_timing()?, pending: false,
        })
    }

    pub fn bytes(&self) -> usize { self.metadata.bytes() }

    fn drain_metadata(&mut self) {
        if self.pending {
            if set_device(self.device).and_then(|_| self.done.sync()).is_err() {
                eprintln!("r4-rows: metadata reader fence failed; aborting with live storage");
                std::process::abort();
            }
            self.pending = false;
        }
    }

    /// Queue output[row, col] = input[map[row], col] on the caller's stream.
    /// Both matrices remain borrowed by the actor until its final stream fence.
    pub fn copy(&mut self, stream: &Stream, input: &DeviceBuf, output: &mut DeviceBuf,
        map: &[u32], columns: usize) -> Result {
        let bytes = permutation(map, columns)?;
        if map.len() > self.capacity {
            return Err(Error("r4-rows: map exceeds its construction capacity"));
        }
        if map.is_empty() { return Ok(()); }
        eager_metadata_admission()?;
        if stream.as_raw().is_null() || current_device_index() != self.device
            || input.device() != self.device || output.device() != self.device
        {
            return Err(Error("r4-rows: owner device or caller stream mismatch"));
        }
        disjoint(input.ptr() as usize, output.ptr() as usize, bytes, bytes, input.bytes(), output.bytes())?;
        let metadata = extent(self.metadata.ptr() as usize, self.metadata.bytes())?;
        if overlaps(metadata, extent(input.ptr() as usize, bytes)?)
            || overlaps(metadata, extent(output.ptr() as usize, bytes)?)
        {
            return Err(Error("r4-rows: matrix aliases the owned row map"));
        }
        #[cfg(not(mimo26f_no_cuda))]
        crate::error::check(unsafe { mimo26f_r4_group_stream_valid(stream.as_raw()) },
            "r4-rows caller stream admission")?;
        self.drain_metadata();
        #[cfg(not(mimo26f_no_cuda))]
        {
            let raw: Vec<u8> = map.iter().flat_map(|row| row.to_le_bytes()).collect();
            // DeviceBuf::write completes its PTDS upload before returning. Failure
            // cannot authorize dropping the host source of an accepted DMA.
            if self.metadata.write(0, &raw).is_err() {
                eprintln!("r4-rows: synchronous metadata upload failed; aborting before source release");
                std::process::abort();
            }
            let result = crate::error::check(unsafe {
                mimo26f_r4_group_copy(stream.as_raw(), input.ptr(), output.ptr_mut(),
                    self.metadata.ptr(), map.len() as u32, columns as u32)
            }, "r4-rows permutation copy");
            if self.done.record(stream).is_err() {
                eprintln!("r4-rows: reader event publication failed; aborting with live storage");
                std::process::abort();
            }
            self.pending = true;
            result
        }
        #[cfg(mimo26f_no_cuda)]
        Err(Error("r4-rows: CUDA build required"))
    }
}

impl Drop for RowMap {
    fn drop(&mut self) {
        if set_device(self.device).is_err() {
            eprintln!("r4-rows: owner device cannot be restored for destruction");
            std::process::abort();
        }
        self.drain_metadata();
    }
}

/// Validate an eager stream before lossless layout submission, including external capture.
pub fn validate_eager_stream(stream: &Stream) -> Result {
    if stream.as_raw().is_null() || crate::CaptureGuard::active() || stream.is_capturing()? {
        return Err(Error("r4-rows: layout copy requires an explicit eager caller stream"));
    }
    #[cfg(not(mimo26f_no_cuda))]
    { crate::error::check(unsafe { mimo26f_r4_group_stream_valid(stream.as_raw()) },
        "r4-rows layout caller stream admission") }
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-rows: actual stream validation requires CUDA"))
}

/// Expand an already BF16 GEMM result; no activation or weight is narrowed here.
pub fn widen(stream: &Stream, input: &DeviceBuf, output: &mut DeviceBuf, values: usize) -> Result {
    let (input_bytes, output_bytes) = widen_geometry(values)?;
    if values == 0 { return Ok(()); }
    if stream.as_raw().is_null() || input.device() != output.device()
        || input.device() != current_device_index()
    {
        return Err(Error("r4-rows: BF16 expansion owner mismatch"));
    }
    disjoint(input.ptr() as usize, output.ptr() as usize, input_bytes, output_bytes, input.bytes(), output.bytes())?;
    #[cfg(not(mimo26f_no_cuda))]
    { crate::error::check(unsafe {
        mimo26f_r4_group_widen(stream.as_raw(), input.ptr(), output.ptr_mut(), values)
    }, "r4-rows BF16 expansion") }
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-rows: CUDA build required"))
}

/// Copy `rows` embedding rows of `row_bytes` each from `table` by the device token ids in
/// `ids` (u32) into `output`, byte for byte; ids at or above `vocab` leave their row as is.
pub fn embedding_gather(stream: &Stream, table: &DeviceBuf, output: &mut DeviceBuf, ids: &DeviceBuf,
    rows: usize, vocab: usize, row_bytes: usize) -> Result {
    if rows == 0 { return Ok(()); }
    if rows > 8192 || vocab == 0 || row_bytes == 0 || !row_bytes.is_multiple_of(16)
        || table.bytes() < vocab.checked_mul(row_bytes).ok_or(Error("r4-rows: embedding table overflows"))?
        || output.bytes() < rows * row_bytes || ids.bytes() < rows * 4
        || u32::try_from(vocab).is_err() || u32::try_from(row_bytes).is_err() {
        return Err(Error("r4-rows: embedding gather geometry refused"));
    }
    if stream.as_raw().is_null() || table.device() != current_device_index()
        || output.device() != table.device() || ids.device() != table.device() {
        return Err(Error("r4-rows: embedding gather owner mismatch"));
    }
    disjoint(table.ptr() as usize, output.ptr() as usize, vocab * row_bytes, rows * row_bytes,
        table.bytes(), output.bytes())?;
    #[cfg(not(mimo26f_no_cuda))]
    { crate::error::check(unsafe {
        mimo26f_embedding_gather(stream.as_raw(), table.ptr(), output.ptr_mut(), ids.ptr(),
            rows as u32, vocab as u32, row_bytes as u32)
    }, "r4-rows embedding gather") }
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-rows: CUDA build required"))
}

/// MTP input ids: write the token of greedy key `keys[i]` (u64) into `ids[dest[i]]`
/// (u32) for `count` keys, on the device. Rows outside `rows` are skipped; an invalid key
/// writes `vocab`, which [`embedding_gather`] leaves untouched.
pub fn mtp_patch_ids(stream: &Stream, ids: &mut DeviceBuf, keys: &DeviceBuf, dest: &DeviceBuf,
    count: usize, rows: usize, vocab: usize) -> Result {
    if count == 0 { return Ok(()); }
    if count > 8192 || rows == 0 || rows > 8192 || vocab == 0 || u32::try_from(vocab).is_err()
        || ids.bytes() < rows * 4 || keys.bytes() < count * 8 || dest.bytes() < count * 4 {
        return Err(Error("r4-rows: MTP id patch geometry refused"));
    }
    if stream.as_raw().is_null() || ids.device() != current_device_index()
        || keys.device() != ids.device() || dest.device() != ids.device() {
        return Err(Error("r4-rows: MTP id patch owner mismatch"));
    }
    #[cfg(not(mimo26f_no_cuda))]
    { crate::error::check(unsafe {
        mimo26f_mtp_patch_ids(stream.as_raw(), ids.ptr_mut(), keys.ptr(), dest.ptr(),
            count as u32, rows as u32, vocab as u32)
    }, "r4-rows MTP id patch") }
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-rows: CUDA build required"))
}

/// Fused merge: `output = bf16(fma(routed, scale, shared))` over `values` BF16 elements, the
/// MoE routed/shared merge without the F32 round trip (bitwise the same result). `values`
/// is a whole number of 6,144-wide rows, at most 8,192 rows; the output may not overlap
/// either input.
pub fn moe_merge_bf16(stream: &Stream, routed: &DeviceBuf, shared: &DeviceBuf,
    output: &mut DeviceBuf, values: usize, scale: f32) -> Result {
    const ROW: usize = 6144;
    if values == 0 || !values.is_multiple_of(ROW) || values > 8192 * ROW || !scale.is_finite()
        || routed.bytes() < values * 2 || shared.bytes() < values * 2
        || output.bytes() < values * 2 {
        return Err(Error("r4-rows: BF16 merge geometry refused"));
    }
    let span = |b: &DeviceBuf| (b.ptr() as usize, b.ptr() as usize + values * 2);
    let overlaps = |a: (usize, usize), b: (usize, usize)| a.0 < b.1 && b.0 < a.1;
    let out = (output.ptr_mut() as usize, output.ptr_mut() as usize + values * 2);
    if overlaps(out, span(routed)) || overlaps(out, span(shared)) {
        return Err(Error("r4-rows: BF16 merge output aliases an input"));
    }
    if stream.as_raw().is_null() || output.device() != current_device_index()
        || routed.device() != output.device() || shared.device() != output.device() {
        return Err(Error("r4-rows: BF16 merge owner mismatch"));
    }
    #[cfg(not(mimo26f_no_cuda))]
    { crate::error::check(unsafe {
        mimo26f_moe_merge_bf16(stream.as_raw(), routed.ptr(), shared.ptr(), output.ptr_mut(),
            values, scale)
    }, "r4-rows BF16 merge") }
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-rows: CUDA build required"))
}

/// Expand BF16 using the captured form of the same row kernel.
///
/// # Safety
/// The caller must cold-admit and retain this stream and every data owner
/// through the captured executable's final reader.
pub unsafe fn widen_on_admitted_capture(
    stream: &Stream, input: &DeviceBuf, output: &mut DeviceBuf, values: usize,
) -> Result {
    if stream.as_raw().is_null() || !crate::CaptureGuard::active() || !stream.is_capturing()? {
        return Err(Error("r4-rows: widening requires an admitted active capture"));
    }
    let (input_bytes, output_bytes) = widen_geometry(values)?;
    if input.device() != output.device() || input.device() != current_device_index() {
        return Err(Error("r4-rows: captured widening buffer owner mismatch"));
    }
    if values == 0 { return Ok(()); }
    disjoint(input.ptr() as usize, output.ptr() as usize, input_bytes, output_bytes, input.bytes(), output.bytes())?;
    #[cfg(not(mimo26f_no_cuda))]
    {crate::error::check(unsafe { mimo26f_r4_group_widen_captured(
        stream.as_raw(), input.ptr(), output.ptr_mut(), values) }, "r4-rows captured BF16 expansion")}
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-rows: captured widening requires CUDA"))
}

/// A real cold-admitted stream, retained through every captured reader.
pub struct CapturedWiden {
    stream:std::rc::Rc<Stream>,owner:i32,thread:std::thread::ThreadId,
}
fn capture_scope(expected:usize,actual:usize,owner:i32,current:i32,same_thread:bool,active:bool)->Result {
    if expected==0||expected!=actual||owner<0||owner!=current||!same_thread||!active {
        return Err(Error("r4-rows: captured widening stream, owner, thread or capture scope changed"));
    }Ok(())
}
impl CapturedWiden {
    /// Validate all original stream attributes before any graph begins.
    pub fn new(stream:std::rc::Rc<Stream>)->Result<Self>{
        if crate::is_stub_build(){return Err(Error("r4-rows: captured widening admission requires CUDA"));}
        validate_eager_stream(&stream)?;
        Ok(Self{stream,owner:current_device_index(),thread:std::thread::current().id()})
    }
    pub fn stream_identity(&self)->usize{self.stream.as_raw() as usize}
    /// Expand on the same stream without capture-illegal stream attribute queries.
    ///
    /// # Safety
    /// All actual input/output owners must outlive the graph and its last reader.
    pub unsafe fn capture(&self,stream:&Stream,input:&DeviceBuf,output:&mut DeviceBuf,values:usize)->Result {
        capture_scope(self.stream_identity(),stream.as_raw() as usize,self.owner,current_device_index(),
            self.thread==std::thread::current().id(),crate::CaptureGuard::active())?;
        let (input_bytes,output_bytes)=widen_geometry(values)?;
        if input.device()!=self.owner||output.device()!=self.owner{return Err(Error("r4-rows: captured widening buffer owner mismatch"));}
        disjoint(input.ptr() as usize,output.ptr() as usize,input_bytes,output_bytes,input.bytes(),output.bytes())?;
        if values==0{return Ok(());}
        #[cfg(not(mimo26f_no_cuda))]
        {crate::error::check(unsafe{mimo26f_r4_group_widen_captured(stream.as_raw(),input.ptr(),output.ptr_mut(),values)},"r4-rows captured BF16 expansion")}
        #[cfg(mimo26f_no_cuda)]
        Err(Error("r4-rows: captured widening requires CUDA"))
    }
}

#[cfg(not(mimo26f_no_cuda))]
extern "C" {
    fn mimo26f_r4_group_stream_valid(stream: *mut core::ffi::c_void) -> i32;
    fn mimo26f_r4_group_copy(stream: *mut core::ffi::c_void, input: *const core::ffi::c_void,
        output: *mut core::ffi::c_void, map: *const core::ffi::c_void, rows: u32, columns: u32) -> i32;
    fn mimo26f_r4_group_widen_captured(stream:*mut core::ffi::c_void,input:*const core::ffi::c_void,output:*mut core::ffi::c_void,values:usize)->i32;
    fn mimo26f_r4_group_widen(stream: *mut core::ffi::c_void, input: *const core::ffi::c_void,
        output: *mut core::ffi::c_void, values: usize) -> i32;
    fn mimo26f_embedding_gather(stream: *mut core::ffi::c_void, table: *const core::ffi::c_void,
        output: *mut core::ffi::c_void, ids: *const core::ffi::c_void, rows: u32, vocab: u32,
        row_bytes: u32) -> i32;
    fn mimo26f_moe_merge_bf16(stream: *mut core::ffi::c_void, routed: *const core::ffi::c_void,
        shared: *const core::ffi::c_void, output: *mut core::ffi::c_void, values: usize,
        scale: f32) -> i32;
    fn mimo26f_mtp_patch_ids(stream: *mut core::ffi::c_void, ids: *mut core::ffi::c_void,
        keys: *const core::ffi::c_void, dest: *const core::ffi::c_void, count: u32, rows: u32,
        vocab: u32) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bf16_merge_refuses_bad_geometry_and_aliasing_before_any_launch() {
        const ROW: usize = 6144;
        let stream = Stream::from_raw(std::ptr::null_mut());
        let at = |address: usize, bytes: usize| DeviceBuf::from_dev_ptr(address as *mut _, bytes);
        let (routed, shared) = (at(0x1000_0000, ROW * 2), at(0x2000_0000, ROW * 2));
        let message = |r: Result| format!("{:?}", r.unwrap_err());
        // Not a whole number of rows, more than 8,192 rows, or a short operand.
        for values in [ROW - 8, ROW + 8, 8193 * ROW] {
            let mut out = at(0x3000_0000, values * 2);
            assert!(message(moe_merge_bf16(&stream, &routed, &shared, &mut out, values, 2.5))
                .contains("geometry"));
        }
        let mut out = at(0x3000_0000, ROW * 2);
        let short = at(0x4000_0000, ROW);
        assert!(message(moe_merge_bf16(&stream, &short, &shared, &mut out, ROW, 2.5)).contains("geometry"));
        assert!(message(moe_merge_bf16(&stream, &routed, &shared, &mut out, ROW, f32::NAN)).contains("geometry"));
        // The output may not overlap either input, even partially.
        for base in [0x1000_0000, 0x1000_0000 + ROW, 0x2000_0000 - ROW] {
            let mut alias = at(base, ROW * 2);
            assert!(message(moe_merge_bf16(&stream, &routed, &shared, &mut alias, ROW, 2.5))
                .contains("aliases"));
        }
        // Disjoint operands pass geometry and stop at the (null) stream owner check.
        assert!(message(moe_merge_bf16(&stream, &routed, &shared, &mut out, ROW, 2.5)).contains("owner"));
    }

    #[test]
    fn permutation_has_exact_inverse_for_boundary_rows_and_payload_bits() {
        for rows in [0, 1, 8, 64, 4096] {
            let map: Vec<u32> = (0..rows as u32).rev().collect();
            for cols in [2048, 6144] {
                assert_eq!(permutation(&map, cols).unwrap(), rows * cols * 4);
            }
            let mut inverse = vec![0; rows];
            for (packed, &cell) in map.iter().enumerate() { inverse[cell as usize] = packed; }
            let original: Vec<u32> = (0..rows as u32).map(|row| row.wrapping_mul(0x9e3779b9)).collect();
            let packed: Vec<u32> = map.iter().map(|&row| original[row as usize]).collect();
            let restored: Vec<u32> = inverse.iter().map(|&row| packed[row]).collect();
            assert_eq!(restored, original);
        }
    }
    #[test]
    fn bad_permutation_extents_alignment_and_overlap_are_rejected() {
        assert!(permutation(&[0, 0], 6144).is_err());
        assert!(permutation(&[0, 2], 6144).is_err());
        assert!(permutation(&[0], 6143).is_err());
        assert!(permutation(&vec![0; 4097], 2048).is_err());
        assert!(extent(usize::MAX - 15, 32).is_err());
        assert!(extent(0, 16).is_err());
        assert!(extent(0x10001, 16).is_err());
        assert!(disjoint(0x10000, 0x10010, 32, 32, 32, 32).is_err());
        assert!(disjoint(0x10000, 0x20000, 32, 32, 31, 32).is_err());
        assert!(disjoint(0x10000, 0x20000, 32, 32, 32, 31).is_err());
        disjoint(0x10000, 0x10020, 32, 32, 32, 32).unwrap();
        assert!(widen_geometry(MAX_VALUES + 1).is_err());
        assert_eq!(widen_geometry(MAX_VALUES).unwrap(), (201326592, 402653184));
    }
    #[test]
    fn capture_refuses_host_metadata_before_any_upload_or_reader_wait() {
        eager_metadata_admission().unwrap();
        let guard = crate::CaptureGuard::enter();
        assert!(eager_metadata_admission().is_err());
        drop(guard);
        eager_metadata_admission().unwrap();
    }
    #[test]
    fn layout_caller_refuses_framework_capture_before_runtime_queries() {
        let stream = Stream::new_nonblocking().unwrap();
        let guard = crate::CaptureGuard::enter();
        assert!(validate_eager_stream(&stream).unwrap_err().to_string().contains("explicit eager caller stream"));
        drop(guard);
        if crate::is_stub_build() {
            assert!(validate_eager_stream(&stream).unwrap_err().to_string().contains("actual capture query requires CUDA"));
        }
    }

    #[test]
    fn finite_bf16_cpu_oracle_matches_the_original_dequant_bits() {
        for bits in 0..=u16::MAX {
            if bits & 0x7f80 == 0x7f80 { continue; }
            assert_eq!(super::super::dequant::bf16_to_f32(bits).to_bits(), (bits as u32) << 16);
        }
        assert_eq!(super::super::dequant::bf16_to_f32(0x8000).to_bits(), 0x80000000);
    }
}

fn selection(map: &[u32], full_rows: usize, columns: usize) -> Result<(usize, usize)> {
    if full_rows > MAX_ROWS || map.len() > full_rows || !matches!(columns,2048|6144) {
        return Err(Error("r4-rows: invalid tile selection geometry"));
    }
    let mut seen=vec![false;full_rows];
    for &cell in map {
        let used=seen.get_mut(cell as usize).ok_or(Error("r4-rows: tile cell exceeds complete round"))?;
        if std::mem::replace(used,true) {return Err(Error("r4-rows: duplicate tile cell"));}
    }
    Ok((map.len()*columns*4,full_rows*columns*4))
}
impl RowMap {
    /// Copy selected complete-round rows to a bounded, contiguous tile.
    pub fn gather(&mut self, stream: &Stream, input: &DeviceBuf, output: &mut DeviceBuf,
        cells: &[u32], full_rows: usize, columns: usize) -> Result {
        self.transfer(stream,input,output,cells,full_rows,columns,false)
    }
    /// Scatter a tile back to its original complete-round physical cells.
    pub fn scatter(&mut self, stream: &Stream, input: &DeviceBuf, output: &mut DeviceBuf,
        cells: &[u32], full_rows: usize, columns: usize) -> Result {
        self.transfer(stream,input,output,cells,full_rows,columns,true)
    }
    #[allow(clippy::too_many_arguments)]
    fn transfer(&mut self, stream: &Stream, input: &DeviceBuf, output: &mut DeviceBuf,
        cells: &[u32], full_rows: usize, columns: usize, scatter: bool) -> Result {
        let (tile_bytes,full_bytes)=selection(cells,full_rows,columns)?;
        if cells.len()>self.capacity {return Err(Error("r4-rows: tile map exceeds owned metadata capacity"));}
        if cells.is_empty() {return Ok(());}
        validate_eager_stream(stream)?;
        if current_device_index()!=self.device || input.device()!=self.device || output.device()!=self.device {
            return Err(Error("r4-rows: tile transfer owner mismatch"));
        }
        let (input_bytes,output_bytes)=if scatter {(tile_bytes,full_bytes)}else{(full_bytes,tile_bytes)};
        disjoint(input.ptr() as usize,output.ptr() as usize,input_bytes,output_bytes,input.bytes(),output.bytes())?;
        let metadata=extent(self.metadata.ptr() as usize,self.metadata.bytes())?;
        if overlaps(metadata,extent(input.ptr() as usize,input_bytes)?) || overlaps(metadata,extent(output.ptr() as usize,output_bytes)?) {
            return Err(Error("r4-rows: tile matrix aliases owned metadata"));
        }
        self.drain_metadata();
        #[cfg(not(mimo26f_no_cuda))]
        {
            let raw:Vec<u8>=cells.iter().flat_map(|cell|cell.to_le_bytes()).collect();
            if self.metadata.write(0,&raw).is_err() {
                eprintln!("r4-rows: tile metadata upload failed with live host source");std::process::abort();
            }
            let result=crate::error::check(unsafe {
                mimo26f_r4_group_transfer(stream.as_raw(),input.ptr(),output.ptr_mut(),self.metadata.ptr(),
                    cells.len() as u32,full_rows as u32,columns as u32,i32::from(scatter))
            },"r4-rows tile transfer");
            if self.done.record(stream).is_err() {
                eprintln!("r4-rows: tile reader publication failed with live owners");std::process::abort();
            }
            self.pending=true;result
        }
        #[cfg(mimo26f_no_cuda)]
        Err(Error("r4-rows: tile transfer requires CUDA"))
    }
}
#[cfg(not(mimo26f_no_cuda))]
extern "C" {
    fn mimo26f_r4_group_transfer(stream:*mut core::ffi::c_void,input:*const core::ffi::c_void,
        output:*mut core::ffi::c_void,map:*const core::ffi::c_void,selected_rows:u32,
        full_rows:u32,columns:u32,scatter:i32)->i32;
}
#[cfg(test)]
mod selection_tests {
    use super::*;
    #[test]
    fn tile_selection_is_injective_inside_the_complete_physical_round() {
        for full in [0,1,8,64,4096] {
            for count in [0,1,3,32,64] {
                if count>full {continue;}
                let map:Vec<_>=(full-count..full).rev().map(|v|v as u32).collect();
                for columns in [2048,6144] {
                    assert_eq!(selection(&map,full,columns).unwrap(),(count*columns*4,full*columns*4));
                    let input:Vec<_>=(0..full as u32).map(|v|v.wrapping_mul(0x9e3779b9)).collect();
                    let packed:Vec<_>=map.iter().map(|&cell|input[cell as usize]).collect();
                    let mut actual=vec![0xa5a5a5a5;full];
                    for (row,&cell) in map.iter().enumerate() {actual[cell as usize]=packed[row];}
                    for cell in 0..full {assert_eq!(actual[cell],if map.contains(&(cell as u32)) {input[cell]}else{0xa5a5a5a5});}
                }
            }
        }
        for (map,full,columns) in [(vec![0,0],8,6144),(vec![8],8,6144),(vec![0],0,6144),
            (vec![],4097,6144),(vec![0],1,6143)] {assert!(selection(&map,full,columns).is_err());}
    }
}

/// Scatter the stable GPU route map using the original vector copy kernel.
/// Sentinel entries at or beyond full_rows are skipped by the original kernel.
///
/// # Safety
/// The caller validates the GPU map's uniqueness and bounds, and retains all
/// three allocations until its stream completes, including rejected submissions.
pub unsafe fn scatter_device_map(stream:&Stream,input:&DeviceBuf,output:&mut DeviceBuf,
    map:&DeviceBuf,rows:usize)->Result {
    if !matches!(rows,8|64)||stream.as_raw().is_null()
        ||[input,&*output,map].iter().any(|b|b.device()!=current_device_index()) {
        return Err(Error("r4-rows: fixed GPU scatter owner or geometry mismatch"));
    }
    scatter_geometry(input.ptr()as usize,output.ptr()as usize,map.ptr()as usize,
        input.bytes(),output.bytes(),map.bytes(),rows)?;
    #[cfg(not(mimo26f_no_cuda))]
    {crate::error::check(unsafe{mimo26f_r4_group_transfer(stream.as_raw(),input.ptr(),output.ptr_mut(),map.ptr(),rows as u32,rows as u32,6144,1)},"r4-rows fixed GPU scatter")}
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-rows: fixed GPU scatter requires CUDA"))
}

#[cfg(test)]
mod captured_widen_tests {
    use super::*;
    #[test]
    fn capture_scope_retains_the_exact_cold_stream_owner_and_thread(){
        capture_scope(0x1000,0x1000,3,3,true,true).unwrap();
        for args in [(0,0,3,3,true,true),(0x1000,0x2000,3,3,true,true),(0x1000,0x1000,-1,-1,true,true),
            (0x1000,0x1000,3,4,true,true),(0x1000,0x1000,3,3,false,true),(0x1000,0x1000,3,3,true,false)] {
            assert!(capture_scope(args.0,args.1,args.2,args.3,args.4,args.5).is_err());
        }
    }
    #[test]
    fn declarations_only_cannot_fabricate_a_bound_capture_stream(){
        if crate::is_stub_build(){
            let stream=std::rc::Rc::new(Stream::new_nonblocking().unwrap());
            assert!(CapturedWiden::new(stream).is_err());
        }
    }
}

fn scatter_geometry(input:usize,output:usize,map:usize,input_bytes:usize,output_bytes:usize,map_bytes:usize,rows:usize)->Result {
    if !matches!(rows,8|64){return Err(Error("r4-rows: fixed GPU scatter row geometry mismatch"));}
    let bytes=rows*6144*4;
    disjoint(input,output,bytes,bytes,input_bytes,output_bytes)?;
    if map_bytes<rows*4{return Err(Error("r4-rows: fixed GPU scatter map too small"));}
    let metadata=extent(map,rows*4)?;
    if overlaps(metadata,extent(input,bytes)?)||overlaps(metadata,extent(output,bytes)?){
        return Err(Error("r4-rows: fixed GPU scatter aliases its metadata"));
    }Ok(())
}
impl CapturedWiden {
    /// Fixed scatter on this same actual cold-admitted, actor-retained stream.
    ///
    /// # Safety
    /// The caller retains all three real allocation owners through parent graph
    /// retirement. The original device map contains unique cells or sentinels.
    pub unsafe fn scatter(&self,stream:&Stream,input:&DeviceBuf,output:&mut DeviceBuf,map:&DeviceBuf,rows:usize)->Result {
        capture_scope(self.stream_identity(),stream.as_raw()as usize,self.owner,current_device_index(),
            self.thread==std::thread::current().id(),crate::CaptureGuard::active())?;
        if [input,&*output,map].iter().any(|b|b.device()!=self.owner){return Err(Error("r4-rows: captured scatter buffer owner mismatch"));}
        scatter_geometry(input.ptr()as usize,output.ptr()as usize,map.ptr()as usize,
            input.bytes(),output.bytes(),map.bytes(),rows)?;
        #[cfg(not(mimo26f_no_cuda))]
        {crate::error::check(unsafe{mimo26f_r4_group_scatter_captured(stream.as_raw(),input.ptr(),output.ptr_mut(),map.ptr(),rows as u32)},"r4-rows captured fixed GPU scatter")}
        #[cfg(mimo26f_no_cuda)]
        Err(Error("r4-rows: captured scatter requires CUDA"))
    }
}
#[cfg(not(mimo26f_no_cuda))]
extern "C" {
    fn mimo26f_r4_group_scatter_captured(stream:*mut core::ffi::c_void,input:*const core::ffi::c_void,
        output:*mut core::ffi::c_void,map:*const core::ffi::c_void,rows:u32)->i32;
}
#[cfg(test)]
mod captured_scatter_tests {
    use super::*;
    #[test]
    fn fixed_scatter_shares_all_actual_span_and_metadata_rejections(){
        for rows in [8,64]{
            let bytes=rows*6144*4;scatter_geometry(0x1000,0x200000,0x400000,bytes,bytes,rows*4,rows).unwrap();
            for (a,b,m,ac,bc,mc,n)in [
                (0,0x200000,0x400000,bytes,bytes,rows*4,rows),
                (0x1001,0x200000,0x400000,bytes,bytes,rows*4,rows),
                (0x1000,0x1010,0x400000,bytes,bytes,rows*4,rows),
                (0x1000,0x200000,0x1010,bytes,bytes,rows*4,rows),
                (0x1000,0x200000,0x200010,bytes,bytes,rows*4,rows),
                (0x1000,0x200000,0x400000,bytes-1,bytes,rows*4,rows),
                (0x1000,0x200000,0x400000,bytes,bytes-1,rows*4,rows),
                (0x1000,0x200000,0x400000,bytes,bytes,rows*4-1,rows),
                (usize::MAX-15,0x200000,0x400000,bytes,bytes,rows*4,rows),
                (0x1000,0x200000,0x400000,bytes,bytes,rows*4,9),
            ]{assert!(scatter_geometry(a,b,m,ac,bc,mc,n).is_err());}
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn widen_split_projection(
    stream: &Stream, input: &DeviceBuf, first: &mut DeviceBuf, second: &mut DeviceBuf,
    rows: u32, left: u32, right: u32,
) -> Result {
    let rank = current_device_index();
    if stream.as_raw().is_null() || !(1..=64).contains(&rows)
        || !(1..=16384).contains(&left) || !(1..=16384).contains(&right)
        || [input.device(), first.device(), second.device()] != [rank; 3]
    {
        return Err(Error("r5-dense: split projection stream or geometry is invalid"));
    }
    let first_bytes = rows as usize * left as usize * 4;
    let second_bytes = rows as usize * right as usize * 4;
    let input_bytes = (first_bytes + second_bytes) / 2;
    disjoint(input.ptr() as usize, first.ptr() as usize, input_bytes, first_bytes, input.bytes(), first.bytes())?;
    disjoint(input.ptr() as usize, second.ptr() as usize, input_bytes, second_bytes, input.bytes(), second.bytes())?;
    disjoint(first.ptr() as usize, second.ptr() as usize, first_bytes, second_bytes, first.bytes(), second.bytes())?;
    #[cfg(not(mimo26f_no_cuda))]
    {
        unsafe extern "C" {
            fn mimo26f_r5_dense_split_bf16(
                stream: *mut core::ffi::c_void, input: *const core::ffi::c_void, first: *mut core::ffi::c_void,
                second: *mut core::ffi::c_void, rows: u32, left: u32, right: u32,
            ) -> i32;
        }
        crate::error::check(unsafe { mimo26f_r5_dense_split_bf16(
            stream.as_raw(), input.ptr(), first.ptr_mut(), second.ptr_mut(), rows, left, right,
        ) }, "r5-dense split projection")
    }
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r5-dense: split projection requires CUDA"))
}
