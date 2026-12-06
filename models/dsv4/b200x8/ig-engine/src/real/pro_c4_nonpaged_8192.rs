//! Fixed 8192-row nonpaged C4 operations, independent of scheduler selection.
use super::pro_megamoe_abi::{checked, pt_stream, verified_elf, ErrorFn, Library};
use super::{DeviceBuf, ProOperatorOwner, ProPackedArtifact, Result};
use std::{
    ffi::{c_char, c_int, c_void, CString},
    fs, mem,
    ops::Range,
    ptr::{null_mut, NonNull},
};

const Q: usize = 8192;
const K: usize = 2048;
const HEADS: usize = 64;
const DIM: usize = 128;
const TOPK: usize = 1024;
const PAGE: usize = 64;
const PAGE_BYTES: usize = PAGE * (DIM + 4);
const REQUEST_PAGES: usize = K / PAGE;
const U32_BYTES: usize = mem::size_of::<u32>();
const POS_BYTES: usize = Q * mem::size_of::<i64>();
const METADATA_BYTES: usize = (1 + REQUEST_PAGES + Q * (REQUEST_PAGES + 3)) * U32_BYTES;
const LOGITS_BYTES: usize = Q * K * U32_BYTES;
const QUERY_BYTES: usize = Q * HEADS * DIM;
const WEIGHT_BYTES: usize = Q * HEADS * U32_BYTES;
const MAX_ROTARY_ROWS: usize = 16_384;
const GATHER_MAX_BYTES: usize = 2 << 20;
const GATHER_MAX_SHARED: u32 = 48 << 10;
const OUTPUT_IDS_BYTES: usize = Q * TOPK * U32_BYTES;
const BF16_SWA_WINDOW: usize = 128;

fn validate_bf16_gather(chronological_swa: Range<usize>, compressed_rows: usize) -> Result<()> {
    if chronological_swa != (0..Q) || compressed_rows != K {
        return Err("C4 BF16 gather requires chronological SWA 0..8192 after 2048 C4 rows".into());
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Span {
    pointer: *mut c_void,
    bytes: u64,
}
impl Span {
    fn device(buffer: &DeviceBuf) -> Self {
        Self {
            pointer: buffer.ptr() as *mut c_void,
            bytes: buffer.bytes() as u64,
        }
    }
}

#[repr(C)]
struct QueryShape {
    rows: u32,
    rotary_rows: u32,
    weight_stride_bf16: u32,
    position_bytes: u32,
}

#[repr(C)]
struct QueryBuffers {
    query_bf16: *const c_void,
    weight_bf16: *const c_void,
    rotary_f32: *const c_void,
    positions: *const c_void,
    query_fp8: *mut c_void,
    weight_f32: *mut c_void,
}

type Query = unsafe extern "C" fn(*const QueryShape, *const QueryBuffers, *mut c_void) -> c_int;

fn validate_rotary_rows(rotary_rows: usize) -> Result<()> {
    if !(Q..=MAX_ROTARY_ROWS).contains(&rotary_rows) {
        return Err("M8192 C4 requires rotary coefficients for its complete prefix".into());
    }
    Ok(())
}

fn query_positions(rotary_rows: usize) -> Result<Vec<i64>> {
    validate_rotary_rows(rotary_rows)?;
    // SGLang eager EXTEND emits I64 absolute position IDs.
    Ok((0..Q as i64).collect())
}

fn query_weight_extent(stride: usize) -> Result<usize> {
    if !(HEADS..=65536).contains(&stride) {
        return Err("M8192 C4 BF16 head-weight stride differs".into());
    }
    Ok(((Q - 1) * stride + HEADS) * 2)
}

/// Owned inputs to the exact nonpaged C4 scorer.
pub struct ProC4Nonpaged8192QueryOutput {
    fp8: DeviceBuf,
    weights: DeviceBuf,
}

impl ProC4Nonpaged8192QueryOutput {
    /// Row-major E4M3FN [8192,64,128].
    pub fn query_e4m3fn(&self) -> &DeviceBuf {
        &self.fp8
    }

    /// Row-major F32 [8192,64] with per-head query scale already folded.
    pub fn weights_f32(&self) -> &DeviceBuf {
        &self.weights
    }
}

/// Pinned fused C4 query preparation for a fresh 8192-token prefix.
pub struct ProC4Nonpaged8192Query {
    owner: ProOperatorOwner,
    query: Query,
    _library: Library,
}

impl ProC4Nonpaged8192Query {
    pub fn open(device: i32, reserve_bytes: u64, artifact: ProPackedArtifact<'_>) -> Result<Self> {
        let owner = ProOperatorOwner::new(device, reserve_bytes)?;
        let library = Library::open(&verified_elf(artifact.path, artifact.sha256)?)?;
        let query = unsafe { library.symbol(c"ds_pro_c4_index_query_m8192_on_stream")? };
        Ok(Self {
            owner,
            query,
            _library: library,
        })
    }

    /// Expected inputs are contiguous BF16 [8192,64,128], BF16 [8192,64]
    /// with the explicit row stride, and interleaved F32 [rotary_rows,64].
    /// This fixed-prefix prerequisite stages position IDs 0 through 8191.
    pub fn prepare(
        &self,
        query_bf16: &DeviceBuf,
        weights_bf16: &DeviceBuf,
        weight_stride_bf16: usize,
        rotary_f32: &DeviceBuf,
        rotary_rows: usize,
    ) -> Result<ProC4Nonpaged8192QueryOutput> {
        self.prepare_with_positions(
            query_bf16, weights_bf16, weight_stride_bf16, rotary_f32, rotary_rows, None,
        )
    }

    pub(super) fn prepare_with_positions(
        &self,
        query_bf16: &DeviceBuf,
        weights_bf16: &DeviceBuf,
        weight_stride_bf16: usize,
        rotary_f32: &DeviceBuf,
        rotary_rows: usize,
        positions: Option<&DeviceBuf>,
    ) -> Result<ProC4Nonpaged8192QueryOutput> {
        self.owner.check()?;
        if ig_kernels::capture_status() != 0 {
            return Err("M8192 C4 query requires an eager stream".into());
        }
        validate_rotary_rows(rotary_rows)?;
        let weight_extent = query_weight_extent(weight_stride_bf16)?;
        validate_operand(query_bf16, QUERY_BYTES * 2, self.owner.device)?;
        if weights_bf16.bytes() < weight_extent
            || weights_bf16.device() != self.owner.device
            || weights_bf16.is_pinned()
        {
            return Err("M8192 C4 head weights extent or CUDA device differs".into());
        }
        validate_operand(rotary_f32, rotary_rows * 64 * U32_BYTES, self.owner.device)?;
        let position_bytes = if positions.is_some() { 0 } else { POS_BYTES };
        self.owner.budget((QUERY_BYTES + WEIGHT_BYTES + position_bytes) as u64)?;
        let owned_positions;
        let positions = match positions {
            Some(positions) => {
                validate_operand(positions, POS_BYTES, self.owner.device)?;
                positions
            }
            None => {
                let host = query_positions(rotary_rows)?;
                owned_positions = DeviceBuf::from_bytes(ig_kernels::as_bytes(&host))?;
                &owned_positions
            }
        };
        let mut fp8 = DeviceBuf::alloc(QUERY_BYTES)?;
        let mut weights = DeviceBuf::alloc(WEIGHT_BYTES)?;
        let shape = QueryShape {
            rows: Q as u32,
            rotary_rows: rotary_rows as u32,
            weight_stride_bf16: weight_stride_bf16 as u32,
            position_bytes: mem::size_of::<i64>() as u32,
        };
        let buffers = QueryBuffers {
            query_bf16: query_bf16.ptr(),
            weight_bf16: weights_bf16.ptr(),
            rotary_f32: rotary_f32.ptr(),
            positions: positions.ptr(),
            query_fp8: fp8.ptr_mut(),
            weight_f32: weights.ptr_mut(),
        };
        let status = unsafe { (self.query)(&shape, &buffers, pt_stream()) };
        if let Err(error) = crate::real::pro_ops::prefill_drain() {
            eprintln!("M8192 C4 query stream failed to drain: {error}");
            std::process::abort();
        }
        if status != 0 {
            return Err(format!("Pinned M8192 C4 query launch failed (CUDA {status})").into());
        }
        Ok(ProC4Nonpaged8192QueryOutput { fp8, weights })
    }
}

type Open = unsafe extern "C" fn(
    *mut *mut c_void,
    c_int,
    *const c_void,
    usize,
    *const c_char,
    u32,
) -> c_int;
type OpenWithShared = unsafe extern "C" fn(
    *mut *mut c_void,
    c_int,
    *const c_void,
    usize,
    *const c_char,
    u32,
    u32,
) -> c_int;
type Run = unsafe extern "C" fn(*mut c_void, u32, *const [Span; 12], *mut c_void) -> c_int;
type RunDual =
    unsafe extern "C" fn(*mut c_void, u32, *const [Span; 12], *const Span, *mut c_void) -> c_int;
type CombineBf16 =
    unsafe extern "C" fn(*mut c_void, *const Span, *const Span, *const Span, *mut c_void) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void) -> c_int;

fn request_row_table(pages: &[u32], arena_pages: usize) -> Result<Vec<u32>> {
    if pages.len() != REQUEST_PAGES || !(REQUEST_PAGES..=2048).contains(&arena_pages) {
        return Err("Nonpaged C4 requires 32 pages from one bounded index arena".into());
    }
    for (i, &page) in pages.iter().enumerate() {
        if page as usize >= arena_pages || pages[..i].contains(&page) {
            return Err("Invalid or reused page in the nonpaged C4 request table".into());
        }
    }
    Ok(pages.repeat(Q))
}

fn causal_lengths() -> (Vec<u32>, Vec<u32>) {
    let live: Vec<u32> = (1..=Q as u32).map(|i| i / 4).collect();
    let ke: Vec<u32> = live
        .iter()
        .map(|&k| if k > TOPK as u32 { k } else { 0 })
        .collect();
    (live, ke)
}

/// Read-only descriptors used by the pinned gather, scorer and TopK bridge.
pub(super) struct ProC4Nonpaged8192Metadata {
    arena_pages: usize,
    length: DeviceBuf,
    request: DeviceBuf,
    table: DeviceBuf,
    live: DeviceBuf,
    ks: DeviceBuf,
    ke: DeviceBuf,
}

impl ProC4Nonpaged8192Metadata {
    fn allocate(owner: &ProOperatorOwner, arena_pages: usize) -> Result<Self> {
        owner.budget(METADATA_BYTES as u64)?;
        let (live, ke) = causal_lengths();
        let upload = |bytes: &[u8]| -> Result<DeviceBuf> {
            let mut output = DeviceBuf::alloc(bytes.len())?;
            output.write(0, bytes)?;
            Ok(output)
        };
        Ok(Self {
            arena_pages,
            length: upload(&(K as u32).to_ne_bytes())?,
            request: DeviceBuf::alloc(REQUEST_PAGES * U32_BYTES)?,
            table: DeviceBuf::alloc(Q * REQUEST_PAGES * U32_BYTES)?,
            live: upload(ig_kernels::as_bytes(&live))?,
            ks: upload(ig_kernels::as_bytes(&vec![0_u32; Q]))?,
            ke: upload(ig_kernels::as_bytes(&ke))?,
        })
    }

    fn stage(&mut self, page_table: &[u32], row_table: &[u32]) -> Result<()> {
        self.request.write(0, ig_kernels::as_bytes(page_table))?;
        self.table.write(0, ig_kernels::as_bytes(row_table))?;
        Ok(())
    }
}

fn validate_operand(buffer: &DeviceBuf, bytes: usize, device: i32) -> Result<()> {
    if buffer.bytes() != bytes || buffer.device() != device || buffer.is_pinned() {
        return Err("Nonpaged C4 operand extent or CUDA device differs".into());
    }
    Ok(())
}

/// The same selected candidates in the C4 page arena and request-local gather.
pub struct ProC4Nonpaged8192Selection {
    physical: DeviceBuf,
    logical: DeviceBuf,
}

impl ProC4Nonpaged8192Selection {
    /// Compact I32 [8192, 1024] in physical cache row coordinates.
    pub fn physical_ids(&self) -> &DeviceBuf {
        &self.physical
    }

    /// Compact I32 [8192, 1024] in request-local compressed coordinates.
    /// For this zero-prefix single request these are C4 rows in the dense
    /// FlashMLA gather, before its SWA entries. Both matrices use -1 padding.
    pub fn logical_ids(&self) -> &DeviceBuf {
        &self.logical
    }
}

/// One B200 and host thread. The pinned DeepGEMM dispatcher must already be
/// initialized by the owning caller. This inactive API copies no logits.
pub struct ProC4Nonpaged8192 {
    owner: ProOperatorOwner,
    handle: NonNull<c_void>,
    run: Run,
    close: Close,
    error: ErrorFn,
    _library: Library,
}

impl ProC4Nonpaged8192 {
    pub const BF16_INDEX_WIDTH: usize = TOPK + BF16_SWA_WINDOW;
    pub const BF16_INDEX_BYTES: usize = Q * Self::BF16_INDEX_WIDTH * U32_BYTES;
    pub const BF16_LENGTH_BYTES: usize = Q * U32_BYTES;

    pub fn open(
        device: i32,
        reserve_bytes: u64,
        bridge: ProPackedArtifact<'_>,
        gather: ProPackedArtifact<'_>,
        gather_kernel: &str,
    ) -> Result<Self> {
        Self::open_with_shared(device, reserve_bytes, bridge, gather, gather_kernel, 0)
    }

    /// Use the dynamic shared extent recorded by the sealed Triton AOT build.
    pub fn open_with_shared(
        device: i32,
        reserve_bytes: u64,
        bridge: ProPackedArtifact<'_>,
        gather: ProPackedArtifact<'_>,
        gather_kernel: &str,
        shared_bytes: u32,
    ) -> Result<Self> {
        if shared_bytes > GATHER_MAX_SHARED {
            return Err("Nonpaged C4 dynamic shared extent exceeds the launch contract".into());
        }
        let owner = ProOperatorOwner::new(device, reserve_bytes)?;
        let library = Library::open(&verified_elf(bridge.path, bridge.sha256)?)?;
        use std::io::Read;
        super::pro_megamoe_abi::path_cstring(gather.path)?;
        let file = fs::File::open(gather.path)?;
        if !file.metadata()?.is_file() {
            return Err("Nonpaged C4 gather cubin requires a regular file".into());
        }
        let mut cubin = Vec::new();
        file.take((GATHER_MAX_BYTES + 1) as u64)
            .read_to_end(&mut cubin)?;
        let hash = ring::digest::digest(&ring::digest::SHA256, &cubin);
        let hex: String = hash
            .as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        if !(64..=GATHER_MAX_BYTES).contains(&cubin.len()) || hex != gather.sha256 {
            return Err("Nonpaged C4 gather cubin extent or SHA256 differs".into());
        }
        let kernel = CString::new(gather_kernel)?;
        let close: Close = unsafe { library.symbol(c"ds_pro_c4_np_close")? };
        let run: Run = unsafe { library.symbol(c"ds_pro_c4_np_run")? };
        let error: ErrorFn = unsafe { library.symbol(c"ds_pro_c4_np_last_error")? };
        let mut handle = null_mut();
        let status = unsafe {
            if shared_bytes == 0 {
                let open: Open = library.symbol(c"ds_pro_c4_np_open")?;
                open(&mut handle, device, cubin.as_ptr().cast(), cubin.len(), kernel.as_ptr(), 4)
            } else {
                let open: OpenWithShared = library.symbol(c"ds_pro_c4_np_open_with_shared")?;
                open(&mut handle, device, cubin.as_ptr().cast(), cubin.len(), kernel.as_ptr(), 4,
                     shared_bytes)
            }
        };
        checked(status, error, "open nonpaged C4")?;
        Ok(Self {
            owner,
            handle: NonNull::new(handle).ok_or("Missing nonpaged C4 plan")?,
            run,
            close,
            error,
            _library: library,
        })
    }

    /// The cache stores one FP8 plane then FP32 scales in each physical page.
    /// Output is [8192,1024] I32 physical token IDs with -1 for padding.
    pub fn select(
        &self,
        cache: &DeviceBuf,
        arena_pages: usize,
        page_table: &[u32],
        query_e4m3fn: &DeviceBuf,
        weights_f32: &DeviceBuf,
    ) -> Result<DeviceBuf> {
        let mut metadata = None;
        self.stage_metadata(&mut metadata, arena_pages, page_table)?;
        let (physical, _) = self.select_inner(
            cache,
            metadata.as_ref().expect("selector metadata was staged"),
            query_e4m3fn,
            weights_f32,
            None,
        )?;
        Ok(physical)
    }

    /// Check the exact dual TopK and device BF16 combine entry points before
    /// assigning a nonpaged bridge to a production packed layer.
    pub(super) fn require_full_prefill(&self) -> Result<()> {
        self.owner.check()?;
        let _: RunDual = unsafe { self._library.symbol(c"ds_pro_c4_np_run_dual")? };
        let _: CombineBf16 = unsafe { self._library.symbol(c"ds_pro_c4_np_combine_bf16_indices")? };
        Ok(())
    }

    /// Return physical cache IDs and logical gather IDs from the same upstream
    /// TopK launch. Resolve the dual symbol only when requested, so existing
    /// physical-only artifacts still open and execute through select().
    pub fn select_dual(
        &self,
        cache: &DeviceBuf,
        arena_pages: usize,
        page_table: &[u32],
        query_e4m3fn: &DeviceBuf,
        weights_f32: &DeviceBuf,
    ) -> Result<ProC4Nonpaged8192Selection> {
        let mut metadata = None;
        self.stage_metadata(&mut metadata, arena_pages, page_table)?;
        self.select_dual_staged(
            cache, arena_pages, metadata.as_ref().expect("selector metadata was staged"),
            query_e4m3fn, weights_f32,
        )
    }

    pub(super) fn stage_metadata(
        &self,
        metadata: &mut Option<ProC4Nonpaged8192Metadata>,
        arena_pages: usize,
        page_table: &[u32],
    ) -> Result<()> {
        self.owner.check()?;
        let row_table = request_row_table(page_table, arena_pages)?;
        if metadata.is_none() {
            *metadata = Some(ProC4Nonpaged8192Metadata::allocate(&self.owner, arena_pages)?);
        }
        let metadata = metadata.as_mut().expect("selector metadata was allocated");
        if metadata.arena_pages != arena_pages {
            return Err("Nonpaged C4 staged metadata has a different arena".into());
        }
        validate_operand(&metadata.request, REQUEST_PAGES * U32_BYTES, self.owner.device)?;
        metadata.stage(page_table, &row_table)
    }

    pub(super) fn select_dual_staged(
        &self,
        cache: &DeviceBuf,
        arena_pages: usize,
        metadata: &ProC4Nonpaged8192Metadata,
        query_e4m3fn: &DeviceBuf,
        weights_f32: &DeviceBuf,
    ) -> Result<ProC4Nonpaged8192Selection> {
        self.owner.check()?;
        if metadata.arena_pages != arena_pages {
            return Err("Nonpaged C4 selector and staged metadata arenas differ".into());
        }
        let run = unsafe { self._library.symbol(c"ds_pro_c4_np_run_dual")? };
        let (physical, logical) = self.select_inner(
            cache, metadata, query_e4m3fn, weights_f32, Some(run),
        )?;
        Ok(ProC4Nonpaged8192Selection {
            physical,
            logical: logical.ok_or("C4 nonpaged logical buffer is absent")?,
        })
    }

    /// Combines the device logical TopK and chronological SWA positions into
    /// caller-owned FlashMLA BF16 metadata. The flat KV gather must start with
    /// all 2048 chronological C4 rows and follow with SWA positions 0..8192.
    /// Physical gather IDs are used by KV dequantization, outside this combine.
    ///
    /// # Safety
    /// The plan, selection, and both output allocations must remain alive
    /// until the per-thread stream completes. Chain consumers on that same
    /// stream or synchronize before using the outputs on another stream.
    pub unsafe fn combine_bf16_indices(
        &self,
        selection: &ProC4Nonpaged8192Selection,
        chronological_swa: Range<usize>,
        compressed_rows: usize,
        indices: &mut DeviceBuf,
        lengths: &mut DeviceBuf,
    ) -> Result<()> {
        self.owner.check()?;
        validate_bf16_gather(chronological_swa, compressed_rows)?;
        let logical = selection.logical_ids();
        for (buffer, bytes) in [
            (logical, OUTPUT_IDS_BYTES),
            (&*indices, Self::BF16_INDEX_BYTES),
            (&*lengths, Self::BF16_LENGTH_BYTES),
        ] {
            validate_operand(buffer, bytes, self.owner.device)?;
        }
        let launch: CombineBf16 = unsafe {
            self._library
                .symbol(c"ds_pro_c4_np_combine_bf16_indices")?
        };
        let result = unsafe {
            launch(
                self.handle.as_ptr(),
                &Span::device(logical),
                &Span::device(indices),
                &Span::device(lengths),
                pt_stream(),
            )
        };
        checked(result, self.error, "C4 BF16 prefill index combine")
    }

    fn select_inner(
        &self,
        cache: &DeviceBuf,
        metadata: &ProC4Nonpaged8192Metadata,
        query_e4m3fn: &DeviceBuf,
        weights_f32: &DeviceBuf,
        dual: Option<RunDual>,
    ) -> Result<(DeviceBuf, Option<DeviceBuf>)> {
        self.owner.check()?;
        let arena_pages = metadata.arena_pages;
        for (buffer, bytes) in [
            (cache, arena_pages * PAGE_BYTES),
            (query_e4m3fn, Q * HEADS * DIM),
            (weights_f32, Q * HEADS * U32_BYTES),
        ] {
            validate_operand(buffer, bytes, self.owner.device)?;
        }
        let bytes = LOGITS_BYTES + K * (DIM + U32_BYTES)
            + if dual.is_some() {
                2 * OUTPUT_IDS_BYTES
            } else {
                OUTPUT_IDS_BYTES
            };
        self.owner.budget(bytes as u64)?;
        let keys = DeviceBuf::alloc(K * DIM)?;
        let scales = DeviceBuf::alloc(K * U32_BYTES)?;
        let physical = DeviceBuf::alloc(OUTPUT_IDS_BYTES)?;
        let logical = dual
            .map(|_| DeviceBuf::alloc(OUTPUT_IDS_BYTES))
            .transpose()?;
        let spans = [
            cache,
            query_e4m3fn,
            weights_f32,
            &metadata.length,
            &metadata.request,
            &metadata.table,
            &metadata.live,
            &metadata.ks,
            &metadata.ke,
            &keys,
            &scales,
            &physical,
        ]
        .map(Span::device);
        let status = unsafe {
            if let Some((run, output)) = dual.zip(logical.as_ref()) {
                run(
                    self.handle.as_ptr(),
                    arena_pages as u32,
                    &spans,
                    &Span::device(output),
                    pt_stream(),
                )
            } else {
                (self.run)(
                    self.handle.as_ptr(),
                    arena_pages as u32,
                    &spans,
                    pt_stream(),
                )
            }
        };
        checked(status, self.error, "nonpaged C4 gather, score and TopK")?;
        Ok((physical, logical))
    }
}

impl Drop for ProC4Nonpaged8192 {
    fn drop(&mut self) {
        if self.owner.check().is_err() {
            std::process::abort();
        }
        let status = unsafe { (self.close)(self.handle.as_ptr()) };
        if status != 0 {
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_prefill_query_keeps_exact_output_and_position_geometry() {
        let positions = query_positions(9472).unwrap();
        assert_eq!(positions.len(), 8192);
        assert!(positions.iter().enumerate().all(|(i, &p)| i as i64 == p));
        assert!(query_positions(8191).is_err());
        assert!(query_positions(16_385).is_err());
        assert_eq!(QUERY_BYTES, 64 << 20);
        assert_eq!(WEIGHT_BYTES, 2 << 20);
        assert_eq!(query_weight_extent(64).unwrap(), 1 << 20);
        assert_eq!(query_weight_extent(128).unwrap(), (8191 * 128 + 64) * 2);
        assert!(query_weight_extent(63).is_err());
        assert!(query_weight_extent(65_537).is_err());
    }

    #[test]
    fn bf16_index_adapter_requires_fresh_chronological_gather() {
        assert!(validate_bf16_gather(0..8192, 2048).is_ok());
        assert!(validate_bf16_gather(1..8193, 2048).is_err());
        assert!(validate_bf16_gather(0..8191, 2048).is_err());
        assert!(validate_bf16_gather(0..8192, 2047).is_err());
        assert_eq!(ProC4Nonpaged8192::BF16_INDEX_WIDTH, 1152);
        assert_eq!(ProC4Nonpaged8192::BF16_INDEX_BYTES, 36 << 20);
        assert_eq!(ProC4Nonpaged8192::BF16_LENGTH_BYTES, 32 << 10);
    }

    #[test]
    fn exact_nonpaged_causal_plan_never_scores_a_trivial_topk_row() {
        let pages: Vec<_> = (0..REQUEST_PAGES as u32)
            .map(|i| (i * 5 + 7) % 37)
            .collect();
        let (live, ke) = causal_lengths();
        let table = request_row_table(&pages, 37).unwrap();
        assert_eq!(live.len(), Q);
        assert_eq!(
            [live[0], live[2], live[3], live[4098], live[4099], live[8191]],
            [0, 0, 1, 1024, 1025, 2048]
        );
        assert_eq!(ke.iter().filter(|&&k| k > 0).count(), 4093);
        assert_eq!(ke[4098], 0);
        assert_eq!(ke[4099], 1025);
        assert_eq!(ke[8191], 2048);
        assert_eq!(LOGITS_BYTES, 64 << 20);
        assert_eq!(table.len(), Q * REQUEST_PAGES);
        assert!(table.chunks_exact(REQUEST_PAGES).all(|row| row == pages));
        let mut invalid = pages.clone();
        invalid[0] = 37;
        assert!(request_row_table(&invalid, 37).is_err());
        invalid[0] = invalid[1];
        assert!(request_row_table(&invalid, 37).is_err());
        assert!(request_row_table(&pages[1..], 37).is_err());
    }
}
