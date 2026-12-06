//! Borrowed bindings for the pinned legacy BF16 sparse prefill and V4 gather.

use super::{
    pro_flashmla_v4_bridge::{checked, verified_legacy, Library},
    pro_packed_attention::LONG_PREFILL_BLOCK_ROWS,
    ProPackedArtifact, Result,
};
use crate::{pro_flashmla_v4::PoolLayout, pro_schedule::WIDE_PACKED_BF16_PREFILL_ROWS};
use ig_kernels::DeviceBuf;
use std::{
    ffi::{c_char, c_int, c_void},
    marker::PhantomData,
    mem::size_of,
    os::fd::AsRawFd,
    path::Path,
    ptr::null_mut,
    rc::Rc,
};

pub(super) const MAX_PREFILL_QUERY_TILE: usize = 128;
pub(super) const FULL_PREFILL_QUERY_ROWS: usize = 8192;

fn prefill_query_range_supported(queries: &std::ops::Range<usize>) -> bool {
    (1..=MAX_PREFILL_QUERY_TILE).contains(&queries.len())
        || (queries.start == 0
            && matches!(queries.end, WIDE_PACKED_BF16_PREFILL_ROWS | FULL_PREFILL_QUERY_ROWS))
}

/// A whole-block launch of the long bridge (`block_rows`, see
/// [`FlashMlaV4PrefillBridge::block_rows`]): one launch over a block's query rows `0..rows`.
fn block_range_supported(queries: &std::ops::Range<usize>, block_rows: Option<usize>) -> bool {
    block_rows.is_some_and(|max| queries.start == 0 && (1..=max).contains(&queries.len()))
}
const HEADS: usize = 128;
const HEAD_DIM: usize = 512;
const SOFTMAX_SCALE: f64 = 0.04419417382415922;

#[repr(C)]
struct PrefillLayout {
    abi_version: u32,
    struct_bytes: u32,
    query_rows: u32,
    kv_rows: u32,
    query_heads: u32,
    kv_heads: u32,
    qk_dim: u32,
    index_width: u32,
    softmax_scale: f64,
}

#[repr(C)]
struct DequantLayout {
    abi_version: u32,
    struct_bytes: u32,
    rows: u32,
    page_tokens: u32,
    pages: u32,
    page_stride_bytes: u32,
}

#[repr(C)]
struct Span {
    ptr: *mut c_void,
    bytes: u64,
}

impl Span {
    fn absent() -> Self {
        Self {
            ptr: null_mut(),
            bytes: 0,
        }
    }

    fn input(buffer: &DeviceBuf, offset: usize, bytes: usize) -> Result<Self> {
        if bytes == 0
            || offset
                .checked_add(bytes)
                .is_none_or(|end| end > buffer.bytes())
        {
            return Err("Pro BF16 sparse prefill input span exceeds its allocation".into());
        }
        Ok(Self {
            ptr: buffer
                .ptr()
                .cast::<u8>()
                .wrapping_add(offset)
                .cast_mut()
                .cast(),
            bytes: bytes as u64,
        })
    }

    fn output(buffer: &mut DeviceBuf, offset: usize, bytes: usize) -> Result<Self> {
        if bytes == 0
            || offset
                .checked_add(bytes)
                .is_none_or(|end| end > buffer.bytes())
        {
            return Err("Pro BF16 sparse prefill output span exceeds its allocation".into());
        }
        Ok(Self {
            ptr: buffer.ptr_mut().cast::<u8>().wrapping_add(offset).cast(),
            bytes: bytes as u64,
        })
    }
}

#[repr(C)]
struct PrefillBuffers {
    query: Span,
    kv: Span,
    indices: Span,
    lengths: Span,
    sink: Span,
    output: Span,
    max_logits: Span,
    lse: Span,
}

#[repr(C)]
struct DequantBuffers {
    packed: Span,
    ids: Span,
    output: Span,
    status: Span,
}

type Open = unsafe extern "C" fn(c_int, *mut c_char, usize) -> c_int;
type Prefill = unsafe extern "C" fn(
    *const PrefillLayout,
    *const PrefillBuffers,
    c_int,
    *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
type PrefillBorrowed = unsafe extern "C" fn(
    *const PrefillLayout,
    *const PrefillBuffers,
    c_int,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
type PrefillRelease = unsafe extern "C" fn(*mut c_void);
type BlockRows = unsafe extern "C" fn(*mut u32) -> c_int;

/// R3 9.25: `DsProFlashMlaV4MegaInputs`.
#[repr(C)]
struct MegaInputs {
    abi_version: u32,
    struct_bytes: u32,
    positions: Span,
    cos_sin: Span,
    cos_sin_rows: u32,
    groups: u32,
    rms_norm_eps: f32,
    reserved: u32,
}
type MegaPrefill = unsafe extern "C" fn(
    *const PrefillLayout,
    *const PrefillBuffers,
    *const MegaInputs,
    c_int,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;

/// R3 9.25: the fused attention's own FP8 output `[8192, 16, 4096]` and packed per-32
/// scales `[16][32][8192]`, retained by the bridge until drop.
pub(super) struct BorrowedMegaOutput {
    pub(super) fp8: DeviceBuf,
    pub(super) sf: DeviceBuf,
    retained: *mut c_void,
    release: PrefillRelease,
}

impl Drop for BorrowedMegaOutput {
    fn drop(&mut self) {
        unsafe { (self.release)(self.retained) };
    }
}

/// R3 9.25: the fused attention's resident extra inputs.
pub(in crate::real) struct MegaPrefillInputs<'a> {
    pub(in crate::real) positions: &'a DeviceBuf,
    pub(in crate::real) cos_sin: &'a DeviceBuf,
    pub(in crate::real) cos_sin_rows: usize,
    pub(in crate::real) rms_norm_eps: f32,
}

/// R2 E: the operator's own sparse prefill output, retained by the bridge
/// until drop. `view` aliases it; later work on the same stream may reuse
/// the bytes once this is dropped.
pub(super) struct BorrowedPrefillOutput {
    pub(super) view: DeviceBuf,
    retained: *mut c_void,
    release: PrefillRelease,
}

impl Drop for BorrowedPrefillOutput {
    fn drop(&mut self) {
        unsafe { (self.release)(self.retained) };
    }
}

type Dequant = unsafe extern "C" fn(
    *const DequantLayout,
    *const DequantBuffers,
    c_int,
    *mut c_void,
    *mut c_char,
    usize,
) -> c_int;

pub(super) struct FlashMlaV4PrefillBridge {
    prefill: Prefill,
    borrowed: Option<(PrefillBorrowed, PrefillRelease)>,
    /// The query rows one launch may cover when the long bridge takes whole varlen blocks
    /// (`ds_pro_flashmla_v4_long_prefill_block_rows`); `None` keeps the 128-row tiles.
    block_rows: Option<usize>,
    /// With `block_rows`: the long bridge's launch without the operator's statistics, copying
    /// or returning its own output (`ds_pro_flashmla_v4_long_sparse_prefill`).
    long_block: Option<(PrefillBorrowed, PrefillRelease)>,
    mega: Option<(MegaPrefill, PrefillRelease)>,
    dequant: Dequant,
    _library: Library,
    _thread: PhantomData<Rc<()>>,
}

impl FlashMlaV4PrefillBridge {
    // Use the same DSO as decode, so both symbols share the sealed loader
    // registration and never attempt a duplicate Torch dispatcher load.
    // `whole_blocks` (the long workspace with `IG_PRO_LONG_ATTN_S2` on (the default)): the bridge must be the long
    // one that takes a whole varlen block in one launch.
    pub(super) fn load(artifact: ProPackedArtifact<'_>, legacy: &Path, whole_blocks: bool) -> Result<Self> {
        artifact.verify()?;
        if !legacy.is_absolute() {
            return Err("FlashMLA sparse prefill requires an absolute legacy ELF path".into());
        }
        let sealed = verified_legacy(legacy)?;
        let library = Library::open(artifact.path)?;
        let open = library.symbol(c"ds_pro_flashmla_v4_prefill_open")?;
        let prefill = library.symbol(c"ds_pro_flashmla_v4_sparse_prefill")?;
        let dequant = library.symbol(c"ds_pro_flashmla_v4_dequant")?;
        let open = unsafe { std::mem::transmute::<*mut c_void, Open>(open.as_ptr()) };
        let prefill = unsafe { std::mem::transmute::<*mut c_void, Prefill>(prefill.as_ptr()) };
        let dequant = unsafe { std::mem::transmute::<*mut c_void, Dequant>(dequant.as_ptr()) };
        // R2 E: the borrowed-output entry exists only in staged bridges.
        let borrowed = (std::env::var("IG_PRO_PREFILL_BORROWED_OUTPUT").as_deref() == Ok("1"))
            .then(|| -> Result<_> {
                let launch = library.symbol(c"ds_pro_flashmla_v4_sparse_prefill_borrowed")
                    .map_err(|_| "IG_PRO_PREFILL_BORROWED_OUTPUT needs the borrowed-output bridge")?;
                let release = library.symbol(c"ds_pro_flashmla_v4_sparse_prefill_release")?;
                Ok(unsafe {(
                    std::mem::transmute::<*mut c_void, PrefillBorrowed>(launch.as_ptr()),
                    std::mem::transmute::<*mut c_void, PrefillRelease>(release.as_ptr()),
                )})
            })
            .transpose()?;
        let block_rows = whole_blocks
            .then(|| -> Result<usize> {
                let symbol = library.symbol(c"ds_pro_flashmla_v4_long_prefill_block_rows")
                    .map_err(|_| "the long whole-block sparse prefill (IG_PRO_LONG_ATTN_S2, on unless 0) needs the long FlashMLA bridge with it")?;
                let block_rows = unsafe { std::mem::transmute::<*mut c_void, BlockRows>(symbol.as_ptr()) };
                let mut rows = 0u32;
                if unsafe { block_rows(&mut rows) } != 0 || rows as usize != LONG_PREFILL_BLOCK_ROWS {
                    return Err(format!(
                        "Long FlashMLA bridge block rows {rows} differ from {LONG_PREFILL_BLOCK_ROWS}"
                    ).into());
                }
                Ok(LONG_PREFILL_BLOCK_ROWS)
            })
            .transpose()?;
        let long_block = whole_blocks
            .then(|| -> Result<_> {
                let launch = library.symbol(c"ds_pro_flashmla_v4_long_sparse_prefill")
                    .map_err(|_| "the long whole-block sparse prefill (IG_PRO_LONG_ATTN_S2, on unless 0) needs the long FlashMLA bridge's launch without statistics")?;
                let release = library.symbol(c"ds_pro_flashmla_v4_sparse_prefill_release")?;
                Ok(unsafe {(
                    std::mem::transmute::<*mut c_void, PrefillBorrowed>(launch.as_ptr()),
                    std::mem::transmute::<*mut c_void, PrefillRelease>(release.as_ptr()),
                )})
            })
            .transpose()?;
        let mut error = [0; 512];
        checked(
            unsafe { open(sealed.as_raw_fd(), error.as_mut_ptr(), error.len()) },
            &error,
        )?;
        // R3 9.25: only staged bridges export the fused entry; the legacy library must
        // register the exact operator schema (checked by the bridge at open).
        let mega = crate::real::pro_r3_mega::enabled()
            .then(|| -> Result<_> {
                let available = library.symbol(c"ds_pro_flashmla_v4_mega_available")
                    .map_err(|_| "IG_PRO_R3_MEGA_ATTN needs the mega FlashMLA bridge")?;
                let available = unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(available.as_ptr()) };
                if unsafe { available() } != 1 {
                    return Err("The verified FlashMLA legacy library lacks the fused mega prefill operator".into());
                }
                let launch = library.symbol(c"ds_pro_flashmla_v4_mega_prefill_borrowed")?;
                let release = library.symbol(c"ds_pro_flashmla_v4_mega_prefill_release")?;
                Ok(unsafe {(
                    std::mem::transmute::<*mut c_void, MegaPrefill>(launch.as_ptr()),
                    std::mem::transmute::<*mut c_void, PrefillRelease>(release.as_ptr()),
                )})
            })
            .transpose()?;
        Ok(Self {
            prefill,
            borrowed,
            block_rows,
            long_block,
            mega,
            dequant,
            _library: library,
            _thread: PhantomData,
        })
    }

    /// Safety: all spans are live on this owner's stream, and the ID prefix
    /// is an in-range page-book list in the indicated pool.
    pub(super) unsafe fn gather(
        &self,
        pool: PoolLayout,
        packed: &DeviceBuf,
        ids: &DeviceBuf,
        count: usize,
        output: &mut DeviceBuf,
        output_start: usize,
        status: &mut DeviceBuf,
        device: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        let layout = DequantLayout {
            abi_version: 1,
            struct_bytes: size_of::<DequantLayout>() as u32,
            rows: u32::try_from(count)?,
            page_tokens: pool.page_tokens,
            pages: pool.pages,
            page_stride_bytes: pool.page_stride_bytes,
        };
        let buffers = DequantBuffers {
            packed: Span::input(packed, 0, pool.allocation_bytes())?,
            ids: Span::input(ids, 0, count * 4)?,
            output: Span::output(output, output_start * HEAD_DIM * 2, count * HEAD_DIM * 2)?,
            status: Span::output(status, 0, 4)?,
        };
        let mut error = [0; 512];
        let code = unsafe {
            (self.dequant)(
                &layout,
                &buffers,
                device,
                stream,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        checked(code, &error)
    }

    pub(super) fn has_borrowed_output(&self) -> bool {
        self.borrowed.is_some()
    }

    /// Long geometry with `IG_PRO_LONG_ATTN_S2` on (the default): the query rows one launch may cover, so a
    /// varlen block of up to this many rows takes one launch instead of 128-row tiles.
    pub(super) fn block_rows(&self) -> Option<usize> {
        self.block_rows
    }

    /// As [`Self::launch`] for the whole query range, returning the
    /// operator's own output instead of copying it into `output` (which is
    /// still validated as the declared extent).
    ///
    /// # Safety
    /// As `launch`; consume the view on this stream before dropping it.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn launch_borrowed(
        &self, query: &DeviceBuf, kv: &DeviceBuf, indices: &DeviceBuf, lengths: &DeviceBuf,
        sink: &DeviceBuf, output: &mut DeviceBuf, rows: usize, kv_rows: usize, width: usize,
        device: i32, stream: *mut c_void,
    ) -> Result<BorrowedPrefillOutput> {
        let (launch, release) = self.borrowed.ok_or("Pro borrowed sparse prefill is not loaded")?;
        if !prefill_query_range_supported(&(0..rows)) && !block_range_supported(&(0..rows), self.block_rows) {
            return Err("Pro BF16 sparse prefill query tile exceeds its CUDA extent".into());
        }
        let layout = PrefillLayout {
            abi_version: 1,
            struct_bytes: size_of::<PrefillLayout>() as u32,
            query_rows: u32::try_from(rows)?,
            kv_rows: u32::try_from(kv_rows)?,
            query_heads: HEADS as u32,
            kv_heads: 1,
            qk_dim: HEAD_DIM as u32,
            index_width: u32::try_from(width)?,
            softmax_scale: SOFTMAX_SCALE,
        };
        let q_bytes = rows * HEADS * HEAD_DIM * 2;
        let buffers = PrefillBuffers {
            query: Span::input(query, 0, q_bytes)?,
            kv: Span::input(kv, 0, kv_rows * HEAD_DIM * 2)?,
            indices: Span::input(indices, 0, rows * width * 4)?,
            lengths: Span::input(lengths, 0, rows * 4)?,
            sink: Span::input(sink, 0, HEADS * 4)?,
            output: Span::output(output, 0, q_bytes)?,
            max_logits: Span::absent(),
            lse: Span::absent(),
        };
        let mut error = [0; 512];
        let (mut pointer, mut retained) = (std::ptr::null_mut(), std::ptr::null_mut());
        let code = unsafe {
            launch(&layout, &buffers, device, stream, &mut pointer, &mut retained, error.as_mut_ptr(), error.len())
        };
        checked(code, &error)?;
        if pointer.is_null() || retained.is_null() {
            return Err("Pro borrowed sparse prefill returned no output".into());
        }
        Ok(BorrowedPrefillOutput { view: DeviceBuf::from_dev_ptr(pointer, q_bytes), retained, release })
    }

    /// Long geometry with `IG_PRO_LONG_ATTN_S2` on (the default): one launch over a whole block's query rows
    /// `0..rows` (at most [`Self::block_rows`]) without the operator's statistics, which nothing
    /// reads. `borrow`: return the operator's own output instead of copying it into `output`
    /// (still validated as the declared extent); otherwise the bridge copies and returns `None`.
    ///
    /// # Safety
    /// As [`Self::launch`]; consume a returned view on this stream before dropping it.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn launch_block(
        &self, query: &DeviceBuf, kv: &DeviceBuf, indices: &DeviceBuf, lengths: &DeviceBuf,
        sink: &DeviceBuf, output: &mut DeviceBuf, rows: usize, kv_rows: usize, width: usize,
        borrow: bool, device: i32, stream: *mut c_void,
    ) -> Result<Option<BorrowedPrefillOutput>> {
        let (launch, release) = self.long_block.ok_or("Pro long whole-block sparse prefill is not loaded")?;
        if !block_range_supported(&(0..rows), self.block_rows) {
            return Err("Pro long whole-block sparse prefill rows exceed the block".into());
        }
        let layout = PrefillLayout {
            abi_version: 1,
            struct_bytes: size_of::<PrefillLayout>() as u32,
            query_rows: u32::try_from(rows)?,
            kv_rows: u32::try_from(kv_rows)?,
            query_heads: HEADS as u32,
            kv_heads: 1,
            qk_dim: HEAD_DIM as u32,
            index_width: u32::try_from(width)?,
            softmax_scale: SOFTMAX_SCALE,
        };
        let q_bytes = rows * HEADS * HEAD_DIM * 2;
        let buffers = PrefillBuffers {
            query: Span::input(query, 0, q_bytes)?,
            kv: Span::input(kv, 0, kv_rows * HEAD_DIM * 2)?,
            indices: Span::input(indices, 0, rows * width * 4)?,
            lengths: Span::input(lengths, 0, rows * 4)?,
            sink: Span::input(sink, 0, HEADS * 4)?,
            output: Span::output(output, 0, q_bytes)?,
            max_logits: Span::absent(),
            lse: Span::absent(),
        };
        let mut error = [0; 512];
        let (mut pointer, mut retained) = (null_mut(), null_mut());
        let (pointer_slot, retained_slot): (*mut *mut c_void, *mut *mut c_void) =
            if borrow { (&mut pointer, &mut retained) } else { (null_mut(), null_mut()) };
        let code = unsafe {
            launch(&layout, &buffers, device, stream, pointer_slot, retained_slot, error.as_mut_ptr(), error.len())
        };
        checked(code, &error)?;
        if !borrow {
            return Ok(None);
        }
        if pointer.is_null() || retained.is_null() {
            return Err("Pro long whole-block sparse prefill returned no output".into());
        }
        Ok(Some(BorrowedPrefillOutput { view: DeviceBuf::from_dev_ptr(pointer, q_bytes), retained, release }))
    }

    pub(super) fn has_mega(&self) -> bool {
        self.mega.is_some()
    }

    /// R3 9.25: the fused Q norm + RoPE + attention + inverse RoPE + FP8 cast over all 8192
    /// rows. `query` holds the permuted raw Q (WQ_B in the mega layout); `unused` is a
    /// distinct 1 GB span the bridge validates as the declared BF16 output extent.
    ///
    /// # Safety
    /// As `launch_borrowed`; consume both views on this stream before dropping them.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn launch_mega(
        &self, query: &DeviceBuf, kv: &DeviceBuf, indices: &DeviceBuf, lengths: &DeviceBuf,
        sink: &DeviceBuf, unused: &mut DeviceBuf, kv_rows: usize, width: usize,
        inputs: &MegaPrefillInputs<'_>, device: i32, stream: *mut c_void,
    ) -> Result<BorrowedMegaOutput> {
        let (launch, release) = self.mega.ok_or("Pro FlashMLA mega prefill is not loaded")?;
        let rows = FULL_PREFILL_QUERY_ROWS;
        let layout = PrefillLayout {
            abi_version: 1,
            struct_bytes: size_of::<PrefillLayout>() as u32,
            query_rows: rows as u32,
            kv_rows: u32::try_from(kv_rows)?,
            query_heads: HEADS as u32,
            kv_heads: 1,
            qk_dim: HEAD_DIM as u32,
            index_width: u32::try_from(width)?,
            softmax_scale: SOFTMAX_SCALE,
        };
        let q_bytes = rows * HEADS * HEAD_DIM * 2;
        let buffers = PrefillBuffers {
            query: Span::input(query, 0, q_bytes)?,
            kv: Span::input(kv, 0, kv_rows * HEAD_DIM * 2)?,
            indices: Span::input(indices, 0, rows * width * 4)?,
            lengths: Span::input(lengths, 0, rows * 4)?,
            sink: Span::input(sink, 0, HEADS * 4)?,
            output: Span::output(unused, 0, q_bytes)?,
            max_logits: Span::absent(),
            lse: Span::absent(),
        };
        let mega = MegaInputs {
            abi_version: 1,
            struct_bytes: size_of::<MegaInputs>() as u32,
            positions: Span::input(inputs.positions, 0, rows * 4)?,
            cos_sin: Span::input(inputs.cos_sin, 0, inputs.cos_sin_rows * 64 * 4)?,
            cos_sin_rows: u32::try_from(inputs.cos_sin_rows)?,
            groups: 16,
            rms_norm_eps: inputs.rms_norm_eps,
            reserved: 0,
        };
        let mut error = [0; 512];
        let (mut fp8, mut sf, mut retained) = (null_mut(), null_mut(), null_mut());
        let code = unsafe {
            launch(&layout, &buffers, &mega, device, stream, &mut fp8, &mut sf, &mut retained,
                   error.as_mut_ptr(), error.len())
        };
        checked(code, &error)?;
        if fp8.is_null() || sf.is_null() || retained.is_null() {
            return Err("Pro FlashMLA mega prefill returned no output".into());
        }
        Ok(BorrowedMegaOutput {
            fp8: DeviceBuf::from_dev_ptr(fp8, crate::real::pro_r3_mega::OUT_FP8_BYTES),
            sf: DeviceBuf::from_dev_ptr(sf, crate::real::pro_r3_mega::OUT_SF_BYTES),
            retained,
            release,
        })
    }

    /// Safety: live device prefixes must have the declared packed BF16
    /// geometry and the rebased indices/lengths must come from this step.
    pub(super) unsafe fn launch(
        &self,
        query: &DeviceBuf,
        kv: &DeviceBuf,
        indices: &DeviceBuf,
        lengths: &DeviceBuf,
        sink: &DeviceBuf,
        output: &mut DeviceBuf,
        queries: std::ops::Range<usize>,
        kv_rows: usize,
        width: usize,
        device: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        let query_rows = queries.len();
        if !prefill_query_range_supported(&queries) && !block_range_supported(&queries, self.block_rows) {
            return Err("Pro BF16 sparse prefill query tile exceeds its CUDA extent".into());
        }
        let layout = PrefillLayout {
            abi_version: 1,
            struct_bytes: size_of::<PrefillLayout>() as u32,
            query_rows: u32::try_from(query_rows)?,
            kv_rows: u32::try_from(kv_rows)?,
            query_heads: HEADS as u32,
            kv_heads: 1,
            qk_dim: HEAD_DIM as u32,
            index_width: u32::try_from(width)?,
            softmax_scale: SOFTMAX_SCALE,
        };
        let q_row_bytes = HEADS * HEAD_DIM * 2;
        let q_bytes = query_rows * q_row_bytes;
        let q_offset = queries.start.checked_mul(q_row_bytes)
            .ok_or("Pro BF16 sparse prefill query byte offset overflow")?;
        let buffers = PrefillBuffers {
            query: Span::input(query, q_offset, q_bytes)?,
            kv: Span::input(kv, 0, kv_rows * HEAD_DIM * 2)?,
            indices: Span::input(indices, queries.start * width * 4, query_rows * width * 4)?,
            lengths: Span::input(lengths, queries.start * 4, query_rows * 4)?,
            sink: Span::input(sink, 0, HEADS * 4)?,
            output: Span::output(output, q_offset, q_bytes)?,
            max_logits: Span::absent(),
            lse: Span::absent(),
        };
        let mut error = [0; 512];
        let code = unsafe {
            (self.prefill)(
                &layout,
                &buffers,
                device,
                stream,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        checked(code, &error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn full_prefill_requires_the_exact_complete_query_extent() {
        assert!(prefill_query_range_supported(&(0..8192)));
        assert!(prefill_query_range_supported(&(0..1024)));
        assert!(prefill_query_range_supported(&(8192..8320)));
        for rejected in [0..0, 0..129, 0..8191, 0..8193, 1..8193, 1..1025] {
            assert!(!prefill_query_range_supported(&rejected));
        }
    }

    /// Only a bridge that takes whole blocks admits a launch of any 1..=8192 rows from row 0 (the
    /// long prefill blocks' 4096 / 8192 buckets and every row count below them); without it
    /// (every short bridge, the long one with the switch off) nothing changes.
    #[test]
    fn whole_block_launches_need_the_long_block_rows() {
        let block = Some(LONG_PREFILL_BLOCK_ROWS);
        for rows in [1, 127, 129, 300, 1000, 1024, 1500, 2047, 2048, 2049, 4096, 5000, 8191, 8192] {
            assert!(block_range_supported(&(0..rows), block));
            assert!(!block_range_supported(&(0..rows), None));
        }
        for rejected in [0..0, 0..8193, 1..129, 128..256, 2048..4096, 1..8192] {
            assert!(!block_range_supported(&rejected, block));
        }
        assert!(!prefill_query_range_supported(&(0..1500)) && !prefill_query_range_supported(&(0..2048)));
        assert!(!prefill_query_range_supported(&(0..4096)));
    }

    #[test]
    fn pinned_c_layout_matches_resident_subspan_binding() {
        assert_eq!(size_of::<PrefillLayout>(), 40);
        assert_eq!(offset_of!(PrefillLayout, softmax_scale), 32);
        assert_eq!(size_of::<PrefillBuffers>(), 128);
        assert_eq!(offset_of!(PrefillBuffers, output), 80);
        assert_eq!(size_of::<DequantLayout>(), 24);
        assert_eq!(size_of::<DequantBuffers>(), 64);
        assert_eq!(offset_of!(DequantBuffers, status), 48);
    }
}
