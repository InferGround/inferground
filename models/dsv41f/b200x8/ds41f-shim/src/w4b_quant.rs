//! w4b_quant - safe Rust wrappers for the "quant" operator group.
//!
//! One file per porting task: the FFI declarations and the wrappers live here, so
//! groups never edit the same source.
//!
//! Upstream modules: `norm.py`, `outlier_detection.py` and `compress.py` under
//! `deepinfer/model_executor/layers/tilelang_ops/cuda`. The contract is
//! `csrc/d41f_abi_w4b_quant.h`.
//!
//! `quant.py` has no factory and no kernel, only the `T.macro` helper
//! `ue8m0_exp_scale`; it is inlined in the C++ reference of `d41f_norm` and gets
//! no entry (as with `store_kv_cache.py::_amax_to_ue8m0_scales`).
//!
//! The wrappers check that a slice is long enough for the geometry it describes
//! and that a dtype agrees with the flags; every structural gate (layout, stride,
//! range, factory scalar) lives in the C++ entry and runs before the first write,
//! so a rejected call changes nothing.

#![allow(dead_code)]

use core::ffi::c_void;

use ds41f_sys::abi::{dtype, Tensor};

mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        pub fn d41f_norm(
            x: *const Tensor,
            y: *mut Tensor,
            w: *const Tensor,
            residual: *const Tensor,
            residual_out: *mut Tensor,
            sf: *mut Tensor,
            shared_sf: *mut Tensor,
            y_origin: *mut Tensor,
            args: *const super::NormArgsAbi,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_norm_ref(
            x: *const Tensor,
            y: *mut Tensor,
            w: *const Tensor,
            residual: *const Tensor,
            residual_out: *mut Tensor,
            sf: *mut Tensor,
            shared_sf: *mut Tensor,
            y_origin: *mut Tensor,
            args: *const super::NormArgsAbi,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_detect_outlier_and_abort(
            data: *const Tensor,
            id: i64,
            max_abs: f32,
            report: *mut super::OutlierReport,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_detect_outlier_and_abort_ref(
            data: *const Tensor,
            id: i64,
            max_abs: f32,
            report: *mut super::OutlierReport,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_compress_and_update_state_prefill(
            score: *const Tensor,
            latent: *const Tensor,
            state_cache: *mut Tensor,
            state_block_idx: *const Tensor,
            compressed_batch_mapping: *const Tensor,
            cu_seqlens_q: *const Tensor,
            cu_seqlens_k: *const Tensor,
            cu_compressed_seqlens_q: *const Tensor,
            mirror_cp_reverse_index: *const Tensor,
            kv_compressed: *mut Tensor,
            compress_ratio: i32,
            has_index: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_compress_and_update_state_prefill_native(
            score: *const Tensor,
            latent: *const Tensor,
            state_cache: *mut Tensor,
            state_block_idx: *const Tensor,
            compressed_batch_mapping: *const Tensor,
            cu_seqlens_q: *const Tensor,
            cu_seqlens_k: *const Tensor,
            cu_compressed_seqlens_q: *const Tensor,
            mirror_cp_reverse_index: *const Tensor,
            kv_compressed: *mut Tensor,
            compress_ratio: i32,
            has_index: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_compress_and_update_state_prefill_ref(
            score: *const Tensor,
            latent: *const Tensor,
            state_cache: *mut Tensor,
            state_block_idx: *const Tensor,
            compressed_batch_mapping: *const Tensor,
            cu_seqlens_q: *const Tensor,
            cu_seqlens_k: *const Tensor,
            cu_compressed_seqlens_q: *const Tensor,
            mirror_cp_reverse_index: *const Tensor,
            kv_compressed: *mut Tensor,
            compress_ratio: i32,
            has_index: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_compress_and_update_state_decode(
            score: *const Tensor,
            latent: *const Tensor,
            state_cache: *mut Tensor,
            state_block_idx: *const Tensor,
            context_lens: *const Tensor,
            kv_compressed: *mut Tensor,
            compress_ratio: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_compress_and_update_state_decode_ref(
            score: *const Tensor,
            latent: *const Tensor,
            state_cache: *mut Tensor,
            state_block_idx: *const Tensor,
            context_lens: *const Tensor,
            kv_compressed: *mut Tensor,
            compress_ratio: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_norm_variant(
            d: i32,
            flags: u32,
            xdim: i32,
            num_per_channels: i32,
            shared_sf_block_m: i32,
            eps: f32,
            out_scale: f32,
        ) -> i32;
        pub fn d41f_norm_required_tensors(flags: u32) -> u32;
        pub fn d41f_norm_check_presence(
            flags: u32,
            residual: *const core::ffi::c_void,
            residual_out: *const core::ffi::c_void,
            sf: *const core::ffi::c_void,
            y_origin: *const core::ffi::c_void,
        ) -> i32;
        pub fn d41f_norm_variant_dim(variant: i32) -> i32;
        pub fn d41f_norm_variant_name(variant: i32) -> *const core::ffi::c_char;
        pub fn d41f_norm_variant_is_fp8(variant: i32) -> i32;
        pub fn d41f_compress_num_threads(
            elements: i64,
            elements_per_thread: i64,
            max_threads: i64,
            threads: *mut i32,
        ) -> i32;
        pub fn d41f_compress_compute_dim_block(
            compress_ratio: i32,
            dim: i32,
            elements_per_thread: i32,
            max_threads: i32,
            out: *mut super::CompressDimBlock,
        ) -> i32;
    }

    /// The dispatching entry: the compiled TileLang launcher in a CUDA build, the
    /// host oracle everywhere else (the weak definition in w4b_quant_ops.cpp).
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_norm as entry_norm;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_norm_ref as entry_norm;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_detect_outlier_and_abort as entry_detect_outlier_and_abort;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_detect_outlier_and_abort_ref as entry_detect_outlier_and_abort;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_compress_and_update_state_prefill as entry_compress_prefill;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_compress_and_update_state_prefill_ref as entry_compress_prefill;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_compress_and_update_state_decode as entry_compress_decode;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_compress_and_update_state_decode_ref as entry_compress_decode;
}

/// `d41f_norm_args::flags` bits.
pub mod norm_flags {
    pub const HAS_RESIDUAL: u32 = 1;
    pub const DO_FP8_CAST: u32 = 2;
    pub const TMA_ALIGNED_SF: u32 = 4;
    pub const ROUND_SF: u32 = 8;
    pub const PACKED_UE8M0: u32 = 16;
    pub const RETURN_ORIGIN: u32 = 32;
}

/// The factory scalars of `norm.py::norm_tl` as runtime values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormArgs {
    pub flags: u32,
    /// 2 or 3; with 2 only batch 0 is processed (the kernel's `bb = 0`).
    pub xdim: i32,
    /// Group size of the fp8 scale factors; 1 when the cast is off.
    pub num_per_channels: i32,
    /// Mega-MoE shared scale-factor block; 0 disables the shared output.
    pub shared_sf_block_m: i32,
    /// Reduction accumulator dtype code; only f32 (0) is accepted.
    pub reduce_dtype: i32,
    pub eps: f32,
    pub out_scale: f32,
}

impl Default for NormArgs {
    fn default() -> Self {
        Self {
            flags: 0,
            xdim: 3,
            num_per_channels: 1,
            shared_sf_block_m: 0,
            reduce_dtype: dtype::F32,
            eps: 1e-6,
            out_scale: 1.0,
        }
    }
}

/// Same layout as `d41f_norm_args`; `reduce_dtype` is carried so a caller can
/// exercise the rejection path.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NormArgsAbi {
    pub flags: u32,
    pub xdim: i32,
    pub num_per_channels: i32,
    pub shared_sf_block_m: i32,
    pub reduce_dtype: i32,
    pub eps: f32,
    pub out_scale: f32,
}

impl From<&NormArgs> for NormArgsAbi {
    fn from(args: &NormArgs) -> Self {
        Self {
            flags: args.flags,
            xdim: args.xdim,
            num_per_channels: args.num_per_channels,
            shared_sf_block_m: args.shared_sf_block_m,
            reduce_dtype: args.reduce_dtype,
            eps: args.eps,
            out_scale: args.out_scale,
        }
    }
}

/// Report written by `d41f_detect_outlier_and_abort` (same layout).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutlierReport {
    pub offset: i64,
    pub value: f32,
    pub found: i32,
    pub reserved: i32,
}

impl Default for OutlierReport {
    fn default() -> Self {
        Self {
            offset: -1,
            value: 0.0,
            found: 0,
            reserved: 0,
        }
    }
}

/// `compress.py::_compute_dim_block` result (same layout).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompressDimBlock {
    pub dim_block: i32,
    pub num_dim_blocks: i32,
    pub threads: i32,
    pub reserved: i32,
}

/// A borrowed buffer of one element type. `U8` doubles as the fp8_e4m3 view,
/// matching the dtype code the ABI expects for a cast source or destination.
pub enum Slice<'a> {
    Bf16(&'a [u16]),
    F32(&'a [f32]),
    U8(&'a [u8]),
}

impl Slice<'_> {
    fn len(&self) -> usize {
        match self {
            Slice::Bf16(words) => words.len(),
            Slice::F32(words) => words.len(),
            Slice::U8(bytes) => bytes.len(),
        }
    }

    fn dtype(&self) -> i32 {
        match self {
            Slice::Bf16(_) => dtype::BF16,
            Slice::F32(_) => dtype::F32,
            Slice::U8(_) => dtype::FP8_E4M3,
        }
    }

    fn ptr(&self) -> *mut c_void {
        match self {
            Slice::Bf16(words) => words.as_ptr().cast_mut().cast(),
            Slice::F32(words) => words.as_ptr().cast_mut().cast(),
            Slice::U8(bytes) => bytes.as_ptr().cast_mut().cast(),
        }
    }
}

/// A writable borrowed buffer (see `Slice`).
pub enum SliceMut<'a> {
    Bf16(&'a mut [u16]),
    F32(&'a mut [f32]),
    U8(&'a mut [u8]),
}

impl SliceMut<'_> {
    fn len(&self) -> usize {
        match self {
            SliceMut::Bf16(words) => words.len(),
            SliceMut::F32(words) => words.len(),
            SliceMut::U8(bytes) => bytes.len(),
        }
    }

    fn dtype(&self) -> i32 {
        match self {
            SliceMut::Bf16(_) => dtype::BF16,
            SliceMut::F32(_) => dtype::F32,
            SliceMut::U8(_) => dtype::FP8_E4M3,
        }
    }

    fn ptr(&self) -> *mut c_void {
        match self {
            SliceMut::Bf16(words) => words.as_ptr().cast_mut().cast(),
            SliceMut::F32(words) => words.as_ptr().cast_mut().cast(),
            SliceMut::U8(bytes) => bytes.as_ptr().cast_mut().cast(),
        }
    }
}

/// Geometry of a 3-D tensor whose innermost axis is dense
/// (`T.StridedTensor((dim0, dim1, dim2), (stride0, stride1, 1))`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout3 {
    pub dim0: usize,
    pub dim1: usize,
    pub dim2: usize,
    pub stride0: usize,
    pub stride1: usize,
}

impl Layout3 {
    pub fn dense(dim0: usize, dim1: usize, dim2: usize) -> Self {
        Self {
            dim0,
            dim1,
            dim2,
            stride0: dim1 * dim2,
            stride1: dim2,
        }
    }

    pub fn padded(dim0: usize, dim1: usize, dim2: usize, stride0: usize, stride1: usize) -> Self {
        Self {
            dim0,
            dim1,
            dim2,
            stride0,
            stride1,
        }
    }

    /// Elements a caller must provide, pads included.
    pub fn min_len(&self) -> usize {
        if self.dim0 == 0 || self.dim1 == 0 || self.dim2 == 0 {
            return 0;
        }
        (self.dim0 - 1) * self.stride0 + (self.dim1 - 1) * self.stride1 + self.dim2
    }

    fn to_tensor(self, data: *mut c_void, dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [self.dim0 as i64, self.dim1 as i64, self.dim2 as i64, 0],
            stride: [self.stride0 as i64, self.stride1 as i64, 1, 0],
            ndim: 3,
            dtype,
        }
    }
}

/// The four scale-factor layouts `d41f_norm` accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SfLayout {
    /// fp32 words, row-major, frozen dense: stride (rows*groups, groups, 1).
    RowMajorF32,
    /// ue8m0 bytes, row-major, innermost dense.
    RowMajorPacked,
    /// fp32 words, column-major with `align(rows,4)` columns.
    ColMajorF32,
    /// ue8m0 bytes packed four per int32 word, column-major (`d41f_norm`'s
    /// TMA-aligned layout).
    ColMajorPacked,
}

impl SfLayout {
    fn element(self) -> i32 {
        match self {
            SfLayout::RowMajorF32 | SfLayout::ColMajorF32 => dtype::F32,
            SfLayout::RowMajorPacked | SfLayout::ColMajorPacked => dtype::U8,
        }
    }
}

fn align_up(value: usize, multiple: usize) -> usize {
    value.div_ceil(multiple) * multiple
}

/// Builds the scale-factor descriptor for `layout`.
fn sf_tensor(layout: SfLayout, data: *mut c_void, batch: usize, rows: usize, groups: usize) -> Tensor {
    match layout {
        SfLayout::RowMajorF32 | SfLayout::RowMajorPacked => Tensor {
            data,
            shape: [batch as i64, rows as i64, groups as i64, 0],
            stride: [(rows * groups) as i64, groups as i64, 1, 0],
            ndim: 3,
            dtype: layout.element(),
        },
        SfLayout::ColMajorF32 => {
            let columns = align_up(rows, 4);
            Tensor {
                data,
                shape: [batch as i64, rows as i64, groups as i64, 0],
                stride: [(groups * columns) as i64, 1, columns as i64, 0],
                ndim: 3,
                dtype: layout.element(),
            }
        }
        SfLayout::ColMajorPacked => {
            let packs = groups.div_ceil(4);
            let word = align_up(rows, 4) * 16;
            Tensor {
                data,
                shape: [batch as i64, rows as i64, packs as i64, 4],
                stride: [(packs * word) as i64, 4, word as i64, 1],
                ndim: 4,
                dtype: layout.element(),
            }
        }
    }
}

/// Elements `sf_tensor` needs for this geometry.
fn sf_len(layout: SfLayout, batch: usize, rows: usize, groups: usize) -> usize {
    match layout {
        SfLayout::RowMajorF32 | SfLayout::RowMajorPacked => batch * rows * groups,
        SfLayout::ColMajorF32 => batch * groups * align_up(rows, 4),
        SfLayout::ColMajorPacked => batch * groups.div_ceil(4) * align_up(rows, 4) * 16,
    }
}

fn require_len(role: &str, available: usize, needed: usize) -> Result<(), String> {
    if available < needed {
        return Err(format!(
            "{role}: buffer holds {available} elements, layout needs {needed}"
        ));
    }
    Ok(())
}

fn zero_tensor() -> Tensor {
    Tensor {
        data: core::ptr::null_mut(),
        shape: [0; 4],
        stride: [0; 4],
        ndim: 1,
        dtype: dtype::F32,
    }
}

/// Everything `d41f_norm` touches. The optional fields are `Some` exactly when
/// the matching flag is set, because the entry distinguishes "absent" by a null
/// descriptor pointer.
pub struct NormCall<'a> {
    pub x: Slice<'a>,
    pub w: Slice<'a>,
    pub geom: Layout3,
    pub y: SliceMut<'a>,
    pub residual: Option<Slice<'a>>,
    pub residual_out: Option<SliceMut<'a>>,
    pub sf: Option<(SliceMut<'a>, SfLayout)>,
    /// Shared scale factors: `(buffer, rows)` for the `[rows, d/128, 4]` view.
    pub shared_sf: Option<(SliceMut<'a>, usize)>,
    pub y_origin: Option<SliceMut<'a>>,
    pub args: NormArgs,
}

/// RMSNorm with an optional residual add, fp8 cast and shared scale factors
/// (upstream `norm.py::norm_tl`).
pub fn norm(call: NormCall<'_>) -> Result<(), String> {
    let geom = call.geom;
    if geom.dim2 == 0 {
        return Err("norm: d is 0".to_string());
    }
    require_len("norm: x", call.x.len(), geom.min_len())?;
    require_len("norm: y", call.y.len(), geom.min_len())?;
    require_len("norm: w", call.w.len(), geom.dim2)?;
    if call.x.dtype() != call.w.dtype() {
        return Err("norm: w must have x's dtype".to_string());
    }
    if call.args.flags & norm_flags::HAS_RESIDUAL != 0 {
        match (&call.residual, &call.residual_out) {
            (Some(residual), Some(residual_out)) => {
                require_len("norm: residual", residual.len(), geom.min_len())?;
                require_len("norm: residual_out", residual_out.len(), geom.min_len())?;
            }
            _ => return Err("norm: the residual flags need both buffers".to_string()),
        }
    }
    if let Some(origin) = &call.y_origin {
        require_len("norm: y_origin", origin.len(), geom.min_len())?;
    }
    if let Some((sf, layout)) = &call.sf {
        let groups = geom.dim2 / call.args.num_per_channels.max(1) as usize;
        require_len("norm: sf", sf.len(), sf_len(*layout, geom.dim0, geom.dim1, groups))?;
    }
    if let Some((shared, rows)) = &call.shared_sf {
        let groups = geom.dim2 / 32;
        let rows = *rows;
        let needed = rows.saturating_sub(1) * 4 + groups.saturating_sub(1) * rows * 4 + 4;
        require_len("norm: shared_sf", shared.len(), needed)?;
    }

    let tx = geom.to_tensor(call.x.ptr(), call.x.dtype());
    let mut ty = geom.to_tensor(call.y.ptr(), call.y.dtype());
    let mut tw = Tensor::contiguous_1d(call.w.ptr(), geom.dim2 as i64, call.w.dtype());
    let mut tresidual = match &call.residual {
        Some(residual) => geom.to_tensor(residual.ptr(), residual.dtype()),
        None => zero_tensor(),
    };
    let mut tresidual_out = match &call.residual_out {
        Some(out) => geom.to_tensor(out.ptr(), out.dtype()),
        None => zero_tensor(),
    };
    let mut ty_origin = match &call.y_origin {
        Some(origin) => geom.to_tensor(origin.ptr(), origin.dtype()),
        None => zero_tensor(),
    };
    let mut tsf = match &call.sf {
        Some((sf, layout)) => {
            let groups = geom.dim2 / call.args.num_per_channels.max(1) as usize;
            sf_tensor(*layout, sf.ptr(), geom.dim0, geom.dim1, groups)
        }
        None => zero_tensor(),
    };
    let mut tshared = match &call.shared_sf {
        Some((shared, rows)) => Tensor {
            data: shared.ptr(),
            shape: [*rows as i64, (geom.dim2 / 128) as i64, 4, 0],
            stride: [4, (*rows * 4) as i64, 1, 0],
            ndim: 3,
            dtype: dtype::U8,
        },
        None => zero_tensor(),
    };
    let abi = NormArgsAbi::from(&call.args);

    // Absent optionals are published as null descriptor pointers: that is how the
    // entry tells "not flagged" from "flagged but missing".
    let residual_ptr: *const Tensor = if call.residual.is_some() {
        &tresidual
    } else {
        core::ptr::null()
    };
    let residual_out_ptr: *mut Tensor = if call.residual_out.is_some() {
        &mut tresidual_out
    } else {
        core::ptr::null_mut()
    };
    let sf_ptr: *mut Tensor = if call.sf.is_some() {
        &mut tsf
    } else {
        core::ptr::null_mut()
    };
    let shared_ptr: *mut Tensor = if call.shared_sf.is_some() {
        &mut tshared
    } else {
        core::ptr::null_mut()
    };
    let origin_ptr: *mut Tensor = if call.y_origin.is_some() {
        &mut ty_origin
    } else {
        core::ptr::null_mut()
    };
    // SAFETY: every non-null descriptor points at a live buffer for the duration
    // of the call; the entry reads the inputs and writes only the outputs whose
    // flag is set.
    let code = unsafe {
        ffi::entry_norm(
            &tx,
            &mut ty,
            &mut tw,
            residual_ptr,
            residual_out_ptr,
            sf_ptr,
            shared_ptr,
            origin_ptr,
            &abi,
            crate::stream::entry_or_refuse("entry_norm"),
        )
    };
    let _ = (&mut ty, &mut tw);
    crate::status_result(code)
}

/// Scans `data` and reports the first element the device would abort on
/// (upstream `outlier_detection.py::detect_outlier_and_abort_tl`).
pub fn detect_outlier_and_abort(data: Slice<'_>, id: i64, max_abs: f32) -> Result<OutlierReport, String> {
    if !matches!(data, Slice::Bf16(_) | Slice::F32(_)) {
        return Err("detect_outlier_and_abort: the dtype argument accepts bf16/f32 only".to_string());
    }
    let tensor = Tensor::contiguous_1d(data.ptr(), data.len() as i64, data.dtype());
    let mut report = OutlierReport::default();
    // SAFETY: the descriptor points at a live buffer for the duration of the
    // call; the entry only reads it and writes `report`.
    let code = unsafe {
        ffi::entry_detect_outlier_and_abort(&tensor, id, max_abs, &mut report, crate::stream::entry_or_refuse("entry_detect_outlier_and_abort"))
    };
    crate::status_result(code)?;
    Ok(report)
}

/// Geometry of the state cache: `[slots, size, 2, DIM]` with the inner strides
/// upstream freezes (`2*DIM`, `DIM`, 1) and an optional slot pad.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateCache {
    pub slots: usize,
    pub size: usize,
    pub dim: usize,
    pub slot_stride: usize,
}

impl StateCache {
    pub fn dense(slots: usize, size: usize, dim: usize) -> Self {
        Self {
            slots,
            size,
            dim,
            slot_stride: size * 2 * dim,
        }
    }

    pub fn min_len(&self) -> usize {
        if self.slots == 0 || self.size == 0 || self.dim == 0 {
            return 0;
        }
        (self.slots - 1) * self.slot_stride + self.size * 2 * self.dim
    }

    fn to_tensor(self, data: *mut c_void) -> Tensor {
        Tensor {
            data,
            shape: [self.slots as i64, self.size as i64, 2, self.dim as i64],
            stride: [self.slot_stride as i64, (2 * self.dim) as i64, self.dim as i64, 1],
            ndim: 4,
            dtype: dtype::F32,
        }
    }
}

/// A 2-D descriptor with an explicit row stride (the compress entries declare
/// `score`/`latent` as `T.StridedTensor(..., [stride0, 1])`).
fn strided_matrix(data: *mut c_void, rows: usize, cols: usize, row_stride: usize, dtype: i32) -> Tensor {
    Tensor {
        data,
        shape: [rows as i64, cols as i64, 0, 0],
        stride: [row_stride as i64, 1, 0, 0],
        ndim: 2,
        dtype,
    }
}

fn flat_i32(data: *mut c_void, len: usize) -> Tensor {
    Tensor::contiguous_1d(data, len as i64, dtype::I32)
}

/// Arguments of `compress.py::compress_and_update_state_prefill_tl`.
pub struct PrefillCall<'a> {
    pub score: &'a [f32],
    pub latent: &'a [f32],
    pub row_stride: usize,
    pub state_cache: StateCache,
    pub state_cache_buf: &'a mut [f32],
    pub state_block_idx: &'a [i32],
    pub compressed_batch_mapping: &'a [i32],
    pub cu_seqlens_q: &'a [i32],
    pub cu_seqlens_k: &'a [i32],
    pub cu_compressed_seqlens_q: &'a [i32],
    pub mirror_cp_reverse_index: Option<&'a [i32]>,
    pub kv_compressed: &'a mut [u16],
    pub compress_ratio: i32,
}

/// Softmax-weighted compression plus the state-cache tail store (upstream
/// `compress_and_update_state_prefill_tl`).
pub fn compress_and_update_state_prefill(call: PrefillCall<'_>) -> Result<(), String> {
    let dim = call.state_cache.dim;
    if dim == 0 {
        return Err("compress_prefill: DIM is 0".to_string());
    }
    if call.score.len() % dim != 0 || call.latent.len() % dim != 0 {
        return Err("compress_prefill: score/latent length is not a multiple of DIM".to_string());
    }
    let rows = call.score.len() / dim;
    if call.latent.len() / dim != rows {
        return Err("compress_prefill: score and latent row counts disagree".to_string());
    }
    if call.row_stride < dim {
        return Err("compress_prefill: row_stride is smaller than DIM".to_string());
    }
    require_len(
        "compress_prefill: score",
        call.score.len(),
        (rows - 1).max(0) * call.row_stride + dim,
    )?;
    require_len(
        "compress_prefill: kv_compressed",
        call.kv_compressed.len(),
        call.compressed_batch_mapping.len() * dim,
    )?;
    require_len(
        "compress_prefill: state_cache",
        call.state_cache_buf.len(),
        call.state_cache.min_len(),
    )?;
    for (role, array) in [
        ("cu_seqlens_q", call.cu_seqlens_q),
        ("cu_seqlens_k", call.cu_seqlens_k),
        ("cu_compressed_seqlens_q", call.cu_compressed_seqlens_q),
    ] {
        if array.len() < 2 {
            return Err(format!("compress_prefill: {role} needs num_seqs+1 entries"));
        }
    }

    let tscore = strided_matrix(call.score.as_ptr().cast_mut().cast(), rows, dim, call.row_stride, dtype::F32);
    let tlatent = strided_matrix(call.latent.as_ptr().cast_mut().cast(), rows, dim, call.row_stride, dtype::F32);
    let mut tcache = call.state_cache.to_tensor(call.state_cache_buf.as_mut_ptr().cast());
    let tslots = flat_i32(call.state_block_idx.as_ptr().cast_mut().cast(), call.state_block_idx.len());
    let tmapping = flat_i32(
        call.compressed_batch_mapping.as_ptr().cast_mut().cast(),
        call.compressed_batch_mapping.len(),
    );
    let tq = flat_i32(call.cu_seqlens_q.as_ptr().cast_mut().cast(), call.cu_seqlens_q.len());
    let tk = flat_i32(call.cu_seqlens_k.as_ptr().cast_mut().cast(), call.cu_seqlens_k.len());
    let tc = flat_i32(
        call.cu_compressed_seqlens_q.as_ptr().cast_mut().cast(),
        call.cu_compressed_seqlens_q.len(),
    );
    let tmirror = match call.mirror_cp_reverse_index {
        Some(mirror) => flat_i32(mirror.as_ptr().cast_mut().cast(), mirror.len()),
        None => zero_tensor(),
    };
    let mut tcmp = strided_matrix(
        call.kv_compressed.as_mut_ptr().cast(),
        call.kv_compressed.len() / dim,
        dim,
        dim,
        dtype::BF16,
    );
    let has_index = i32::from(call.mirror_cp_reverse_index.is_some());
    let mirror_ptr: *const Tensor = if call.mirror_cp_reverse_index.is_some() {
        &tmirror
    } else {
        core::ptr::null()
    };
    // SAFETY: the descriptors point at live Rust buffers for the duration of the
    // call; the entry reads score/latent and the index arrays, and writes the
    // state cache and kv_compressed.
    let code = unsafe {
        ffi::entry_compress_prefill(
            &tscore,
            &tlatent,
            &mut tcache,
            &tslots,
            &tmapping,
            &tq,
            &tk,
            &tc,
            mirror_ptr,
            &mut tcmp,
            call.compress_ratio,
            has_index,
            crate::stream::entry_or_refuse("entry_compress_prefill"),
        )
    };
    crate::status_result(code)
}

/// Arguments of `compress.py::compress_and_update_state_decode_tl`.
pub struct DecodeCall<'a> {
    pub score: &'a [f32],
    pub latent: &'a [f32],
    pub row_stride: usize,
    pub state_cache: StateCache,
    pub state_cache_buf: &'a mut [f32],
    pub state_block_idx: &'a [i32],
    pub context_lens: &'a [i32],
    pub kv_compressed: &'a mut [u16],
    pub compress_ratio: i32,
}

/// Per-token state-cache store plus the window compression (upstream
/// `compress_and_update_state_decode_tl`).
pub fn compress_and_update_state_decode(call: DecodeCall<'_>) -> Result<(), String> {
    let dim = call.state_cache.dim;
    if dim == 0 {
        return Err("compress_decode: DIM is 0".to_string());
    }
    if call.score.len() % dim != 0 || call.latent.len() % dim != 0 {
        return Err("compress_decode: score/latent length is not a multiple of DIM".to_string());
    }
    let rows = call.score.len() / dim;
    if call.row_stride < dim {
        return Err("compress_decode: row_stride is smaller than DIM".to_string());
    }
    if call.state_block_idx.len() != rows || call.context_lens.len() != rows {
        return Err(format!(
            "compress_decode: index arrays need {rows} entries, got {} and {}",
            call.state_block_idx.len(),
            call.context_lens.len()
        ));
    }
    require_len("compress_decode: kv_compressed", call.kv_compressed.len(), rows * dim)?;
    require_len(
        "compress_decode: state_cache",
        call.state_cache_buf.len(),
        call.state_cache.min_len(),
    )?;

    let tscore = strided_matrix(call.score.as_ptr().cast_mut().cast(), rows, dim, call.row_stride, dtype::F32);
    let tlatent = strided_matrix(call.latent.as_ptr().cast_mut().cast(), rows, dim, call.row_stride, dtype::F32);
    let mut tcache = call.state_cache.to_tensor(call.state_cache_buf.as_mut_ptr().cast());
    let tslots = flat_i32(call.state_block_idx.as_ptr().cast_mut().cast(), rows);
    let tlens = flat_i32(call.context_lens.as_ptr().cast_mut().cast(), rows);
    let mut tcmp = strided_matrix(
        call.kv_compressed.as_mut_ptr().cast(),
        rows,
        dim,
        dim,
        dtype::BF16,
    );
    // SAFETY: see compress_and_update_state_prefill.
    let code = unsafe {
        ffi::entry_compress_decode(
            &tscore,
            &tlatent,
            &mut tcache,
            &tslots,
            &tlens,
            &mut tcmp,
            call.compress_ratio,
            crate::stream::entry_or_refuse("entry_compress_decode"),
        )
    };
    crate::status_result(code)
}

/// `compress.py::_num_threads`, exported so the CUDA backing reproduces the
/// upstream grid choice from one place.
pub fn compress_num_threads(
    elements: i64,
    elements_per_thread: i64,
    max_threads: i64,
) -> Result<i32, String> {
    let mut threads = 0i32;
    // SAFETY: `threads` is a live i32 for the duration of the call.
    let code = unsafe {
        ffi::d41f_compress_num_threads(elements, elements_per_thread, max_threads, &mut threads)
    };
    crate::status_result(code)?;
    Ok(threads)
}

/// `compress.py::_compute_dim_block`.
pub fn compress_compute_dim_block(
    compress_ratio: i32,
    dim: i32,
    elements_per_thread: i32,
    max_threads: i32,
) -> Result<CompressDimBlock, String> {
    let mut out = CompressDimBlock::default();
    // SAFETY: `out` is a live POD struct for the duration of the call.
    let code = unsafe {
        ffi::d41f_compress_compute_dim_block(
            compress_ratio,
            dim,
            elements_per_thread,
            max_threads,
            &mut out,
        )
    };
    crate::status_result(code)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d41f_lib::{CAST_BLOCK_K, ELEM_ROUND_RNE, SF_PACKED_UE8M0, SF_ROUND_POW2};

    /// The bytes of a host slice, as the byte-for-byte comparison wants them.
    fn host_bytes<T: Copy>(values: &[T]) -> Vec<u8> {
        unsafe {
            core::slice::from_raw_parts(
                values.as_ptr().cast::<u8>(),
                core::mem::size_of_val(values),
            )
            .to_vec()
        }
    }

    /// A dense rank-2 descriptor over host memory: the cast entry's ABI shape.
    fn t2(ptr: *mut core::ffi::c_void, rows: i64, cols: i64, stride: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [stride, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }

    /// Sentinels that can never be a bf16, fp8 or ue8m0 byte the entries emit.
    const BF16_SENTINEL: u16 = 0xAAAA;
    const BYTE_SENTINEL: u8 = 0x5A;
    /// A f32 sentinel that no entry here produces.
    const F32_SENTINEL: f32 = 1234.5;

    fn bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        assert_eq!(bits & 0xFFFF, 0, "test value {value} is not bf16 exact");
        (bits >> 16) as u16
    }

    fn f32_of(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    // --- d41f_norm ---------------------------------------------------------

    /// x, w and eps chosen so every row's rstd is an exact power of two and the
    /// result is exactly `w`: y = x * (1/x) * w.
    fn norm_w() -> Vec<u16> {
        [1.0f32, 2.0, 4.0, 8.0, 0.5, 0.25, 1.5, -1.0]
            .iter()
            .map(|value| bf16(*value))
            .collect()
    }

    #[test]
    fn norm_bf16_writes_every_element() {
        let geom = Layout3::dense(2, 3, 8);
        let mut x = vec![BF16_SENTINEL; geom.min_len()];
        for batch in 0..2 {
            for row in 0..3 {
                let scale = f32_of(bf16((1u32 << (batch * 3 + row)) as f32));
                for j in 0..8 {
                    x[batch * geom.stride0 + row * geom.stride1 + j] = bf16(scale);
                }
            }
        }
        let w = norm_w();
        let mut y = vec![BF16_SENTINEL; geom.min_len()];
        let args = NormArgs {
            eps: 0.0,
            ..NormArgs::default()
        };
        norm(NormCall {
            x: Slice::Bf16(&x),
            w: Slice::Bf16(&w),
            geom,
            y: SliceMut::Bf16(&mut y),
            residual: None,
            residual_out: None,
            sf: None,
            shared_sf: None,
            y_origin: None,
            args,
        })
        .expect("norm");

        for batch in 0..2 {
            for row in 0..3 {
                for j in 0..8 {
                    let actual = y[batch * geom.stride0 + row * geom.stride1 + j];
                    assert_eq!(actual, w[j], "y[{batch},{row},{j}] does not match w");
                    assert_ne!(actual, BF16_SENTINEL, "y[{batch},{row},{j}] was never written");
                }
            }
        }
    }

    #[test]
    fn norm_residual_adds_and_writes_residual_out() {
        // x is one-hot, the residual fills the rest: the sum is all ones, so the
        // variance is 1 and y collapses to w. Ignoring the residual would give
        // rstd = sqrt(8) instead of 1 and a visibly different row.
        let geom = Layout3::dense(1, 2, 8);
        let mut x = vec![bf16(0.0); geom.min_len()];
        let mut residual = vec![bf16(0.0); geom.min_len()];
        for row in 0..2 {
            x[row * geom.stride1] = bf16(1.0);
            for j in 1..8 {
                residual[row * geom.stride1 + j] = bf16(1.0);
            }
        }
        let w = norm_w();
        let mut y = vec![BF16_SENTINEL; geom.min_len()];
        let mut residual_out = vec![BF16_SENTINEL; geom.min_len()];
        let mut origin = vec![BF16_SENTINEL; geom.min_len()];
        let args = NormArgs {
            flags: norm_flags::HAS_RESIDUAL | norm_flags::RETURN_ORIGIN,
            eps: 0.0,
            ..NormArgs::default()
        };
        norm(NormCall {
            x: Slice::Bf16(&x),
            w: Slice::Bf16(&w),
            geom,
            y: SliceMut::Bf16(&mut y),
            residual: Some(Slice::Bf16(&residual)),
            residual_out: Some(SliceMut::Bf16(&mut residual_out)),
            sf: None,
            shared_sf: None,
            y_origin: Some(SliceMut::Bf16(&mut origin)),
            args,
        })
        .expect("norm with residual");

        for row in 0..2 {
            for j in 0..8 {
                let index = row * geom.stride1 + j;
                assert_eq!(residual_out[index], bf16(1.0), "residual_out[{row},{j}]");
                assert_eq!(y[index], w[j], "y[{row},{j}]");
                assert_eq!(origin[index], w[j], "y_origin[{row},{j}]");
            }
        }
    }

    #[test]
    fn norm_fp8_packed_rounds_ties_to_even() {
        // y is uniformly 1.1875 = 19/16 once normalised (a uniform row times a
        // uniform weight is the weight). The group amax is 1.1875, so the ue8m0
        // scale is 2^8 = 256, the byte is -8+127 = 0x77, and 1.1875*256 = 304 is
        // exactly halfway between 288 (0x79) and 320 (0x7A): nearest-even picks
        // 320, truncation would pick 288.
        let geom = Layout3::dense(1, 1, 8);
        let x = vec![bf16(2.0); geom.min_len()];
        let w = vec![bf16(1.1875); 8];
        let mut y = vec![BYTE_SENTINEL; 8];
        let mut sf = vec![BYTE_SENTINEL; 2];
        let args = NormArgs {
            flags: norm_flags::DO_FP8_CAST | norm_flags::ROUND_SF | norm_flags::PACKED_UE8M0,
            num_per_channels: 4,
            eps: 0.0,
            ..NormArgs::default()
        };
        norm(NormCall {
            x: Slice::Bf16(&x),
            w: Slice::Bf16(&w),
            geom,
            y: SliceMut::U8(&mut y),
            residual: None,
            residual_out: None,
            sf: Some((SliceMut::U8(&mut sf), SfLayout::RowMajorPacked)),
            shared_sf: None,
            y_origin: None,
            args,
        })
        .expect("fp8 norm");

        assert_eq!(y, vec![0x7A; 8], "e4m3 bytes must round ties to even");
        assert_eq!(sf, vec![0x77; 2], "ue8m0 byte is -exp+127 = 0x77");
    }

    #[test]
    fn norm_sf_col_major_f32_leaves_its_pad_column_alone() {
        // rows = 3 aligns to 4 columns, so column 3 of every (batch, group) is a
        // pad. The scale is 2^-8 = 0.00390625 for a unit amax.
        let geom = Layout3::dense(2, 3, 8);
        let mut x = vec![BF16_SENTINEL; geom.min_len()];
        for index in 0..geom.min_len() {
            x[index] = bf16(2.0);
        }
        let w = vec![bf16(1.0); 8];
        let mut y = vec![BYTE_SENTINEL; geom.min_len()];
        let mut sf = vec![F32_SENTINEL; 2 * 2 * 4];
        let args = NormArgs {
            flags: norm_flags::DO_FP8_CAST | norm_flags::ROUND_SF | norm_flags::TMA_ALIGNED_SF,
            num_per_channels: 4,
            eps: 0.0,
            ..NormArgs::default()
        };
        norm(NormCall {
            x: Slice::Bf16(&x),
            w: Slice::Bf16(&w),
            geom,
            y: SliceMut::U8(&mut y),
            residual: None,
            residual_out: None,
            sf: Some((SliceMut::F32(&mut sf), SfLayout::ColMajorF32)),
            shared_sf: None,
            y_origin: None,
            args,
        })
        .expect("fp8 norm col-major");

        let columns = 4usize;
        for batch in 0..2 {
            for group in 0..2 {
                for row in 0..3 {
                    let index = batch * 2 * columns + row + group * columns;
                    assert_eq!(sf[index], 0.00390625f32, "sf[{batch},{row},{group}]");
                }
                let pad = batch * 2 * columns + 3 + group * columns;
                assert_eq!(sf[pad], F32_SENTINEL, "pad column {pad} was overwritten");
            }
        }
    }

    /// The value sweep the fused-parity test feeds the norm.
    ///
    /// Deterministic and seeded by `(row, j, d)`. Every 11th 32-value group is
    /// all +0 (the amax floor), the next is the smallest bf16 subnormal (the
    /// floor again, from below), the next is a constant (a group whose scale is
    /// the value itself); the rest span 2^-10..2^9 with all 128 mantissas, so the
    /// e4m3 ties, subnormals and saturation-adjacent values all occur. The
    /// generator returns a *bf16 bit pattern*, not f32, because the norm's input
    /// and output are bf16 and the cast's amax domain is the bf16 value.
    pub(super) fn norm_sweep_value(row: usize, j: usize, d: usize) -> u16 {
        let block = j / CAST_BLOCK_K;
        match (block * 7 + row) % 11 {
            0 => 0x0000,
            1 => 0x0001,
            2 => 0x3F80,
            _ => {
                let mut s = (row as u32).wrapping_mul(0x9E37_79B1)
                    ^ (j as u32).wrapping_mul(0x85EB_CA6B)
                    ^ ((d as u32) << 8);
                s ^= s >> 15;
                s = s.wrapping_mul(0x2545_F491);
                s ^= s >> 13;
                let exp = ((s >> 20) % 20) as i32 - 10; // -10..=9
                let mant = (s >> 8) & 0x7F;
                let sign = ((s >> 31) & 1) as u16;
                (sign << 15) | (((exp + 127) as u16) << 7) | (mant as u16)
            }
        }
    }

    /// Weights for the sweep: finite bf16 bit patterns, both signs, including
    /// exact powers of two and near-one values.
    pub(super) fn norm_sweep_weights(d: usize) -> Vec<u16> {
        (0..d)
            .map(|j| match j % 8 {
                0 => 0x3F80, // 1.0
                1 => 0x4000, // 2.0
                2 => 0xBF80, // -1.0
                3 => 0x3F00, // 0.5
                _ => {
                    let mut s = (j as u32).wrapping_mul(0xC2B2_AE35) ^ 0x27D4_EB2F;
                    s ^= s >> 16;
                    let e8 = ((s >> 8) & 0x7F) as u16 + 100; // 100..=227, finite
                    (e8 << 7) | ((s >> 2) & 0x7F) as u16
                }
            })
            .collect()
    }

    /// The fused call, CPU side: one `d41f_norm` call with the reference's fused flags
    /// (`return_bf16=True, **cast_kwargs`) produces the same three outputs as the
    /// three calls it replaces - the plain bf16 norm, then the host fp8 cast, then
    /// the scale factors - **byte for byte**, on the prefill's real shapes and
    /// across the boundaries that can move a byte.
    ///
    /// The boundaries this crosses: the 32-value scale group (every group is a
    /// full block, so a group-local amax is compared), the amax floor (all-zero
    /// and subnormal groups), the bf16 -> e4m3 rounding (all 128 mantissas per
    /// exponent, so every tie occurs), and row counts 1, 3, 512, 513 and 1024
    /// (the prefill's two lengths and one row either side of its 512 boundary).
    /// The device twin - the same comparison through the two new kernels - is
    /// `norm_fused_origin_cuda_matches_the_reference_byte_for_byte`.
    #[test]
    fn norm_fused_origin_matches_norm_then_host_cast_byte_for_byte() {
        let shapes: [(usize, usize); 6] =
            [(1, 5120), (3, 1280), (512, 5120), (513, 1280), (1024, 5120), (1024, 1280)];
        for (n, d) in shapes {
            let ds = d / CAST_BLOCK_K;
            let x: Vec<u16> = (0..n)
                .flat_map(|row| (0..d).map(move |j| tests::norm_sweep_value(row, j, d)))
                .collect();
            let w = norm_sweep_weights(d);
            let geom = Layout3::dense(1, n, d);

            // The first two of the three calls: the plain bf16 norm ...
            let mut y_old = vec![BF16_SENTINEL; n * d];
            norm(NormCall {
                x: Slice::Bf16(&x),
                w: Slice::Bf16(&w),
                geom,
                y: SliceMut::Bf16(&mut y_old),
                residual: None,
                residual_out: None,
                sf: None,
                shared_sf: None,
                y_origin: None,
                args: NormArgs { eps: 1e-20, ..NormArgs::default() },
            })
            .expect("plain norm");

            // ... then the host cast of those exact bf16 bytes ...
            let mut fp8_old = vec![BYTE_SENTINEL; n * d];
            let mut sf_old = vec![BYTE_SENTINEL; n * ds];
            let src = t2(y_old.as_mut_ptr().cast(), n as i64, d as i64, d as i64, dtype::BF16);
            let mut dst = t2(fp8_old.as_mut_ptr().cast(), n as i64, d as i64, d as i64, dtype::FP8_E4M3);
            let mut sf = t2(sf_old.as_mut_ptr().cast(), n as i64, ds as i64, ds as i64, dtype::U8);
            crate::d41f_lib::cast_fp8_block_tensors(
                &src,
                &mut dst,
                &mut sf,
                CAST_BLOCK_K as i32,
                SF_ROUND_POW2,
                ELEM_ROUND_RNE,
                SF_PACKED_UE8M0,
            )
            .expect("host cast");

            // The one fused call that replaces all three.
            let mut fp8_new = vec![BYTE_SENTINEL; n * d];
            let mut sf_new = vec![BYTE_SENTINEL; n * ds];
            let mut origin_new = vec![BF16_SENTINEL; n * d];
            norm(NormCall {
                x: Slice::Bf16(&x),
                w: Slice::Bf16(&w),
                geom,
                y: SliceMut::U8(&mut fp8_new),
                residual: None,
                residual_out: None,
                sf: Some((SliceMut::U8(&mut sf_new), SfLayout::RowMajorPacked)),
                shared_sf: None,
                y_origin: Some(SliceMut::Bf16(&mut origin_new)),
                args: NormArgs {
                    flags: norm_flags::DO_FP8_CAST
                        | norm_flags::ROUND_SF
                        | norm_flags::PACKED_UE8M0
                        | norm_flags::RETURN_ORIGIN,
                    num_per_channels: CAST_BLOCK_K as i32,
                    eps: 1e-20,
                    ..NormArgs::default()
                },
            })
            .expect("fused norm");

            let differing =
                |a: &[u8], b: &[u8]| -> (usize, Option<usize>) {
                    let mut count = a.len().abs_diff(b.len());
                    let mut first = None;
                    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                        if x != y {
                            count += 1;
                            first.get_or_insert(i);
                        }
                    }
                    (count, first)
                };
            let (bf16_diff, bf16_first) =
                differing(&host_bytes(&y_old), &host_bytes(&origin_new));
            let (fp8_diff, fp8_first) = differing(&fp8_old, &fp8_new);
            let (sf_diff, sf_first) = differing(&sf_old, &sf_new);
            assert_eq!(
                (bf16_diff, fp8_diff, sf_diff),
                (0, 0, 0),
                "n={n} d={d}: bf16 {bf16_diff} bytes differ (first {bf16_first:?}), \
                 fp8 {fp8_diff} (first {fp8_first:?}), sf {sf_diff} (first {sf_first:?})"
            );
            // The scale factors are the one output whose byte domain cannot
            // collide with the sentinel (a ue8m0 byte here is an exponent near
            // 127), so this is the "the fused call wrote every row" check. The
            // fp8 and bf16 buffers have no sentinel check: every one of their
            // byte values is a legitimate encoding, and the comparison above is
            // their evidence.
            assert!(sf_new.iter().all(|b| *b != BYTE_SENTINEL), "n={n} d={d}: sf sentinel");
        }
    }

    /// The nine keys of `d41f_norm_variant`, as the CUDA dispatcher calls it.
    ///
    /// Every row is a full key: d, flags, xdim, num_per_channels, eps, out_scale.
    /// flags is matched exactly (30 = the layer's cast probe, 63 = with residual
    /// and y_origin), and eps bit for bit (1e-6 and 1e-20 both exist at d=5120).
    const NORM_KEYS: [(i32, u32, i32, i32, f32, i32, &str); 14] = [
        (4096, 1, 3, 1, 1e-6, 0, "norm_tl/bf16_resid"),
        (4096, 63, 2, 128, 1e-6, 1, "norm_tl/fp8_ue8m0_sf"),
        (5120, 1, 3, 1, 1e-6, 2, "norm_tl/d5120_bf16_resid"),
        (5120, 63, 2, 128, 1e-6, 3, "norm_tl/d5120_fp8_ue8m0_sf"),
        (5120, 0, 2, 1, 1e-20, 4, "norm_tl/d5120_bf16_plain_x2"),
        (5120, 0, 3, 1, 1e-20, 5, "norm_tl/d5120_bf16_plain_x3"),
        (5120, 1, 3, 1, 1e-20, 6, "norm_tl/d5120_bf16_resid_x3_eps1e20"),
        (5120, 30, 2, 128, 1e-20, 7, "norm_tl/d5120_fp8_ue8m0_npc128_nr"),
        (5120, 30, 2, 32, 1e-20, 8, "norm_tl/d5120_fp8_ue8m0_npc32"),
        // s8_q_a_norm: q_lora is 1280 wide, plain bf16, xdim 2, text eps.
        (1280, 0, 2, 1, 1e-20, 9, "norm_tl/d1280_bf16_plain_x2"),
        // The vision tower's three norm steps: d = 1024 at eps 1e-6, residual
        // (xdim 3) and plain (xdim 2).
        (1024, 1, 3, 1, 1e-6, 10, "norm_tl/d1024_bf16_resid"),
        (1024, 0, 2, 1, 1e-6, 11, "norm_tl/d1024_bf16_plain"),
        // The reference's one fused call. flags 58 = 30 without TMA_ALIGNED_SF plus
        // RETURN_ORIGIN, i.e. row-major packed sf + fp8 + bf16 origin.
        (5120, 58, 2, 32, 1e-20, 12, "norm_tl/d5120_fp8_ue8m0_npc32_rm_origin"),
        (1280, 58, 2, 32, 1e-20, 13, "norm_tl/d1280_fp8_ue8m0_npc32_rm_origin"),
    ];

    fn norm_variant_name(variant: i32) -> String {
        let ptr = unsafe { ffi::d41f_norm_variant_name(variant) };
        unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8")
            .to_string()
    }

    #[test]
    fn norm_variant_keys_cover_every_bound_kernel() {
        // The list must name every row of the table exactly once, and nothing
        // past it: an extra table row would otherwise go untested here.
        let mut covered: Vec<i32> = NORM_KEYS.iter().map(|row| row.5).collect();
        covered.sort_unstable();
        assert_eq!(covered, (0..NORM_KEYS.len() as i32).collect::<Vec<_>>());
        assert_eq!(norm_variant_name(NORM_KEYS.len() as i32), "", "past the last row");
        for (d, flags, xdim, npc, eps, want, name) in NORM_KEYS {
            let got = unsafe { ffi::d41f_norm_variant(d, flags, xdim, npc, 0, eps, 1.0) };
            assert_eq!(
                got, want,
                "({d}, flags {flags}, xdim {xdim}, npc {npc}, eps {eps:e}) selected {got}, \
                 expected {want}"
            );
            assert_eq!(norm_variant_name(got), name, "variant {got} name");
            assert_eq!(unsafe { ffi::d41f_norm_variant_dim(got) }, d);
            assert_eq!(
                unsafe { ffi::d41f_norm_variant_is_fp8(got) },
                i32::from(flags & 2 != 0),
                "variant {got} fp8 flag"
            );
        }
        // The two widths must not be able to reach each other's kernels.
        let bf16_4096 = unsafe { ffi::d41f_norm_variant(4096, 1, 3, 1, 0, 1e-6, 1.0) };
        let bf16_5120 = unsafe { ffi::d41f_norm_variant(5120, 1, 3, 1, 0, 1e-6, 1.0) };
        assert_ne!(bf16_4096, bf16_5120);
        assert_eq!(unsafe { ffi::d41f_norm_variant_dim(bf16_4096) }, 4096);
        assert_eq!(unsafe { ffi::d41f_norm_variant_dim(bf16_5120) }, 5120);
    }

    #[test]
    fn norm_variant_keys_reject_everything_else() {
        // A width that was never exported.
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(8192, 1, 3, 1, 0, 1e-6, 1.0) },
            -1,
            "d=8192 is not bound"
        );
        // An eps one decade off the two baked values (bit equality, not `==`).
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(5120, 1, 3, 1, 0, 1e-19, 1.0) },
            -1,
            "eps 1e-19 was never exported"
        );
        // npc 64 was never exported; npc is unconstrained only for the bf16 rows.
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(5120, 30, 2, 64, 0, 1e-20, 1.0) },
            -1,
            "npc 64 is not bound"
        );
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(5120, 63, 2, 32, 0, 1e-6, 1.0) },
            -1,
            "the 63 variant was traced at npc 128 only"
        );
        // The flag set is exact: 30 vs 62 vs 63 are three different kernels.
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(5120, 62, 2, 128, 0, 1e-20, 1.0) },
            -1,
            "30|RETURN_ORIGIN was never exported"
        );
        // The fused-origin rows are npc 32 only: the same flags at npc 128 (or at the
        // other width) must not land on them, because the scale table's row
        // length is baked into the kernel.
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(5120, 58, 2, 128, 0, 1e-20, 1.0) },
            -1,
            "the fused 5120 row was exported at npc 32 only"
        );
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(1280, 58, 2, 128, 0, 1e-20, 1.0) },
            -1,
            "the fused 1280 row was exported at npc 32 only"
        );
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(4096, 58, 2, 32, 0, 1e-20, 1.0) },
            -1,
            "no fused row exists at d = 4096"
        );
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(5120, 31, 2, 128, 0, 1e-20, 1.0) },
            -1,
            "30|HAS_RESIDUAL without RETURN_ORIGIN was never exported"
        );
        // The 1024 pair: the plain spelling was exported at xdim 2 only and the
        // residual one at xdim 3 only, and there is no cast variant at that width.
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(1024, 0, 3, 1, 0, 1e-6, 1.0) },
            -1,
            "the 1024 plain kernel is xdim 2"
        );
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(1024, 1, 2, 1, 0, 1e-6, 1.0) },
            -1,
            "the 1024 residual kernel is xdim 3"
        );
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(1024, 63, 2, 128, 0, 1e-6, 1.0) },
            -1,
            "no cast kernel was exported at d=1024"
        );
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(1024, 1, 3, 1, 0, 1e-20, 1.0) },
            -1,
            "the 1024 pair bakes eps 1e-6 (the vision tower's value)"
        );
        // The 1280 row is plain only: no residual export exists at that width, so
        // a residual call must not borrow the 5120 residual kernel.
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(1280, 1, 3, 1, 0, 1e-20, 1.0) },
            -1,
            "no residual kernel was exported at d=1280"
        );
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(1280, 63, 2, 128, 0, 1e-20, 1.0) },
            -1,
            "no cast kernel was exported at d=1280"
        );
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(1280, 0, 3, 1, 0, 1e-20, 1.0) },
            -1,
            "the 1280 kernel is xdim 2"
        );
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(1280, 0, 2, 1, 0, 1e-6, 1.0) },
            -1,
            "the 1280 kernel bakes eps 1e-20 (the text tower's value)"
        );
        // xdim is part of the key.
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(5120, 0, 3, 1, 0, 1e-20, 1.0) },
            5,
            "plain xdim 3 is variant 5"
        );
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(5120, 0, 1, 1, 0, 1e-20, 1.0) },
            -1,
            "xdim 1 is not bound"
        );
        // out_scale and shared_sf_block_m are keys too.
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(5120, 1, 3, 1, 0, 1e-6, 2.0) },
            -1,
            "out_scale 2 was never exported"
        );
        assert_eq!(
            unsafe { ffi::d41f_norm_variant(5120, 1, 3, 1, 128, 1e-6, 1.0) },
            -1,
            "shared_sf_block_m 0 is baked into every bound variant"
        );
    }

    /// `d41f_outlier_report` must be fully written, padding included.
    ///
    /// The struct is `{ i64, f32, i32, i32 }`: 20 bytes of fields and four bytes of
    /// padding, because `offset` forces 8-byte alignment. A writer that only stores
    /// the four fields leaves those four bytes as whatever the caller had there,
    /// which makes a byte comparison of two reports flaky (the device test harness hit
    /// exactly that: "first differing byte at 20"). This gate pins the write in
    /// full on the reference side; the CUDA launcher does the same by construction
    /// (memset then store), and the header documents it.
    #[test]
    fn outlier_report_is_written_in_full_including_padding() {
        assert_eq!(
            core::mem::size_of::<OutlierReport>(),
            24,
            "the ABI struct is 24 bytes: 20 of fields plus 4 of padding"
        );
        let data = vec![bf16(2.0); 8];
        let expected: Vec<u8> = {
            // offset = -1 (i64 LE), value = 0.0f, found = 0, reserved = 0, pad = 0.
            let mut bytes = vec![0xffu8; 8];
            bytes.extend_from_slice(&[0u8; 16]);
            bytes
        };
        for fill in [0xAAu8, 0x55] {
            // A report buffer whose tail is not zero before the call.
            let mut raw = [fill; 24];
            let report = raw.as_mut_ptr().cast::<OutlierReport>();
            let tensor = Tensor {
                data: data.as_ptr() as *mut c_void,
                shape: [data.len() as i64, 0, 0, 0],
                stride: [1, 0, 0, 0],
                ndim: 1,
                dtype: dtype::BF16,
            };
            let rc = unsafe {
                ffi::d41f_detect_outlier_and_abort_ref(
                    &tensor,
                    7,
                    1.0e4,
                    report,
                    core::ptr::null_mut(),
                )
            };
            assert_eq!(rc, 0, "reference rejected the fixture (fill {fill:#x})");
            assert_eq!(
                raw.to_vec(),
                expected,
                "the report must be written in full (fill {fill:#x})"
            );
        }
    }

    /// The presence rule for `d41f_norm`'s optional descriptors, over every flag
    /// spelling that is bound and every subset of present tensors.
    ///
    /// This is the rule that a CUDA build's launcher dereferenced blindly: with
    /// `flags = 0` it ran `require_tensor3(residual, ...)` on a null pointer and
    /// killed the process (SIGSEGV, no CUDA error, `compute-sanitizer` reported
    /// `0 errors`). The reference and the launcher now share this one function,
    /// so a mismatch is caught here without a device.
    #[test]
    fn norm_optional_tensor_presence_follows_the_flags() {
        const NEEDS: [(u32, u32); 4] = [
            (0, 0),
            (norm_flags::HAS_RESIDUAL, 1),
            (
                norm_flags::DO_FP8_CAST
                    | norm_flags::TMA_ALIGNED_SF
                    | norm_flags::ROUND_SF
                    | norm_flags::PACKED_UE8M0,
                2,
            ),
            (
                norm_flags::HAS_RESIDUAL
                    | norm_flags::DO_FP8_CAST
                    | norm_flags::TMA_ALIGNED_SF
                    | norm_flags::ROUND_SF
                    | norm_flags::PACKED_UE8M0
                    | norm_flags::RETURN_ORIGIN,
                7,
            ),
        ];
        for (flags, need) in NEEDS {
            assert_eq!(
                unsafe { ffi::d41f_norm_required_tensors(flags) },
                need,
                "flags {flags:#x} require the mask {need}"
            );
            // 2^3 subsets of {residual, sf, y_origin}.
            for subset in 0u32..8 {
                let residual = (subset & 1) != 0;
                let sf = (subset & 2) != 0;
                let origin = (subset & 4) != 0;
                let ptr = |present: bool| {
                    if present {
                        1 as *const core::ffi::c_void
                    } else {
                        core::ptr::null()
                    }
                };
                let rc = unsafe {
                    ffi::d41f_norm_check_presence(
                        flags,
                        ptr(residual),
                        ptr(residual),
                        ptr(sf),
                        ptr(origin),
                    )
                };
                // Each bit must match exactly: present when the flag is set, and
                // null when it is not (a stray sf on a bf16 call is an error too).
                let want_ok = (residual as u32) == (need & 1)
                    && (sf as u32) == ((need >> 1) & 1)
                    && (origin as u32) == ((need >> 2) & 1);
                assert_eq!(
                    rc == 0,
                    want_ok,
                    "flags {flags:#x} subset {subset:#b}: rc {rc}, expected ok={want_ok}"
                );
            }
        }
        // A flag spelling with RETURN_ORIGIN but no cast is not bound, but the
        // presence rule is still well defined: it requires y_origin only.
        assert_eq!(
            unsafe { ffi::d41f_norm_required_tensors(norm_flags::RETURN_ORIGIN) },
            4
        );
    }

    /// Positive end-to-end path for `hidden = 5120` through the reference: the
    /// device kernel has the same formula, so this also pins the geometry.
    #[test]
    fn norm_hidden_5120_is_served_by_the_d5120_variant() {
        let geom = Layout3::dense(1, 2, 5120);
        let x = vec![bf16(2.0); geom.min_len()];
        let w = vec![bf16(1.0); 5120];
        let mut y = vec![0x7f7fu16; geom.min_len()];
        let mut residual = vec![bf16(0.0); geom.min_len()];
        let mut residual_out = vec![0x7f7fu16; geom.min_len()];
        let args = NormArgs {
            flags: norm_flags::HAS_RESIDUAL,
            xdim: 3,
            ..NormArgs::default()
        };
        norm(NormCall {
            x: Slice::Bf16(&x),
            w: Slice::Bf16(&w),
            geom,
            y: SliceMut::Bf16(&mut y),
            residual: Some(Slice::Bf16(&residual)),
            residual_out: Some(SliceMut::Bf16(&mut residual_out)),
            sf: None,
            shared_sf: None,
            y_origin: None,
            args,
        })
        .expect("5120-wide bf16 norm");
        residual.clear();
        // 2 * 1/sqrt(4 + 1e-6) rounds to 1.0 in bf16 for every element.
        assert_eq!(y, vec![bf16(1.0); geom.min_len()]);
        assert_eq!(residual_out, vec![bf16(2.0); geom.min_len()]);
    }

    #[test]
    fn norm_rejections_leave_the_outputs_untouched() {
        let geom = Layout3::dense(1, 1, 8);
        let x = vec![bf16(2.0); geom.min_len()];
        let w = vec![bf16(1.0); 8];
        let mut y = vec![BYTE_SENTINEL; 8];

        // packed ue8m0 without round_sf
        let mut sf = vec![BYTE_SENTINEL; 2];
        let err = norm(NormCall {
            x: Slice::Bf16(&x),
            w: Slice::Bf16(&w),
            geom,
            y: SliceMut::U8(&mut y),
            residual: None,
            residual_out: None,
            sf: Some((SliceMut::U8(&mut sf), SfLayout::RowMajorPacked)),
            shared_sf: None,
            y_origin: None,
            args: NormArgs {
                flags: norm_flags::DO_FP8_CAST | norm_flags::PACKED_UE8M0,
                num_per_channels: 4,
                ..NormArgs::default()
            },
        })
        .expect_err("packed without round_sf must be rejected");
        assert!(err.contains("packed ue8m0"), "unexpected error: {err}");
        assert_eq!(y, vec![BYTE_SENTINEL; 8], "a rejected call wrote y");

        // num_per_channels that does not divide d
        let err = norm(NormCall {
            x: Slice::Bf16(&x),
            w: Slice::Bf16(&w),
            geom,
            y: SliceMut::U8(&mut y),
            residual: None,
            residual_out: None,
            sf: Some((SliceMut::U8(&mut sf), SfLayout::RowMajorPacked)),
            shared_sf: None,
            y_origin: None,
            args: NormArgs {
                flags: norm_flags::DO_FP8_CAST | norm_flags::ROUND_SF | norm_flags::PACKED_UE8M0,
                num_per_channels: 3,
                ..NormArgs::default()
            },
        })
        .expect_err("num_per_channels 3 cannot divide 8");
        assert!(err.contains("num_per_channels"), "unexpected error: {err}");

        // the dtype dispatch of reduce_dtype
        let mut y_bf16 = vec![BF16_SENTINEL; 8];
        let err = norm(NormCall {
            x: Slice::Bf16(&x),
            w: Slice::Bf16(&w),
            geom,
            y: SliceMut::Bf16(&mut y_bf16),
            residual: None,
            residual_out: None,
            sf: None,
            shared_sf: None,
            y_origin: None,
            args: NormArgs {
                reduce_dtype: dtype::BF16,
                ..NormArgs::default()
            },
        })
        .expect_err("a bf16 accumulator must be rejected");
        assert!(err.contains("reduce_dtype"), "unexpected error: {err}");
        assert_eq!(y_bf16, vec![BF16_SENTINEL; 8], "a rejected call wrote y");

        // xdim outside (2,3)
        let err = norm(NormCall {
            x: Slice::Bf16(&x),
            w: Slice::Bf16(&w),
            geom,
            y: SliceMut::Bf16(&mut y_bf16),
            residual: None,
            residual_out: None,
            sf: None,
            shared_sf: None,
            y_origin: None,
            args: NormArgs {
                xdim: 4,
                ..NormArgs::default()
            },
        })
        .expect_err("xdim 4 must be rejected");
        assert!(err.contains("xdim"), "unexpected error: {err}");

        // the residual flag without the buffers
        let err = norm(NormCall {
            x: Slice::Bf16(&x),
            w: Slice::Bf16(&w),
            geom,
            y: SliceMut::Bf16(&mut y_bf16),
            residual: None,
            residual_out: None,
            sf: None,
            shared_sf: None,
            y_origin: None,
            args: NormArgs {
                flags: norm_flags::HAS_RESIDUAL,
                ..NormArgs::default()
            },
        })
        .expect_err("the residual flag needs both buffers");
        assert!(err.contains("residual"), "unexpected error: {err}");

        // a scale-factor layout that disagrees with the flag
        let mut sf_row_major = vec![F32_SENTINEL; 2];
        let err = norm(NormCall {
            x: Slice::Bf16(&x),
            w: Slice::Bf16(&w),
            geom,
            y: SliceMut::U8(&mut y),
            residual: None,
            residual_out: None,
            sf: Some((SliceMut::F32(&mut sf_row_major), SfLayout::RowMajorF32)),
            shared_sf: None,
            y_origin: None,
            args: NormArgs {
                flags: norm_flags::DO_FP8_CAST | norm_flags::ROUND_SF | norm_flags::TMA_ALIGNED_SF,
                num_per_channels: 4,
                ..NormArgs::default()
            },
        })
        .expect_err("a row-major descriptor cannot satisfy the col-major flag");
        assert!(err.contains("stride"), "unexpected error: {err}");
        assert_eq!(sf_row_major, vec![F32_SENTINEL; 2], "a rejected call wrote sf");
    }

    // --- d41f_detect_outlier_and_abort ------------------------------------

    #[test]
    fn outlier_clean_scan_reports_nothing() {
        let data = [0.5f32, -0.5, 0.0, 1.0];
        let report = detect_outlier_and_abort(Slice::F32(&data), 7, 2.0).expect("scan");
        assert_eq!(report, OutlierReport::default());
        assert_eq!(report.offset, -1);
    }

    #[test]
    fn outlier_flags_the_bounds_and_nan() {
        // The kernel tests `v <= -max_abs or v >= max_abs`, so the bounds
        // themselves are outliers, and NaN always is.
        let data = [0.0f32, 2.0];
        let report = detect_outlier_and_abort(Slice::F32(&data), 1, 2.0).expect("scan");
        assert_eq!(report.found, 1);
        assert_eq!(report.offset, 1);
        assert_eq!(report.value.to_bits(), 2.0f32.to_bits());

        let data = [-2.0f32, 0.0];
        let report = detect_outlier_and_abort(Slice::F32(&data), 1, 2.0).expect("scan");
        assert_eq!(report.found, 1);
        assert_eq!(report.offset, 0);
        assert_eq!(report.value.to_bits(), (-2.0f32).to_bits());

        let data = [0.0f32, f32::NAN];
        let report = detect_outlier_and_abort(Slice::F32(&data), 1, 2.0).expect("scan");
        assert_eq!(report.found, 1);
        assert_eq!(report.offset, 1);
        assert!(report.value.is_nan());

        // bf16 dispatch reads the same values
        let words = [bf16(0.5), bf16(3.0)];
        let report = detect_outlier_and_abort(Slice::Bf16(&words), 3, 2.0).expect("bf16 scan");
        assert_eq!(report.found, 1);
        assert_eq!(report.offset, 1);
        assert_eq!(report.value.to_bits(), 3.0f32.to_bits());
    }

    #[test]
    fn outlier_rejects_dtypes_outside_the_dispatch() {
        let bytes = [0u8; 4];
        let err = detect_outlier_and_abort(Slice::U8(&bytes), 0, 1.0)
            .expect_err("fp8 is outside the dtype dispatch");
        assert!(err.contains("bf16/f32"), "unexpected error: {err}");
    }

    // --- d41f_compress_and_update_state_prefill ---------------------------

    /// One seed value per cache page so a wrong page index is visible.
    fn seeded_cache(cache: StateCache) -> Vec<f32> {
        let mut buffer = vec![F32_SENTINEL; cache.min_len()];
        for page in 0..cache.size {
            let base = page * 2 * cache.dim;
            for j in 0..cache.dim {
                buffer[base + j] = 0.0;
                buffer[base + cache.dim + j] = 1.0 + j as f32;
            }
        }
        buffer
    }

    #[test]
    fn compress_prefill_ratio1_copies_latent_and_stores_the_tail() {
        // CR = 1 makes the softmax trivial (p = 1), so kv_compressed must be the
        // latent rows verbatim; the tail store then fills the ring buffer.
        let dim = 2usize;
        let cache = StateCache::dense(2, 4, dim);
        let mut cache_buf = seeded_cache(cache);
        let score = [0.0f32, 0.0, 1.0, 1.0, 2.0, 2.0];
        let latent = [10.0f32, 10.5, 11.0, 11.5, 12.0, 12.5];
        let mut kv = vec![BF16_SENTINEL; 3 * dim];
        compress_and_update_state_prefill(PrefillCall {
            score: &score,
            latent: &latent,
            row_stride: dim,
            state_cache: cache,
            state_cache_buf: &mut cache_buf,
            state_block_idx: &[0, 1],
            compressed_batch_mapping: &[0, 0, 1],
            cu_seqlens_q: &[0, 2, 3],
            cu_seqlens_k: &[0, 5, 7],
            cu_compressed_seqlens_q: &[0, 2, 3],
            mirror_cp_reverse_index: None,
            kv_compressed: &mut kv,
            compress_ratio: 1,
        })
        .expect("prefill");

        let expected: Vec<u16> = latent.iter().map(|value| bf16(*value)).collect();
        assert_eq!(kv, expected, "CR=1 must copy the latent rows");

        // tail: seq0 writes rows 1 then 0 at pages 0 and 3; seq1 writes row 2 at
        // page 1.
        assert_eq!(cache_buf[0], 1.0, "page 0 score of seq 0 is score row 1");
        assert_eq!(cache_buf[dim], 11.0, "page 0 latent of seq 0 is latent row 1");
        assert_eq!(cache_buf[3 * 2 * dim], 0.0, "page 3 keeps score row 0");
        assert_eq!(cache_buf[3 * 2 * dim + dim], 10.0, "page 3 keeps latent row 0");
        let seq1 = cache.slot_stride;
        assert_eq!(cache_buf[seq1 + 2 * dim], 2.0, "page 1 of seq 1 is score row 2");
        assert_eq!(cache_buf[seq1 + 2 * dim + dim], 12.0, "page 1 of seq 1 is latent row 2");
        // page 2 of both slots was never touched
        assert_eq!(cache_buf[2 * 2 * dim + dim + 1], 2.0, "page 2 pad untouched");
    }

    #[test]
    fn compress_prefill_ratio2_averages_the_window_and_follows_the_mirror() {
        // CR = 2, klen 4, qlen 1: the window is positions 2 and 3. Position 2 is
        // older than qstart and comes from the state cache; position 3 is the
        // current row, remapped through mirror_cp_reverse_index. Equal scores
        // make the weights exactly 1/2, so the result is the exact average.
        let dim = 2usize;
        let cache = StateCache::dense(1, 4, dim);
        let mut cache_buf = seeded_cache(cache);
        // page 2 holds score 0, latent 1 (see seeded_cache for dimension 0)
        let score = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0];
        let latent = [3.0f32, 3.0, 0.0, 0.0, 2.0, 2.0];
        let mut kv = vec![BF16_SENTINEL; dim];
        compress_and_update_state_prefill(PrefillCall {
            score: &score,
            latent: &latent,
            row_stride: dim,
            state_cache: cache,
            state_cache_buf: &mut cache_buf,
            state_block_idx: &[0],
            compressed_batch_mapping: &[0],
            cu_seqlens_q: &[0, 1],
            cu_seqlens_k: &[0, 4],
            cu_compressed_seqlens_q: &[0, 1],
            mirror_cp_reverse_index: Some(&[2]),
            kv_compressed: &mut kv,
            compress_ratio: 2,
        })
        .expect("prefill");

        // 0.5 * (latent from the cache [1]) + 0.5 * (latent row 2 [0, 0]... row 2
        // is the one the mirror selects, and its latent is 2.0 for dimension 0).
        assert_eq!(kv[0], bf16(1.5), "average of cache latent 1.0 and row 2's 2.0");
        // dimension 1: cache latent 2.0 and row 2's 2.0 -> 2.0
        assert_eq!(kv[1], bf16(2.0));
        // the tail store wrote page 3 from the mirrored row
        assert_eq!(cache_buf[3 * 2 * dim], 0.0);
        assert_eq!(cache_buf[3 * 2 * dim + dim], 2.0);
    }

    #[test]
    fn compress_prefill_zero_fills_rows_outside_the_block_range() {
        // qlen 1 with klen 2 leaves a single new block (qstart = 1), so the second
        // compressed row has block_id 1 >= total_new_blocks 1 and is zero-filled.
        let dim = 2usize;
        let cache = StateCache::dense(1, 4, dim);
        let mut cache_buf = seeded_cache(cache);
        let score = [0.0f32, 0.0, 1.0, 1.0];
        let latent = [5.0f32, 6.0, 7.0, 8.0];
        let mut kv = vec![BF16_SENTINEL; 2 * dim];
        compress_and_update_state_prefill(PrefillCall {
            score: &score,
            latent: &latent,
            row_stride: dim,
            state_cache: cache,
            state_cache_buf: &mut cache_buf,
            state_block_idx: &[0],
            compressed_batch_mapping: &[0, 0],
            cu_seqlens_q: &[0, 1],
            cu_seqlens_k: &[0, 2],
            cu_compressed_seqlens_q: &[0, 2],
            mirror_cp_reverse_index: None,
            kv_compressed: &mut kv,
            compress_ratio: 1,
        })
        .expect("prefill");

        assert_eq!(&kv[0..2], &[bf16(5.0), bf16(6.0)], "row 0 is latent row 0");
        assert_eq!(&kv[2..4], &[0u16, 0u16], "block_id 1 >= total_new_blocks 1");
        // the tail store still ran: page 1 of slot 0 holds row 0
        assert_eq!(cache_buf[2 * dim], 0.0);
        assert_eq!(cache_buf[2 * dim + dim], 5.0);
    }

    fn compress_prefill_rejections_leave_the_outputs_untouched() {
        let dim = 2usize;
        let cache = StateCache::dense(1, 4, dim);
        let mut cache_buf = seeded_cache(cache);
        let before = cache_buf.clone();
        let score = [0.0f32; 4];
        let latent = [1.0f32; 4];
        let mut kv = vec![BF16_SENTINEL; 2 * dim];

        // compress_ratio outside (1,2)
        let err = compress_and_update_state_prefill(PrefillCall {
            score: &score,
            latent: &latent,
            row_stride: dim,
            state_cache: cache,
            state_cache_buf: &mut cache_buf,
            state_block_idx: &[0],
            compressed_batch_mapping: &[0, 0],
            cu_seqlens_q: &[0, 2],
            cu_seqlens_k: &[0, 2],
            cu_compressed_seqlens_q: &[0, 1],
            mirror_cp_reverse_index: None,
            kv_compressed: &mut kv,
            compress_ratio: 3,
        })
        .expect_err("compress_ratio 3 must be rejected");
        assert!(err.contains("compress_ratio"), "unexpected error: {err}");
        assert_eq!(kv, vec![BF16_SENTINEL; 2 * dim]);
        assert_eq!(cache_buf, before, "a rejected call wrote the state cache");

        // a mapping entry outside the sequence range
        let err = compress_and_update_state_prefill(PrefillCall {
            score: &score,
            latent: &latent,
            row_stride: dim,
            state_cache: cache,
            state_cache_buf: &mut cache_buf,
            state_block_idx: &[0],
            compressed_batch_mapping: &[0, 4],
            cu_seqlens_q: &[0, 2],
            cu_seqlens_k: &[0, 2],
            cu_compressed_seqlens_q: &[0, 1],
            mirror_cp_reverse_index: None,
            kv_compressed: &mut kv,
            compress_ratio: 1,
        })
        .expect_err("a mapping entry past num_seqs must be rejected");
        assert!(err.contains("compressed_batch_mapping"), "unexpected error: {err}");
        assert_eq!(cache_buf, before, "a rejected call wrote the state cache");

        // qlen > klen would make the window start negative
        let err = compress_and_update_state_prefill(PrefillCall {
            score: &score,
            latent: &latent,
            row_stride: dim,
            state_cache: cache,
            state_cache_buf: &mut cache_buf,
            state_block_idx: &[0],
            compressed_batch_mapping: &[0, 0],
            cu_seqlens_q: &[0, 2],
            cu_seqlens_k: &[0, 1],
            cu_compressed_seqlens_q: &[0, 1],
            mirror_cp_reverse_index: None,
            kv_compressed: &mut kv,
            compress_ratio: 1,
        })
        .expect_err("qlen > klen must be rejected");
        assert!(err.contains("qlen"), "unexpected error: {err}");
        assert_eq!(kv, vec![BF16_SENTINEL; 2 * dim]);
    }

    // --- d41f_compress_and_update_state_decode ---------------------------

    #[test]
    fn compress_decode_full_window_averages_the_ring_buffer() {
        // klen 4 with CR 2: context_lens % 2 == 0, so the window [2,4) is read
        // after the token itself was stored at page 3. Page 2 is seeded with
        // score 0 / latent 1, the row carries score 0 / latent 3, so the average
        // is exactly 2.
        let dim = 2usize;
        let cache = StateCache::dense(1, 4, dim);
        let mut cache_buf = seeded_cache(cache);
        let score = [0.0f32, 0.0];
        let latent = [3.0f32, 3.0];
        let mut kv = vec![BF16_SENTINEL; dim];
        compress_and_update_state_decode(DecodeCall {
            score: &score,
            latent: &latent,
            row_stride: dim,
            state_cache: cache,
            state_cache_buf: &mut cache_buf,
            state_block_idx: &[0],
            context_lens: &[4],
            kv_compressed: &mut kv,
            compress_ratio: 2,
        })
        .expect("decode");

        assert_eq!(kv[0], bf16(2.0), "0.5*1.0 + 0.5*3.0");
        assert_eq!(kv[1], bf16(2.5), "0.5*2.0 + 0.5*3.0");
        assert_eq!(cache_buf[3 * 2 * dim], 0.0, "the token is stored at page 3");
        assert_eq!(cache_buf[3 * 2 * dim + dim], 3.0);
    }

    #[test]
    fn compress_decode_zero_fills_a_partial_window() {
        // klen 3 with CR 2 leaves the window incomplete: the kernel zero-fills
        // the row instead of averaging, and still stores the token at page 2.
        let dim = 2usize;
        let cache = StateCache::dense(1, 4, dim);
        let mut cache_buf = seeded_cache(cache);
        let before = cache_buf.clone();
        let score = [0.0f32, 0.0];
        let latent = [3.0f32, 3.0];
        let mut kv = vec![BF16_SENTINEL; dim];
        compress_and_update_state_decode(DecodeCall {
            score: &score,
            latent: &latent,
            row_stride: dim,
            state_cache: cache,
            state_cache_buf: &mut cache_buf,
            state_block_idx: &[0],
            context_lens: &[3],
            kv_compressed: &mut kv,
            compress_ratio: 2,
        })
        .expect("decode");

        assert_eq!(kv, vec![0u16; dim], "an incomplete window writes zeros");
        assert_eq!(cache_buf[2 * 2 * dim], 0.0);
        assert_eq!(cache_buf[2 * 2 * dim + dim], 3.0);
        // pages 0, 1 and 3 keep their seeds
        assert_eq!(cache_buf[0], before[0]);
        assert_eq!(cache_buf[3 * 2 * dim + dim], before[3 * 2 * dim + dim]);
    }

    #[test]
    fn compress_decode_rejects_a_zero_context_len() {
        let dim = 2usize;
        let cache = StateCache::dense(1, 4, dim);
        let mut cache_buf = seeded_cache(cache);
        let before = cache_buf.clone();
        let score = [0.0f32, 0.0];
        let latent = [3.0f32, 3.0];
        let mut kv = vec![BF16_SENTINEL; dim];
        let err = compress_and_update_state_decode(DecodeCall {
            score: &score,
            latent: &latent,
            row_stride: dim,
            state_cache: cache,
            state_cache_buf: &mut cache_buf,
            state_block_idx: &[0],
            context_lens: &[0],
            kv_compressed: &mut kv,
            compress_ratio: 2,
        })
        .expect_err("klen 0 would wrap the uint32 cast");
        assert!(err.contains("context_lens"), "unexpected error: {err}");
        assert_eq!(kv, vec![BF16_SENTINEL; dim]);
        assert_eq!(cache_buf, before, "a rejected call wrote the state cache");
    }

    // --- compress.py scheduling helpers ----------------------------------

    #[test]
    fn compress_num_threads_matches_the_upstream_heuristic() {
        // next_power_of_2(ceil(1024/16)) = 64, already a full warp
        assert_eq!(compress_num_threads(1024, 16, 128).expect("threads"), 64);
        // a tiny tile still gets one warp
        assert_eq!(compress_num_threads(1, 16, 128).expect("threads"), 32);
        // and the cap wins over the natural size
        assert_eq!(compress_num_threads(4096, 16, 128).expect("threads"), 128);
        assert_eq!(compress_num_threads(256, 16, 256).expect("threads"), 32);
        assert!(compress_num_threads(16, 0, 128).is_err());
        assert!(compress_num_threads(-1, 16, 128).is_err());
    }

    #[test]
    fn compress_dim_block_matches_the_upstream_heuristic() {
        // gcd(128, 4096/2) = 128, one dim block, threads for 256 elements at 16
        // per thread (16 -> one warp)
        let out = compress_compute_dim_block(2, 128, 16, 256).expect("dim block");
        assert_eq!(out.dim_block, 128);
        assert_eq!(out.num_dim_blocks, 1);
        assert_eq!(out.threads, 32);
        // gcd(96, 4096) = 32, three blocks, threads for 96 elements (next pow2 of
        // 6 is 8 -> one warp)
        let out = compress_compute_dim_block(1, 96, 16, 256).expect("dim block");
        assert_eq!(out.dim_block, 32);
        assert_eq!(out.num_dim_blocks, 3);
        assert_eq!(out.threads, 32);
        assert!(compress_compute_dim_block(3, 128, 16, 256).is_err());
        assert!(compress_compute_dim_block(2, 0, 16, 256).is_err());
    }
}

/// CUDA-vs-reference parity harness for the four "quant" entries.
///
/// Each test builds deterministic host inputs, runs the host reference (the
/// oracle), then runs the dispatching entry on device copies of the same inputs
/// and compares every output byte for byte. `#[ignore]` because they need an
/// SM100 device; the sandbox and the CPU-only host build never run them.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::*;
    use crate::d41f_lib::{CAST_BLOCK_K, ELEM_ROUND_RNE, SF_PACKED_UE8M0, SF_ROUND_POW2};
    use crate::w4a_meta::first_differing_byte;
    use core::ffi::c_void;

    /// Sentinels that can never be a value these entries produce (same bytes as
    /// the sibling `tests` module's; private here because the two modules are
    /// siblings, not parent and child).
    const BF16_SENTINEL: u16 = 0xAAAA;
    const BYTE_SENTINEL: u8 = 0x5A;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn d41f_cuda_ops_active() -> u32;
        fn d41f_cuda_w4b_quant_dflash_variant_count() -> i32;
        fn d41f_cuda_w4b_quant_dflash_last_variant() -> *const core::ffi::c_char;
        fn d41f_cuda_w4b_quant_dflash_kernel_count() -> i32;
        fn d41f_cuda_w4b_quant_dflash_kernel_name(index: i32) -> *const core::ffi::c_char;
        fn d41f_cuda_w4b_quant_dflash_kernel_threads(index: i32) -> i32;
        fn d41f_cuda_w4b_quant_dflash_kernel_smem(index: i32) -> i32;
        fn d41f_cuda_w4b_quant_dflash_kernel_blk_m(index: i32) -> i32;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;

    pub(super) struct Dev {
        pub ptr: *mut c_void,
        pub bytes: usize,
    }

    impl Dev {
        pub fn new(bytes: usize) -> Dev {
            assert!(bytes > 0, "cudaMalloc: a zero-byte buffer has no valid element");
            assert_eq!(bytes % 4, 0, "cudaMalloc({bytes}): sizes are element multiples");
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { cudaMalloc(&mut ptr, bytes) };
            assert_eq!(rc, 0, "cudaMalloc({bytes} bytes)");
            assert!(!ptr.is_null(), "cudaMalloc({bytes} bytes) returned null");
            Dev { ptr, bytes }
        }
        pub fn put(&self, src: &[u8]) {
            assert!(
                src.len() <= self.bytes,
                "put {} bytes into a {} byte buffer",
                src.len(),
                self.bytes
            );
            let rc = unsafe { cudaMemcpy(self.ptr, src.as_ptr().cast(), src.len(), H2D) };
            assert_eq!(rc, 0, "cudaMemcpy H2D ({} bytes)", src.len());
        }
        pub fn get(&self, dst: &mut [u8]) {
            assert_eq!(
                dst.len(),
                self.bytes,
                "get into {} bytes from a {} byte buffer",
                dst.len(),
                self.bytes
            );
            let rc = unsafe { cudaMemcpy(dst.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) };
            assert_eq!(rc, 0, "cudaMemcpy D2H ({} bytes)", self.bytes);
        }
    }

    impl Drop for Dev {
        fn drop(&mut self) {
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }

    pub(super) fn bytes_of<T: Copy>(values: &[T]) -> Vec<u8> {
        unsafe {
            core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values))
                .to_vec()
        }
    }

    pub(super) fn assert_same(what: &str, reference: &[u8], candidate: &[u8]) {
        assert_eq!(
            first_differing_byte(reference, candidate),
            None,
            "{what}: first differing byte at {:?}",
            first_differing_byte(reference, candidate)
        );
    }

    fn assert_cuda_path() {
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { d41f_cuda_w4b_quant_dflash_variant_count() },
            17,
            "the launcher binds 17 variants of the quant + dflash groups"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_w4b_quant_dflash_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    fn t1(ptr: *mut c_void, len: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype,
        }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, stride: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [stride, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }

    fn t3(ptr: *mut c_void, d0: i64, d1: i64, d2: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [d0, d1, d2, 0],
            stride: [d1 * d2, d2, 1, 0],
            ndim: 3,
            dtype,
        }
    }

    fn t4(ptr: *mut c_void, shape: [i64; 4], stride: [i64; 4], dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape,
            stride,
            ndim: 4,
            dtype,
        }
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        bytes_of(values)
    }

    const BF16_ONE: u16 = 0x3F80;
    const BF16_HALF: u16 = 0x3F00;
    const BF16_QTR: u16 = 0x3E80;
    const BF16_TWO: u16 = 0x4000;
    const BF16_ZERO: u16 = 0x0000;

    /// 4096 channel weights: four values per 128-channel group, so every group's
    /// amax is the same and the fp8 bytes spread over the grid.
    fn norm_weights() -> Vec<u16> {
        let mut w = vec![BF16_ONE; 4096];
        for g in 0..32 {
            for c in 0..128 {
                w[g * 128 + c] = match c % 4 {
                    0 => BF16_ONE,
                    1 => 0x3F40, // 0.75
                    2 => BF16_HALF,
                    _ => BF16_QTR,
                };
            }
        }
        w
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn norm_bf16_resid_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        // variant 0: batch 2 x seqlen 3 x d 4096, residual add, bf16 out.
        let batch = 2usize;
        let seqlen = 3usize;
        let x = vec![BF16_TWO; batch * seqlen * 4096];
        let w = norm_weights();
        let residual = vec![BF16_ZERO; batch * seqlen * 4096];
        let mut ref_y = vec![0x7f7fu16; batch * seqlen * 4096];
        let mut ref_ro = vec![0x7f7fu16; batch * seqlen * 4096];
        let args = NormArgsAbi {
            flags: norm_flags::HAS_RESIDUAL,
            xdim: 3,
            num_per_channels: 1,
            shared_sf_block_m: 0,
            reduce_dtype: dtype::F32,
            eps: 1e-6,
            out_scale: 1.0,
        };
        let ref_rc = unsafe {
            ffi::d41f_norm_ref(
                &t3(x.as_ptr() as *mut c_void, 2, 3, 4096, dtype::BF16),
                &mut t3(ref_y.as_mut_ptr().cast(), 2, 3, 4096, dtype::BF16),
                &t1(w.as_ptr() as *mut c_void, 4096, dtype::BF16),
                &t3(residual.as_ptr() as *mut c_void, 2, 3, 4096, dtype::BF16),
                &mut t3(ref_ro.as_mut_ptr().cast(), 2, 3, 4096, dtype::BF16),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                &args,
                crate::stream::entry_or_refuse("d41f_norm_ref"),
            )
        };
        assert_eq!(ref_rc, 0, "reference rejected the fixture");

        let start_y = bytes_of(&ref_y.clone());
        let d_x = Dev::new(bytes_of(&x).len());
        d_x.put(&bytes_of(&x));
        let d_w = Dev::new(bytes_of(&w).len());
        d_w.put(&bytes_of(&w));
        let d_r = Dev::new(bytes_of(&residual).len());
        d_r.put(&bytes_of(&residual));
        let d_y = Dev::new(start_y.len());
        d_y.put(&start_y);
        let d_ro = Dev::new(bytes_of(&ref_ro.clone()).len());
        d_ro.put(&bytes_of(&ref_ro.clone()));

        let rc = unsafe {
            ffi::d41f_norm(
                &t3(d_x.ptr, 2, 3, 4096, dtype::BF16),
                &mut t3(d_y.ptr, 2, 3, 4096, dtype::BF16),
                &t1(d_w.ptr, 4096, dtype::BF16),
                &t3(d_r.ptr, 2, 3, 4096, dtype::BF16),
                &mut t3(d_ro.ptr, 2, 3, 4096, dtype::BF16),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                &args,
                crate::stream::entry_or_refuse("d41f_norm"),
            )
        };
        assert_eq!(rc, 0, "cuda entry rejected the fixture");
        assert_variant("norm_tl/bf16_resid");
        let mut got_y = vec![0u8; d_y.bytes];
        d_y.get(&mut got_y);
        let mut got_ro = vec![0u8; d_ro.bytes];
        d_ro.get(&mut got_ro);
        assert_same("norm y", &bytes_of(&ref_y), &got_y);
        assert_same("norm residual_out", &bytes_of(&ref_ro), &got_ro);
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn norm_fp8_ue8m0_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        // variant 1: batch 1 x seqlen 3 (a pad row in the sf plane), d 4096,
        // fp8 cast with packed ue8m0 scale factors, y_origin returned.
        let seqlen = 3usize;
        let x = vec![BF16_TWO; seqlen * 4096];
        let w = norm_weights();
        let residual = vec![BF16_ZERO; seqlen * 4096];
        let mut ref_y = vec![0x7fu8; seqlen * 4096];
        let mut ref_origin = vec![0x7f7fu16; seqlen * 4096];
        let mut ref_ro = vec![0x7f7fu16; seqlen * 4096];
        let row = 4 * 4; // align(seqlen,4) rows x 4 bytes
        let ads = 8i64;
        let mut ref_sf = vec![0xA5u8; (ads * row) as usize];
        let sf_stride = [ads * row, 4, row, 1];
        let args = NormArgsAbi {
            flags: norm_flags::HAS_RESIDUAL
                | norm_flags::DO_FP8_CAST
                | norm_flags::TMA_ALIGNED_SF
                | norm_flags::ROUND_SF
                | norm_flags::PACKED_UE8M0
                | norm_flags::RETURN_ORIGIN,
            xdim: 2,
            num_per_channels: 128,
            shared_sf_block_m: 0,
            reduce_dtype: dtype::F32,
            eps: 1e-6,
            out_scale: 1.0,
        };
        let ref_rc = unsafe {
            ffi::d41f_norm_ref(
                &t3(x.as_ptr() as *mut c_void, 1, 3, 4096, dtype::BF16),
                &mut t3(ref_y.as_mut_ptr().cast(), 1, 3, 4096, dtype::FP8_E4M3),
                &t1(w.as_ptr() as *mut c_void, 4096, dtype::BF16),
                &t3(residual.as_ptr() as *mut c_void, 1, 3, 4096, dtype::BF16),
                &mut t3(ref_ro.as_mut_ptr().cast(), 1, 3, 4096, dtype::BF16),
                &mut t4(ref_sf.as_mut_ptr().cast(), [1, 3, ads, 4], sf_stride, dtype::U8),
                core::ptr::null_mut(),
                &mut t3(ref_origin.as_mut_ptr().cast(), 1, 3, 4096, dtype::BF16),
                &args,
                crate::stream::entry_or_refuse("d41f_norm_ref"),
            )
        };
        assert_eq!(ref_rc, 0, "reference rejected the fixture");

        let d_x = Dev::new(bytes_of(&x).len());
        d_x.put(&bytes_of(&x));
        let d_w = Dev::new(bytes_of(&w).len());
        d_w.put(&bytes_of(&w));
        let d_r = Dev::new(bytes_of(&residual).len());
        d_r.put(&bytes_of(&residual));
        let d_y = Dev::new(ref_y.len());
        d_y.put(&vec![0x7fu8; ref_y.len()]);
        let d_origin = Dev::new(bytes_of(&ref_origin).len());
        d_origin.put(&bytes_of(&ref_origin.clone()));
        let d_ro = Dev::new(bytes_of(&ref_ro).len());
        d_ro.put(&bytes_of(&ref_ro.clone()));
        let d_sf = Dev::new(ref_sf.len());
        d_sf.put(&vec![0xA5u8; ref_sf.len()]);

        let rc = unsafe {
            ffi::d41f_norm(
                &t3(d_x.ptr, 1, 3, 4096, dtype::BF16),
                &mut t3(d_y.ptr, 1, 3, 4096, dtype::FP8_E4M3),
                &t1(d_w.ptr, 4096, dtype::BF16),
                &t3(d_r.ptr, 1, 3, 4096, dtype::BF16),
                &mut t3(d_ro.ptr, 1, 3, 4096, dtype::BF16),
                &mut t4(d_sf.ptr, [1, 3, ads, 4], sf_stride, dtype::U8),
                core::ptr::null_mut(),
                &mut t3(d_origin.ptr, 1, 3, 4096, dtype::BF16),
                &args,
                crate::stream::entry_or_refuse("d41f_norm"),
            )
        };
        assert_eq!(rc, 0, "cuda entry rejected the fixture");
        assert_variant("norm_tl/fp8_ue8m0_sf");
        let mut got_y = vec![0u8; d_y.bytes];
        d_y.get(&mut got_y);
        let mut got_sf = vec![0u8; d_sf.bytes];
        d_sf.get(&mut got_sf);
        let mut got_origin = vec![0u8; d_origin.bytes];
        d_origin.get(&mut got_origin);
        let mut got_ro = vec![0u8; d_ro.bytes];
        d_ro.get(&mut got_ro);
        assert_same("norm fp8 y", &ref_y, &got_y);
        assert_same("norm fp8 sf", &ref_sf, &got_sf);
        assert_same("norm fp8 y_origin", &bytes_of(&ref_origin), &got_origin);
        assert_same("norm fp8 residual_out", &bytes_of(&ref_ro), &got_ro);
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn norm_fused_origin_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        // The fused call's device twin: the one fused call (`flags 58`, npc 32, row-major
        // packed sf, RETURN_ORIGIN) against the reference-side three calls - the
        // plain bf16 norm, then the host fp8 cast of those bytes. The shapes are
        // the prefill's real ones (512 and 1024 rows at hidden 5120, 1280-wide
        // q_a) plus 1 and 3 rows, the row counts below the col-major 4-row
        // alignment, so a store that assumed padding is caught.
        for (n, d) in [(1usize, 5120usize), (3, 1280), (512, 1280), (512, 5120), (1024, 5120)]
        {
            let ds = d / CAST_BLOCK_K;
            let x: Vec<u16> = (0..n)
                .flat_map(|row| (0..d).map(move |j| tests::norm_sweep_value(row, j, d)))
                .collect();
            let w = tests::norm_sweep_weights(d);

            // Reference arm: the plain norm, then the host cast on its bytes.
            let mut y_old = vec![BF16_SENTINEL; n * d];
            let plain = NormArgsAbi {
                flags: 0,
                xdim: 2,
                num_per_channels: 0,
                shared_sf_block_m: 0,
                reduce_dtype: dtype::F32,
                eps: 1e-20,
                out_scale: 1.0,
            };
            let rc = unsafe {
                ffi::d41f_norm_ref(
                    &t3(x.as_ptr() as *mut c_void, 1, n as i64, d as i64, dtype::BF16),
                    &mut t3(y_old.as_mut_ptr().cast(), 1, n as i64, d as i64, dtype::BF16),
                    &t1(w.as_ptr() as *mut c_void, d as i64, dtype::BF16),
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    &plain,
                    crate::stream::entry_or_refuse("d41f_norm_ref"),
                )
            };
            assert_eq!(rc, 0, "reference plain norm rejected n={n} d={d}");
            let mut fp8_old = vec![BYTE_SENTINEL; n * d];
            let mut sf_old = vec![BYTE_SENTINEL; n * ds];
            let src = t2(y_old.as_mut_ptr().cast(), n as i64, d as i64, d as i64, dtype::BF16);
            let mut dst =
                t2(fp8_old.as_mut_ptr().cast(), n as i64, d as i64, d as i64, dtype::FP8_E4M3);
            let mut sf_t =
                t2(sf_old.as_mut_ptr().cast(), n as i64, ds as i64, ds as i64, dtype::U8);
            crate::d41f_lib::cast_fp8_block_tensors(
                &src,
                &mut dst,
                &mut sf_t,
                CAST_BLOCK_K as i32,
                SF_ROUND_POW2,
                ELEM_ROUND_RNE,
                SF_PACKED_UE8M0,
            )
            .expect("host cast of the reference norm's bytes");

            // Device arm: one call, all three outputs.
            let d_x = Dev::new(bytes_of(&x).len());
            d_x.put(&bytes_of(&x));
            let d_w = Dev::new(bytes_of(&w).len());
            d_w.put(&bytes_of(&w));
            let d_y = Dev::new(n * d);
            d_y.put(&vec![BYTE_SENTINEL; n * d]);
            let d_sf = Dev::new(n * ds);
            d_sf.put(&vec![BYTE_SENTINEL; n * ds]);
            let d_origin = Dev::new(n * d * 2);
            d_origin.put(&bytes_of(&vec![BF16_SENTINEL; n * d]));
            let fused = NormArgsAbi {
                flags: norm_flags::DO_FP8_CAST
                    | norm_flags::ROUND_SF
                    | norm_flags::PACKED_UE8M0
                    | norm_flags::RETURN_ORIGIN,
                xdim: 2,
                num_per_channels: CAST_BLOCK_K as i32,
                shared_sf_block_m: 0,
                reduce_dtype: dtype::F32,
                eps: 1e-20,
                out_scale: 1.0,
            };
            let rc = unsafe {
                ffi::d41f_norm(
                    &t3(d_x.ptr, 1, n as i64, d as i64, dtype::BF16),
                    &mut t3(d_y.ptr, 1, n as i64, d as i64, dtype::FP8_E4M3),
                    &t1(d_w.ptr, d as i64, dtype::BF16),
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    &mut t3(d_sf.ptr, 1, n as i64, ds as i64, dtype::U8),
                    core::ptr::null_mut(),
                    &mut t3(d_origin.ptr, 1, n as i64, d as i64, dtype::BF16),
                    &fused,
                    crate::stream::entry_or_refuse("d41f_norm"),
                )
            };
            assert_eq!(rc, 0, "cuda fused norm rejected n={n} d={d}: {}", crate::last_error());
            assert_variant(if d == 5120 {
                "norm_tl/d5120_fp8_ue8m0_npc32_rm_origin"
            } else {
                "norm_tl/d1280_fp8_ue8m0_npc32_rm_origin"
            });
            let mut got_fp8 = vec![0u8; d_y.bytes];
            d_y.get(&mut got_fp8);
            let mut got_sf = vec![0u8; d_sf.bytes];
            d_sf.get(&mut got_sf);
            let mut got_origin = vec![0u8; d_origin.bytes];
            d_origin.get(&mut got_origin);
            assert_same(&format!("norm fused fp8 n={n} d={d}"), &fp8_old, &got_fp8);
            assert_same(&format!("norm fused sf n={n} d={d}"), &sf_old, &got_sf);
            assert_same(
                &format!("norm fused y_origin n={n} d={d}"),
                &bytes_of(&y_old),
                &got_origin,
            );
        }
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn outlier_cuda_reports_the_same_thing_as_the_reference() {
        assert_cuda_path();
        assert_eq!(unsafe { d41f_cuda_w4b_quant_dflash_variant_count() }, 17);
        // bf16, max_abs 1e4, every element inside the open interval: no abort.
        let mut data = vec![0u16; 1500];
        for (i, v) in data.iter_mut().enumerate() {
            *v = 0x3F80u16.wrapping_add((i % 7) as u16);
        }
        let mut ref_report = OutlierReport::default();
        let ref_rc = unsafe {
            ffi::d41f_detect_outlier_and_abort_ref(
                &t1(data.as_ptr() as *mut c_void, 1500, dtype::BF16),
                4242,
                1.0e4,
                &mut ref_report,
                crate::stream::entry_or_refuse("d41f_detect_outlier_and_abort_ref"),
            )
        };
        assert_eq!(ref_rc, 0, "reference rejected the fixture");
        assert_eq!(ref_report.found, 0);
        let d = Dev::new(bytes_of(&data).len());
        d.put(&bytes_of(&data));
        let mut report = OutlierReport::default();
        let rc = unsafe {
            ffi::d41f_detect_outlier_and_abort(
                &t1(d.ptr, 1500, dtype::BF16),
                4242,
                1.0e4,
                &mut report,
                crate::stream::entry_or_refuse("d41f_detect_outlier_and_abort"),
            )
        };
        assert_eq!(rc, 0, "cuda entry rejected the fixture");
        assert_variant("detect_outlier_and_abort_tl/bf16_1e4");
        // The report is four fields in a 24-byte struct (offset is 8-byte aligned,
        // so four bytes after `reserved` are padding). Compare the fields the ABI
        // defines, byte-exactly: `value` through its bit pattern so -0.0/NaN
        // payloads are not folded by `==`, and the integer fields directly.
        assert_eq!(report.offset, ref_report.offset, "outlier report offset");
        assert_eq!(
            report.value.to_bits(),
            ref_report.value.to_bits(),
            "outlier report value bits"
        );
        assert_eq!(report.found, ref_report.found, "outlier report found");
        assert_eq!(report.reserved, ref_report.reserved, "outlier report reserved");
        // Both writers zero the destination first, so even the padding is defined
        // and the whole struct compares equal (this is what byte 20 used to be).
        assert_same(
            "outlier report bytes",
            &bytes_of(&[ref_report]),
            &bytes_of(&[report]),
        );
    }

    /// Shared fixture of the two compress entries: uniform scores inside every
    /// window (so the softmax weights are exactly 0.5) and small integer latents
    /// (so the weighted sum is exact in f32 and in bf16).
    struct CompressFixture {
        score: Vec<f32>,
        latent: Vec<f32>,
        total_q: usize,
    }

    fn compress_fixture(total_q: usize) -> CompressFixture {
        let mut score = vec![0.5f32; total_q * 128];
        let mut latent = vec![0.0f32; total_q * 128];
        for r in 0..total_q {
            for j in 0..128 {
                score[r * 128 + j] = 0.5;
                latent[r * 128 + j] = (r + j % 4) as f32;
            }
        }
        CompressFixture {
            score,
            latent,
            total_q,
        }
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn compress_prefill_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        let num_seqs = 2usize;
        let cache_size = 8usize;
        let slots = 2usize;
        let cu_q = [0i32, 4, 6];
        let cu_k = [0i32, 4, 6];
        let cu_c = [0i32, 2, 3];
        let mapping = [0i32, 0, 1];
        let block_idx = [0i32, 1];
        let total_q = 6usize;
        let total_c = 3usize;
        let fx = compress_fixture(total_q);
        assert_eq!(fx.total_q, total_q);
        let cache_len = slots * cache_size * 2 * 128;
        let init_cache = vec![0x7f7f7f7fu32 as f32; cache_len];
        let cache_stride = [
            (cache_size * 2 * 128) as i64,
            (2 * 128) as i64,
            128,
            1,
        ];

        for (ratio, has_index, variant) in
            [(1i32, 0i32, "compress_and_update_state_prefill_tl/r1_idx0"), (2, 0, "compress_and_update_state_prefill_tl/r2_idx0"), (2, 1, "compress_and_update_state_prefill_tl/r2_idx1")]
        {
            let mirror: Vec<i32> = (0..total_q as i32).rev().collect();
            let mirror_ptr = if has_index == 1 {
                mirror.as_ptr() as *mut c_void
            } else {
                core::ptr::null_mut()
            };
            let mirror_t = if has_index == 1 {
                t1(mirror_ptr, total_q as i64, dtype::I32)
            } else {
                t1(core::ptr::null_mut(), 0, dtype::I32)
            };
            let mut ref_cache = init_cache.clone();
            let mut ref_kv = vec![0x7f7fu16; total_c * 128];
            let ref_rc = unsafe {
                ffi::d41f_compress_and_update_state_prefill_ref(
                    &t2(fx.score.as_ptr() as *mut c_void, total_q as i64, 128, 128, dtype::F32),
                    &t2(fx.latent.as_ptr() as *mut c_void, total_q as i64, 128, 128, dtype::F32),
                    &mut t4(
                        ref_cache.as_mut_ptr().cast(),
                        [slots as i64, cache_size as i64, 2, 128],
                        cache_stride,
                        dtype::F32,
                    ),
                    &t1(block_idx.as_ptr() as *mut c_void, num_seqs as i64, dtype::I32),
                    &t1(mapping.as_ptr() as *mut c_void, total_c as i64, dtype::I32),
                    &t1(cu_q.as_ptr() as *mut c_void, 3, dtype::I32),
                    &t1(cu_k.as_ptr() as *mut c_void, 3, dtype::I32),
                    &t1(cu_c.as_ptr() as *mut c_void, 3, dtype::I32),
                    if has_index == 1 {
                        &mirror_t
                    } else {
                        core::ptr::null()
                    },
                    &mut t2(ref_kv.as_mut_ptr().cast(), total_c as i64, 128, 128, dtype::BF16),
                    ratio,
                    has_index,
                    crate::stream::entry_or_refuse("d41f_compress_and_update_state_prefill_ref"),
                )
            };
            assert_eq!(ref_rc, 0, "reference rejected the fixture (ratio {ratio})");

            let start_cache = bytes_of(&init_cache);
            let start_kv = bytes_of(&ref_kv.clone());
            let d_score = Dev::new(bytes_of(&fx.score).len());
            d_score.put(&bytes_of(&fx.score));
            let d_latent = Dev::new(bytes_of(&fx.latent).len());
            d_latent.put(&bytes_of(&fx.latent));
            let d_cache = Dev::new(start_cache.len());
            d_cache.put(&start_cache);
            let d_kv = Dev::new(start_kv.len());
            d_kv.put(&start_kv);
            let d_block = Dev::new(bytes_of(&block_idx).len());
            d_block.put(&bytes_of(&block_idx));
            let d_map = Dev::new(bytes_of(&mapping).len());
            d_map.put(&bytes_of(&mapping));
            let d_q = Dev::new(bytes_of(&cu_q).len());
            d_q.put(&bytes_of(&cu_q));
            let d_k = Dev::new(bytes_of(&cu_k).len());
            d_k.put(&bytes_of(&cu_k));
            let d_c = Dev::new(bytes_of(&cu_c).len());
            d_c.put(&bytes_of(&cu_c));
            let d_mirror = Dev::new(bytes_of(&mirror).len().max(4));
            d_mirror.put(&bytes_of(&mirror));

            let rc = unsafe {
                ffi::d41f_compress_and_update_state_prefill(
                    &t2(d_score.ptr, total_q as i64, 128, 128, dtype::F32),
                    &t2(d_latent.ptr, total_q as i64, 128, 128, dtype::F32),
                    &mut t4(
                        d_cache.ptr,
                        [slots as i64, cache_size as i64, 2, 128],
                        cache_stride,
                        dtype::F32,
                    ),
                    &t1(d_block.ptr, num_seqs as i64, dtype::I32),
                    &t1(d_map.ptr, total_c as i64, dtype::I32),
                    &t1(d_q.ptr, 3, dtype::I32),
                    &t1(d_k.ptr, 3, dtype::I32),
                    &t1(d_c.ptr, 3, dtype::I32),
                    if has_index == 1 {
                        &t1(d_mirror.ptr, total_q as i64, dtype::I32)
                    } else {
                        core::ptr::null()
                    },
                    &mut t2(d_kv.ptr, total_c as i64, 128, 128, dtype::BF16),
                    ratio,
                    has_index,
                    crate::stream::entry_or_refuse("d41f_compress_and_update_state_prefill"),
                )
            };
            assert_eq!(rc, 0, "cuda entry rejected the fixture (ratio {ratio})");
            assert_variant(variant);
            let mut got_kv = vec![0u8; d_kv.bytes];
            d_kv.get(&mut got_kv);
            let mut got_cache = vec![0u8; d_cache.bytes];
            d_cache.get(&mut got_cache);
            assert_same("compress prefill kv_compressed", &bytes_of(&ref_kv), &got_kv);
            assert_same("compress prefill state_cache", &bytes_of(&ref_cache), &got_cache);
        }
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn compress_decode_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        let total_q = 4usize;
        let cache_size = 8usize;
        let slots = 2usize;
        let fx = compress_fixture(total_q);
        assert_eq!(fx.total_q, total_q);
        let block_idx = [0i32, 1, 0, 1];
        let context_lens = [1i32, 2, 3, 4];
        let cache_len = slots * cache_size * 2 * 128;
        let init_cache = vec![0x7f7f7f7fu32 as f32; cache_len];
        let cache_stride = [(cache_size * 2 * 128) as i64, (2 * 128) as i64, 128, 1];

        for (ratio, variant) in [
            (1i32, "compress_and_update_state_decode_tl/r1"),
            (2, "compress_and_update_state_decode_tl/r2"),
        ] {
            let mut ref_cache = init_cache.clone();
            let mut ref_kv = vec![0x7f7fu16; total_q * 128];
            let ref_rc = unsafe {
                ffi::d41f_compress_and_update_state_decode_ref(
                    &t2(fx.score.as_ptr() as *mut c_void, total_q as i64, 128, 128, dtype::F32),
                    &t2(fx.latent.as_ptr() as *mut c_void, total_q as i64, 128, 128, dtype::F32),
                    &mut t4(
                        ref_cache.as_mut_ptr().cast(),
                        [slots as i64, cache_size as i64, 2, 128],
                        cache_stride,
                        dtype::F32,
                    ),
                    &t1(block_idx.as_ptr() as *mut c_void, total_q as i64, dtype::I32),
                    &t1(context_lens.as_ptr() as *mut c_void, total_q as i64, dtype::I32),
                    &mut t2(ref_kv.as_mut_ptr().cast(), total_q as i64, 128, 128, dtype::BF16),
                    ratio,
                    crate::stream::entry_or_refuse("d41f_compress_and_update_state_decode_ref"),
                )
            };
            assert_eq!(ref_rc, 0, "reference rejected the fixture (ratio {ratio})");

            let start_cache = bytes_of(&init_cache);
            let start_kv = bytes_of(&ref_kv.clone());
            let d_score = Dev::new(bytes_of(&fx.score).len());
            d_score.put(&bytes_of(&fx.score));
            let d_latent = Dev::new(bytes_of(&fx.latent).len());
            d_latent.put(&bytes_of(&fx.latent));
            let d_cache = Dev::new(start_cache.len());
            d_cache.put(&start_cache);
            let d_kv = Dev::new(start_kv.len());
            d_kv.put(&start_kv);
            let d_block = Dev::new(bytes_of(&block_idx).len());
            d_block.put(&bytes_of(&block_idx));
            let d_lens = Dev::new(bytes_of(&context_lens).len());
            d_lens.put(&bytes_of(&context_lens));

            let rc = unsafe {
                ffi::d41f_compress_and_update_state_decode(
                    &t2(d_score.ptr, total_q as i64, 128, 128, dtype::F32),
                    &t2(d_latent.ptr, total_q as i64, 128, 128, dtype::F32),
                    &mut t4(
                        d_cache.ptr,
                        [slots as i64, cache_size as i64, 2, 128],
                        cache_stride,
                        dtype::F32,
                    ),
                    &t1(d_block.ptr, total_q as i64, dtype::I32),
                    &t1(d_lens.ptr, total_q as i64, dtype::I32),
                    &mut t2(d_kv.ptr, total_q as i64, 128, 128, dtype::BF16),
                    ratio,
                    crate::stream::entry_or_refuse("d41f_compress_and_update_state_decode"),
                )
            };
            assert_eq!(rc, 0, "cuda entry rejected the fixture (ratio {ratio})");
            assert_variant(variant);
            let mut got_kv = vec![0u8; d_kv.bytes];
            d_kv.get(&mut got_kv);
            let mut got_cache = vec![0u8; d_cache.bytes];
            d_cache.get(&mut got_cache);
            assert_same("compress decode kv_compressed", &bytes_of(&ref_kv), &got_kv);
            assert_same("compress decode state_cache", &bytes_of(&ref_cache), &got_cache);
        }
    }

    /// The layer's flag-0 (plain) and flag-30 (cast without residual/origin)
    /// spellings at d = 5120, including the npc-32 scale-factor plane (ds = 160,
    /// ads = 40 - the formula that used to be hardcoded to npc 128).
    ///
    /// The fixture is exact by construction: `eps = 1e-20` is below the f32
    /// spacing of `var = 4`, so `rstd` is exactly 0.5 on both sides, and with
    /// `x = 2`, `w = 1` every product is exactly 1.0.
    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn norm_plain_and_cast_nr_5120_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        let seqlen = 3usize;
        let d = 5120usize;
        // flags 0: no residual, no scale factors.
        for (xdim, batch, variant) in [
            (2i32, 1usize, "norm_tl/d5120_bf16_plain_x2"),
            (3, 2, "norm_tl/d5120_bf16_plain_x3"),
        ] {
            let x = vec![BF16_TWO; batch * seqlen * d];
            let w = vec![BF16_ONE; d];
            let mut ref_y = vec![0x7f7fu16; batch * seqlen * d];
            let args = NormArgsAbi {
                flags: 0,
                xdim,
                num_per_channels: 1,
                shared_sf_block_m: 0,
                reduce_dtype: dtype::F32,
                eps: 1e-20,
                out_scale: 1.0,
            };
            let ref_rc = unsafe {
                ffi::d41f_norm_ref(
                    &t3(x.as_ptr() as *mut c_void, batch as i64, seqlen as i64, d as i64, dtype::BF16),
                    &mut t3(ref_y.as_mut_ptr().cast(), batch as i64, seqlen as i64, d as i64, dtype::BF16),
                    &t1(w.as_ptr() as *mut c_void, d as i64, dtype::BF16),
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    &args,
                    crate::stream::entry_or_refuse("d41f_norm_ref"),
                )
            };
            assert_eq!(ref_rc, 0, "reference rejected the plain fixture ({variant})");
            let d_x = Dev::new(bytes_of(&x).len());
            d_x.put(&bytes_of(&x));
            let d_w = Dev::new(bytes_of(&w).len());
            d_w.put(&bytes_of(&w));
            let start = bytes_of(&ref_y.clone());
            let d_y = Dev::new(start.len());
            d_y.put(&start);
            let rc = unsafe {
                ffi::d41f_norm(
                    &t3(d_x.ptr, batch as i64, seqlen as i64, d as i64, dtype::BF16),
                    &mut t3(d_y.ptr, batch as i64, seqlen as i64, d as i64, dtype::BF16),
                    &t1(d_w.ptr, d as i64, dtype::BF16),
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    &args,
                    crate::stream::entry_or_refuse("d41f_norm"),
                )
            };
            assert_eq!(rc, 0, "cuda entry rejected the plain fixture ({variant})");
            assert_variant(variant);
            let mut got = vec![0u8; d_y.bytes];
            d_y.get(&mut got);
            assert_same(&format!("norm plain y ({variant})"), &bytes_of(&ref_y), &got);
        }

        // flags 30: cast + packed ue8m0 scale factors, no residual, no y_origin.
        for (npc, ads, variant) in [
            (128i32, 10i64, "norm_tl/d5120_fp8_ue8m0_npc128_nr"),
            (32, 40, "norm_tl/d5120_fp8_ue8m0_npc32"),
        ] {
            let x = vec![BF16_TWO; seqlen * d];
            let w = vec![BF16_ONE; d];
            let row = 4 * 4; // align(seqlen, 4) rows of four ue8m0 bytes
            let sf_stride = [ads * row, 4, row, 1];
            let mut ref_y = vec![0x7fu8; seqlen * d];
            let mut ref_sf = vec![0xA5u8; (ads * row) as usize];
            let args = NormArgsAbi {
                flags: norm_flags::DO_FP8_CAST
                    | norm_flags::TMA_ALIGNED_SF
                    | norm_flags::ROUND_SF
                    | norm_flags::PACKED_UE8M0,
                xdim: 2,
                num_per_channels: npc,
                shared_sf_block_m: 0,
                reduce_dtype: dtype::F32,
                eps: 1e-20,
                out_scale: 1.0,
            };
            let ref_rc = unsafe {
                ffi::d41f_norm_ref(
                    &t3(x.as_ptr() as *mut c_void, 1, seqlen as i64, d as i64, dtype::BF16),
                    &mut t3(ref_y.as_mut_ptr().cast(), 1, seqlen as i64, d as i64, dtype::FP8_E4M3),
                    &t1(w.as_ptr() as *mut c_void, d as i64, dtype::BF16),
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    &mut t4(ref_sf.as_mut_ptr().cast(), [1, seqlen as i64, ads, 4], sf_stride, dtype::U8),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    &args,
                    crate::stream::entry_or_refuse("d41f_norm_ref"),
                )
            };
            assert_eq!(ref_rc, 0, "reference rejected the cast fixture ({variant})");
            let d_x = Dev::new(bytes_of(&x).len());
            d_x.put(&bytes_of(&x));
            let d_w = Dev::new(bytes_of(&w).len());
            d_w.put(&bytes_of(&w));
            let d_y = Dev::new(ref_y.len());
            d_y.put(&vec![0x7fu8; ref_y.len()]);
            let d_sf = Dev::new(ref_sf.len());
            d_sf.put(&vec![0xA5u8; ref_sf.len()]);
            let rc = unsafe {
                ffi::d41f_norm(
                    &t3(d_x.ptr, 1, seqlen as i64, d as i64, dtype::BF16),
                    &mut t3(d_y.ptr, 1, seqlen as i64, d as i64, dtype::FP8_E4M3),
                    &t1(d_w.ptr, d as i64, dtype::BF16),
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    &mut t4(d_sf.ptr, [1, seqlen as i64, ads, 4], sf_stride, dtype::U8),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    &args,
                    crate::stream::entry_or_refuse("d41f_norm"),
                )
            };
            assert_eq!(rc, 0, "cuda entry rejected the cast fixture ({variant})");
            assert_variant(variant);
            let mut got_y = vec![0u8; d_y.bytes];
            d_y.get(&mut got_y);
            let mut got_sf = vec![0u8; d_sf.bytes];
            d_sf.get(&mut got_sf);
            assert_same(&format!("norm cast-nr y ({variant})"), &ref_y, &got_y);
            assert_same(&format!("norm cast-nr sf ({variant})"), &ref_sf, &got_sf);
        }
    }

    #[test]
    fn the_parity_comparator_catches_a_mutated_element() {
        // Not a GPU test: it proves the byte comparator the harness above uses
        // actually reports a difference, so a green parity run means "identical",
        // not "the comparison was vacuous". The third case is the one that
        // matters for the compress entries: a single flipped bit in one bf16
        // element of one row must be caught, not smoothed over.
        let reference = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let mut candidate = reference.clone();
        assert_eq!(first_differing_byte(&reference, &candidate), None);
        candidate[9] ^= 0x01;
        assert_eq!(first_differing_byte(&reference, &candidate), Some(9));

        let mut bf16_rows = vec![0x3F80u16; 3 * 128];
        let reference = bytes_of(&bf16_rows);
        bf16_rows[2 * 128 + 5] ^= 0x0080;
        let candidate = bytes_of(&bf16_rows);
        assert_eq!(
            first_differing_byte(&reference, &candidate),
            Some((2 * 128 + 5) * 2),
            "a mutated bf16 element is reported at its first byte"
        );

        let mut shorter = reference.clone();
        shorter.pop();
        assert_eq!(
            first_differing_byte(&reference, &shorter),
            Some(reference.len() - 1)
        );
        assert_eq!(first_differing_byte(&[], &[]), None);
        assert_eq!(first_differing_byte(&[0u8], &[0u8, 0u8]), Some(1));
    }

    /// The `(variant directory, kernel symbol)` pairs of `kLaunches`, in launch
    /// order. A drift between this list and the launcher table fails the test.
    /// The directory is relative to `vendor/TileLang/kernels` and carries its
    /// batch (`w4bcd/` for the earlier variants, `w6norm/` for the 5120 norm
    /// pair), so the gate covers both exports.
    const LAUNCH_ORDER: [(&str, &str); 30] = [
        ("w4bcd/norm_tl/bf16_resid", "_norm_kernel"),
        ("w4bcd/norm_tl/fp8_ue8m0_sf", "_norm_kernel"),
        ("w4bcd/detect_outlier_and_abort_tl/bf16_1e4", "_detect_outlier_and_abort_kernel"),
        ("w4bcd/compress_and_update_state_prefill_tl/r1_idx0", "_compress_and_update_state_prefill_kernel"),
        ("w4bcd/compress_and_update_state_prefill_tl/r1_idx0", "_compress_and_update_state_prefill_kernel_1"),
        ("w4bcd/compress_and_update_state_prefill_tl/r2_idx0", "_compress_and_update_state_prefill_kernel"),
        ("w4bcd/compress_and_update_state_prefill_tl/r2_idx0", "_compress_and_update_state_prefill_kernel_1"),
        ("w4bcd/compress_and_update_state_prefill_tl/r2_idx1", "_compress_and_update_state_prefill_kernel"),
        ("w4bcd/compress_and_update_state_prefill_tl/r2_idx1", "_compress_and_update_state_prefill_kernel_1"),
        ("w4bcd/compress_and_update_state_decode_tl/r1", "_compress_and_update_state_decode_kernel"),
        ("w4bcd/compress_and_update_state_decode_tl/r1", "_compress_and_update_state_decode_kernel_1"),
        ("w4bcd/compress_and_update_state_decode_tl/r2", "_compress_and_update_state_decode_kernel"),
        ("w4bcd/compress_and_update_state_decode_tl/r2", "_compress_and_update_state_decode_kernel_1"),
        ("w4bcd/confidence_head_fused_tl/e1024_r0_m0", "_confidence_head_fused_kernel"),
        ("w4bcd/confidence_head_fused_tl/e2048_r64_m1", "_confidence_head_fused_kernel"),
        ("w4bcd/dflash_input_store_tl/e2048_hc1", "_dflash_input_store_kernel"),
        ("w4bcd/copy_dflash_decode_input_tl/drv0", "_copy_dflash_decode_input_kernel"),
        ("w4bcd/copy_dflash_decode_input_tl/drv1", "_copy_dflash_decode_input_kernel"),
        // The 5120-wide norm pair, appended after the earlier rows.
        ("w6norm/norm_tl/d5120_bf16_resid", "_norm_kernel"),
        ("w6norm/norm_tl/d5120_fp8_ue8m0_sf", "_norm_kernel"),
        // The layer's remaining 5120 spellings (plain x2/x3, eps 1e-20
        // residual, and the flag-30 fp8 pair at npc 128 / 32).
        ("w6norm/norm_tl/d5120_bf16_plain_x2", "_norm_kernel"),
        ("w6norm/norm_tl/d5120_bf16_plain_x3", "_norm_kernel"),
        ("w6norm/norm_tl/d5120_bf16_resid_x3_eps1e20", "_norm_kernel"),
        ("w6norm/norm_tl/d5120_fp8_ue8m0_npc128_nr", "_norm_kernel"),
        ("w6norm/norm_tl/d5120_fp8_ue8m0_npc32", "_norm_kernel"),
        // The 1280-wide plain row for s8_q_a_norm. Its launch shape is
        // 32 threads / no dynamic smem, so the per-row (threads, smem) lookup is
        // what makes this row correct rather than "the 5120 shape again".
        ("w6norm/norm_tl/d1280_bf16_plain_x2", "_norm_kernel"),
        // The vision tower's d = 1024 pair (128 threads / 512 B smem, but
        // a 4-row tile, so the grid divides seqlen by 4).
        ("w6norm/norm_tl/d1024_bf16_resid", "_norm_kernel"),
        ("w6norm/norm_tl/d1024_bf16_plain", "_norm_kernel"),
        // The reference's one fused call - fp8 + row-major packed e8m0 scales +
        // bf16 origin - appended so every earlier launch row keeps its index.
        ("w6norm/norm_tl/d5120_fp8_ue8m0_npc32_rm_origin", "_norm_kernel"),
        ("w6norm/norm_tl/d1280_fp8_ue8m0_npc32_rm_origin", "_norm_kernel"),
    ];

    /// `(block.x, dyn_smem_bytes)` of one exported kernel, read from its host.c.
    ///
    /// The stack is `[args, grid dims, block.x, block.y, block.z, smem, stream]`
    /// where the stream slot is written but never passed, and the smem slot is
    /// emitted only when it is non-zero. So the entry count decides:
    /// `TVMFFIFunctionCall` passes `count` slots; when `slot[count-1] != 1` it is
    /// the dynamic smem, otherwise it is block.z and there is no dynamic smem.
    /// block.y and block.z are 1 in every exported kernel, which the caller
    /// checks so a future kernel cannot silently break the rule.
    fn host_stack_geometry(host_c: &str, symbol: &str) -> (i32, i32) {
        let call = format!("TVMFFIFunctionCall({symbol}_packed");
        let pos = host_c
            .find(&call)
            .unwrap_or_else(|| panic!("{symbol}: no launch call in host.c"));
        let tail = &host_c[pos..];
        let after_stack = tail
            .split_once("stack_ffi_any, ")
            .unwrap_or_else(|| panic!("{symbol}: malformed launch call"))
            .1;
        let count: usize = after_stack
            .split(',')
            .next()
            .unwrap_or_else(|| panic!("{symbol}: malformed launch arity"))
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("{symbol}: launch arity is not a literal"));
        let mut slots = std::collections::BTreeMap::new();
        let mut rest = &host_c[..pos];
        while let Some(at) = rest.find("stack_ffi_any)[") {
            rest = &rest[at + "stack_ffi_any)[".len()..];
            let close = match rest.find(']') {
                Some(v) => v,
                None => break,
            };
            let index: usize = match rest[..close].parse() {
                Ok(v) => v,
                Err(_) => continue,
            };
            let after = &rest[close..];
            if let Some(v) = after.strip_prefix("].v_int64) = ((int64_t)") {
                if let Some(end) = v.find(')') {
                    if let Ok(value) = v[..end].parse::<i64>() {
                        slots.insert(index, value);
                    }
                }
            }
        }
        let last = slots.get(&(count - 1)).copied();
        let (block_x, smem) = match last {
            Some(1) => (slots.get(&(count - 3)).copied(), 0),
            Some(v) => (slots.get(&(count - 4)).copied(), v as i32),
            None => panic!("{symbol}: the last stack slot is not a literal"),
        };
        let block_x = block_x.unwrap_or_else(|| panic!("{symbol}: block.x is not a literal")) as i32;
        (block_x, smem)
    }

    /// Non-GPU gate: the launcher's launch geometry must equal the exported host
    /// stacks. This is the check that would have caught the manifest's
    /// `dyn_smem: "0"` for the four kernels that really launch with 512 bytes.
    #[test]
    fn launcher_geometry_matches_the_exported_host_stack() {
        assert_eq!(unsafe { d41f_cuda_w4b_quant_dflash_kernel_count() }, 30);
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../vendor/TileLang/kernels");
        for (index, (variant, symbol)) in LAUNCH_ORDER.iter().enumerate() {
            let name_ptr = unsafe { d41f_cuda_w4b_quant_dflash_kernel_name(index as i32) };
            let name = unsafe { core::ffi::CStr::from_ptr(name_ptr) }
                .to_str()
                .expect("launch name is utf8");
            // Multi-kernel entries tag their rows (`...#0`, `...#1`).
            let base = name.split('#').next().unwrap_or(name);
            assert!(
                variant.ends_with(base),
                "row {index}: launcher says {name}, expected the {variant} kernel"
            );
            let path = format!("{root}/{variant}/host.c");
            let host_c = std::fs::read_to_string(&path)
                .unwrap_or_else(|err| panic!("cannot read {path}: {err}"));
            let (block_x, smem) = host_stack_geometry(&host_c, symbol);
            assert_eq!(
                unsafe { d41f_cuda_w4b_quant_dflash_kernel_threads(index as i32) },
                block_x,
                "{variant} {symbol}: launcher threads differ from the host stack"
            );
            assert_eq!(
                unsafe { d41f_cuda_w4b_quant_dflash_kernel_smem(index as i32) },
                smem,
                "{variant} {symbol}: launcher dynamic smem differs from the host stack"
            );
        }
        // Every row whose kernel reduces through a shared-memory workspace: the
        // four that the w4bcd manifests report as 0 but the host stack launches
        // with 512, plus the two 5120 rows (whose manifest agrees).
        for index in [0usize, 1, 13, 14, 18, 19, 20, 21, 22, 23, 24, 28] {
            assert_eq!(
                unsafe { d41f_cuda_w4b_quant_dflash_kernel_smem(index as i32) },
                512,
                "row {index} must launch with 512 bytes of dynamic shared memory"
            );
            assert_eq!(
                unsafe { d41f_cuda_w4b_quant_dflash_kernel_threads(index as i32) },
                128,
                "row {index} must launch with 128 threads"
            );
            let name = unsafe {
                core::ffi::CStr::from_ptr(d41f_cuda_w4b_quant_dflash_kernel_name(index as i32))
            }
            .to_str()
            .expect("launch name is utf8");
            assert!(
                name.starts_with("norm_tl/") || name.starts_with("confidence_head_fused_tl/"),
                "row {index} ({name}) is not one of the AllReduce kernels"
            );
        }
        // The 1280 row must launch with 32 threads and no dynamic smem: the 5120
        // family's 128/512 would be wrong on both axes, and taking them from the
        // row is the only reason it is right here.
        assert_eq!(
            unsafe { d41f_cuda_w4b_quant_dflash_kernel_threads(25) },
            32,
            "the d=1280 row launches 32 threads"
        );
        assert_eq!(
            unsafe { d41f_cuda_w4b_quant_dflash_kernel_smem(25) },
            0,
            "the d=1280 row launches with no dynamic shared memory"
        );
        // The 1024 pair: 128 threads / 512 B smem / 4 rows per CTA. Copying the
        // 1280 row's 32/0 would be wrong on both axes, and a blk_m of 1 would
        // launch a quarter of the grid the kernel expects.
        for index in [26usize, 27] {
            assert_eq!(
                unsafe { d41f_cuda_w4b_quant_dflash_kernel_threads(index as i32) },
                128,
                "row {index} launches 128 threads"
            );
            assert_eq!(
                unsafe { d41f_cuda_w4b_quant_dflash_kernel_smem(index as i32) },
                512,
                "row {index} launches with 512 bytes of dynamic shared memory"
            );
            assert_eq!(
                unsafe { d41f_cuda_w4b_quant_dflash_kernel_blk_m(index as i32) },
                4,
                "row {index} tiles four rows per CTA (grid = ceildiv(seqlen, 4))"
            );
            let name = unsafe {
                core::ffi::CStr::from_ptr(d41f_cuda_w4b_quant_dflash_kernel_name(index as i32))
            }
            .to_str()
            .expect("launch name is utf8");
            assert!(name.contains("d1024"), "row {index} must be a 1024-wide row, got {name}");
        }
        // The fused d = 1280 row keeps the 1280 family's 32 threads / no smem.
        assert_eq!(
            unsafe { d41f_cuda_w4b_quant_dflash_kernel_threads(29) },
            32,
            "the fused d=1280 row launches 32 threads"
        );
        assert_eq!(
            unsafe { d41f_cuda_w4b_quant_dflash_kernel_smem(29) },
            0,
            "the fused d=1280 row launches with no dynamic shared memory"
        );
        // Every other row covers one row per CTA.
        for index in 0usize..30 {
            if index == 13 || index == 14 || index == 26 || index == 27 {
                continue; // confidence_head / the 1024 pair tile their own rows
            }
            assert_eq!(
                unsafe { d41f_cuda_w4b_quant_dflash_kernel_blk_m(index as i32) },
                1,
                "row {index} must cover one row per CTA"
            );
        }
        // Every 5120 norm row is bound and named for its manifest directory,
        // including the fused-origin row 28.
        for index in [18usize, 19, 20, 21, 22, 23, 24, 28] {
            let name = unsafe {
                core::ffi::CStr::from_ptr(d41f_cuda_w4b_quant_dflash_kernel_name(index as i32))
            }
            .to_str()
            .expect("launch name is utf8");
            assert!(
                name.contains("d5120"),
                "row {index} must be a 5120-wide norm variant, got {name}"
            );
        }
    }
}

#[cfg(all(test, not(ds41f_cuda_ops)))]
mod native_prefill_mock_contract {
    #[test]
    fn native_entry_never_uses_the_host_oracle() {
        // SAFETY: the mock native entry rejects before reading any descriptor.
        let code = unsafe {
            super::ffi::d41f_compress_and_update_state_prefill_native(
                std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                2, 0, std::ptr::null_mut())
        };
        assert_eq!(code, ds41f_sys::abi::status::ERR_UNSUPPORTED);
    }
}
