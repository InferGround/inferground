//! w4b_kvcache - safe Rust wrappers for the "kvcache" operator group.
//!
//! One file per porting task: the FFI declarations and the wrappers live here,
//! so groups never edit the same source.
//!
//! Upstream modules: `load_paged_kv_cache.py`, `store_kv_cache.py` and
//! `state_cache.py`. The contract is `csrc/d41f_abi_w4b_kvcache.h`. Every entry
//! takes explicit strides, because the paged caches are `T.StridedTensor`s: a
//! page or a block may carry a pad and the writer must leave those bytes alone.
//! The wrappers therefore only check that a slice is long enough for the
//! geometry it describes; every structural gate (stride overlap, page width,
//! segment range, slot range, scale grouping) lives in the C++ entry and runs
//! before the first write, so a rejected call changes nothing.

#![allow(dead_code)]

use core::ffi::c_void;

use ds41f_sys::abi::{dtype, Tensor};

mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        // The dispatching entries (strong CUDA definitions when
        // DS41F_WITH_CUDA_OPS=1, weak host-reference fallbacks otherwise).
        #[link_name = "d41f_load_paged_kv_cache"]
        pub fn d41f_load_paged_kv_cache_impl(
            load_segments: *const Tensor,
            kv: *mut Tensor,
            kv_sf: *mut Tensor,
            kv_cache_value: *const Tensor,
            kv_cache_sf: *const Tensor,
            block_size: i32,
            mode: i32,
            sf_format: i32,
            group_size: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_store_kv_cache"]
        pub fn d41f_store_kv_cache_impl(
            kv: *const Tensor,
            kv_cache_value: *mut Tensor,
            kv_cache_sf: *mut Tensor,
            slot_mapping: *const Tensor,
            block_size: i32,
            mode: i32,
            sf_format: i32,
            group_size: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_select_state_slice"]
        pub fn d41f_select_state_slice_impl(
            state_tensor: *mut Tensor,
            state_cache: *const Tensor,
            num_layers: i32,
            block_size_inference: i32,
            block_size_kvstore: i32,
            feature_dim: i32,
            last_hit_position: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_load_state_to_cache"]
        pub fn d41f_load_state_to_cache_impl(
            state_tensor: *const Tensor,
            state_cache: *mut Tensor,
            num_layers: i32,
            block_size_inference: i32,
            block_size_kvstore: i32,
            feature_dim: i32,
            last_hit_position: i32,
            stream: *mut c_void,
        ) -> i32;

        // Always-compiled host oracles (see csrc/d41f_abi_w4b_kvcache.h). The
        // CUDA parity tests compare the dispatching entry against these.
        #[link_name = "d41f_load_paged_kv_cache_ref"]
        pub fn d41f_load_paged_kv_cache_ref(
            load_segments: *const Tensor,
            kv: *mut Tensor,
            kv_sf: *mut Tensor,
            kv_cache_value: *const Tensor,
            kv_cache_sf: *const Tensor,
            block_size: i32,
            mode: i32,
            sf_format: i32,
            group_size: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_store_kv_cache_ref"]
        pub fn d41f_store_kv_cache_ref(
            kv: *const Tensor,
            kv_cache_value: *mut Tensor,
            kv_cache_sf: *mut Tensor,
            slot_mapping: *const Tensor,
            block_size: i32,
            mode: i32,
            sf_format: i32,
            group_size: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_select_state_slice_ref"]
        pub fn d41f_select_state_slice_ref(
            state_tensor: *mut Tensor,
            state_cache: *const Tensor,
            num_layers: i32,
            block_size_inference: i32,
            block_size_kvstore: i32,
            feature_dim: i32,
            last_hit_position: i32,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_load_state_to_cache_ref"]
        pub fn d41f_load_state_to_cache_ref(
            state_tensor: *const Tensor,
            state_cache: *mut Tensor,
            num_layers: i32,
            block_size_inference: i32,
            block_size_kvstore: i32,
            feature_dim: i32,
            last_hit_position: i32,
            stream: *mut c_void,
        ) -> i32;
    }

    /// What the safe wrappers call. Unit tests pin the host oracle, because the
    /// oracle tests use shapes that no exported variant covers; the dispatching
    /// entries are exercised by the (ignored) `cuda_parity` tests on a GPU host.
    #[cfg(test)]
    pub use d41f_load_paged_kv_cache_ref as d41f_load_paged_kv_cache;
    #[cfg(not(test))]
    pub use d41f_load_paged_kv_cache_impl as d41f_load_paged_kv_cache;
    #[cfg(test)]
    pub use d41f_load_state_to_cache_ref as d41f_load_state_to_cache;
    #[cfg(not(test))]
    pub use d41f_load_state_to_cache_impl as d41f_load_state_to_cache;
    #[cfg(test)]
    pub use d41f_select_state_slice_ref as d41f_select_state_slice;
    #[cfg(not(test))]
    pub use d41f_select_state_slice_impl as d41f_select_state_slice;
    #[cfg(test)]
    pub use d41f_store_kv_cache_ref as d41f_store_kv_cache;
    #[cfg(not(test))]
    pub use d41f_store_kv_cache_impl as d41f_store_kv_cache;
}

/// Layout codes from `csrc/d41f_abi_w4b_kvcache.h`.
pub mod mode {
    /// load: plain bf16 cache, straight copy.
    pub const LOAD_BF16: i32 = 0;
    /// load: quantized cache, byte copy of values and scales (index cache).
    pub const LOAD_INDEX: i32 = 1;
    /// load: quantized cache, dequantize into bf16.
    pub const LOAD_DEQUANT: i32 = 2;
    /// store: plain bf16 cache.
    pub const STORE_BF16: i32 = 0;
    /// store: quantize into fp8 with per-group scales.
    pub const STORE_FP8: i32 = 1;
}

/// Scale-factor formats (`KVCacheFormat.sf_format`).
pub mod sf {
    pub const UE8M0: i32 = 0;
    pub const E4M3: i32 = 1;
    pub const FP32: i32 = 2;
}

/// Geometry of a strided 3-D tensor whose innermost axis is dense.
///
/// This is the `T.StridedTensor((dim0, dim1, dim2), (layer_stride, token_stride, 1))`
/// the upstream prim_funcs declare: a paged KV cache
/// (`[num_blocks, block_size, width]`) as well as a state tensor
/// (`[num_layers, block_size, feature_dim]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Strided3 {
    pub dim0: usize,
    pub dim1: usize,
    pub dim2: usize,
    pub layer_stride: usize,
    pub token_stride: usize,
}

impl Strided3 {
    /// Dense view: `layer_stride = dim1 * dim2`, `token_stride = dim2`.
    pub fn dense(dim0: usize, dim1: usize, dim2: usize) -> Self {
        Self {
            dim0,
            dim1,
            dim2,
            layer_stride: dim1 * dim2,
            token_stride: dim2,
        }
    }

    /// View with a page/token pad and a layer pad.
    pub fn padded(
        dim0: usize,
        dim1: usize,
        dim2: usize,
        token_stride: usize,
        layer_stride: usize,
    ) -> Self {
        Self {
            dim0,
            dim1,
            dim2,
            layer_stride,
            token_stride,
        }
    }

    /// Elements a caller must provide for this view (inclusive of every pad).
    pub fn min_len(&self) -> usize {
        if self.dim0 == 0 || self.dim1 == 0 || self.dim2 == 0 {
            return 0;
        }
        (self.dim0 - 1) * self.layer_stride + (self.dim1 - 1) * self.token_stride + self.dim2
    }

    fn to_tensor(self, data: *mut c_void, dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [self.dim0 as i64, self.dim1 as i64, self.dim2 as i64, 0],
            stride: [self.layer_stride as i64, self.token_stride as i64, 1, 0],
            ndim: 3,
            dtype,
        }
    }
}

/// Geometry of a strided 2-D tensor (`kv` rows in both store modes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Strided2 {
    pub rows: usize,
    pub cols: usize,
    pub row_stride: usize,
}

impl Strided2 {
    pub fn dense(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            row_stride: cols,
        }
    }

    pub fn padded(rows: usize, cols: usize, row_stride: usize) -> Self {
        Self {
            rows,
            cols,
            row_stride,
        }
    }

    pub fn min_len(&self) -> usize {
        if self.rows == 0 || self.cols == 0 {
            return 0;
        }
        (self.rows - 1) * self.row_stride + self.cols
    }

    fn to_tensor(self, data: *mut c_void, dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [self.rows as i64, self.cols as i64, 0, 0],
            stride: [self.row_stride as i64, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }
}

/// Read-only scale-factor rows: ue8m0 bytes, e4m3 bytes, or fp32 words.
pub enum Scales<'a> {
    U8(&'a [u8]),
    F32(&'a [f32]),
}

/// Writable scale-factor rows.
pub enum ScalesMut<'a> {
    U8(&'a mut [u8]),
    F32(&'a mut [f32]),
}

impl Scales<'_> {
    fn data_len(&self) -> usize {
        match self {
            Scales::U8(bytes) => bytes.len(),
            Scales::F32(words) => words.len(),
        }
    }

    fn to_tensor(&self, layout: Strided3, dtype: i32) -> Tensor {
        let data = match self {
            Scales::U8(bytes) => bytes.as_ptr() as *mut c_void,
            Scales::F32(words) => words.as_ptr() as *mut c_void,
        };
        layout.to_tensor(data, dtype)
    }
}

impl ScalesMut<'_> {
    fn data_len(&self) -> usize {
        match self {
            ScalesMut::U8(bytes) => bytes.len(),
            ScalesMut::F32(words) => words.len(),
        }
    }

    fn to_tensor(&self, layout: Strided3, dtype: i32) -> Tensor {
        let data = match self {
            ScalesMut::U8(bytes) => bytes.as_ptr() as *mut c_void,
            ScalesMut::F32(words) => words.as_ptr() as *mut c_void,
        };
        layout.to_tensor(data, dtype)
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

fn segments_tensor(load_segments: &[i32]) -> Result<Tensor, String> {
    if load_segments.is_empty() || !load_segments.len().is_multiple_of(4) {
        return Err(format!(
            "load_paged_kv_cache: load_segments length {} is not a positive multiple of 4",
            load_segments.len()
        ));
    }
    let rows = (load_segments.len() / 4) as i64;
    Ok(Tensor::contiguous_2d(
        load_segments.as_ptr().cast_mut().cast(),
        rows,
        4,
        dtype::I32,
    ))
}

/// Gathers compact ranges of a plain bf16 paged cache (upstream
/// `load_paged_kv_cache_tl` with `is_plain_bf16`).
///
/// `out` is `[total_k, cache_layout.dim2]` bf16 and must describe the whole
/// destination; `cache` is the paged source. Segments with `src_block_id == -1`
/// write zeros.
pub fn load_paged_kv_cache_bf16(
    load_segments: &[i32],
    out: &mut [u16],
    cache: &[u16],
    cache_layout: Strided3,
) -> Result<(), String> {
    let tseg = segments_tensor(load_segments)?;
    let out_dim = cache_layout.dim2;
    if out_dim == 0 || out.len() % out_dim != 0 {
        return Err(format!(
            "load_paged_kv_cache: out length {} is not a multiple of the page width {out_dim}",
            out.len()
        ));
    }
    require_len(
        "load_paged_kv_cache: cache",
        cache.len(),
        cache_layout.min_len(),
    )?;
    let mut tkv = Tensor::contiguous_2d(
        out.as_mut_ptr().cast(),
        (out.len() / out_dim) as i64,
        out_dim as i64,
        dtype::BF16,
    );
    let tvalue = cache_layout.to_tensor(cache.as_ptr().cast_mut().cast(), dtype::BF16);
    // SAFETY: the descriptors point at live Rust buffers for the duration of the
    // call; the shim reads `load_segments`/`cache`, writes `out` and takes no
    // ownership of either.
    let code = unsafe {
        ffi::d41f_load_paged_kv_cache(
            &tseg,
            &mut tkv,
            core::ptr::null_mut(),
            &tvalue,
            core::ptr::null(),
            cache_layout.dim1 as i32,
            mode::LOAD_BF16,
            sf::UE8M0,
            1,
            crate::stream::entry_or_refuse("d41f_load_paged_kv_cache"),
        )
    };
    crate::status_result(code)
}

/// Gathers and dequantizes a paged fp8 cache into bf16 (upstream
/// `load_paged_kv_cache_tl` with `do_cast`).
///
/// Each page row is `value = fp8 * scale`, the scale coming from the group's
/// entry in the scale page row: a ue8m0 byte is read as the fp32 bit pattern
/// `byte << 23`, an e4m3 or fp32 scale is read as its own value.
pub fn load_paged_kv_cache_dequant(
    load_segments: &[i32],
    out: &mut [u16],
    cache: &[u8],
    cache_layout: Strided3,
    scales: Scales<'_>,
    sf_layout: Strided3,
    sf_format: i32,
    group_size: usize,
) -> Result<(), String> {
    let tseg = segments_tensor(load_segments)?;
    let out_dim = cache_layout.dim2;
    if out_dim == 0 || out.len() % out_dim != 0 {
        return Err(format!(
            "load_paged_kv_cache: out length {} is not a multiple of the page width {out_dim}",
            out.len()
        ));
    }
    if group_size == 0 {
        return Err("load_paged_kv_cache: group_size must be positive".to_string());
    }
    require_len(
        "load_paged_kv_cache: cache",
        cache.len(),
        cache_layout.min_len(),
    )?;
    require_len(
        "load_paged_kv_cache: scales",
        scales.data_len(),
        sf_layout.min_len(),
    )?;
    let sf_dtype = match sf_format {
        sf::UE8M0 | sf::E4M3 => dtype::U8,
        sf::FP32 => dtype::F32,
        other => {
            return Err(format!(
                "load_paged_kv_cache: sf_format {other} is not a known code"
            ))
        }
    };
    let mut tkv = Tensor::contiguous_2d(
        out.as_mut_ptr().cast(),
        (out.len() / out_dim) as i64,
        out_dim as i64,
        dtype::BF16,
    );
    let tvalue = cache_layout.to_tensor(cache.as_ptr().cast_mut().cast(), dtype::FP8_E4M3);
    let tsf = scales.to_tensor(sf_layout, sf_dtype);
    // SAFETY: see load_paged_kv_cache_bf16.
    let code = unsafe {
        ffi::d41f_load_paged_kv_cache(
            &tseg,
            &mut tkv,
            core::ptr::null_mut(),
            &tvalue,
            &tsf,
            cache_layout.dim1 as i32,
            mode::LOAD_DEQUANT,
            sf_format,
            group_size as i32,
            crate::stream::entry_or_refuse("d41f_load_paged_kv_cache"),
        )
    };
    crate::status_result(code)
}

/// Gathers a quantized cache row by row without touching the numbers (upstream
/// `load_paged_kv_cache_tl` with `is_index`): the value page row and the scale
/// page row are both copied verbatim.
pub fn load_paged_kv_cache_index(
    load_segments: &[i32],
    out: &mut [u8],
    out_sf: &mut [u8],
    cache: &[u8],
    cache_layout: Strided3,
    cache_sf: &[u8],
    sf_layout: Strided3,
) -> Result<(), String> {
    let tseg = segments_tensor(load_segments)?;
    let out_dim = cache_layout.dim2;
    let sf_dim = sf_layout.dim2;
    if out_dim == 0 || out.len() % out_dim != 0 {
        return Err(format!(
            "load_paged_kv_cache: out length {} is not a multiple of the page width {out_dim}",
            out.len()
        ));
    }
    let total_k = out.len() / out_dim;
    if sf_dim == 0 || out_sf.len() != total_k * sf_dim {
        return Err(format!(
            "load_paged_kv_cache: out_sf length {} != total_k * sf_dim {}",
            out_sf.len(),
            total_k * sf_dim
        ));
    }
    require_len(
        "load_paged_kv_cache: cache",
        cache.len(),
        cache_layout.min_len(),
    )?;
    require_len(
        "load_paged_kv_cache: cache_sf",
        cache_sf.len(),
        sf_layout.min_len(),
    )?;
    let mut tkv = Tensor::contiguous_2d(
        out.as_mut_ptr().cast(),
        total_k as i64,
        out_dim as i64,
        dtype::U8,
    );
    let mut tsf = Tensor::contiguous_2d(
        out_sf.as_mut_ptr().cast(),
        total_k as i64,
        sf_dim as i64,
        dtype::U8,
    );
    let tvalue = cache_layout.to_tensor(cache.as_ptr().cast_mut().cast(), dtype::U8);
    let tcache_sf = sf_layout.to_tensor(cache_sf.as_ptr().cast_mut().cast(), dtype::U8);
    // SAFETY: see load_paged_kv_cache_bf16.
    let code = unsafe {
        ffi::d41f_load_paged_kv_cache(
            &tseg,
            &mut tkv,
            &mut tsf,
            &tvalue,
            &tcache_sf,
            cache_layout.dim1 as i32,
            mode::LOAD_INDEX,
            sf::UE8M0,
            1,
            crate::stream::entry_or_refuse("d41f_load_paged_kv_cache"),
        )
    };
    crate::status_result(code)
}

/// Scatters bf16 rows into a paged cache (upstream `store_kv_cache_tl` without a
/// quantized layout).
///
/// `slots[i]` is the flat cache slot of `kv` row `i`; `-1` skips the row. The
/// value cache page is written in full and everything outside it (page pad,
/// block pad, other pages) keeps its previous content.
pub fn store_kv_cache_bf16(
    kv: &[u16],
    kv_layout: Strided2,
    cache: &mut [u16],
    cache_layout: Strided3,
    slots: &[i32],
) -> Result<(), String> {
    if kv_layout.rows == 0 {
        return Err("store_kv_cache: kv has no rows".to_string());
    }
    if slots.len() != kv_layout.rows {
        return Err(format!(
            "store_kv_cache: slot_mapping has {} entries, kv has {} rows",
            slots.len(),
            kv_layout.rows
        ));
    }
    if kv_layout.cols != cache_layout.dim2 {
        return Err(format!(
            "store_kv_cache: kv has {} columns, the cache page has {}",
            kv_layout.cols, cache_layout.dim2
        ));
    }
    require_len("store_kv_cache: kv", kv.len(), kv_layout.min_len())?;
    require_len("store_kv_cache: cache", cache.len(), cache_layout.min_len())?;
    let tkv = kv_layout.to_tensor(kv.as_ptr().cast_mut().cast(), dtype::BF16);
    let mut tvalue = cache_layout.to_tensor(cache.as_mut_ptr().cast(), dtype::BF16);
    let tslots = Tensor::contiguous_1d(
        slots.as_ptr().cast_mut().cast(),
        slots.len() as i64,
        dtype::I32,
    );
    // SAFETY: the descriptors point at live Rust buffers for the duration of the
    // call; the shim reads `kv`/`slot_mapping`, writes `cache` and takes no
    // ownership of either.
    let code = unsafe {
        ffi::d41f_store_kv_cache(
            &tkv,
            &mut tvalue,
            core::ptr::null_mut(),
            &tslots,
            cache_layout.dim1 as i32,
            mode::STORE_BF16,
            sf::UE8M0,
            1,
            crate::stream::entry_or_refuse("d41f_store_kv_cache"),
        )
    };
    crate::status_result(code)
}

/// Quantizes bf16 rows into an fp8 paged cache (upstream `store_kv_cache_tl` with
/// a quantized layout).
///
/// Per group of `group_size` channels: `scale = max(amax, 1e-4) / 448`,
/// `exp = ue8m0_exp_scale(scale)`, `value = e4m3(bf16 * 2^exp)`, and the scale row
/// gets `-exp + 127` (ue8m0) or `2^-exp` (fp32). The scale row is zero-filled
/// between the last valid group and `sf_layout.dim2`.
pub fn store_kv_cache_fp8(
    kv: &[u16],
    kv_layout: Strided2,
    cache: &mut [u8],
    cache_layout: Strided3,
    scales: ScalesMut<'_>,
    sf_layout: Strided3,
    slots: &[i32],
    sf_format: i32,
    group_size: usize,
) -> Result<(), String> {
    if kv_layout.rows == 0 {
        return Err("store_kv_cache: kv has no rows".to_string());
    }
    if slots.len() != kv_layout.rows {
        return Err(format!(
            "store_kv_cache: slot_mapping has {} entries, kv has {} rows",
            slots.len(),
            kv_layout.rows
        ));
    }
    if kv_layout.cols != cache_layout.dim2 {
        return Err(format!(
            "store_kv_cache: kv has {} columns, the cache page has {}",
            kv_layout.cols, cache_layout.dim2
        ));
    }
    if group_size == 0 {
        return Err("store_kv_cache: group_size must be positive".to_string());
    }
    require_len("store_kv_cache: kv", kv.len(), kv_layout.min_len())?;
    require_len("store_kv_cache: cache", cache.len(), cache_layout.min_len())?;
    require_len(
        "store_kv_cache: scales",
        scales.data_len(),
        sf_layout.min_len(),
    )?;
    let sf_dtype = match sf_format {
        sf::UE8M0 => dtype::U8,
        sf::FP32 => dtype::F32,
        other => {
            return Err(format!(
                "store_kv_cache: sf_format {other} is not UE8M0 or FP32; e4m3 scales only exist on \
                 the fp4 path"
            ))
        }
    };
    let tkv = kv_layout.to_tensor(kv.as_ptr().cast_mut().cast(), dtype::BF16);
    let mut tvalue = cache_layout.to_tensor(cache.as_mut_ptr().cast(), dtype::FP8_E4M3);
    let mut tsf = scales.to_tensor(sf_layout, sf_dtype);
    let tslots = Tensor::contiguous_1d(
        slots.as_ptr().cast_mut().cast(),
        slots.len() as i64,
        dtype::I32,
    );
    // SAFETY: see store_kv_cache_bf16.
    let code = unsafe {
        ffi::d41f_store_kv_cache(
            &tkv,
            &mut tvalue,
            &mut tsf,
            &tslots,
            cache_layout.dim1 as i32,
            mode::STORE_FP8,
            sf_format,
            group_size as i32,
            crate::stream::entry_or_refuse("d41f_store_kv_cache"),
        )
    };
    crate::status_result(code)
}

/// Ring-buffer gather out of the kvstore state cache (upstream
/// `select_state_slice_tl`).
///
/// `tensor_layout` describes `[num_layers, block_size_inference, feature_dim]`,
/// `cache_layout` describes `[num_layers, block_size_kvstore, feature_dim]`. Both
/// are byte views (dtype 6) with explicit layer and token strides.
pub fn select_state_slice(
    state_tensor: &mut [u8],
    tensor_layout: Strided3,
    state_cache: &[u8],
    cache_layout: Strided3,
    last_hit_position: i32,
) -> Result<(), String> {
    require_len(
        "select_state_slice: state_tensor",
        state_tensor.len(),
        tensor_layout.min_len(),
    )?;
    require_len(
        "select_state_slice: state_cache",
        state_cache.len(),
        cache_layout.min_len(),
    )?;
    let mut ttensor = tensor_layout.to_tensor(state_tensor.as_mut_ptr().cast(), dtype::U8);
    let tcache = cache_layout.to_tensor(state_cache.as_ptr().cast_mut().cast(), dtype::U8);
    // SAFETY: both descriptors point at live Rust buffers for the duration of the
    // call; the shim reads `state_cache`, writes `state_tensor` and takes no
    // ownership of either.
    let code = unsafe {
        ffi::d41f_select_state_slice(
            &mut ttensor,
            &tcache,
            tensor_layout.dim0 as i32,
            tensor_layout.dim1 as i32,
            cache_layout.dim1 as i32,
            tensor_layout.dim2 as i32,
            last_hit_position,
            crate::stream::entry_or_refuse("d41f_select_state_slice"),
        )
    };
    crate::status_result(code)
}

/// Ring-buffer scatter from the state tensor into the kvstore cache (upstream
/// `load_state_to_cache_tl`). `vec`/`threads` are grid-only and not part of the
/// ABI.
pub fn load_state_to_cache(
    state_tensor: &[u8],
    tensor_layout: Strided3,
    state_cache: &mut [u8],
    cache_layout: Strided3,
    last_hit_position: i32,
) -> Result<(), String> {
    require_len(
        "load_state_to_cache: state_tensor",
        state_tensor.len(),
        tensor_layout.min_len(),
    )?;
    require_len(
        "load_state_to_cache: state_cache",
        state_cache.len(),
        cache_layout.min_len(),
    )?;
    let ttensor = tensor_layout.to_tensor(state_tensor.as_ptr().cast_mut().cast(), dtype::U8);
    let mut tcache = cache_layout.to_tensor(state_cache.as_mut_ptr().cast(), dtype::U8);
    // SAFETY: see select_state_slice (directions swapped).
    let code = unsafe {
        ffi::d41f_load_state_to_cache(
            &ttensor,
            &mut tcache,
            tensor_layout.dim0 as i32,
            tensor_layout.dim1 as i32,
            cache_layout.dim1 as i32,
            tensor_layout.dim2 as i32,
            last_hit_position,
            crate::stream::entry_or_refuse("d41f_load_state_to_cache"),
        )
    };
    crate::status_result(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds41f_sys::abi::status;

    /// Sentinel for "not written yet". Chosen so it can never be a bf16, fp8 or
    /// exponent byte the entries produce.
    const BF16_SENTINEL: u16 = 0xAAAA;
    const BYTE_SENTINEL: u8 = 0x5A;

    fn raw(data: *mut c_void, shape: [i64; 4], stride: [i64; 4], ndim: i32, dtype: i32) -> Tensor {
        Tensor {
            data,
            shape,
            stride,
            ndim,
            dtype,
        }
    }

    /// Regression, CPU-only: the oracle must place each token's scale word at
    /// `kv_sf[token]` when `kv_sf` is the 1-D form the header allows for
    /// `sf_dim == 1` (`kv_sf` is `[total_k]`, contiguous).
    ///
    /// The reference used to compute its scale row stride as
    /// `kv_sf->ndim == 2 ? stride[0] * element_size : 0`, so a 1-D `kv_sf` got a
    /// row stride of 0 and every token's word was written at index 0. The CUDA
    /// parity test for `load_paged_kv_cache_tl/mxue8m0_nocast_bs64` reported
    /// exactly that as a `kv_sf mismatch`; the kernel writes index `dst`, so the
    /// reference was the wrong side.
    #[test]
    fn load_paged_kv_cache_index_writes_one_scale_word_per_token() {
        let (num_blocks, block_size, value_dim) = (2i64, 64i64, 128i64);
        let (page, block) = (160i64, 10272i64);
        let (sf_page, sf_block) = (1i64, 65i64);
        let total_k = 5i64;
        // Two copied ranges, one hole, and the last page of block 0.
        let mut segments = [1i32, 0, 2, 0, -1, 2, 4, 2, 0, 63, 64, 4];
        let mut value = vec![0x11u8; (block + block_size * page) as usize];
        let mut cache_sf = vec![0i32; (sf_block + block_size * sf_page) as usize];
        for (index, word) in cache_sf.iter_mut().enumerate() {
            *word = 1000 + index as i32;
        }
        let mut kv = vec![0x5Au8; (total_k * value_dim) as usize];
        let mut kv_sf = vec![0x5A5A_5A5Ai32; total_k as usize];

        // EXPECTED: rows 0,1 from block 1 pages 0,1; rows 2,3 are the hole
        // (zeroed); row 4 from block 0 page 63.
        let expected = vec![cache_sf[(sf_block + 0) as usize], cache_sf[(sf_block + 1) as usize],
                            0, 0, cache_sf[63]];

        let t_segments = raw(
            segments.as_mut_ptr().cast(),
            [3, 4, 0, 0],
            [4, 1, 0, 0],
            2,
            dtype::I32,
        );
        let t_value = raw(
            value.as_mut_ptr().cast(),
            [num_blocks, block_size, value_dim, 0],
            [block, page, 1, 0],
            3,
            dtype::U8,
        );
        let t_cache_sf = raw(
            cache_sf.as_mut_ptr().cast(),
            [num_blocks, block_size, 1, 0],
            [sf_block, sf_page, 1, 0],
            3,
            dtype::I32,
        );
        let mut kv_desc = raw(
            kv.as_mut_ptr().cast(),
            [total_k, value_dim, 0, 0],
            [value_dim, 1, 0, 0],
            2,
            dtype::U8,
        );
        let mut kv_sf_desc = raw(kv_sf.as_mut_ptr().cast(), [total_k, 0, 0, 0], [1, 0, 0, 0], 1,
                                 dtype::I32);
        let code = unsafe {
            ffi::d41f_load_paged_kv_cache_ref(
                &t_segments,
                &mut kv_desc,
                &mut kv_sf_desc,
                &t_value,
                &t_cache_sf,
                64,
                mode::LOAD_INDEX,
                sf::UE8M0,
                0,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_eq!(kv_sf, expected, "one int32 scale word per token, at kv_sf[token]");
        assert_eq!(&kv[0..128], &vec![0x11u8; 128][..], "row 0 copies block 1 page 0");
        assert_eq!(&kv[128..256], &vec![0x11u8; 128][..], "row 1 copies block 1 page 1");
        assert_eq!(&kv[256..384], &vec![0u8; 128][..], "the hole zero-fills row 2");
        assert_eq!(&kv[384..512], &vec![0u8; 128][..], "the hole zero-fills row 3");
        assert_eq!(&kv[512..640], &vec![0x11u8; 128][..], "row 4 copies block 0 page 63");
    }

    /// Pins the host reference of the two state entries to the ring arithmetic
    /// the exported kernels compile in: `(hit + token) & (n - 1)`, which is the
    /// non-negative modulo for every `hit`, including negative ones. If this
    /// holds, a device-vs-reference mismatch cannot be a modulo disagreement
    /// between the two sides; the fixture (strides, hit) and the reference agree
    /// by construction.
    #[test]
    fn state_cache_ring_equals_the_compiled_mask_for_every_hit() {
        let (layers, infer, kvstore, dim) = (2i64, 256i64, 64i64, 8i64);
        for hit in [0i32, 3, 70, 255, 256, 1000, -1, -253, -256, -1000] {
            let mut tensor = vec![0u8; (layers * infer * dim) as usize];
            for (index, byte) in tensor.iter_mut().enumerate() {
                *byte = (index % 251) as u8;
            }
            let mut cache = vec![0xEEu8; (layers * kvstore * dim) as usize];
            let t_tensor = raw(
                tensor.as_mut_ptr().cast(),
                [layers, infer, dim, 0],
                [infer * dim, dim, 1, 0],
                3,
                dtype::U8,
            );
            let mut t_cache = raw(
                cache.as_mut_ptr().cast(),
                [layers, kvstore, dim, 0],
                [kvstore * dim, dim, 1, 0],
                3,
                dtype::U8,
            );
            let code = unsafe {
                ffi::d41f_load_state_to_cache_ref(
                    &t_tensor,
                    &mut t_cache,
                    layers as i32,
                    infer as i32,
                    kvstore as i32,
                    dim as i32,
                    hit,
                    core::ptr::null_mut(),
                )
            };
            assert_eq!(code, status::OK, "hit={hit}: {}", crate::last_error());
            // Kernel model: target = (hit + token) & (kvstore - 1), source =
            // (hit + token) & (infer - 1), one feature_dim-byte row each.
            let mut model = vec![0xEEu8; cache.len()];
            for layer in 0..layers {
                for token in 0..infer {
                    let relative = hit as i64 + token;
                    let source = (relative & (infer - 1)) as i64;
                    let target = (relative & (kvstore - 1)) as i64;
                    let src = ((layer * infer + source) * dim) as usize;
                    let dst = ((layer * kvstore + target) * dim) as usize;
                    model[dst..dst + dim as usize]
                        .copy_from_slice(&tensor[src..src + dim as usize]);
                }
            }
            assert_eq!(cache, model, "hit={hit}: the reference must match the mask model");
        }
    }

    /// The bf16 bit patterns this group round-trips: 0.0/1.0/1.5/-2.0/0.5 plus
    /// 3.0, all exactly representable.
    fn bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        assert_eq!(bits & 0xFFFF, 0, "test value {value} is not bf16 exact");
        (bits >> 16) as u16
    }

    fn f32_of(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    // --- load_paged_kv_cache ------------------------------------------------

    /// cache: 3 blocks x 4 pages x 3 channels, page stride 5 (2 pad), block stride
    /// 21 (1 pad). Value at (block, page, channel) = 100*block + 10*page + channel
    /// so a wrong page or block stride reads a visibly different number.
    fn cache_with_pads() -> (Vec<u16>, Strided3) {
        let layout = Strided3::padded(3, 4, 3, 5, 21);
        let mut data = vec![BF16_SENTINEL; layout.min_len()];
        for block in 0..3 {
            for page in 0..4 {
                for channel in 0..3 {
                    let index = block * 21 + page * 5 + channel;
                    data[index] = bf16((100 * block + 10 * page + channel) as f32);
                }
            }
        }
        (data, layout)
    }

    #[test]
    fn load_paged_kv_cache_bf16_covers_every_element() {
        let (cache, layout) = cache_with_pads();
        // Segment 2 starts at dst 5, so total_k is 7.
        let segments = [
            1, 0, 3, 0, // block 1 pages 0..3 -> kv rows 0..3
            -1, 1, 3, 3, // hole: zeroes at kv rows 3..5
            2, 2, 4, 5, // block 2 pages 2..4 -> kv rows 5..7
        ];
        let mut out = vec![BF16_SENTINEL; 7 * 3];
        load_paged_kv_cache_bf16(&segments, &mut out, &cache, layout).expect("load");
        let expected: Vec<u16> = [100, 101, 102, 110, 111, 112, 120, 121, 122]
            .iter()
            .map(|value| bf16(*value as f32))
            .collect();
        // Rows 0..3 come from block 1, pages 0,1,2 (page stride 5, not 3).
        assert_eq!(&out[0..3], &expected[0..3]);
        assert_eq!(&out[3..6], &expected[3..6]);
        assert_eq!(&out[6..9], &expected[6..9]);
        // Rows 3..5 are the -1 segment: zeros, not the previous content.
        assert_eq!(&out[9..15], &[0u16; 6]);
        // Rows 5..7 come from block 2, pages 2 and 3.
        assert_eq!(&out[15..18], &[bf16(220.0), bf16(221.0), bf16(222.0)]);
        assert_eq!(&out[18..21], &[bf16(230.0), bf16(231.0), bf16(232.0)]);
    }

    #[test]
    fn negative_page_stride_ignored_is_caught() {
        // Same cache read as if it were dense: the values that land in the output
        // would be the pad bytes and the neighbouring pages.
        let (cache, layout) = cache_with_pads();
        let segments = [1, 0, 2, 0];
        let mut out = vec![BF16_SENTINEL; 6];
        load_paged_kv_cache_bf16(&segments, &mut out, &cache, layout).expect("load");
        assert_eq!(out, vec![bf16(100.0), bf16(101.0), bf16(102.0), bf16(110.0), bf16(111.0), bf16(112.0)]);
        // Block 1 starts at element 21 and its page stride is 5, so a dense read
        // would walk into the page pad after the first page.
        let dense_wrong = &cache[21..27];
        assert_eq!(&dense_wrong[0..3], &[bf16(100.0), bf16(101.0), bf16(102.0)]);
        assert_eq!(dense_wrong[3], BF16_SENTINEL);
        assert_ne!(out.as_slice(), dense_wrong);
    }

    #[test]
    fn load_paged_kv_cache_rejects_a_bad_segment_before_writing() {
        let (cache, layout) = cache_with_pads();
        // dst 5 + 3 tokens overruns total_k = 6.
        let segments = [1, 0, 3, 5];
        let mut out = vec![BF16_SENTINEL; 6];
        let error = load_paged_kv_cache_bf16(&segments, &mut out, &cache, layout)
            .expect_err("segment overruns kv");
        assert!(error.contains("outside kv"), "unexpected error: {error}");
        assert!(out.iter().all(|slot| *slot == BF16_SENTINEL));
    }

    #[test]
    fn load_paged_kv_cache_rejects_a_page_stride_smaller_than_the_page() {
        let (cache, _) = cache_with_pads();
        // Page stride 2 < page width 3: overlapping pages, rejected by the shim.
        let segments = [1, 0, 2, 0];
        let mut out = vec![BF16_SENTINEL; 4];
        let tp = raw(cache.as_ptr().cast_mut().cast(), [3, 4, 3, 0], [8, 2, 1, 0], 3, dtype::BF16);
        let tseg = raw(segments.as_ptr().cast_mut().cast(), [1, 4, 0, 0], [4, 1, 0, 0], 2, dtype::I32);
        let mut tkv = raw(out.as_mut_ptr().cast(), [2, 2, 0, 0], [2, 1, 0, 0], 2, dtype::BF16);
        // SAFETY: every descriptor points at a live buffer that outlives the call.
        let code = unsafe {
            ffi::d41f_load_paged_kv_cache(
                &tseg,
                &mut tkv,
                core::ptr::null_mut(),
                &tp,
                core::ptr::null(),
                4,
                mode::LOAD_BF16,
                sf::UE8M0,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(crate::last_error().contains("page stride"), "{}", crate::last_error());
        assert!(out.iter().all(|slot| *slot == BF16_SENTINEL));
    }

    #[test]
    fn load_paged_kv_cache_dequant_applies_the_scale_exponent() {
        // One block, 2 pages, 4 channels, groups of 2 -> 2 scales per page.
        // fp8 1.0 = 0x38, -2.0 = 0xC0, 0.5 = 0x30, 0.25 = 0x28.
        let cache_layout = Strided3::dense(1, 2, 4);
        let sf_layout = Strided3::dense(1, 2, 2);
        let cache = [0x38u8, 0xC0, 0x30, 0x28, 0x38, 0x38, 0x38, 0x38];
        // Page 0 scales: 2^0 and 2^-1. Page 1: 2^1 and 2^-2.
        let scales = [127u8, 126, 128, 125];
        let segments = [0, 0, 2, 0];
        let mut out = vec![BF16_SENTINEL; 8];
        load_paged_kv_cache_dequant(
            &segments,
            &mut out,
            &cache,
            cache_layout,
            Scales::U8(&scales),
            sf_layout,
            sf::UE8M0,
            2,
        )
        .expect("dequant");
        assert_eq!(
            out,
            vec![
                bf16(1.0),
                bf16(-2.0),
                bf16(0.25),
                bf16(0.125),
                bf16(2.0),
                bf16(2.0),
                bf16(0.25),
                bf16(0.25),
            ]
        );
        // Without the scale the first page would read 1.0/-2.0/0.5/0.25.
        assert_ne!(&out[2..4], &[bf16(0.5), bf16(0.25)]);
    }

    #[test]
    fn load_paged_kv_cache_dequant_fp32_scales_match_the_exponent_form() {
        let cache_layout = Strided3::dense(1, 1, 2);
        let sf_layout = Strided3::dense(1, 1, 1);
        let cache = [0x38u8, 0x38];
        let segments = [0, 0, 1, 0];
        let mut from_bytes = vec![BF16_SENTINEL; 2];
        load_paged_kv_cache_dequant(
            &segments,
            &mut from_bytes,
            &cache,
            cache_layout,
            Scales::U8(&[129u8]),
            sf_layout,
            sf::UE8M0,
            2,
        )
        .expect("ue8m0");
        let mut from_words = vec![BF16_SENTINEL; 2];
        load_paged_kv_cache_dequant(
            &segments,
            &mut from_words,
            &cache,
            cache_layout,
            Scales::F32(&[4.0f32]),
            sf_layout,
            sf::FP32,
            2,
        )
        .expect("fp32");
        // 129 - 127 = 2, so the ue8m0 byte means 2^2 == 4.0.
        assert_eq!(from_bytes, from_words);
        assert_eq!(from_bytes, vec![bf16(4.0), bf16(4.0)]);
    }

    #[test]
    fn load_paged_kv_cache_index_copies_both_rows() {
        let cache_layout = Strided3::padded(2, 2, 3, 4, 9);
        let sf_layout = Strided3::padded(2, 2, 2, 3, 7);
        let mut cache = vec![BYTE_SENTINEL; cache_layout.min_len()];
        let mut cache_sf = vec![BYTE_SENTINEL; sf_layout.min_len()];
        for block in 0..2 {
            for page in 0..2 {
                for channel in 0..3 {
                    cache[block * 9 + page * 4 + channel] = (10 * block + page) as u8;
                }
                for scale in 0..2 {
                    cache_sf[block * 7 + page * 3 + scale] = (100 + 10 * block + page) as u8;
                }
            }
        }
        let segments = [1, 0, 2, 0, -1, 0, 1, 2];
        let mut out = vec![BYTE_SENTINEL; 3 * 3];
        let mut out_sf = vec![BYTE_SENTINEL; 3 * 2];
        load_paged_kv_cache_index(
            &segments,
            &mut out,
            &mut out_sf,
            &cache,
            cache_layout,
            &cache_sf,
            sf_layout,
        )
        .expect("index");
        assert_eq!(&out[0..3], &[10, 10, 10]);
        assert_eq!(&out[3..6], &[11, 11, 11]);
        assert_eq!(&out[6..9], &[0, 0, 0]);
        assert_eq!(&out_sf[0..2], &[110, 110]);
        assert_eq!(&out_sf[2..4], &[111, 111]);
        assert_eq!(&out_sf[4..6], &[0, 0]);
    }

    // --- store_kv_cache -----------------------------------------------------

    /// cache: 2 blocks x 3 pages x 2 channels, page stride 4 (2 pad), block stride
    /// 14 (2 pad). Every byte starts at the sentinel.
    fn empty_cache() -> (Vec<u16>, Strided3) {
        let layout = Strided3::padded(2, 3, 2, 4, 14);
        (vec![BF16_SENTINEL; layout.min_len()], layout)
    }

    #[test]
    fn store_kv_cache_bf16_writes_only_the_mapped_pages() {
        let (mut cache, layout) = empty_cache();
        // Row pad on kv as well: stride 3 for 2 channels.
        let kv_layout = Strided2::padded(4, 2, 3);
        let mut kv = vec![BF16_SENTINEL; kv_layout.min_len()];
        for row in 0..4 {
            kv[row * 3] = bf16((10 * row) as f32);
            kv[row * 3 + 1] = bf16((10 * row + 1) as f32);
        }
        let slots = [4, 0, -1, 1];
        store_kv_cache_bf16(&kv, kv_layout, &mut cache, layout, &slots).expect("store");
        // slot 4 -> block 1 page 1; slot 0 -> block 0 page 0; slot 1 -> block 0 page 1.
        assert_eq!(&cache[0..2], &[bf16(10.0), bf16(11.0)]);
        assert_eq!(&cache[4..6], &[bf16(30.0), bf16(31.0)]);
        assert_eq!(&cache[14 + 4..14 + 6], &[bf16(0.0), bf16(1.0)]);
        // Every pad and every unmapped page still holds the sentinel.
        for (index, slot) in cache.iter().enumerate() {
            let touched = index < 2 || (4..6).contains(&index) || (18..20).contains(&index);
            if !touched {
                assert_eq!(*slot, BF16_SENTINEL, "cache[{index}] was clobbered");
            }
        }
    }

    #[test]
    fn negative_page_stride_ignored_is_caught_on_the_write_side() {
        let (mut cache, layout) = empty_cache();
        let kv_layout = Strided2::dense(1, 2);
        let kv = [bf16(1.0), bf16(2.0)];
        // slot 1 -> block 0, page 1: that page starts at element 4, not at 2.
        store_kv_cache_bf16(&kv, kv_layout, &mut cache, layout, &[1]).expect("store");
        assert_eq!(&cache[4..6], &[bf16(1.0), bf16(2.0)]);
        assert_eq!(cache[2], BF16_SENTINEL);
        assert_eq!(cache[3], BF16_SENTINEL);
        // A dense writer would have landed at 2..4.
        assert_ne!(&cache[2..4], &[bf16(1.0), bf16(2.0)]);
    }

    #[test]
    fn negative_block_index_off_by_one_is_caught() {
        let (mut cache, layout) = empty_cache();
        let kv_layout = Strided2::dense(1, 2);
        let kv = [bf16(7.0), bf16(8.0)];
        // slot 4 is block 1 page 1 -> element 14 + 4 = 18. Off by one block would
        // land at element 4, off by one page at 16.
        store_kv_cache_bf16(&kv, kv_layout, &mut cache, layout, &[4]).expect("store");
        assert_eq!(&cache[18..20], &[bf16(7.0), bf16(8.0)]);
        assert_eq!(cache[4], BF16_SENTINEL);
        assert_eq!(cache[16], BF16_SENTINEL);
    }

    #[test]
    fn store_kv_cache_rejects_a_slot_out_of_range_and_writes_nothing() {
        let (mut cache, layout) = empty_cache();
        let kv_layout = Strided2::dense(2, 2);
        let kv = [bf16(1.0), bf16(2.0), bf16(3.0), bf16(4.0)];
        // 2 blocks * 3 pages = 6 slots, so 6 is out of range.
        let error = store_kv_cache_bf16(&kv, kv_layout, &mut cache, layout, &[0, 6])
            .expect_err("slot out of range");
        assert!(error.contains("outside"), "unexpected error: {error}");
        assert!(cache.iter().all(|slot| *slot == BF16_SENTINEL));
    }

    #[test]
    fn store_kv_cache_fp8_applies_the_scale_exponent() {
        // 1 block x 2 pages x 4 channels, groups of 2 -> 2 scales per page.
        let cache_layout = Strided3::dense(1, 2, 4);
        let sf_layout = Strided3::dense(1, 2, 2);
        let kv_layout = Strided2::dense(1, 4);
        // group 0 amax 2.0 -> exp 7 -> multiplier 128; group 1 amax 0.5 -> exp 9.
        let kv = [bf16(1.0), bf16(-2.0), bf16(0.5), bf16(0.25)];
        let mut cache = vec![BYTE_SENTINEL; cache_layout.min_len()];
        let mut scales = vec![BYTE_SENTINEL; sf_layout.min_len()];
        store_kv_cache_fp8(
            &kv,
            kv_layout,
            &mut cache,
            cache_layout,
            ScalesMut::U8(&mut scales),
            sf_layout,
            &[1],
            sf::UE8M0,
            2,
        )
        .expect("store fp8");
        // 1.0 * 128 = 128 = 0x70, -2.0 * 128 = -256 = 0xF8,
        // 0.5 * 512 = 256 = 0x78, 0.25 * 512 = 128 = 0x70.
        assert_eq!(&cache[4..8], &[0x70, 0xF8, 0x78, 0x70]);
        // -exp + 127: 7 -> 120, 9 -> 118.
        assert_eq!(&scales[2..4], &[120, 118]);
        assert_eq!(&cache[0..4], &[BYTE_SENTINEL; 4]);
        assert_eq!(&scales[0..2], &[BYTE_SENTINEL; 2]);
    }

    #[test]
    fn negative_scale_exponent_not_applied_is_caught() {
        let cache_layout = Strided3::dense(1, 1, 2);
        let sf_layout = Strided3::dense(1, 1, 1);
        let kv = [bf16(1.0), bf16(2.0)];
        let mut cache = vec![BYTE_SENTINEL; cache_layout.min_len()];
        let mut scales = vec![BYTE_SENTINEL; sf_layout.min_len()];
        store_kv_cache_fp8(
            &kv,
            Strided2::dense(1, 2),
            &mut cache,
            cache_layout,
            ScalesMut::U8(&mut scales),
            sf_layout,
            &[0],
            sf::UE8M0,
            2,
        )
        .expect("store fp8");
        // amax 2.0 -> exp 7 -> multiplier 128: 1.0 becomes 128 (0x70) and 2.0
        // becomes 256 (0x78), not the bare 0x38 and 0x40.
        assert_eq!(cache, vec![0x70, 0x78]);
        assert_ne!(cache, vec![0x38, 0x40]);
        assert_eq!(scales, vec![120]);
    }

    #[test]
    fn store_kv_cache_fp8_fp32_scales_encode_two_to_the_minus_exp() {
        let cache_layout = Strided3::dense(1, 1, 2);
        let sf_layout = Strided3::dense(1, 1, 1);
        let kv = [bf16(1.0), bf16(-2.0)];
        let mut cache = vec![BYTE_SENTINEL; cache_layout.min_len()];
        let mut scales = vec![0.0f32; sf_layout.min_len()];
        store_kv_cache_fp8(
            &kv,
            Strided2::dense(1, 2),
            &mut cache,
            cache_layout,
            ScalesMut::F32(&mut scales),
            sf_layout,
            &[0],
            sf::FP32,
            2,
        )
        .expect("store fp8");
        assert_eq!(cache, vec![0x70, 0xF8]);
        // exp = 7, so the stored multiplier is 2^-7.
        assert_eq!(scales, vec![2.0f32.powi(-7)]);
    }

    #[test]
    fn store_kv_cache_fp8_zero_fills_the_scale_tail() {
        // sf_dim 3 > valid_groups 2: the third scale must be zeroed.
        let cache_layout = Strided3::dense(1, 1, 4);
        let sf_layout = Strided3::dense(1, 1, 3);
        let kv = [bf16(1.0), bf16(2.0), bf16(0.5), bf16(0.25)];
        let mut cache = vec![BYTE_SENTINEL; cache_layout.min_len()];
        let mut scales = vec![BYTE_SENTINEL; sf_layout.min_len()];
        store_kv_cache_fp8(
            &kv,
            Strided2::dense(1, 4),
            &mut cache,
            cache_layout,
            ScalesMut::U8(&mut scales),
            sf_layout,
            &[0],
            sf::UE8M0,
            2,
        )
        .expect("store fp8");
        assert_eq!(scales[2], 0);
        assert_ne!(scales[1], 0);
    }

    #[test]
    fn store_kv_cache_rejects_a_group_size_that_does_not_divide_the_row() {
        let cache_layout = Strided3::dense(1, 1, 4);
        let sf_layout = Strided3::dense(1, 1, 2);
        let kv = [bf16(1.0); 4];
        let mut cache = vec![BYTE_SENTINEL; cache_layout.min_len()];
        let mut scales = vec![BYTE_SENTINEL; sf_layout.min_len()];
        let error = store_kv_cache_fp8(
            &kv,
            Strided2::dense(1, 4),
            &mut cache,
            cache_layout,
            ScalesMut::U8(&mut scales),
            sf_layout,
            &[0],
            sf::UE8M0,
            3,
        )
        .expect_err("group_size 3 does not divide 4");
        assert!(error.contains("group_size"), "unexpected error: {error}");
        assert!(cache.iter().all(|byte| *byte == BYTE_SENTINEL));
        assert!(scales.iter().all(|byte| *byte == BYTE_SENTINEL));
    }

    // --- state_cache --------------------------------------------------------

    /// token stride 3 for feature_dim 2 (1 pad), layer stride 10 (1 more pad).
    fn tensor_layout(num_layers: usize, block: usize) -> Strided3 {
        Strided3::padded(num_layers, block, 2, 3, block * 3 + 1)
    }

    fn filled(layout: Strided3, base: u8) -> Vec<u8> {
        let mut data = vec![BYTE_SENTINEL; layout.min_len()];
        for layer in 0..layout.dim0 {
            for token in 0..layout.dim1 {
                for feature in 0..layout.dim2 {
                    data[layer * layout.layer_stride + token * layout.token_stride + feature] =
                        base + (10 * layer + token) as u8 + feature as u8;
                }
            }
        }
        data
    }

    #[test]
    fn select_state_slice_wraps_the_ring_and_keeps_the_pads() {
        let tensor = tensor_layout(2, 3);
        let cache = tensor_layout(2, 5);
        let cache_data = filled(cache, 0);
        let mut out = vec![BYTE_SENTINEL; tensor.min_len()];
        // start = 1 - 3 = -2: sources 3,4,0 and targets 1,2,0.
        select_state_slice(&mut out, tensor, &cache_data, cache, 1).expect("select");
        let at = |layer: usize, token: usize, feature: usize| -> u8 {
            out[layer * tensor.layer_stride + token * tensor.token_stride + feature]
        };
        assert_eq!(at(0, 1, 0), 3);
        assert_eq!(at(0, 1, 1), 4);
        assert_eq!(at(0, 2, 0), 4);
        assert_eq!(at(0, 0, 0), 0);
        assert_eq!(at(1, 1, 0), 13);
        assert_eq!(at(1, 0, 1), 11);
        // The token pad of every row and the layer pad still hold the sentinel.
        for layer in 0..2 {
            for token in 0..3 {
                let index = layer * tensor.layer_stride + token * tensor.token_stride + 2;
                if index < out.len() {
                    assert_eq!(out[index], BYTE_SENTINEL, "pad at layer {layer} token {token}");
                }
            }
        }
        assert_eq!(out[tensor.layer_stride - 1], BYTE_SENTINEL);
    }

    #[test]
    fn negative_select_state_slice_off_by_one_token_is_caught() {
        let tensor = tensor_layout(1, 3);
        let cache = tensor_layout(1, 5);
        let cache_data = filled(cache, 0);
        let mut out = vec![BYTE_SENTINEL; tensor.min_len()];
        select_state_slice(&mut out, tensor, &cache_data, cache, 1).expect("select");
        // Correct: target 1 <- source 3. The off-by-one variant maps target 1 to
        // source 2 or 4, which are different bytes.
        assert_eq!(out[tensor.token_stride], 3);
        assert_ne!(out[tensor.token_stride], 2);
        assert_ne!(out[tensor.token_stride], 4);
    }

    #[test]
    fn load_state_to_cache_wraps_the_ring_in_the_other_direction() {
        let tensor = tensor_layout(1, 3);
        let cache = tensor_layout(1, 5);
        let tensor_data = filled(tensor, 0);
        let mut out = vec![BYTE_SENTINEL; cache.min_len()];
        load_state_to_cache(&tensor_data, tensor, &mut out, cache, 3).expect("scatter");
        let at = |token: usize, feature: usize| -> u8 { out[token * cache.token_stride + feature] };
        // source = (3 + t) % 3 = 0,1,2 and target = (3 + t - 3) % 5 = 0,1,2.
        for token in 0..3 {
            assert_eq!(at(token, 0), token as u8);
            assert_eq!(at(token, 1), token as u8 + 1);
        }
        // Tokens 3 and 4 of the ring were not written.
        for token in 3..5 {
            for feature in 0..2 {
                assert_eq!(at(token, feature), BYTE_SENTINEL);
            }
        }
    }

    #[test]
    fn state_cache_round_trip_restores_the_cache_rows() {
        let tensor = tensor_layout(2, 4);
        let cache = tensor_layout(2, 8);
        let tensor_data = filled(tensor, 0);
        let mut cache_data = vec![BYTE_SENTINEL; cache.min_len()];
        load_state_to_cache(&tensor_data, tensor, &mut cache_data, cache, 6).expect("scatter");
        let mut back = vec![BYTE_SENTINEL; tensor.min_len()];
        select_state_slice(&mut back, tensor, &cache_data, cache, 6).expect("select");
        for layer in 0..2 {
            for token in 0..4 {
                for feature in 0..2 {
                    let index = layer * tensor.layer_stride + token * tensor.token_stride + feature;
                    assert_eq!(back[index], tensor_data[index], "round trip at {index}");
                }
            }
        }
    }

    #[test]
    fn select_state_slice_rejects_an_overlapping_layer_stride() {
        let cache = tensor_layout(2, 5);
        let cache_data = filled(cache, 0);
        // Layer stride 5 * 3 = 15 is fine, 8 overlaps the next layer: the shim
        // must reject instead of writing across the boundary.
        let bad = Strided3::padded(2, 3, 2, 3, 8);
        let mut out = vec![BYTE_SENTINEL; bad.min_len()];
        let error = select_state_slice(&mut out, bad, &cache_data, cache, 1)
            .expect_err("overlapping layers");
        assert!(error.contains("layer stride"), "unexpected error: {error}");
        assert!(out.iter().all(|byte| *byte == BYTE_SENTINEL));
    }

    #[test]
    fn state_cache_rejects_scalars_that_disagree_with_the_descriptor() {
        // The safe wrappers derive the factory scalars from the descriptor; this
        // raw call passes num_layers = 3 for a 2-layer view and must be rejected
        // before any byte is written.
        let cache = tensor_layout(2, 5);
        let cache_data = filled(cache, 0);
        let tensor = tensor_layout(2, 3);
        let mut out = vec![BYTE_SENTINEL; tensor.min_len()];
        let mut ttensor = tensor.to_tensor(out.as_mut_ptr().cast(), dtype::U8);
        let tcache = cache.to_tensor(cache_data.as_ptr().cast_mut().cast(), dtype::U8);
        // SAFETY: both descriptors point at live buffers that outlive the call.
        let code = unsafe {
            ffi::d41f_select_state_slice(
                &mut ttensor,
                &tcache,
                3,
                3,
                5,
                2,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(crate::last_error().contains("expected"), "{}", crate::last_error());
        assert!(out.iter().all(|byte| *byte == BYTE_SENTINEL));
    }

    #[test]
    fn state_cache_rejects_a_non_u8_dtype() {
        let cache = tensor_layout(1, 5);
        let cache_data = filled(cache, 0);
        let tensor = tensor_layout(1, 2);
        let mut out = vec![0f32; tensor.min_len()];
        let mut ttensor = raw(
            out.as_mut_ptr().cast(),
            [1, 2, 2, 0],
            [tensor.layer_stride as i64, tensor.token_stride as i64, 1, 0],
            3,
            dtype::F32,
        );
        let tcache = raw(
            cache_data.as_ptr().cast_mut().cast(),
            [1, 5, 2, 0],
            [cache.layer_stride as i64, cache.token_stride as i64, 1, 0],
            3,
            dtype::U8,
        );
        // SAFETY: both descriptors point at live buffers that outlive the call.
        let code = unsafe {
            ffi::d41f_select_state_slice(&mut ttensor, &tcache, 1, 2, 5, 2, 1, core::ptr::null_mut())
        };
        assert_eq!(code, status::ERR_UNSUPPORTED);
        assert!(crate::last_error().contains("u8"), "{}", crate::last_error());
    }
}

/// CUDA vs host-oracle parity for this group's dispatching entries.
///
/// Compiled only in a `DS41F_WITH_CUDA_OPS=1` test build, so the sandbox reports
/// zero of these tests even under `--ignored`. On a GPU host run:
/// `cargo test -p ds41f-shim -- --ignored cuda_parity`.
///
/// Every test asserts `d41f_cuda_ops_active() == 1` first (that value can only
/// come from an nvcc-compiled launcher), then after each dispatch asserts the
/// variant name recorded by the launcher, so a host-reference fallback cannot
/// masquerade as a CUDA run. Inputs and outputs live in `cudaMalloc` memory:
/// the kernels are device code, so passing host pointers would fault on the
/// B200 instead of comparing anything. The oracle side is `d41f_<op>_ref`, run
/// on host copies of the same inputs.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::status;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn d41f_cuda_ops_active() -> u32;
        fn d41f_cuda_w4b_gather_kvcache_variant_count() -> i32;
        fn d41f_cuda_w4b_gather_kvcache_last_variant() -> *const core::ffi::c_char;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;

    struct Dev {
        ptr: *mut c_void,
        bytes: usize,
    }

    impl Dev {
        fn new(bytes: usize) -> Dev {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { cudaMalloc(&mut ptr, bytes.max(1)) };
            assert_eq!(rc, 0, "cudaMalloc({bytes})");
            Dev { ptr, bytes }
        }

        fn put<T: Copy>(&self, values: &[T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "put size");
            let rc = unsafe { cudaMemcpy(self.ptr, values.as_ptr().cast(), self.bytes, H2D) };
            assert_eq!(rc, 0, "cudaMemcpy H2D");
        }

        fn get<T: Copy>(&self, values: &mut [T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "get size");
            let rc = unsafe { cudaMemcpy(values.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) };
            assert_eq!(rc, 0, "cudaMemcpy D2H");
        }
    }

    impl Drop for Dev {
        fn drop(&mut self) {
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }

    fn t1(ptr: *mut c_void, len: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype: dtype_code,
        }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, row_stride: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [row_stride, 1, 0, 0],
            ndim: 2,
            dtype: dtype_code,
        }
    }

    fn t3(
        ptr: *mut c_void,
        dim0: i64,
        dim1: i64,
        dim2: i64,
        layer_stride: i64,
        token_stride: i64,
        dtype_code: i32,
    ) -> Tensor {
        Tensor {
            data: ptr,
            shape: [dim0, dim1, dim2, 0],
            stride: [layer_stride, token_stride, 1, 0],
            ndim: 3,
            dtype: dtype_code,
        }
    }

    fn det_u8(len: usize, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 9) as u8
            })
            .collect()
    }

    fn det_u16(len: usize, seed: u32) -> Vec<u16> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as u16
            })
            .collect()
    }

    fn det_i32(len: usize, seed: u32) -> Vec<i32> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 8) & 0x3fff) as i32
            })
            .collect()
    }

    fn assert_cuda_path() {
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { d41f_cuda_w4b_gather_kvcache_variant_count() },
            10,
            "launcher variant count"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_w4b_gather_kvcache_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    /// Reports where two buffers diverge instead of dumping them: the first
    /// differing index, how many elements differ, and the window around the first
    /// difference. A mapping error shows an aligned, repeating pattern; a buffer
    /// that another test's kernel walked over shows unrelated values. `T` is the
    /// element type of the buffer (u8, u16 for bf16, i32 for the scale words).
    fn assert_bytes_eq<T: PartialEq + Copy + core::fmt::Debug>(label: &str, got: &[T], want: &[T]) {
        assert_eq!(got.len(), want.len(), "{label}: length");
        let mut differing = 0usize;
        let mut first = 0usize;
        for (index, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            if a != b {
                if differing == 0 {
                    first = index;
                }
                differing += 1;
            }
        }
        if differing == 0 {
            return;
        }
        let lo = first.saturating_sub(8);
        let hi = (first + 24).min(got.len());
        panic!(
            "{label}: {differing} of {} elements differ, first at index {first} \
             (got {:?}, want {:?}), window [{lo}..{hi}) got={:?} want={:?}",
            got.len(),
            got[first],
            want[first],
            &got[lo..hi],
            &want[lo..hi]
        );
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_load_paged_kv_cache() {
        assert_cuda_path();
        // Bound variants: load_paged_kv_cache_tl/{bf16_bs64,
        // fp8cast_ue8m0_bs64, mxue8m0_nocast_bs64}. One segment list for all
        // three: two copied ranges, one hole, and one tail page.
        let segments = [1i32, 0, 2, 0, -1, 2, 4, 2, 0, 63, 64, 4];
        let total_k = 5i64;

        // --- (a) bf16_bs64: 128-value page, padded page/block strides.
        {
            let variant = "load_paged_kv_cache_tl/bf16_bs64";
            let (page, block) = (136i64, 8708i64);
            let mut value = det_u16((block + 64 * page) as usize, 31);
            let mut cuda_kv = vec![0xAAAAu16; (total_k * 128) as usize];
            let mut ref_kv = cuda_kv.clone();

            let d_segments = Dev::new(core::mem::size_of_val(&segments));
            d_segments.put(&segments);
            let d_value = Dev::new(core::mem::size_of_val(&value[..]));
            d_value.put(&value);
            let d_kv = Dev::new(core::mem::size_of_val(&cuda_kv[..]));
            d_kv.put(&cuda_kv);

            let t_segments = t2(d_segments.ptr, 3, 4, 4, dtype::I32);
            let t_value = t3(d_value.ptr, 2, 64, 128, block, page, dtype::BF16);
            let mut t_kv = t2(d_kv.ptr, total_k, 128, 128, dtype::BF16);
            let code = unsafe {
                ffi::d41f_load_paged_kv_cache_impl(
                    &t_segments,
                    &mut t_kv,
                    core::ptr::null_mut(),
                    &t_value,
                    core::ptr::null(),
                    64,
                    mode::LOAD_BF16,
                    sf::UE8M0,
                    0,
                    crate::stream::entry_or_refuse("d41f_load_paged_kv_cache_impl"),
                )
            };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            assert_variant(variant);
            d_kv.get(&mut cuda_kv);

            let t_segments =
                t2(segments.as_ptr() as *mut c_void, 3, 4, 4, dtype::I32);
            let t_value =
                t3(value.as_mut_ptr().cast(), 2, 64, 128, block, page, dtype::BF16);
            let mut t_kv = t2(ref_kv.as_mut_ptr().cast(), total_k, 128, 128, dtype::BF16);
            let code = unsafe {
                ffi::d41f_load_paged_kv_cache_ref(
                    &t_segments,
                    &mut t_kv,
                    core::ptr::null_mut(),
                    &t_value,
                    core::ptr::null(),
                    64,
                    mode::LOAD_BF16,
                    sf::UE8M0,
                    0,
                    crate::stream::entry_or_refuse("d41f_load_paged_kv_cache_ref"),
                )
            };
            assert_eq!(code, status::OK, "ref {variant}: {}", crate::last_error());
            assert_bytes_eq(&format!("{variant}: kv"), &cuda_kv, &ref_kv);
        }

        // --- (b) fp8cast_ue8m0_bs64: 512 fp8 values, 16 ue8m0 scales per page.
        {
            let variant = "load_paged_kv_cache_tl/fp8cast_ue8m0_bs64";
            let (page, block) = (528i64, 33808i64);
            let (sf_page, sf_block) = (16i64, 1040i64);
            // Keep the e4m3 exponent field below 15: those bytes are NaN and the
            // device conversion and the oracle would disagree by design.
            let mut value: Vec<u8> = det_u8((block + 64 * page) as usize, 41)
                .into_iter()
                .map(|byte| if (byte >> 3) & 0xF == 0xF { byte ^ 0x08 } else { byte })
                .collect();
            let mut sf: Vec<u8> = det_u8((sf_block + 64 * sf_page) as usize, 43)
                .into_iter()
                .map(|byte| 110 + byte % 32)
                .collect();
            let mut cuda_kv = vec![0xAAAAu16; (total_k * 512) as usize];
            let mut ref_kv = cuda_kv.clone();

            let d_segments = Dev::new(core::mem::size_of_val(&segments));
            d_segments.put(&segments);
            let d_value = Dev::new(value.len());
            d_value.put(&value);
            let d_sf = Dev::new(sf.len());
            d_sf.put(&sf);
            let d_kv = Dev::new(core::mem::size_of_val(&cuda_kv[..]));
            d_kv.put(&cuda_kv);

            let t_segments = t2(d_segments.ptr, 3, 4, 4, dtype::I32);
            let t_value = t3(d_value.ptr, 2, 64, 512, block, page, dtype::FP8_E4M3);
            let t_sf = t3(d_sf.ptr, 2, 64, 16, sf_block, sf_page, dtype::U8);
            let mut t_kv = t2(d_kv.ptr, total_k, 512, 512, dtype::BF16);
            let code = unsafe {
                ffi::d41f_load_paged_kv_cache_impl(
                    &t_segments,
                    &mut t_kv,
                    core::ptr::null_mut(),
                    &t_value,
                    &t_sf,
                    64,
                    mode::LOAD_DEQUANT,
                    sf::UE8M0,
                    32,
                    crate::stream::entry_or_refuse("d41f_load_paged_kv_cache_impl"),
                )
            };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            assert_variant(variant);
            d_kv.get(&mut cuda_kv);

            let t_segments =
                t2(segments.as_ptr() as *mut c_void, 3, 4, 4, dtype::I32);
            let t_value =
                t3(value.as_mut_ptr().cast(), 2, 64, 512, block, page, dtype::FP8_E4M3);
            let t_sf = t3(sf.as_mut_ptr().cast(), 2, 64, 16, sf_block, sf_page, dtype::U8);
            let mut t_kv = t2(ref_kv.as_mut_ptr().cast(), total_k, 512, 512, dtype::BF16);
            let code = unsafe {
                ffi::d41f_load_paged_kv_cache_ref(
                    &t_segments,
                    &mut t_kv,
                    core::ptr::null_mut(),
                    &t_value,
                    &t_sf,
                    64,
                    mode::LOAD_DEQUANT,
                    sf::UE8M0,
                    32,
                    crate::stream::entry_or_refuse("d41f_load_paged_kv_cache_ref"),
                )
            };
            assert_eq!(code, status::OK, "ref {variant}: {}", crate::last_error());
            assert_bytes_eq(&format!("{variant}: kv"), &cuda_kv, &ref_kv);
        }

        // --- (c) mxue8m0_nocast_bs64: 128 one-byte values and one int32 scale
        // word per page.
        {
            let variant = "load_paged_kv_cache_tl/mxue8m0_nocast_bs64";
            let (page, block) = (160i64, 10272i64);
            let (sf_page, sf_block) = (1i64, 65i64);
            let mut value = det_u8((block + 64 * page) as usize, 47);
            let mut cache_sf = det_i32((sf_block + 64 * sf_page) as usize, 53);
            let mut cuda_kv = vec![0x5Au8; (total_k * 128) as usize];
            let mut ref_kv = cuda_kv.clone();
            let mut cuda_kv_sf = vec![0x5A5A_5A5Ai32; total_k as usize];
            let mut ref_kv_sf = cuda_kv_sf.clone();

            let d_segments = Dev::new(core::mem::size_of_val(&segments));
            d_segments.put(&segments);
            let d_value = Dev::new(value.len());
            d_value.put(&value);
            let d_cache_sf = Dev::new(core::mem::size_of_val(&cache_sf[..]));
            d_cache_sf.put(&cache_sf);
            let d_kv = Dev::new(cuda_kv.len());
            d_kv.put(&cuda_kv);
            let d_kv_sf = Dev::new(core::mem::size_of_val(&cuda_kv_sf[..]));
            d_kv_sf.put(&cuda_kv_sf);

            let t_segments = t2(d_segments.ptr, 3, 4, 4, dtype::I32);
            let t_value = t3(d_value.ptr, 2, 64, 128, block, page, dtype::U8);
            let t_cache_sf = t3(d_cache_sf.ptr, 2, 64, 1, sf_block, sf_page, dtype::I32);
            let mut t_kv = t2(d_kv.ptr, total_k, 128, 128, dtype::U8);
            let mut t_kv_sf = t1(d_kv_sf.ptr, total_k, dtype::I32);
            let code = unsafe {
                ffi::d41f_load_paged_kv_cache_impl(
                    &t_segments,
                    &mut t_kv,
                    &mut t_kv_sf,
                    &t_value,
                    &t_cache_sf,
                    64,
                    mode::LOAD_INDEX,
                    sf::UE8M0,
                    0,
                    crate::stream::entry_or_refuse("d41f_load_paged_kv_cache_impl"),
                )
            };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            assert_variant(variant);
            d_kv.get(&mut cuda_kv);
            d_kv_sf.get(&mut cuda_kv_sf);

            let t_segments =
                t2(segments.as_ptr() as *mut c_void, 3, 4, 4, dtype::I32);
            let t_value = t3(value.as_mut_ptr().cast(), 2, 64, 128, block, page, dtype::U8);
            let t_cache_sf =
                t3(cache_sf.as_mut_ptr().cast(), 2, 64, 1, sf_block, sf_page, dtype::I32);
            let mut t_kv = t2(ref_kv.as_mut_ptr().cast(), total_k, 128, 128, dtype::U8);
            let mut t_kv_sf = t1(ref_kv_sf.as_mut_ptr().cast(), total_k, dtype::I32);
            let code = unsafe {
                ffi::d41f_load_paged_kv_cache_ref(
                    &t_segments,
                    &mut t_kv,
                    &mut t_kv_sf,
                    &t_value,
                    &t_cache_sf,
                    64,
                    mode::LOAD_INDEX,
                    sf::UE8M0,
                    0,
                    crate::stream::entry_or_refuse("d41f_load_paged_kv_cache_ref"),
                )
            };
            assert_eq!(code, status::OK, "ref {variant}: {}", crate::last_error());
            assert_bytes_eq(&format!("{variant}: kv"), &cuda_kv, &ref_kv);
            assert_bytes_eq(&format!("{variant}: kv_sf"), &cuda_kv_sf, &ref_kv_sf);
        }
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_store_kv_cache() {
        assert_cuda_path();
        // Bound variants: store_kv_cache_tl/{bf16_bs64, fp8_ue8m0_bs64}.

        // --- (a) bf16_bs64: 128-wide rows, padded kv row stride.
        {
            let variant = "store_kv_cache_tl/bf16_bs64";
            let n = 40i64;
            let (kv_row, page, block) = (144i64, 128i64, 8208i64);
            let mut kv = det_u16((39 * kv_row + 128) as usize, 61);
            let mut slots = vec![0i32; n as usize];
            for (row, slot) in slots.iter_mut().enumerate() {
                *slot = if row % 7 == 0 { -1 } else { (row as i32 * 13) % 128 };
            }
            let mut cuda_cache = vec![0xAAAAu16; (block + 64 * page) as usize];
            let mut ref_cache = cuda_cache.clone();

            let d_kv = Dev::new(core::mem::size_of_val(&kv[..]));
            d_kv.put(&kv);
            let d_slots = Dev::new(core::mem::size_of_val(&slots[..]));
            d_slots.put(&slots);
            let d_cache = Dev::new(core::mem::size_of_val(&cuda_cache[..]));
            d_cache.put(&cuda_cache);

            let t_kv = t2(d_kv.ptr, n, 128, kv_row, dtype::BF16);
            let t_slots = t1(d_slots.ptr, n, dtype::I32);
            let mut t_cache = t3(d_cache.ptr, 2, 64, 128, block, page, dtype::BF16);
            let code = unsafe {
                ffi::d41f_store_kv_cache_impl(
                    &t_kv,
                    &mut t_cache,
                    core::ptr::null_mut(),
                    &t_slots,
                    64,
                    mode::STORE_BF16,
                    sf::UE8M0,
                    0,
                    crate::stream::entry_or_refuse("d41f_store_kv_cache_impl"),
                )
            };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            assert_variant(variant);
            d_cache.get(&mut cuda_cache);

            let t_kv = t2(kv.as_mut_ptr().cast(), n, 128, kv_row, dtype::BF16);
            let t_slots = t1(slots.as_mut_ptr().cast(), n, dtype::I32);
            let mut t_cache = t3(ref_cache.as_mut_ptr().cast(), 2, 64, 128, block, page, dtype::BF16);
            let code = unsafe {
                ffi::d41f_store_kv_cache_ref(
                    &t_kv,
                    &mut t_cache,
                    core::ptr::null_mut(),
                    &t_slots,
                    64,
                    mode::STORE_BF16,
                    sf::UE8M0,
                    0,
                    crate::stream::entry_or_refuse("d41f_store_kv_cache_ref"),
                )
            };
            assert_eq!(code, status::OK, "ref {variant}: {}", crate::last_error());
            assert_bytes_eq(&format!("{variant}: cache"), &cuda_cache, &ref_cache);
        }

        // --- (b) fp8_ue8m0_bs64: 512-wide packed rows, 32-channel groups.
        {
            let variant = "store_kv_cache_tl/fp8_ue8m0_bs64";
            let n = 9i64;
            let (page, block) = (512i64, 33280i64);
            let (sf_page, sf_block) = (16i64, 1040i64);
            // bf16-exact values, including a group that is all zeroes so the
            // max(amax, 1e-4) branch is exercised.
            let table: [f32; 9] = [0.0, 1.0, -1.5, 2.0, 0.25, 3.0, 0.5, -2.0, 0.125];
            let mut kv = vec![0u16; (n * 512) as usize];
            for (i, word) in kv.iter_mut().enumerate() {
                let value = if i / 32 == 1 { 0.0 } else { table[(i * 7) % table.len()] };
                *word = (value.to_bits() >> 16) as u16;
            }
            let slots = [-1i32, 0, 63, 64, 127, 5, 6, -1, 100];
            let mut cuda_cache = vec![0x5Au8; (block + 64 * page) as usize];
            let mut ref_cache = cuda_cache.clone();
            let mut cuda_sf = vec![0x5Au8; (sf_block + 64 * sf_page) as usize];
            let mut ref_sf = cuda_sf.clone();

            let d_kv = Dev::new(core::mem::size_of_val(&kv[..]));
            d_kv.put(&kv);
            let d_slots = Dev::new(core::mem::size_of_val(&slots[..]));
            d_slots.put(&slots);
            let d_cache = Dev::new(cuda_cache.len());
            d_cache.put(&cuda_cache);
            let d_sf = Dev::new(cuda_sf.len());
            d_sf.put(&cuda_sf);

            let t_kv = t2(d_kv.ptr, n, 512, 512, dtype::BF16);
            let t_slots = t1(d_slots.ptr, n, dtype::I32);
            let mut t_cache = t3(d_cache.ptr, 2, 64, 512, block, page, dtype::FP8_E4M3);
            let mut t_sf = t3(d_sf.ptr, 2, 64, 16, sf_block, sf_page, dtype::U8);
            let code = unsafe {
                ffi::d41f_store_kv_cache_impl(
                    &t_kv,
                    &mut t_cache,
                    &mut t_sf,
                    &t_slots,
                    64,
                    mode::STORE_FP8,
                    sf::UE8M0,
                    32,
                    crate::stream::entry_or_refuse("d41f_store_kv_cache_impl"),
                )
            };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            assert_variant(variant);
            d_cache.get(&mut cuda_cache);
            d_sf.get(&mut cuda_sf);

            let t_kv = t2(kv.as_mut_ptr().cast(), n, 512, 512, dtype::BF16);
            let t_slots = t1(slots.as_ptr() as *mut c_void, n, dtype::I32);
            let mut t_cache =
                t3(ref_cache.as_mut_ptr().cast(), 2, 64, 512, block, page, dtype::FP8_E4M3);
            let mut t_sf = t3(ref_sf.as_mut_ptr().cast(), 2, 64, 16, sf_block, sf_page, dtype::U8);
            let code = unsafe {
                ffi::d41f_store_kv_cache_ref(
                    &t_kv,
                    &mut t_cache,
                    &mut t_sf,
                    &t_slots,
                    64,
                    mode::STORE_FP8,
                    sf::UE8M0,
                    32,
                    crate::stream::entry_or_refuse("d41f_store_kv_cache_ref"),
                )
            };
            assert_eq!(code, status::OK, "ref {variant}: {}", crate::last_error());
            assert_bytes_eq(&format!("{variant}: value"), &cuda_cache, &ref_cache);
            assert_bytes_eq(&format!("{variant}: scale"), &cuda_sf, &ref_sf);
        }
    }

    /// Shared body of the two state_cache parity tests.
    #[allow(clippy::too_many_arguments)]
    fn run_state(
        select: bool,
        variant: &str,
        last_hit: i32,
        tensor: &mut [u8],
        cache: &mut [u8],
        tensor_layout: [i64; 2],
        cache_layout: [i64; 2],
        ref_tensor: &mut [u8],
        ref_cache: &mut [u8],
    ) {
        let d_tensor = Dev::new(tensor.len());
        d_tensor.put(tensor);
        let d_cache = Dev::new(cache.len());
        d_cache.put(cache);

        let t_tensor = t3(d_tensor.ptr, 32, 256, 128, tensor_layout[0], tensor_layout[1], dtype::U8);
        let mut t_cache_t = t3(d_cache.ptr, 32, 64, 128, cache_layout[0], cache_layout[1], dtype::U8);
        let (kernel_tensor, kernel_cache) = if select {
            let mut t_tensor = t_tensor;
            let code = unsafe {
                ffi::d41f_select_state_slice_impl(
                    &mut t_tensor,
                    &t_cache_t,
                    32,
                    256,
                    64,
                    128,
                    last_hit,
                    crate::stream::entry_or_refuse("d41f_select_state_slice_impl"),
                )
            };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            (d_tensor, d_cache)
        } else {
            let code = unsafe {
                ffi::d41f_load_state_to_cache_impl(
                    &t_tensor,
                    &mut t_cache_t,
                    32,
                    256,
                    64,
                    128,
                    last_hit,
                    crate::stream::entry_or_refuse("d41f_load_state_to_cache_impl"),
                )
            };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            (d_tensor, d_cache)
        };
        assert_variant(variant);
        kernel_tensor.get(tensor);
        kernel_cache.get(cache);

        let mut r_tensor = t3(
            ref_tensor.as_mut_ptr().cast(),
            32,
            256,
            128,
            tensor_layout[0],
            tensor_layout[1],
            dtype::U8,
        );
        let mut r_cache = t3(
            ref_cache.as_mut_ptr().cast(),
            32,
            64,
            128,
            cache_layout[0],
            cache_layout[1],
            dtype::U8,
        );
        let code = if select {
            unsafe {
                ffi::d41f_select_state_slice_ref(
                    &mut r_tensor,
                    &r_cache,
                    32,
                    256,
                    64,
                    128,
                    last_hit,
                    crate::stream::entry_or_refuse("d41f_select_state_slice_ref"),
                )
            }
        } else {
            unsafe {
                ffi::d41f_load_state_to_cache_ref(
                    &r_tensor,
                    &mut r_cache,
                    32,
                    256,
                    64,
                    128,
                    last_hit,
                    crate::stream::entry_or_refuse("d41f_load_state_to_cache_ref"),
                )
            }
        };
        assert_eq!(code, status::OK, "ref {variant}: {}", crate::last_error());
        assert_bytes_eq(&format!("{variant}: state"), &tensor[..], &ref_tensor[..]);
        assert_bytes_eq(&format!("{variant}: cache"), &cache[..], &ref_cache[..]);
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_select_state_slice() {
        assert_cuda_path();
        // Last hit below the inference ring size: start is negative on purpose.
        let tensor_layout = [34824i64, 136i64]; // 256*136 + 8 pad bytes
        let cache_layout = [8712i64, 136i64]; // 64*136 + 8 pad bytes
        let mut tensor = det_u8((31 * tensor_layout[0] + 255 * 136 + 128) as usize, 71);
        let mut cache = det_u8((31 * cache_layout[0] + 63 * 136 + 128) as usize, 73);
        let mut ref_tensor = tensor.clone();
        let mut ref_cache = cache.clone();
        run_state(
            true,
            "select_state_slice_tl/bs64_256_l32_d128",
            3,
            &mut tensor,
            &mut cache,
            tensor_layout,
            cache_layout,
            &mut ref_tensor,
            &mut ref_cache,
        );
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_load_state_to_cache() {
        assert_cuda_path();
        // The exported variant copies a 256-token inference ring into a 64-token
        // store ring, so FOUR source tokens map onto every target row and the
        // last writer wins. Which writer is last is a scheduling property, not a
        // semantic one: the device order is undefined while the host reference
        // resolves it serially (highest token wins). A fixture with distinct
        // source rows therefore compares two legal-but-different results and
        // fails nondeterministically - it passed in a per-test process and failed
        // under one shared process with memcheck for exactly that reason.
        //
        // The fixture is made collision-free by construction: the tensor content
        // depends only on `token & 63`, which is the part the target row keeps
        // (`target = (hit + token) & 63`). Rows that share a target are then
        // byte-identical, so the comparison is well defined, while `f` stays
        // injective in the residue so a wrong target is still caught. The exact
        // 256-value source formula is covered by the select_state_slice test
        // (there every target is distinct).
        let mut tensor = vec![0u8; 32 * 256 * 128];
        for layer in 0..32usize {
            for token in 0..256usize {
                for byte in 0..128usize {
                    tensor[(layer * 256 + token) * 128 + byte] =
                        ((layer * 7 + (token & 63) * 3 + byte) % 251) as u8;
                }
            }
        }
        // The invariant the fixture relies on, checked rather than assumed:
        // tokens that differ by 64 share the target row `(70 + token) & 63`, so
        // their 128-byte rows must be identical for the last-writer-wins race to
        // be value-free.
        for layer in 0..32usize {
            for token in 0..192usize {
                assert_eq!(
                    (70 + token) & 63,
                    (70 + token + 64) & 63,
                    "the fixture assumes a 4:1 token/target mapping"
                );
                let a = (layer * 256 + token) * 128;
                let b = (layer * 256 + token + 64) * 128;
                assert_eq!(
                    &tensor[a..a + 128],
                    &tensor[b..b + 128],
                    "tokens {token} and {} share a target and must carry identical bytes",
                    token + 64
                );
            }
        }
        let mut cache = det_u8(32 * 64 * 128, 83);
        let mut ref_tensor = tensor.clone();
        let mut ref_cache = cache.clone();
        run_state(
            false,
            "load_state_to_cache_tl/bs64_256_l32_d128",
            70,
            &mut tensor,
            &mut cache,
            [32768, 128],
            [8192, 128],
            &mut ref_tensor,
            &mut ref_cache,
        );
    }
}
