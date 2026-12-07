//! Device<->host KV cache transfers: SGLang's HiCache kernels (TMA and
//! register variants, vendored verbatim under `csrc/vendor/sglang`) behind a
//! C ABI (`csrc/ig_kvio.h`) and this thin Rust layer.
//!
//! The caller supplies raw device addresses, row strides and a CUDA stream;
//! the crate picks the kernel the way SGLang does (`kernel_for`) and enqueues
//! the copy. Host buffers must be pinned and mapped (pass their
//! device-accessible address); index arrays live in device memory.
//!
//! Built with `IG_NO_CUDA=1`, every call returns `KvioError::NoCuda`.

use std::ffi::c_void;
#[cfg(not(kvio_no_cuda))]
use std::ffi::CStr;
use std::fmt;

/// Width of the row-index arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexType {
    I32,
    I64,
}

impl IndexType {
    fn bits(self) -> i32 {
        match self {
            IndexType::I32 => 32,
            IndexType::I64 => 64,
        }
    }
}

/// One side of a one-layer copy: the K buffer (or the single MLA buffer),
/// the V buffer for split K/V pools, and the distance between rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerBuf {
    pub k: u64,
    pub v: Option<u64>,
    pub row_stride_bytes: i64,
}

/// Copy `len` rows `src[src_indices[i]] -> dst[dst_indices[i]]` of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OneLayer {
    pub dst: LayerBuf,
    pub src: LayerBuf,
    /// Device arrays of `len` row numbers.
    pub dst_indices: u64,
    pub src_indices: u64,
    pub index_type: IndexType,
    pub len: u32,
    /// Bytes copied per row (per K or V).
    pub row_bytes: i64,
    /// Rows addressable in the source buffer, which lets the TMA kernel
    /// describe a strided source with one tensor map; 0 if unknown.
    pub src_rows: i64,
    /// Tokens per page; 0 when the caller does not page.
    pub page_size: u32,
}

/// Copy `len` rows of every layer; per-layer base addresses come from device
/// arrays of `num_layers` `u64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllLayer {
    pub dst_k_ptrs: u64,
    pub dst_v_ptrs: Option<u64>,
    pub src_k_ptrs: u64,
    pub src_v_ptrs: Option<u64>,
    pub dst_indices: u64,
    pub src_indices: u64,
    pub index_type: IndexType,
    pub len: u32,
    pub num_layers: u32,
    pub dst_stride_bytes: i64,
    pub src_stride_bytes: i64,
    pub row_bytes: i64,
    pub page_size: u32,
}

/// How one side of a whole-item copy addresses (layer, item).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemAddr {
    /// `base + layer * layer_dim_bytes + item * item_bytes` (packed items per layer).
    LayerFirst { k: u64, v: Option<u64>, layer_dim_bytes: i64 },
    /// `base + item * item_dim_bytes + layer * item_bytes` (layers inside each item slot).
    PageFirst { k: u64, v: Option<u64>, item_dim_bytes: i64 },
    /// `table[layer] + item * item_bytes`; tables are device arrays of `u64` bases.
    Table { k_table: u64, v_table: Option<u64> },
}

impl ItemAddr {
    fn parts(&self) -> (i32, u64, Option<u64>, i64) {
        match *self {
            ItemAddr::LayerFirst { k, v, layer_dim_bytes } => (0, k, v, layer_dim_bytes),
            ItemAddr::PageFirst { k, v, item_dim_bytes } => (1, k, v, item_dim_bytes),
            ItemAddr::Table { k_table, v_table } => (2, k_table, v_table, 0),
        }
    }
}

/// Whole-item copies (sgl-kernel's warp-per-item kernel): item `src_indices[i]`
/// to item `dst_indices[i]`, for layers `start_layer..start_layer + num_layers`.
/// For pools moved as whole pages of any size (a multiple of 8 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Items {
    pub src: ItemAddr,
    pub dst: ItemAddr,
    /// Device arrays of `num_items` `i64` item ids.
    pub src_indices: u64,
    pub dst_indices: u64,
    pub num_items: i64,
    pub item_bytes: i64,
    pub start_layer: i64,
    pub num_layers: i64,
}

/// Which kernel serves a row size on a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// `hicache_tma.cuh`: multiples of 16 bytes up to 32 KiB (or 24 KiB on
    /// devices whose opt-in shared memory holds only the compact ring, such as
    /// `sm_120` at 99 KiB) on sm90+ when the page size is a multiple of the
    /// rows per chunk and shared memory fits. Wider rows (whole pages) go
    /// through `transfer_items`.
    Tma,
    /// `hicache.cuh`, for a row size instantiated from `shapes.toml`.
    Register,
    /// No kernel: neither condition holds.
    Unsupported,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvioError {
    InvalidArgument(String),
    Unsupported(String),
    Cuda(String),
    NoCuda,
}

impl fmt::Display for KvioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KvioError::InvalidArgument(m) => write!(f, "invalid transfer: {m}"),
            KvioError::Unsupported(m) => write!(f, "unsupported transfer: {m}"),
            KvioError::Cuda(m) => write!(f, "CUDA failure: {m}"),
            KvioError::NoCuda => f.write_str("inferground-kvio-cuda was built without CUDA (IG_NO_CUDA)"),
        }
    }
}

impl std::error::Error for KvioError {}

/// Host-tier layouts. Both reduce to a per-layer (base, row stride) view,
/// which is all the kernels read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostLayout {
    /// `[layer][slot][row]`.
    LayerFirst,
    /// `[slot][layer][row]` (upstream `page_first`; layer views are the
    /// `transpose(0, 1)` of the buffer).
    PageFirst,
}

impl HostLayout {
    /// Base address and row stride of `layer` in a buffer at `buf_base`
    /// holding `slots` rows of `row_bytes` per layer.
    pub fn layer_view(&self, buf_base: u64, layer: u32, num_layers: u32, slots: u64, row_bytes: i64) -> (u64, i64) {
        assert!(layer < num_layers, "layer {layer} out of {num_layers}");
        let row = row_bytes as u64;
        match self {
            HostLayout::LayerFirst => (buf_base + u64::from(layer) * slots * row, row_bytes),
            HostLayout::PageFirst => (buf_base + u64::from(layer) * row, row_bytes * i64::from(num_layers)),
        }
    }
}

#[repr(C)]
struct OneLayerC {
    k_dst: *mut c_void,
    v_dst: *mut c_void,
    k_src: *const c_void,
    v_src: *const c_void,
    indices_dst: *const c_void,
    indices_src: *const c_void,
    index_bits: i32,
    dst_stride_bytes: i64,
    src_stride_bytes: i64,
    row_bytes: i64,
    src_rows: i64,
    length: u32,
    page_size: u32,
}

#[repr(C)]
struct AllLayerC {
    k_ptrs_dst: *const c_void,
    v_ptrs_dst: *const c_void,
    k_ptrs_src: *const c_void,
    v_ptrs_src: *const c_void,
    indices_dst: *const c_void,
    indices_src: *const c_void,
    index_bits: i32,
    dst_stride_bytes: i64,
    src_stride_bytes: i64,
    row_bytes: i64,
    length: u32,
    num_layers: u32,
    page_size: u32,
}

#[cfg(not(kvio_no_cuda))]
const DS_KVIO_EINVAL: i32 = -1;

#[repr(C)]
#[cfg_attr(kvio_no_cuda, allow(dead_code))]
struct ItemsC {
    src_addr: i32,
    dst_addr: i32,
    src_k: *const c_void,
    src_v: *const c_void,
    dst_k: *mut c_void,
    dst_v: *mut c_void,
    src_indices: *const i64,
    dst_indices: *const i64,
    num_items: i64,
    item_bytes: i64,
    start_layer: i64,
    num_layers: i64,
    src_layout_dim: i64,
    dst_layout_dim: i64,
}
#[cfg(not(kvio_no_cuda))]
const DS_KVIO_EUNSUPPORTED: i32 = -2;

#[cfg(not(kvio_no_cuda))]
mod ffi {
    use super::{AllLayerC, ItemsC, OneLayerC};
    use std::ffi::{c_char, c_int, c_void};

    extern "C" {
        pub fn ig_kvio_kernel_for(row_bytes: i64, page_size: u32, device: c_int) -> c_int;
        pub fn ig_kvio_transfer_one_layer(p: *const OneLayerC, stream: *mut c_void) -> c_int;
        pub fn ig_kvio_transfer_all_layer(p: *const AllLayerC, stream: *mut c_void) -> c_int;
        pub fn ig_kvio_transfer_items(p: *const ItemsC, stream: *mut c_void) -> c_int;
        pub fn ig_kvio_register_row_bytes(out: *mut i64, capacity: c_int) -> c_int;
        pub fn ig_kvio_last_error() -> *const c_char;
    }
}

#[cfg(not(kvio_no_cuda))]
fn check(rc: i32) -> Result<(), KvioError> {
    if rc >= 0 {
        return Ok(());
    }
    // SAFETY: the C side returns a NUL-terminated thread-local string.
    let msg = unsafe { CStr::from_ptr(ffi::ig_kvio_last_error()) }
        .to_string_lossy()
        .into_owned();
    Err(match rc {
        DS_KVIO_EINVAL => KvioError::InvalidArgument(msg),
        DS_KVIO_EUNSUPPORTED => KvioError::Unsupported(msg),
        _ => KvioError::Cuda(msg),
    })
}

fn ptr(addr: u64) -> *const c_void {
    addr as usize as *const c_void
}

fn ptr_mut(addr: u64) -> *mut c_void {
    addr as usize as *mut c_void
}

fn opt_ptr(addr: Option<u64>) -> *const c_void {
    addr.map_or(std::ptr::null(), ptr)
}

impl OneLayer {
    fn to_c(self) -> OneLayerC {
        OneLayerC {
            k_dst: ptr_mut(self.dst.k),
            v_dst: self.dst.v.map_or(std::ptr::null_mut(), ptr_mut),
            k_src: ptr(self.src.k),
            v_src: opt_ptr(self.src.v),
            indices_dst: ptr(self.dst_indices),
            indices_src: ptr(self.src_indices),
            index_bits: self.index_type.bits(),
            dst_stride_bytes: self.dst.row_stride_bytes,
            src_stride_bytes: self.src.row_stride_bytes,
            row_bytes: self.row_bytes,
            src_rows: self.src_rows,
            length: self.len,
            page_size: self.page_size,
        }
    }
}

impl AllLayer {
    fn to_c(self) -> AllLayerC {
        AllLayerC {
            k_ptrs_dst: ptr(self.dst_k_ptrs),
            v_ptrs_dst: opt_ptr(self.dst_v_ptrs),
            k_ptrs_src: ptr(self.src_k_ptrs),
            v_ptrs_src: opt_ptr(self.src_v_ptrs),
            indices_dst: ptr(self.dst_indices),
            indices_src: ptr(self.src_indices),
            index_bits: self.index_type.bits(),
            dst_stride_bytes: self.dst_stride_bytes,
            src_stride_bytes: self.src_stride_bytes,
            row_bytes: self.row_bytes,
            length: self.len,
            num_layers: self.num_layers,
            page_size: self.page_size,
        }
    }
}

impl Items {
    fn to_c(self) -> ItemsC {
        let (sa, sk, sv, sd) = self.src.parts();
        let (da, dk, dv, dd) = self.dst.parts();
        ItemsC {
            src_addr: sa,
            dst_addr: da,
            src_k: ptr(sk),
            src_v: opt_ptr(sv),
            dst_k: ptr_mut(dk),
            dst_v: dv.map_or(std::ptr::null_mut(), ptr_mut),
            src_indices: self.src_indices as usize as *const i64,
            dst_indices: self.dst_indices as usize as *const i64,
            num_items: self.num_items,
            item_bytes: self.item_bytes,
            start_layer: self.start_layer,
            num_layers: self.num_layers,
            src_layout_dim: sd,
            dst_layout_dim: dd,
        }
    }
}

/// Enqueue a whole-item copy on `stream`.
///
/// # Safety
/// As for `transfer_one_layer`: every address, table and index array must be
/// valid for the items and layers it describes until the work completes.
pub unsafe fn transfer_items(p: &Items, stream: *mut c_void) -> Result<(), KvioError> {
    #[cfg(kvio_no_cuda)]
    {
        let _ = (p.to_c(), stream);
        Err(KvioError::NoCuda)
    }
    #[cfg(not(kvio_no_cuda))]
    {
        let c = p.to_c();
        check(ffi::ig_kvio_transfer_items(&c, stream))
    }
}

/// Which kernel serves `row_bytes` rows with `page_size`-token pages on
/// `device` (SGLang's `use_hicache_tma_kernel`, then the register kernel).
pub fn kernel_for(row_bytes: i64, page_size: u32, device: i32) -> Result<Kernel, KvioError> {
    #[cfg(kvio_no_cuda)]
    {
        let _ = (row_bytes, page_size, device);
        Err(KvioError::NoCuda)
    }
    #[cfg(not(kvio_no_cuda))]
    {
        // SAFETY: plain values in, a status out.
        let rc = unsafe { ffi::ig_kvio_kernel_for(row_bytes, page_size, device) };
        check(rc)?;
        Ok(match rc {
            1 => Kernel::Tma,
            2 => Kernel::Register,
            _ => Kernel::Unsupported,
        })
    }
}

/// Enqueue a one-layer copy (host -> device load-back, per layer) on `stream`.
///
/// # Safety
/// Every address must be valid for the rows and indices it describes until
/// the work on `stream` completes, and `stream` must be a live CUDA stream
/// (or null for the legacy default stream) of the current device.
pub unsafe fn transfer_one_layer(p: &OneLayer, stream: *mut c_void) -> Result<(), KvioError> {
    #[cfg(kvio_no_cuda)]
    {
        let _ = (p.to_c(), stream);
        Err(KvioError::NoCuda)
    }
    #[cfg(not(kvio_no_cuda))]
    {
        let c = p.to_c();
        check(ffi::ig_kvio_transfer_one_layer(&c, stream))
    }
}

/// Enqueue an all-layer copy (device -> host backup) on `stream`.
///
/// # Safety
/// As for `transfer_one_layer`; the pointer tables must hold `num_layers`
/// valid base addresses each.
pub unsafe fn transfer_all_layer(p: &AllLayer, stream: *mut c_void) -> Result<(), KvioError> {
    #[cfg(kvio_no_cuda)]
    {
        let _ = (p.to_c(), stream);
        Err(KvioError::NoCuda)
    }
    #[cfg(not(kvio_no_cuda))]
    {
        let c = p.to_c();
        check(ffi::ig_kvio_transfer_all_layer(&c, stream))
    }
}

/// Row sizes the register kernel was built for (from `shapes.toml`).
pub fn register_row_bytes() -> Vec<i64> {
    #[cfg(kvio_no_cuda)]
    {
        Vec::new()
    }
    #[cfg(not(kvio_no_cuda))]
    {
        let mut out = vec![0i64; 64];
        // SAFETY: `out` holds 64 slots and the call writes at most that many.
        let n = unsafe { ffi::ig_kvio_register_row_bytes(out.as_mut_ptr(), out.len() as i32) };
        out.truncate((n.max(0) as usize).min(64));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_reduce_to_a_layer_view() {
        // 4 layers, 10 slots of 64-byte rows.
        assert_eq!(HostLayout::LayerFirst.layer_view(1000, 2, 4, 10, 64), (1000 + 2 * 10 * 64, 64));
        assert_eq!(HostLayout::PageFirst.layer_view(1000, 2, 4, 10, 64), (1000 + 2 * 64, 4 * 64));
    }

    #[test]
    fn c_structs_carry_optional_v_as_null() {
        let p = OneLayer {
            dst: LayerBuf { k: 16, v: None, row_stride_bytes: 64 },
            src: LayerBuf { k: 32, v: None, row_stride_bytes: 64 },
            dst_indices: 48,
            src_indices: 64,
            index_type: IndexType::I64,
            len: 3,
            row_bytes: 64,
            src_rows: 0,
            page_size: 128,
        };
        let c = p.to_c();
        assert!(c.v_dst.is_null() && c.v_src.is_null());
        assert_eq!((c.index_bits, c.length, c.page_size), (64, 3, 128));
    }
}
