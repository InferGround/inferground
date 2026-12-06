//! R2 D-4a: pinned SGLang assets for the 64-row MTP verify pass.
//!
//! Every device kernel reached from here is SGLang 297e54fd's own: its JIT
//! module .so files (called through the generic tvm-ffi caller), its
//! `c_plan.cuh` compressor plan kernels and its Triton cubins (byte-identical
//! to the baseline cache). This module only verifies the manifest hashes,
//! loads the libraries and marshals caller buffers.
use super::{pro_file_sha256, pro_flashmla_v4_bridge::Library, DeviceBuf, Result};
use std::{
    collections::HashMap,
    ffi::{c_char, c_int, c_void, CStr, CString},
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    ptr::NonNull,
    sync::Arc,
};

const MANIFEST_ENV: &str = "IG_PRO_D4A_MANIFEST";
const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;
const RTLD_NODELETE: c_int = 0x1000;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

/// The verified file table of `assets/d4a/manifest.json`.
pub(in crate::real) struct D4aManifest {
    root: PathBuf,
    files: HashMap<String, String>,
}

impl D4aManifest {
    pub(in crate::real) fn from_env() -> Result<Option<Self>> {
        match std::env::var_os(MANIFEST_ENV) {
            Some(path) => Self::load(Path::new(&path)).map(Some),
            None => Ok(None),
        }
    }

    pub(in crate::real) fn load(path: &Path) -> Result<Self> {
        if !path.is_absolute() {
            return Err("D-4a manifest path must be absolute".into());
        }
        let root = path.parent().ok_or("D-4a manifest has no directory")?.to_path_buf();
        let json: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let mut files = HashMap::new();
        for group in json["groups"].as_object().ok_or("D-4a manifest has no groups")?.values() {
            let Some(entries) = group["files"].as_object() else { continue };
            for (name, entry) in entries {
                let sha = entry["sha256"].as_str().ok_or("D-4a manifest entry lacks a SHA256")?;
                files.insert(name.clone(), sha.to_owned());
            }
        }
        Ok(Self { root, files })
    }

    /// The absolute path of a manifest file after its SHA256 matched.
    pub(in crate::real) fn verified(&self, name: &str) -> Result<PathBuf> {
        let sha = self.files.get(name).ok_or_else(|| format!("D-4a manifest lacks {name}"))?;
        let path = self.root.join(name);
        if pro_file_sha256(&path)? != *sha {
            return Err(format!("D-4a asset {name} differs from its pinned SHA256").into());
        }
        Ok(path)
    }
}

/// Keeps the pinned runtime libraries resident; the SGLang modules resolve
/// `libtvm_ffi.so` by soname against this global copy.
struct Preloaded(#[allow(dead_code)] NonNull<c_void>);
// SAFETY: a dlopen handle is process-global and never closed (RTLD_NODELETE).
unsafe impl Send for Preloaded {}
unsafe impl Sync for Preloaded {}

fn preload_global(path: &Path) -> Result<Preloaded> {
    let c = CString::new(path.as_os_str().as_bytes())?;
    NonNull::new(unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE) })
        .map(Preloaded)
        .ok_or_else(|| {
            let error = unsafe { dlerror() };
            if error.is_null() { "D-4a preload failed".into() }
            else { unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned().into() }
        })
}

fn last_error(get: unsafe extern "C" fn() -> *const c_char, context: &str) -> Box<dyn std::error::Error> {
    let message = unsafe { get() };
    let detail = if message.is_null() { String::new() }
        else { unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned() };
    format!("{context}: {detail}").into()
}

macro_rules! symbol {
    ($library:expr, $name:literal) => {
        unsafe { std::mem::transmute($library.symbol($name)?.as_ptr()) }
    };
}

// ---------------------------------------------------------------------------
// Generic tvm-ffi caller (pro_sglang_ffi.h)

pub(in crate::real) const FFI_MAX_DIMS: usize = 6;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(in crate::real) struct FfiTensor {
    pub data: usize,
    pub device_type: i32,
    pub dtype_code: u8,
    pub dtype_bits: u8,
    pub dtype_lanes: u16,
    pub ndim: i32,
    pub reserved: i32,
    pub shape: [i64; FFI_MAX_DIMS],
    pub strides: [i64; FFI_MAX_DIMS],
    pub byte_offset: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(in crate::real) struct FfiArg {
    pub kind: i32,
    pub reserved: i32,
    pub i: i64,
    pub f: f64,
    pub tensor: FfiTensor,
}

/// DLPack element types used by the verify modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::real) enum Dtype {
    F32,
    I64,
    I32,
    U8,
    Bf16,
    F8E4M3,
}

impl Dtype {
    fn code_bits(self) -> (u8, u8) {
        match self {
            Self::F32 => (2, 32),
            Self::I64 => (0, 64),
            Self::I32 => (0, 32),
            Self::U8 => (1, 8),
            Self::Bf16 => (4, 16),
            // DLPack kDLFloat8_e4m3fn.
            Self::F8E4M3 => (10, 8),
        }
    }
    pub(in crate::real) fn bytes(self) -> usize {
        self.code_bits().1 as usize / 8
    }
}

impl FfiArg {
    pub(in crate::real) fn none() -> Self {
        Self { kind: 0, ..Self::default() }
    }
    pub(in crate::real) fn boolean(value: bool) -> Self {
        Self { kind: 4, i: value as i64, ..Self::default() }
    }
    /// A contiguous CUDA view at `base + byte_offset`, checked against `buffer`.
    pub(in crate::real) fn cuda(buffer: &DeviceBuf, byte_offset: usize, dtype: Dtype, shape: &[usize]) -> Result<Self> {
        Self::strided(buffer.ptr() as usize, buffer.bytes(), byte_offset, dtype, shape, None)
    }
    pub(in crate::real) fn strided(
        base: usize, extent: usize, byte_offset: usize, dtype: Dtype, shape: &[usize], strides: Option<&[usize]>,
    ) -> Result<Self> {
        if shape.is_empty() || shape.len() > FFI_MAX_DIMS || strides.is_some_and(|s| s.len() != shape.len()) {
            return Err("D-4a tensor rank is outside the caller's range".into());
        }
        let mut contiguous = [0usize; FFI_MAX_DIMS];
        let mut running = 1usize;
        for dim in (0..shape.len()).rev() {
            contiguous[dim] = running;
            running *= shape[dim];
        }
        let strides = strides.unwrap_or(&contiguous[..shape.len()]);
        let last = shape.iter().zip(strides).map(|(&n, &s)| n.saturating_sub(1) * s).sum::<usize>();
        let needed = if shape.iter().any(|&n| n == 0) { 0 } else { (last + 1) * dtype.bytes() };
        if byte_offset.checked_add(needed).is_none_or(|end| end > extent) {
            return Err("D-4a tensor view exceeds its device buffer".into());
        }
        let (code, bits) = dtype.code_bits();
        let mut tensor = FfiTensor {
            data: base + byte_offset,
            device_type: 2,
            dtype_code: code,
            dtype_bits: bits,
            dtype_lanes: 1,
            ndim: shape.len() as i32,
            ..FfiTensor::default()
        };
        for (dim, (&n, &s)) in shape.iter().zip(strides).enumerate() {
            tensor.shape[dim] = n as i64;
            tensor.strides[dim] = s as i64;
        }
        Ok(Self { kind: 1, tensor, ..Self::default() })
    }
}

type FfiOpen = unsafe extern "C" fn(*const c_char, *const c_char, *mut *mut c_void) -> c_int;
type FfiCall = unsafe extern "C" fn(*mut c_void, i32, *const FfiArg, i32, *mut c_void) -> c_int;
type FfiClose = unsafe extern "C" fn(*mut c_void);
type LastError = unsafe extern "C" fn() -> *const c_char;

pub(in crate::real) struct SglangFfi {
    open: FfiOpen,
    call: FfiCall,
    close: FfiClose,
    error: LastError,
    _library: Library,
}

/// One exported function of one pinned SGLang JIT module.
pub(in crate::real) struct SglangFunction {
    ffi: Arc<SglangFfi>,
    handle: NonNull<c_void>,
    name: String,
}

// SAFETY: the handle is immutable after open; calls are serialized by owners.
unsafe impl Send for SglangFunction {}
unsafe impl Sync for SglangFunction {}

impl SglangFunction {
    /// # Safety
    /// Every tensor argument must stay resident while any graph that captured
    /// this call can replay.
    pub(in crate::real) unsafe fn call(&self, device: i32, args: &[FfiArg], stream: *mut c_void) -> Result<()> {
        let status = unsafe { (self.ffi.call)(self.handle.as_ptr(), device, args.as_ptr(), args.len() as i32, stream) };
        if status != 0 {
            return Err(last_error(self.ffi.error, &format!("SGLang {}", self.name)));
        }
        Ok(())
    }
}

impl Drop for SglangFunction {
    fn drop(&mut self) {
        unsafe { (self.ffi.close)(self.handle.as_ptr()) };
    }
}

// ---------------------------------------------------------------------------
// Compressor plan (pro_verify_compress_plan.h)

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(in crate::real) struct CompressPlanPrefillArgs {
    pub compress_plan: usize,
    pub write_plan: usize,
    pub req_pool_indices: usize,
    pub req_to_token: usize,
    pub req_to_token_stride: i64,
    pub full_to_state: usize,
    pub seq_lens: usize,
    pub extend_lens: usize,
    pub batch_size: u32,
    pub num_q_tokens: u32,
    pub compress_ratio: i32,
    pub swa_page_size: i32,
    pub ring_size: i32,
    pub use_req_ring: i32,
}

/// `ds_pro_cplan_decode_args`: SGLang's `plan_compress_decode_kernel`, one
/// 16-byte `PlanD` per request row.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(in crate::real) struct CompressPlanDecodeArgs {
    pub decode_plan: usize,
    pub req_pool_indices: usize,
    pub req_to_token: usize,
    pub req_to_token_stride: i64,
    pub full_to_state: usize,
    pub seq_lens: usize,
    pub batch_size: u32,
    pub compress_ratio: i32,
    pub swa_page_size: i32,
    pub ring_size: i32,
    pub use_req_ring: i32,
}

type PlanPrefill = unsafe extern "C" fn(*const CompressPlanPrefillArgs, *mut c_void) -> c_int;
type PlanDecode = unsafe extern "C" fn(*const CompressPlanDecodeArgs, *mut c_void) -> c_int;
type MtpPad = unsafe extern "C" fn(i32, i32) -> i32;

pub(in crate::real) struct CompressPlanLib {
    prefill: PlanPrefill,
    decode: PlanDecode,
    mtp_pad: MtpPad,
    error: LastError,
    _library: Library,
}

impl CompressPlanLib {
    /// # Safety
    /// All device pointers must cover the plan's extents and stay resident
    /// while a captured graph can replay the launch.
    pub(in crate::real) unsafe fn prefill(&self, args: &CompressPlanPrefillArgs, stream: *mut c_void) -> Result<()> {
        if unsafe { (self.prefill)(args, stream) } != 0 {
            return Err(last_error(self.error, "SGLang compressor plan"));
        }
        Ok(())
    }

    /// # Safety
    /// As [`Self::prefill`].
    pub(in crate::real) unsafe fn decode(&self, args: &CompressPlanDecodeArgs, stream: *mut c_void) -> Result<()> {
        if unsafe { (self.decode)(args, stream) } != 0 {
            return Err(last_error(self.error, "SGLang compressor decode plan"));
        }
        Ok(())
    }
    pub(in crate::real) fn mtp_pad(&self, ratio: i32, ring: i32) -> i32 {
        unsafe { (self.mtp_pad)(ratio, ring) }
    }
}

// ---------------------------------------------------------------------------
// Triton cubins (pro_triton_launch.h)

type TritonOpen = unsafe extern "C" fn(*mut *mut c_void, c_int, *const c_void, u64, *const c_char, u32) -> c_int;
type TritonLaunch = unsafe extern "C" fn(*const c_void, *const u32, u32, *const *const c_void, u32, *mut c_void) -> c_int;
type TritonClose = unsafe extern "C" fn(*mut c_void);

pub(in crate::real) struct TritonLib {
    open: TritonOpen,
    launch: TritonLaunch,
    close: TritonClose,
    error: LastError,
    _library: Library,
}

/// A runtime parameter of a pinned Triton cubin, in receipt order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::real) enum TritonParam {
    Pointer,
    I32,
    I64,
}

pub(in crate::real) struct TritonKernel {
    lib: Arc<TritonLib>,
    handle: NonNull<c_void>,
    pub(in crate::real) name: String,
    pub(in crate::real) params: Vec<TritonParam>,
    pub(in crate::real) block: u32,
}

// SAFETY: the module handle is immutable after load.
unsafe impl Send for TritonKernel {}
unsafe impl Sync for TritonKernel {}

/// A launch value; pointers are device addresses.
#[derive(Clone, Copy, Debug)]
pub(in crate::real) enum TritonValue {
    Pointer(usize),
    I32(i32),
    I64(i64),
}

impl TritonLib {
    /// Load the pinned Triton launch library (`libnative-pro-triton-launch.so`).
    pub(in crate::real) fn open(path: &Path) -> Result<Arc<Self>> {
        let library = Library::open(path)?;
        Ok(Arc::new(Self {
            open: symbol!(library, c"ds_pro_triton_open"),
            launch: symbol!(library, c"ds_pro_triton_launch"),
            close: symbol!(library, c"ds_pro_triton_close"),
            error: symbol!(library, c"ds_pro_triton_last_error"),
            _library: library,
        }))
    }
}

impl TritonKernel {
    /// Open a pinned cubin's kernel `kernel` with its receipt's runtime parameters,
    /// warps and dynamic shared bytes.
    pub(in crate::real) fn from_cubin(
        lib: Arc<TritonLib>, device: i32, cubin: &[u8], kernel: &str, params: Vec<TritonParam>, warps: u32, shared: u32,
    ) -> Result<Self> {
        let name = CString::new(kernel)?;
        let mut handle = std::ptr::null_mut();
        if unsafe { (lib.open)(&mut handle, device, cubin.as_ptr().cast(), cubin.len() as u64, name.as_ptr(), shared) } != 0 {
            return Err(last_error(lib.error, &format!("open Triton {kernel}")));
        }
        Ok(Self {
            handle: NonNull::new(handle).ok_or("Triton kernel handle is null")?,
            lib,
            name: kernel.to_owned(),
            params,
            block: 32 * warps,
        })
    }

    /// # Safety
    /// Pointer values must cover what the kernel touches and stay resident
    /// while a captured graph can replay the launch.
    pub(in crate::real) unsafe fn launch(&self, grid: [u32; 3], values: &[TritonValue], stream: *mut c_void) -> Result<()> {
        if values.len() != self.params.len() {
            return Err(format!("Triton {} expects {} parameters", self.name, self.params.len()).into());
        }
        let mut words = [0u64; 32];
        if values.len() > words.len() {
            return Err("Triton parameter list too long".into());
        }
        let mut pointers = [std::ptr::null::<c_void>(); 32];
        for (index, (param, value)) in self.params.iter().zip(values).enumerate() {
            words[index] = match (param, value) {
                (TritonParam::Pointer, TritonValue::Pointer(p)) => *p as u64,
                (TritonParam::I32, TritonValue::I32(v)) => *v as u32 as u64,
                (TritonParam::I64, TritonValue::I64(v)) => *v as u64,
                _ => return Err(format!("Triton {} parameter {index} has the wrong kind", self.name).into()),
            };
        }
        for index in 0..values.len() {
            pointers[index] = (&words[index] as *const u64).cast();
        }
        let status = unsafe {
            (self.lib.launch)(self.handle.as_ptr(), grid.as_ptr(), self.block, pointers.as_ptr(), values.len() as u32, stream)
        };
        if status != 0 {
            return Err(last_error(self.lib.error, &format!("Triton {}", self.name)));
        }
        Ok(())
    }
}

impl Drop for TritonKernel {
    fn drop(&mut self) {
        unsafe { (self.lib.close)(self.handle.as_ptr()) };
    }
}

// ---------------------------------------------------------------------------
// Torch elementwise ops (pro_torch_ops.cpp)

type TorchAddI32 = unsafe extern "C" fn(*const c_void, *mut c_void, i64, i32, c_int, *mut c_void) -> c_int;
type TorchCastI32I64 = unsafe extern "C" fn(*const c_void, *mut c_void, i64, c_int, *mut c_void) -> c_int;
type TorchMaskedColumnI32 = unsafe extern "C" fn(
    *const c_void, i64, *const c_void, i64, i32, *mut c_void, *mut c_void, i64, c_int, *mut c_void,
) -> c_int;
type TorchGatherI32I64 = unsafe extern "C" fn(
    *const c_void, i64, i64, *const c_void, *const c_void, *mut c_void, *mut c_void, *mut c_void, i64, c_int,
    *mut c_void,
) -> c_int;
type TorchC4IndexMetadata = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, i64, *const c_void, i64, i64, *mut c_void, *mut c_void,
    *mut c_void, *mut c_void, i64, i64, c_int, *mut c_void,
) -> c_int;
type TorchStoreSlotState = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *const c_void, i64, *mut c_void, *mut c_void, *mut c_void,
    *mut c_void, i64, c_int, *mut c_void,
) -> c_int;
type TorchLoadSlotRows = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, i64, *const c_void, *const c_void, *mut c_void, *mut c_void,
    *mut c_void, i64, c_int, *mut c_void,
) -> c_int;
type TorchSelectByRemainderI64 = unsafe extern "C" fn(
    *const c_void, *const c_void, i64, i64, *mut c_void, *mut c_void, *mut c_void, i64, i64, i64, c_int,
    *mut c_void,
) -> c_int;

/// R2 D-5: torch's own kernels for the scalar steps SGLang runs as torch ops.
pub(in crate::real) struct TorchOps {
    add_i32: TorchAddI32,
    cast_i32_i64: TorchCastI32I64,
    masked_column_i32: TorchMaskedColumnI32,
    gather_i32_i64: TorchGatherI32I64,
    select_by_remainder_i64: TorchSelectByRemainderI64,
    c4_index_metadata: TorchC4IndexMetadata,
    store_slot_state: TorchStoreSlotState,
    load_slot_rows: TorchLoadSlotRows,
    error: LastError,
    _library: Library,
}

impl TorchOps {
    pub(in crate::real) fn open(manifest: &D4aManifest) -> Result<Self> {
        // R2 D-5 O-3a: each build of the torch bridge is a new file, so a running
        // job never sees its pinned library replaced.
        let library = Library::open(&manifest.verified("torch/libnative-pro-torch-ops-o5a.so")?)?;
        // This library pulls in libtorch_cuda and with it libnccl.so.2.
        crate::real::pro_nccl::assert_single_nccl("after the D-4a torch ops")?;
        Ok(Self {
            add_i32: symbol!(library, c"ds_pro_torch_add_scalar_i32"),
            cast_i32_i64: symbol!(library, c"ds_pro_torch_cast_i32_i64"),
            masked_column_i32: symbol!(library, c"ds_pro_torch_masked_column_i32"),
            gather_i32_i64: symbol!(library, c"ds_pro_torch_gather_i32_i64"),
            select_by_remainder_i64: symbol!(library, c"ds_pro_torch_select_by_remainder_i64"),
            c4_index_metadata: symbol!(library, c"ds_pro_torch_c4_index_metadata"),
            store_slot_state: symbol!(library, c"ds_pro_torch_store_slot_state"),
            load_slot_rows: symbol!(library, c"ds_pro_torch_load_slot_rows"),
            error: symbol!(library, c"ds_pro_torch_last_error"),
            _library: library,
        })
    }

    /// `output[i] = input[i] + value` for `count` int32 values on `stream`.
    ///
    /// # Safety
    /// Both spans hold `count` int32 values and stay resident while a captured
    /// graph can replay the launch.
    pub(in crate::real) unsafe fn add_i32(
        &self, input: &DeviceBuf, output: &mut DeviceBuf, count: usize, value: i32, device: i32, stream: *mut c_void,
    ) -> Result<()> {
        if input.bytes() < count * 4 || output.bytes() < count * 4 || count == 0 {
            return Err("torch add spans are shorter than their count".into());
        }
        let status = unsafe {
            (self.add_i32)(input.ptr(), output.ptr_mut(), count as i64, value, device, stream)
        };
        if status != 0 {
            return Err(last_error(self.error, "torch add"));
        }
        Ok(())
    }

    /// `output[i] = i64(input[i])` for `count` int32 values on `stream`.
    ///
    /// # Safety
    /// As [`Self::add_i32`]; `output` holds `count` int64 values.
    pub(in crate::real) unsafe fn cast_i32_i64(
        &self, input: &DeviceBuf, output: &mut DeviceBuf, count: usize, device: i32, stream: *mut c_void,
    ) -> Result<()> {
        if input.bytes() < count * 4 || output.bytes() < count * 8 || count == 0 {
            return Err("torch cast spans are shorter than their count".into());
        }
        let status = unsafe { (self.cast_i32_i64)(input.ptr(), output.ptr_mut(), count as i64, device, stream) };
        if status != 0 {
            return Err(last_error(self.error, "torch cast"));
        }
        Ok(())
    }

    /// `output[i] = keys[i] == key ? fill : input[i * row_stride]` for `rows`
    /// rows: int32 `input` and `output`, int64 `keys`, `mask` a bool scratch.
    ///
    /// # Safety
    /// As [`Self::add_i32`].
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn masked_column_i32(
        &self, input: &DeviceBuf, row_stride: usize, keys: &DeviceBuf, key: i64, fill: i32, mask: &mut DeviceBuf,
        output: &mut DeviceBuf, rows: usize, device: i32, stream: *mut c_void,
    ) -> Result<()> {
        if rows == 0 || row_stride == 0 || input.bytes() < ((rows - 1) * row_stride + 1) * 4
            || keys.bytes() < rows * 8 || mask.bytes() < rows || output.bytes() < rows * 4
        {
            return Err("torch masked column spans are shorter than their rows".into());
        }
        let status = unsafe {
            (self.masked_column_i32)(input.ptr(), row_stride as i64, keys.ptr(), key, fill, mask.ptr_mut(),
                output.ptr_mut(), rows as i64, device, stream)
        };
        if status != 0 {
            return Err(last_error(self.error, "torch masked column"));
        }
        Ok(())
    }

    /// `output[i] = i64(table[rows[i] * row_stride + cols[i]])` for `count`
    /// rows: int32 `table`, int64 `rows` / `cols`, int64 `index` and int32
    /// `gathered` scratch.
    ///
    /// # Safety
    /// As [`Self::add_i32`]; every index lies inside `table`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn gather_i32_i64(
        &self, table: &DeviceBuf, row_stride: usize, rows: &DeviceBuf, cols: &DeviceBuf, index: &mut DeviceBuf,
        gathered: &mut DeviceBuf, output: &mut DeviceBuf, count: usize, device: i32, stream: *mut c_void,
    ) -> Result<()> {
        if count == 0 || row_stride == 0 || table.bytes() < 4 || rows.bytes() < count * 8 || cols.bytes() < count * 8
            || index.bytes() < count * 8 || gathered.bytes() < count * 4 || output.bytes() < count * 8
        {
            return Err("torch gather spans are shorter than their count".into());
        }
        let status = unsafe {
            (self.gather_i32_i64)(table.ptr(), (table.bytes() / 4) as i64, row_stride as i64, rows.ptr(), cols.ptr(),
                index.ptr_mut(), gathered.ptr_mut(), output.ptr_mut(), count as i64, device, stream)
        };
        if status != 0 {
            return Err(last_error(self.error, "torch gather"));
        }
        Ok(())
    }

    /// `out[l][r] = keys[l * rows + r] % divisor == 0 ? values[l * rows + r]
    /// : fill` over `lanes` x `rows`: int64 contiguous `values`, int32 `keys`,
    /// int64 `output` starting at byte `output_offset` with a lane stride of
    /// `lane_stride` elements; int32 `remainder` and bool `mask` scratch.
    ///
    /// # Safety
    /// As [`Self::add_i32`].
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn select_by_remainder_i64(
        &self, values: &DeviceBuf, keys: &DeviceBuf, divisor: i64, fill: i64, remainder: &mut DeviceBuf,
        mask: &mut DeviceBuf, output: &mut DeviceBuf, output_offset: usize, lane_stride: usize, lanes: usize,
        rows: usize, device: i32, stream: *mut c_void,
    ) -> Result<()> {
        let count = lanes * rows;
        let last = output_offset + ((lanes.max(1) - 1) * lane_stride + rows) * 8;
        if count == 0 || lane_stride < rows || values.bytes() < count * 8 || keys.bytes() < count * 4
            || remainder.bytes() < count * 4 || mask.bytes() < count || output.bytes() < last
            || !output_offset.is_multiple_of(8)
        {
            return Err("torch remainder select spans are shorter than their rows".into());
        }
        let status = unsafe {
            (self.select_by_remainder_i64)(values.ptr(), keys.ptr(), divisor, fill, remainder.ptr_mut(), mask.ptr_mut(),
                output.ptr_at(output_offset).cast_mut(), lane_stride as i64, lanes as i64, rows as i64, device, stream)
        };
        if status != 0 {
            return Err(last_error(self.error, "torch remainder select"));
        }
        Ok(())
    }

    /// The C4 indexer metadata of `rows` rows: `lengths = min(clamp1, topk)`
    /// and `table[r][p] = pages[r][p]` for pages holding a compressed row of
    /// `live[r]` (`page` rows each), else `-1`, over `table_width` columns of
    /// a `page_stride`-column page table. `columns` holds `0..table_width`.
    ///
    /// # Safety
    /// As [`Self::add_i32`].
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn c4_index_metadata(
        &self, clamp1: &DeviceBuf, live: &DeviceBuf, pages: &DeviceBuf, page_stride: usize, columns: &DeviceBuf,
        topk: usize, page: usize, used: &mut DeviceBuf, mask: &mut DeviceBuf, lengths: &mut DeviceBuf,
        table: &mut DeviceBuf, rows: usize, table_width: usize, device: i32, stream: *mut c_void,
    ) -> Result<()> {
        if rows == 0 || table_width == 0 || page_stride < table_width || clamp1.bytes() < rows * 4
            || live.bytes() < rows * 4 || pages.bytes() < rows * page_stride * 4 || columns.bytes() < table_width * 4
            || used.bytes() < rows * 4 || mask.bytes() < rows * table_width || lengths.bytes() < rows * 4
            || table.bytes() < rows * table_width * 4
        {
            return Err("torch C4 index metadata spans are shorter than their rows".into());
        }
        let status = unsafe {
            (self.c4_index_metadata)(clamp1.ptr(), live.ptr(), pages.ptr(), page_stride as i64, columns.ptr(),
                topk as i64, page as i64, used.ptr_mut(), mask.ptr_mut(), lengths.ptr_mut(), table.ptr_mut(),
                rows as i64, table_width as i64, device, stream)
        };
        if status != 0 {
            return Err(last_error(self.error, "torch C4 index metadata"));
        }
        Ok(())
    }

    /// SGLang FutureMap store: span `i`'s new length (`new_lengths` i64),
    /// bonus (i32) and draft (the token word of `draft_pairs`) go to slot
    /// `slots[i]` (i64) of `table_rows`-entry slot tables.
    ///
    /// # Safety
    /// As [`Self::add_i32`]; every slot index is below `table_rows`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn store_slot_state(
        &self, new_lengths: &DeviceBuf, bonus: &DeviceBuf, draft_pairs: &DeviceBuf, slots: &DeviceBuf, spans: usize,
        draft_scratch: &mut DeviceBuf, slot_lengths: &mut DeviceBuf, slot_bonus: &mut DeviceBuf,
        slot_draft: &mut DeviceBuf, table_rows: usize, device: i32, stream: *mut c_void,
    ) -> Result<()> {
        if spans == 0 || new_lengths.bytes() < spans * 8 || bonus.bytes() < spans * 4 || draft_pairs.bytes() < spans * 8
            || slots.bytes() < spans * 8 || draft_scratch.bytes() < spans * 4 || slot_lengths.bytes() < table_rows * 8
            || slot_bonus.bytes() < table_rows * 4 || slot_draft.bytes() < table_rows * 4
        {
            return Err("torch slot state spans are shorter than their rows".into());
        }
        let status = unsafe {
            (self.store_slot_state)(new_lengths.ptr(), bonus.ptr(), draft_pairs.ptr(), slots.ptr(), spans as i64,
                draft_scratch.ptr_mut(), slot_lengths.ptr_mut(), slot_bonus.ptr_mut(), slot_draft.ptr_mut(),
                table_rows as i64, device, stream)
        };
        if status != 0 {
            return Err(last_error(self.error, "torch slot state store"));
        }
        Ok(())
    }

    /// SGLang FutureMap load for two lanes of `rows`: lane `l` row `r` reads
    /// slot `slots[l][r]`; lengths `slot_lengths + 1 + l` (1 on `padding`
    /// rows), tokens lane 0 from `slot_bonus`, lane 1 from `slot_draft`.
    ///
    /// # Safety
    /// As [`Self::add_i32`]; every slot index is below `table_rows`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn load_slot_rows(
        &self, slot_lengths: &DeviceBuf, slot_bonus: &DeviceBuf, slot_draft: &DeviceBuf, table_rows: usize,
        slots: &DeviceBuf, padding: &DeviceBuf, gathered: &mut DeviceBuf, lengths: &mut DeviceBuf,
        tokens: &mut DeviceBuf, rows: usize, device: i32, stream: *mut c_void,
    ) -> Result<()> {
        let count = 2 * rows;
        if rows == 0 || slot_lengths.bytes() < table_rows * 8 || slot_bonus.bytes() < table_rows * 4
            || slot_draft.bytes() < table_rows * 4 || slots.bytes() < count * 8 || padding.bytes() < count
            || gathered.bytes() < count * 8 || lengths.bytes() < count * 4 || tokens.bytes() < count * 4
        {
            return Err("torch slot row spans are shorter than their rows".into());
        }
        let status = unsafe {
            (self.load_slot_rows)(slot_lengths.ptr(), slot_bonus.ptr(), slot_draft.ptr(), table_rows as i64,
                slots.ptr(), padding.ptr(), gathered.ptr_mut(), lengths.ptr_mut(), tokens.ptr_mut(), rows as i64,
                device, stream)
        };
        if status != 0 {
            return Err(last_error(self.error, "torch slot row load"));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------

/// The loaded D-4a libraries of one process.
pub(in crate::real) struct D4aRuntime {
    manifest: D4aManifest,
    pub(in crate::real) ffi: Arc<SglangFfi>,
    pub(in crate::real) plan: CompressPlanLib,
    pub(in crate::real) triton: Arc<TritonLib>,
    _runtime: Preloaded,
}

impl D4aRuntime {
    pub(in crate::real) fn open(manifest: D4aManifest) -> Result<Self> {
        let runtime = manifest.verified("runtime/libtvm_ffi.so")?;
        Self::open_with_runtime(manifest, &runtime)
    }

    /// [`Self::open`] preloading the `libtvm_ffi.so` at `runtime` instead of
    /// the manifest's copy: the B32 bridges already loaded that path, and a
    /// second copy of the same library would split its global registries.
    /// Its SHA256 must equal the manifest's pinned runtime.
    pub(in crate::real) fn open_with_runtime(manifest: D4aManifest, runtime: &Path) -> Result<Self> {
        let pinned = manifest.files.get("runtime/libtvm_ffi.so").ok_or("D-4a manifest lacks its tvm_ffi runtime")?;
        if pro_file_sha256(runtime)? != *pinned {
            return Err("D-4a tvm_ffi runtime differs from the pinned build".into());
        }
        let runtime = preload_global(runtime)?;
        let ffi_library = Library::open(&manifest.verified("ffi/libnative-pro-sglang-ffi.so")?)?;
        let ffi = SglangFfi {
            open: symbol!(ffi_library, c"ds_sgl_ffi_open"),
            call: symbol!(ffi_library, c"ds_sgl_ffi_call"),
            close: symbol!(ffi_library, c"ds_sgl_ffi_close"),
            error: symbol!(ffi_library, c"ds_sgl_ffi_last_error"),
            _library: ffi_library,
        };
        let plan_library = Library::open(&manifest.verified("cplan/libnative-pro-cplan.so")?)?;
        let plan = CompressPlanLib {
            prefill: symbol!(plan_library, c"ds_pro_cplan_prefill"),
            decode: symbol!(plan_library, c"ds_pro_cplan_decode"),
            mtp_pad: symbol!(plan_library, c"ds_pro_cplan_mtp_pad"),
            error: symbol!(plan_library, c"ds_pro_cplan_last_error"),
            _library: plan_library,
        };
        let triton_library = Library::open(&manifest.verified("triton/libnative-pro-triton-launch.so")?)?;
        let triton = TritonLib {
            open: symbol!(triton_library, c"ds_pro_triton_open"),
            launch: symbol!(triton_library, c"ds_pro_triton_launch"),
            close: symbol!(triton_library, c"ds_pro_triton_close"),
            error: symbol!(triton_library, c"ds_pro_triton_last_error"),
            _library: triton_library,
        };
        Ok(Self { manifest, ffi: Arc::new(ffi), plan, triton: Arc::new(triton), _runtime: runtime })
    }

    /// `module` is the cache module name, e.g.
    /// `dpsk_v4_compress_4_v2_512_fp32_t_fp32_t_fp32_t_true`.
    pub(in crate::real) fn sglang_function(&self, module: &str, function: &str) -> Result<SglangFunction> {
        let path = self.manifest.verified(&format!("ffi/modules/sgl_kernel_jit_{module}.so"))?;
        let c_path = CString::new(path.as_os_str().as_bytes())?;
        let c_function = CString::new(function)?;
        let mut handle = std::ptr::null_mut();
        if unsafe { (self.ffi.open)(c_path.as_ptr(), c_function.as_ptr(), &mut handle) } != 0 {
            return Err(last_error(self.ffi.error, &format!("open SGLang {module}.{function}")));
        }
        Ok(SglangFunction {
            ffi: self.ffi.clone(),
            handle: NonNull::new(handle).ok_or("SGLang function handle is null")?,
            name: format!("{module}.{function}"),
        })
    }

    /// Load a pinned Triton cubin by kernel name and cubin file stem
    /// (`<kernel>-<variant>`), taking its parameter list from the receipt.
    pub(in crate::real) fn triton_kernel(&self, device: i32, kernel: &str, variant: &str) -> Result<TritonKernel> {
        let receipt_path = self.manifest.verified(&format!("triton/{kernel}/receipt.json"))?;
        let receipt: serde_json::Value = serde_json::from_slice(&std::fs::read(receipt_path)?)?;
        let stem = format!("{kernel}-{variant}.cubin");
        let entry = receipt["variants"].as_array().ok_or("Triton receipt has no variants")?
            .iter()
            .find(|v| v["cubin"]["path"].as_str().is_some_and(|p| p.ends_with(&stem)))
            .ok_or_else(|| format!("Triton receipt lacks {stem}"))?;
        let cubin = std::fs::read(self.manifest.verified(&format!("triton/{kernel}/{stem}"))?)?;
        let warps = entry["num_warps"].as_u64().ok_or("Triton receipt lacks num_warps")? as u32;
        let shared = entry["shared_bytes"].as_u64().or_else(|| entry["shared"].as_u64()).unwrap_or(0) as u32;
        let mut params = Vec::new();
        for param in entry["param_abi"].as_array().ok_or("Triton receipt lacks param_abi")? {
            if param["note"].as_str().is_some_and(|n| n.contains("implicit")) {
                continue;
            }
            params.push(match (param["kind"].as_str(), param["size"].as_u64()) {
                (Some("pointer"), Some(8)) => TritonParam::Pointer,
                (_, Some(8)) => TritonParam::I64,
                (_, Some(4)) => TritonParam::I32,
                _ => return Err("Triton receipt parameter has an unknown width".into()),
            });
        }
        let name = CString::new(kernel)?;
        let mut handle = std::ptr::null_mut();
        if unsafe { (self.triton.open)(&mut handle, device, cubin.as_ptr().cast(), cubin.len() as u64, name.as_ptr(), shared) } != 0 {
            return Err(last_error(self.triton.error, &format!("open Triton {kernel}")));
        }
        Ok(TritonKernel {
            lib: self.triton.clone(),
            handle: NonNull::new(handle).ok_or("Triton kernel handle is null")?,
            name: kernel.to_owned(),
            params,
            block: 32 * warps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_abi_matches_the_c_header() {
        assert_eq!(std::mem::size_of::<FfiTensor>(), 8 + 4 + 1 + 1 + 2 + 4 + 4 + 48 + 48 + 8);
        assert_eq!(std::mem::size_of::<FfiArg>(), 4 + 4 + 8 + 8 + std::mem::size_of::<FfiTensor>());
        assert_eq!(std::mem::offset_of!(FfiArg, tensor), 24);
        assert_eq!(std::mem::size_of::<CompressPlanPrefillArgs>(), 8 * 8 + 6 * 4);
        assert_eq!(std::mem::size_of::<CompressPlanDecodeArgs>(), 6 * 8 + 5 * 4 + 4);
        assert_eq!(std::mem::offset_of!(CompressPlanDecodeArgs, batch_size), 48);
    }

    #[test]
    fn strided_views_stay_inside_their_buffer() {
        let view = FfiArg::strided(0x1000, 64 * 4, 0, Dtype::F32, &[4, 16], None).unwrap();
        assert_eq!((view.tensor.shape[0], view.tensor.shape[1]), (4, 16));
        assert_eq!((view.tensor.strides[0], view.tensor.strides[1]), (16, 1));
        assert!(FfiArg::strided(0x1000, 64 * 4, 4, Dtype::F32, &[4, 16], None).is_err());
        let rows = FfiArg::strided(0x1000, 128 * 4, 0, Dtype::F32, &[4, 16], Some(&[32, 1])).unwrap();
        assert_eq!(rows.tensor.strides[0], 32);
        assert!(FfiArg::strided(0x1000, 0, 0, Dtype::U8, &[0], None).is_ok());
    }
}

// ---------------------------------------------------------------------------
// R2 E-7f: SGLang's DSV4 GEMM-input FP8 quant

/// `IG_PRO_SGL_FP8_QUANT=1`: the verify graph's 64-row FP8 activation quants
/// (fused WQKV input, Q-LoRA, WoB input) run SGLang's JIT
/// `PerTokenGroupQuantFlatKernel<bf16, e4m3, 128, ue8m0, column-major,
/// TMA-aligned, no SiLU, PDL>`, as SGLang's DSV4 `wqkv_a` / `wq_b` / `wo_b`
/// linears do. Its packed UE8M0 scale layout is the one our DeepGEMM reads.
pub(in crate::real) fn sgl_fp8_quant_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("IG_PRO_SGL_FP8_QUANT").as_deref() == Ok("1"))
}

const SGL_FP8_QUANT_MODULE: &str = "per_token_group_quant_bf16_t_fp8_e4m3_t_128_true_false_true_false_true_flat";

pub(in crate::real) struct SglFp8Quant {
    function: SglangFunction,
    device: i32,
    _runtime: D4aRuntime,
}

impl SglFp8Quant {
    /// `tvm_ffi` is the `libtvm_ffi.so` the B32 bridges loaded (open after them).
    pub(in crate::real) fn open(device: i32, tvm_ffi: &Path) -> Result<Self> {
        let manifest = D4aManifest::from_env()?.ok_or("IG_PRO_SGL_FP8_QUANT needs IG_PRO_D4A_MANIFEST")?;
        let runtime = D4aRuntime::open_with_runtime(manifest, tvm_ffi)?;
        let function = runtime.sglang_function(SGL_FP8_QUANT_MODULE, "per_token_group_quant")?;
        Ok(Self { function, device, _runtime: runtime })
    }

    /// BF16 `[rows, cols]` to E4M3 `[rows, cols]` plus UE8M0 scales packed
    /// four per int32, column-major `[rows, cols / 512]` with strides `[1, rows]`.
    ///
    /// # Safety
    /// All three buffers must stay resident while a graph that captured this
    /// call can replay.
    unsafe fn enqueue(
        &self, activation: &mut DeviceBuf, scales: &mut DeviceBuf, input: &DeviceBuf, rows: usize, cols: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        if rows == 0 || rows % 4 != 0 || cols % 512 != 0 {
            return Err("SGLang FP8 quant needs rows in fours and 512-column scale words".into());
        }
        let words = cols / 512;
        let args = [
            FfiArg::cuda(input, 0, Dtype::Bf16, &[rows, cols])?,
            FfiArg::cuda(activation, 0, Dtype::F8E4M3, &[rows, cols])?,
            FfiArg::strided(scales.ptr() as usize, scales.bytes(), 0, Dtype::I32, &[rows, words], Some(&[1, rows]))?,
        ];
        unsafe { self.function.call(self.device, &args, stream) }
    }
}

thread_local! {
    static CAPTURE_QUANT: std::cell::Cell<*const SglFp8Quant> = const { std::cell::Cell::new(std::ptr::null()) };
}

/// Routes this thread's 64-row graph quants to `quant` while alive.
pub(in crate::real) struct SglQuantScope(());

impl SglQuantScope {
    pub(in crate::real) fn enter(quant: &SglFp8Quant) -> Self {
        CAPTURE_QUANT.with(|hook| hook.set(quant));
        Self(())
    }
}

impl Drop for SglQuantScope {
    fn drop(&mut self) {
        CAPTURE_QUANT.with(|hook| hook.set(std::ptr::null()));
    }
}

/// The graph FP8 activation quant: SGLang's kernel for the verify graph's rows
/// (64, or 128 with four lanes) inside an [`SglQuantScope`], otherwise ours
/// (which also flags nonfinite input).
///
/// # Safety
/// Same contract as `ig_kernels::pro_fp8_quant::enqueue_graph_rows`.
pub(in crate::real) unsafe fn enqueue_graph_quant(
    activation: &mut DeviceBuf, scales: &mut DeviceBuf, input: &DeviceBuf, invalid: &mut DeviceBuf, rows: u32,
    cols: u32, stream: *mut c_void,
) -> Result<()> {
    let hooked = CAPTURE_QUANT.with(|hook| hook.get());
    if rows as usize == crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS && !hooked.is_null() {
        // SAFETY: the scope that set the hook outlives this call.
        return unsafe { (*hooked).enqueue(activation, scales, input, rows as usize, cols as usize, stream) };
    }
    unsafe { ig_kernels::pro_fp8_quant::enqueue_graph_rows(activation, scales, input, invalid, rows, cols, stream) }
        .map_err(Into::into)
}
