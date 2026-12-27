//! Mega MoE (behind `HY4F_MEGA_MOE`, which hy4f-serve's launcher sets while `[scheduler] mega_moe`
//! is on; off by default): DeepGEMM's sm100 `fp8_fp4_mega_moe`, which
//! dispatches, runs the routed experts and combines in one kernel over a symmetric buffer the
//! eight rank processes map into each other.
//!
//! Copied from GLM-5.3's engine crate, its module `r5_native_moe_mega.rs` (the same DeepGEMM
//! entries at the same MoE shape). What differs for Hy4f:
//!
//!   * no shared expert inside the kernel: Hy4f's is BF16 and stays outside, so the four shared
//!     weight arguments are `None`, the buffer is sized for zero shared experts, and there is no
//!     shared-scale copy;
//!   * the SwiGLU of the routed experts is clamped at 10 (`activation_clamp`);
//!   * one buffer of 3,840 tokens per rank serves every step (prompt, verify and single-request
//!     steps all run eagerly with their own row counts).
//!
//! This module holds three pieces:
//!
//!   * the tvm-ffi C ABI the DeepGEMM entries are called through (`__tvm_ffi_*` symbols of
//!     DeepGEMM's `_C.so`, the `TVMFFI*` functions of libtvm_ffi);
//!   * the symmetric buffer: one `cudaMalloc` per rank, its IPC handle exchanged over the MoE
//!     session's NCCL communicator and opened by every peer, zeroed behind a barrier; its
//!     layout is DeepGEMM's own (`get_symm_buffer_size_for_mega_moe` and the slice function it
//!     returns), checked against the layout the cached kernels were built for;
//!   * the argument lists of `mega_moe_pre_dispatch` and `fp8_fp4_mega_moe`, every tensor
//!     with the shape, dtype and strides DeepGEMM asserts.
//!
//! DeepGEMM launches on the C10 current stream. Every call goes through libprefill's
//! `r10_dense_gemm_on_stream`, which sets the given stream as both the C10 and the TVM
//! current stream around a callback, so the launches land on the rank stream.

use super::{error, Raw, Session, HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, TOP_K};
use crate::forward_device::fence_kernel_writes;
use crate::r4_qualified_library::Module;
use crate::Result;
use hy4f_kernels::host::{DeviceBuf, Event, Stream};
use hy4f_kernels::hy4f::megamoe::{self, IpcHandle, PeerMapping, IPC_HANDLE_BYTES, SF_WORDS};
use std::ffi::{c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::{self, NonNull};

pub(super) const RANKS: usize = 8;
pub(super) const EXPERTS: usize = crate::hy4f_contract::ROUTED_EXPERTS as usize;
/// Most rows of one Mega MoE call: a step's rows on one rank.
pub(super) const ROWS: usize = 3840;
/// `num_max_tokens_per_rank` of the buffer: `ROWS` aligned to DeepGEMM's token alignment.
pub(super) const MAX_TOKENS: usize = 3840;
/// Every BLOCK_M DeepGEMM picks for 1..=`ROWS` rows with this buffer, in increasing order.
pub(super) const BLOCK_M: [usize; 6] = [16, 32, 64, 128, 192, 240];
/// The cache entries of the Mega MoE kernels (exact SwiGLU, clamp 10, no shared expert), by
/// `BLOCK_M` index.
pub(super) const ENTRIES: [&str; 6] = [
    "sm100_fp8_fp4_mega_moe.e099b70475cabac213bd3383362bde65",
    "sm100_fp8_fp4_mega_moe.e7cb52a5ddb77ad3f6398535a50b9a8c",
    "sm100_fp8_fp4_mega_moe.b9f514e16a2ce96c2f3a44b47c8eef94",
    "sm100_fp8_fp4_mega_moe.8c2b1f59d4c212a70efbfcbb34ffeacf",
    "sm100_fp8_fp4_mega_moe.1edb084c49942301b264bb18ee0a577b",
    "sm100_fp8_fp4_mega_moe.b9057cc184ae50e5c31a06289b6dff65",
];
/// The cache entries of `mega_moe_pre_dispatch`: without and with programmatic dependent launch.
pub(super) const PRE_DISPATCH_ENTRIES: [&str; 2] = [
    "sm100_mega_moe_pre_dispatch.e4f85e7a97410f5febeca773280f4be4",
    "sm100_mega_moe_pre_dispatch.8b693c493059cad2d5a280f86159e756",
];
/// The SwiGLU limit of Hy4f's routed experts.
pub(super) const ACTIVATION_CLAMP: f64 = 10.0;

/// Refuses Mega MoE when DeepGEMM's cache (`cache`, the `DG_JIT_CACHE_DIR` the launcher sets)
/// lacks one of its kernels: every entry must be committed with its cubin there, or DeepGEMM
/// would compile the missing one with nvcc mid-step.
pub(super) fn check_entries(cache: Option<&std::path::Path>) -> Result<()> {
    let cache = cache.ok_or_else(|| error("HY4F_MEGA_MOE needs DG_JIT_CACHE_DIR (the deepgemm kernel group)"))?;
    let missing: Vec<&str> = ENTRIES
        .iter()
        .chain(&PRE_DISPATCH_ENTRIES)
        .copied()
        .filter(|name| {
            let entry = cache.join("cache").join(name);
            !(entry.join(".committed").is_file() && entry.join("kernel.cubin").is_file())
        })
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(error(format!(
            "HY4F_MEGA_MOE: the deepgemm kernel group at {} lacks the Mega MoE kernels {} (an install \
             without them)",
            cache.display(),
            missing.join(", ")
        )))
    }
}
/// UE8M0 scale granularity of the Mega MoE recipe (1, 1, 32).
pub(super) const SF_GRANULARITY: usize = 32;
const MMA: &CStr = c"fp8xfp8";
const ACTIVATION: &CStr = c"swiglu";

// ---------------------------------------------------------------------------------------
// tvm-ffi C ABI (tvm/ffi/c_api.h, dlpack/dlpack.h)
// ---------------------------------------------------------------------------------------

mod abi {
    use super::Raw;

    pub const NONE: i32 = 0;
    pub const INT: i32 = 1;
    pub const BOOL: i32 = 2;
    pub const FLOAT: i32 = 3;
    pub const DL_TENSOR_PTR: i32 = 7;
    pub const RAW_STR: i32 = 8;
    pub const FUNCTION: i32 = 68;
    pub const TENSOR: i32 = 70;
    pub const ARRAY: i32 = 71;
    /// `sizeof(TVMFFIObject)`: the reference count, type index and deleter in front of every
    /// object's cell (`TVMFFISeqCell`, `DLTensor`, `TVMFFIErrorCell`).
    pub const OBJECT_HEADER: usize = 24;
    pub const KDL_CUDA: i32 = 2;

    /// `TVMFFIAny`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Any {
        pub type_index: i32,
        pub padding: u32,
        pub value: u64,
    }

    impl Any {
        pub const fn none() -> Self {
            Self { type_index: NONE, padding: 0, value: 0 }
        }
    }

    /// `DLTensor`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct DlTensor {
        pub data: Raw,
        pub device_type: i32,
        pub device_id: i32,
        pub ndim: i32,
        pub code: u8,
        pub bits: u8,
        pub lanes: u16,
        pub shape: *const i64,
        pub strides: *const i64,
        pub byte_offset: u64,
    }

    /// `TVMFFIByteArray`.
    #[repr(C)]
    pub struct ByteArray {
        pub data: *const u8,
        pub size: usize,
    }

    /// `TVMFFISeqCell`.
    #[repr(C)]
    pub struct SeqCell {
        pub data: *const Any,
        pub size: i64,
        pub capacity: i64,
        pub deleter: Raw,
    }

    /// The head of `TVMFFIErrorCell`.
    #[repr(C)]
    pub struct ErrorCell {
        pub kind: ByteArray,
        pub message: ByteArray,
    }

    pub type SafeCall = unsafe extern "C" fn(Raw, *const Any, i32, *mut Any) -> i32;
    pub type GetGlobal = unsafe extern "C" fn(*const ByteArray, *mut Raw) -> i32;
    pub type FunctionCall = unsafe extern "C" fn(Raw, *mut Any, i32, *mut Any) -> i32;
    pub type DecRef = unsafe extern "C" fn(Raw) -> i32;
    pub type MoveError = unsafe extern "C" fn(*mut Raw);
    pub type SetStream = unsafe extern "C" fn(i32, i32, Raw, *mut Raw) -> i32;
}
use abi::Any;

/// DLPack dtype of a tensor argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Dtype {
    Bf16,
    Fp8,
    I8,
    I32,
    I64,
    F32,
}

impl Dtype {
    /// (`DLDataTypeCode`, bits).
    fn code_bits(self) -> (u8, u8) {
        match self {
            Dtype::Bf16 => (4, 16),
            Dtype::Fp8 => (10, 8), // kDLFloat8_e4m3fn
            Dtype::I8 => (0, 8),
            Dtype::I32 => (0, 32),
            Dtype::I64 => (0, 64),
            Dtype::F32 => (2, 32),
        }
    }
}

/// One tensor argument: a device address with its shape and element strides.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TensorArg {
    pub ptr: Raw,
    pub dtype: Dtype,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
}

impl TensorArg {
    /// Row-major contiguous.
    pub fn contiguous(ptr: Raw, dtype: Dtype, shape: &[usize]) -> Self {
        let mut strides = vec![1i64; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1] as i64;
        }
        Self { ptr, dtype, shape: shape.iter().map(|&d| d as i64).collect(), strides }
    }

    /// UE8M0 scales packed four to an int32, MN-major (`[groups,] mn, k / (4 * 32)` with the
    /// mn index contiguous), the layout DeepGEMM's `check_sf_layout` asserts.
    pub fn mn_major_scales(ptr: Raw, groups: Option<usize>, mn: usize, k: usize) -> Self {
        let words = k / (4 * SF_GRANULARITY);
        match groups {
            Some(g) => Self {
                ptr,
                dtype: Dtype::I32,
                shape: vec![g as i64, mn as i64, words as i64],
                strides: vec![(mn * words) as i64, 1, mn as i64],
            },
            None => Self {
                ptr,
                dtype: Dtype::I32,
                shape: vec![mn as i64, words as i64],
                strides: vec![1, mn as i64],
            },
        }
    }
}

/// One argument of a tvm-ffi call.
#[derive(Clone, Debug)]
pub(super) enum Arg {
    Tensor(TensorArg),
    None,
    Int(i64),
    Bool(bool),
    /// A double (DeepGEMM's `Optional<double>`).
    Float(f64),
    Str(&'static CStr),
    /// A borrowed `ffi.Array` object (also accepted where DeepGEMM takes a `Tuple`).
    Array(Raw),
}

/// The packed form of an argument list; borrows the list for its tensors' shapes.
pub(super) struct Packed<'a> {
    _tensors: Box<[abi::DlTensor]>,
    pub anys: Vec<Any>,
    _args: std::marker::PhantomData<&'a [Arg]>,
}

pub(super) fn pack(rank: i32, args: &[Arg]) -> Packed<'_> {
    let tensors: Box<[abi::DlTensor]> = args
        .iter()
        .filter_map(|a| match a {
            Arg::Tensor(t) => {
                let (code, bits) = t.dtype.code_bits();
                Some(abi::DlTensor {
                    data: t.ptr,
                    device_type: abi::KDL_CUDA,
                    device_id: rank,
                    ndim: t.shape.len() as i32,
                    code,
                    bits,
                    lanes: 1,
                    shape: t.shape.as_ptr(),
                    strides: t.strides.as_ptr(),
                    byte_offset: 0,
                })
            }
            _ => None,
        })
        .collect();
    let mut next = 0;
    let anys = args
        .iter()
        .map(|a| match a {
            Arg::Tensor(_) => {
                let at = &tensors[next] as *const abi::DlTensor;
                next += 1;
                Any { type_index: abi::DL_TENSOR_PTR, padding: 0, value: at as u64 }
            }
            Arg::None => Any::none(),
            Arg::Int(v) => Any { type_index: abi::INT, padding: 0, value: *v as u64 },
            Arg::Bool(v) => Any { type_index: abi::BOOL, padding: 0, value: u64::from(*v) },
            Arg::Float(v) => Any { type_index: abi::FLOAT, padding: 0, value: v.to_bits() },
            Arg::Str(s) => Any { type_index: abi::RAW_STR, padding: 0, value: s.as_ptr() as u64 },
            Arg::Array(h) => Any { type_index: abi::ARRAY, padding: 0, value: *h as u64 },
        })
        .collect();
    Packed { _tensors: tensors, anys, _args: std::marker::PhantomData }
}

/// The libtvm_ffi functions and the DeepGEMM entries; all process symbols (the engine's
/// launcher loads DeepGEMM's `_C.so` and libtvm_ffi globally).
pub(super) struct Ffi {
    get_global: abi::GetGlobal,
    call: abi::FunctionCall,
    dec_ref: abi::DecRef,
    move_error: abi::MoveError,
    pub set_stream: abi::SetStream,
    size: abi::SafeCall,
    pre_dispatch: abi::SafeCall,
    mega: abi::SafeCall,
    alignment: abi::SafeCall,
    block_m: abi::SafeCall,
}

/// An owned tvm-ffi object reference.
pub(super) struct Object<'f> {
    handle: NonNull<c_void>,
    ffi: &'f Ffi,
}

impl Object<'_> {
    pub fn raw(&self) -> Raw {
        self.handle.as_ptr()
    }
}

impl Drop for Object<'_> {
    fn drop(&mut self) {
        unsafe { (self.ffi.dec_ref)(self.handle.as_ptr()) };
    }
}

/// An `ffi.Array` that lives as long as its owner; passed borrowed to every call.
pub(super) struct ArrayHandle {
    handle: NonNull<c_void>,
    dec_ref: abi::DecRef,
}

// The array is immutable after creation and only read by DeepGEMM's host code.
unsafe impl Send for ArrayHandle {}

impl ArrayHandle {
    pub fn raw(&self) -> Raw {
        self.handle.as_ptr()
    }
}

impl Drop for ArrayHandle {
    fn drop(&mut self) {
        unsafe { (self.dec_ref)(self.handle.as_ptr()) };
    }
}

/// The elements of an array object.
///
/// # Safety
/// `handle` must be a live `ffi.Array` object.
unsafe fn elements<'a>(handle: Raw) -> &'a [Any] {
    let cell = unsafe { &*(handle.cast::<u8>().add(abi::OBJECT_HEADER).cast::<abi::SeqCell>()) };
    if cell.size <= 0 || cell.data.is_null() {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(cell.data, cell.size as usize) }
}

/// The DLTensor of a tensor object.
///
/// # Safety
/// `handle` must be a live `ffi.Tensor` object.
unsafe fn dl_tensor<'a>(handle: Raw) -> &'a abi::DlTensor {
    unsafe { &*(handle.cast::<u8>().add(abi::OBJECT_HEADER).cast::<abi::DlTensor>()) }
}

fn byte_text(bytes: &abi::ByteArray) -> String {
    if bytes.data.is_null() {
        return String::new();
    }
    String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(bytes.data, bytes.size) }).into_owned()
}

impl Ffi {
    pub fn open() -> Result<Self> {
        macro_rules! process {
            ($name:literal, $ty:ty) => {
                unsafe {
                    std::mem::transmute::<Raw, $ty>(Module::process_symbol(
                        concat!($name, "\0").as_bytes(),
                    )?)
                }
            };
        }
        Ok(Self {
            get_global: process!("TVMFFIFunctionGetGlobal", abi::GetGlobal),
            call: process!("TVMFFIFunctionCall", abi::FunctionCall),
            dec_ref: process!("TVMFFIObjectDecRef", abi::DecRef),
            move_error: process!("TVMFFIErrorMoveFromRaised", abi::MoveError),
            set_stream: process!("TVMFFIEnvSetStream", abi::SetStream),
            size: process!("__tvm_ffi_get_symm_buffer_size_for_mega_moe", abi::SafeCall),
            pre_dispatch: process!("__tvm_ffi_mega_moe_pre_dispatch", abi::SafeCall),
            mega: process!("__tvm_ffi_fp8_fp4_mega_moe", abi::SafeCall),
            alignment: process!("__tvm_ffi_get_token_alignment_for_mega_moe", abi::SafeCall),
            block_m: process!("__tvm_ffi_get_block_m_for_mega_moe", abi::SafeCall),
        })
    }

    /// The raised error's kind and message, taken (and released) from the thread's slot.
    fn raised(&self, operation: &str) -> crate::Error {
        let mut handle = ptr::null_mut();
        unsafe { (self.move_error)(&mut handle) };
        if handle.is_null() {
            return error(format!("{operation}: failed without a raised error"));
        }
        let cell = unsafe { &*(handle.cast::<u8>().add(abi::OBJECT_HEADER).cast::<abi::ErrorCell>()) };
        let text = format!("{operation}: {}: {}", byte_text(&cell.kind), byte_text(&cell.message));
        unsafe { (self.dec_ref)(handle) };
        error(text)
    }

    /// Call a DeepGEMM entry; returns its result (owned).
    fn safe_call(&self, entry: abi::SafeCall, operation: &str, args: &[Any]) -> Result<Any> {
        let mut result = Any::none();
        let status = unsafe { entry(ptr::null_mut(), args.as_ptr(), args.len() as i32, &mut result) };
        if status != 0 {
            return Err(self.raised(operation));
        }
        Ok(result)
    }

    fn object(&self, any: Any, type_index: i32, what: &str) -> Result<Object<'_>> {
        let handle = NonNull::new(any.value as Raw).filter(|_| any.type_index == type_index);
        match handle {
            Some(handle) => Ok(Object { handle, ffi: self }),
            None => {
                if any.type_index >= 64 && any.value != 0 {
                    unsafe { (self.dec_ref)(any.value as Raw) };
                }
                Err(error(format!("{what}: expected type {type_index}, got {}", any.type_index)))
            }
        }
    }

    fn int(&self, any: Any, what: &str) -> Result<i64> {
        if any.type_index != abi::INT {
            if any.type_index >= 64 && any.value != 0 {
                unsafe { (self.dec_ref)(any.value as Raw) };
            }
            return Err(error(format!("{what}: expected an integer, got type {}", any.type_index)));
        }
        Ok(any.value as i64)
    }

    /// An `ffi.Array` of integers (DeepGEMM's `Array<int64_t>` and `Tuple<int64_t, ...>`).
    pub fn int_array(&self, values: &[i64]) -> Result<ArrayHandle> {
        let name = b"ffi.Array";
        let key = abi::ByteArray { data: name.as_ptr(), size: name.len() };
        let mut function = ptr::null_mut();
        if unsafe { (self.get_global)(&key, &mut function) } != 0 {
            return Err(self.raised("ffi.Array lookup"));
        }
        let function = self.object(
            Any { type_index: abi::FUNCTION, padding: 0, value: function as u64 },
            abi::FUNCTION,
            "ffi.Array",
        )?;
        let mut args: Vec<Any> =
            values.iter().map(|&v| Any { type_index: abi::INT, padding: 0, value: v as u64 }).collect();
        let mut result = Any::none();
        if unsafe { (self.call)(function.raw(), args.as_mut_ptr(), args.len() as i32, &mut result) } != 0 {
            return Err(self.raised("ffi.Array"));
        }
        let array = self.object(result, abi::ARRAY, "ffi.Array result")?;
        let read: Vec<i64> = unsafe { elements(array.raw()) }
            .iter()
            .map(|a| if a.type_index == abi::INT { a.value as i64 } else { i64::MIN })
            .collect();
        if read != values {
            return Err(error("ffi.Array holds other values than it was given"));
        }
        let handle = array.handle;
        std::mem::forget(array);
        Ok(ArrayHandle { handle, dec_ref: self.dec_ref })
    }

    pub fn token_alignment(&self) -> Result<i64> {
        let result = self.safe_call(self.alignment, "get_token_alignment_for_mega_moe", &[])?;
        self.int(result, "token alignment")
    }

    pub fn block_m(&self, rows: usize) -> Result<i64> {
        let args = [RANKS, EXPERTS, MAX_TOKENS, rows, TOP_K]
            .into_iter()
            .map(|v| Arg::Int(v as i64))
            .chain([Arg::Str(MMA)])
            .collect::<Vec<_>>();
        let packed = pack(0, &args);
        let result = self.safe_call(self.block_m, "get_block_m_for_mega_moe", &packed.anys)?;
        self.int(result, "BLOCK_M")
    }
}

// ---------------------------------------------------------------------------------------
// Symmetric buffer layout
// ---------------------------------------------------------------------------------------

/// One view of the symmetric buffer: byte offset, dtype as DeepGEMM's slice function hands it
/// over (FP8 crosses DLPack as int8), shape and element strides.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct View {
    pub offset: usize,
    pub dtype: Dtype,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
}

/// The views the engine uses, in slice-function order: x, x_sf, topk_idx, topk_weights.
pub(super) const VIEW_NAMES: [&str; 4] = ["x", "x_sf", "topk_idx", "topk_weights"];

/// The layout of the buffer with this model's shape, no shared expert, on a 148-SM B200: the
/// layout the cached kernels were built for, as DeepGEMM reported it on B200 for 3,840 tokens.
/// DeepGEMM computes the live layout at startup; a different one (another SM count,
/// `DG_USE_FP8_COMBINE`) is refused.
pub(super) struct Layout {
    pub bytes: usize,
    pub views: [View; 4],
}

pub(super) const BUFFER_BYTES: usize = 1_427_133_824;

pub(super) fn expected_layout() -> Layout {
    let t = MAX_TOKENS as i64;
    let view = |offset, dtype, columns: usize| View {
        offset,
        dtype,
        shape: vec![t, columns as i64],
        strides: vec![columns as i64, 1],
    };
    Layout {
        bytes: BUFFER_BYTES,
        views: [
            view(35_087_744, Dtype::I8, HIDDEN),
            view(40_985_984, Dtype::I32, SF_WORDS),
            view(41_170_304, Dtype::I64, TOP_K),
            view(41_661_824, Dtype::F32, TOP_K),
        ],
    }
}

/// Read a slice-function view back from its DLTensor.
fn view_of(base: usize, tensor: &abi::DlTensor) -> Result<View> {
    let dtype = match (tensor.code, tensor.bits, tensor.lanes) {
        (0, 8, 1) => Dtype::I8,
        (0, 32, 1) => Dtype::I32,
        (0, 64, 1) => Dtype::I64,
        (2, 32, 1) => Dtype::F32,
        other => return Err(error(format!("unexpected buffer view dtype {other:?}"))),
    };
    let ndim = usize::try_from(tensor.ndim).map_err(error)?;
    if tensor.shape.is_null() || ndim == 0 || ndim > 4 {
        return Err(error("buffer view without a shape"));
    }
    let shape = unsafe { std::slice::from_raw_parts(tensor.shape, ndim) }.to_vec();
    let strides = if tensor.strides.is_null() {
        TensorArg::contiguous(ptr::null_mut(), dtype, &shape.iter().map(|&d| d as usize).collect::<Vec<_>>())
            .strides
    } else {
        unsafe { std::slice::from_raw_parts(tensor.strides, ndim) }.to_vec()
    };
    let address = (tensor.data as usize)
        .checked_add(tensor.byte_offset as usize)
        .ok_or_else(|| error("buffer view address overflow"))?;
    let offset = address.checked_sub(base).ok_or_else(|| error("buffer view before the buffer"))?;
    Ok(View { offset, dtype, shape, strides })
}

/// Compare a live layout with the expected one, naming every difference.
pub(super) fn check_layout(live: &Layout, expected: &Layout) -> Result<()> {
    let mut differences = Vec::new();
    if live.bytes != expected.bytes {
        differences.push(format!("bytes {} (expected {})", live.bytes, expected.bytes));
    }
    for (name, (a, b)) in VIEW_NAMES.iter().zip(live.views.iter().zip(&expected.views)) {
        if a != b {
            differences.push(format!("{name} {a:?} (expected {b:?})"));
        }
    }
    if differences.is_empty() {
        Ok(())
    } else {
        Err(error(format!("Mega MoE buffer layout differs from the cached kernels': {}", differences.join("; "))))
    }
}

// ---------------------------------------------------------------------------------------
// The symmetric buffer
// ---------------------------------------------------------------------------------------

type AllGather = unsafe extern "C" fn(*const c_void, Raw, usize, i32, Raw, Raw) -> i32;
const NCCL_INT8: i32 = 0;

/// This rank's buffer, the peers' buffers mapped into this process, and the address list
/// DeepGEMM takes (`sym_buffer_ptrs`, indexed by rank).
pub(super) struct SymBuffer {
    // Peer mappings close before the local allocation is freed.
    _peers: Vec<PeerMapping>,
    pub local: DeviceBuf,
    pub pointer_array: ArrayHandle,
    pub recipe: ArrayHandle,
    /// The distinct BLOCK_M values DeepGEMM picks for the calls of this buffer.
    pub block_m: Vec<usize>,
}

/// The distinct BLOCK_M values of the calls of 1..=`ROWS` rows, in first-seen order; each must be
/// one of the cached kernels' (`BLOCK_M`). `block_m_of(rows)` is DeepGEMM's
/// `get_block_m_for_mega_moe` for the buffer.
pub(super) fn block_plan(mut block_m_of: impl FnMut(usize) -> Result<i64>) -> Result<Vec<usize>> {
    let mut seen = Vec::new();
    for rows in 1..=ROWS {
        let block_m = block_m_of(rows)?;
        if !BLOCK_M.iter().any(|&b| b as i64 == block_m) {
            return Err(error(format!("DeepGEMM picks BLOCK_M {block_m} for {rows} rows, which no cached kernel has")));
        }
        if !seen.contains(&(block_m as usize)) {
            seen.push(block_m as usize);
        }
    }
    Ok(seen)
}

impl SymBuffer {
    /// Allocate, exchange and map the buffer of every rank, zero it behind a barrier and
    /// check its layout. Every rank calls this at the same point of its startup, on the
    /// session's communicator, before the communicator carries any other traffic.
    pub(super) fn open(ffi: &Ffi, session: &Session, rank: i32, stream: &Stream) -> Result<Self> {
        if !(0..RANKS as i32).contains(&rank) || session.comm == 0 {
            return Err(error("Mega MoE needs one of eight ranks with an open NCCL session"));
        }
        if std::env::var_os("DG_USE_FP8_COMBINE").is_some_and(|v| v != "0") {
            return Err(error("Mega MoE was built for BF16 combine; DG_USE_FP8_COMBINE must be unset"));
        }
        let alignment = ffi.token_alignment()?;
        if alignment <= 0 || MAX_TOKENS as u64 != (ROWS as u64).div_ceil(alignment as u64) * alignment as u64 {
            return Err(error(format!("DeepGEMM token alignment {alignment} does not give {MAX_TOKENS} tokens")));
        }
        let block_m = block_plan(|rows| ffi.block_m(rows))?;
        let expected = expected_layout();
        let size_args = [
            Arg::Int(RANKS as i64),
            Arg::Int(EXPERTS as i64),
            Arg::Int(MAX_TOKENS as i64),
            Arg::Int(TOP_K as i64),
            Arg::Int(HIDDEN as i64),
            Arg::Int(INTERMEDIATE as i64),
            Arg::Str(MMA),
            Arg::Str(ACTIVATION),
            Arg::Int(0),
        ];
        let packed = pack(rank, &size_args);
        let result = ffi.safe_call(ffi.size, "get_symm_buffer_size_for_mega_moe", &packed.anys)?;
        let sized = ffi.object(result, abi::ARRAY, "buffer size result")?;
        let (bytes, slice) = match unsafe { elements(sized.raw()) } {
            [bytes, slice] if bytes.type_index == abi::INT && slice.type_index == abi::FUNCTION => {
                (bytes.value as usize, slice.value as Raw)
            }
            _ => return Err(error("get_symm_buffer_size_for_mega_moe returned an unexpected tuple")),
        };
        if bytes != expected.bytes {
            return Err(error(format!("Mega MoE buffer needs {bytes} bytes, the cached kernels {}", expected.bytes)));
        }

        let mut local = DeviceBuf::alloc(bytes).map_err(error)?;
        let base = local.ptr() as usize;
        let live = Self::slice(ffi, slice, rank, &local)?;
        drop(sized);
        check_layout(&Layout { bytes, views: live }, &expected)?;

        // Exchange the IPC handles over NCCL.
        let gather: AllGather = unsafe {
            std::mem::transmute::<Raw, AllGather>(Module::process_symbol(b"ncclAllGather\0")?)
        };
        let own = megamoe::ipc_handle(&local).map_err(error)?;
        let fence = Event::new_disable_timing().map_err(error)?;
        let mut send = DeviceBuf::alloc(IPC_HANDLE_BYTES).map_err(error)?;
        let mut receive = DeviceBuf::alloc(IPC_HANDLE_BYTES * RANKS).map_err(error)?;
        send.write(0, &own.0).map_err(error)?;
        let all_gather = |send: &DeviceBuf, receive: &mut DeviceBuf, bytes: usize| -> Result<()> {
            let status = unsafe {
                gather(send.ptr(), receive.ptr_mut(), bytes, NCCL_INT8, session.comm as Raw, stream.as_raw())
            };
            if status != 0 {
                return Err(error(format!("ncclAllGather returned {status}")));
            }
            fence_kernel_writes(stream, &fence, "Mega MoE handle exchange")
        };
        all_gather(&send, &mut receive, IPC_HANDLE_BYTES)?;
        let mut handles = vec![0u8; IPC_HANDLE_BYTES * RANKS];
        receive.read(0, &mut handles).map_err(error)?;
        let handles: Vec<IpcHandle> = handles
            .chunks_exact(IPC_HANDLE_BYTES)
            .map(|c| IpcHandle(c.try_into().expect("64-byte chunk")))
            .collect();
        if handles[rank as usize] != own {
            return Err(error("the gathered IPC handles do not hold this rank's own at its index"));
        }
        if (0..RANKS).any(|a| (a + 1..RANKS).any(|b| handles[a] == handles[b])) {
            return Err(error("two ranks gathered the same IPC handle"));
        }
        let mut peers = Vec::with_capacity(RANKS - 1);
        let mut pointers = [0i64; RANKS];
        for (peer, handle) in handles.iter().enumerate() {
            pointers[peer] = if peer == rank as usize {
                base as i64
            } else {
                let mapping = megamoe::ipc_open(handle).map_err(error)?;
                let address = mapping.ptr() as i64;
                peers.push(mapping);
                address
            };
        }

        // Zero every buffer before any rank's kernel may write into a peer's.
        megamoe::memset_async(stream, local.ptr_mut(), 0, bytes).map_err(error)?;
        all_gather(&send, &mut receive, 1)?;

        Ok(Self {
            _peers: peers,
            local,
            pointer_array: ffi.int_array(&pointers)?,
            recipe: ffi.int_array(&[1, 1, SF_GRANULARITY as i64])?,
            block_m,
        })
    }

    /// Run DeepGEMM's slice function over `buffer` and read back the views the engine uses.
    fn slice(ffi: &Ffi, function: Raw, rank: i32, buffer: &DeviceBuf) -> Result<[View; 4]> {
        let whole = [Arg::Tensor(TensorArg::contiguous(
            buffer.ptr().cast_mut(),
            Dtype::I8,
            &[buffer.bytes()],
        ))];
        let mut packed = pack(rank, &whole);
        let mut result = Any::none();
        if unsafe { (ffi.call)(function, packed.anys.as_mut_ptr(), 1, &mut result) } != 0 {
            return Err(ffi.raised("Mega MoE buffer slice"));
        }
        let views = ffi.object(result, abi::ARRAY, "buffer slice result")?;
        let items = unsafe { elements(views.raw()) };
        if items.len() != 13 || items.iter().any(|a| a.type_index != abi::TENSOR || a.value == 0) {
            return Err(error("the Mega MoE buffer slice did not return 13 tensors"));
        }
        let base = buffer.ptr() as usize;
        let mut out = Vec::with_capacity(VIEW_NAMES.len());
        for item in &items[..VIEW_NAMES.len()] {
            out.push(view_of(base, unsafe { dl_tensor(item.value as Raw) })?);
        }
        Ok(out.try_into().expect("four views"))
    }

    pub(super) fn reference(&self) -> BufferRef {
        BufferRef {
            base: self.local.ptr().cast_mut(),
            bytes: self.local.bytes(),
            pointers: self.pointer_array.raw(),
            recipe: self.recipe.raw(),
        }
    }
}

/// What the calls need of the buffer: its address and size (checked against the layout at
/// open) and the two argument arrays.
#[derive(Clone, Copy, Debug)]
pub(super) struct BufferRef {
    pub base: Raw,
    pub bytes: usize,
    pub pointers: Raw,
    pub recipe: Raw,
}

impl BufferRef {
    /// The buffer view `index` of [`VIEW_NAMES`] as a call argument, FP8 views typed FP8.
    pub(super) fn view(&self, index: usize) -> TensorArg {
        let view = &expected_layout().views[index];
        let dtype = if view.dtype == Dtype::I8 { Dtype::Fp8 } else { view.dtype };
        TensorArg {
            ptr: self.base.wrapping_byte_add(view.offset),
            dtype,
            shape: view.shape.clone(),
            strides: view.strides.clone(),
        }
    }
}

// ---------------------------------------------------------------------------------------
// The two calls
// ---------------------------------------------------------------------------------------

/// The Mega MoE weights of one layer, in the layout `transform_weights_for_mega_moe` gives
/// (gate/up interleaved every 8 rows; scales per 32 columns, MN-major, transposed 4x32 within
/// every 128 rows).
#[derive(Clone, Copy, Debug)]
pub(super) struct LayerWeights {
    pub gate_up: Raw,
    pub gate_up_scales: Raw,
    pub down: Raw,
    pub down_scales: Raw,
}

/// The inputs of one layer: `rows` rows of BF16 hidden states and their route (int32 ids, -1 on
/// a masked row; FP32 weights, not scaled by the routed scaling factor), and the BF16 output:
/// the routed experts' weighted sum (the caller merges the shared expert).
#[derive(Clone, Copy, Debug)]
pub(super) struct LayerIo {
    pub rows: usize,
    pub input: Raw,
    pub ids: Raw,
    pub weights: Raw,
    pub output: Raw,
}

pub(super) fn pre_dispatch_args(buffer: &BufferRef, io: &LayerIo) -> Vec<Arg> {
    vec![
        Arg::Tensor(TensorArg::contiguous(io.input, Dtype::Bf16, &[io.rows, HIDDEN])),
        Arg::Tensor(TensorArg::contiguous(io.ids, Dtype::I32, &[io.rows, TOP_K])),
        Arg::Tensor(TensorArg::contiguous(io.weights, Dtype::F32, &[io.rows, TOP_K])),
        Arg::Tensor(buffer.view(0)),
        Arg::Tensor(buffer.view(1)),
        Arg::Tensor(buffer.view(2)),
        Arg::Tensor(buffer.view(3)),
        Arg::Int(io.rows as i64),
        Arg::Int(SF_GRANULARITY as i64),
        Arg::Str(MMA),
        Arg::None,
        Arg::None,
    ]
}

pub(super) fn mega_args(buffer: &BufferRef, rank: i32, w: &LayerWeights, io: &LayerIo) -> Vec<Arg> {
    let gate_up_rows = 2 * INTERMEDIATE;
    vec![
        Arg::Tensor(TensorArg::contiguous(io.output, Dtype::Bf16, &[io.rows, HIDDEN])),
        Arg::Tensor(TensorArg::contiguous(w.gate_up, Dtype::Fp8, &[LOCAL_EXPERTS, gate_up_rows, HIDDEN])),
        Arg::Tensor(TensorArg::mn_major_scales(w.gate_up_scales, Some(LOCAL_EXPERTS), gate_up_rows, HIDDEN)),
        Arg::Tensor(TensorArg::contiguous(w.down, Dtype::Fp8, &[LOCAL_EXPERTS, HIDDEN, INTERMEDIATE])),
        Arg::Tensor(TensorArg::mn_major_scales(w.down_scales, Some(LOCAL_EXPERTS), HIDDEN, INTERMEDIATE)),
        // No shared expert inside the kernel (weights and scales of its two projections).
        Arg::None,
        Arg::None,
        Arg::None,
        Arg::None,
        Arg::None,
        Arg::Tensor(TensorArg::contiguous(buffer.base, Dtype::I8, &[buffer.bytes])),
        Arg::Array(buffer.pointers),
        Arg::Int(i64::from(rank)),
        Arg::Int(MAX_TOKENS as i64),
        Arg::Int(EXPERTS as i64),
        Arg::Int(TOP_K as i64),
        Arg::Array(buffer.recipe),
        Arg::Str(MMA),
        Arg::Str(ACTIVATION),
        Arg::Float(ACTIVATION_CLAMP),
        Arg::Bool(false),
        Arg::Bool(false),
        Arg::None,
        Arg::None,
        Arg::None,
        Arg::Bool(false),
    ]
}

/// `r10_dense_gemm_on_stream`: runs a callback with `stream` set as the C10 and the TVM
/// current stream.
pub(super) type Scope = unsafe extern "C" fn(
    Scoped,
    Raw,
    abi::SetStream,
    *const Raw,
    i32,
    i64,
    i64,
    i64,
    Raw,
) -> i32;
pub(super) type Scoped = unsafe extern "C" fn(Raw, *const Raw, i32, i64, i64, i64) -> i32;

unsafe extern "C" fn scoped(context: Raw, _: *const Raw, _: i32, _: i64, _: i64, _: i64) -> i32 {
    let body = unsafe { &mut *context.cast::<&mut dyn FnMut() -> i32>() };
    catch_unwind(AssertUnwindSafe(body)).unwrap_or(-1)
}

/// Run `body` with `stream` current for C10 and TVM; `body`'s error, if any, wins.
pub(super) fn with_stream(
    scope: Scope,
    ffi: &Ffi,
    rank: i32,
    stream: &Stream,
    body: impl FnOnce() -> Result<()>,
) -> Result<()> {
    with_stream_raw(scope, ffi.set_stream, rank, stream, body)
}

fn with_stream_raw(
    scope: Scope,
    set_stream: abi::SetStream,
    rank: i32,
    stream: &Stream,
    body: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let mut body = Some(body);
    let mut failure = None;
    let mut run = || -> i32 {
        match body.take().map(|b| b()) {
            Some(Ok(())) => 0,
            Some(Err(e)) => {
                failure = Some(e);
                1
            }
            None => 2,
        }
    };
    let mut dynamic: &mut dyn FnMut() -> i32 = &mut run;
    let unused: [Raw; 5] = [ptr::null_mut(); 5];
    let status = unsafe {
        scope(
            scoped,
            (&mut dynamic as *mut &mut dyn FnMut() -> i32).cast(),
            set_stream,
            unused.as_ptr(),
            rank,
            0,
            0,
            0,
            stream.as_raw(),
        )
    };
    if let Some(e) = failure {
        return Err(e);
    }
    if status != 0 {
        return Err(error(format!("C10/TVM stream scope returned {status}")));
    }
    Ok(())
}

/// Zero-allocation stack-packed `pre_dispatch` + `fp8_fp4_mega_moe` invocation on `stream`
/// (`io.rows` in 1..=`ROWS`), avoiding ~32 heap allocations per layer on the hot step path.
pub(super) fn run_layer(
    scope: Scope,
    ffi: &Ffi,
    buffer: &SymBuffer,
    rank: i32,
    stream: &Stream,
    weights: &LayerWeights,
    io: &LayerIo,
) -> Result<()> {
    if !(1..=ROWS).contains(&io.rows) {
        return Err(error(format!("a Mega MoE call takes 1..={ROWS} rows, not {}", io.rows)));
    }
    let reference = buffer.reference();
    let rows = io.rows as i64;
    let h = HIDDEN as i64;
    let k_top = TOP_K as i64;
    let t_max = MAX_TOKENS as i64;
    let sf_w = SF_WORDS as i64;
    let le = LOCAL_EXPERTS as i64;
    let gu_rows = (2 * INTERMEDIATE) as i64;
    let inter = INTERMEDIATE as i64;
    let gu_sf_w = (HIDDEN / (4 * SF_GRANULARITY)) as i64;
    let dn_sf_w = (INTERMEDIATE / (4 * SF_GRANULARITY)) as i64;

    let mk_tensor = |data: Raw, dtype: Dtype, ndim: i32, shape: *const i64, strides: *const i64| {
        let (code, bits) = dtype.code_bits();
        abi::DlTensor {
            data,
            device_type: abi::KDL_CUDA,
            device_id: rank,
            ndim,
            code,
            bits,
            lanes: 1,
            shape,
            strides,
            byte_offset: 0,
        }
    };
    let dl_any = |t: &abi::DlTensor| Any {
        type_index: abi::DL_TENSOR_PTR,
        padding: 0,
        value: (t as *const abi::DlTensor) as u64,
    };

    // Pre-dispatch static/stack shapes and strides (7 tensors, 12 Any args).
    let s_in = [rows, h];
    let st_in = [h, 1];
    let s_route = [rows, k_top];
    let st_route = [k_top, 1];
    const S_VX: [i64; 2] = [MAX_TOKENS as i64, HIDDEN as i64];
    const ST_VX: [i64; 2] = [HIDDEN as i64, 1];
    const S_VSF: [i64; 2] = [MAX_TOKENS as i64, SF_WORDS as i64];
    const ST_VSF: [i64; 2] = [SF_WORDS as i64, 1];
    const S_VT: [i64; 2] = [MAX_TOKENS as i64, TOP_K as i64];
    const ST_VT: [i64; 2] = [TOP_K as i64, 1];
    let _ = (t_max, sf_w);

    let pre_tensors = [
        mk_tensor(io.input, Dtype::Bf16, 2, s_in.as_ptr(), st_in.as_ptr()),
        mk_tensor(io.ids, Dtype::I32, 2, s_route.as_ptr(), st_route.as_ptr()),
        mk_tensor(io.weights, Dtype::F32, 2, s_route.as_ptr(), st_route.as_ptr()),
        mk_tensor(reference.base.wrapping_byte_add(35_087_744), Dtype::Fp8, 2, S_VX.as_ptr(), ST_VX.as_ptr()),
        mk_tensor(reference.base.wrapping_byte_add(40_985_984), Dtype::I32, 2, S_VSF.as_ptr(), ST_VSF.as_ptr()),
        mk_tensor(reference.base.wrapping_byte_add(41_170_304), Dtype::I64, 2, S_VT.as_ptr(), ST_VT.as_ptr()),
        mk_tensor(reference.base.wrapping_byte_add(41_661_824), Dtype::F32, 2, S_VT.as_ptr(), ST_VT.as_ptr()),
    ];
    let pre_anys = [
        dl_any(&pre_tensors[0]),
        dl_any(&pre_tensors[1]),
        dl_any(&pre_tensors[2]),
        dl_any(&pre_tensors[3]),
        dl_any(&pre_tensors[4]),
        dl_any(&pre_tensors[5]),
        dl_any(&pre_tensors[6]),
        Any { type_index: abi::INT, padding: 0, value: rows as u64 },
        Any { type_index: abi::INT, padding: 0, value: SF_GRANULARITY as u64 },
        Any { type_index: abi::RAW_STR, padding: 0, value: MMA.as_ptr() as u64 },
        Any::none(),
        Any::none(),
    ];

    // Mega MoE shapes and strides (6 tensors, 26 Any args).
    let s_gu = [le, gu_rows, h];
    let st_gu = [gu_rows * h, h, 1];
    let s_gu_sf = [le, gu_rows, gu_sf_w];
    let st_gu_sf = [gu_rows * gu_sf_w, 1, gu_rows];
    let s_dn = [le, h, inter];
    let st_dn = [h * inter, inter, 1];
    let s_dn_sf = [le, h, dn_sf_w];
    let st_dn_sf = [h * dn_sf_w, 1, h];
    let s_buf = [reference.bytes as i64];
    const ST_BUF: [i64; 1] = [1];

    let mega_tensors = [
        mk_tensor(io.output, Dtype::Bf16, 2, s_in.as_ptr(), st_in.as_ptr()),
        mk_tensor(weights.gate_up, Dtype::Fp8, 3, s_gu.as_ptr(), st_gu.as_ptr()),
        mk_tensor(weights.gate_up_scales, Dtype::I32, 3, s_gu_sf.as_ptr(), st_gu_sf.as_ptr()),
        mk_tensor(weights.down, Dtype::Fp8, 3, s_dn.as_ptr(), st_dn.as_ptr()),
        mk_tensor(weights.down_scales, Dtype::I32, 3, s_dn_sf.as_ptr(), st_dn_sf.as_ptr()),
        mk_tensor(reference.base, Dtype::I8, 1, s_buf.as_ptr(), ST_BUF.as_ptr()),
    ];
    let mega_anys = [
        dl_any(&mega_tensors[0]),
        dl_any(&mega_tensors[1]),
        dl_any(&mega_tensors[2]),
        dl_any(&mega_tensors[3]),
        dl_any(&mega_tensors[4]),
        Any::none(),
        Any::none(),
        Any::none(),
        Any::none(),
        Any::none(),
        dl_any(&mega_tensors[5]),
        Any { type_index: abi::ARRAY, padding: 0, value: reference.pointers as u64 },
        Any { type_index: abi::INT, padding: 0, value: rank as i64 as u64 },
        Any { type_index: abi::INT, padding: 0, value: MAX_TOKENS as u64 },
        Any { type_index: abi::INT, padding: 0, value: EXPERTS as u64 },
        Any { type_index: abi::INT, padding: 0, value: TOP_K as u64 },
        Any { type_index: abi::ARRAY, padding: 0, value: reference.recipe as u64 },
        Any { type_index: abi::RAW_STR, padding: 0, value: MMA.as_ptr() as u64 },
        Any { type_index: abi::RAW_STR, padding: 0, value: ACTIVATION.as_ptr() as u64 },
        Any { type_index: abi::FLOAT, padding: 0, value: ACTIVATION_CLAMP.to_bits() },
        Any { type_index: abi::BOOL, padding: 0, value: 0 },
        Any { type_index: abi::BOOL, padding: 0, value: 0 },
        Any::none(),
        Any::none(),
        Any::none(),
        Any { type_index: abi::BOOL, padding: 0, value: 0 },
    ];

    with_stream(scope, ffi, rank, stream, || {
        ffi.safe_call(ffi.pre_dispatch, "mega_moe_pre_dispatch", &pre_anys)?;
        ffi.safe_call(ffi.mega, "fp8_fp4_mega_moe", &mega_anys)?;
        Ok(())
    })
}

// ---------------------------------------------------------------------------------------
// Weight scales
// ---------------------------------------------------------------------------------------

/// Row `row` of a gate/up projection after the 8-row interleave (`[gate 0..7, up 0..7,
/// gate 8..15, ...]`) comes from this row of the `[gate | up]` original.
pub(super) use megamoe::interleaved_source_row;

/// Row `row` of a UTCCP-ordered scale block comes from this row before the 4x32 transpose
/// within every 128 rows.
pub(super) fn utccp_source_row(row: usize) -> usize {
    row / 128 * 128 + (row % 4) * 32 + (row % 128) / 4
}

/// The Mega MoE scales of `groups` projections of `rows` x `columns`, from the bank's packed
/// UE8M0 scales of the same weights.
///
/// Source: one exponent per row and 128-column block, four blocks to an int32 word, memory
/// `[group][columns / 512][rows]`. Result: one exponent per 32 columns (each block's
/// exponent four times, so the scaled values are the same), four to a word, rows interleaved
/// as the gate/up weights are when `interleave`, then transposed 4x32 within every 128 rows;
/// memory `[group][columns / 128][rows]`. This is what DeepGEMM's
/// `transform_weights_for_mega_moe` makes of the same weights with per-32 scales.
pub(super) fn mega_scales(
    release: &[u32],
    groups: usize,
    rows: usize,
    columns: usize,
    interleave: bool,
) -> Result<Vec<u32>> {
    if groups == 0 || rows == 0 || !rows.is_multiple_of(128) || !columns.is_multiple_of(512) || columns == 0 {
        return Err(error("Mega MoE scales need rows in 128s and columns in 512s"));
    }
    let release_words = columns / 512;
    let words = columns / 128;
    if release.len() != groups * release_words * rows {
        return Err(error("bank scale extent differs from the projection geometry"));
    }
    let mut out = vec![0u32; groups * words * rows];
    for g in 0..groups {
        let source = &release[g * release_words * rows..(g + 1) * release_words * rows];
        let target = &mut out[g * words * rows..(g + 1) * words * rows];
        for row in 0..rows {
            let logical = utccp_source_row(row);
            let from = if interleave { interleaved_source_row(logical, rows) } else { logical };
            for word in 0..words {
                let exponent = (source[(word / 4) * rows + from] >> (8 * (word % 4))) & 0xff;
                target[word * rows + row] = exponent * 0x0101_0101;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_char;

    fn fake(address: usize) -> Raw {
        address as Raw
    }

    /// The entries the deepgemm group's generator writes (hy4f-serve tools/megamoe-kernels.json)
    /// are the ones this module requires, with the buffer, tile heights and clamp it was built for.
    #[test]
    fn the_generator_writes_the_entries_this_module_requires() {
        let spec: serde_json::Value =
            serde_json::from_str(include_str!("../../hy4f-serve/tools/megamoe-kernels.json")).unwrap();
        let entries = spec["entries"].as_array().unwrap();
        let names: Vec<&str> = entries.iter().map(|e| e["name"].as_str().unwrap()).collect();
        let want: Vec<&str> = ENTRIES.iter().chain(&PRE_DISPATCH_ENTRIES).copied().collect();
        assert_eq!(names, want);
        for (entry, block_m) in entries.iter().zip(BLOCK_M) {
            let case = &entry["case"];
            assert_eq!(case["block_m"].as_u64(), Some(block_m as u64), "{}", entry["name"]);
            assert_eq!(case["num_max_tokens_per_rank"].as_u64(), Some(MAX_TOKENS as u64));
            assert_eq!(case["num_shared_experts"].as_u64(), Some(0));
            assert_eq!(case["activation_clamp"].as_f64(), Some(ACTIVATION_CLAMP));
        }
        let shape = &spec["shape"];
        assert_eq!(shape["num_ranks"].as_u64(), Some(RANKS as u64));
        assert_eq!(shape["num_experts"].as_u64(), Some(EXPERTS as u64));
        assert_eq!(shape["mma"].as_str(), MMA.to_str().ok());
    }

    #[test]
    fn abi_sizes_match_the_c_headers() {
        assert_eq!(std::mem::size_of::<Any>(), 16);
        assert_eq!(std::mem::size_of::<abi::DlTensor>(), 48);
        assert_eq!(std::mem::size_of::<abi::SeqCell>(), 32);
        assert_eq!(std::mem::size_of::<abi::ByteArray>(), 16);
    }

    #[test]
    fn expected_layout_is_contiguous_where_the_record_says() {
        let t = MAX_TOKENS;
        assert_eq!(t, ROWS.div_ceil(1920) * 1920);
        let l = expected_layout();
        let [x, x_sf, idx, w] = &l.views;
        assert!(x.offset > 0 && x_sf.offset > x.offset && idx.offset > x_sf.offset && w.offset > idx.offset);
        assert!(w.offset < l.bytes);
        assert_eq!(l.bytes, 1_427_133_824);
    }

    #[test]
    fn layout_check_names_each_difference() {
        let expected = expected_layout();
        assert!(check_layout(&expected_layout(), &expected).is_ok());
        let mut live = expected_layout();
        live.bytes += 1;
        live.views[1].strides = vec![1, 3840];
        let message = check_layout(&live, &expected).unwrap_err().to_string();
        assert!(message.contains("bytes 1427133825"), "{message}");
        assert!(message.contains("x_sf"), "{message}");
        assert!(!message.contains("topk_idx"), "{message}");
    }

    #[test]
    fn views_read_back_from_dl_tensors() {
        let shape = [3840i64, SF_WORDS as i64];
        let strides = [SF_WORDS as i64, 1];
        let tensor = abi::DlTensor {
            data: fake(0x1000_0000 + 40_980_000),
            device_type: 2,
            device_id: 3,
            ndim: 2,
            code: 0,
            bits: 32,
            lanes: 1,
            shape: shape.as_ptr(),
            strides: strides.as_ptr(),
            byte_offset: 5_984,
        };
        let view = view_of(0x1000_0000, &tensor).unwrap();
        assert_eq!(view, expected_layout().views[1]);
        let compact = abi::DlTensor { strides: ptr::null(), byte_offset: 0, data: fake(0x1000_0000), ..tensor };
        assert_eq!(view_of(0x1000_0000, &compact).unwrap().strides, vec![SF_WORDS as i64, 1]);
        let fp8 = abi::DlTensor { code: 10, bits: 8, ..tensor };
        assert!(view_of(0x1000_0000, &fp8).is_err());
        assert!(view_of(0x2000_0000, &tensor).is_err());
    }

    const BASE: usize = 0x7f00_0000_0000;

    fn buffer() -> BufferRef {
        BufferRef { base: fake(BASE), bytes: BUFFER_BYTES, pointers: fake(0x5000), recipe: fake(0x6000) }
    }

    fn weights() -> LayerWeights {
        LayerWeights { gate_up: fake(0x10), gate_up_scales: fake(0x20), down: fake(0x30), down_scales: fake(0x40) }
    }

    fn io() -> LayerIo {
        LayerIo { rows: 2240, input: fake(0x90), ids: fake(0xa0), weights: fake(0xb0), output: fake(0xc0) }
    }

    /// (address, dtype, shape, strides) of a tensor argument; panics on any other kind.
    fn tensor(a: &Arg) -> (usize, Dtype, Vec<i64>, Vec<i64>) {
        match a {
            Arg::Tensor(t) => (t.ptr as usize, t.dtype, t.shape.clone(), t.strides.clone()),
            other => panic!("not a tensor: {other:?}"),
        }
    }

    /// `dg_mega_moe_pre_dispatch(x, topk_idx, topk_weights, buf_x, buf_x_sf, buf_topk_idx,
    /// buf_topk_weights, num_tokens, group_size, mma_type, buf_x_scales, expert_scales)`, with
    /// the dtypes its host checks assert and the buffer views DeepGEMM reported on B200.
    #[test]
    fn pre_dispatch_arguments_take_the_call_rows_and_the_buffer_views() {
        let a = pre_dispatch_args(&buffer(), &io());
        assert_eq!(a.len(), 12);
        assert_eq!(tensor(&a[0]), (0x90, Dtype::Bf16, vec![2240, HIDDEN as i64], vec![HIDDEN as i64, 1]));
        assert_eq!(tensor(&a[1]), (0xa0, Dtype::I32, vec![2240, TOP_K as i64], vec![TOP_K as i64, 1]));
        assert_eq!(tensor(&a[2]), (0xb0, Dtype::F32, vec![2240, TOP_K as i64], vec![TOP_K as i64, 1]));
        assert!(matches!(a[7], Arg::Int(2240)));
        assert!(matches!(a[8], Arg::Int(32)));
        assert!(matches!(a[9], Arg::Str(s) if s.to_bytes() == b"fp8xfp8"));
        assert!(matches!(a[10], Arg::None) && matches!(a[11], Arg::None));
    }

    #[test]
    fn mega_arguments_leave_the_shared_expert_out_and_clamp_the_activation() {
        let a = mega_args(&buffer(), 6, &weights(), &io());
        assert_eq!(a.len(), 26);
        assert_eq!(tensor(&a[0]), (0xc0, Dtype::Bf16, vec![2240, HIDDEN as i64], vec![HIDDEN as i64, 1]));
        let le = LOCAL_EXPERTS as i64;
        let h = HIDDEN as i64;
        let i2 = (2 * INTERMEDIATE) as i64;
        let inter = INTERMEDIATE as i64;
        assert_eq!(tensor(&a[1]), (0x10, Dtype::Fp8, vec![le, i2, h], vec![i2 * h, h, 1]));
        assert_eq!(tensor(&a[3]), (0x30, Dtype::Fp8, vec![le, h, inter], vec![h * inter, inter, 1]));
        assert!(a[5..10].iter().all(|x| matches!(x, Arg::None)));
        assert_eq!(tensor(&a[10]), (BASE, Dtype::I8, vec![BUFFER_BYTES as i64], vec![1]));
        assert!(matches!(a[11], Arg::Array(p) if p as usize == 0x5000));
        let ints: Vec<i64> = a[12..16].iter().map(|x| match x { Arg::Int(v) => *v, _ => -1 }).collect();
        assert_eq!(ints, [6, 3840, EXPERTS as i64, TOP_K as i64]);
        assert!(matches!(a[16], Arg::Array(p) if p as usize == 0x6000));
        assert!(matches!(a[17], Arg::Str(s) if s.to_bytes() == b"fp8xfp8"));
        assert!(matches!(a[18], Arg::Str(s) if s.to_bytes() == b"swiglu"));
        assert!(matches!(a[19], Arg::Float(v) if v == 10.0));
        assert!(matches!(a[20], Arg::Bool(false)) && matches!(a[21], Arg::Bool(false)));
        assert!(a[22..25].iter().all(|x| matches!(x, Arg::None)));
        assert!(matches!(a[25], Arg::Bool(false)));
    }

    /// DeepGEMM ec226bcf's `get_block_config_for_mega_moe` BLOCK_M for this model (8 ranks,
    /// 256 experts, top-8), ported for the tests only: the engine asks DeepGEMM itself.
    fn deepgemm_block_m(rows: usize) -> i64 {
        let expected = rows as f32 * 8.0 * 8.0 / 256.0;
        let covered = expected + expected.sqrt();
        let mut block_m = if expected <= 10.0 { 16 } else { 32 };
        if expected > 24.0 {
            let mut blocks = (covered / 240.0).ceil() as i64;
            if blocks == 1 && covered > 192.0 && 256 / 8 < 14 {
                blocks = 2;
            }
            for candidate in [64, 128, 192, 240] {
                block_m = candidate;
                if (blocks * candidate) as f32 >= covered {
                    break;
                }
            }
        }
        block_m
    }

    #[test]
    fn every_row_count_runs_with_a_cached_block_m() {
        // First seen in increasing rows, which is also the cached kernels' order.
        assert_eq!(block_plan(|rows| Ok(deepgemm_block_m(rows))).unwrap(), BLOCK_M);
        // The boundaries of DeepGEMM's choice (not monotonic past 900 rows), and the rows the
        // kernels were generated at.
        for (rows, expected) in [
            (1, 16), (40, 16), (41, 32), (96, 32), (97, 64), (128, 64), (225, 64), (226, 128),
            (468, 128), (469, 192), (714, 192), (715, 240), (900, 240), (901, 128), (961, 128),
            (962, 192), (1_459, 192), (1_460, 240), (1_834, 240), (1_835, 192), (2_209, 192),
            (2_210, 240), (2_774, 240), (2_775, 192), (2_963, 192), (2_964, 240), (3_840, 240),
            (8, 16), (64, 32), (300, 128), (600, 192), (2_032, 192), (2_240, 240), (2_432, 240),
        ] {
            assert_eq!(deepgemm_block_m(rows), expected, "{rows} rows");
        }
    }

    #[test]
    fn block_plans_refuse_a_block_m_without_a_cached_kernel() {
        let message = block_plan(|rows| Ok(if rows == 3_000 { 96 } else { deepgemm_block_m(rows) }))
            .unwrap_err()
            .to_string();
        assert!(message.contains("BLOCK_M 96 for 3000 rows"), "{message}");
        assert!(block_plan(|rows| if rows == 7 { Err(error("ffi")) } else { Ok(deepgemm_block_m(rows)) }).is_err());
    }

    #[test]
    fn mega_needs_every_kernel_in_the_cache() {
        let root = std::env::temp_dir().join(format!("hy4f-mega-entries-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let commit = |name: &str| {
            let entry = root.join("cache").join(name);
            std::fs::create_dir_all(&entry).unwrap();
            std::fs::write(entry.join(".committed"), b"").unwrap();
            std::fs::write(entry.join("kernel.cubin"), b"cubin").unwrap();
        };
        for name in ENTRIES {
            commit(name);
        }
        let message = check_entries(Some(&root)).unwrap_err().to_string();
        assert!(PRE_DISPATCH_ENTRIES.iter().all(|name| message.contains(name)), "{message}");
        assert!(!message.contains(ENTRIES[0]), "{message}");
        for name in PRE_DISPATCH_ENTRIES {
            commit(name);
        }
        assert!(check_entries(Some(&root)).is_ok());
        // An entry without its commit marker counts as missing.
        std::fs::remove_file(root.join("cache").join(ENTRIES[3]).join(".committed")).unwrap();
        let message = check_entries(Some(&root)).unwrap_err().to_string();
        assert!(message.contains(ENTRIES[3]) && !message.contains(ENTRIES[2]), "{message}");
        assert!(check_entries(None).unwrap_err().to_string().contains("DG_JIT_CACHE_DIR"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn packing_preserves_order_types_and_pointers() {
        let args = vec![
            Arg::Tensor(TensorArg::contiguous(fake(0x4000), Dtype::Fp8, &[3840, 6144])),
            Arg::None,
            Arg::Int(-1),
            Arg::Bool(true),
            Arg::Str(MMA),
            Arg::Array(fake(0x7000)),
            Arg::Tensor(TensorArg::mn_major_scales(fake(0x8000), None, 6144, 2048)),
            Arg::Float(10.0),
        ];
        let packed = pack(5, &args);
        let types: Vec<i32> = packed.anys.iter().map(|a| a.type_index).collect();
        assert_eq!(types, [7, 0, 1, 2, 8, 71, 7, 3]);
        assert_eq!(packed.anys[2].value as i64, -1);
        assert_eq!(packed.anys[3].value, 1);
        assert_eq!(packed.anys[5].value, 0x7000);
        assert_eq!(f64::from_bits(packed.anys[7].value), 10.0);
        let s = unsafe { CStr::from_ptr(packed.anys[4].value as *const c_char) };
        assert_eq!(s.to_bytes(), b"fp8xfp8");
        let first = unsafe { &*(packed.anys[0].value as *const abi::DlTensor) };
        assert_eq!(
            (first.data as usize, first.device_type, first.device_id, first.ndim, first.code, first.bits, first.lanes),
            (0x4000, 2, 5, 2, 10, 8, 1)
        );
        assert_eq!(unsafe { std::slice::from_raw_parts(first.shape, 2) }, [3840, 6144]);
        assert_eq!(unsafe { std::slice::from_raw_parts(first.strides, 2) }, [6144, 1]);
        let last = unsafe { &*(packed.anys[6].value as *const abi::DlTensor) };
        assert_eq!(unsafe { std::slice::from_raw_parts(last.strides, 2) }, [1, 6144]);
        assert_eq!((last.code, last.bits), (0, 32));
    }

    /// A fake `ffi.Array` object (header + `TVMFFISeqCell`) read through `elements`.
    #[test]
    fn array_elements_are_read_after_the_object_header() {
        let items = [
            Any { type_index: abi::INT, padding: 0, value: 851_371_904 },
            Any { type_index: abi::FUNCTION, padding: 0, value: 0x1234 },
        ];
        let mut object = [0u8; abi::OBJECT_HEADER + std::mem::size_of::<abi::SeqCell>()];
        let cell = abi::SeqCell { data: items.as_ptr(), size: 2, capacity: 2, deleter: ptr::null_mut() };
        unsafe { ptr::write_unaligned(object.as_mut_ptr().add(abi::OBJECT_HEADER).cast(), cell) };
        let read = unsafe { elements(object.as_mut_ptr().cast()) };
        assert_eq!(read, items);
    }

    /// The scope trampoline returns the body's error and turns a panic into a failure code.
    #[test]
    fn scope_reports_the_body_outcome() {
        unsafe extern "C" fn fake_scope(
            callback: Scoped,
            context: Raw,
            _: abi::SetStream,
            pointers: *const Raw,
            _: i32,
            _: i64,
            _: i64,
            _: i64,
            stream: Raw,
        ) -> i32 {
            if pointers.is_null() || stream.is_null() {
                return -1001;
            }
            unsafe { callback(context, pointers, 0, 0, 0, 0) }
        }
        unsafe extern "C" fn set_stream(_: i32, _: i32, _: Raw, _: *mut Raw) -> i32 {
            0
        }
        let stream = Stream::from_raw(fake(0x99));
        let mut ran = false;
        let ok = with_stream_raw(fake_scope, set_stream, 0, &stream, || {
            ran = true;
            Ok(())
        });
        assert!(ok.is_ok() && ran);
        let failed = with_stream_raw(fake_scope, set_stream, 0, &stream, || Err(error("inner")));
        assert!(failed.unwrap_err().to_string().contains("inner"));
        let panicked = with_stream_raw(fake_scope, set_stream, 0, &stream, || panic!("boom"));
        assert!(panicked.unwrap_err().to_string().contains("returned -1"));
    }

    fn splitmix(seed: u64, count: usize) -> Vec<u64> {
        let mut x = seed;
        (0..count)
            .map(|_| {
                x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = x;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            })
            .collect()
    }

    /// Bank scales as weight_pack.cc packs them: exponents 100..139 per (row, 128 columns).
    fn release_words(seed: u64, groups: usize, rows: usize, columns: usize) -> Vec<u32> {
        let blocks = columns / 128;
        let raw = splitmix(seed, groups * rows * blocks);
        let mut words = vec![0u32; groups * (blocks / 4) * rows];
        for g in 0..groups {
            for row in 0..rows {
                for b in 0..blocks {
                    let e = 100 + (raw[(g * rows + row) * blocks + b] % 40) as u32;
                    words[(g * (blocks / 4) + b / 4) * rows + row] |= e << (8 * (b % 4));
                }
            }
        }
        words
    }

    fn fnv_words(words: &[u32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in words.iter().flat_map(|w| w.to_le_bytes()) {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// (name, seed, groups, rows, columns, interleave, input digest, output digest, output
    /// words at 0, 1, 2, 3, 127, 128, rows - 1, rows, last), from a numpy port of DeepGEMM's
    /// `_interleave_weights` / `_transpose_sf_for_utccp` applied to per-32 scales.
    type ScaleCase = (&'static str, u64, usize, usize, usize, bool, u64, u64, [u32; 9]);
    const SCALE_REFERENCE: [ScaleCase; 3] = [
        ("gate_up", 11, 2, 4096, 6144, true, 0xa25b357ce8caeae0, 0x87a178ffb4e0d1a9,
         [0x71717171, 0x8a8a8a8a, 0x66666666, 0x7e7e7e7e, 0x6f6f6f6f, 0x80808080, 0x72727272, 0x7d7d7d7d, 0x89898989]),
        ("down", 12, 2, 6144, 2048, false, 0x6eb6840f5d16a69c, 0x85da60e4746466a1,
         [0x67676767, 0x74747474, 0x84848484, 0x6b6b6b6b, 0x6a6a6a6a, 0x76767676, 0x6c6c6c6c, 0x6b6b6b6b, 0x80808080]),
        ("small", 14, 1, 256, 1024, true, 0x6564d59873ec7307, 0x675a3f955c2b5305,
         [0x8a8a8a8a, 0x7e7e7e7e, 0x6d6d6d6d, 0x70707070, 0x8b8b8b8b, 0x6c6c6c6c, 0x76767676, 0x86868686, 0x66666666]),
    ];

    #[test]
    fn mega_scales_match_the_reference_transform() {
        for (name, seed, groups, rows, columns, interleave, input, output, samples) in SCALE_REFERENCE {
            let release = release_words(seed, groups, rows, columns);
            assert_eq!(fnv_words(&release), input, "{name} input");
            let mega = mega_scales(&release, groups, rows, columns, interleave).unwrap();
            assert_eq!(mega.len(), groups * columns / 128 * rows);
            let at = [0, 1, 2, 3, 127, 128, rows - 1, rows, mega.len() - 1];
            assert_eq!(at.map(|i| mega[i]), samples, "{name} samples");
            assert_eq!(fnv_words(&mega), output, "{name} output");
        }
    }

    #[test]
    fn the_scale_row_maps_are_permutations() {
        let rows = 4096;
        let mut seen = (vec![false; rows], vec![false; rows]);
        for row in 0..rows {
            let (a, b) = (interleaved_source_row(row, rows), utccp_source_row(row));
            assert!(!seen.0[a] && !seen.1[b]);
            assert_eq!(b / 128, row / 128);
            seen.0[a] = true;
            seen.1[b] = true;
        }
        assert_eq!((interleaved_source_row(8, rows), interleaved_source_row(16, rows)), (rows / 2, 8));
        assert_eq!((utccp_source_row(1), utccp_source_row(4)), (32, 1));
        let release = release_words(21, 2, rows, 6144);
        assert!(mega_scales(&release, 2, rows + 1, 6144, true).is_err());
        assert!(mega_scales(&release[1..], 2, rows, 6144, true).is_err());
    }
}
