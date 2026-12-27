//! Mega MoE on the verify path (and, behind `GLM53F_MEGA_MOE_EXTEND`, on the extend path):
//! DeepGEMM's sm100 `fp8_fp4_mega_moe`, which dispatches, runs the routed and shared experts
//! and combines in one kernel over a symmetric buffer the eight rank processes map into each
//! other.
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
//! current stream around a callback, so the launches land on the rank stream and record into
//! a verify graph.

use super::{error, Raw, Session, HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, TOP_K};
use crate::forward_device::fence_kernel_writes;
use crate::r4_qualified_library::Module;
use crate::Result;
use glm53f_kernels::glm53f::megamoe::{self, IpcHandle, PeerMapping, IPC_HANDLE_BYTES, SF_WORDS};
use glm53f_kernels::host::{DeviceBuf, Event, Stream};
use std::ffi::{c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::{self, NonNull};

pub(super) const RANKS: usize = 8;
pub(super) const EXPERTS: usize = crate::flash_contract::ROUTED_EXPERTS;
/// Rows of every verify Mega MoE call: verify passes are padded to this many rows (route id
/// -1 and weight 0 beyond the live rows), the row count the cached kernels were built for.
pub(super) const ROWS: usize = 128;
/// BLOCK_M DeepGEMM picks for `ROWS` rows (with either buffer; the cached kernels' config).
pub(super) const BLOCK_M: usize = 64;
/// Most rows of one extend Mega MoE call: a step's rows on one rank.
pub(super) const EXTEND_ROWS: usize = crate::serving_batch::MAX_STEP_ROWS;
/// Every BLOCK_M DeepGEMM picks for 1..=`EXTEND_ROWS` rows with the extend buffer: the
/// extend kernels in the deepgemm group (exact and fast SwiGLU each), in this order.
pub(super) const EXTEND_BLOCK_M: [usize; 6] = [16, 32, 64, 128, 192, 240];
/// The cache entries of the extend kernels, by `EXTEND_BLOCK_M` index: (exact, fast) SwiGLU.
pub(super) const EXTEND_ENTRIES: [(&str, &str); 6] = [
    ("sm100_fp8_fp4_mega_moe.2f0ec85701ee3ced5ab27b07a89530c1", "sm100_fp8_fp4_mega_moe.5dcd235c3343b94e777334e6e39c79c5"),
    ("sm100_fp8_fp4_mega_moe.f33dca46711ebd7da49f369350ed9a6c", "sm100_fp8_fp4_mega_moe.02600c81be9550b3e30fbdb52e9bab34"),
    ("sm100_fp8_fp4_mega_moe.cdc30a0e0e5335cb178ea24cc69dc1f6", "sm100_fp8_fp4_mega_moe.57dc9ff397c2f3fa27f2b7244c6be914"),
    ("sm100_fp8_fp4_mega_moe.0a7fed51fc0bf3cf0256b0dadcc39044", "sm100_fp8_fp4_mega_moe.f9040b04020c1cc91d9edfe05585ba71"),
    ("sm100_fp8_fp4_mega_moe.4e7fb52da6f741c801ecfae3bcc9b541", "sm100_fp8_fp4_mega_moe.98e2f21acf631c9a9c30806cbd89b96e"),
    ("sm100_fp8_fp4_mega_moe.0bb4bd353e0302c41851db030680a23b", "sm100_fp8_fp4_mega_moe.be598b707467472960babcfaeef5bcc4"),
];

/// The symmetric buffer's size: verify calls only, or verify and extend calls (the extend
/// kernels were built for the larger buffer, and so were its verify-row kernels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Capacity {
    /// 1,920 tokens per rank: `ROWS` aligned to DeepGEMM's token alignment.
    Verify,
    /// 5,760 tokens per rank: `EXTEND_ROWS` aligned to DeepGEMM's token alignment.
    Extend,
}

impl Capacity {
    /// Most rows of one call.
    pub(super) const fn rows(self) -> usize {
        match self {
            Self::Verify => ROWS,
            Self::Extend => EXTEND_ROWS,
        }
    }

    /// `num_max_tokens_per_rank` of the buffer.
    pub(super) const fn max_tokens(self) -> usize {
        match self {
            Self::Verify => 1920,
            Self::Extend => 5760,
        }
    }
}

/// Refuses extend calls whose kernels DeepGEMM's cache (`cache`, the `DG_JIT_CACHE_DIR` the
/// launcher sets) lacks: every extend kernel of the SwiGLU mode in use must be a committed
/// entry with its cubin there, or DeepGEMM would compile the missing one with nvcc mid-step.
pub(super) fn check_extend_entries(cache: Option<&std::path::Path>, fast_math: bool) -> Result<()> {
    let cache = cache.ok_or_else(|| error("GLM53F_MEGA_MOE_EXTEND needs DG_JIT_CACHE_DIR (the deepgemm kernel group)"))?;
    let missing: Vec<&str> = EXTEND_ENTRIES
        .iter()
        .map(|&(exact, fast)| if fast_math { fast } else { exact })
        .filter(|name| {
            let entry = cache.join("cache").join(name);
            !(entry.join(".committed").is_file() && entry.join("kernel.cubin").is_file())
        })
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(error(format!(
            "GLM53F_MEGA_MOE_EXTEND: the deepgemm kernel group at {} lacks the extend kernels {} (an install \
             predating them; GLM53F_MEGA_MOE_EXTEND=0 turns it off)",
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

    pub fn block_m(&self, max_tokens: usize, rows: usize) -> Result<i64> {
        let args = [RANKS, EXPERTS, max_tokens, rows, TOP_K]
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

/// The views the engine uses, in slice-function order: x, x_sf, topk_idx, topk_weights,
/// shared_l1_acts, shared_l1_acts_sf, shared_l2_acts.
pub(super) const VIEW_NAMES: [&str; 7] =
    ["x", "x_sf", "topk_idx", "topk_weights", "shared_l1_acts", "shared_l1_acts_sf", "shared_l2_acts"];

/// The layout of the buffer with this model's shape on a 148-SM B200: the layout the cached
/// kernels were built for, recorded by the Mega MoE microbenchmark on B200 (1,920 tokens:
/// num_ring_tokens 48,000, num_sf_ring_tokens 768,000; 5,760 tokens: 130,560 and 2,088,960).
/// DeepGEMM computes the live layout at startup; a different one (another SM count,
/// `DG_USE_FP8_COMBINE`) is refused.
pub(super) struct Layout {
    pub bytes: usize,
    pub views: [View; 7],
}

pub(super) fn expected_layout(capacity: Capacity) -> Layout {
    let sf_rows = megamoe::shared_sf_capacity(capacity.max_tokens()) as i64;
    let t = capacity.max_tokens() as i64;
    let view = |offset, dtype, shape: [i64; 2], strides: [i64; 2]| View {
        offset,
        dtype,
        shape: shape.to_vec(),
        strides: strides.to_vec(),
    };
    // (bytes, offsets of x, x_sf, topk_idx, topk_weights, shared_l1_acts_sf, shared_l2_acts);
    // shared_l1_acts aliases x. topk_weights follows topk_idx directly (its offset plus
    // t x 8 x 8), which the microbenchmark did not record.
    let (bytes, [x, x_sf, idx, weights, shared_sf, shared_l2]) = match capacity {
        Capacity::Verify => (220_052_864, [24_942_464, 32_806_784, 33_052_544, 33_175_424, 33_236_864, 37_169_024]),
        Capacity::Extend => {
            (546_806_144, [32_315_264, 55_908_224, 56_645_504, 57_014_144, 57_198_464, 68_994_944])
        }
    };
    Layout {
        bytes,
        views: [
            view(x, Dtype::I8, [t, HIDDEN as i64], [HIDDEN as i64, 1]),
            view(x_sf, Dtype::I32, [t, SF_WORDS as i64], [SF_WORDS as i64, 1]),
            view(idx, Dtype::I64, [t, TOP_K as i64], [TOP_K as i64, 1]),
            view(weights, Dtype::F32, [t, TOP_K as i64], [TOP_K as i64, 1]),
            view(x, Dtype::I8, [t, HIDDEN as i64], [HIDDEN as i64, 1]),
            view(shared_sf, Dtype::I32, [sf_rows, SF_WORDS as i64], [1, sf_rows]),
            view(shared_l2, Dtype::I8, [t, INTERMEDIATE as i64], [INTERMEDIATE as i64, 1]),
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
    pub capacity: Capacity,
    pub tables: RowTables,
    pub recipe: ArrayHandle,
}

/// Which BLOCK_M each call of a buffer runs with, from DeepGEMM's own choice for its row count:
/// `block_m` the distinct values (each one of the cached kernels' configs), `by_rows[rows]` the
/// index of the value for `rows` rows (255 where no call has that many rows).
#[derive(Debug, PartialEq, Eq)]
pub(super) struct BlockPlan {
    pub block_m: Vec<usize>,
    pub by_rows: Vec<u8>,
}

/// The calls of a buffer: verify calls have exactly `ROWS` rows (BLOCK_M `BLOCK_M`); extend
/// calls 1..=`EXTEND_ROWS` rows, each with a BLOCK_M of `EXTEND_BLOCK_M`. `block_m_of(rows)` is
/// DeepGEMM's `get_block_m_for_mega_moe` for the buffer.
pub(super) fn block_plan(capacity: Capacity, mut block_m_of: impl FnMut(usize) -> Result<i64>) -> Result<BlockPlan> {
    let verify = block_m_of(ROWS)?;
    if verify != BLOCK_M as i64 {
        return Err(error(format!("DeepGEMM picks BLOCK_M {verify} for {ROWS} rows, not {BLOCK_M}")));
    }
    let mut plan = BlockPlan { block_m: Vec::new(), by_rows: vec![u8::MAX; capacity.rows() + 1] };
    let rows: Vec<usize> = match capacity {
        Capacity::Verify => vec![ROWS],
        Capacity::Extend => (1..=EXTEND_ROWS).collect(),
    };
    for n in rows {
        let block_m = if n == ROWS { verify } else { block_m_of(n)? };
        let cached = match capacity {
            Capacity::Verify => block_m == BLOCK_M as i64,
            Capacity::Extend => EXTEND_BLOCK_M.iter().any(|&b| b as i64 == block_m),
        };
        if !cached {
            return Err(error(format!("DeepGEMM picks BLOCK_M {block_m} for {n} rows, which no cached kernel has")));
        }
        let block_m = block_m as usize;
        let index = match plan.block_m.iter().position(|&b| b == block_m) {
            Some(index) => index,
            None => {
                plan.block_m.push(block_m);
                plan.block_m.len() - 1
            }
        };
        plan.by_rows[n] = index as u8;
    }
    Ok(plan)
}

/// The shared-expert scale row tables of a buffer's calls ([`megamoe::shared_sf_rows`] for the
/// buffer's most rows, one per BLOCK_M of its [`BlockPlan`]; a call reads the first rows).
pub(super) struct RowTables {
    plan: BlockPlan,
    tables: Vec<DeviceBuf>,
}

impl RowTables {
    fn alloc(capacity: Capacity, plan: BlockPlan) -> Result<Self> {
        let sf_rows = megamoe::shared_sf_capacity(capacity.max_tokens());
        let mut tables = Vec::with_capacity(plan.block_m.len());
        for &block_m in &plan.block_m {
            let rows = megamoe::shared_sf_rows(capacity.rows(), block_m).map_err(error)?;
            if rows.iter().any(|&r| r as usize >= sf_rows) {
                return Err(error(format!("BLOCK_M {block_m} pages scales past the region's {sf_rows} rows")));
            }
            let mut table = DeviceBuf::alloc(rows.len() * 4).map_err(error)?;
            table.write(0, &rows.iter().flat_map(|r| r.to_le_bytes()).collect::<Vec<u8>>()).map_err(error)?;
            tables.push(table);
        }
        Ok(Self { plan, tables })
    }

    /// The row table and BLOCK_M of a call of `rows` rows.
    pub(super) fn get(&self, rows: usize) -> Result<(&DeviceBuf, usize)> {
        match self.plan.by_rows.get(rows).copied().filter(|&i| i != u8::MAX) {
            Some(i) => Ok((&self.tables[usize::from(i)], self.plan.block_m[usize::from(i)])),
            None => Err(error(format!("no Mega MoE call of this buffer has {rows} rows"))),
        }
    }

    /// The distinct BLOCK_M values, in table order.
    pub(super) fn block_m(&self) -> &[usize] {
        &self.plan.block_m
    }
}

impl SymBuffer {
    /// Allocate, exchange and map the buffer of every rank, zero it behind a barrier and
    /// check its layout. Every rank calls this at the same point of its startup, on the
    /// session's communicator, before the communicator carries any other traffic.
    pub(super) fn open(ffi: &Ffi, session: &Session, rank: i32, stream: &Stream, capacity: Capacity) -> Result<Self> {
        if !(0..RANKS as i32).contains(&rank) || session.comm == 0 {
            return Err(error("Mega MoE needs one of eight ranks with an open NCCL session"));
        }
        if std::env::var_os("DG_USE_FP8_COMBINE").is_some_and(|v| v != "0") {
            return Err(error("Mega MoE was built for BF16 combine; DG_USE_FP8_COMBINE must be unset"));
        }
        let alignment = ffi.token_alignment()?;
        let max_tokens = capacity.max_tokens();
        let rows = capacity.rows() as u64;
        if alignment <= 0 || max_tokens as u64 != rows.div_ceil(alignment as u64) * alignment as u64 {
            return Err(error(format!("DeepGEMM token alignment {alignment} does not give {max_tokens} tokens")));
        }
        let plan = block_plan(capacity, |rows| ffi.block_m(max_tokens, rows))?;
        let expected = expected_layout(capacity);
        let size_args = [
            Arg::Int(RANKS as i64),
            Arg::Int(EXPERTS as i64),
            Arg::Int(max_tokens as i64),
            Arg::Int(TOP_K as i64),
            Arg::Int(HIDDEN as i64),
            Arg::Int(INTERMEDIATE as i64),
            Arg::Str(MMA),
            Arg::Str(ACTIVATION),
            Arg::Int(1),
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
            capacity,
            tables: RowTables::alloc(capacity, plan)?,
            recipe: ffi.int_array(&[1, 1, SF_GRANULARITY as i64])?,
        })
    }

    /// Run DeepGEMM's slice function over `buffer` and read back the views the engine uses.
    fn slice(ffi: &Ffi, function: Raw, rank: i32, buffer: &DeviceBuf) -> Result<[View; 7]> {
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
        Ok(out.try_into().expect("seven views"))
    }

    pub(super) fn reference(&self) -> BufferRef {
        BufferRef {
            base: self.local.ptr().cast_mut(),
            bytes: self.local.bytes(),
            capacity: self.capacity,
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
    pub capacity: Capacity,
    pub pointers: Raw,
    pub recipe: Raw,
}

impl BufferRef {
    /// The buffer view `index` of [`VIEW_NAMES`] as a call argument, FP8 views typed FP8.
    pub(super) fn view(&self, index: usize) -> TensorArg {
        let view = &expected_layout(self.capacity).views[index];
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
    pub shared_gate_up: Raw,
    pub shared_gate_up_scales: Raw,
    pub shared_down: Raw,
    pub shared_down_scales: Raw,
}

/// The inputs of one layer: `rows` rows of BF16 hidden states (`ROWS` on a verify pass) and
/// the padded route (int32 ids, -1 beyond the live rows; FP32 weights already scaled by the
/// routed scaling factor), and the BF16 output (the routed experts plus the shared expert).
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

pub(super) fn mega_args(buffer: &BufferRef, rank: i32, w: &LayerWeights, io: &LayerIo, fast_math: bool) -> Vec<Arg> {
    let gate_up_rows = 2 * INTERMEDIATE;
    vec![
        Arg::Tensor(TensorArg::contiguous(io.output, Dtype::Bf16, &[io.rows, HIDDEN])),
        Arg::Tensor(TensorArg::contiguous(w.gate_up, Dtype::Fp8, &[LOCAL_EXPERTS, gate_up_rows, HIDDEN])),
        Arg::Tensor(TensorArg::mn_major_scales(w.gate_up_scales, Some(LOCAL_EXPERTS), gate_up_rows, HIDDEN)),
        Arg::Tensor(TensorArg::contiguous(w.down, Dtype::Fp8, &[LOCAL_EXPERTS, HIDDEN, INTERMEDIATE])),
        Arg::Tensor(TensorArg::mn_major_scales(w.down_scales, Some(LOCAL_EXPERTS), HIDDEN, INTERMEDIATE)),
        Arg::Tensor(TensorArg::contiguous(w.shared_gate_up, Dtype::Fp8, &[gate_up_rows, HIDDEN])),
        Arg::Tensor(TensorArg::mn_major_scales(w.shared_gate_up_scales, None, gate_up_rows, HIDDEN)),
        Arg::Tensor(TensorArg::contiguous(w.shared_down, Dtype::Fp8, &[HIDDEN, INTERMEDIATE])),
        Arg::Tensor(TensorArg::mn_major_scales(w.shared_down_scales, None, HIDDEN, INTERMEDIATE)),
        Arg::None,
        Arg::Tensor(TensorArg::contiguous(buffer.base, Dtype::I8, &[buffer.bytes])),
        Arg::Array(buffer.pointers),
        Arg::Int(i64::from(rank)),
        Arg::Int(buffer.capacity.max_tokens() as i64),
        Arg::Int(EXPERTS as i64),
        Arg::Int(TOP_K as i64),
        Arg::Array(buffer.recipe),
        Arg::Str(MMA),
        Arg::Str(ACTIVATION),
        Arg::Float(f64::from(crate::flash_contract::SWIGLU_LIMIT)),
        Arg::Bool(fast_math),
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
    catch_unwind(AssertUnwindSafe(|| body())).unwrap_or(-1)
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

/// Shared-expert scale copies per Mega MoE call under the debug switches: one normally; none
/// with `skip` (`GLM53F_DEBUG_MEGA_SKIP_SHARED_SF`; the shared expert then reads stale scales);
/// two with `twice` (`GLM53F_DEBUG_MEGA_SHARED_SF_TWICE`; the copy is idempotent, so the second
/// one changes no data and its time is the cost of one copy node). Both at once are refused.
pub(super) fn shared_sf_copies(skip: bool, twice: bool) -> Result<u8> {
    match (skip, twice) {
        (false, false) => Ok(1),
        (true, false) => Ok(0),
        (false, true) => Ok(2),
        (true, true) => Err(error(
            "GLM53F_DEBUG_MEGA_SKIP_SHARED_SF and GLM53F_DEBUG_MEGA_SHARED_SF_TWICE exclude each other",
        )),
    }
}

/// Pre-dispatch, the shared-expert scale copy and the Mega MoE kernel of one layer, on
/// `stream` (eager or under capture), with `io.rows` rows: the copy pages the scales by the
/// BLOCK_M DeepGEMM picks for that many rows. `shared_sf_copies` is [`shared_sf_copies`]'s
/// count (1 unless a debug switch says otherwise); `check` (debug, eager calls only) waits
/// after the copies and stores the number of shared scale words that differ from the input
/// scales placed by the host row table.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_layer(
    scope: Scope,
    ffi: &Ffi,
    buffer: &SymBuffer,
    rank: i32,
    stream: &Stream,
    weights: &LayerWeights,
    io: &LayerIo,
    fast_math: bool,
    shared_sf_copies: u8,
    check: Option<&mut usize>,
) -> Result<()> {
    let reference = buffer.reference();
    let (table, block_m) = buffer.tables.get(io.rows)?;
    let pre = pre_dispatch_args(&reference, io);
    let mega = mega_args(&reference, rank, weights, io, fast_math);
    let x_sf = reference.view(1).ptr;
    let shared_sf = reference.view(5).ptr;
    let sf_rows = megamoe::shared_sf_capacity(buffer.capacity.max_tokens());
    with_stream(scope, ffi, rank, stream, || {
        let packed = pack(rank, &pre);
        ffi.safe_call(ffi.pre_dispatch, "mega_moe_pre_dispatch", &packed.anys)?;
        for _ in 0..shared_sf_copies {
            megamoe::copy_shared_sf(stream, x_sf, shared_sf, table, io.rows, sf_rows).map_err(error)?;
        }
        if let Some(mismatched) = check {
            *mismatched = check_shared_sf(stream, x_sf, shared_sf, io.rows, block_m, sf_rows)?;
        }
        let packed = pack(rank, &mega);
        ffi.safe_call(ffi.mega, "fp8_fp4_mega_moe", &packed.anys)?;
        Ok(())
    })
}

/// Wait for `stream`, then count the words of the shared expert's scale region (`sf_rows`
/// rows per word) that differ from the input scales at the rows [`megamoe::shared_sf_rows`]
/// gives for `rows` tokens and `block_m` (what the copy must have written).
fn check_shared_sf(stream: &Stream, x_sf: Raw, shared_sf: Raw, rows: usize, block_m: usize, sf_rows: usize) -> Result<usize> {
    fence_kernel_writes(stream, &Event::new_disable_timing().map_err(error)?, "Mega MoE shared scale check")?;
    let read = |pointer: Raw, words: usize| -> Result<Vec<u32>> {
        let mut bytes = vec![0u8; words * 4];
        DeviceBuf::from_dev_ptr(pointer, words * 4).read(0, &mut bytes).map_err(error)?;
        Ok(bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().expect("4 bytes"))).collect())
    };
    let input = read(x_sf, rows * SF_WORDS)?;
    let region = read(shared_sf, SF_WORDS * sf_rows)?;
    Ok(shared_sf_mismatches(&input, &region, &megamoe::shared_sf_rows(rows, block_m).map_err(error)?, sf_rows))
}

/// Words of `region` (`[SF_WORDS][sf_rows]`) that differ from `input` (`[tokens][SF_WORDS]`)
/// placed at `rows[token]`.
fn shared_sf_mismatches(input: &[u32], region: &[u32], rows: &[u32], sf_rows: usize) -> usize {
    rows.iter()
        .enumerate()
        .map(|(token, &row)| {
            (0..SF_WORDS)
                .filter(|&word| region[word * sf_rows + row as usize] != input[token * SF_WORDS + word])
                .count()
        })
        .sum()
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
    if groups == 0 || rows == 0 || rows % 128 != 0 || columns % 512 != 0 || columns == 0 {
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

/// The bank's packed scales with their rows interleaved as the gate/up weights are (for the
/// GEMMs that read the interleaved weights with the bank's own scale layout).
pub(super) fn interleave_release_scales(release: &[u32], groups: usize, rows: usize, columns: usize) -> Result<Vec<u32>> {
    if groups == 0 || rows == 0 || rows % 16 != 0 || columns % 512 != 0 || columns == 0 {
        return Err(error("interleaved scales need rows in 16s and columns in 512s"));
    }
    let words = columns / 512;
    if release.len() != groups * words * rows {
        return Err(error("bank scale extent differs from the projection geometry"));
    }
    let mut out = vec![0u32; release.len()];
    for (source, target) in release.chunks_exact(rows).zip(out.chunks_exact_mut(rows)) {
        for (row, value) in target.iter_mut().enumerate() {
            *value = source[interleaved_source_row(row, rows)];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_char;

    #[test]
    fn shared_scale_copies_follow_the_debug_switches() {
        assert_eq!(shared_sf_copies(false, false).unwrap(), 1);
        assert_eq!(shared_sf_copies(true, false).unwrap(), 0);
        assert_eq!(shared_sf_copies(false, true).unwrap(), 2);
        assert!(shared_sf_copies(true, true).unwrap_err().to_string().contains("exclude each other"));
    }

    fn fake(address: usize) -> Raw {
        address as Raw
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
        for (capacity, sf_rows) in [(Capacity::Verify, 30_720), (Capacity::Extend, 92_160)] {
            let t = capacity.max_tokens();
            assert_eq!(megamoe::shared_sf_capacity(t), sf_rows);
            let l = expected_layout(capacity);
            let [x, x_sf, idx, w, shared_x, shared_sf, shared_l2] = &l.views;
            assert_eq!(idx.offset, x_sf.offset + t * SF_WORDS * 4);
            assert_eq!(w.offset, idx.offset + t * TOP_K * 8);
            assert_eq!(shared_sf.offset, w.offset + t * TOP_K * 4);
            assert_eq!(shared_l2.offset, shared_sf.offset + sf_rows * SF_WORDS * 4);
            assert_eq!(shared_x, x);
            assert!(x.offset + t * HIDDEN <= x_sf.offset);
            assert!(shared_l2.offset + t * INTERMEDIATE <= l.bytes);
            assert_eq!(shared_sf.shape, vec![sf_rows as i64, SF_WORDS as i64]);
        }
        // The extend buffer: x fills the gap to x_sf exactly, as recorded.
        let l = expected_layout(Capacity::Extend);
        assert_eq!(l.views[0].offset + 5_760 * HIDDEN, l.views[1].offset);
        assert_eq!(l.bytes - expected_layout(Capacity::Verify).bytes, 546_806_144 - 220_052_864);
    }

    /// The token counts: each buffer holds its most rows of one call, aligned to DeepGEMM's
    /// token alignment (1,920 on B200).
    #[test]
    fn capacities_are_their_rows_aligned_to_the_token_alignment() {
        for capacity in [Capacity::Verify, Capacity::Extend] {
            assert_eq!(capacity.max_tokens(), capacity.rows().div_ceil(1920) * 1920);
        }
        assert_eq!((Capacity::Verify.rows(), Capacity::Extend.rows()), (128, 4096));
    }

    #[test]
    fn layout_check_names_each_difference() {
        let expected = expected_layout(Capacity::Verify);
        assert!(check_layout(&expected_layout(Capacity::Verify), &expected).is_ok());
        assert!(check_layout(&expected_layout(Capacity::Extend), &expected).is_err());
        let mut live = expected_layout(Capacity::Verify);
        live.bytes += 1;
        live.views[5].strides = vec![SF_WORDS as i64, 1];
        let message = check_layout(&live, &expected).unwrap_err().to_string();
        assert!(message.contains("bytes 220052865"), "{message}");
        assert!(message.contains("shared_l1_acts_sf"), "{message}");
        assert!(!message.contains("topk_idx"), "{message}");
    }

    #[test]
    fn views_read_back_from_dl_tensors() {
        let shape = [30_720i64, SF_WORDS as i64];
        let strides = [1i64, 30_720];
        let tensor = abi::DlTensor {
            data: fake(0x1000_0000 + 33_200_000),
            device_type: 2,
            device_id: 3,
            ndim: 2,
            code: 0,
            bits: 32,
            lanes: 1,
            shape: shape.as_ptr(),
            strides: strides.as_ptr(),
            byte_offset: 36_864,
        };
        let view = view_of(0x1000_0000, &tensor).unwrap();
        assert_eq!(view, expected_layout(Capacity::Verify).views[5]);
        let compact = abi::DlTensor { strides: ptr::null(), byte_offset: 0, data: fake(0x1000_0000), ..tensor };
        assert_eq!(view_of(0x1000_0000, &compact).unwrap().strides, vec![SF_WORDS as i64, 1]);
        let fp8 = abi::DlTensor { code: 10, bits: 8, ..tensor };
        assert!(view_of(0x1000_0000, &fp8).is_err());
        assert!(view_of(0x2000_0000, &tensor).is_err());
    }

    const BASE: usize = 0x7f00_0000_0000;

    fn buffer() -> BufferRef {
        BufferRef {
            base: fake(BASE),
            bytes: 220_052_864,
            capacity: Capacity::Verify,
            pointers: fake(0x5000),
            recipe: fake(0x6000),
        }
    }

    fn weights() -> LayerWeights {
        LayerWeights {
            gate_up: fake(0x10),
            gate_up_scales: fake(0x20),
            down: fake(0x30),
            down_scales: fake(0x40),
            shared_gate_up: fake(0x50),
            shared_gate_up_scales: fake(0x60),
            shared_down: fake(0x70),
            shared_down_scales: fake(0x80),
        }
    }

    fn io() -> LayerIo {
        LayerIo { rows: 128, input: fake(0x90), ids: fake(0xa0), weights: fake(0xb0), output: fake(0xc0) }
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
    /// the dtypes its host checks assert and the SymmBuffer views the B200 microbenchmark used.
    #[test]
    fn pre_dispatch_arguments_match_the_microbenchmark() {
        let a = pre_dispatch_args(&buffer(), &io());
        assert_eq!(a.len(), 12);
        assert_eq!(tensor(&a[0]), (0x90, Dtype::Bf16, vec![128, 4096], vec![4096, 1]));
        assert_eq!(tensor(&a[1]), (0xa0, Dtype::I32, vec![128, 8], vec![8, 1]));
        assert_eq!(tensor(&a[2]), (0xb0, Dtype::F32, vec![128, 8], vec![8, 1]));
        assert_eq!(tensor(&a[3]), (BASE + 24_942_464, Dtype::Fp8, vec![1920, 4096], vec![4096, 1]));
        assert_eq!(tensor(&a[4]), (BASE + 32_806_784, Dtype::I32, vec![1920, 32], vec![32, 1]));
        assert_eq!(tensor(&a[5]), (BASE + 33_052_544, Dtype::I64, vec![1920, 8], vec![8, 1]));
        assert_eq!(tensor(&a[6]), (BASE + 33_175_424, Dtype::F32, vec![1920, 8], vec![8, 1]));
        assert!(matches!(a[7], Arg::Int(128)));
        assert!(matches!(a[8], Arg::Int(32)));
        assert!(matches!(a[9], Arg::Str(s) if s.to_bytes() == b"fp8xfp8"));
        assert!(matches!(a[10], Arg::None) && matches!(a[11], Arg::None));
    }

    /// `dg_fp8_fp4_mega_moe`'s 26 arguments with the shapes `transform_weights_for_mega_moe`
    /// gives and DeepGEMM's checks (`check_grouped_ab_fp8_fp4`, `check_sf_layout` with
    /// TMA-aligned MN-major scales) accept.
    #[test]
    fn mega_arguments_match_the_microbenchmark() {
        let a = mega_args(&buffer(), 6, &weights(), &io(), true);
        assert_eq!(a.len(), 26);
        assert_eq!(tensor(&a[0]), (0xc0, Dtype::Bf16, vec![128, 4096], vec![4096, 1]));
        assert_eq!(tensor(&a[1]), (0x10, Dtype::Fp8, vec![36, 4096, 4096], vec![4096 * 4096, 4096, 1]));
        assert_eq!(tensor(&a[2]), (0x20, Dtype::I32, vec![36, 4096, 32], vec![4096 * 32, 1, 4096]));
        assert_eq!(tensor(&a[3]), (0x30, Dtype::Fp8, vec![36, 4096, 2048], vec![4096 * 2048, 2048, 1]));
        assert_eq!(tensor(&a[4]), (0x40, Dtype::I32, vec![36, 4096, 16], vec![4096 * 16, 1, 4096]));
        assert_eq!(tensor(&a[5]), (0x50, Dtype::Fp8, vec![4096, 4096], vec![4096, 1]));
        assert_eq!(tensor(&a[6]), (0x60, Dtype::I32, vec![4096, 32], vec![1, 4096]));
        assert_eq!(tensor(&a[7]), (0x70, Dtype::Fp8, vec![4096, 2048], vec![2048, 1]));
        assert_eq!(tensor(&a[8]), (0x80, Dtype::I32, vec![4096, 16], vec![1, 4096]));
        assert!(matches!(a[9], Arg::None));
        assert_eq!(tensor(&a[10]), (BASE, Dtype::I8, vec![220_052_864], vec![1]));
        assert!(matches!(a[11], Arg::Array(p) if p as usize == 0x5000));
        let ints: Vec<i64> = a[12..16].iter().map(|x| match x { Arg::Int(v) => *v, _ => -1 }).collect();
        assert_eq!(ints, [6, 1920, 288, 8]);
        assert!(matches!(a[16], Arg::Array(p) if p as usize == 0x6000));
        assert!(matches!(a[17], Arg::Str(s) if s.to_bytes() == b"fp8xfp8"));
        assert!(matches!(a[18], Arg::Str(s) if s.to_bytes() == b"swiglu"));
        assert!(matches!(a[19], Arg::Float(v) if (v - 10.0).abs() < 1e-6));
        assert!(matches!(a[20], Arg::Bool(true)) && matches!(a[21], Arg::Bool(false)));
        assert!(a[22..25].iter().all(|x| matches!(x, Arg::None)));
        assert!(matches!(a[25], Arg::Bool(false)));
        let exact = mega_args(&buffer(), 6, &weights(), &io(), false);
        assert!(matches!(exact[20], Arg::Bool(false)));
    }

    /// An extend call: the call's rows in every row-sized tensor, the 5,760-token buffer's
    /// views (offsets as the B200 microbenchmark recorded them) and its token count.
    #[test]
    fn extend_arguments_take_the_call_rows_and_the_larger_buffer() {
        let buffer =
            BufferRef { bytes: 546_806_144, capacity: Capacity::Extend, ..buffer() };
        let io = LayerIo { rows: 3_001, ..io() };
        let a = pre_dispatch_args(&buffer, &io);
        assert_eq!(tensor(&a[0]), (0x90, Dtype::Bf16, vec![3_001, 4096], vec![4096, 1]));
        assert_eq!(tensor(&a[1]), (0xa0, Dtype::I32, vec![3_001, 8], vec![8, 1]));
        assert_eq!(tensor(&a[2]), (0xb0, Dtype::F32, vec![3_001, 8], vec![8, 1]));
        assert_eq!(tensor(&a[3]), (BASE + 32_315_264, Dtype::Fp8, vec![5_760, 4096], vec![4096, 1]));
        assert_eq!(tensor(&a[4]), (BASE + 55_908_224, Dtype::I32, vec![5_760, 32], vec![32, 1]));
        assert_eq!(tensor(&a[5]), (BASE + 56_645_504, Dtype::I64, vec![5_760, 8], vec![8, 1]));
        assert_eq!(tensor(&a[6]), (BASE + 57_014_144, Dtype::F32, vec![5_760, 8], vec![8, 1]));
        assert!(matches!(a[7], Arg::Int(3_001)));
        let m = mega_args(&buffer, 2, &weights(), &io, false);
        assert_eq!(tensor(&m[0]), (0xc0, Dtype::Bf16, vec![3_001, 4096], vec![4096, 1]));
        assert_eq!(tensor(&m[10]), (BASE, Dtype::I8, vec![546_806_144], vec![1]));
        let ints: Vec<i64> = m[12..16].iter().map(|x| match x { Arg::Int(v) => *v, _ => -1 }).collect();
        assert_eq!(ints, [2, 5_760, 288, 8]);
        let shared_sf = buffer.view(5);
        assert_eq!((shared_sf.ptr as usize, shared_sf.shape, shared_sf.strides), (BASE + 57_198_464, vec![92_160, 32], vec![1, 92_160]));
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
    fn extend_calls_cover_every_row_count_with_the_cached_block_m() {
        let plan = block_plan(Capacity::Extend, |rows| Ok(deepgemm_block_m(rows))).unwrap();
        // First seen in increasing rows, which is also the cached kernels' order.
        assert_eq!(plan.block_m, EXTEND_BLOCK_M);
        assert_eq!(plan.by_rows.len(), EXTEND_ROWS + 1);
        assert_eq!(plan.by_rows[0], u8::MAX);
        let block_m = |rows: usize| plan.block_m[usize::from(plan.by_rows[rows])];
        // The boundaries of DeepGEMM's choice (not monotonic past 900 rows).
        for (rows, expected) in [
            (1, 16), (40, 16), (41, 32), (96, 32), (97, 64), (128, 64), (225, 64), (226, 128),
            (468, 128), (469, 192), (714, 192), (715, 240), (900, 240), (901, 128), (961, 128),
            (962, 192), (1_459, 192), (1_460, 240), (1_834, 240), (1_835, 192), (2_209, 192),
            (2_210, 240), (2_774, 240), (2_775, 192), (2_963, 192), (2_964, 240), (4_096, 240),
        ] {
            assert_eq!(block_m(rows), expected, "{rows} rows");
        }
        // Verify calls on the extend buffer run with the verify BLOCK_M.
        assert_eq!(block_m(ROWS), BLOCK_M);
        // Every call's scale pages stay inside the extend buffer's scale region.
        let sf_rows = megamoe::shared_sf_capacity(Capacity::Extend.max_tokens());
        for &b in &EXTEND_BLOCK_M {
            let rows = megamoe::shared_sf_rows(EXTEND_ROWS, b).unwrap();
            assert!(rows.iter().all(|&r| (r as usize) < sf_rows), "BLOCK_M {b}");
        }
    }

    #[test]
    fn verify_buffers_plan_only_the_verify_call() {
        let mut asked = Vec::new();
        let plan = block_plan(Capacity::Verify, |rows| {
            asked.push(rows);
            Ok(deepgemm_block_m(rows))
        })
        .unwrap();
        assert_eq!(asked, [ROWS]);
        assert_eq!(plan.block_m, [BLOCK_M]);
        assert!(plan.by_rows.iter().enumerate().all(|(rows, &i)| (i == 0) == (rows == ROWS)));
    }

    #[test]
    fn block_plans_refuse_a_block_m_without_a_cached_kernel() {
        let message = block_plan(Capacity::Extend, |rows| Ok(if rows == 3_000 { 96 } else { deepgemm_block_m(rows) }))
            .unwrap_err()
            .to_string();
        assert!(message.contains("BLOCK_M 96 for 3000 rows"), "{message}");
        let message = block_plan(Capacity::Verify, |_| Ok(32)).unwrap_err().to_string();
        assert!(message.contains("BLOCK_M 32 for 128 rows, not 64"), "{message}");
        let failed = block_plan(Capacity::Extend, |rows| if rows == 7 { Err(error("ffi")) } else { Ok(deepgemm_block_m(rows)) });
        assert!(failed.is_err());
    }

    #[test]
    fn extend_needs_every_kernel_of_its_swiglu_mode_in_the_cache() {
        let root = std::env::temp_dir().join(format!("glm53f-mega-entries-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let commit = |name: &str| {
            let entry = root.join("cache").join(name);
            std::fs::create_dir_all(&entry).unwrap();
            std::fs::write(entry.join(".committed"), b"").unwrap();
            std::fs::write(entry.join("kernel.cubin"), b"cubin").unwrap();
        };
        for (exact, _) in EXTEND_ENTRIES {
            commit(exact);
        }
        assert!(check_extend_entries(Some(&root), false).is_ok());
        let message = check_extend_entries(Some(&root), true).unwrap_err().to_string();
        assert!(EXTEND_ENTRIES.iter().all(|(_, fast)| message.contains(fast)), "{message}");
        // An entry without its commit marker counts as missing.
        std::fs::remove_file(root.join("cache").join(EXTEND_ENTRIES[3].0).join(".committed")).unwrap();
        let message = check_extend_entries(Some(&root), false).unwrap_err().to_string();
        assert!(message.contains(EXTEND_ENTRIES[3].0) && !message.contains(EXTEND_ENTRIES[2].0), "{message}");
        assert!(check_extend_entries(None, false).unwrap_err().to_string().contains("DG_JIT_CACHE_DIR"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The extend entry names are the generator spec's entries for the 5,760-token buffer.
    #[test]
    fn extend_entries_are_the_generator_specs() {
        let spec = include_str!("../../glm53f-serve/tools/megamoe-kernels.json");
        let spec: serde_json::Value = serde_json::from_str(spec).unwrap();
        let mut listed = std::collections::BTreeMap::new();
        for entry in spec["entries"].as_array().unwrap() {
            let case = &entry["case"];
            if case["num_max_tokens_per_rank"].as_u64() == Some(5_760) {
                let key = (case["block_m"].as_u64().unwrap() as usize, case["fast_math"].as_bool().unwrap());
                assert!(listed.insert(key, entry["name"].as_str().unwrap().to_owned()).is_none());
            }
        }
        assert_eq!(listed.len(), 12);
        for (i, &b) in EXTEND_BLOCK_M.iter().enumerate() {
            assert_eq!(listed[&(b, false)], EXTEND_ENTRIES[i].0);
            assert_eq!(listed[&(b, true)], EXTEND_ENTRIES[i].1);
        }
    }

    #[test]
    fn packing_preserves_order_types_and_pointers() {
        let args = vec![
            Arg::Tensor(TensorArg::contiguous(fake(0x4000), Dtype::Fp8, &[1920, 6144])),
            Arg::None,
            Arg::Int(-1),
            Arg::Bool(true),
            Arg::Str(MMA),
            Arg::Array(fake(0x7000)),
            Arg::Tensor(TensorArg::mn_major_scales(fake(0x8000), None, 6144, 2048)),
        ];
        let packed = pack(5, &args);
        let types: Vec<i32> = packed.anys.iter().map(|a| a.type_index).collect();
        assert_eq!(types, [7, 0, 1, 2, 8, 71, 7]);
        assert_eq!(packed.anys[2].value as i64, -1);
        assert_eq!(packed.anys[3].value, 1);
        assert_eq!(packed.anys[5].value, 0x7000);
        let s = unsafe { CStr::from_ptr(packed.anys[4].value as *const c_char) };
        assert_eq!(s.to_bytes(), b"fp8xfp8");
        let first = unsafe { &*(packed.anys[0].value as *const abi::DlTensor) };
        assert_eq!(
            (first.data as usize, first.device_type, first.device_id, first.ndim, first.code, first.bits, first.lanes),
            (0x4000, 2, 5, 2, 10, 8, 1)
        );
        assert_eq!(unsafe { std::slice::from_raw_parts(first.shape, 2) }, [1920, 6144]);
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
    const SCALE_REFERENCE: [(&str, u64, usize, usize, usize, bool, u64, u64, [u32; 9]); 4] = [
        ("gate_up", 11, 2, 4096, 6144, true, 0xa25b357ce8caeae0, 0x87a178ffb4e0d1a9,
         [0x71717171, 0x8a8a8a8a, 0x66666666, 0x7e7e7e7e, 0x6f6f6f6f, 0x80808080, 0x72727272, 0x7d7d7d7d, 0x89898989]),
        ("down", 12, 2, 6144, 2048, false, 0x6eb6840f5d16a69c, 0x85da60e4746466a1,
         [0x67676767, 0x74747474, 0x84848484, 0x6b6b6b6b, 0x6a6a6a6a, 0x76767676, 0x6c6c6c6c, 0x6b6b6b6b, 0x80808080]),
        ("shared_gate_up", 13, 1, 4096, 6144, true, 0xb9b00c08aebd3c76, 0x9cffe1e0ce3a8271,
         [0x73737373, 0x85858585, 0x6a6a6a6a, 0x69696969, 0x66666666, 0x86868686, 0x70707070, 0x65656565, 0x84848484]),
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
    fn interleaving_the_bank_scales_first_gives_the_same_mega_scales() {
        let (groups, rows, columns) = (2, 4096, 6144);
        let release = release_words(21, groups, rows, columns);
        let interleaved = interleave_release_scales(&release, groups, rows, columns).unwrap();
        assert_eq!(
            mega_scales(&interleaved, groups, rows, columns, false).unwrap(),
            mega_scales(&release, groups, rows, columns, true).unwrap()
        );
        // Both row maps are permutations; the UTCCP one stays inside each 128-row block.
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
        assert!(mega_scales(&release, groups, rows + 1, columns, true).is_err());
        assert!(interleave_release_scales(&release[1..], groups, rows, columns).is_err());
    }

    #[test]
    fn shared_scale_check_counts_words_off_their_table_row() {
        let sf_rows = megamoe::shared_sf_capacity(Capacity::Verify.max_tokens());
        let rows = megamoe::shared_sf_rows(ROWS, BLOCK_M).unwrap();
        let input: Vec<u32> = (0..ROWS * SF_WORDS).map(|i| 0x0101_0101u32.wrapping_mul(i as u32 + 1)).collect();
        let mut region = vec![0u32; SF_WORDS * sf_rows];
        for (token, &row) in rows.iter().enumerate() {
            for word in 0..SF_WORDS {
                region[word * sf_rows + row as usize] = input[token * SF_WORDS + word];
            }
        }
        assert_eq!(shared_sf_mismatches(&input, &region, &rows, sf_rows), 0);
        // A word written to the row of the next token, and one word left out.
        region[5 * sf_rows + rows[3] as usize] = input[4 * SF_WORDS + 5];
        region[(SF_WORDS - 1) * sf_rows + rows[127] as usize] = 0;
        assert_eq!(shared_sf_mismatches(&input, &region, &rows, sf_rows), 2);
        // The table itself places every token on its own row inside the region.
        let mut seen = vec![false; sf_rows];
        for &row in &rows {
            assert!((row as usize) < sf_rows && !seen[row as usize]);
            seen[row as usize] = true;
        }
    }
}
