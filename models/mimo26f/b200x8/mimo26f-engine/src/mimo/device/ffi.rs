//! The C ABI of the competitor's exported functions: TVM-FFI's safe call (apache-tvm-ffi 0.1.11,
//! `tvm/ffi/c_api.h`) over DLPack tensors (`dlpack/dlpack.h`).
//!
//! Every competitor kernel layer 0 launches is a TVM-FFI function: the SGLang JIT modules
//! (`__tvm_ffi_<wrapper>`), the CuTe DSL export objects (FA4 `__tvm_ffi_func`, the FlashInfer norms
//! `__tvm_ffi_<name>`) and DeepGEMM's TVM-FFI runtime. A call is a frame of 16-byte `Any` values; tensors
//! travel as `DLTensor *` (type index 7) whose shape and stride arrays the caller keeps alive. The callee
//! takes its CUDA stream from TVM-FFI's environment (`TVMFFIEnvSetStream`).
//!
//! [`Frame`] owns the arguments and lays out the C structs once; the device either hands the frame to the
//! function (the CUDA device) or decodes the very same bytes (the fake device), so the marshalling a unit
//! test checks is the marshalling a GPU run passes.

use std::ffi::{c_void, CStr};

/// TVM-FFI type indices (`TVMFFITypeIndex`).
pub const TI_NONE: i32 = 0;
pub const TI_INT: i32 = 1;
pub const TI_BOOL: i32 = 2;
pub const TI_FLOAT: i32 = 3;
pub const TI_DLTENSOR_PTR: i32 = 7;
pub const TI_RAW_STR: i32 = 8;
/// First index of a heap object (an `ffi.Array` among them).
pub const TI_STATIC_OBJECT_BEGIN: i32 = 64;

/// DLPack device type of a CUDA device.
pub const DL_CUDA: i32 = 2;

/// `TVMFFIAny`: type index, a 4-byte padding or small-string length, and the 8-byte value union.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Any {
    pub type_index: i32,
    pub pad: u32,
    /// `v_int64`, the bits of `v_float64`, or `v_ptr` / `v_c_str` / `v_obj`.
    pub value: u64,
}

impl Any {
    pub const NONE: Any = Any { type_index: TI_NONE, pad: 0, value: 0 };
}

/// `DLDevice`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DlDevice {
    pub device_type: i32,
    pub device_id: i32,
}

/// `DLDataType`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DlDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

/// `DLTensor`.
#[repr(C)]
#[derive(Debug)]
pub struct DlTensor {
    pub data: *mut c_void,
    pub device: DlDevice,
    pub ndim: i32,
    pub dtype: DlDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

/// `TVMFFISafeCallType`.
pub type SafeCall = unsafe extern "C" fn(handle: *mut c_void, args: *const Any, num_args: i32, result: *mut Any) -> i32;

/// Element types layer 0 passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dt {
    Bf16,
    F32,
    I32,
    I64,
    /// `float8_e4m3fn`.
    E4m3,
    /// `uint8` (packed FP4 weights, MXFP8 bytes and scale bytes).
    U8,
}

impl Dt {
    pub fn dl(self) -> DlDataType {
        let (code, bits) = match self {
            Dt::Bf16 => (4, 16),
            Dt::F32 => (2, 32),
            Dt::I32 => (0, 32),
            Dt::I64 => (0, 64),
            Dt::E4m3 => (10, 8),
            Dt::U8 => (1, 8),
        };
        DlDataType { code, bits, lanes: 1 }
    }

    pub fn from_dl(t: DlDataType) -> Option<Dt> {
        [Dt::Bf16, Dt::F32, Dt::I32, Dt::I64, Dt::E4m3, Dt::U8].into_iter().find(|d| d.dl() == t)
    }

    pub fn size(self) -> usize {
        self.dl().bits as usize / 8
    }
}

/// A device tensor argument: address, element type, shape and strides in elements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorArg {
    pub ptr: u64,
    pub dtype: Dt,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
}

impl TensorArg {
    /// A row-major contiguous tensor.
    pub fn contiguous(ptr: u64, dtype: Dt, shape: &[i64]) -> TensorArg {
        let mut strides = vec![1i64; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        TensorArg { ptr, dtype, shape: shape.to_vec(), strides }
    }

    pub fn strided(ptr: u64, dtype: Dt, shape: &[i64], strides: &[i64]) -> TensorArg {
        assert_eq!(shape.len(), strides.len(), "one stride per dimension");
        TensorArg { ptr, dtype, shape: shape.to_vec(), strides: strides.to_vec() }
    }

    /// Bytes from the first element to one past the last one the view can address.
    pub fn extent_bytes(&self) -> u64 {
        if self.shape.contains(&0) {
            return 0;
        }
        let last: i64 = self.shape.iter().zip(&self.strides).map(|(&n, &s)| (n - 1) * s).sum();
        (last as u64 + 1) * self.dtype.size() as u64
    }

    pub fn numel(&self) -> i64 {
        self.shape.iter().product()
    }
}

/// One argument of a TVM-FFI call.
#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    None,
    Tensor(TensorArg),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(&'static CStr),
    /// `ffi.Array(None, None)`: FA4's `aux_data` tuple. The device makes the object at call time.
    NonePair,
    /// `ffi.Array` of integers (`Array<int64_t>`, the fused MoE's `config_index`). Made by the device.
    IntArray(Vec<i64>),
    /// An empty `ffi.Array` (`Array<Tensor>` arguments passed as `[]`). Made by the device.
    EmptyArray,
    /// A tensor the callee takes as an owned `ffi::Tensor` (not a `TensorView`): the device wraps the view
    /// in a TVM-FFI tensor object (DLPack import, no copy, no ownership of the memory).
    OwnedTensor(TensorArg),
    /// An object the device already holds (the communicator, or an object it made for one of the
    /// variants above); passed as is, the frame does not own it.
    Prebuilt(Any),
}

/// The arguments of one call and their C layout.
pub struct Frame {
    pub args: Vec<Arg>,
    dims: Vec<Box<[i64]>>,
    tensors: Vec<DlTensor>,
    anys: Vec<Any>,
}

impl Frame {
    pub fn new(args: Vec<Arg>) -> Frame {
        Frame { args, dims: Vec::new(), tensors: Vec::new(), anys: Vec::new() }
    }

    /// Lays out the C structs for device `device_id`. `pair` is the `Any` of the `ffi.Array(None, None)`
    /// object the device made for [`Arg::NonePair`] slots (none needed when the frame has none). The
    /// returned slice and every pointer in it stay valid until the frame is marshalled again or dropped.
    pub fn marshal(&mut self, device_id: i32, pair: Option<Any>) -> &[Any] {
        let n_tensors = self.args.iter().filter(|a| matches!(a, Arg::Tensor(_))).count();
        self.dims.clear();
        self.tensors = Vec::with_capacity(n_tensors);
        self.anys = Vec::with_capacity(self.args.len());
        for arg in &self.args {
            let any = match arg {
                Arg::None => Any::NONE,
                Arg::Int(v) => Any { type_index: TI_INT, pad: 0, value: *v as u64 },
                Arg::Bool(v) => Any { type_index: TI_BOOL, pad: 0, value: *v as u64 },
                Arg::Float(v) => Any { type_index: TI_FLOAT, pad: 0, value: v.to_bits() },
                Arg::Str(s) => Any { type_index: TI_RAW_STR, pad: 0, value: s.as_ptr() as u64 },
                Arg::NonePair => pair.expect("a frame with aux_data needs the device's ffi.Array object"),
                Arg::Prebuilt(a) => *a,
                Arg::IntArray(_) | Arg::EmptyArray | Arg::OwnedTensor(_) => {
                    panic!("the device must turn array and owned-tensor arguments into objects before marshalling")
                }
                Arg::Tensor(t) => {
                    let mut shape: Box<[i64]> = t.shape.clone().into_boxed_slice();
                    let mut strides: Box<[i64]> = t.strides.clone().into_boxed_slice();
                    let (sp, st) = (shape.as_mut_ptr(), strides.as_mut_ptr());
                    self.dims.push(shape);
                    self.dims.push(strides);
                    self.tensors.push(DlTensor {
                        data: t.ptr as *mut c_void,
                        device: DlDevice { device_type: DL_CUDA, device_id },
                        ndim: t.shape.len() as i32,
                        dtype: t.dtype.dl(),
                        shape: sp,
                        strides: st,
                        byte_offset: 0,
                    });
                    let last = self.tensors.last_mut().expect("just pushed") as *mut DlTensor;
                    Any { type_index: TI_DLTENSOR_PTR, pad: 0, value: last as u64 }
                }
            };
            self.anys.push(any);
        }
        assert_eq!(self.tensors.capacity(), n_tensors, "tensor storage must not move while marshalling");
        &self.anys
    }
}

/// A decoded tensor argument (what a callee sees through the `DLTensor *`).
#[derive(Clone, Debug, PartialEq)]
pub struct SeenTensor {
    pub ptr: u64,
    pub device: DlDevice,
    pub dtype: Option<Dt>,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
    pub byte_offset: u64,
}

/// What a callee sees in one `Any`.
#[derive(Clone, Debug, PartialEq)]
pub enum Seen {
    None,
    Int(i64),
    Bool(bool),
    Float(f64),
    Str(String),
    Tensor(SeenTensor),
    Object(i32),
    Other(i32),
}

/// Decodes a marshalled frame the way the callee reads it.
///
/// # Safety
/// `anys` must come from [`Frame::marshal`] of a live frame (or follow the same rules).
pub unsafe fn decode(anys: &[Any]) -> Vec<Seen> {
    anys.iter()
        .map(|a| match a.type_index {
            TI_NONE => Seen::None,
            TI_INT => Seen::Int(a.value as i64),
            TI_BOOL => Seen::Bool(a.value != 0),
            TI_FLOAT => Seen::Float(f64::from_bits(a.value)),
            TI_RAW_STR => Seen::Str(unsafe { CStr::from_ptr(a.value as *const std::ffi::c_char) }.to_string_lossy().into_owned()),
            TI_DLTENSOR_PTR => {
                let t = unsafe { &*(a.value as *const DlTensor) };
                let n = t.ndim as usize;
                let shape = unsafe { std::slice::from_raw_parts(t.shape, n) }.to_vec();
                let strides = unsafe { std::slice::from_raw_parts(t.strides, n) }.to_vec();
                Seen::Tensor(SeenTensor {
                    ptr: t.data as u64,
                    device: t.device,
                    dtype: Dt::from_dl(t.dtype),
                    shape,
                    strides,
                    byte_offset: t.byte_offset,
                })
            }
            i if i >= TI_STATIC_OBJECT_BEGIN => Seen::Object(i),
            i => Seen::Other(i),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_sizes_match_the_c_headers() {
        assert_eq!(std::mem::size_of::<Any>(), 16);
        assert_eq!(std::mem::size_of::<DlDevice>(), 8);
        assert_eq!(std::mem::size_of::<DlDataType>(), 4);
        assert_eq!(std::mem::size_of::<DlTensor>(), 48);
        assert_eq!(std::mem::offset_of!(DlTensor, ndim), 16);
        assert_eq!(std::mem::offset_of!(DlTensor, dtype), 20);
        assert_eq!(std::mem::offset_of!(DlTensor, shape), 24);
        assert_eq!(std::mem::offset_of!(Any, value), 8);
    }

    #[test]
    fn frame_round_trips_through_the_c_layout() {
        let q = TensorArg::strided(0x1000, Dt::Bf16, &[5, 12_288], &[13_568, 1]);
        let mut f = Frame::new(vec![
            Arg::Tensor(q.clone()),
            Arg::Int(192),
            Arg::Float(0.125),
            Arg::Bool(true),
            Arg::Str(c"silu"),
            Arg::None,
            Arg::NonePair,
        ]);
        let pair = Any { type_index: 70, pad: 0, value: 0xdead };
        let anys = f.marshal(3, Some(pair)).to_vec();
        let seen = unsafe { decode(&anys) };
        assert_eq!(
            seen[0],
            Seen::Tensor(SeenTensor {
                ptr: 0x1000,
                device: DlDevice { device_type: DL_CUDA, device_id: 3 },
                dtype: Some(Dt::Bf16),
                shape: q.shape,
                strides: q.strides,
                byte_offset: 0,
            })
        );
        assert_eq!(seen[1..6], [Seen::Int(192), Seen::Float(0.125), Seen::Bool(true), Seen::Str("silu".into()), Seen::None]);
        assert_eq!(seen[6], Seen::Object(70));
        assert_eq!(anys[6], pair);
    }

    #[test]
    fn dtype_codes_are_dlpack_codes() {
        assert_eq!(Dt::E4m3.dl(), DlDataType { code: 10, bits: 8, lanes: 1 });
        assert_eq!(Dt::Bf16.dl(), DlDataType { code: 4, bits: 16, lanes: 1 });
        assert_eq!(TensorArg::contiguous(0, Dt::F32, &[2, 3, 4]).strides, vec![12, 4, 1]);
        assert_eq!(TensorArg::strided(0, Dt::Bf16, &[3, 768], &[13_568, 1]).extent_bytes(), (2 * 13_568 + 768) * 2);
    }
}
