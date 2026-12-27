//! One GPU: the kit's competitor libraries through TVM-FFI, cuBLAS of the reference torch install for
//! o_proj, the line's own `v * 0.707` kernel, and the runtime's copies.
//!
//! Loading order (every file sha256-checked against the kit first): the preload list globally (cuBLASLt,
//! cuBLAS, the torch libraries the DeepGEMM runtime links, the host libpython the runtime's Python C API
//! references resolve against, TVM-FFI), then each role's library locally (the DeepGEMM runtime globally).
//! [`load_check`] runs the same loading with no CUDA call.
//! The DeepGEMM runtime is initialised with its package directory and the CUDA home, and must find every
//! kernel in the AOT cache `DG_JIT_CACHE_DIR` names (the run checks the cache is unchanged afterwards).
//! All launches go to one non-blocking stream of the device ([`super::streams::ENGINE_STREAMS`]), which is
//! also TVM-FFI's environment stream and torch's current stream of the device (the DeepGEMM runtime
//! launches on the latter), as SGLang's forward and capture streams are; cuBLAS, NCCL, the TGV GEMM, the
//! router cubin, copies and memsets are passed it. [`CudaDevice::open`] checks all three on the device.

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;

use mimo26f_kernels::host::{d2d_2d_async, set_device, DeviceBuf, Event, Stream};

use super::cuda_s2::{S2Loaded, S2State};
use super::cuda_s3::{S3Loaded, S3State};
use super::ffi::{Any, Arg, Frame, SafeCall, DL_CUDA, TI_NONE, TI_RAW_STR, TI_STATIC_OBJECT_BEGIN};
use super::kit::Kit;
use super::step_pool::{StepPool, ALIGN as POOL_ALIGN, FIRST_CHUNK};
use super::streams::ENGINE_STREAMS;
use super::{torch_alignment, BlasGemm, BlasOut, BlasPath, BlasReport, DevPtr, Device, Entry, RouterLaunch, Sampled};
use crate::{Error, Result};

pub(super) fn err(m: impl Into<String>) -> Error {
    Error::new(format!("cuda device: {}", m.into()))
}

const RTLD_NOW: i32 = 2;
const RTLD_GLOBAL: i32 = 0x100;

#[link(name = "dl")]
extern "C" {
    fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

fn dl_error() -> String {
    let e = unsafe { dlerror() };
    if e.is_null() {
        "unknown dynamic loader error".into()
    } else {
        unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
    }
}

pub(super) fn open(path: &Path, global: bool) -> Result<*mut c_void> {
    let c = CString::new(path.to_str().ok_or_else(|| err("library path is not UTF-8"))?).map_err(|_| err("NUL in a path"))?;
    let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | if global { RTLD_GLOBAL } else { 0 }) };
    if h.is_null() {
        return Err(err(format!("dlopen {}: {}", path.display(), dl_error())));
    }
    Ok(h)
}

pub(super) fn sym(handle: *mut c_void, name: &[u8]) -> Result<*mut c_void> {
    let c = CStr::from_bytes_with_nul(name).map_err(|_| err("symbol name"))?;
    unsafe { dlerror() };
    let p = unsafe { dlsym(handle, c.as_ptr()) };
    if p.is_null() {
        return Err(err(format!("dlsym {}: {}", c.to_string_lossy(), dl_error())));
    }
    Ok(p)
}

macro_rules! mimo26f_bind {
    ($h:expr, $name:literal, $ty:ty) => {
        unsafe { std::mem::transmute::<*mut c_void, $ty>(sym($h, concat!($name, "\0").as_bytes())?) }
    };
}

type SetStreamFn = unsafe extern "C" fn(i32, i32, *mut c_void, *mut *mut c_void) -> i32;
type EnvGetStreamFn = unsafe extern "C" fn(i32, i32) -> *mut c_void;

/// `c10::cuda::CUDAStream` by value: a trivially copyable 16-byte class (its `c10::Stream`: device type and
/// index in the first eightbyte, the stream id in the second), so the x86-64 System V ABI passes and
/// returns it in two integer registers, as this `repr(C)` pair (libc10_cuda.so: `getStreamFromExternal`
/// returns the type and index in rax and the handle in rdx; `setCurrentCUDAStream` reads rdi and rsi).
#[repr(C)]
#[derive(Clone, Copy)]
struct C10Stream {
    type_index: u64,
    id: u64,
}
type C10FromExternal = unsafe extern "C" fn(*mut c_void, i8) -> C10Stream;
type C10SetCurrent = unsafe extern "C" fn(C10Stream);
type C10GetCurrent = unsafe extern "C" fn(i8) -> C10Stream;
type C10StreamHandle = unsafe extern "C" fn(*const C10Stream) -> *mut c_void;
type StreamGetFlags = unsafe extern "C" fn(*mut c_void, *mut u32) -> i32;
/// `cudaStreamNonBlocking`.
const STREAM_NON_BLOCKING: u32 = 1;

/// torch's current-stream functions (libc10_cuda.so of the kit's preload list) and the runtime's
/// `cudaStreamGetFlags`.
pub(super) struct TorchStreams {
    from_external: C10FromExternal,
    set_current: C10SetCurrent,
    get_current: C10GetCurrent,
    handle: C10StreamHandle,
    get_flags: StreamGetFlags,
}

impl TorchStreams {
    fn load(c10_cuda: *mut c_void) -> Result<TorchStreams> {
        Ok(TorchStreams {
            from_external: mimo26f_bind!(c10_cuda, "_ZN3c104cuda21getStreamFromExternalEP11CUstream_sta", C10FromExternal),
            set_current: mimo26f_bind!(c10_cuda, "_ZN3c104cuda20setCurrentCUDAStreamENS0_10CUDAStreamE", C10SetCurrent),
            get_current: mimo26f_bind!(c10_cuda, "_ZN3c104cuda20getCurrentCUDAStreamEa", C10GetCurrent),
            handle: mimo26f_bind!(c10_cuda, "_ZNK3c104cuda10CUDAStream6streamEv", C10StreamHandle),
            get_flags: mimo26f_bind!(std::ptr::null_mut(), "cudaStreamGetFlags", StreamGetFlags),
        })
    }
}
type MoveErrFn = unsafe extern "C" fn(*mut *mut c_void);
type DecRefFn = unsafe extern "C" fn(*mut c_void) -> i32;
type GetGlobalFn = unsafe extern "C" fn(*const ByteArray, *mut *mut c_void) -> i32;
type FuncCallFn = unsafe extern "C" fn(*mut c_void, *mut Any, i32, *mut Any) -> i32;

#[repr(C)]
pub(super) struct ByteArray {
    pub(super) data: *const c_char,
    pub(super) size: usize,
}

pub(super) struct TvmFfi {
    set_stream: SetStreamFn,
    get_stream: EnvGetStreamFn,
    move_err: MoveErrFn,
    pub(super) dec_ref: DecRefFn,
    pub(super) call: FuncCallFn,
    pub(super) array: *mut c_void,
    pub(super) handle: *mut c_void,
}

impl TvmFfi {
    fn load(h: *mut c_void) -> Result<TvmFfi> {
        let get_global: GetGlobalFn = mimo26f_bind!(h, "TVMFFIFunctionGetGlobal", GetGlobalFn);
        let name = b"ffi.Array";
        let ba = ByteArray { data: name.as_ptr() as *const c_char, size: name.len() };
        let mut array = std::ptr::null_mut();
        if unsafe { get_global(&ba, &mut array) } != 0 || array.is_null() {
            return Err(err("TVM-FFI global ffi.Array not found"));
        }
        Ok(TvmFfi {
            set_stream: mimo26f_bind!(h, "TVMFFIEnvSetStream", SetStreamFn),
            get_stream: mimo26f_bind!(h, "TVMFFIEnvGetStream", EnvGetStreamFn),
            move_err: mimo26f_bind!(h, "TVMFFIErrorMoveFromRaised", MoveErrFn),
            dec_ref: mimo26f_bind!(h, "TVMFFIObjectDecRef", DecRefFn),
            call: mimo26f_bind!(h, "TVMFFIFunctionCall", FuncCallFn),
            array,
            handle: h,
        })
    }

    /// The raised error as "kind: message" (the error cell follows the 24-byte object header).
    pub(super) fn take_error(&self, what: &str) -> String {
        let mut e = std::ptr::null_mut();
        unsafe { (self.move_err)(&mut e) };
        if e.is_null() {
            return format!("{what} failed (no error raised)");
        }
        let cell = unsafe { &*((e as *const u8).add(24) as *const [ByteArray; 2]) };
        let text = |b: &ByteArray| {
            String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(b.data as *const u8, b.size) }).into_owned()
        };
        let msg = format!("{what}: {}: {}", text(&cell[0]), text(&cell[1]));
        unsafe { (self.dec_ref)(e) };
        msg
    }

    /// `ffi.Array(None, None)`.
    fn none_pair(&self) -> Result<Any> {
        let mut items = [Any::NONE, Any::NONE];
        let mut out = Any::NONE;
        if unsafe { (self.call)(self.array, items.as_mut_ptr(), 2, &mut out) } != 0 {
            return Err(err(self.take_error("ffi.Array(None, None)")));
        }
        Ok(out)
    }
}

// cuBLAS / cuBLASLt (the reference torch install's libraries).
type CublasCreate = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type CublasSetStream = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type CublasSetWorkspace = unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> i32;
type CublasSetMathMode = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type CublasGemmEx = unsafe extern "C" fn(
    *mut c_void, i32, i32, i32, i32, i32, *const c_void, *const c_void, i32, i32, *const c_void, i32, i32,
    *const c_void, *mut c_void, i32, i32, i32, i32,
) -> i32;
type LtCreate = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type LtDescCreate = unsafe extern "C" fn(*mut *mut c_void, i32, i32) -> i32;
type LtSetAttr = unsafe extern "C" fn(*mut c_void, i32, *const c_void, usize) -> i32;
type LtLayoutCreate = unsafe extern "C" fn(*mut *mut c_void, i32, u64, u64, i64) -> i32;
type LtPrefCreate = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type LtDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
type LtHeuristic = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, *mut HeuristicResult, *mut i32,
) -> i32;
type LtMatmul = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *const c_void, *const c_void, *mut c_void, *const c_void, *mut c_void, *const c_void,
    *const c_void, *mut c_void, *mut c_void, *mut c_void, *const [u64; 8], *mut c_void, usize, *mut c_void,
) -> i32;
type LtAlgoGet = unsafe extern "C" fn(*const [u64; 8], i32, *mut c_void, usize, *mut usize) -> i32;

/// `cublasLtMatmulHeuristicResult_t`.
#[repr(C)]
struct HeuristicResult {
    algo: [u64; 8],
    workspace_size: usize,
    state: i32,
    waves_count: f32,
    reserved: [i32; 4],
}

pub(super) const CUDA_R_32F: i32 = 0;
const CUDA_R_16BF: i32 = 14;
const CUBLAS_COMPUTE_32F: i32 = 68;
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;
const CUBLAS_DEFAULT_MATH: i32 = 0;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: i32 = 99;
const LT_DESC_TRANSA: i32 = 3;
const LT_DESC_TRANSB: i32 = 4;
const LT_PREF_MAX_WORKSPACE: i32 = 1;
const LT_PREF_MIN_ALIGN_A: i32 = 5;
const LT_PREF_MIN_ALIGN_B: i32 = 6;
const LT_PREF_MIN_ALIGN_C: i32 = 7;
const LT_PREF_MIN_ALIGN_D: i32 = 8;
const LT_ALGO_ID: i32 = 0;
const LT_ALGO_TILE_ID: i32 = 1;
const LT_ALGO_SPLITK: i32 = 2;
const LT_ALGO_STAGES_ID: i32 = 6;

struct Blas {
    handle: *mut c_void,
    set_stream: CublasSetStream,
    set_workspace: CublasSetWorkspace,
    set_math: CublasSetMathMode,
    gemm_ex: CublasGemmEx,
    lt: *mut c_void,
    desc_create: LtDescCreate,
    desc_set: LtSetAttr,
    desc_destroy: LtDestroy,
    layout_create: LtLayoutCreate,
    layout_destroy: LtDestroy,
    pref_create: LtPrefCreate,
    pref_set: LtSetAttr,
    pref_destroy: LtDestroy,
    heuristic: LtHeuristic,
    matmul: LtMatmul,
    algo_get: LtAlgoGet,
}

fn blas_ok(rc: i32, what: &str) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(err(format!("{what}: cuBLAS status {rc}")))
    }
}

/// The CUDA device.
pub struct CudaDevice {
    pub(super) device_id: i32,
    pub(super) stream: Stream,
    bufs: Vec<DeviceBuf>,
    /// The step pool, its chunks, and whether its blocks are filled when handed out.
    pool: Option<StepPool>,
    pool_chunks: Vec<DeviceBuf>,
    pool_fill: bool,
    pub(super) tvm: TvmFfi,
    entries: HashMap<Entry, SafeCall>,
    blas: Blas,
    workspace: Option<DeviceBuf>,
    /// The S2 runtime (NCCL, the custom all-reduce plane, the router module); None on an S1 kit.
    pub(super) s2: Option<S2State>,
    s2_loaded: Option<S2Loaded>,
    /// The S3 runtime (the graph, its arena, the TGV module); None below an S3 kit.
    pub(super) s3: Option<S3State>,
    pub(super) s3_loaded: Option<S3Loaded>,
    /// The S4 runtime (the custom all-reduce's symmetric allocation and multicast object, the torch sampler
    /// shim); None below an S4 kit.
    pub(super) s4_loaded: Option<super::cuda_s4::S4Loaded>,
    pub(super) s4_symmetric: Option<super::cuda_s4::Symmetric>,
    torch: TorchStreams,
    /// The stream check of [`CudaDevice::open`] (see [`CudaDevice::check_streams`]).
    streams: serde_json::Value,
    /// The row sampler ([`Device::bind_row_sampler`]).
    row_sampler: Option<crate::mimo::sampler::DeviceSampler>,
    /// The zeroed `row_states` of [`Device::top_k_renorm`] and the rows it is sized for (made on first use).
    renorm_states: Option<(DeviceBuf, usize)>,
    /// The MTP draft graph's Triton kernels (an S5 kit with `mtp_triton`).
    pub(super) mtp_triton: Option<super::cuda_s2::MtpTriton>,
    /// torch's private pool for the captured torch ops ([`Device::torch_capture_pool`]); `[0, 0]` until made.
    torch_pool: [u64; 2],
    torch_pool_open: bool,
    /// The timing marks ([`Device::timing_mark`]) and the memset pad's buffer (made on first use).
    timing: Vec<Event>,
    pad_scratch: Option<DeviceBuf>,
}

/// Everything the device backend loads from a kit, resolved but not yet called.
struct Loaded {
    tvm: TvmFfi,
    torch: TorchStreams,
    entries: HashMap<Entry, SafeCall>,
    init: SafeCall,
    blas_create: CublasCreate,
    lt_create: LtCreate,
    blas: Blas,
    s2: Option<S2Loaded>,
    s3: Option<S3Loaded>,
    s4: Option<super::cuda_s4::S4Loaded>,
    /// The libraries opened, in order, and the number of symbols resolved.
    opened: Vec<String>,
    symbols: usize,
}

/// Opens every library of the kit in the device backend's order and resolves every symbol it uses, with no
/// CUDA call: the preload list globally (cuBLASLt, cuBLAS, the preload files, TVM-FFI), each role's library
/// (the DeepGEMM runtime globally), the entry symbols, the DeepGEMM init symbol and the cuBLAS functions.
/// The only call made is TVM-FFI's global-function lookup of `ffi.Array` (host-side).
fn load(kit: &Kit) -> Result<Loaded> {
    let mut opened = Vec::new();
    let mut open_rec = |path: &Path, global: bool| -> Result<*mut c_void> {
        let h = open(path, global)?;
        opened.push(path.display().to_string());
        Ok(h)
    };
    let lt = open_rec(&kit.cublaslt.path, true)?;
    let cublas = open_rec(&kit.cublas.path, true)?;
    let mut c10_cuda = None;
    for f in &kit.preload {
        let h = open_rec(&f.path, true)?;
        if f.path.file_name().and_then(|n| n.to_str()) == Some("libc10_cuda.so") {
            c10_cuda = Some(h);
        }
    }
    // DeepGEMM's runtime calls Python's C API (its pybind11 module entry), so libpython must be in the process
    // already: in the kit's preload list, or preloaded by the launcher.
    if unsafe { dlsym(std::ptr::null_mut(), c"Py_IsInitialized".as_ptr()) }.is_null() {
        return Err(err("libpython3.12.so.1.0 is not loaded: install it on this host (package libpython3.12)"));
    }
    let torch = TorchStreams::load(c10_cuda.ok_or_else(|| err("the kit's preload list has no libc10_cuda.so (torch's current stream)"))?)?;
    let tvm = TvmFfi::load(open_rec(&kit.tvm_ffi.path, true)?)?;
    let mut entries = HashMap::new();
    let mut handles: HashMap<String, *mut c_void> = HashMap::new();
    for entry in Entry::of_stage(kit.stage) {
        let role = entry.role();
        let h = match handles.get(&role) {
            Some(&h) => h,
            None => {
                let h = open_rec(&kit.library(&role)?.path, role == "deepgemm")?;
                handles.insert(role.clone(), h);
                h
            }
        };
        let f = sym(h, entry.symbol())?;
        entries.insert(entry, unsafe { std::mem::transmute::<*mut c_void, SafeCall>(f) });
    }
    for entry in Entry::optional() {
        let role = entry.role();
        if let Ok(lib) = kit.library(&role) {
            let h = match handles.get(&role) {
                Some(&h) => h,
                None => {
                    let h = open_rec(&lib.path, false)?;
                    handles.insert(role.clone(), h);
                    h
                }
            };
            let f = sym(h, entry.symbol())?;
            entries.insert(entry, unsafe { std::mem::transmute::<*mut c_void, SafeCall>(f) });
        }
    }
    let dg = *handles.get("deepgemm").ok_or_else(|| err("no entry uses the deepgemm role"))?;
    let init = unsafe { std::mem::transmute::<*mut c_void, SafeCall>(sym(dg, b"__tvm_ffi_init\0")?) };
    let blas = Blas {
        handle: std::ptr::null_mut(),
        set_stream: mimo26f_bind!(cublas, "cublasSetStream_v2", CublasSetStream),
        set_workspace: mimo26f_bind!(cublas, "cublasSetWorkspace_v2", CublasSetWorkspace),
        set_math: mimo26f_bind!(cublas, "cublasSetMathMode", CublasSetMathMode),
        gemm_ex: mimo26f_bind!(cublas, "cublasGemmEx", CublasGemmEx),
        lt: std::ptr::null_mut(),
        desc_create: mimo26f_bind!(lt, "cublasLtMatmulDescCreate", LtDescCreate),
        desc_set: mimo26f_bind!(lt, "cublasLtMatmulDescSetAttribute", LtSetAttr),
        desc_destroy: mimo26f_bind!(lt, "cublasLtMatmulDescDestroy", LtDestroy),
        layout_create: mimo26f_bind!(lt, "cublasLtMatrixLayoutCreate", LtLayoutCreate),
        layout_destroy: mimo26f_bind!(lt, "cublasLtMatrixLayoutDestroy", LtDestroy),
        pref_create: mimo26f_bind!(lt, "cublasLtMatmulPreferenceCreate", LtPrefCreate),
        pref_set: mimo26f_bind!(lt, "cublasLtMatmulPreferenceSetAttribute", LtSetAttr),
        pref_destroy: mimo26f_bind!(lt, "cublasLtMatmulPreferenceDestroy", LtDestroy),
        heuristic: mimo26f_bind!(lt, "cublasLtMatmulAlgoGetHeuristic", LtHeuristic),
        matmul: mimo26f_bind!(lt, "cublasLtMatmul", LtMatmul),
        algo_get: mimo26f_bind!(lt, "cublasLtMatmulAlgoConfigGetAttribute", LtAlgoGet),
    };
    // TVM-FFI 6, the entries, the init symbol, cuBLAS 5 and cuBLASLt 12 (both create functions included),
    // torch's 4 current-stream functions and cudaStreamGetFlags.
    let mut symbols = 6 + entries.len() + 1 + 5 + 12 + 5;
    let s2 = if kit.stage.multi_rank() {
        let fused = *handles.get("fused_moe").ok_or_else(|| err("no entry uses the fused_moe role"))?;
        let comm_reg = *entries.get(&Entry::RegisterCommunicator).ok_or_else(|| err("register_communicator not loaded"))?;
        let l = super::cuda_s2::load_s2(kit, &tvm, fused, comm_reg, &mut open_rec)?;
        symbols += l.symbols;
        Some(l)
    } else {
        None
    };
    let s3 = if kit.stage.decodes() {
        let l = super::cuda_s3::load_s3(kit, &mut open_rec)?;
        symbols += l.symbols;
        Some(l)
    } else {
        None
    };
    let s4 = if kit.stage.samples() {
        let l = super::cuda_s4::load_s4(kit, &mut open_rec)?;
        symbols += l.symbols;
        Some(l)
    } else {
        None
    };
    Ok(Loaded {
        tvm,
        torch,
        entries,
        init,
        blas_create: mimo26f_bind!(cublas, "cublasCreate_v2", CublasCreate),
        lt_create: mimo26f_bind!(lt, "cublasLtCreate", LtCreate),
        blas,
        s2,
        s3,
        s4,
        opened,
        symbols,
    })
}

/// Refuses, for the rest of this process, to start another program: the launcher's compiler-refusal guard
/// (`native/guard/no_compile.c`), when it is preloaded, installs a seccomp filter on every thread. Every kernel is
/// precompiled; the one command the DeepGEMM runtime issues (`nvcc --version`) the guard answers itself. Returns
/// whether the guard is there (a GPU check's kit layout has none).
pub fn refuse_compilers() -> Result<bool> {
    let f = unsafe { dlsym(std::ptr::null_mut(), c"r5_refuse_compiler_processes".as_ptr()) };
    if f.is_null() {
        return Ok(false);
    }
    let f = unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(f) };
    match unsafe { f() } {
        0 => Ok(true),
        rc => Err(err(format!("the compiler-refusal guard's filter was not installed ({rc}): {}", std::io::Error::last_os_error()))),
    }
}

/// The compiler-refusal guard's counters when it is preloaded (`None` otherwise): `nvcc --version` answers, the
/// symbol lists it served, the commands it refused and the rows of its table.
pub fn guard_counts() -> Option<serde_json::Value> {
    let count = |name: &CStr| -> Option<u64> {
        let f = unsafe { dlsym(std::ptr::null_mut(), name.as_ptr()) };
        if f.is_null() {
            return None;
        }
        let f = unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(f) };
        Some(u64::from(unsafe { f() }))
    };
    let filter = unsafe { dlsym(std::ptr::null_mut(), c"r5_refuse_compiler_processes".as_ptr()) };
    if filter.is_null() {
        return None;
    }
    Some(serde_json::json!({
        "nvcc_versions_served": count(c"r5_nvcc_versions_served"),
        "symbols_served": count(c"r5_cuobjdump_symbols_served"),
        "commands_denied": count(c"r5_nonversion_commands_denied"),
        "table_rows": count(c"r5_guard_table_rows"),
    }))
}

/// The load-only check of a kit: verifies every file against its sha256, then loads everything the device
/// backend loads (see [`load`]) without touching a GPU. Returns the libraries opened, in order, and the number
/// of symbols resolved; any dlopen or dlsym failure is the error.
pub fn load_check(kit: &Kit) -> Result<(Vec<String>, usize)> {
    kit.verify()?;
    let l = load(kit)?;
    Ok((l.opened, l.symbols))
}

impl CudaDevice {
    /// Verifies the kit, loads it, initialises the DeepGEMM runtime and cuBLAS on `device_id`.
    pub fn open(kit: &Kit, device_id: i32) -> Result<CudaDevice> {
        kit.verify()?;
        set_device(device_id).map_err(|e| err(format!("cudaSetDevice({device_id}): {e}")))?;
        let cache = std::env::var_os("DG_JIT_CACHE_DIR").ok_or_else(|| err("DG_JIT_CACHE_DIR is not set"))?;
        if Path::new(&cache) != kit.deepgemm_cache {
            return Err(err("DG_JIT_CACHE_DIR is not the kit's DeepGEMM AOT cache"));
        }
        let Loaded { tvm, torch, entries, init, blas_create, lt_create, mut blas, s2: s2_loaded, s3: s3_loaded, s4: s4_loaded, .. } = load(kit)?;
        // DeepGEMM runtime: init(package, cuda_home) before the first GEMM.
        let package = CString::new(kit.deepgemm_package.to_str().ok_or_else(|| err("package path"))?).map_err(|_| err("NUL"))?;
        let cuda = CString::new(kit.cuda_home.to_str().ok_or_else(|| err("cuda path"))?).map_err(|_| err("NUL"))?;
        let args = [
            Any { type_index: TI_RAW_STR, pad: 0, value: package.as_ptr() as u64 },
            Any { type_index: TI_RAW_STR, pad: 0, value: cuda.as_ptr() as u64 },
        ];
        let mut out = Any::NONE;
        if unsafe { init(std::ptr::null_mut(), args.as_ptr(), 2, &mut out) } != 0 {
            return Err(err(tvm.take_error("DeepGEMM init")));
        }
        blas_ok(unsafe { blas_create(&mut blas.handle) }, "cublasCreate")?;
        blas_ok(unsafe { lt_create(&mut blas.lt) }, "cublasLtCreate")?;
        let plan = ENGINE_STREAMS;
        let stream = if plan.nonblocking {
            Stream::new_nonblocking().map_err(|e| err(format!("cudaStreamCreateWithFlags(cudaStreamNonBlocking): {e}")))?
        } else {
            Stream::per_thread()
        };
        let mut dev = CudaDevice {
            device_id,
            stream,
            bufs: Vec::new(),
            pool: None,
            pool_chunks: Vec::new(),
            pool_fill: false,
            tvm,
            entries,
            blas,
            workspace: None,
            s2: None,
            s2_loaded,
            s3: None,
            s3_loaded,
            s4_loaded,
            s4_symmetric: None,
            torch,
            streams: serde_json::Value::Null,
            row_sampler: None,
            renorm_states: None,
            mtp_triton: None,
            torch_pool: [0, 0],
            torch_pool_open: false,
            timing: Vec::new(),
            pad_scratch: None,
        };
        if plan.tvm_ffi_env {
            let mut prev = std::ptr::null_mut();
            if unsafe { (dev.tvm.set_stream)(DL_CUDA, device_id, dev.stream.as_raw(), &mut prev) } != 0 {
                return Err(err(dev.tvm.take_error("TVMFFIEnvSetStream")));
            }
        }
        if plan.torch_current {
            // torch.cuda.stream(s) for an external stream: c10::cuda::setCurrentCUDAStream(
            // c10::cuda::getStreamFromExternal(s, device)).
            let index = i8::try_from(device_id).map_err(|_| err("device index"))?;
            let c10 = unsafe { (dev.torch.from_external)(dev.stream.as_raw(), index) };
            unsafe { (dev.torch.set_current)(c10) };
        }
        dev.streams = dev.check_streams()?;
        if let Some(l) = dev.s2_loaded.take() {
            let state = super::cuda_s2::open_s2(&dev, &l)?;
            dev.s2 = Some(state);
            dev.s2_loaded = Some(l);
        }
        if let Some(l) = dev.s3_loaded.as_ref() {
            dev.s3 = Some(super::cuda_s3::open_s3(l, device_id)?);
        }
        if let Some(m) = kit.mtp.as_ref() {
            dev.mtp_triton = Some(super::cuda_s2::open_mtp_triton(&dev, m)?);
        }
        dev.sync()?;
        Ok(dev)
    }

    pub(super) fn s2_loaded(&self) -> Result<&S2Loaded> {
        self.s2_loaded.as_ref().ok_or_else(|| err("the kit is not an S2 kit"))
    }

    /// Calls `entry` and returns its result `Any` (owned by the caller: an object must be released with
    /// [`CudaDevice::release`]). Array and owned-tensor arguments become TVM-FFI objects for the call.
    pub(super) fn call_any(&mut self, entry: Entry, frame: &mut Frame) -> Result<Any> {
        let f = *self.entries.get(&entry).ok_or_else(|| err(format!("{} not loaded", entry.role())))?;
        let mut made = Vec::new();
        let built = (|| -> Result<()> {
            for a in frame.args.iter_mut() {
                let obj = match a {
                    Arg::IntArray(v) => {
                        let items: Vec<Any> = v.iter().map(|&x| Any { type_index: super::ffi::TI_INT, pad: 0, value: x as u64 }).collect();
                        Some(super::cuda_s2::ffi_array(&self.tvm, &items)?)
                    }
                    Arg::EmptyArray => Some(super::cuda_s2::ffi_array(&self.tvm, &[])?),
                    Arg::OwnedTensor(t) => Some(super::cuda_s2::tensor_object(self.s2_loaded()?, t, self.device_id)?),
                    _ => None,
                };
                if let Some(o) = obj {
                    made.push(o);
                    *a = Arg::Prebuilt(o);
                }
            }
            Ok(())
        })();
        let result = built.and_then(|_| {
            let pair = if frame.args.iter().any(|a| matches!(a, Arg::NonePair)) { Some(self.tvm.none_pair()?) } else { None };
            let anys = frame.marshal(self.device_id, pair).to_vec();
            let mut result = Any { type_index: TI_NONE, pad: 0, value: 0 };
            let rc = unsafe { f(std::ptr::null_mut(), anys.as_ptr(), anys.len() as i32, &mut result) };
            if let Some(p) = pair {
                self.release(p);
            }
            if rc != 0 {
                return Err(err(self.tvm.take_error(&entry.role())));
            }
            Ok(result)
        });
        for o in made {
            self.release(o);
        }
        result
    }

    /// Drops one reference of an object `Any` (no-op for plain values).
    pub(super) fn release(&self, a: Any) {
        if a.type_index >= TI_STATIC_OBJECT_BEGIN {
            unsafe { (self.tvm.dec_ref)(a.value as *mut c_void) };
        }
    }

    /// The raw stream handle every launch uses.
    pub(super) fn raw_stream(&self) -> *mut c_void {
        self.stream.as_raw()
    }

    /// Reads back, from the libraries themselves, the stream each way of finding one gives: the device's
    /// stream must be non-blocking, TVM-FFI's environment stream of the device and torch's current stream
    /// of the device must be it. Refuses otherwise. The environment allocator allocates on TVM-FFI's
    /// environment stream, so it is on the device's stream exactly when that one is.
    pub(super) fn check_streams(&self) -> Result<serde_json::Value> {
        let raw = self.raw_stream();
        let mut flags = u32::MAX;
        let rc = unsafe { (self.torch.get_flags)(raw, &mut flags) };
        if rc != 0 {
            return Err(err(format!("cudaStreamGetFlags: error {rc}")));
        }
        let env = unsafe { (self.tvm.get_stream)(DL_CUDA, self.device_id) };
        let index = i8::try_from(self.device_id).map_err(|_| err("device index"))?;
        let current = unsafe { (self.torch.get_current)(index) };
        let torch = unsafe { (self.torch.handle)(&current) };
        // The DeepGEMM runtime asks for the current device's stream (index -1).
        let current_default = unsafe { (self.torch.get_current)(-1) };
        let torch_default = unsafe { (self.torch.handle)(&current_default) };
        // The sampler shim's view of torch's current stream (the same c10 as the engine's, through its own
        // link): the stream its ATen ops and torch's caching allocator use.
        let sampler = match &self.s4_loaded {
            Some(l) => Some(l.sampler.current_stream(self.device_id)?),
            None => None,
        };
        let mut report = serde_json::json!({
            "nonblocking": flags & STREAM_NON_BLOCKING != 0,
            "flags": flags,
            "tvm_ffi_env_is_device": env == raw,
            "torch_current_is_device": torch == raw && torch_default == raw,
            "allocator_is_device": env == raw,
        });
        if let Some(s) = sampler {
            report["sampler_torch_current_is_device"] = serde_json::json!(s == raw);
        }
        if flags & STREAM_NON_BLOCKING == 0 || env != raw || torch != raw || torch_default != raw || sampler.is_some_and(|s| s != raw) {
            return Err(err(format!("the device's streams are not set up: {report}")));
        }
        Ok(report)
    }

    fn workspace(&mut self, bytes: usize) -> Result<*mut c_void> {
        if self.workspace.as_ref().map(|w| w.bytes()) != Some(bytes) {
            if self.capturing() {
                return Err(err("the cuBLAS workspace would be reallocated inside the graph capture"));
            }
            self.workspace = Some(DeviceBuf::alloc(bytes).map_err(|e| err(format!("workspace: {e}")))?);
        }
        Ok(self.workspace.as_mut().expect("allocated").ptr_mut())
    }
}

/// The cuBLAS / cuBLASLt arguments [`Device::gemm_bf16`] passes for `g`, as numbers (the enum values this
/// file passes), for the call log the host check holds against the cuBLAS headers and the reference run's
/// cuBLAS logs.
pub fn blas_call_desc(g: &BlasGemm) -> serde_json::Value {
    use serde_json::json;
    let c_type = match g.out {
        BlasOut::Bf16 => CUDA_R_16BF,
        BlasOut::F32 => CUDA_R_32F,
    };
    match g.path {
        BlasPath::GemmEx => json!({"api": "cublasGemmEx", "transa": CUBLAS_OP_T, "transb": CUBLAS_OP_N, "m": g.m, "n": g.n,
                                   "k": g.k, "Atype": CUDA_R_16BF, "lda": g.lda, "Btype": CUDA_R_16BF, "ldb": g.ldb,
                                   "Ctype": c_type, "ldc": g.ldc, "computeType": CUBLAS_COMPUTE_32F,
                                   "algo": CUBLAS_GEMM_DEFAULT_TENSOR_OP, "math_mode": CUBLAS_DEFAULT_MATH,
                                   "alpha": 1.0, "beta": 0.0, "workspace_bytes": g.workspace_bytes}),
        BlasPath::Lt => json!({"api": "cublasLtMatmul", "computeType": CUBLAS_COMPUTE_32F, "scaleType": CUDA_R_32F,
                               "transa": CUBLAS_OP_T, "transb": CUBLAS_OP_N,
                               "Adesc": {"type": CUDA_R_16BF, "rows": g.k, "cols": g.m, "ld": g.lda},
                               "Bdesc": {"type": CUDA_R_16BF, "rows": g.k, "cols": g.n, "ld": g.ldb},
                               "Cdesc": {"type": c_type, "rows": g.m, "cols": g.n, "ld": g.ldc},
                               "Ddesc": {"type": c_type, "rows": g.m, "cols": g.n, "ld": g.ldc},
                               "alpha": 1.0, "beta": 0.0, "max_workspace_bytes": g.workspace_bytes}),
    }
}

/// Device memory for the step pool, kept in `chunks`.
fn pool_chunk(chunks: &mut Vec<DeviceBuf>, bytes: usize) -> Result<DevPtr> {
    let mut b = DeviceBuf::alloc(bytes).map_err(|e| err(format!("cudaMalloc({bytes}) for the step pool: {e}")))?;
    let p = b.ptr_mut() as DevPtr;
    if !p.is_multiple_of(POOL_ALIGN as u64) {
        return Err(err(format!("cudaMalloc returned {p:#x}, which is not on a {POOL_ALIGN}-byte boundary")));
    }
    chunks.push(b);
    Ok(p)
}

/// The environment allocator's allocations so far, and the nanoseconds they and their frees took.
pub fn env_allocations() -> (u64, u64, u64) {
    super::cuda_s2::env_allocations()
}

impl CudaDevice {
    /// A block of the step pool.
    fn pool_alloc(&mut self, bytes: usize) -> Result<DevPtr> {
        let pool = self.pool.as_mut().ok_or_else(|| err("no step pool"))?;
        let chunks = &mut self.pool_chunks;
        let p = pool.take_or_grow(bytes, |len| pool_chunk(chunks, len))?;
        if self.pool_fill {
            super::cuda_s2::memset(self, p, 0xff, StepPool::rounded(bytes))?;
        }
        Ok(p)
    }
}

impl Device for CudaDevice {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn alloc(&mut self, bytes: usize) -> Result<DevPtr> {
        if self.capturing() {
            return self.arena_alloc(bytes);
        }
        if self.pool.is_some() {
            return self.pool_alloc(bytes);
        }
        let mut b = DeviceBuf::alloc(bytes).map_err(|e| err(format!("cudaMalloc({bytes}): {e}")))?;
        let p = b.ptr_mut() as DevPtr;
        if !p.is_multiple_of(256) {
            return Err(err("cudaMalloc returned a pointer that is not 256-byte aligned"));
        }
        self.bufs.push(b);
        Ok(p)
    }

    fn upload(&mut self, dst: DevPtr, data: &[u8]) -> Result<()> {
        if self.capturing() {
            return Err(err("upload inside the graph capture"));
        }
        // The copy runs on the per-thread stream and waits for itself; the device's stream is non-blocking,
        // so every earlier launch is waited for first.
        self.sync()?;
        let mut view = DeviceBuf::from_dev_ptr(dst as *mut c_void, data.len());
        view.write(0, data).map_err(|e| err(format!("upload: {e}")))
    }

    fn download(&mut self, src: DevPtr, out: &mut [u8]) -> Result<()> {
        if self.capturing() {
            return Err(err("download inside the graph capture"));
        }
        self.sync()?;
        let view = DeviceBuf::from_dev_ptr(src as *mut c_void, out.len());
        view.read(0, out).map_err(|e| err(format!("download: {e}")))
    }

    fn copy_2d(&mut self, dst: DevPtr, dst_pitch: usize, src: DevPtr, src_pitch: usize, width: usize, rows: usize) -> Result<()> {
        unsafe { d2d_2d_async(&self.stream, dst as *mut c_void, dst_pitch, src as *const c_void, src_pitch, width, rows) }
            .map_err(|e| err(format!("copy: {e}")))
    }

    fn call(&mut self, entry: Entry, frame: &mut Frame) -> Result<()> {
        let result = self.call_any(entry, frame)?;
        self.release(result);
        Ok(())
    }

    fn v_scale(&mut self, src: DevPtr, src_stride: usize, dst: DevPtr, rows: usize, cols: usize) -> Result<()> {
        unsafe { mimo26f_kernels::mimo26f::v_scale::v_scale(self.stream.as_raw(), src, src_stride as i64, dst, rows as i64, cols as i64) }
            .map_err(err)
    }

    fn gemm_bf16(&mut self, g: &BlasGemm) -> Result<BlasReport> {
        let ws = self.workspace(g.workspace_bytes)?;
        let b = &self.blas;
        let (alpha, beta) = (1.0f32, 0.0f32);
        let stream = self.stream.as_raw();
        let c_type = match g.out {
            BlasOut::Bf16 => CUDA_R_16BF,
            BlasOut::F32 => CUDA_R_32F,
        };
        match g.path {
            BlasPath::GemmEx => {
                // at::cuda::blas::gemm_internal_cublas<at::BFloat16>: the handle carries torch's workspace,
                // default math mode, cublasGemmEx with CUBLAS_COMPUTE_32F and the default tensor-op algorithm.
                blas_ok(unsafe { (b.set_stream)(b.handle, stream) }, "cublasSetStream")?;
                blas_ok(unsafe { (b.set_workspace)(b.handle, ws, g.workspace_bytes) }, "cublasSetWorkspace")?;
                blas_ok(unsafe { (b.set_math)(b.handle, CUBLAS_DEFAULT_MATH) }, "cublasSetMathMode")?;
                blas_ok(
                    unsafe {
                        (b.gemm_ex)(
                            b.handle,
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            g.m,
                            g.n,
                            g.k,
                            &alpha as *const f32 as *const c_void,
                            g.a as *const c_void,
                            CUDA_R_16BF,
                            g.lda,
                            g.b as *const c_void,
                            CUDA_R_16BF,
                            g.ldb,
                            &beta as *const f32 as *const c_void,
                            g.c as *mut c_void,
                            c_type,
                            g.ldc,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                        )
                    },
                    "cublasGemmEx",
                )?;
                blas_ok(unsafe { (b.set_math)(b.handle, CUBLAS_DEFAULT_MATH) }, "cublasSetMathMode")?;
                Ok(BlasReport::default())
            }
            BlasPath::Lt => {
                // at::cuda::blas::gemm_internal_cublaslt<at::BFloat16>: fp32 compute and scale, TRANSA/TRANSB,
                // layouts (bf16, rows, cols, ld) with the transposed operand's rows and columns swapped, one
                // heuristic result under the workspace limit and torch's pointer alignments.
                let mut desc = std::ptr::null_mut();
                blas_ok(unsafe { (b.desc_create)(&mut desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) }, "MatmulDescCreate")?;
                let set_i32 = |attr: i32, v: i32| unsafe { (b.desc_set)(desc, attr, &v as *const i32 as *const c_void, 4) };
                blas_ok(set_i32(LT_DESC_TRANSA, CUBLAS_OP_T), "TRANSA")?;
                blas_ok(set_i32(LT_DESC_TRANSB, CUBLAS_OP_N), "TRANSB")?;
                let layout = |ty: i32, rows: i32, cols: i32, ld: i32| -> Result<*mut c_void> {
                    let mut l = std::ptr::null_mut();
                    blas_ok(unsafe { (b.layout_create)(&mut l, ty, rows as u64, cols as u64, ld as i64) }, "LayoutCreate")?;
                    Ok(l)
                };
                let a_desc = layout(CUDA_R_16BF, g.k, g.m, g.lda)?;
                let b_desc = layout(CUDA_R_16BF, g.k, g.n, g.ldb)?;
                let c_desc = layout(c_type, g.m, g.n, g.ldc)?;
                let mut pref = std::ptr::null_mut();
                blas_ok(unsafe { (b.pref_create)(&mut pref) }, "PreferenceCreate")?;
                let ws_bytes = g.workspace_bytes as u64;
                blas_ok(unsafe { (b.pref_set)(pref, LT_PREF_MAX_WORKSPACE, &ws_bytes as *const u64 as *const c_void, 8) }, "MAX_WORKSPACE")?;
                for (attr, p) in [(LT_PREF_MIN_ALIGN_A, g.a), (LT_PREF_MIN_ALIGN_B, g.b), (LT_PREF_MIN_ALIGN_C, g.c), (LT_PREF_MIN_ALIGN_D, g.c)] {
                    let al = torch_alignment(p);
                    blas_ok(unsafe { (b.pref_set)(pref, attr, &al as *const u32 as *const c_void, 4) }, "MIN_ALIGNMENT")?;
                }
                let mut result = HeuristicResult { algo: [0; 8], workspace_size: 0, state: 0, waves_count: 0.0, reserved: [0; 4] };
                let mut returned = 0i32;
                blas_ok(
                    unsafe { (b.heuristic)(b.lt, desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &mut result, &mut returned) },
                    "AlgoGetHeuristic",
                )?;
                if returned < 1 {
                    return Err(err("cuBLASLt returned no algorithm"));
                }
                blas_ok(
                    unsafe {
                        (b.matmul)(
                            b.lt,
                            desc,
                            &alpha as *const f32 as *const c_void,
                            g.a as *const c_void,
                            a_desc,
                            g.b as *const c_void,
                            b_desc,
                            &beta as *const f32 as *const c_void,
                            g.c as *const c_void,
                            c_desc,
                            g.c as *mut c_void,
                            c_desc,
                            &result.algo,
                            ws,
                            g.workspace_bytes,
                            stream,
                        )
                    },
                    "cublasLtMatmul",
                )?;
                let get = |attr: i32| -> i32 {
                    let mut v = 0i32;
                    let mut written = 0usize;
                    unsafe { (b.algo_get)(&result.algo, attr, &mut v as *mut i32 as *mut c_void, 4, &mut written) };
                    v
                };
                let report = BlasReport {
                    algo_id: get(LT_ALGO_ID),
                    tile_id: get(LT_ALGO_TILE_ID),
                    splitk: get(LT_ALGO_SPLITK),
                    stages_id: get(LT_ALGO_STAGES_ID),
                    workspace_needed: result.workspace_size as u64,
                };
                unsafe {
                    (b.pref_destroy)(pref);
                    (b.layout_destroy)(a_desc);
                    (b.layout_destroy)(b_desc);
                    (b.layout_destroy)(c_desc);
                    (b.desc_destroy)(desc);
                }
                Ok(report)
            }
        }
    }

    fn sync(&mut self) -> Result<()> {
        if self.capturing() {
            return Err(err("host sync inside the graph capture"));
        }
        let ev = Event::new_disable_timing().map_err(|e| err(format!("event: {e}")))?;
        ev.record(&self.stream).map_err(|e| err(format!("event record: {e}")))?;
        ev.sync().map_err(|e| err(format!("event sync: {e}")))
    }

    fn memset_zero(&mut self, dst: DevPtr, bytes: usize) -> Result<()> {
        super::cuda_s2::memset(self, dst, 0, bytes)
    }

    fn router_topk(&mut self, r: &RouterLaunch) -> Result<()> {
        super::cuda_s2::router_topk(self, r)
    }

    fn draft_graph_kernels(&self) -> bool {
        self.mtp_triton.is_some() && self.s4_loaded.is_some()
    }

    /// The host tier's pools pinned now, with the copies between them and the KV pools `regions` on two side
    /// streams ordered against this device's stream ([`super::host_tier::CudaCopier`]).
    fn host_copier(&mut self, regions: &super::host_tier::HostRegions, ga_pages: u32, swa_units: u32, mtp: bool) -> std::result::Result<super::host_tier::AnyCopier, super::host_tier::CopierError> {
        let copier = super::host_tier::CudaCopier::new(regions.clone(), self.raw_stream(), ga_pages, swa_units, mtp)?;
        Ok(super::host_tier::AnyCopier::new(copier))
    }

    fn mtp_rotate(&mut self, r: &super::RotateLaunch) -> Result<()> {
        super::cuda_s2::mtp_rotate(self, r)
    }

    fn mtp_fill(&mut self, f: &super::FillLaunch) -> Result<()> {
        if self.capturing() {
            return Err(err("the draft-extend prepare inside the graph capture"));
        }
        super::cuda_s2::mtp_fill(self, f)
    }

    fn embed_rows(&mut self, table: DevPtr, vocab: usize, ids: DevPtr, rows: usize, clamped: DevPtr, out: DevPtr) -> Result<()> {
        if rows == 0 {
            return Err(err("the draft embedding on no rows"));
        }
        if self.capturing() && !self.torch_pool_open {
            return Err(err("a torch op captured outside the torch capture pool"));
        }
        let l = self.s4_loaded.as_ref().ok_or_else(|| err("the draft embedding needs an S4 kit"))?;
        l.sampler.embed_rows(table, vocab, crate::mimo::layer0::HIDDEN, ids, rows, self.device_id, clamped, out)
    }

    fn draft_top1_rows(&mut self, logits: DevPtr, rows: usize, vocab: usize, select: DevPtr, n: usize, picked: DevPtr, probs: DevPtr, p: DevPtr, index: DevPtr) -> Result<()> {
        if n == 0 || n > rows {
            return Err(err(format!("the draft token of {n} of {rows} rows")));
        }
        if self.capturing() && !self.torch_pool_open {
            return Err(err("a torch op captured outside the torch capture pool"));
        }
        let l = self.s4_loaded.as_ref().ok_or_else(|| err("the draft token needs an S4 kit"))?;
        l.sampler.draft_top1_rows(logits, rows, vocab, select, n, self.device_id, picked, probs, p, index)
    }

    fn torch_capture_pool(&mut self, begin: bool) -> Result<()> {
        if !self.capturing() {
            return Err(err("the torch capture pool outside a capture"));
        }
        if begin == self.torch_pool_open {
            return Err(err(if begin { "the torch capture pool is open already" } else { "the torch capture pool is not open" }));
        }
        let stream = self.raw_stream();
        let l = self.s4_loaded.as_ref().ok_or_else(|| err("the torch capture pool needs an S4 kit"))?;
        if begin {
            l.sampler.capture_pool_begin(self.device_id, stream, &mut self.torch_pool)?;
        } else {
            l.sampler.capture_pool_end(self.device_id, &self.torch_pool)?;
        }
        self.torch_pool_open = begin;
        Ok(())
    }

    fn tgv_oproj(&mut self, a: DevPtr, w: DevPtr, c: DevPtr, m: usize) -> Result<()> {
        self.s3_tgv(a, w, c, m)
    }

    fn begin_capture(&mut self) -> Result<()> {
        self.s3_begin_capture()
    }

    fn end_capture(&mut self) -> Result<()> {
        if self.torch_pool_open {
            return Err(err("end_capture with the torch capture pool open"));
        }
        self.s3_end_capture()
    }

    fn reserve_capture_arena(&mut self, bytes: usize) -> Result<()> {
        self.s3_reserve_arena(bytes)
    }

    fn replay(&mut self) -> Result<()> {
        self.s3_replay()
    }

    fn select_graph(&mut self, key: usize) -> Result<()> {
        self.s3_select(key)
    }

    fn graph_report(&self) -> serde_json::Value {
        let (peak, replays) = self.graph_stats();
        serde_json::json!({"device": "cuda", "capture_arena_peak_bytes": peak, "replays": replays, "graph_keys": self.graph_keys(),
                           "symmetric": super::cuda_s2::symmetric_report(self)})
    }

    fn streams_report(&self) -> serde_json::Value {
        let mut v = self.streams.clone();
        v["plan"] = ENGINE_STREAMS.to_json();
        v["allocator"] = super::cuda_s2::allocator_report();
        v
    }

    fn alloc_mark(&self) -> u64 {
        self.pool.as_ref().map_or(self.bufs.len() as u64, StepPool::mark)
    }

    fn release_to(&mut self, mark: u64) -> Result<()> {
        if self.capturing() {
            return Err(err("release inside the graph capture"));
        }
        self.sync()?;
        match self.pool.as_mut() {
            Some(p) => drop(p.release(mark, &[])),
            None => self.bufs.truncate(mark as usize),
        }
        Ok(())
    }

    fn recycle(&mut self, mark: u64, keep: &[DevPtr]) -> Result<()> {
        if !self.capturing() {
            if let Some(p) = self.pool.as_mut() {
                p.release(mark, keep);
            }
        }
        Ok(())
    }

    fn use_step_pool(&mut self, fill: bool) -> Result<usize> {
        if self.pool.is_some() || self.capturing() {
            return Err(err("the step pool is on already, or a capture runs"));
        }
        // The first chunk now, so that the memory left when the service is ready counts it.
        let mut p = StepPool::new();
        p.add_chunk(pool_chunk(&mut self.pool_chunks, FIRST_CHUNK)?, FIRST_CHUNK)?;
        let bytes = p.bytes();
        self.pool = Some(p);
        self.pool_fill = fill;
        super::cuda_s2::keep_env_memory(self.device_id, fill)?;
        Ok(bytes)
    }

    fn step_pool_report(&self) -> serde_json::Value {
        self.pool.as_ref().map_or(serde_json::Value::Null, |p| {
            let mut v = p.report();
            v["fill"] = self.pool_fill.into();
            v
        })
    }

    fn sample_greedy(&mut self, logits: DevPtr, vocab: usize) -> Result<Sampled> {
        if self.capturing() {
            return Err(err("the sampler inside the graph capture"));
        }
        let l = self.s4_loaded.as_ref().ok_or_else(|| err("the sampler needs an S4 kit"))?;
        l.sampler.greedy(logits, vocab, self.device_id)
    }

    fn sample_greedy_rows(&mut self, logits: DevPtr, rows: usize, vocab: usize) -> Result<Vec<Sampled>> {
        if self.capturing() {
            return Err(err("the sampler inside the graph capture"));
        }
        if rows == 0 {
            return Err(err("the batch sampler on no rows"));
        }
        let l = self.s4_loaded.as_ref().ok_or_else(|| err("the sampler needs an S4 kit"))?;
        l.sampler.greedy_rows(logits, rows, vocab, self.device_id)
    }

    fn rope_table(&mut self, rows: usize, dim: usize, theta: f64) -> Result<Vec<u16>> {
        let l = self.s4_loaded.as_ref().ok_or_else(|| err("the rotary table needs an S4 kit"))?;
        l.sampler.rope_table(rows, dim, theta, self.device_id)
    }

    fn bind_row_sampler(&mut self, rows: usize, slots: u32) -> Result<usize> {
        if self.row_sampler.is_some() {
            return Err(err("the row sampler is bound already"));
        }
        // The `min_p` rows' top-p renormalization, like the sampled verify's, is the competitor's module.
        if !self.entries.contains_key(&Entry::FiTopPRenorm) {
            return Err(err("the row sampler needs the kit's flashinfer_sampling library (the top-p renormalization)"));
        }
        let s = crate::mimo::sampler::DeviceSampler::new(rows, slots)?;
        let bytes = s.bytes();
        self.row_sampler = Some(s);
        Ok(bytes)
    }

    fn sample_rows(&mut self, logits: DevPtr, rows: usize, requests: &[crate::mimo::sampler::RowRequest]) -> Result<Vec<crate::mimo::sampler::RowDecision>> {
        use crate::mimo::sampler::{TOP_P_DETERMINISTIC, VOCAB};
        if self.capturing() {
            return Err(err("the row sampler inside the graph capture"));
        }
        let s = self.row_sampler.as_mut().ok_or_else(|| err("the row sampler is not bound"))?;
        let l = self.s4_loaded.as_ref().ok_or_else(|| err("the row sampler's softmax needs an S4 kit"))?;
        let f = *self.entries.get(&Entry::FiTopPRenorm).ok_or_else(|| err("flashinfer_sampling not loaded"))?;
        let (device, tvm) = (self.device_id, &self.tvm);
        // The kernels, the shim's ATen ops and the competitor's module (TVM-FFI's environment stream, which is
        // the device's) run on the device's stream (torch's current one), after the step's launches; the
        // sampler synchronizes it.
        let mut softmax = |logits: DevPtr, temperatures: DevPtr, rows: usize, probs: DevPtr| {
            l.sampler.temperature_softmax(logits, temperatures, rows, VOCAB as usize, device, probs)
        };
        let mut top_p = |probs: DevPtr, top_p: DevPtr, rows: usize, out: DevPtr, workspace: DevPtr, bytes: usize| {
            let args = super::accept::fi_top_p_args(probs, out, top_p, rows, VOCAB as usize, workspace, bytes, TOP_P_DETERMINISTIC);
            call_plain(tvm, f, Entry::FiTopPRenorm, device, args)
        };
        s.sample(&self.stream, logits, rows, requests, &mut softmax, &mut top_p)
    }

    fn edit_rows_f32(
        &mut self,
        logits: DevPtr,
        rows: usize,
        requests: &[crate::mimo::sampler::RowRequest],
        chains: &[crate::mimo::sampler::DraftPenalties],
    ) -> Result<()> {
        if self.capturing() {
            return Err(err("the verify's logit edits inside the graph capture"));
        }
        let s = self.row_sampler.as_mut().ok_or_else(|| err("the row sampler is not bound"))?;
        s.edit(&self.stream, logits, rows, requests, chains)
    }

    fn read_penalty_slot(&mut self, slot: u32) -> Result<crate::mimo::sampler::HostState> {
        if self.capturing() {
            return Err(err("a penalty slot read inside the graph capture"));
        }
        self.row_sampler.as_ref().ok_or_else(|| err("the row sampler is not bound"))?.read_slot(slot)
    }

    fn spec_logprobs(&mut self, l: &super::SpecLogprobs) -> Result<()> {
        if self.capturing() {
            return Err(err("the verify's logprobs inside the graph capture"));
        }
        let s = self.s4_loaded.as_ref().ok_or_else(|| err("the verify's logprobs need an S4 kit"))?;
        s.sampler.spec_logprobs(l, self.device_id)
    }

    fn widen_bf16(&mut self, src: DevPtr, dst: DevPtr, elems: usize) -> Result<()> {
        use mimo26f_sampling_cuda as ds;
        let n = u32::try_from(elems).map_err(|_| err("too many values to widen"))?;
        if n == 0 {
            return Ok(());
        }
        let raw = self.stream.as_raw();
        unsafe {
            ds::bf16_to_f32(
                raw,
                ds::Logits { data: src as *mut c_void, dtype: ds::Dtype::Bf16, rows: 1, vocab: n, row_stride: n },
                ds::Probs { data: dst as *mut f32, rows: 1, vocab: n },
            )
        }
        .map_err(|e| err(format!("widen: {e}")))
    }

    fn draft_top1(&mut self, logits: DevPtr, rows: usize, vocab: usize, probs: DevPtr, p: DevPtr, index: DevPtr) -> Result<()> {
        if rows == 0 {
            return Err(err("the draft token on no rows"));
        }
        let l = self.s4_loaded.as_ref().ok_or_else(|| err("the draft token needs an S4 kit"))?;
        l.sampler.draft_top1(logits, rows, vocab, self.device_id, probs, p, index)
    }

    fn argmax_f32(&mut self, logits: DevPtr, rows: usize, vocab: usize, index: DevPtr) -> Result<()> {
        if rows == 0 {
            return Err(err("the argmax on no rows"));
        }
        let l = self.s4_loaded.as_ref().ok_or_else(|| err("the argmax needs an S4 kit"))?;
        l.sampler.argmax_f32(logits, rows, vocab, self.device_id, index)
    }

    fn temperature_softmax(&mut self, logits: DevPtr, temperatures: DevPtr, rows: usize, vocab: usize, probs: DevPtr) -> Result<()> {
        if rows == 0 {
            return Err(err("the softmax on no rows"));
        }
        let l = self.s4_loaded.as_ref().ok_or_else(|| err("the softmax needs an S4 kit"))?;
        l.sampler.temperature_softmax(logits, temperatures, rows, vocab, self.device_id, probs)
    }

    fn top_k_renorm(&mut self, probs: DevPtr, rows: usize, vocab: usize, top_k: DevPtr, out: DevPtr) -> Result<()> {
        use mimo26f_sampling_cuda as ds;
        let (r, v) = (u32::try_from(rows).map_err(|_| err("rows"))?, u32::try_from(vocab).map_err(|_| err("vocab"))?);
        if self.renorm_states.as_ref().is_none_or(|(_, sized)| *sized < rows) {
            if self.capturing() {
                return Err(err("the top-k state would be allocated inside the graph capture"));
            }
            let bytes = ds::row_states_bytes(r).map_err(|e| err(format!("top-k state: {e}")))?;
            let mut buf = DeviceBuf::alloc(bytes.max(16)).map_err(|e| err(format!("top-k state: {e}")))?;
            buf.write(0, &vec![0u8; bytes.max(16)]).map_err(|e| err(format!("top-k state: {e}")))?;
            self.renorm_states = Some((buf, rows));
        }
        let (states, _) = self.renorm_states.as_mut().expect("made above");
        let st = ds::RowStates { data: states.ptr_mut(), bytes: states.bytes() };
        let raw = self.stream.as_raw();
        unsafe {
            ds::top_k_renorm_probs_checked(
                raw,
                ds::Probs { data: probs as *mut f32, rows: r, vocab: v },
                top_k as *const i32,
                ds::Probs { data: out as *mut f32, rows: r, vocab: v },
                st,
            )
        }
        .map_err(|e| err(format!("top-k renormalization: {e}")))
    }

    fn top_p_renorm(&mut self, probs: DevPtr, rows: usize, vocab: usize, top_p: DevPtr, out: DevPtr) -> Result<()> {
        use mimo26f_sampling_cuda as ds;
        let (r, v) = (u32::try_from(rows).map_err(|_| err("rows"))?, u32::try_from(vocab).map_err(|_| err("vocab"))?);
        let raw = self.stream.as_raw();
        unsafe {
            ds::top_p_renorm_probs(raw, ds::Probs { data: probs as *mut f32, rows: r, vocab: v }, top_p as *const f32, ds::Probs { data: out as *mut f32, rows: r, vocab: v })
        }
        .map_err(|e| err(format!("top-p renormalization: {e}")))
    }

    fn min_p_renorm(&mut self, probs: DevPtr, rows: usize, vocab: usize, min_p: DevPtr) -> Result<()> {
        use mimo26f_sampling_cuda as ds;
        let (r, v) = (u32::try_from(rows).map_err(|_| err("rows"))?, u32::try_from(vocab).map_err(|_| err("vocab"))?);
        let raw = self.stream.as_raw();
        unsafe { ds::min_p_renorm_probs(raw, ds::Probs { data: probs as *mut f32, rows: r, vocab: v }, min_p as *const f32) }
            .map_err(|e| err(format!("min-p renormalization: {e}")))
    }

    fn timing_pad(&mut self, cycles: i64) -> Result<&'static str> {
        if self.capturing() {
            return Err(err("a timing pad inside the graph capture"));
        }
        // void at::cuda::sleep(int64_t cycles): one spinning kernel on torch's current stream (the device's).
        let f = unsafe { dlsym(std::ptr::null_mut(), c"_ZN2at4cuda5sleepEl".as_ptr()) };
        if !f.is_null() {
            let sleep = unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn(i64)>(f) };
            unsafe { sleep(cycles) };
            return Ok("at::cuda::sleep");
        }
        // About 30 us per 256 MiB memset at the B200's bandwidth, about 60,000 cycles.
        const PAD_BYTES: usize = 256 << 20;
        if self.pad_scratch.is_none() {
            self.pad_scratch = Some(DeviceBuf::alloc(PAD_BYTES).map_err(|e| err(format!("timing pad: {e}")))?);
        }
        let p = self.pad_scratch.as_ref().expect("made above").ptr() as DevPtr;
        for _ in 0..(cycles / 60_000).max(1) {
            super::cuda_s2::memset(self, p, 0, PAD_BYTES)?;
        }
        Ok("memset")
    }

    fn timing_mark(&mut self) -> Result<usize> {
        if self.capturing() {
            return Err(err("a timing event inside the graph capture"));
        }
        let ev = Event::new_timing().map_err(|e| err(format!("timing event: {e}")))?;
        ev.record(&self.stream).map_err(|e| err(format!("timing event record: {e}")))?;
        self.timing.push(ev);
        Ok(self.timing.len() - 1)
    }

    fn timing_elapsed_ms(&mut self, from: usize, to: usize) -> Result<Option<f64>> {
        let (a, b) = (self.timing.get(from).ok_or_else(|| err("timing: an unknown mark"))?, self.timing.get(to).ok_or_else(|| err("timing: an unknown mark"))?);
        b.sync().map_err(|e| err(format!("timing event sync: {e}")))?;
        Ok(Some(f64::from(b.elapsed_ms(a).map_err(|e| err(format!("timing: {e}")))?)))
    }

    fn timing_clear(&mut self) {
        self.timing.clear();
    }
}

/// Calls `entry` through `f` with plain arguments (tensors and scalars, nothing the device makes objects for)
/// without borrowing the device, on device `device_id`; the error is TVM-FFI's raised one.
fn call_plain(tvm: &TvmFfi, f: SafeCall, entry: Entry, device_id: i32, args: Vec<Arg>) -> Result<()> {
    if !args.iter().all(|a| matches!(a, Arg::Tensor(_) | Arg::Int(_) | Arg::Float(_) | Arg::Bool(_))) {
        return Err(err(format!("{}: an argument a plain call cannot pass", entry.role())));
    }
    let mut frame = Frame::new(args);
    let anys = frame.marshal(device_id, None).to_vec();
    let mut result = Any { type_index: TI_NONE, pad: 0, value: 0 };
    let rc = unsafe { f(std::ptr::null_mut(), anys.as_ptr(), anys.len() as i32, &mut result) };
    if rc != 0 {
        return Err(err(tvm.take_error(&entry.role())));
    }
    if result.type_index >= TI_STATIC_OBJECT_BEGIN {
        unsafe { (tvm.dec_ref)(result.value as *mut c_void) };
    }
    Ok(())
}

/// The line's own `v * 0.707` kernel over all 65536 bf16 bit patterns (one row each of a `[65536, 1]`
/// tensor read through a row stride of 2, so the strided read is exercised too), on `device_id`.
/// Needs no kit: the kernel is part of this build.
pub fn v_scale_all_patterns(device_id: i32) -> Result<Vec<u16>> {
    set_device(device_id).map_err(|e| err(format!("cudaSetDevice({device_id}): {e}")))?;
    let mut src_host = Vec::with_capacity(65536 * 4);
    for x in 0..=u16::MAX {
        src_host.extend_from_slice(&x.to_le_bytes());
        src_host.extend_from_slice(&0xffffu16.to_le_bytes());
    }
    let mut src = DeviceBuf::alloc(src_host.len()).map_err(|e| err(format!("alloc: {e}")))?;
    src.write(0, &src_host).map_err(|e| err(format!("upload: {e}")))?;
    let mut dst = DeviceBuf::alloc(65536 * 2).map_err(|e| err(format!("alloc: {e}")))?;
    let stream = Stream::per_thread();
    unsafe {
        mimo26f_kernels::mimo26f::v_scale::v_scale(stream.as_raw(), src.ptr() as u64, 2, dst.ptr_mut() as u64, 65536, 1)
    }
    .map_err(err)?;
    let mut out = vec![0u8; 65536 * 2];
    dst.read(0, &mut out).map_err(|e| err(format!("download: {e}")))?;
    Ok(out.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}
