//! The S2 part of the CUDA device: NCCL 2.30.7 of the competitor's venv for the EP combine, SGLang's custom
//! all-reduce v2 (push plane built through TVM-FFI reflection, as `CustomAllReduceV2._init_workspace`
//! builds it) for the DP gather, the Triton router cubin through the driver API (as Triton's launcher
//! does), the TVM-FFI environment tensor allocator the competitor's modules allocate through, and the
//! cubin callback the fused MoE library loads its trtllm-gen GEMM cubins with (served from the vendored
//! directory, each file checked against the sha256 the library asks for, as FlashInfer's `get_artifact`).
//!
//! [`load_s2`] opens and resolves everything with no CUDA call (the CPU pre-flight runs it): NCCL and its
//! version, the driver entry points, the runtime entry points, the TVM-FFI reflection and DLPack entry
//! points, the MoE library's cubin hooks, the router cubin's kernel symbol, and the communicator type
//! registration with both `__ffi_init__` constructors.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use super::cuda::{err, sym, ByteArray, CudaDevice, TvmFfi};
use super::ffi::{Any, DlDevice, DlTensor, Dt, Frame, SafeCall, TensorArg, DL_CUDA};
use super::kit::{file_sha256, Kit};
use super::rdv::Rendezvous;
use super::{backend, Comm, DevPtr, Device, Entry, RouterLaunch};
use crate::mimo::num::sha256_hex;
use crate::Result;

macro_rules! bind {
    ($h:expr, $name:literal, $ty:ty) => {
        unsafe { std::mem::transmute::<*mut c_void, $ty>(sym($h, concat!($name, "\0").as_bytes())?) }
    };
}

/// The router kernel's name in the cubin.
pub const ROUTER_KERNEL: &str = "_router_triton_kernel";
/// Bytes of one custom all-reduce push slot (the competitor's eager config for world 8: 2 MiB slots,
/// 2 x 8 of them per rank, 32 MiB of the 48.01 MB symmetric allocation it logs).
pub const PUSH_SLOT_BYTES: usize = 2 << 20;
/// `num_push_blocks` = the SM count (and the counter array's length).
pub const PUSH_BLOCKS: usize = 148;
const WORLD: usize = 8;
const NCCL_BF16: i32 = 9;
const NCCL_F32: i32 = 7;
const NCCL_SUM: i32 = 0;
const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: u32 = 6;
const IPC_LAZY_ENABLE_PEER_ACCESS: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcclUniqueId {
    internal: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IpcHandle {
    reserved: [u8; 64],
}

type NcclGetVersion = unsafe extern "C" fn(*mut i32) -> i32;
type NcclGetUniqueId = unsafe extern "C" fn(*mut NcclUniqueId) -> i32;
type NcclCommInitRank = unsafe extern "C" fn(*mut *mut c_void, i32, NcclUniqueId, i32) -> i32;
type NcclGroup = unsafe extern "C" fn() -> i32;
type NcclReduce = unsafe extern "C" fn(*const c_void, *mut c_void, usize, i32, i32, i32, *mut c_void, *mut c_void) -> i32;
type NcclAllReduce = unsafe extern "C" fn(*const c_void, *mut c_void, usize, i32, i32, *mut c_void, *mut c_void) -> i32;
type NcclErrStr = unsafe extern "C" fn(i32) -> *const c_char;

type MemsetAsync = unsafe extern "C" fn(*mut c_void, i32, usize, *mut c_void) -> i32;
type MallocAsync = unsafe extern "C" fn(*mut *mut c_void, usize, *mut c_void) -> i32;
type FreeAsync = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type DefaultMemPool = unsafe extern "C" fn(*mut *mut c_void, i32) -> i32;
type MemPoolSet = unsafe extern "C" fn(*mut c_void, i32, *mut c_void) -> i32;
/// `cudaMemPoolAttrReleaseThreshold`.
const MEM_POOL_RELEASE_THRESHOLD: i32 = 4;
type IpcGet = unsafe extern "C" fn(*mut IpcHandle, *mut c_void) -> i32;
type IpcOpen = unsafe extern "C" fn(*mut *mut c_void, IpcHandle, u32) -> i32;
type RtErrStr = unsafe extern "C" fn(i32) -> *const c_char;
type StreamIsCapturing = unsafe extern "C" fn(*mut c_void, *mut i32) -> i32;
type EnvGetStream = unsafe extern "C" fn(i32, i32) -> *mut c_void;

type CuInit = unsafe extern "C" fn(u32) -> i32;
type CuModuleLoadData = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type CuModuleGetFunction = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32;
type CuLaunchKernelEx = unsafe extern "C" fn(*const LaunchConfig, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> i32;

type TypeKeyToIndex = unsafe extern "C" fn(*const ByteArray, *mut i32) -> i32;
type GetTypeInfo = unsafe extern "C" fn(i32) -> *const TypeInfo;
type TensorFromDlpack = unsafe extern "C" fn(*mut DlManaged, i32, i32, *mut *mut c_void) -> i32;
type SetErrorFn = unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char);
type AllocFn = unsafe extern "C" fn(*mut DlTensor, *mut *mut DlManagedVersioned, *mut c_void, Option<SetErrorFn>) -> i32;
type EnvSetAlloc = unsafe extern "C" fn(Option<AllocFn>, i32, *mut Option<AllocFn>) -> i32;
type CubinCallback = unsafe extern "C" fn(*const c_char, *const c_char);
type SetCubinCallback = unsafe extern "C" fn(CubinCallback);
type SetCurrentCubin = unsafe extern "C" fn(*const c_char, i32);

/// `CUlaunchAttribute`.
#[repr(C)]
struct LaunchAttr {
    id: u32,
    pad: [u8; 4],
    value: [u8; 64],
}

/// `CUlaunchConfig`.
#[repr(C)]
struct LaunchConfig {
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    stream: *mut c_void,
    attrs: *mut LaunchAttr,
    num_attrs: u32,
}

/// `TVMFFITypeInfo` (the fields read here).
#[repr(C)]
struct TypeInfo {
    type_index: i32,
    type_depth: i32,
    type_key: ByteArray,
    ancestors: *const c_void,
    key_hash: u64,
    num_fields: i32,
    num_methods: i32,
    fields: *const c_void,
    methods: *const MethodInfo,
    metadata: *const c_void,
}

/// `TVMFFIMethodInfo`.
#[repr(C)]
struct MethodInfo {
    name: ByteArray,
    doc: ByteArray,
    metadata: ByteArray,
    flags: i64,
    method: Any,
}

/// `DLManagedTensor` (legacy, what `TVMFFITensorFromDLPack` takes).
#[repr(C)]
struct DlManaged {
    dl: DlTensor,
    ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DlManaged)>,
}

/// `DLManagedTensorVersioned` (what an environment allocator returns).
#[repr(C)]
pub(super) struct DlManagedVersioned {
    version: [u32; 2],
    ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DlManagedVersioned)>,
    flags: u64,
    dl: DlTensor,
}

/// A view wrapped as a TVM-FFI tensor: the managed struct and its shape / stride storage.
#[repr(C)]
struct ViewHolder {
    managed: DlManaged,
    dims: Vec<i64>,
}

unsafe extern "C" fn drop_view(m: *mut DlManaged) {
    drop(unsafe { Box::from_raw(m as *mut ViewHolder) });
}

/// An allocation of the environment allocator: the versioned struct, its shape / stride storage and the
/// stream it was allocated on (and is freed on).
#[repr(C)]
struct AllocHolder {
    managed: DlManagedVersioned,
    dims: Vec<i64>,
    stream: *mut c_void,
}

/// Process-wide state the C callbacks reach.
struct Globals {
    malloc_async: MallocAsync,
    free_async: FreeAsync,
    err_name: RtErrStr,
    err_str: RtErrStr,
    is_capturing: StreamIsCapturing,
    env_stream: EnvGetStream,
    /// Allocations served, those served while their stream captured, and refusals.
    allocs: AtomicUsize,
    capture_allocs: AtomicUsize,
    failures: AtomicUsize,
    /// The allocations' and the frees' driver time.
    alloc_ns: AtomicU64,
    free_ns: AtomicU64,
    memset_async: MemsetAsync,
    default_pool: DefaultMemPool,
    pool_set: MemPoolSet,
    /// Every allocation is overwritten with 0xff bytes ([`keep_env_memory`]).
    fill: AtomicBool,
    cubins: PathBuf,
    set_current: SetCurrentCubin,
    /// Every cubin the MoE library asked for: (name, sha256 asked, served).
    served: Mutex<Vec<(String, String, bool)>>,
}

static GLOBALS: OnceLock<Globals> = OnceLock::new();

unsafe extern "C" fn drop_alloc(m: *mut DlManagedVersioned) {
    let h = unsafe { Box::from_raw(m as *mut AllocHolder) };
    if let Some(g) = GLOBALS.get() {
        let t = Instant::now();
        unsafe { (g.free_async)(h.managed.dl.data, h.stream) };
        g.free_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// A CUDA runtime error as `<code> <name>: <description>`.
fn rt_error(g: &Globals, rc: i32) -> String {
    let text = |f: RtErrStr| {
        let s = unsafe { f(rc) };
        if s.is_null() { String::from("?") } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() }
    };
    format!("{rc} {}: {}", text(g.err_name), text(g.err_str))
}

/// The capture status of a stream: `none`, `active`, `invalidated`, or the query's own error.
fn capture_status(g: &Globals, stream: *mut c_void) -> String {
    let mut st = -1i32;
    match unsafe { (g.is_capturing)(stream, &mut st) } {
        0 => match st {
            0 => "none".into(),
            1 => "active".into(),
            2 => "invalidated".into(),
            x => format!("status {x}"),
        },
        rc => format!("unknown ({})", rt_error(g, rc)),
    }
}

/// The TVM-FFI environment allocator (`TVMFFIEnvTensorAlloc`), as the competitor's (TVM-FFI's torch
/// integration: `at::empty`, torch's caching allocator on the current stream): stream-ordered device memory
/// on TVM-FFI's environment stream of the tensor's device (the engine's one stream, which is torch's
/// current stream too), contiguous strides, freed on the same stream when the tensor is released. Under a
/// capture of that stream the allocation and the free are the graph's own memory nodes, whose addresses
/// stay fixed across replays (torch serves a capture from a pool private to the graph). A failure names
/// the CUDA error, the stream and its capture status.
unsafe extern "C" fn env_alloc(
    proto: *mut DlTensor,
    out: *mut *mut DlManagedVersioned,
    ctx: *mut c_void,
    set_error: Option<SetErrorFn>,
) -> i32 {
    let fail = |msg: &str| {
        if let Some(f) = set_error {
            let kind = CString::new("RuntimeError").expect("no NUL");
            let m = CString::new(msg).unwrap_or_else(|_| CString::new("allocation failed").expect("no NUL"));
            unsafe { f(ctx, kind.as_ptr(), m.as_ptr()) };
        }
        -1
    };
    let Some(g) = GLOBALS.get() else { return fail("mimo26f allocator: not initialised") };
    let p = unsafe { &*proto };
    let n = p.ndim as usize;
    let shape: Vec<i64> = if n == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(p.shape, n) }.to_vec() };
    let numel: i64 = shape.iter().product();
    let bytes = (numel.max(0) as usize * p.dtype.bits as usize * p.dtype.lanes as usize).div_ceil(8);
    if p.device.device_type != DL_CUDA {
        g.failures.fetch_add(1, Ordering::Relaxed);
        return fail(&format!("mimo26f allocator: device type {} is not CUDA", p.device.device_type));
    }
    let stream = unsafe { (g.env_stream)(DL_CUDA, p.device.device_id) };
    if stream.is_null() {
        g.failures.fetch_add(1, Ordering::Relaxed);
        return fail(&format!(
            "mimo26f allocator: TVM-FFI's environment stream of device {} is not set (the legacy default stream)",
            p.device.device_id
        ));
    }
    let mut data = std::ptr::null_mut();
    let t = Instant::now();
    let rc = unsafe { (g.malloc_async)(&mut data, bytes.max(1), stream) };
    g.alloc_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if rc != 0 {
        g.failures.fetch_add(1, Ordering::Relaxed);
        return fail(&format!(
            "mimo26f allocator: cudaMallocAsync({bytes}) on stream {stream:p} of device {} (capture: {}) failed: CUDA error {}",
            p.device.device_id,
            capture_status(g, stream),
            rt_error(g, rc)
        ));
    }
    g.allocs.fetch_add(1, Ordering::Relaxed);
    if capture_status(g, stream) == "active" {
        g.capture_allocs.fetch_add(1, Ordering::Relaxed);
    } else if g.fill.load(Ordering::Relaxed) {
        let rc = unsafe { (g.memset_async)(data, 0xff, bytes.max(1), stream) };
        if rc != 0 {
            return fail(&format!("mimo26f allocator: cudaMemsetAsync({bytes}): CUDA error {}", rt_error(g, rc)));
        }
    }
    let mut strides = vec![1i64; n];
    for i in (0..n.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    let mut dims = shape;
    dims.extend(strides);
    let mut h = Box::new(AllocHolder {
        managed: DlManagedVersioned {
            version: [1, 3],
            ctx: std::ptr::null_mut(),
            deleter: Some(drop_alloc),
            flags: 0,
            dl: DlTensor {
                data,
                device: p.device,
                ndim: p.ndim,
                dtype: p.dtype,
                shape: std::ptr::null_mut(),
                strides: std::ptr::null_mut(),
                byte_offset: 0,
            },
        },
        dims,
        stream,
    });
    let base = h.dims.as_mut_ptr();
    h.managed.dl.shape = base;
    h.managed.dl.strides = unsafe { base.add(n) };
    let raw = Box::into_raw(h);
    unsafe { (*raw).managed.ctx = raw as *mut c_void };
    unsafe { *out = raw as *mut DlManagedVersioned };
    0
}

/// FlashInfer's cubin callback: `<cubins>/<name>` (with `.cubin` appended when the name has none), served
/// only when its sha256 is the one asked for; otherwise an empty cubin (the library then fails).
unsafe extern "C" fn serve_cubin(name: *const c_char, sha: *const c_char) {
    let Some(g) = GLOBALS.get() else { return };
    let name = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
    let sha = unsafe { CStr::from_ptr(sha) }.to_string_lossy().into_owned();
    let mut candidates = vec![g.cubins.join(&name)];
    if !name.ends_with(".cubin") {
        candidates.push(g.cubins.join(format!("{name}.cubin")));
    }
    let bytes = if name.contains("..") { None } else { candidates.iter().find_map(|p| std::fs::read(p).ok()) };
    let ok = bytes.as_ref().is_some_and(|b| sha256_hex(b) == sha);
    if let Ok(mut s) = g.served.lock() {
        s.push((name, sha, ok));
    }
    let data = if ok { bytes.expect("checked") } else { Vec::new() };
    unsafe { (g.set_current)(data.as_ptr() as *const c_char, data.len() as i32) };
}

/// The environment allocator's counts: allocations served, those served under a capture, refusals.
pub fn allocator_report() -> serde_json::Value {
    match GLOBALS.get() {
        Some(g) => serde_json::json!({"stream": "tvm_ffi_env", "allocs": g.allocs.load(Ordering::Relaxed),
                                      "capture_allocs": g.capture_allocs.load(Ordering::Relaxed),
                                      "failures": g.failures.load(Ordering::Relaxed)}),
        None => serde_json::Value::Null,
    }
}

/// Keeps the environment allocator's freed memory with the process instead of giving it back at every host
/// wait (the driver's pool gives back what it holds over its release threshold, zero by default), and with
/// `fill` overwrites every allocation with 0xff bytes.
pub(super) fn keep_env_memory(device: i32, fill: bool) -> Result<()> {
    let g = GLOBALS.get().ok_or_else(|| err("the environment allocator is not set up"))?;
    let mut pool = std::ptr::null_mut();
    let rc = unsafe { (g.default_pool)(&mut pool, device) };
    if rc != 0 {
        return Err(err(format!("cudaDeviceGetDefaultMemPool: CUDA error {}", rt_error(g, rc))));
    }
    let mut all = u64::MAX;
    let rc = unsafe { (g.pool_set)(pool, MEM_POOL_RELEASE_THRESHOLD, &mut all as *mut u64 as *mut c_void) };
    if rc != 0 {
        return Err(err(format!("cudaMemPoolSetAttribute(release threshold): CUDA error {}", rt_error(g, rc))));
    }
    g.fill.store(fill, Ordering::Relaxed);
    Ok(())
}

/// The environment allocator so far: allocations, their driver time and the frees' in nanoseconds.
pub fn env_allocations() -> (u64, u64, u64) {
    GLOBALS.get().map_or((0, 0, 0), |g| {
        (g.allocs.load(Ordering::Relaxed) as u64, g.alloc_ns.load(Ordering::Relaxed), g.free_ns.load(Ordering::Relaxed))
    })
}

/// The cubins served so far: (name, sha256 asked, served).
pub fn cubins_served() -> Vec<(String, String, bool)> {
    GLOBALS.get().and_then(|g| g.served.lock().ok().map(|s| s.clone())).unwrap_or_default()
}

/// The directory the cubin callback serves from (`None` before the fused MoE library is set up).
pub fn cubin_dir() -> Option<PathBuf> {
    GLOBALS.get().map(|g| g.cubins.clone())
}

pub(super) struct Nccl {
    unique_id: NcclGetUniqueId,
    init_rank: NcclCommInitRank,
    group_start: NcclGroup,
    group_end: NcclGroup,
    reduce: NcclReduce,
    all_reduce: NcclAllReduce,
    err_str: NcclErrStr,
}

pub(super) struct Rt {
    memset_async: MemsetAsync,
    malloc_async: MallocAsync,
    free_async: FreeAsync,
    default_pool: DefaultMemPool,
    pool_set: MemPoolSet,
    ipc_get: IpcGet,
    ipc_open: IpcOpen,
    err_str: RtErrStr,
    err_name: RtErrStr,
    is_capturing: StreamIsCapturing,
}

pub(super) struct Driver {
    init: CuInit,
    load_data: CuModuleLoadData,
    get_function: CuModuleGetFunction,
    launch_ex: CuLaunchKernelEx,
}

/// Everything S2 resolves at load (no CUDA call).
pub(super) struct S2Loaded {
    nccl: Nccl,
    rt: Rt,
    cu: Driver,
    tensor_from_dlpack: TensorFromDlpack,
    env_set_alloc: EnvSetAlloc,
    env_stream: EnvGetStream,
    set_cubin_callback: SetCubinCallback,
    set_current_cubin: SetCurrentCubin,
    router_cubin: Vec<u8>,
    cubins: PathBuf,
    /// `__ffi_init__` of PushPlane, PullPlane and Communicator, and `Communicator.set_pull_multicast_blocks`.
    push_init: *mut c_void,
    pull_init: *mut c_void,
    comm_init: *mut c_void,
    comm_set_mc_blocks: *mut c_void,
    pub symbols: usize,
}

/// The S2 runtime of an open device.
pub(super) struct S2State {
    router: *mut c_void,
    nccl_comm: *mut c_void,
    communicator: Option<Any>,
    /// This rank's push slab (cudaMalloc) and the peers' mapped slabs, rank order.
    slabs: Vec<DevPtr>,
}

fn rt_ok(l: &S2Loaded, rc: i32, what: &str) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let s = unsafe { (l.rt.err_str)(rc) };
    let msg = if s.is_null() { String::new() } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() };
    Err(err(format!("{what}: CUDA error {rc} {msg}")))
}

fn nccl_ok(l: &S2Loaded, rc: i32, what: &str) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let s = unsafe { (l.nccl.err_str)(rc) };
    let msg = if s.is_null() { String::new() } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() };
    Err(err(format!("{what}: NCCL error {rc} {msg}")))
}

fn cu_ok(rc: i32, what: &str) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(err(format!("{what}: CUresult {rc}")))
    }
}

/// The ELF symbol names of a cubin (64-bit little endian), for the kernel-name check.
pub fn elf_symbols(data: &[u8]) -> Result<Vec<String>> {
    let rd = |o: usize, n: usize| -> Result<u64> {
        let b = data.get(o..o + n).ok_or_else(|| err("truncated ELF"))?;
        Ok(b.iter().rev().fold(0u64, |a, &x| (a << 8) | x as u64))
    };
    if data.get(..4) != Some(b"\x7fELF") || data.get(4) != Some(&2) || data.get(5) != Some(&1) {
        return Err(err("the router cubin is not a 64-bit little-endian ELF"));
    }
    let (shoff, shentsize, shnum) = (rd(0x28, 8)? as usize, rd(0x3a, 2)? as usize, rd(0x3c, 2)? as usize);
    let sec = |i: usize| -> Result<(u32, usize, usize, usize, usize)> {
        let o = shoff + i * shentsize;
        Ok((rd(o + 4, 4)? as u32, rd(o + 0x18, 8)? as usize, rd(o + 0x20, 8)? as usize, rd(o + 0x28, 4)? as usize, rd(o + 0x38, 8)? as usize))
    };
    let mut out = Vec::new();
    for i in 0..shnum {
        let (ty, off, size, link, entsize) = sec(i)?;
        if ty != 2 || entsize == 0 {
            continue;
        }
        let (_, stroff, strsize, _, _) = sec(link)?;
        let strtab = data.get(stroff..stroff + strsize).ok_or_else(|| err("bad string table"))?;
        for e in (off..off + size).step_by(entsize) {
            let name = rd(e, 4)? as usize;
            if let Some(rest) = strtab.get(name..) {
                let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
                out.push(String::from_utf8_lossy(&rest[..end]).into_owned());
            }
        }
    }
    Ok(out)
}

fn byte_array(s: &str) -> ByteArray {
    ByteArray { data: s.as_ptr() as *const c_char, size: s.len() }
}

/// `__ffi_init__` of the registered type `key` (a TVM-FFI function handle).
fn ffi_init(tki: TypeKeyToIndex, gti: GetTypeInfo, key: &str) -> Result<*mut c_void> {
    ffi_method(tki, gti, key, "__ffi_init__")
}

/// The method `method` of the registered type `key` (a TVM-FFI function handle; `self` is its first argument).
fn ffi_method(tki: TypeKeyToIndex, gti: GetTypeInfo, key: &str, method: &str) -> Result<*mut c_void> {
    let mut index = -1;
    let ba = byte_array(key);
    if unsafe { tki(&ba, &mut index) } != 0 || index < 0 {
        return Err(err(format!("TVM-FFI type {key} is not registered")));
    }
    let info = unsafe { gti(index) };
    if info.is_null() {
        return Err(err(format!("no type info for {key}")));
    }
    let info = unsafe { &*info };
    for i in 0..info.num_methods.max(0) as usize {
        let m = unsafe { &*info.methods.add(i) };
        let name = unsafe { std::slice::from_raw_parts(m.name.data as *const u8, m.name.size) };
        if name == method.as_bytes() {
            return Ok(m.method.value as *mut c_void);
        }
    }
    Err(err(format!("{key} has no {method}")))
}

/// Opens and resolves the S2 libraries and files, no CUDA call (the CPU pre-flight's load check runs this).
pub(super) fn load_s2(
    kit: &Kit,
    tvm: &TvmFfi,
    fused_moe: *mut c_void,
    register_communicator: SafeCall,
    open_rec: &mut dyn FnMut(&Path, bool) -> Result<*mut c_void>,
) -> Result<S2Loaded> {
    let files = kit.s2.as_ref().ok_or_else(|| err("an S2 run needs an S2 kit"))?;
    let nh = open_rec(&files.nccl.path, false)?;
    let get_version: NcclGetVersion = bind!(nh, "ncclGetVersion", NcclGetVersion);
    let nccl = Nccl {
        unique_id: bind!(nh, "ncclGetUniqueId", NcclGetUniqueId),
        init_rank: bind!(nh, "ncclCommInitRank", NcclCommInitRank),
        group_start: bind!(nh, "ncclGroupStart", NcclGroup),
        group_end: bind!(nh, "ncclGroupEnd", NcclGroup),
        reduce: bind!(nh, "ncclReduce", NcclReduce),
        all_reduce: bind!(nh, "ncclAllReduce", NcclAllReduce),
        err_str: bind!(nh, "ncclGetErrorString", NcclErrStr),
    };
    // One NCCL in the process: a second copy (another file of the same soname pulled in by a preloaded
    // library) would give two independent communicator stacks.
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let ncl: std::collections::BTreeSet<&str> =
        maps.lines().filter_map(|l| l.split_whitespace().nth(5)).filter(|p| p.contains("libnccl")).collect();
    if ncl.len() != 1 {
        return Err(err(format!("expected one NCCL mapped in the process, found {ncl:?}")));
    }
    let mut version = 0;
    if unsafe { get_version(&mut version) } != 0 || version != 23007 {
        return Err(err(format!("NCCL reports version {version}, the competitor's is 23007 (2.30.7)")));
    }
    // The CUDA runtime the engine links (and the competitor's JIT modules resolve by soname).
    let global = std::ptr::null_mut();
    let rt = Rt {
        memset_async: bind!(global, "cudaMemsetAsync", MemsetAsync),
        malloc_async: bind!(global, "cudaMallocAsync", MallocAsync),
        free_async: bind!(global, "cudaFreeAsync", FreeAsync),
        default_pool: bind!(global, "cudaDeviceGetDefaultMemPool", DefaultMemPool),
        pool_set: bind!(global, "cudaMemPoolSetAttribute", MemPoolSet),
        ipc_get: bind!(global, "cudaIpcGetMemHandle", IpcGet),
        ipc_open: bind!(global, "cudaIpcOpenMemHandle", IpcOpen),
        err_str: bind!(global, "cudaGetErrorString", RtErrStr),
        err_name: bind!(global, "cudaGetErrorName", RtErrStr),
        is_capturing: bind!(global, "cudaStreamIsCapturing", StreamIsCapturing),
    };
    let ch = open_rec(Path::new("libcuda.so.1"), false)?;
    let cu = Driver {
        init: bind!(ch, "cuInit", CuInit),
        load_data: bind!(ch, "cuModuleLoadData", CuModuleLoadData),
        get_function: bind!(ch, "cuModuleGetFunction", CuModuleGetFunction),
        launch_ex: bind!(ch, "cuLaunchKernelEx", CuLaunchKernelEx),
    };
    let th = tvm.handle;
    let type_key_to_index: TypeKeyToIndex = bind!(th, "TVMFFITypeKeyToIndex", TypeKeyToIndex);
    let get_type_info: GetTypeInfo = bind!(th, "TVMFFIGetTypeInfo", GetTypeInfo);
    let tensor_from_dlpack: TensorFromDlpack = bind!(th, "TVMFFITensorFromDLPack", TensorFromDlpack);
    let env_set_alloc: EnvSetAlloc = bind!(th, "TVMFFIEnvSetDLPackManagedTensorAllocator", EnvSetAlloc);
    let env_stream: EnvGetStream = bind!(th, "TVMFFIEnvGetStream", EnvGetStream);
    let set_cubin_callback: SetCubinCallback = bind!(fused_moe, "FlashInferSetCubinCallback", SetCubinCallback);
    let set_current_cubin: SetCurrentCubin = bind!(fused_moe, "FlashInferSetCurrentCubin", SetCurrentCubin);
    // The router cubin: sha256 against the kit, then its kernel symbol.
    let router_cubin = std::fs::read(&files.router_cubin.path).map_err(|e| err(format!("read router cubin: {e}")))?;
    if file_sha256(&files.router_cubin.path)? != files.router_cubin.sha256 {
        return Err(err("the router cubin changed since the kit was verified"));
    }
    if !elf_symbols(&router_cubin)?.iter().any(|s| s == ROUTER_KERNEL) {
        return Err(err(format!("the router cubin has no {ROUTER_KERNEL}")));
    }
    if !files.flashinfer_cubins.is_dir() {
        return Err(err(format!("no cubin directory {}", files.flashinfer_cubins.display())));
    }
    // Register the communicator types (host only), then find both constructors.
    let mut out = Any::NONE;
    if unsafe { register_communicator(std::ptr::null_mut(), std::ptr::null(), 0, &mut out) } != 0 {
        return Err(err(tvm.take_error("register_communicator")));
    }
    let push_init = ffi_init(type_key_to_index, get_type_info, "sgl.distributed.PushPlane")?;
    let pull_init = ffi_init(type_key_to_index, get_type_info, "sgl.distributed.PullPlane")?;
    let comm_init = ffi_init(type_key_to_index, get_type_info, "sgl.distributed.Communicator")?;
    let comm_set_mc_blocks = ffi_method(type_key_to_index, get_type_info, "sgl.distributed.Communicator", "set_pull_multicast_blocks")?;
    // NCCL 8, runtime 8, driver 4, TVM-FFI 5, cubin hooks 2.
    Ok(S2Loaded {
        nccl,
        rt,
        cu,
        tensor_from_dlpack,
        env_set_alloc,
        env_stream,
        set_cubin_callback,
        set_current_cubin,
        router_cubin,
        cubins: files.flashinfer_cubins.clone(),
        push_init,
        pull_init,
        comm_init,
        comm_set_mc_blocks,
        symbols: 8 + 8 + 4 + 5 + 2,
    })
}

/// Device-side S2 setup: the environment allocator, the cubin callback, the router module.
pub(super) fn open_s2(dev: &CudaDevice, l: &S2Loaded) -> Result<S2State> {
    let g = GLOBALS.get_or_init(|| Globals {
        malloc_async: l.rt.malloc_async,
        free_async: l.rt.free_async,
        err_name: l.rt.err_name,
        err_str: l.rt.err_str,
        is_capturing: l.rt.is_capturing,
        env_stream: l.env_stream,
        allocs: AtomicUsize::new(0),
        capture_allocs: AtomicUsize::new(0),
        failures: AtomicUsize::new(0),
        alloc_ns: AtomicU64::new(0),
        free_ns: AtomicU64::new(0),
        memset_async: l.rt.memset_async,
        default_pool: l.rt.default_pool,
        pool_set: l.rt.pool_set,
        fill: AtomicBool::new(false),
        cubins: l.cubins.clone(),
        set_current: l.set_current_cubin,
        served: Mutex::new(Vec::new()),
    });
    if g.cubins != l.cubins {
        return Err(err("one process serves one cubin directory"));
    }
    if unsafe { (l.env_set_alloc)(Some(env_alloc), 1, std::ptr::null_mut()) } != 0 {
        return Err(err(dev.tvm.take_error("TVMFFIEnvSetDLPackManagedTensorAllocator")));
    }
    unsafe { (l.set_cubin_callback)(serve_cubin) };
    cu_ok(unsafe { (l.cu.init)(0) }, "cuInit")?;
    let mut module = std::ptr::null_mut();
    cu_ok(unsafe { (l.cu.load_data)(&mut module, l.router_cubin.as_ptr() as *const c_void) }, "cuModuleLoadData (router)")?;
    let name = CString::new(ROUTER_KERNEL).expect("no NUL");
    let mut router = std::ptr::null_mut();
    cu_ok(unsafe { (l.cu.get_function)(&mut router, module, name.as_ptr()) }, "cuModuleGetFunction (router)")?;
    Ok(S2State { router, nccl_comm: std::ptr::null_mut(), communicator: None, slabs: Vec::new() })
}

/// `ffi.Array(items...)` (a new reference).
pub(super) fn ffi_array(tvm: &TvmFfi, items: &[Any]) -> Result<Any> {
    let mut items = items.to_vec();
    let mut out = Any::NONE;
    if unsafe { (tvm.call)(tvm.array, items.as_mut_ptr(), items.len() as i32, &mut out) } != 0 {
        return Err(err(tvm.take_error("ffi.Array")));
    }
    Ok(out)
}

/// A TVM-FFI tensor object over a view (DLPack import; the memory stays the caller's).
pub(super) fn tensor_object(l: &S2Loaded, t: &TensorArg, device_id: i32) -> Result<Any> {
    let n = t.shape.len();
    let mut dims = t.shape.clone();
    dims.extend(&t.strides);
    let mut h = Box::new(ViewHolder {
        managed: DlManaged {
            dl: DlTensor {
                data: t.ptr as *mut c_void,
                device: DlDevice { device_type: DL_CUDA, device_id },
                ndim: n as i32,
                dtype: t.dtype.dl(),
                shape: std::ptr::null_mut(),
                strides: std::ptr::null_mut(),
                byte_offset: 0,
            },
            ctx: std::ptr::null_mut(),
            deleter: Some(drop_view),
        },
        dims,
    });
    let base = h.dims.as_mut_ptr();
    h.managed.dl.shape = base;
    h.managed.dl.strides = unsafe { base.add(n) };
    let raw = Box::into_raw(h);
    let mut obj = std::ptr::null_mut();
    if unsafe { (l.tensor_from_dlpack)(raw as *mut DlManaged, 0, 0, &mut obj) } != 0 {
        drop(unsafe { Box::from_raw(raw) });
        return Err(err("TVMFFITensorFromDLPack failed"));
    }
    let header = unsafe { &*(obj as *const u8).add(8).cast::<i32>() };
    Ok(Any { type_index: *header, pad: 0, value: obj as u64 })
}

/// The data pointer of a TVM-FFI tensor object (`DLTensor` after the 24-byte object header).
fn tensor_data(a: Any) -> DevPtr {
    unsafe { *((a.value as *const u8).add(24) as *const u64) }
}

/// Sets `bytes` bytes at `dst` to `value`, stream ordered.
pub(super) fn memset(dev: &mut CudaDevice, dst: DevPtr, value: u8, bytes: usize) -> Result<()> {
    let l = dev.s2_loaded()?;
    rt_ok(l, unsafe { (l.rt.memset_async)(dst as *mut c_void, i32::from(value), bytes, dev.raw_stream()) }, "cudaMemsetAsync")
}

/// Triton's launcher for the router: grid (m), one warp, 32 bytes of shared memory, the PDL attribute,
/// the 15 kernel parameters left after Triton's specialization plus the two scratch pointers (null).
/// The router launch's scalar arguments after the five pointers, the cubin's parameter order:
/// `M, routed_scaling_factor, softcap, stride_bias_alt, stride_input_ids, stride_sm, stride_wm, stride_im,
/// stride_pm, stride_pk` (the other strides and every flag are constexpr in the cubin).
const ROUTER_SCALING: f32 = 1.0;
const ROUTER_SOFTCAP: f32 = 0.0;
const ROUTER_STRIDES: [u32; 7] = [0, 0, 256, 8, 8, 0, 0];
const ROUTER_BLOCK: u32 = 32;
const ROUTER_SHARED: u32 = 32;

/// The router launch [`router_topk`] makes for `m` rows, described for the call log.
pub fn router_launch_desc(m: usize) -> serde_json::Value {
    serde_json::json!({"kernel": ROUTER_KERNEL, "grid": [m, 1, 1], "block": [ROUTER_BLOCK, 1, 1], "shared": ROUTER_SHARED,
                       "M": m, "routed_scaling_factor": ROUTER_SCALING, "softcap": ROUTER_SOFTCAP,
                       "strides": {"stride_bias_alt": ROUTER_STRIDES[0], "stride_input_ids": ROUTER_STRIDES[1],
                                   "stride_sm": ROUTER_STRIDES[2], "stride_wm": ROUTER_STRIDES[3], "stride_im": ROUTER_STRIDES[4],
                                   "stride_pm": ROUTER_STRIDES[5], "stride_pk": ROUTER_STRIDES[6]},
                       "programmatic_stream_serialization": 1})
}

/// The NCCL calls of the EP combine ([`Comm::reduce_scatterv`]), described for the call log: one group of
/// `ncclReduce(sum, bf16)`, one per root in rank order.
pub fn nccl_reduce_desc(sizes: &[usize], cols: usize) -> serde_json::Value {
    serde_json::json!({"api": "ncclReduce", "datatype": NCCL_BF16, "op": NCCL_SUM, "grouped": true,
                       "roots": sizes.iter().enumerate().map(|(r, &n)| serde_json::json!({"root": r, "count": n * cols})).collect::<Vec<_>>()})
}

/// The DP gather above the custom all-reduce ([`Comm::nccl_all_reduce`]), described for the call log:
/// `ncclAllReduce(sum, bf16)` in place (send and receive buffer the same), `count` elements.
pub fn nccl_all_reduce_desc(count: usize) -> serde_json::Value {
    serde_json::json!({"api": "ncclAllReduce", "datatype": NCCL_BF16, "op": NCCL_SUM, "count": count, "in_place": true})
}

pub(super) fn router_topk(dev: &mut CudaDevice, r: &RouterLaunch) -> Result<()> {
    let l = dev.s2_loaded()?;
    let s = dev.s2.as_ref().ok_or_else(|| err("S2 runtime not open"))?;
    let (mut scores, mut bias, mut weights, mut ids, mut packed) = (r.scores, r.bias, r.weights, r.ids, r.packed);
    let mut m = r.m as u32;
    let (mut rsf, mut softcap) = (ROUTER_SCALING, ROUTER_SOFTCAP);
    // stride_bias_alt, stride_input_ids, stride_sm, stride_wm, stride_im, stride_pm, stride_pk
    let mut strides: [u32; 7] = ROUTER_STRIDES;
    let (mut global_scratch, mut profile_scratch) = (0u64, 0u64);
    let p = |x: &mut u64| x as *mut u64 as *mut c_void;
    let mut params: Vec<*mut c_void> = vec![p(&mut scores), p(&mut bias), p(&mut weights), p(&mut ids), p(&mut packed)];
    params.push(&mut m as *mut u32 as *mut c_void);
    params.push(&mut rsf as *mut f32 as *mut c_void);
    params.push(&mut softcap as *mut f32 as *mut c_void);
    for st in strides.iter_mut() {
        params.push(st as *mut u32 as *mut c_void);
    }
    params.push(p(&mut global_scratch));
    params.push(p(&mut profile_scratch));
    let mut attr = LaunchAttr { id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, pad: [0; 4], value: [0; 64] };
    attr.value[0] = 1;
    let config = LaunchConfig {
        grid: [r.m as u32, 1, 1],
        block: [ROUTER_BLOCK, 1, 1],
        shared: ROUTER_SHARED,
        stream: dev.raw_stream(),
        attrs: &mut attr,
        num_attrs: 1,
    };
    if r.m == 0 {
        return Ok(());
    }
    cu_ok(unsafe { (l.cu.launch_ex)(&config, s.router, params.as_mut_ptr(), std::ptr::null_mut()) }, "cuLaunchKernelEx (router)")
}

/// A Triton kernel of the MTP draft graph, loaded from its cubin: the function, its dynamic shared memory, its
/// threads per block and its parameter count.
pub(super) struct TritonFn {
    func: *mut c_void,
    shared: u32,
    block: u32,
    params: usize,
}

/// The MTP draft graph's Triton kernels (the competitor's, from the kit): the rotation and the prepare variants.
pub(super) struct MtpTriton {
    rotate: TritonFn,
    fill: std::collections::BTreeMap<String, TritonFn>,
}

fn load_triton(l: &S2Loaded, c: &super::kit::TritonCubin) -> Result<TritonFn> {
    let bytes = std::fs::read(&c.file.path).map_err(|e| err(format!("read {}: {e}", c.file.path.display())))?;
    if crate::mimo::num::sha256_hex(&bytes) != c.file.sha256 {
        return Err(err(format!("{} changed since the kit was verified", c.file.path.display())));
    }
    if !elf_symbols(&bytes)?.iter().any(|s| *s == c.function) {
        return Err(err(format!("{} has no {}", c.file.path.display(), c.function)));
    }
    let mut module = std::ptr::null_mut();
    cu_ok(unsafe { (l.cu.load_data)(&mut module, bytes.as_ptr() as *const c_void) }, "cuModuleLoadData (MTP Triton)")?;
    let name = CString::new(c.function.as_str()).map_err(|_| err("a NUL in a kernel name"))?;
    let mut func = std::ptr::null_mut();
    cu_ok(unsafe { (l.cu.get_function)(&mut func, module, name.as_ptr()) }, "cuModuleGetFunction (MTP Triton)")?;
    Ok(TritonFn { func, shared: c.shared, block: c.warps * 32, params: c.params })
}

/// Loads the MTP draft graph's Triton cubins of the kit (after the S2 runtime is open).
pub(super) fn open_mtp_triton(dev: &CudaDevice, files: &super::kit::MtpFiles) -> Result<MtpTriton> {
    let l = dev.s2_loaded()?;
    let rotate = load_triton(l, &files.rotate)?;
    let fill = files.fill.iter().map(|(k, c)| Ok((k.clone(), load_triton(l, c)?))).collect::<Result<_>>()?;
    Ok(MtpTriton { rotate, fill })
}

/// Triton's launch of `f`: grid (`grid`), its block and shared memory, no attributes; `ptrs` and `ints` are the
/// kernel's parameters in order (pointers first, then 32-bit integers), Triton's two scratch pointers (null)
/// last.
fn launch_triton(dev: &CudaDevice, f: &TritonFn, grid: usize, ptrs: &[DevPtr], ints: &[u32], what: &str) -> Result<()> {
    if ptrs.len() + ints.len() + 2 != f.params {
        return Err(err(format!("{what}: {} parameters for a kernel of {}", ptrs.len() + ints.len() + 2, f.params)));
    }
    if let Some(p) = ptrs.iter().find(|p| !p.is_multiple_of(16)) {
        return Err(err(format!("{what}: pointer {p:#x} is not 16-byte aligned (the cubin assumes it)")));
    }
    if grid == 0 {
        return Ok(());
    }
    let l = dev.s2_loaded()?;
    let mut ptrs: Vec<u64> = ptrs.to_vec();
    let mut ints: Vec<u32> = ints.to_vec();
    let (mut global_scratch, mut profile_scratch) = (0u64, 0u64);
    let mut params: Vec<*mut c_void> = ptrs.iter_mut().map(|x| x as *mut u64 as *mut c_void).collect();
    params.extend(ints.iter_mut().map(|x| x as *mut u32 as *mut c_void));
    params.push(&mut global_scratch as *mut u64 as *mut c_void);
    params.push(&mut profile_scratch as *mut u64 as *mut c_void);
    let grid = u32::try_from(grid).map_err(|_| err(format!("{what}: grid")))?;
    let config = LaunchConfig { grid: [grid, 1, 1], block: [f.block, 1, 1], shared: f.shared, stream: dev.raw_stream(), attrs: std::ptr::null_mut(), num_attrs: 0 };
    cu_ok(unsafe { (l.cu.launch_ex)(&config, f.func, params.as_mut_ptr(), std::ptr::null_mut()) }, what)
}

pub(super) fn mtp_rotate(dev: &CudaDevice, r: &super::RotateLaunch) -> Result<()> {
    let t = dev.mtp_triton.as_ref().ok_or_else(|| err("the kit has no MTP Triton cubins"))?;
    let ptrs = [r.input_ids, r.extend_start_loc, r.extend_seq_lens, r.topk_index, r.select_index];
    launch_triton(dev, &t.rotate, r.bs, &ptrs, &[], "cuLaunchKernelEx (draft rotation)")
}

pub(super) fn mtp_fill(dev: &CudaDevice, f: &super::FillLaunch) -> Result<()> {
    let t = dev.mtp_triton.as_ref().ok_or_else(|| err("the kit has no MTP Triton cubins"))?;
    let variant = f.variant()?;
    let k = t.fill.get(&variant).ok_or_else(|| err(format!("the kit has no draft prepare cubin {variant}")))?;
    // temperatures and src_temperatures are seq_lens, as the competitor passes them without temperatures.
    let ptrs = [
        f.input_ids,
        f.positions,
        f.out_cache_loc,
        f.src_input_ids,
        f.src_positions,
        f.src_out_cache_loc,
        f.seq_lens,
        f.req_pool_indices,
        f.num_correct_drafts,
        f.num_accept_tokens,
        f.select_index,
        f.seq_lens,
        f.src_seq_lens,
        f.src_req_pool_indices,
        f.src_num_correct_drafts,
        f.src_num_accept_tokens,
        f.seq_lens,
        f.hidden_states,
        f.src_hidden_states,
        f.global_num_tokens,
        f.global_num_tokens_for_logprob,
    ];
    let num_token_programs = f.max_num_token.div_ceil(super::FillLaunch::BLOCK_TOK);
    let all = [
        f.num_tokens,
        f.max_num_token,
        f.raw_bs,
        f.bs,
        f.max_bs,
        f.num_tokens_per_bs,
        f.num_front_tokens,
        f.seq_len_fill_value,
        f.num_tokens * f.hidden,
        f.num_global,
        num_token_programs,
    ];
    // An integer equal to 1 is a constant of the cubin, not a parameter.
    let ints = all.iter().filter(|&&x| x != 1).map(|&x| u32::try_from(x).map_err(|_| err("a draft prepare integer"))).collect::<Result<Vec<u32>>>()?;
    launch_triton(dev, k, f.grid(), &ptrs, &ints, "cuLaunchKernelEx (draft prepare)")
}

impl Comm for CudaDevice {
    fn comm_init(&mut self, rdv: &Rendezvous) -> Result<()> {
        if rdv.world != WORLD {
            return Err(err("the S2 group is 8 ranks"));
        }
        let rank = rdv.rank;
        let stream = self.raw_stream();
        // NCCL: rank 0's unique id, one communicator, the warm-up all-reduce of one float (pynccl's init).
        let id = {
            let l = self.s2_loaded()?;
            if rank == 0 {
                let mut id = NcclUniqueId { internal: [0; 128] };
                nccl_ok(l, unsafe { (l.nccl.unique_id)(&mut id) }, "ncclGetUniqueId")?;
                rdv.publish("ncclid", &id.internal)?;
            }
            let bytes = rdv.read("ncclid", 0)?;
            let mut id = NcclUniqueId { internal: [0; 128] };
            if bytes.len() != 128 {
                return Err(err("the NCCL unique id is not 128 bytes"));
            }
            id.internal.copy_from_slice(&bytes);
            id
        };
        let mut comm = std::ptr::null_mut();
        {
            let l = self.s2_loaded()?;
            nccl_ok(l, unsafe { (l.nccl.init_rank)(&mut comm, WORLD as i32, id, rank as i32) }, "ncclCommInitRank")?;
        }
        let warm = self.alloc(4)?;
        self.memset_zero(warm, 4)?;
        {
            let l = self.s2_loaded()?;
            nccl_ok(
                l,
                unsafe { (l.nccl.all_reduce)(warm as *const c_void, warm as *mut c_void, 1, NCCL_F32, NCCL_SUM, comm, stream) },
                "ncclAllReduce (warm-up)",
            )?;
        }
        self.sync()?;
        if self.s4_loaded.is_some() {
            let communicator = self.symmetric_communicator(rdv)?;
            let s = self.s2.as_mut().ok_or_else(|| err("S2 runtime not open"))?;
            s.nccl_comm = comm;
            s.communicator = Some(communicator);
            return rdv.barrier("commready");
        }
        // The push plane: one zeroed slab per rank, exchanged by IPC handle; then a barrier.
        let slab_bytes = 2 * WORLD * PUSH_SLOT_BYTES;
        let slab = self.alloc(slab_bytes)?;
        self.memset_zero(slab, slab_bytes)?;
        self.sync()?;
        let mut handle = IpcHandle { reserved: [0; 64] };
        {
            let l = self.s2_loaded()?;
            rt_ok(l, unsafe { (l.rt.ipc_get)(&mut handle, slab as *mut c_void) }, "cudaIpcGetMemHandle")?;
        }
        rdv.publish("caripc", &handle.reserved)?;
        let handles = rdv.gather("caripc")?;
        let mut slabs = Vec::with_capacity(WORLD);
        for (r, h) in handles.iter().enumerate() {
            if r == rank {
                slabs.push(slab);
                continue;
            }
            let mut ih = IpcHandle { reserved: [0; 64] };
            if h.len() != 64 {
                return Err(err(format!("rank {r}'s IPC handle is not 64 bytes")));
            }
            ih.reserved.copy_from_slice(h);
            let mut p = std::ptr::null_mut();
            let l = self.s2_loaded()?;
            rt_ok(l, unsafe { (l.rt.ipc_open)(&mut p, ih, IPC_LAZY_ENABLE_PEER_ACCESS) }, "cudaIpcOpenMemHandle")?;
            slabs.push(p as DevPtr);
        }
        rdv.barrier("carzeroed")?;
        let counter = self.alloc(PUSH_BLOCKS * 4)?;
        self.memset_zero(counter, PUSH_BLOCKS * 4)?;
        self.sync()?;
        // PushPlane(rank, world, workspaces=[8 x uint8 [16, slot]], counter=uint8 [148, 4], mc=0), then
        // Communicator(push, None).
        let (push_init, comm_ctor) = {
            let l = self.s2_loaded()?;
            (l.push_init, l.comm_init)
        };
        let mut views = Vec::with_capacity(WORLD);
        for &p in &slabs {
            let t = TensorArg::contiguous(p, Dt::U8, &[2 * WORLD as i64, PUSH_SLOT_BYTES as i64]);
            views.push(tensor_object(self.s2_loaded()?, &t, self.device_id)?);
        }
        let array = ffi_array(&self.tvm, &views);
        for v in &views {
            self.release(*v);
        }
        let array = array?;
        let counter_view = TensorArg::contiguous(counter, Dt::U8, &[PUSH_BLOCKS as i64, 4]);
        let mut frame = Frame::new(vec![
            super::ffi::Arg::Int(rank as i64),
            super::ffi::Arg::Int(WORLD as i64),
            super::ffi::Arg::Prebuilt(array),
            super::ffi::Arg::Tensor(counter_view),
            super::ffi::Arg::Int(0),
        ]);
        let mut push = Any::NONE;
        let anys = frame.marshal(self.device_id, None).to_vec();
        let rc = unsafe { (self.tvm.call)(push_init, anys.as_ptr() as *mut Any, anys.len() as i32, &mut push) };
        self.release(array);
        if rc != 0 {
            return Err(err(self.tvm.take_error("PushPlane.__ffi_init__")));
        }
        let mut args = [push, Any::NONE];
        let mut communicator = Any::NONE;
        let rc = unsafe { (self.tvm.call)(comm_ctor, args.as_mut_ptr(), 2, &mut communicator) };
        self.release(push);
        if rc != 0 {
            return Err(err(self.tvm.take_error("Communicator.__ffi_init__")));
        }
        let s = self.s2.as_mut().ok_or_else(|| err("S2 runtime not open"))?;
        s.nccl_comm = comm;
        s.communicator = Some(communicator);
        s.slabs = slabs;
        rdv.barrier("commready")
    }

    fn all_reduce(&mut self, input: DevPtr, out: DevPtr, elems: usize) -> Result<()> {
        let comm = self.s2.as_ref().and_then(|s| s.communicator).ok_or_else(|| err("comm_init first"))?;
        if self.s4_loaded.is_none() && backend::custom_all_reduce_algo(elems * 2) == Some("2shot_pull") {
            return Err(err(format!("a {}-byte gather needs the pull plane (an S4 kit)", elems * 2)));
        }
        if !elems.is_multiple_of(backend_cols()) {
            return Err(err("the gathered buffer is whole rows"));
        }
        let rows = (elems / backend_cols()) as i64;
        let t = TensorArg::contiguous(input, Dt::Bf16, &[rows, backend_cols() as i64]);
        let args = backend::all_reduce_args(comm, &t)
            .ok_or_else(|| err(format!("a {}-byte gather is above the custom all-reduce this engine binds", elems * 2)))?;
        let mut frame = Frame::new(args);
        let result = self.call_any(Entry::AllReduce, &mut frame)?;
        if result.type_index < super::ffi::TI_STATIC_OBJECT_BEGIN {
            return Err(err("all_reduce returned no tensor"));
        }
        let src = tensor_data(result);
        let r = self.copy_2d(out, elems * 2, src, elems * 2, elems * 2, 1);
        self.release(result);
        r
    }

    fn nccl_all_reduce(&mut self, buf: DevPtr, elems: usize) -> Result<()> {
        if self.capturing() {
            return Err(err("the NCCL all-reduce inside the graph capture"));
        }
        if backend::custom_all_reduce_algo(elems * 2).is_some() {
            return Err(err(format!("a {}-byte gather belongs to the custom all-reduce", elems * 2)));
        }
        let comm = self.s2.as_ref().map(|s| s.nccl_comm).filter(|c| !c.is_null()).ok_or_else(|| err("comm_init first"))?;
        let stream = self.raw_stream();
        let l = self.s2_loaded()?;
        nccl_ok(
            l,
            unsafe { (l.nccl.all_reduce)(buf as *const c_void, buf as *mut c_void, elems, NCCL_BF16, NCCL_SUM, comm, stream) },
            "ncclAllReduce",
        )
    }

    fn reduce_scatterv(&mut self, input: DevPtr, out: DevPtr, sizes: &[usize], cols: usize) -> Result<()> {
        let comm = self.s2.as_ref().map(|s| s.nccl_comm).filter(|c| !c.is_null()).ok_or_else(|| err("comm_init first"))?;
        let stream = self.raw_stream();
        let l = self.s2_loaded()?;
        nccl_ok(l, unsafe { (l.nccl.group_start)() }, "ncclGroupStart")?;
        let mut offset = 0usize;
        for (root, &n) in sizes.iter().enumerate() {
            let chunk = input + (offset * cols * 2) as u64;
            let rc = unsafe {
                (l.nccl.reduce)(chunk as *const c_void, out as *mut c_void, n * cols, NCCL_BF16, NCCL_SUM, root as i32, comm, stream)
            };
            if rc != 0 {
                unsafe { (l.nccl.group_end)() };
                return nccl_ok(l, rc, "ncclReduce");
            }
            offset += n;
        }
        nccl_ok(l, unsafe { (l.nccl.group_end)() }, "ncclGroupEnd")
    }
}

impl CudaDevice {
    /// `CustomAllReduceV2._init_workspace` for world 8: one symmetric allocation per rank, `[16 push slots of
    /// 2 MiB | the 16 MiB pull buffer | 96 semaphores of 128 bytes]`, zeroed, with its multicast mapping;
    /// `PushPlane(rank, 8, workspaces=[16, 2 MiB] views, counter=uint8 [148, 4], mc_workspace=mc + 0)`,
    /// `PullPlane(rank, 8, workspaces=[16 MiB] views, semaphores=[96, 128] views, mc_workspace=mc + pull,
    /// mc_semaphore=mc + semaphores)`, `Communicator(push, pull)` and `set_pull_multicast_blocks(32)`.
    fn symmetric_communicator(&mut self, rdv: &Rendezvous) -> Result<Any> {
        let (pull_off, sem_off, total) = backend::ar_layout(WORLD);
        let rank = rdv.rank;
        let device = self.device_id;
        let stream = self.raw_stream();
        let sym = {
            let l = self.s4_loaded.as_ref().ok_or_else(|| err("the symmetric plane needs an S4 kit"))?;
            let memset = self.s2_loaded()?.rt.memset_async;
            let mut zero = |p: DevPtr, n: usize| -> Result<()> {
                let rc = unsafe { memset(p as *mut c_void, 0, n, stream) };
                if rc != 0 {
                    return Err(err(format!("cudaMemsetAsync (symmetric allocation): error {rc}")));
                }
                Ok(())
            };
            super::cuda_s4::build_symmetric(&l.vmm, rdv, device, total, &mut zero)?
        };
        self.sync()?;
        rdv.barrier("symmzeroed")?;
        let counter = self.alloc(backend::AR_PUSH_BLOCKS * 4)?;
        self.memset_zero(counter, backend::AR_PUSH_BLOCKS * 4)?;
        self.sync()?;
        let (push_init, pull_init, comm_ctor, set_mc) = {
            let l = self.s2_loaded()?;
            (l.push_init, l.pull_init, l.comm_init, l.comm_set_mc_blocks)
        };
        let views = |dev: &CudaDevice, offset: usize, shape: &[i64]| -> Result<Any> {
            let mut objs = Vec::with_capacity(WORLD);
            for &p in &sym.peers {
                let t = TensorArg::contiguous(p + offset as u64, Dt::U8, shape);
                objs.push(tensor_object(dev.s2_loaded()?, &t, dev.device_id)?);
            }
            let array = ffi_array(&dev.tvm, &objs);
            for o in &objs {
                dev.release(*o);
            }
            array
        };
        let call = |dev: &CudaDevice, f: *mut c_void, frame: &mut Frame, what: &str| -> Result<Any> {
            let anys = frame.marshal(dev.device_id, None).to_vec();
            let mut out = Any::NONE;
            let rc = unsafe { (dev.tvm.call)(f, anys.as_ptr() as *mut Any, anys.len() as i32, &mut out) };
            if rc != 0 {
                return Err(err(dev.tvm.take_error(what)));
            }
            Ok(out)
        };
        let mc = sym.multicast;
        let push_ws = views(self, 0, &[2 * WORLD as i64, backend::AR_PUSH_SLOT_BYTES as i64])?;
        let mut frame = Frame::new(vec![
            super::ffi::Arg::Int(rank as i64),
            super::ffi::Arg::Int(WORLD as i64),
            super::ffi::Arg::Prebuilt(push_ws),
            super::ffi::Arg::Tensor(TensorArg::contiguous(counter, Dt::U8, &[backend::AR_PUSH_BLOCKS as i64, 4])),
            super::ffi::Arg::Int(mc as i64),
        ]);
        let push = call(self, push_init, &mut frame, "PushPlane.__ffi_init__");
        self.release(push_ws);
        let push = push?;
        let pull_ws = views(self, pull_off, &[backend::AR_PULL_BYTES as i64])?;
        let sems = views(self, sem_off, &[backend::AR_PULL_BLOCKS as i64, backend::AR_SEMAPHORE_BYTES as i64])?;
        let mut frame = Frame::new(vec![
            super::ffi::Arg::Int(rank as i64),
            super::ffi::Arg::Int(WORLD as i64),
            super::ffi::Arg::Prebuilt(pull_ws),
            super::ffi::Arg::Prebuilt(sems),
            super::ffi::Arg::Int((mc + pull_off as u64) as i64),
            super::ffi::Arg::Int((mc + sem_off as u64) as i64),
        ]);
        let pull = call(self, pull_init, &mut frame, "PullPlane.__ffi_init__");
        self.release(pull_ws);
        self.release(sems);
        let pull = pull?;
        let mut args = [push, pull];
        let mut communicator = Any::NONE;
        let rc = unsafe { (self.tvm.call)(comm_ctor, args.as_mut_ptr(), 2, &mut communicator) };
        self.release(push);
        self.release(pull);
        if rc != 0 {
            return Err(err(self.tvm.take_error("Communicator.__ffi_init__")));
        }
        let mut args = [communicator, Any { type_index: super::ffi::TI_INT, pad: 0, value: backend::AR_MC_BLOCKS as u64 }];
        let mut none = Any::NONE;
        if unsafe { (self.tvm.call)(set_mc, args.as_mut_ptr(), 2, &mut none) } != 0 {
            return Err(err(self.tvm.take_error("Communicator.set_pull_multicast_blocks")));
        }
        self.s4_symmetric = Some(sym);
        Ok(communicator)
    }
}

/// The custom all-reduce's storage of an S4 device, for the run report.
pub(super) fn symmetric_report(dev: &CudaDevice) -> serde_json::Value {
    let (pull, sem, total) = backend::ar_layout(WORLD);
    match &dev.s4_symmetric {
        Some(s) => serde_json::json!({"symmetric_bytes": s.bytes, "mapped_bytes": s.mapped_bytes, "granularity": s.granularity,
                                      "mc_granularity": s.mc_granularity, "multicast": s.multicast != 0, "pull_offset": pull,
                                      "semaphore_offset": sem, "total": total, "mc_blocks": backend::AR_MC_BLOCKS}),
        None => serde_json::Value::Null,
    }
}

fn backend_cols() -> usize {
    crate::mimo::layer0::HIDDEN
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_and_reflection_structs_match_the_c_headers() {
        assert_eq!(std::mem::size_of::<LaunchAttr>(), 72);
        assert_eq!(std::mem::offset_of!(LaunchConfig, stream), 32);
        assert_eq!(std::mem::offset_of!(LaunchConfig, num_attrs), 48);
        assert_eq!(std::mem::size_of::<LaunchConfig>(), 56);
        assert_eq!(std::mem::offset_of!(TypeInfo, num_methods), 44);
        assert_eq!(std::mem::offset_of!(TypeInfo, methods), 56);
        assert_eq!(std::mem::size_of::<MethodInfo>(), 72);
        assert_eq!(std::mem::offset_of!(MethodInfo, method), 56);
        assert_eq!(std::mem::offset_of!(DlManaged, ctx), 48);
        assert_eq!(std::mem::offset_of!(DlManagedVersioned, dl), 32);
        assert_eq!(std::mem::size_of::<NcclUniqueId>(), 128);
    }

    #[test]
    fn elf_symbols_reject_non_elf() {
        assert!(elf_symbols(b"not an elf at all, padding padding padding padding padding padding").is_err());
    }
}
