//! Device memory for the layer driver, and the mode switch that chooses it.
//!
//! Why this module exists: every device kernel launcher validates its buffers with
//! `require_device()` (`w5g1_mhc_cuda.cu:200`, `cudaPointerGetAttributes`), which
//! turns "a host pointer reached the kernel" into a clean `D41F_ERR_INVALID`.
//! That gate is correct and must not be weakened. It does mean, however, that a
//! driver which builds all of its buffers on the host cannot run a single device
//! step: the very first call is refused, and the refusal is about the driver, not
//! about the kernel.
//!
//! So a buffer has two modes. `LAYER0_BUFFERS=device` (or `--check-device`) makes
//! the intermediates and the tap outputs live in `cudaMalloc` memory; the default
//! is `host`, which keeps the sandbox able to run the descriptor gates and the
//! refusal path with no CUDA at all.
//!
//! The backend is a small function table rather than direct `extern "C"` calls so
//! that the default build links without libcudart (there is no `cudaMalloc`
//! reference unless the `cuda-mem` feature is on) while a device build gets the
//! real thing. Tests install a fake table with counters, which is also how the
//! "no host pointer reaches an entry" assertion is checked without a GPU.

use core::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

// ---------------------------------------------------------------------------
// the backend table
// ---------------------------------------------------------------------------

/// The four CUDA calls a device buffer needs, plus the pointer-class query.
///
/// `is_device` is the query the launchers make in C++; here it decides whether a
/// buffer may be handed to an entry, so a fake can answer it without a driver.
pub struct CudaOps {
    pub name: &'static str,
    pub malloc: fn(usize) -> Result<*mut c_void, String>,
    pub free: fn(*mut c_void) -> Result<(), String>,
    pub h2d: fn(*mut c_void, &[u8]) -> Result<(), String>,
    pub d2h: fn(&mut [u8], *const c_void) -> Result<(), String>,
    pub is_device: fn(*const c_void) -> bool,
    /// Writes `value` into `len` bytes of `ptr`.
    ///
    /// A separate op from `h2d` on purpose: zeroing a device buffer is not a transfer, and modelling it
    /// as one made every `Buffer::zeros` cost an H2D and broke the tests that count them. The mock table
    /// refuses it, the fake records it, and the real one calls `cudaMemset`.
    pub memset: fn(*mut c_void, u8, usize, *mut c_void) -> Result<(), String>,
    /// Allocates page-locked host memory (`cudaHostAlloc`).
    ///
    /// The capture prerequisite: a stream-ordered `cudaMemcpyAsync` may only be
    /// recorded into a graph when its host side is page-locked, and a pageable
    /// source makes the copy effectively synchronous. The staging arena puts
    /// every per-step transfer's bytes here before it enqueues the copy.
    pub host_alloc: fn(usize) -> Result<*mut c_void, String>,
    pub host_free: fn(*mut c_void) -> Result<(), String>,
    /// `cudaMemcpyAsync` H2D: `dst` device, `src` page-locked host.
    pub h2d_async: fn(*mut c_void, *const c_void, usize, *mut c_void) -> Result<(), String>,
    /// `cudaMemcpyAsync` D2H: `dst` page-locked host, `src` device.
    pub d2h_async: fn(*mut c_void, *const c_void, usize, *mut c_void) -> Result<(), String>,
    /// `cudaMemcpyAsync` D2D: both sides are device allocations. The KV store's
    /// sixteen-byte scale-plane interleave is this copy, not a host round trip.
    pub d2d_async: fn(*mut c_void, *const c_void, usize, *mut c_void) -> Result<(), String>,
    /// `cudaMemcpyBatchAsync`: `dsts[i] <- srcs[i]` for `sizes[i]` bytes in one call, the direction
    /// of each copy taken from its addresses (device and page-locked host memory share one address
    /// space), with the location hints `BatchHint` names. The batch is stream ordered as a whole,
    /// but the copies inside it run in no particular order, so it only ever receives independent
    /// copies ([`d2d_batch_async`] and the host tier check).
    pub batch_async: fn(&[*mut c_void], &[*const c_void], &[usize], *mut c_void, BatchHint) -> Result<(), String>,
    /// `cudaStreamCreateWithFlags(cudaStreamNonBlocking)`: a stream on the calling thread's device
    /// (the host tier's load and backup streams).
    pub stream_new: fn() -> Result<*mut c_void, String>,
    /// `cudaMemcpy2DAsync` D2D: `height` rows of `width` bytes, `src` rows
    /// `spitch` apart and `dst` rows `dpitch` apart. The compressor's
    /// 128-wide slice output lands in a 512-wide row block with one call instead
    /// of one per row.
    pub d2d_2d_async: fn(
        *mut c_void,
        usize,
        *const c_void,
        usize,
        usize,
        usize,
        *mut c_void,
    ) -> Result<(), String>,
    /// `cudaGraphGetNodes`: how many nodes `graph` holds.
    ///
    /// The capture gate's instrument. A captured step's node count is the one
    /// number a change to a captured path must not move accidentally: the graph
    /// still launches and its bytes can still be right while a node appeared (or
    /// vanished), and the count is what makes that visible before it becomes a
    /// per-step cost regression or a missing write. A null graph is a refusal,
    /// not a zero: 0 is a real answer for an empty graph.
    pub graph_nodes: fn(*mut c_void) -> Result<usize, String>,
    pub event_new: fn(bool) -> Result<*mut c_void, String>,
    pub event_record: fn(*mut c_void, *mut c_void) -> Result<(), String>,
    /// `cudaStreamWaitEvent`: makes `stream` wait for `event`.
    ///
    /// The fork's join primitive, and the one CUDA call a two-lane decode step was
    /// missing: a lane hands work out by recording an event on it, and a fork is
    /// only a fork if another lane can be made to wait for that event. The flags
    /// argument is `cudaEventWaitDefault` (zero); the external-event flag is
    /// not bound, because a fork inside one device and one process has no use for
    /// it.
    pub stream_wait_event: fn(*mut c_void, *mut c_void, u32) -> Result<(), String>,
    /// True when the event has completed. The staging arena asks this before it
    /// reuses a page-locked slot: writing a slot the device is still reading is
    /// the same silent-wrong-answer class as reusing a pooled buffer early.
    pub event_query: fn(*mut c_void) -> Result<bool, String>,
    pub event_sync: fn(*mut c_void) -> Result<(), String>,
    pub event_free: fn(*mut c_void),
}

static OPS: std::sync::atomic::AtomicPtr<CudaOps> =
    std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Installs the process-wide backend. Called once by `install_default`, and by
/// the tests with the fake table.
pub fn install(ops: &'static CudaOps) {
    OPS.store(ops as *const CudaOps as *mut CudaOps, std::sync::atomic::Ordering::SeqCst);
}

/// The active backend, installing this build's default on first use.
pub fn ops() -> &'static CudaOps {
    let installed = OPS.load(std::sync::atomic::Ordering::SeqCst);
    if installed.is_null() {
        install_default();
        // SAFETY: `install_default` has just stored a `'static` table.
        return unsafe { &*OPS.load(std::sync::atomic::Ordering::SeqCst) };
    }
    // SAFETY: the table is `'static` and never removed.
    unsafe { &*installed }
}

/// Name of the active backend, for the manifest and `--plan`.
pub fn backend() -> &'static str {
    ops().name
}

/// The backend this build was compiled with, without installing it (a build-time
/// fact, so tests can assert it without touching the process-wide table).
pub fn compiled_backend() -> &'static str {
    #[cfg(feature = "cuda-mem")]
    {
        real::OPS.name
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        missing::OPS.name
    }
}

/// Installs the backend this build was compiled with: the real CUDA runtime when
/// the `cuda-mem` feature is on, otherwise a table that names the missing build.
pub fn install_default() -> &'static str {
    #[cfg(feature = "cuda-mem")]
    {
        install(&real::OPS);
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        install(&missing::OPS);
    }
    backend()
}

fn fail(what: &str, code: i32) -> String {
    format!("{what} failed with CUDA error {code}")
}

/// `cudaErrorMemoryAllocation`: the device has not enough free memory for the request.
const MEMORY_ALLOCATION: i32 = 2;

/// True when an allocation error is the device running out of memory: the runtime's
/// `cudaErrorMemoryAllocation` as [`fail`] words it, or a stand-in backend's "out of memory".
/// The allocation pool's out-of-memory retry keys on it.
pub fn is_out_of_memory(error: &str) -> bool {
    error.ends_with(&format!("failed with CUDA error {MEMORY_ALLOCATION}")) || error.contains("out of memory")
}

/// The default table: the build has no CUDA runtime, and every device buffer
/// allocation says exactly that instead of dereferencing a host pointer.
mod missing {
    use super::CudaOps;
    use core::ffi::c_void;

    fn malloc(_bytes: usize) -> Result<*mut c_void, String> {
        Err("this build has no CUDA memory backend: rebuild with --features cuda-mem \
             (and a CUDA toolkit on the link path) to run LAYER0_BUFFERS=device"
            .to_string())
    }

    fn free(_ptr: *mut c_void) -> Result<(), String> {
        Err("no CUDA memory backend".to_string())
    }

    fn h2d(_dst: *mut c_void, _src: &[u8]) -> Result<(), String> {
        Err("no CUDA memory backend".to_string())
    }

    fn d2h(_dst: &mut [u8], _src: *const c_void) -> Result<(), String> {
        Err("no CUDA memory backend".to_string())
    }

    fn is_device(_ptr: *const c_void) -> bool {
        false
    }

    fn memset(_ptr: *mut c_void, _value: u8, _len: usize, _stream: *mut c_void) -> Result<(), String> {
        Err("the mock backend has no device memory to memset".to_string())
    }

    fn host_alloc(_bytes: usize) -> Result<*mut c_void, String> {
        Err("no CUDA memory backend".to_string())
    }

    fn host_free(_ptr: *mut c_void) -> Result<(), String> {
        Err("no CUDA memory backend".to_string())
    }

    fn h2d_async(
        _dst: *mut c_void,
        _src: *const c_void,
        _len: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("no CUDA memory backend".to_string())
    }

    fn d2h_async(
        _dst: *mut c_void,
        _src: *const c_void,
        _len: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("no CUDA memory backend".to_string())
    }

    fn d2d_async(
        _dst: *mut c_void,
        _src: *const c_void,
        _len: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("no CUDA memory backend".to_string())
    }

    fn batch_async(
        _dsts: &[*mut c_void],
        _srcs: &[*const c_void],
        _sizes: &[usize],
        _stream: *mut c_void,
        _hint: super::BatchHint,
    ) -> Result<(), String> {
        Err("no CUDA memory backend".to_string())
    }

    fn stream_new() -> Result<*mut c_void, String> {
        Err("no CUDA stream backend".to_string())
    }

    fn d2d_2d_async(
        _dst: *mut c_void,
        _dpitch: usize,
        _src: *const c_void,
        _spitch: usize,
        _width: usize,
        _height: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("no CUDA memory backend".to_string())
    }

    fn graph_nodes(_graph: *mut c_void) -> Result<usize, String> {
        Err("no CUDA graph backend: this build has no driver to ask for a node count".to_string())
    }

    fn event_new(_blocking: bool) -> Result<*mut c_void, String> {
        Err("no CUDA memory backend".to_string())
    }

    fn event_record(_event: *mut c_void, _stream: *mut c_void) -> Result<(), String> {
        Err("no CUDA memory backend".to_string())
    }

    fn stream_wait_event(
        _stream: *mut c_void,
        _event: *mut c_void,
        _flags: u32,
    ) -> Result<(), String> {
        Err("no CUDA stream backend: this build cannot make one stream wait on an event"
            .to_string())
    }

    fn event_query(_event: *mut c_void) -> Result<bool, String> {
        Err("no CUDA memory backend".to_string())
    }

    fn event_sync(_event: *mut c_void) -> Result<(), String> {
        Err("no CUDA memory backend".to_string())
    }

    fn event_free(_event: *mut c_void) {}

    pub static OPS: CudaOps = CudaOps {
        name: "no-cuda",
        malloc,
        free,
        h2d,
        d2h,
        is_device,
        memset,
        host_alloc,
        host_free,
        h2d_async,
        d2h_async,
        d2d_async,
        batch_async,
        stream_new,
        d2d_2d_async,
        graph_nodes,
        event_new,
        event_record,
        stream_wait_event,
        event_query,
        event_sync,
        event_free,
    };
}

/// The real table. Compiled only with `cuda-mem`, which is also the feature that
/// makes `build.rs` put `libcudart` on the link line, so the sandbox never sees
/// an undefined `cudaMalloc`.
#[cfg(feature = "cuda-mem")]
mod real {
    use super::{fail, CudaOps};
    use core::ffi::c_void;
    use std::sync::Mutex;

    /// cudaMemcpyKind
    const H2D: i32 = 1;
    const D2H: i32 = 2;
    const D2D: i32 = 3;

    extern "C" {
        fn cudaSetDevice(device: core::ffi::c_int) -> i32;
        fn cudaGetDevice(device: *mut core::ffi::c_int) -> i32;
        fn cudaGetDeviceFlags(flags: *mut u32) -> i32;
        fn cudaSetDeviceFlags(flags: u32) -> i32;
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn cudaMemset(ptr: *mut c_void, value: core::ffi::c_int, count: usize) -> i32;
        fn cudaDeviceSynchronize() -> i32;
        fn cudaPointerGetAttributes(attributes: *mut PointerAttributes, ptr: *const c_void) -> i32;
        fn cudaGetLastError() -> i32;
        fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
        fn cudaEventCreate(event: *mut *mut c_void) -> i32;
        fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
        fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> i32;
        fn cudaEventSynchronize(event: *mut c_void) -> i32;
        fn cudaEventElapsedTime(millis: *mut f32, start: *mut c_void, end: *mut c_void) -> i32;
        fn cudaEventDestroy(event: *mut c_void) -> i32;
        fn cudaProfilerStart() -> i32;
        fn cudaProfilerStop() -> i32;
        // The pinned, stream-ordered copy path and the capture probe.
        fn cudaHostAlloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
        fn cudaFreeHost(ptr: *mut c_void) -> i32;
        fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            count: usize,
            kind: i32,
            stream: *mut c_void,
        ) -> i32;
        // CUDA 12.8+ (`cuda_runtime_api.h`, the 13.x signature without a fail index).
        fn cudaMemcpyBatchAsync(
            dsts: *const *mut c_void,
            srcs: *const *const c_void,
            sizes: *const usize,
            count: usize,
            attrs: *mut MemcpyAttributes,
            attrs_idxs: *mut usize,
            num_attrs: usize,
            stream: *mut c_void,
        ) -> i32;
        fn cudaMemcpy2DAsync(
            dst: *mut c_void,
            dpitch: usize,
            src: *const c_void,
            spitch: usize,
            width: usize,
            height: usize,
            kind: i32,
            stream: *mut c_void,
        ) -> i32;
        fn cudaMemsetAsync(
            ptr: *mut c_void,
            value: core::ffi::c_int,
            count: usize,
            stream: *mut c_void,
        ) -> i32;
        fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> i32;
        fn cudaEventQuery(event: *mut c_void) -> i32;
        fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> i32;
        fn cudaStreamDestroy(stream: *mut c_void) -> i32;
        fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        fn cudaStreamBeginCapture(stream: *mut c_void, mode: i32) -> i32;
        fn cudaStreamEndCapture(stream: *mut c_void, graph: *mut *mut c_void) -> i32;
        fn cudaStreamIsCapturing(stream: *mut c_void, status: *mut i32) -> i32;
        fn cudaThreadExchangeStreamCaptureMode(mode: *mut i32) -> i32;
        fn cudaGraphInstantiate(exec: *mut *mut c_void, graph: *mut c_void, flags: u64) -> i32;
        fn cudaGraphGetNodes(
            graph: *mut c_void,
            nodes: *mut *mut c_void,
            num_nodes: *mut usize,
        ) -> i32;
        fn cudaGraphLaunch(exec: *mut c_void, stream: *mut c_void) -> i32;
        fn cudaGraphExecDestroy(exec: *mut c_void) -> i32;
        fn cudaGraphDestroy(graph: *mut c_void) -> i32;
        fn cudaGetErrorString(code: i32) -> *const core::ffi::c_char;
    }

    /// `cudaEventDisableTiming`.
    pub(super) const EVENT_NO_TIMING: u32 = 0x02;
    /// `cudaHostAllocDefault`.
    pub(super) const HOST_ALLOC_DEFAULT: u32 = 0;
    /// `cudaStreamNonBlocking`: the capture stream must not be implicitly
    /// synchronised with the legacy default stream, because the legacy default
    /// stream cannot be captured and an implicit dependency on it invalidates a
    /// capture.
    pub(super) const STREAM_NON_BLOCKING: u32 = 0x01;
    /// `cudaStreamCaptureModeThreadLocal` / `cudaStreamCaptureModeRelaxed`.
    pub(super) const CAPTURE_THREAD_LOCAL: i32 = 1;
    pub(super) const CAPTURE_RELAXED: i32 = 2;
    /// `cudaErrorNotReady`.
    const NOT_READY: i32 = 600;

    /// The driver's text for one error code. Used where a bare integer would hide
    /// which API refused a call (the capture probe's whole product is that text).
    pub fn error_text(code: i32) -> String {
        // SAFETY: the runtime returns a static, NUL-terminated string.
        let ptr = unsafe { cudaGetErrorString(code) };
        if ptr.is_null() {
            return format!("CUDA error {code}");
        }
        // SAFETY: `ptr` is the runtime's static string.
        unsafe { core::ffi::CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
    }

    fn host_alloc(bytes: usize) -> Result<*mut c_void, String> {
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: `ptr` is a live out-parameter; the runtime writes it or fails.
        let code = unsafe { cudaHostAlloc(&mut ptr, bytes.max(1), HOST_ALLOC_DEFAULT) };
        if code != 0 {
            return Err(fail(&format!("cudaHostAlloc({bytes})"), code));
        }
        Ok(ptr)
    }

    fn host_free(ptr: *mut c_void) -> Result<(), String> {
        // SAFETY: `ptr` came from cudaHostAlloc and is released once.
        let code = unsafe { cudaFreeHost(ptr) };
        if code != 0 {
            return Err(fail("cudaFreeHost", code));
        }
        Ok(())
    }

    fn h2d_async(
        dst: *mut c_void,
        src: *const c_void,
        len: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // SAFETY: `dst` is a live device allocation, `src` is `len` readable
        // page-locked host bytes, and the stream is the caller's.
        let code = unsafe { cudaMemcpyAsync(dst, src, len, H2D, stream) };
        if code != 0 {
            return Err(fail("cudaMemcpyAsync(H2D)", code));
        }
        Ok(())
    }

    fn d2h_async(
        dst: *mut c_void,
        src: *const c_void,
        len: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // SAFETY: `dst` is `len` writable page-locked host bytes, `src` is a live
        // device allocation, and the stream is the caller's.
        let code = unsafe { cudaMemcpyAsync(dst, src, len, D2H, stream) };
        if code != 0 {
            return Err(fail("cudaMemcpyAsync(D2H)", code));
        }
        Ok(())
    }

    fn d2d_async(
        dst: *mut c_void,
        src: *const c_void,
        len: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // SAFETY: both sides are live device allocations of at least `len` bytes.
        let code = unsafe { cudaMemcpyAsync(dst, src, len, D2D, stream) };
        if code != 0 {
            return Err(fail("cudaMemcpyAsync(D2D)", code));
        }
        Ok(())
    }

    /// `cudaMemLocation` (`driver_types.h`): `type` and `id`, both C ints.
    #[repr(C)]
    pub(super) struct MemLocation {
        kind: i32,
        id: i32,
    }

    /// `cudaMemcpyAttributes` (`driver_types.h`): source access order, two location hints
    /// (ignored for memory that is neither managed nor allocated outside CUDA) and flags.
    #[repr(C)]
    pub(super) struct MemcpyAttributes {
        src_access_order: i32,
        src_loc_hint: MemLocation,
        dst_loc_hint: MemLocation,
        flags: u32,
    }

    /// `cudaMemcpySrcAccessOrderStream`: the source is read in stream order, as by
    /// `cudaMemcpyAsync`.
    const SRC_ACCESS_ORDER_STREAM: i32 = 1;
    /// `cudaMemLocationTypeDevice` and `cudaMemLocationTypeHost` (`driver_types.h`).
    const MEM_LOCATION_DEVICE: i32 = 1;
    const MEM_LOCATION_HOST: i32 = 2;

    fn batch_async(
        dsts: &[*mut c_void],
        srcs: &[*const c_void],
        sizes: &[usize],
        stream: *mut c_void,
        hint: super::BatchHint,
    ) -> Result<(), String> {
        if dsts.len() != srcs.len() || dsts.len() != sizes.len() {
            return Err("cudaMemcpyBatchAsync: destination, source and size lists differ in length".into());
        }
        if dsts.is_empty() {
            return Ok(());
        }
        // The location hints name page-locked host memory (id 0) and this device on the two sides
        // when the caller knows the direction, as SGLang's host-tier copies do; otherwise both stay
        // `cudaMemLocationTypeInvalid`.
        let none = || MemLocation { kind: 0, id: 0 };
        let host = || MemLocation { kind: MEM_LOCATION_HOST, id: 0 };
        let (src_loc_hint, dst_loc_hint) = match hint {
            super::BatchHint::None => (none(), none()),
            super::BatchHint::HostToDevice => (host(), MemLocation { kind: MEM_LOCATION_DEVICE, id: current_device()? }),
            super::BatchHint::DeviceToHost => (MemLocation { kind: MEM_LOCATION_DEVICE, id: current_device()? }, host()),
        };
        let mut attrs = [MemcpyAttributes {
            src_access_order: SRC_ACCESS_ORDER_STREAM,
            src_loc_hint,
            dst_loc_hint,
            flags: 0,
        }];
        let mut attrs_idxs = [0usize];
        // SAFETY: the three lists have `dsts.len()` entries, every pair names live device or
        // page-locked host memory of at least its size, one attribute applies from copy 0 on, and
        // the stream is the caller's (never the legacy default stream, which the call refuses).
        let code = unsafe {
            cudaMemcpyBatchAsync(dsts.as_ptr(), srcs.as_ptr(), sizes.as_ptr(), dsts.len(), attrs.as_mut_ptr(),
                                 attrs_idxs.as_mut_ptr(), 1, stream)
        };
        if code != 0 {
            return Err(fail("cudaMemcpyBatchAsync", code));
        }
        Ok(())
    }

    fn d2d_2d_async(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        // SAFETY: both sides are live device allocations; each of `height` source
        // rows is `width` readable bytes `spitch` apart, the destination has the
        // same rows `dpitch` apart, and the stream is the caller's.
        let code =
            unsafe { cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, D2D, stream) };
        if code != 0 {
            return Err(fail("cudaMemcpy2DAsync(D2D)", code));
        }
        Ok(())
    }

    fn ev_new(blocking: bool) -> Result<*mut c_void, String> {
        const EVENT_BLOCKING_SYNC: u32 = 0x01;
        let flags = EVENT_NO_TIMING | if blocking { EVENT_BLOCKING_SYNC } else { 0 };
        let mut event: *mut c_void = core::ptr::null_mut();
        // SAFETY: the out-parameter is writable and flags are CUDA event creation flags.
        let code = unsafe { cudaEventCreateWithFlags(&mut event, flags) };
        if code != 0 {
            return Err(fail("cudaEventCreateWithFlags", code));
        }
        if blocking {
            static REPORTED: std::sync::Once = std::sync::Once::new();
            REPORTED.call_once(|| println!("DS41F-COPY-EVENT-SCHEDULE flags={flags:#x}"));
        }
        Ok(event)
    }

    fn ev_record(event: *mut c_void, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: `event` is live and `stream` is the caller's (null = legacy).
        let code = unsafe { cudaEventRecord(event, stream) };
        if code != 0 {
            return Err(fail("cudaEventRecord", code));
        }
        Ok(())
    }

    /// `cudaStreamWaitEvent`: the stream that waits, the event a fork recorded.
    ///
    /// A null event is refused before the call: the runtime would answer
    /// `cudaErrorInvalidResourceHandle`, and the interesting fact is the caller's,
    /// not the driver's. A null stream is refused too - it means the legacy default
    /// stream, which this module keeps device work off. The flags argument must be
    /// `cudaEventWaitDefault`: the binding exists for a fork inside one device and
    /// one process, so the external-event flag has no meaning here and is refused by
    /// name rather than passed through to a driver that would accept it.
    fn stream_wait_event(
        stream: *mut c_void,
        event: *mut c_void,
        flags: u32,
    ) -> Result<(), String> {
        if event.is_null() {
            return Err("cudaStreamWaitEvent: the event handle is null".to_string());
        }
        if stream.is_null() {
            return Err(
                "cudaStreamWaitEvent: the stream is the legacy default stream, and a join names \
                 a lane"
                    .to_string(),
            );
        }
        if flags != 0 {
            return Err(format!(
                "cudaStreamWaitEvent: flags {flags} are not bound (only cudaEventWaitDefault)"
            ));
        }
        // SAFETY: both handles are live - the event came from an event create and
        // the stream from a stream create - and the caller owns both.
        let code = unsafe { cudaStreamWaitEvent(stream, event, flags) };
        if code != 0 {
            return Err(fail("cudaStreamWaitEvent", code));
        }
        Ok(())
    }

    fn ev_query(event: *mut c_void) -> Result<bool, String> {
        // SAFETY: `event` is live. `cudaEventQuery` reports readiness in its
        // return code rather than through the sticky-error state, so the code is
        // read directly and `cudaGetLastError` is deliberately not consulted.
        let code = unsafe { cudaEventQuery(event) };
        if code == 0 {
            return Ok(true);
        }
        if code == NOT_READY {
            return Ok(false);
        }
        Err(fail("cudaEventQuery", code))
    }

    fn ev_sync(event: *mut c_void) -> Result<(), String> {
        // SAFETY: `event` is live.
        let code = unsafe { cudaEventSynchronize(event) };
        if code != 0 {
            return Err(fail("cudaEventSynchronize", code));
        }
        Ok(())
    }

    fn ev_free(event: *mut c_void) {
        // SAFETY: `event` is live and destroyed once.
        let _ = unsafe { cudaEventDestroy(event) };
    }

    /// A capture stream: non-blocking, so it carries no implicit dependency on the
    /// legacy default stream (which cannot itself be captured).
    pub fn stream_create() -> Result<*mut c_void, String> {
        let mut stream: *mut c_void = core::ptr::null_mut();
        // SAFETY: `stream` is a live out-parameter.
        let code = unsafe { cudaStreamCreateWithFlags(&mut stream, STREAM_NON_BLOCKING) };
        if code != 0 {
            return Err(fail("cudaStreamCreateWithFlags", code));
        }
        Ok(stream)
    }

    /// Blocks until the stream is idle. During a capture this is exactly the call
    /// the thread-local error mode must refuse at the call site.
    pub fn stream_synchronize(stream: *mut c_void) -> Result<(), String> {
        // SAFETY: `stream` is a live stream handle.
        let code = unsafe { cudaStreamSynchronize(stream) };
        if code != 0 {
            return Err(format!(
                "cudaStreamSynchronize failed with CUDA error {code} ({})",
                error_text(code)
            ));
        }
        Ok(())
    }

    pub fn stream_destroy(stream: *mut c_void) -> Result<(), String> {
        // SAFETY: `stream` came from `stream_create` and is destroyed once.
        let code = unsafe { cudaStreamDestroy(stream) };
        if code != 0 {
            return Err(fail("cudaStreamDestroy", code));
        }
        Ok(())
    }

    pub fn stream_begin_capture(stream: *mut c_void, mode: i32) -> Result<(), String> {
        // SAFETY: `stream` is a live, non-default stream; the runtime records the
        // capture state on it.
        let code = unsafe { cudaStreamBeginCapture(stream, mode) };
        if code != 0 {
            return Err(fail("cudaStreamBeginCapture", code));
        }
        Ok(())
    }

    pub fn stream_end_capture(stream: *mut c_void) -> Result<*mut c_void, String> {
        let mut graph: *mut c_void = core::ptr::null_mut();
        // SAFETY: `stream` is the stream the capture was begun on; `graph` is a
        // live out-parameter.
        let code = unsafe { cudaStreamEndCapture(stream, &mut graph) };
        if code != 0 {
            return Err(format!(
                "cudaStreamEndCapture failed with CUDA error {code} ({})",
                error_text(code)
            ));
        }
        Ok(graph)
    }

    pub fn stream_is_capturing(stream: *mut c_void) -> Result<bool, String> {
        let mut status = 0i32;
        // SAFETY: `status` is a live out-parameter.
        let code = unsafe { cudaStreamIsCapturing(stream, &mut status) };
        if code != 0 {
            return Err(fail("cudaStreamIsCapturing", code));
        }
        // cudaStreamCaptureStatusNone == 0.
        Ok(status != 0)
    }

    /// Installs the thread-local capture error mode and returns the previous one.
    ///
    /// This is the difference between "the capture failed at the end" and "the
    /// call that broke it failed". `cudaStreamCaptureModeThreadLocal` makes an
    /// unsafe API call report `cudaErrorStreamCaptureUnsupported` at that call
    /// instead of invalidating the capture silently and surfacing the error only
    /// when the graph is closed.
    pub fn exchange_capture_mode(mode: i32) -> Result<i32, String> {
        let mut previous = mode;
        // SAFETY: `previous` is a live in/out parameter.
        let code = unsafe { cudaThreadExchangeStreamCaptureMode(&mut previous) };
        if code != 0 {
            return Err(fail("cudaThreadExchangeStreamCaptureMode", code));
        }
        Ok(previous)
    }

    pub fn graph_instantiate(graph: *mut c_void) -> Result<*mut c_void, String> {
        let mut exec: *mut c_void = core::ptr::null_mut();
        // SAFETY: `graph` came from `stream_end_capture`; `exec` is an out-parameter.
        let code = unsafe { cudaGraphInstantiate(&mut exec, graph, 0) };
        if code != 0 {
            return Err(fail("cudaGraphInstantiate", code));
        }
        Ok(exec)
    }

    /// The number of nodes `graph` holds, through the runtime's own table.
    ///
    /// `cudaGraphGetNodes` accepts a null `nodes` array and then writes only the
    /// count, so no node array is allocated for a figure the caller reports as a
    /// number. A null graph is refused before the call: the runtime would answer
    /// `cudaErrorInvalidValue`, and a zero node count must mean an empty graph.
    pub fn graph_nodes(graph: *mut c_void) -> Result<usize, String> {
        if graph.is_null() {
            return Err("cudaGraphGetNodes: the graph handle is null".to_string());
        }
        let mut count = 0usize;
        // SAFETY: `graph` is a live graph from `stream_end_capture`; a null node
        // array asks the runtime for the count alone, and `count` is a live
        // out-parameter.
        let code = unsafe { cudaGraphGetNodes(graph, core::ptr::null_mut(), &mut count) };
        if code != 0 {
            return Err(fail("cudaGraphGetNodes", code));
        }
        Ok(count)
    }

    pub fn graph_launch(exec: *mut c_void, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: `exec` is live and `stream` is the caller's.
        let code = unsafe { cudaGraphLaunch(exec, stream) };
        if code != 0 {
            return Err(fail("cudaGraphLaunch", code));
        }
        Ok(())
    }

    pub fn graph_exec_destroy(exec: *mut c_void) {
        // SAFETY: `exec` is live and destroyed once.
        let _ = unsafe { cudaGraphExecDestroy(exec) };
    }

    pub fn graph_destroy(graph: *mut c_void) {
        // SAFETY: `graph` is live and destroyed once.
        let _ = unsafe { cudaGraphDestroy(graph) };
    }

    pub fn last_error() -> i32 {
        // SAFETY: clears and returns the sticky error.
        unsafe { cudaGetLastError() }
    }

    pub(super) fn event_create(event: &mut *mut c_void) -> i32 {
        // SAFETY: `event` is a live out-parameter; the runtime writes it or fails.
        unsafe { cudaEventCreate(event) }
    }

    pub(super) fn event_record(event: *mut c_void, stream: *mut c_void) -> i32 {
        // SAFETY: `event` is a live handle from `event_create`; `stream` is the
        // caller's stream or null for the legacy default stream.
        unsafe { cudaEventRecord(event, stream) }
    }

    pub(super) fn event_sync(event: *mut c_void) -> i32 {
        // SAFETY: `event` is a live handle from `event_create`.
        unsafe { cudaEventSynchronize(event) }
    }

    pub(super) fn event_elapsed(start: *mut c_void, end: *mut c_void) -> Result<f32, String> {
        let mut millis = 0f32;
        // SAFETY: both events are live and recorded; the runtime writes `millis`.
        let code = unsafe { cudaEventElapsedTime(&mut millis, start, end) };
        if code != 0 {
            return Err(fail("cudaEventElapsedTime", code));
        }
        Ok(millis)
    }

    pub(super) fn event_destroy(event: *mut c_void) {
        // SAFETY: `event` is a live handle from `event_create` and is destroyed once.
        let _ = unsafe { cudaEventDestroy(event) };
    }

    pub(super) fn profiler_start() -> i32 {
        // SAFETY: no arguments; the runtime reports its own status.
        unsafe { cudaProfilerStart() }
    }

    pub(super) fn profiler_stop() -> i32 {
        // SAFETY: no arguments; the runtime reports its own status.
        unsafe { cudaProfilerStop() }
    }

    /// Waits for every stream to drain. The error code is returned rather than
    /// formatted here, because the caller names the failing call once.
    pub(super) fn device_sync() -> i32 {
        // SAFETY: no arguments; the runtime reports its own status.
        unsafe { cudaDeviceSynchronize() }
    }

    /// `(total, free)` bytes of the current device, through the runtime the build
    /// already links for `cudaMalloc`.
    pub(super) fn current_device() -> Result<i32, String> {
        let mut device = 0;
        // SAFETY: device is a writable runtime out-parameter.
        let code = unsafe { cudaGetDevice(&mut device) };
        if code != 0 {
            return Err(fail("cudaGetDevice", code));
        }
        Ok(device)
    }

    pub(super) fn mem_info() -> Result<(u64, u64), String> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: both arguments are live out-parameters; the call writes them or fails.
        let code = unsafe { cudaMemGetInfo(&mut free, &mut total) };
        if code != 0 {
            return Err(fail("cudaMemGetInfo", code));
        }
        Ok((total as u64, free as u64))
    }

    #[repr(C)]
    struct PointerAttributes {
        // The real struct is larger; only the fields the query needs are read and
        // the C side writes all of it, so the buffer is sized generously below.
        kind: i32,
        device: i32,
        device_pointer: *mut c_void,
        host_pointer: *mut c_void,
    }

    /// Pointers this process allocated, so `is_device` is a hash lookup in steady
    /// state. The launchers keep the same kind of set on the C++ side
    /// (`g_validated_pointers` in `w5g1_mhc_cuda.cu:196`).
    fn registry() -> &'static Mutex<std::collections::HashSet<usize>> {
        static REGISTRY: std::sync::OnceLock<Mutex<std::collections::HashSet<usize>>> =
            std::sync::OnceLock::new();
        REGISTRY.get_or_init(|| Mutex::new(std::collections::HashSet::new()))
    }

    fn malloc(bytes: usize) -> Result<*mut c_void, String> {
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: `ptr` is a live out-parameter; cudaMalloc writes it or fails.
        let code = unsafe { cudaMalloc(&mut ptr, bytes.max(1)) };
        if code != 0 {
            return Err(fail(&format!("cudaMalloc({bytes})"), code));
        }
        registry().lock().map_err(|e| e.to_string())?.insert(ptr as usize);
        Ok(ptr)
    }

    fn free(ptr: *mut c_void) -> Result<(), String> {
        if let Ok(mut set) = registry().lock() {
            set.remove(&(ptr as usize));
        }
        // SAFETY: `ptr` came from `malloc` above and is released once.
        let code = unsafe { cudaFree(ptr) };
        if code != 0 {
            return Err(fail("cudaFree", code));
        }
        Ok(())
    }

    fn h2d(dst: *mut c_void, src: &[u8]) -> Result<(), String> {
        // SAFETY: `dst` is a live device allocation of at least `src.len()` bytes.
        let code = unsafe { cudaMemcpy(dst, src.as_ptr().cast(), src.len(), H2D) };
        if code != 0 {
            return Err(fail("cudaMemcpy(H2D)", code));
        }
        Ok(())
    }

    fn memset(dst: *mut c_void, value: u8, len: usize, stream: *mut c_void) -> Result<(), String> {
        // SAFETY: `dst` is a live device allocation of at least `len` bytes, and
        // `stream` is the forward's stream (see [`super::stream_for_op`]).
        let code = unsafe { cudaMemsetAsync(dst, value as core::ffi::c_int, len, stream) };
        if code != 0 {
            return Err(fail("cudaMemsetAsync", code));
        }
        Ok(())
    }

    fn d2h(dst: &mut [u8], src: *const c_void) -> Result<(), String> {
        // SAFETY: `src` is a live device allocation of at least `dst.len()` bytes.
        let code = unsafe { cudaMemcpy(dst.as_mut_ptr().cast(), src, dst.len(), D2H) };
        if code != 0 {
            return Err(fail("cudaMemcpy(D2H)", code));
        }
        Ok(())
    }

    fn is_device(ptr: *const c_void) -> bool {
        if ptr.is_null() {
            return false;
        }
        if let Ok(set) = registry().lock() {
            if set.contains(&(ptr as usize)) {
                return true;
            }
        }
        // Unknown pointer: ask the driver, and treat any error as "not device".
        let mut attributes = PointerAttributes {
            kind: 0,
            device: 0,
            device_pointer: core::ptr::null_mut(),
            host_pointer: core::ptr::null_mut(),
        };
        // SAFETY: `attributes` is a live POD buffer; the query never writes past it.
        let code = unsafe { cudaPointerGetAttributes(&mut attributes, ptr) };
        if code != 0 {
            // SAFETY: clears the sticky error the failed query left behind.
            unsafe { cudaGetLastError() };
            return false;
        }
        // cudaMemoryTypeDevice == 2
        attributes.kind == 2
    }

    /// Selects the process's CUDA device before the first context is created.
    ///
    /// The EP launcher gives every rank all the node's GPUs in the same order, so
    /// rank r's device is visible ordinal r in every process. That stable
    /// ordinal is what the cudaIpc handle exchange needs: a peer's published
    /// device number must name the same GPU in the importer. Selecting the
    /// device here, before the vendor backend initialises a context, is the
    /// other half of that contract.
    pub fn set_device(device: i32) -> Result<(), String> {
        let code = unsafe { cudaSetDevice(device as core::ffi::c_int) };
        if code != 0 {
            return Err(fail(&format!("cudaSetDevice({device})"), code));
        }
        if std::env::var("DS41F_R10_CUDA_BLOCKING_SYNC").as_deref() == Ok("1") {
            use_blocking_sync(device)?;
        }
        Ok(())
    }

    fn use_blocking_sync(device: i32) -> Result<(), String> {
        const SCHEDULE_MASK: u32 = 0x07;
        const BLOCKING_SYNC: u32 = 0x04;
        let mut flags = 0;
        // SAFETY: flags is a writable runtime out-parameter.
        let code = unsafe { cudaGetDeviceFlags(&mut flags) };
        if code != 0 {
            return Err(fail("cudaGetDeviceFlags", code));
        }
        let expected = (flags & !SCHEDULE_MASK) | BLOCKING_SYNC;
        if flags == expected {
            return Ok(());
        }
        // SAFETY: expected keeps every non-scheduling flag unchanged.
        let code = unsafe { cudaSetDeviceFlags(expected) };
        if code != 0 {
            return Err(fail("cudaSetDeviceFlags", code));
        }
        // SAFETY: flags is a writable runtime out-parameter.
        let code = unsafe { cudaGetDeviceFlags(&mut flags) };
        if code != 0 {
            return Err(fail("cudaGetDeviceFlags after cudaSetDeviceFlags", code));
        }
        if flags != expected {
            return Err(format!("CUDA device {device} returned flags {flags:#x}, expected {expected:#x}"));
        }
        println!("DS41F-CUDA-SCHEDULE device={device} flags={flags:#x}");
        Ok(())
    }

    pub static OPS: CudaOps = CudaOps {
        name: "cuda",
        malloc,
        free,
        h2d,
        d2h,
        is_device,
        memset,
        host_alloc,
        host_free,
        h2d_async,
        d2h_async,
        d2d_async,
        batch_async,
        stream_new: stream_create,
        d2d_2d_async,
        graph_nodes,
        event_new: ev_new,
        event_record: ev_record,
        stream_wait_event,
        event_query: ev_query,
        event_sync: ev_sync,
        event_free: ev_free,
    };
}

// ---------------------------------------------------------------------------
// device-timeline span (CUDA events)
// ---------------------------------------------------------------------------

/// A pair of CUDA events that brackets work on the device timeline.
///
/// Why events rather than a host clock: the decode step's wall time includes host
/// work that does not wait for the device, so a host bracket cannot say how much
/// of the step the device was busy. The reference harness brackets its forward
/// with `cudaEventRecord` for the same reason (`graph_timer_cuda.cpp:12-40`,
/// `timer.py:233-270`). The events are recorded on the legacy default stream,
/// which is the stream the operators use (`getStreamFromExternal(nullptr)`), so
/// the span covers exactly the work under test.
///
/// `start` records the opening event; `finish` records the closing one, waits for
/// it, and returns the elapsed milliseconds. Both events are destroyed on the way
/// out. A build without `cuda-mem` has no event backend and says so instead of
/// returning a fabricated zero.
#[cfg(feature = "cuda-mem")]
pub struct DeviceSpan {
    start: *mut c_void,
    end: *mut c_void,
}

#[cfg(feature = "cuda-mem")]
impl DeviceSpan {
    pub fn start() -> Result<Self, String> {
        let mut start: *mut c_void = core::ptr::null_mut();
        let mut end: *mut c_void = core::ptr::null_mut();
        let code = real::event_create(&mut start);
        if code != 0 {
            return Err(fail("cudaEventCreate(start)", code));
        }
        let code = real::event_create(&mut end);
        if code != 0 {
            real::event_destroy(start);
            return Err(fail("cudaEventCreate(end)", code));
        }
        // The span has to bracket the work, and the work is on the forward's
        // stream: an event on the legacy default would measure nothing.
        let code = real::event_record(start, copy_stream());
        if code != 0 {
            real::event_destroy(start);
            real::event_destroy(end);
            return Err(fail("cudaEventRecord(start)", code));
        }
        Ok(Self { start, end })
    }

    /// Records the closing event and returns the device span in milliseconds.
    pub fn finish(self) -> Result<f64, String> {
        let code = real::event_record(self.end, copy_stream());
        if code != 0 {
            real::event_destroy(self.start);
            real::event_destroy(self.end);
            return Err(fail("cudaEventRecord(end)", code));
        }
        let code = real::event_sync(self.end);
        if code != 0 {
            real::event_destroy(self.start);
            real::event_destroy(self.end);
            return Err(fail("cudaEventSynchronize(end)", code));
        }
        let millis = real::event_elapsed(self.start, self.end);
        real::event_destroy(self.start);
        real::event_destroy(self.end);
        millis.map(f64::from)
    }
}

/// Reusable timing events recorded by the caller outside graph capture.
#[cfg(feature = "cuda-mem")]
pub(crate) struct DeviceEventPair {
    start: *mut c_void,
    end: *mut c_void,
}

#[cfg(feature = "cuda-mem")]
impl DeviceEventPair {
    pub(crate) fn new() -> Result<Self, String> {
        let mut pair = Self { start: core::ptr::null_mut(), end: core::ptr::null_mut() };
        let code = real::event_create(&mut pair.start);
        if code != 0 {
            return Err(fail("cudaEventCreate(start)", code));
        }
        let code = real::event_create(&mut pair.end);
        if code != 0 {
            return Err(fail("cudaEventCreate(end)", code));
        }
        Ok(pair)
    }

    pub(crate) fn record_start(&self, stream: *mut c_void) -> Result<(), String> {
        event_record(self.start, stream)
    }

    pub(crate) fn record_end(&self, stream: *mut c_void) -> Result<(), String> {
        event_record(self.end, stream)
    }

    pub(crate) fn elapsed_ms(&self) -> Result<f64, String> {
        // The measured worker has already crossed its normal completion boundary.
        // cudaEventElapsedTime reports an error for incomplete events and never waits.
        real::event_elapsed(self.start, self.end).map(f64::from)
    }
}

#[cfg(feature = "cuda-mem")]
impl Drop for DeviceEventPair {
    fn drop(&mut self) {
        for event in [self.start, self.end] {
            if !event.is_null() {
                real::event_destroy(event);
            }
        }
    }
}

#[cfg(not(feature = "cuda-mem"))]
pub struct DeviceSpan;

#[cfg(not(feature = "cuda-mem"))]
impl DeviceSpan {
    pub fn start() -> Result<Self, String> {
        Err("this build has no CUDA event backend: rebuild with --features cuda-mem".to_string())
    }

    pub fn finish(self) -> Result<f64, String> {
        Err("this build has no CUDA event backend".to_string())
    }
}

/// The calling thread's CUDA device ordinal (cudaGetDevice).
#[cfg(feature = "cuda-mem")]
pub fn current_device() -> Result<i32, String> {
    real::current_device()
}

#[cfg(not(feature = "cuda-mem"))]
pub fn current_device() -> Result<i32, String> {
    Err("this build has no CUDA runtime backend: rebuild with --features cuda-mem".to_string())
}

/// Starts a CUDA profiler capture range. Used only by the nsys payload: with
/// `nsys profile --capture-range=cudaProfilerApi`, the report contains the decode
/// step's kernels and not the prompt forward that precedes it.
#[cfg(feature = "cuda-mem")]
pub fn profiler_start() -> Result<(), String> {
    let code = real::profiler_start();
    if code != 0 {
        return Err(fail("cudaProfilerStart", code));
    }
    Ok(())
}

#[cfg(not(feature = "cuda-mem"))]
pub fn profiler_start() -> Result<(), String> {
    Err("this build has no CUDA profiler backend: rebuild with --features cuda-mem".to_string())
}

/// Stops the CUDA profiler capture range opened by [`profiler_start`].
#[cfg(feature = "cuda-mem")]
pub fn profiler_stop() -> Result<(), String> {
    let code = real::profiler_stop();
    if code != 0 {
        return Err(fail("cudaProfilerStop", code));
    }
    Ok(())
}

#[cfg(not(feature = "cuda-mem"))]
pub fn profiler_stop() -> Result<(), String> {
    Err("this build has no CUDA profiler backend".to_string())
}

// ---------------------------------------------------------------------------
// the mode switch
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Host,
    Device,
}

const UNSET: u8 = 0xff;
const HOST: u8 = 0;
const DEVICE: u8 = 1;

static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(UNSET);

/// Sets the process-wide buffer mode.
pub fn set_mode(mode: Mode) {
    let value = match mode {
        Mode::Host => HOST,
        Mode::Device => DEVICE,
    };
    MODE.store(value, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(test)]
thread_local! {
    /// Test seam: a mode that applies to the calling thread only, so a device-mode
    /// test cannot flip the mode under the descriptor tests running in parallel.
    static THREAD_MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

/// Pins the buffer mode for the calling thread (tests only).
#[cfg(test)]
pub fn set_thread_mode(mode: Option<Mode>) {
    THREAD_MODE.with(|cell| cell.set(mode));
}

/// The active buffer mode, initialised from `LAYER0_BUFFERS` on first use.
///
/// The variable is read once: a mode that changed mid-run would mean a subset of
/// the buffers is device-resident, which is exactly the confusion this switch
/// exists to remove.
pub fn mode() -> Mode {
    #[cfg(test)]
    if let Some(mode) = THREAD_MODE.with(|cell| cell.get()) {
        return mode;
    }
    let value = MODE.load(std::sync::atomic::Ordering::SeqCst);
    if value == UNSET {
        let from_env = match std::env::var("LAYER0_BUFFERS").ok().as_deref() {
            Some("device") => Mode::Device,
            Some("host") | None | Some("") => Mode::Host,
            Some(other) => panic!("LAYER0_BUFFERS must be host or device, got {other:?}"),
        };
        set_mode(from_env);
        return from_env;
    }
    if value == DEVICE {
        Mode::Device
    } else {
        Mode::Host
    }
}

/// True when intermediates and tap buffers live in device memory.
pub fn device_mode() -> bool {
    mode() == Mode::Device
}

// ---------------------------------------------------------------------------
// allocation accounting (the driver's own lower bound on device use)
// ---------------------------------------------------------------------------

/// What the driver's own `cudaMalloc` calls did since the last reset.
///
/// The high-water from `cudaMemGetInfo` sees every allocation, including the
/// vendor's and the CUDA context's; this side sees only the blocks this process
/// asked for through [`alloc`]. It is therefore a *lower bound* on the same
/// quantity and is reported as such: a peak below either number would be wrong.
/// `free` cannot subtract because it receives only the pointer, so `live` is not
/// tracked here; the sampler's `cudaMemGetInfo` is the total-used measurement.
static LARGEST_SINGLE_ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

/// The driver-side allocation counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllocStats {
    /// Largest single block the driver has allocated.
    pub largest_single_bytes: u64,
    /// Sum of every successful allocation's requested size.
    pub total_bytes: u64,
    /// Number of successful allocations.
    pub allocations: u64,
}

/// The driver-side allocation counters.
pub fn alloc_stats() -> AllocStats {
    use std::sync::atomic::Ordering::Relaxed;
    AllocStats {
        largest_single_bytes: LARGEST_SINGLE_ALLOC_BYTES.load(Relaxed),
        total_bytes: ALLOCATED_BYTES.load(Relaxed),
        allocations: ALLOCATIONS.load(Relaxed),
    }
}

/// Zeroes the driver-side allocation counters. Called once before a measured run.
pub fn reset_alloc_stats() {
    use std::sync::atomic::Ordering::Relaxed;
    LARGEST_SINGLE_ALLOC_BYTES.store(0, Relaxed);
    ALLOCATED_BYTES.store(0, Relaxed);
    ALLOCATIONS.store(0, Relaxed);
}

/// The audit entry name of an allocation request.
///
/// One name for the request and for the manifest's per-entry rollup. A request
/// served by the pool's free list or the position table never reaches the driver,
/// so the name says what the caller asked for, not which CUDA call ran.
pub const ALLOC_ENTRY: &str = "alloc";

/// Allocates `bytes` of device memory.
///
/// The call is timed only when step timing is on, so the default path keeps the
/// allocation call it had. The blocked share of the bracket is reported by
/// `crate::steptime::note_alloc` as the allocation wait, which used to be charged
/// to the kernel class.
///
/// The pool ([`crate::allocpool`]) stands in front of the driver call: a request
/// it can serve from a size class never reaches `cudaMalloc`, and the timing
/// bracket below then covers no driver call at all, which is exactly what the
/// allocation-wait class is supposed to measure. A block handed out a second
/// time is cleared first, because the port has layouts whose padding the entries
/// address by stride and that a fresh `cudaMalloc` reads as zero. The fill is not
/// a transfer and is not charged to the H2D class. `DS41F_ALLOC_POOL=0` bypasses
/// the pool and restores the per-call driver path, so the class can be compared
/// inside one binary.
#[track_caller]
pub fn alloc(bytes: usize) -> Result<*mut c_void, String> {
    // The caller's own line, not this one: the position table keys a slot by the
    // code position that asked for it, so `Buffer::zeros` and `Buffer::from_bytes`
    // must be transparent here (`#[track_caller]` is carried through them).
    alloc_at(bytes, core::panic::Location::caller())
}

/// [`alloc`] with the requesting line passed in.
///
/// A caller that already holds the line that asked for the bytes passes it here
/// instead of asking this function for its own caller: the decode buffer cache
/// creates a role's block through `Buffer::zeros_at`, whose line is the prefill
/// site, and a caller location does not cross the `outside_slots` closure the
/// cache allocates inside. Same reason and same shape as [`memset_at`].
pub fn alloc_at(
    bytes: usize,
    at: &'static core::panic::Location<'static>,
) -> Result<*mut c_void, String> {
    // `memset_at`, not `memset`: the pool issues the clear through a function
    // pointer, which `#[track_caller]` does not cross, so the requesting line is
    // passed explicitly and the stream audit keeps it instead of the primitive's
    // own definition line.
    let out = crate::allocpool::alloc(bytes, at, alloc_from_driver, memset_at, free_to_driver);
    // One record per successful request, not per driver call: the census this
    // histogram is compared with counts the request, and a pool or slot hit is
    // still an allocation from the caller's side. A failed request allocated
    // nothing, so it is not recorded. `at` is the same line the position table
    // keys on and the pool files its clear under.
    if out.is_ok() {
        ds41f_shim::stream::note_alloc_at(ALLOC_ENTRY, at);
    }
    out
}

/// The driver call behind [`alloc`], retained as a function item so the pool can
/// take it as a parameter and the timing stays in one place.
pub(crate) fn alloc_from_driver(bytes: usize) -> Result<*mut c_void, String> {
    let timing = crate::steptime::enabled();
    let started = if timing { Some(std::time::Instant::now()) } else { None };
    let cpu0 = if timing { crate::steptime::cpu_ns() } else { 0 };
    let out = (ops().malloc)(bytes);
    if out.is_ok() {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = bytes as u64;
        LARGEST_SINGLE_ALLOC_BYTES.fetch_max(bytes, Relaxed);
        ALLOCATED_BYTES.fetch_add(bytes, Relaxed);
        ALLOCATIONS.fetch_add(1, Relaxed);
    }
    if let Some(started) = started {
        if out.is_ok() {
            let wall = started.elapsed().as_nanos();
            let cpu = crate::steptime::cpu_ns().saturating_sub(cpu0);
            crate::steptime::note_alloc(wall, cpu, bytes);
        }
    }
    out
}

/// Releases a device allocation.
///
/// A block the pool owns goes back to its size class instead of to `cudaFree`;
/// everything else (a resident weight, a pointer the pool never handed out) takes
/// the driver path, so the two owners cannot disagree about who frees what.
pub fn free(ptr: *mut c_void) -> Result<(), String> {
    crate::allocpool::free(ptr, free_to_driver)
}

pub(crate) fn free_to_driver(ptr: *mut c_void) -> Result<(), String> {
    let timing = crate::steptime::enabled();
    let started = if timing { Some(std::time::Instant::now()) } else { None };
    let cpu0 = if timing { crate::steptime::cpu_ns() } else { 0 };
    let out = (ops().free)(ptr);
    if let Some(started) = started {
        if out.is_ok() {
            let wall = started.elapsed().as_nanos();
            let cpu = crate::steptime::cpu_ns().saturating_sub(cpu0);
            crate::steptime::note_alloc(wall, cpu, 0);
        }
    }
    out
}


/// The audit entry name of the fill primitive: one name for the record and for the
/// manifest's per-entry rollup.
pub const MEMSET_ENTRY: &str = "cudaMemsetAsync";

/// Fills `len` bytes of device memory with `value`, without transferring anything.
///
/// The stream audit files the operation under this call's caller, which is what
/// `#[track_caller]` is for. A caller that already holds the requesting line -
/// the pool's clear, which reaches this primitive through a function pointer -
/// calls [`memset_at`] instead.
#[track_caller]
pub fn memset(dst: *mut c_void, value: u8, len: usize) -> Result<(), String> {
    memset_at(dst, value, len, core::panic::Location::caller())
}

/// [`memset`] with the requesting line passed in.
///
/// The pool clears a reused block through [`crate::allocpool::RawFill`], and a
/// caller location is not carried across a function pointer: filed that way, every
/// pooled clear named this primitive's definition line, which is what made a decode
/// step's memsets unattributable. The pool already holds the line that asked for
/// the bytes (it is the position table's key), so it passes that line here.
pub fn memset_at(
    dst: *mut c_void,
    value: u8,
    len: usize,
    at: &'static core::panic::Location<'static>,
) -> Result<(), String> {
    // The pre-change primitive was the blocking `cudaMemset`, which has no stream
    // argument at all: it is the legacy default stream even during a capture.
    // The measurement build keeps that source for the before side; every
    // delivered build names the forward's stream through `cudaMemsetAsync`.
    let stream = if ds41f_shim::stream::legacy_build() {
        core::ptr::null_mut()
    } else {
        copy_stream()
    };
    // A fill inside a fork's lane scope is the other half of the race a copy in
    // one would be: the write would land on a stream the lane's reader is not
    // ordered with. Refused wherever it is attempted, in every mode.
    ds41f_shim::stream::refuse_copy_in_lane(MEMSET_ENTRY, at)?;
    ds41f_shim::stream::note_op_at(MEMSET_ENTRY, stream, at)?;
    memset_census_note(len, at);
    (ops().memset)(dst, value, len, stream)
}

/// Diagnostic (`DS41F_R11_MEMSET_CENSUS=1`, default off): fills of at least 1 MiB are
/// counted per requesting line and allocator step, so the large memsets an nsys trace shows
/// can be traced back to the line that asked for them. Off, it costs one cached load.
fn memset_census_enabled() -> bool {
    memset_census_threshold().is_some()
}

/// `1`: fills of at least 1 MiB; `all`: every fill (graph capture records each node once).
fn memset_census_threshold() -> Option<usize> {
    static THRESHOLD: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *THRESHOLD.get_or_init(|| match std::env::var("DS41F_R11_MEMSET_CENSUS").as_deref() {
        Ok("1") => Some(1 << 20),
        Ok("all") => Some(0),
        _ => None,
    })
}

type MemsetCensusKey = (&'static str, u32, &'static str);

static MEMSET_CENSUS: std::sync::Mutex<std::collections::BTreeMap<MemsetCensusKey, (u64, u64, u64)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

fn memset_census_note(len: usize, at: &'static core::panic::Location<'static>) {
    match memset_census_threshold() {
        Some(threshold) if len >= threshold => {}
        _ => return,
    }
    let step = crate::allocpool::current_step_name().unwrap_or("-");
    let mut census = MEMSET_CENSUS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let entry = census.entry((at.file(), at.line(), step)).or_insert((0, 0, 0));
    entry.0 += 1;
    entry.1 += len as u64;
    entry.2 = entry.2.max(len as u64);
}

/// The census as `[{site, step, count, bytes, max_bytes}]`, largest total first; `None` when off.
pub fn memset_census() -> Option<serde_json::Value> {
    if !memset_census_enabled() {
        return None;
    }
    let census = MEMSET_CENSUS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut rows: Vec<_> = census.iter().collect();
    rows.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    Some(serde_json::Value::Array(
        rows.into_iter()
            .map(|((file, line, step), (count, bytes, max))| {
                serde_json::json!({
                    "site": format!("{file}:{line}"),
                    "step": step,
                    "count": count,
                    "bytes": bytes,
                    "max_bytes": max,
                })
            })
            .collect(),
    ))
}

// ---------------------------------------------------------------------------
// transfer accounting (bench mode)
// ---------------------------------------------------------------------------

/// Nanoseconds and bytes of every host/device copy this process has made.
///
/// The benchmark has to say how much of a forward is weight staging: the port
/// uploads each layer's weights inside the step that uses them, so the upload is
/// part of the measured region by construction and the only honest thing to do is
/// report it beside the total. Atomic counters rather than a struct behind a lock:
/// an upload can come from any thread.
static H2D_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static H2D_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static D2H_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static D2H_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(h2d_ns, h2d_bytes, d2h_ns, d2h_bytes)` since the last reset.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TransferStats {
    pub h2d_ns: u64,
    pub h2d_bytes: u64,
    pub d2h_ns: u64,
    pub d2h_bytes: u64,
}

fn bump(
    ns: &std::sync::atomic::AtomicU64,
    bytes: &std::sync::atomic::AtomicU64,
    started: std::time::Instant,
    len: usize,
) {
    ns.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    bytes.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
}

/// The transfer counters.
pub fn transfer_stats() -> TransferStats {
    use std::sync::atomic::Ordering::Relaxed;
    TransferStats {
        h2d_ns: H2D_NS.load(Relaxed),
        h2d_bytes: H2D_BYTES.load(Relaxed),
        d2h_ns: D2H_NS.load(Relaxed),
        d2h_bytes: D2H_BYTES.load(Relaxed),
    }
}

/// Zeroes the transfer counters. Called by the benchmark between passes.
pub fn reset_transfer_stats() {
    use std::sync::atomic::Ordering::Relaxed;
    H2D_NS.store(0, Relaxed);
    H2D_BYTES.store(0, Relaxed);
    D2H_NS.store(0, Relaxed);
    D2H_BYTES.store(0, Relaxed);
}

/// Host -> device, the synchronous primitive.
///
/// A copy goes through [`crate::copystage::upload`], which chooses this primitive
/// (the control arm) or the page-locked `cudaMemcpyAsync` one. Nothing else may
/// call this: a direct call would be a transfer the staging table never sees,
/// which is exactly what the per-site gate exists to prevent.
pub fn upload_raw(dst: *mut c_void, src: &[u8]) -> Result<(), String> {
    (ops().h2d)(dst, src)
}

/// Device -> host, the synchronous primitive. See [`upload_raw`].
pub fn download_raw(dst: &mut [u8], src: *const c_void) -> Result<(), String> {
    (ops().d2h)(dst, src)
}

/// A pageable H2D copy, stream-ordered when there is a device stream.
///
/// The pre-change synchronous path was a blocking `cudaMemcpy` on the legacy
/// default stream. A blocking copy cannot be ordered with work queued on another
/// stream, so in a `cuda-mem` build this is the pageable asynchronous primitive on
/// the forward's stream plus a wait, which reproduces the blocking copy's ordering
/// and completion without leaving the legacy default. Without `cuda-mem` the mock
/// or fake backend's blocking primitive is the only one that exists, so the
/// host-side behaviour is unchanged.
#[track_caller]
pub fn upload_pageable(
    dst: *mut c_void,
    src: &[u8],
    at: &'static core::panic::Location<'static>,
) -> Result<(), String> {
    #[cfg(feature = "cuda-mem")]
    {
        let stream = stream_for_op("h2d_pageable", at)?;
        (ops().h2d_async)(dst, src.as_ptr().cast(), src.len(), stream)?;
        stream_synchronize(stream)
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        let _ = at;
        (ops().h2d)(dst, src)
    }
}

/// A pageable D2H copy, the read-back counterpart of [`upload_pageable`].
#[track_caller]
pub fn download_pageable(
    dst: &mut [u8],
    src: *const c_void,
    at: &'static core::panic::Location<'static>,
) -> Result<(), String> {
    crate::syncgate::check_at("D2H read-back (pageable)", at);
    #[cfg(feature = "cuda-mem")]
    {
        let stream = stream_for_op("d2h_pageable", at)?;
        (ops().d2h_async)(dst.as_mut_ptr().cast(), src, dst.len(), stream)?;
        stream_synchronize(stream)
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        let _ = at;
        (ops().d2h)(dst, src)
    }
}

/// Page-locked host allocation (`cudaHostAlloc`).
pub fn host_alloc(bytes: usize) -> Result<*mut c_void, String> {
    (ops().host_alloc)(bytes)
}

/// Releases a page-locked host block.
pub fn host_free(ptr: *mut c_void) -> Result<(), String> {
    (ops().host_free)(ptr)
}

/// Stream-ordered page-locked host -> device copy.
pub fn h2d_async(
    dst: *mut c_void,
    src: *const c_void,
    len: usize,
    stream: *mut c_void,
) -> Result<(), String> {
    (ops().h2d_async)(dst, src, len, stream)
}

/// Stream-ordered device -> page-locked host copy.
pub fn d2h_async(
    dst: *mut c_void,
    src: *const c_void,
    len: usize,
    stream: *mut c_void,
) -> Result<(), String> {
    (ops().d2h_async)(dst, src, len, stream)
}

/// Stream-ordered device -> device copy.
pub fn d2d_async(
    dst: *mut c_void,
    src: *const c_void,
    len: usize,
    stream: *mut c_void,
) -> Result<(), String> {
    (ops().d2d_async)(dst, src, len, stream)
}

/// Stream-ordered device -> device copies `(dst, src, bytes)`, submitted with one
/// `cudaMemcpyBatchAsync` instead of one `cudaMemcpyAsync` each (the prefix cache's page and
/// ring copies: thousands of calls per dispatch when the cache pages are fragmented). The
/// batch runs its copies in no particular order, so it is used only when they are independent
/// (no destination overlaps another copy's destination or source); otherwise, and for a single
/// copy, the copies go one by one in list order. Either way the result is the list's.
pub fn d2d_batch_async(copies: &[(usize, usize, usize)], stream: *mut c_void) -> Result<(), String> {
    let copies: Vec<(usize, usize, usize)> = copies.iter().copied().filter(|&(_, _, len)| len != 0).collect();
    if copies.len() <= 1 || !copies_independent(&copies) {
        for &(dst, src, len) in &copies {
            d2d_async(dst as *mut c_void, src as *const c_void, len, stream)?;
        }
        return Ok(());
    }
    batch_async_hinted(&copies, stream, BatchHint::None)
}

/// The location hints a batch passes in its `cudaMemcpyAttributes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchHint {
    /// Both hints `cudaMemLocationTypeInvalid`: the device-to-device batches.
    None,
    /// Source page-locked host memory, destination this device: the host tier's load-back.
    HostToDevice,
    /// Source this device, destination page-locked host memory: the host tier's backup.
    DeviceToHost,
}

/// One `cudaMemcpyBatchAsync` of independent copies whose direction the addresses give (device and
/// page-locked host memory in one address space), with the location hints `hint`. The host tier
/// (`host_tier_io`) checks independence first.
pub(crate) fn batch_async_hinted(
    copies: &[(usize, usize, usize)], stream: *mut c_void, hint: BatchHint,
) -> Result<(), String> {
    let dsts: Vec<*mut c_void> = copies.iter().map(|&(dst, _, _)| dst as *mut c_void).collect();
    let srcs: Vec<*const c_void> = copies.iter().map(|&(_, src, _)| src as *const c_void).collect();
    let sizes: Vec<usize> = copies.iter().map(|&(_, _, len)| len).collect();
    (ops().batch_async)(&dsts, &srcs, &sizes, stream, hint)
}

/// Which side stream [`on_side_stream`] runs on: the host tier's load stream or its backup stream,
/// as SGLang's host-tier controller keeps a host-to-device and a device-to-host stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SideStream {
    Load,
    Backup,
}

/// Runs `submit` on a side stream of this thread, fenced on both ends against `main`: the side
/// stream waits for everything enqueued on `main` so far, and `main` waits for everything `submit`
/// enqueued, so the order on `main` is as if `submit` had run on it. The two streams and their two
/// events are created on first use and live as long as the thread. The calls go to the backend
/// directly, as the host tier's copies do: they are outside the forward, so the stream audit's
/// lanes do not apply.
pub(crate) fn on_side_stream(
    main: *mut c_void, which: SideStream, submit: impl FnOnce(*mut c_void) -> Result<(), String>,
) -> Result<(), String> {
    struct Side {
        streams: [*mut c_void; 2],
        before: *mut c_void,
        after: *mut c_void,
    }
    thread_local! {
        static SIDE: core::cell::RefCell<Option<Side>> = const { core::cell::RefCell::new(None) };
    }
    let (side, before, after) = SIDE.with(|cell| -> Result<_, String> {
        let mut cell = cell.borrow_mut();
        if cell.is_none() {
            *cell = Some(Side {
                streams: [(ops().stream_new)()?, (ops().stream_new)()?],
                before: (ops().event_new)(false)?,
                after: (ops().event_new)(false)?,
            });
        }
        let side = cell.as_ref().expect("created above");
        Ok((side.streams[which as usize], side.before, side.after))
    })?;
    (ops().event_record)(before, main)?;
    (ops().stream_wait_event)(side, before, 0)?;
    submit(side)?;
    (ops().event_record)(after, side)?;
    (ops().stream_wait_event)(main, after, 0)
}

/// No copy's destination range overlaps another copy's destination or source range (zero-length
/// copies excluded), so the copies give the same bytes in any order.
pub(crate) fn copies_independent(copies: &[(usize, usize, usize)]) -> bool {
    let mut dsts: Vec<(usize, usize)> = copies.iter().map(|&(dst, _, len)| (dst, dst + len)).collect();
    dsts.sort_unstable();
    if dsts.windows(2).any(|pair| pair[1].0 < pair[0].1) {
        return false;
    }
    copies.iter().all(|&(_, src, len)| {
        // The destination ranges are sorted and disjoint, so their ends ascend too: of those
        // starting before the source's end, only the last can reach into the source.
        let candidate = dsts.partition_point(|&(start, _)| start < src + len);
        candidate == 0 || dsts[candidate - 1].1 <= src
    })
}

/// Stream-ordered 2-D device -> device copy (`cudaMemcpy2DAsync`).
///
/// `height` rows of `width` bytes are copied; the source rows are `spitch` bytes
/// apart and the destination rows `dpitch` bytes apart. This is the primitive
/// that places a contiguous slice output into a column-interleaved row block
/// without one launch per row.
pub fn d2d_2d_async(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width: usize,
    height: usize,
    stream: *mut c_void,
) -> Result<(), String> {
    (ops().d2d_2d_async)(dst, dpitch, src, spitch, width, height, stream)
}

/// A timing-disabled event: the staging arena only asks whether a copy finished.
pub fn event_new() -> Result<*mut c_void, String> {
    (ops().event_new)(false)
}

pub fn event_new_with_host_wait(blocking: bool) -> Result<*mut c_void, String> {
    (ops().event_new)(blocking)
}

pub fn event_record(event: *mut c_void, stream: *mut c_void) -> Result<(), String> {
    (ops().event_record)(event, stream)
}

/// The audit's entry name for the join primitive: the C symbol.
pub const STREAM_WAIT_ENTRY: &str = "cudaStreamWaitEvent";

/// `cudaStreamWaitEvent`: `stream` waits for `event`.
///
/// The join half of a lane fork. The lane that hands work out records an event on
/// itself ([`event_record`]); the lane that takes the work waits for it here;
/// without this binding the fork had no way to be joined, which is why it is the
/// first primitive the two-lane step needed.
///
/// A wait is an operation of the stream that issues it, so it is recorded in the
/// stream audit under the caller's line, and the wait is also the fork's join, so
/// the shim's fork ledger records it after the driver accepted the call (a driver
/// that refused the wait joined nothing). A wait that is not a join is therefore
/// not expressible through this binding: strict mode refuses a wait whose event no
/// fork recorded, because such a wait would close nothing.
///
/// Delivered ahead of its caller: the two-lane decode step is the next change, and
/// until it lands nothing in the driver issues a join. Kept compiled - rather than
/// landing with the fork - so the entry, the real body and the two stubs are
/// reviewed as the primitive they are, and so the audit's join accounting has a
/// caller the day the fork arrives. The allow marks it live for the dead-code pass
/// until then.
#[allow(dead_code)]
#[track_caller]
pub fn stream_wait_event(
    stream: *mut c_void,
    event: *mut c_void,
    flags: u32,
) -> Result<(), String> {
    ds41f_shim::stream::note_op_at(
        STREAM_WAIT_ENTRY,
        stream,
        core::panic::Location::caller(),
    )?;
    (ops().stream_wait_event)(stream, event, flags)?;
    ds41f_shim::stream::note_join(event, stream)
}

pub fn event_query(event: *mut c_void) -> Result<bool, String> {
    (ops().event_query)(event)
}

pub fn event_sync(event: *mut c_void) -> Result<(), String> {
    crate::syncgate::check("cudaEventSynchronize");
    (ops().event_sync)(event)
}

pub fn event_free(event: *mut c_void) {
    (ops().event_free)(event)
}

/// Adds one transfer to the bench-mode counters and the step-attribution class.
///
/// Called by the staging layer for both the synchronous and the asynchronous
/// paths, so the `h2d`/`d2h` classes keep one definition whichever primitive ran.
/// `cpu0` is the thread CPU clock sampled when the copy started, so the recorded
/// value is the copy's own CPU share and not the process's absolute clock.
pub fn note_transfer(direction: Direction, started: std::time::Instant, cpu0: u128, len: usize) {
    let cpu = crate::steptime::cpu_ns().saturating_sub(cpu0);
    match direction {
        Direction::H2d => {
            bump(&H2D_NS, &H2D_BYTES, started, len);
            crate::steptime::note_h2d(started.elapsed().as_nanos(), cpu, len);
        }
        Direction::D2h => {
            bump(&D2H_NS, &D2H_BYTES, started, len);
            crate::steptime::note_d2h(started.elapsed().as_nanos(), cpu, len);
        }
    }
}

/// Copy direction, for the counters and the per-site table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    H2d,
    D2h,
}

/// Waits until every stream of the current device has finished.
///
/// The step attribution brackets a step with this call: it starts from an idle
/// device, so a step's wall time cannot contain the previous step's kernels. A
/// build without the CUDA runtime has no stream to wait for and returns `Ok`.
#[track_caller]
pub fn device_sync() -> Result<(), String> {
    crate::syncgate::check("cudaDeviceSynchronize");
    #[cfg(feature = "cuda-mem")]
    {
        // SAFETY: no arguments; the runtime reports its own error.
        let code = unsafe { real::device_sync() };
        if code != 0 {
            return Err(fail("cudaDeviceSynchronize", code));
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// the capture stream and its guard
// ---------------------------------------------------------------------------

thread_local! {
    /// Non-null only between [`capture_begin`] and [`capture_end`] on this
    /// thread. A thread-local rather than a global: a capture is a property of
    /// one thread's stream, and a second thread recording an unrelated stream
    /// must not be told a capture is in progress.
    static CAPTURE_STREAM: std::cell::Cell<*mut c_void> =
        const { std::cell::Cell::new(core::ptr::null_mut()) };
    /// The capture error mode that was installed before this capture began.
    static CAPTURE_PREV_MODE: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    /// Test seam: a synthetic capture state, so the gates can be exercised
    /// against the fake backend with no driver.
    #[cfg(test)]
    static TEST_CAPTURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Pins the synthetic capture state for the calling thread (tests only).
#[cfg(test)]
pub fn set_thread_capturing(value: bool) {
    TEST_CAPTURE.with(|cell| cell.set(value));
}

/// The stream the copies are issued on.
///
/// While a capture is active the copies move onto the capture stream, which is
/// where the node must live. In an eager forward the copies use the installed
/// forward stream — the same stream every entry runs on, so a copy and the kernel
/// that reads it need no cross-stream event.
///
/// A second lane installed for a fork does not change this: the copies follow the
/// installed lane eagerly and the capture stream inside a capture, so a lane scope
/// must stay kernel-only until this function learns to route per lane (the shim's
/// lane contract says so, and the strict audit refuses a copy that names a lane
/// other than the installed one).
///
/// The stream switch changed this function: before it, eager runs used the legacy
/// default stream (which *was* the stream the entries ran on). Now the installed
/// stream is the one both the entries and the copies name, and the measurement
/// build (`stream-audit-legacy`) keeps the null for the before side.
pub fn copy_stream() -> *mut c_void {
    let capture = CAPTURE_STREAM.with(|stream| stream.get());
    if !capture.is_null() {
        // A capture is a stricter scope than the forward: its stream is the one
        // the graph records, and the probe installs that stream as the forward's
        // before it begins, so the two agree by construction.
        return capture;
    }
    if ds41f_shim::stream::legacy_build() {
        // The measurement build reproduces the pre-change eager path: no capture,
        // no installed stream, the legacy default.
        return core::ptr::null_mut();
    }
    ds41f_shim::stream::current()
}

/// The stream a device operation must name, and the audit's record for it.
///
/// `at` is the caller's own call line, so the enumeration names the line that
/// asked for the operation rather than this function. The copy layer already
/// carries that location for its per-site table; passing it here keeps the two
/// tables on the same key.
pub fn stream_for_op(
    entry: &'static str,
    at: &'static core::panic::Location<'static>,
) -> Result<*mut c_void, String> {
    let stream = copy_stream();
    ds41f_shim::stream::refuse_copy_in_lane(entry, at)?;
    ds41f_shim::stream::note_op_at(entry, stream, at)?;
    Ok(stream)
}

/// True while this thread is recording the step into a graph.
pub fn capture_active() -> bool {
    #[cfg(test)]
    if TEST_CAPTURE.with(|cell| cell.get()) {
        return true;
    }
    // The capture *state*, not the copy stream: an installed forward stream is
    // not a capture, and reading `copy_stream()` here made every eager copy look
    // capturable-blocked once the forward had a stream of its own. The guard, the
    // copy-staging choice and the probe all branch on this function.
    !CAPTURE_STREAM.with(|stream| stream.get()).is_null()
}

thread_local! {
    static TORCH_MODEL_CAPTURE_LEDGER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn torch_model_capture_active() -> bool { TORCH_MODEL_CAPTURE_LEDGER.with(|flag| flag.get()) }

/// Host copy ledger only. The external Torch owner performs CUDA begin and end.
pub(crate) struct TorchCaptureLedger { _thread: std::marker::PhantomData<std::rc::Rc<()>> }

impl TorchCaptureLedger {
    pub(crate) fn begin(stream: *mut c_void) -> Result<Self, String> {
        if stream.is_null() || stream != ds41f_shim::stream::current() || capture_active() || torch_model_capture_active() {
            return Err("Torch capture ledger requires the installed idle forward stream".into());
        }
        crate::copystage::capture_begin()?;
        CAPTURE_STREAM.with(|value| value.set(stream));
        TORCH_MODEL_CAPTURE_LEDGER.with(|flag| flag.set(true));
        Ok(Self { _thread: std::marker::PhantomData })
    }

    pub(crate) fn finish(self) -> Result<(), String> {
        let oversize=crate::copystage::take_capture_oversize();
        drop(self);
        if oversize.is_empty() { Ok(()) } else { Err(crate::copystage::oversize_refusal(&oversize)) }
    }
}

impl Drop for TorchCaptureLedger {
    fn drop(&mut self) {
        TORCH_MODEL_CAPTURE_LEDGER.with(|flag| flag.set(false));
        CAPTURE_STREAM.with(|value| value.set(core::ptr::null_mut()));
        crate::copystage::capture_end();
        let _=crate::copystage::take_capture_oversize();
    }
}

/// Creates the stream the graph will be captured on and replayed on.
///
/// Non-blocking on purpose: a blocking stream carries an implicit dependency on
/// the legacy default stream, and the legacy default stream cannot be captured,
/// so that dependency would invalidate a capture that uses this stream.
pub fn capture_stream_create() -> Result<*mut c_void, String> {
    #[cfg(feature = "cuda-mem")]
    {
        real::stream_create()
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        Err("this build has no CUDA stream backend: rebuild with --features cuda-mem".to_string())
    }
}

/// Blocks until `stream` is idle.
#[track_caller]
pub fn stream_synchronize(stream: *mut c_void) -> Result<(), String> {
    crate::syncgate::check("cudaStreamSynchronize");
    #[cfg(feature = "cuda-mem")]
    {
        real::stream_synchronize(stream)
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        let _ = stream;
        Err("this build has no CUDA stream backend: rebuild with --features cuda-mem".to_string())
    }
}

/// Releases a capture stream.
pub fn stream_destroy(stream: *mut c_void) -> Result<(), String> {
    #[cfg(feature = "cuda-mem")]
    {
        real::stream_destroy(stream)
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        let _ = stream;
        Err("this build has no CUDA stream backend: rebuild with --features cuda-mem".to_string())
    }
}

/// The forward's stream: created once by the caller, installed for the run.
///
/// This is the item's ownership: the process's primary stream, created before the
/// model loads, installed while the forward runs, and destroyed after the last
/// device operation. Every entry call and every copy names it; the shim refuses a
/// call that has none. In a build without `cuda-mem` there is no driver and no
/// device path, so the guard installs nothing and the mock backend keeps its host
/// behaviour.
///
/// This guard installs the *primary lane*: the stream a step starts on. A step
/// that runs two parts of itself at once installs its second lane with
/// `ds41f_shim::stream::install_lane` (a guard with this one's shape), joins the two
/// with `cudaStreamWaitEvent` through [`stream_wait_event`], and is audited per lane
/// by the shim's lane contract.
pub struct ForwardStream {
    stream: *mut c_void,
    _scope: Option<ds41f_shim::stream::Installed>,
}

impl Drop for ForwardStream {
    fn drop(&mut self) {
        if self.stream.is_null() {
            return;
        }
        // Every device operation is ordered before this point by the caller's own
        // join; the synchronise is what makes the destroy safe.
        let _ = stream_synchronize(self.stream);
        let _ = stream_destroy(self.stream);
    }
}

/// Creates and installs the forward's stream on `rank`'s device.
///
/// The device is selected *before* the stream is created: a stream belongs to
/// the context that was current when it was created, and the EP launcher gives
/// every rank all the node's GPUs, with its own ordinal. Creating the stream first
/// would put every rank's stream on ordinal 0 and pass a foreign stream to the
/// kernels of ranks 1..7.
#[cfg(feature = "cuda-mem")]
pub fn install_forward_stream(rank: i32) -> Result<ForwardStream, String> {
    real::set_device(rank)?;
    let stream = capture_stream_create()?;
    match ds41f_shim::stream::install(stream) {
        Ok(scope) => Ok(ForwardStream { stream, _scope: Some(scope) }),
        Err(error) => {
            let _ = stream_destroy(stream);
            Err(error)
        }
    }
}

/// Creates and installs the forward's stream.
#[cfg(not(feature = "cuda-mem"))]
pub fn install_forward_stream(_rank: i32) -> Result<ForwardStream, String> {
    Ok(ForwardStream { stream: core::ptr::null_mut(), _scope: None })
}

/// Starts a capture on `stream` with the thread-local error mode.
///
/// The mode is the gate's third leg: a synchronous copy, a pageable async copy or
/// any other capture-unsafe runtime call reports `cudaErrorStreamCaptureUnsupported`
/// **at that call**, which is the only place a driver error names the offending
/// operation. Without it the graph is invalidated silently and the error surfaces
/// at `cudaStreamEndCapture`, where nothing is left but a code.
pub fn capture_begin(stream: *mut c_void) -> Result<(), String> {
    if stream.is_null() {
        return Err("a capture needs an explicit non-default stream".to_string());
    }
    if capture_active() {
        return Err("a capture is already active on this thread".to_string());
    }
    #[cfg(feature = "cuda-mem")]
    {
        // A stale error from normal work would make the first capture call read as
        // a failure caused by the capture.
        let _ = real::last_error();
        // The staging arena must be idle before the graph binds its pages.
        crate::copystage::capture_begin()?;
        let previous = real::exchange_capture_mode(real::CAPTURE_THREAD_LOCAL)?;
        CAPTURE_PREV_MODE.with(|cell| cell.set(previous));
        if let Err(error) = real::stream_begin_capture(stream, real::CAPTURE_THREAD_LOCAL) {
            let _ = real::exchange_capture_mode(previous);
            return Err(error);
        }
        CAPTURE_STREAM.with(|cell| cell.set(stream));
        Ok(())
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        let _ = stream;
        Err("this build has no CUDA capture backend: rebuild with --features cuda-mem".to_string())
    }
}

/// Ends the capture and returns the graph it recorded.
pub fn capture_end() -> Result<*mut c_void, String> {
    let stream = copy_stream();
    if stream.is_null() {
        // No capture to close, but a thread that set the copy layer's capture
        // mode (a test) may still hold an enumeration; it must not survive into
        // the next capture's ledger.
        let _ = crate::copystage::take_capture_oversize();
        return Err("no capture is active on this thread".to_string());
    }
    #[cfg(feature = "cuda-mem")]
    {
        let graph = real::stream_end_capture(stream);
        CAPTURE_STREAM.with(|cell| cell.set(core::ptr::null_mut()));
        crate::copystage::capture_end();
        let previous = CAPTURE_PREV_MODE.with(|cell| cell.get());
        let _ = real::exchange_capture_mode(previous);
        // The copy-node gate records every captured copy above its bound instead
        // of refusing the first one, so one run enumerates the whole list. The
        // recording is refused here, at the one place every capture closes: a
        // graph holding such a node would replay that byte count on every step,
        // and no caller may keep one.
        let oversize = crate::copystage::take_capture_oversize();
        match graph {
            Ok(graph) if !oversize.is_empty() => {
                graph_destroy(graph);
                let _ = take_last_error();
                Err(crate::copystage::oversize_refusal(&oversize))
            }
            other => other,
        }
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        CAPTURE_STREAM.with(|cell| cell.set(core::ptr::null_mut()));
        crate::copystage::capture_end();
        Err("this build has no CUDA capture backend: rebuild with --features cuda-mem".to_string())
    }
}

/// The runtime's own answer, for the gate self-test: is this stream capturing?
pub fn stream_is_capturing(stream: *mut c_void) -> Result<bool, String> {
    #[cfg(feature = "cuda-mem")]
    {
        real::stream_is_capturing(stream)
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        let _ = stream;
        Err("this build has no CUDA capture backend: rebuild with --features cuda-mem".to_string())
    }
}

/// How many nodes `graph` holds: the capture gate's count.
///
/// The number a capture path reports after `cudaStreamEndCapture`, so the first
/// capture attempt can be checked: a change to a captured path that adds or
/// removes a node moves this figure even when the graph still launches and its
/// bytes are unchanged. It goes through the backend table like every other
/// device call, so the host tests reach it with the fake and a build without the
/// driver refuses by name instead of linking nothing.
pub fn graph_nodes(graph: *mut c_void) -> Result<usize, String> {
    (ops().graph_nodes)(graph)
}

pub fn graph_instantiate(graph: *mut c_void) -> Result<*mut c_void, String> {
    #[cfg(feature = "cuda-mem")]
    {
        real::graph_instantiate(graph)
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        let _ = graph;
        Err("this build has no CUDA graph backend: rebuild with --features cuda-mem".to_string())
    }
}

pub fn graph_launch(exec: *mut c_void, stream: *mut c_void) -> Result<(), String> {
    #[cfg(feature = "cuda-mem")]
    {
        real::graph_launch(exec, stream)
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        let _ = (exec, stream);
        Err("this build has no CUDA graph backend: rebuild with --features cuda-mem".to_string())
    }
}

pub fn graph_exec_destroy(exec: *mut c_void) {
    #[cfg(feature = "cuda-mem")]
    real::graph_exec_destroy(exec);
}

pub fn graph_destroy(graph: *mut c_void) {
    #[cfg(feature = "cuda-mem")]
    real::graph_destroy(graph);
}

/// The driver's text for one error code, where a code alone would hide the cause.
pub fn error_text(code: i32) -> String {
    #[cfg(feature = "cuda-mem")]
    {
        real::error_text(code)
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        format!("CUDA error {code} (no CUDA runtime in this build)")
    }
}

/// Reads and clears the sticky runtime error.
pub fn take_last_error() -> i32 {
    #[cfg(feature = "cuda-mem")]
    {
        real::last_error()
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        0
    }
}

/// `(total_bytes, free_bytes)` of the current device.
///
/// Sampled by the benchmark's watchdog thread: `cudaMemGetInfo` reports the whole
/// process's footprint on the device, including allocations the vendor makes
/// inside `d41f_sym_buffer_create`, which the driver's own bookkeeping cannot see.
pub fn mem_info() -> Result<(u64, u64), String> {
    #[cfg(feature = "cuda-mem")]
    {
        real::mem_info()
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        Err("this build has no CUDA runtime: a device-memory figure needs --features cuda-mem"
            .to_string())
    }
}

/// One high-water reading of device memory over an interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemSample {
    /// Highest `total - free` seen, in bytes.
    pub peak_used_bytes: u64,
    /// The device's total memory, in bytes.
    pub total_bytes: u64,
    /// `total - free` at the first successful sample.
    pub first_used_bytes: u64,
    /// `total - free` at the last successful sample.
    pub last_used_bytes: u64,
    /// Successful `cudaMemGetInfo` calls behind the figures.
    pub samples: u64,
}

impl MemSample {
    /// True when at least one sample succeeded on a non-zero-sized device.
    pub fn measured(&self) -> bool {
        self.samples > 0 && self.total_bytes > 0
    }
}

/// Samples the device's free memory while a phase runs.
///
/// A sample after the pass would miss a peak the pass frees before it returns
/// (the per-layer buffers), so the watchdog samples every 20 ms for the whole
/// interval. `cudaMemGetInfo` reports the whole device's free memory, which is
/// what makes the figure include allocations the driver's own bookkeeping cannot
/// see: the CUDA context and the vendor's symmetric buffer.
///
/// The sampler is started only after the caller has selected this rank's device
/// on the main thread; `start_on(Some(rank))` repeats that selection on the
/// sampler's own thread, because CUDA's current device is per-thread.
pub struct MemSampler {
    stop: Arc<AtomicBool>,
    peak: Arc<AtomicU64>,
    total: Arc<AtomicU64>,
    first: Arc<AtomicU64>,
    last: Arc<AtomicU64>,
    samples: Arc<AtomicU64>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl MemSampler {
    /// Starts on the process's default device.
    pub fn start() -> Self {
        Self::start_on(None)
    }

    /// Starts after selecting `device` (if given) on the sampler's thread.
    pub fn start_on(device: Option<i32>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let peak = Arc::new(AtomicU64::new(0));
        let total = Arc::new(AtomicU64::new(0));
        let first = Arc::new(AtomicU64::new(0));
        let last = Arc::new(AtomicU64::new(0));
        let samples = Arc::new(AtomicU64::new(0));
        let (s, p, t, f, l, n) =
            (stop.clone(), peak.clone(), total.clone(), first.clone(), last.clone(), samples.clone());
        let handle = std::thread::spawn(move || {
            if let Some(device) = device {
                // A failure is not fatal: `mem_info` will fail too and the caller
                // then reports null rather than a number from the wrong device.
                let _ = set_device(device);
            }
            let (mut max, mut total_bytes, mut first_used, mut last_used, mut count) = (0u64, 0u64, 0u64, 0u64, 0u64);
            while !s.load(Ordering::Relaxed) {
                if let Ok((total, free)) = mem_info() {
                    let used = total.saturating_sub(free);
                    if count == 0 {
                        first_used = used;
                    }
                    last_used = used;
                    total_bytes = total;
                    max = max.max(used);
                    count += 1;
                }
                // `cudaMemGetInfo` is slow on this device (nsys: ~7 ms per call,
                // 88.7% of the CUDA API time at a 20 ms interval) and its calls
                // contend with the main thread's launches. The peak a 250 ms
                // interval misses is noise against the high-water marks the arms
                // report; DS41F_MEM_SAMPLE_MS restores the old cadence for a
                // diagnostic that needs it.
                std::thread::sleep(Duration::from_millis(
                    std::env::var("DS41F_MEM_SAMPLE_MS")
                        .ok()
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(250),
                ));
            }
            p.store(max, Ordering::Relaxed);
            t.store(total_bytes, Ordering::Relaxed);
            f.store(first_used, Ordering::Relaxed);
            l.store(last_used, Ordering::Relaxed);
            n.store(count, Ordering::Relaxed);
        });
        Self { stop, peak, total, first, last, samples, handle: Some(handle) }
    }

    /// Stops the sampler and returns its figures, or `None` when no sample
    /// succeeded. `None` is what the caller turns into a null manifest field:
    /// the build without a CUDA runtime samples nothing, and a zero would read
    /// as a measured empty card.
    pub fn finish(mut self) -> Option<MemSample> {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        let samples = self.samples.load(Ordering::Relaxed);
        let total = self.total.load(Ordering::Relaxed);
        if samples == 0 || total == 0 {
            return None;
        }
        Some(MemSample {
            peak_used_bytes: self.peak.load(Ordering::Relaxed),
            total_bytes: total,
            first_used_bytes: self.first.load(Ordering::Relaxed),
            last_used_bytes: self.last.load(Ordering::Relaxed),
            samples,
        })
    }
}

impl Drop for MemSampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// The pointer-class query the C launchers make before a launch.
pub fn is_device(ptr: *const c_void) -> bool {
    (ops().is_device)(ptr)
}

/// Whether this process's "device" memory is ordinary host memory.
///
/// False for every delivered backend, and an entry whose body is host code must
/// never be handed real device memory. The test-only fake backend can back its
/// allocations with host memory, so a test can run such an arm.
pub fn device_memory_is_host_addressable() -> bool {
    #[cfg(test)]
    {
        backend() == "fake" && fake::host_backed()
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Selects this process's CUDA device. Only a `cuda-mem` build has a runtime.
pub fn set_device(device: i32) -> Result<(), String> {
    #[cfg(feature = "cuda-mem")]
    {
        real::set_device(device)
    }
    #[cfg(not(feature = "cuda-mem"))]
    {
        let _ = device;
        Err("this build has no CUDA runtime: selecting an EP rank's device needs \
             --features cuda-mem"
            .to_string())
    }
}

// ---------------------------------------------------------------------------
// the fake backend (tests)
// ---------------------------------------------------------------------------

/// A backend with no CUDA behind it: it keeps the bytes in a map keyed by the
/// "device" address and counts every call, so the sandbox can assert the
/// round-trip, the free on `Drop` and the pointer-class rule.
#[cfg(test)]
pub mod fake {
    use super::{CudaOps, Mode};
    use core::ffi::c_void;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    /// Device addresses handed out start here, so a host pointer can never be
    /// mistaken for one.
    const BASE: usize = 0x7d00_0000_0000;
    const STRIDE: usize = 0x1000;

    static NEXT: AtomicUsize = AtomicUsize::new(0);
    static MALLOCS: AtomicUsize = AtomicUsize::new(0);
    static FREES: AtomicUsize = AtomicUsize::new(0);
    static H2D_BYTES: AtomicUsize = AtomicUsize::new(0);
    static D2H_BYTES: AtomicUsize = AtomicUsize::new(0);
    static BATCH_CALLS: AtomicUsize = AtomicUsize::new(0);
    static BATCH_COPIES: AtomicUsize = AtomicUsize::new(0);
    /// Fake stream handles: never reset, like event handles, so no two streams share one.
    static STREAM_NEXT: AtomicUsize = AtomicUsize::new(0);
    const STREAM_BASE: usize = 0x7e00_0000_0000;
    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static FAIL_MALLOC: AtomicUsize = AtomicUsize::new(0);
    /// Page-locked host blocks the fake hands out.
    ///
    /// Real allocations, not fake addresses: the staging layer writes the bytes
    /// into the page with an ordinary host copy before it enqueues the transfer,
    /// so a placeholder address would segfault the test that exercises the path.
    /// The map owns the `Vec`, which keeps the buffer alive between the two calls.
    static HOST_LIVE: AtomicUsize = AtomicUsize::new(0);
    static HOST_ALLOCS: AtomicUsize = AtomicUsize::new(0);
    static ASYNC_H2D_BYTES: AtomicUsize = AtomicUsize::new(0);
    static ASYNC_D2H_BYTES: AtomicUsize = AtomicUsize::new(0);
    /// When set, `event_record` leaves the event incomplete until
    /// [`complete_events`]: the arena-reuse test needs an in-flight copy.
    static EVENTS_DEFERRED: AtomicBool = AtomicBool::new(false);
    static EVENT_NEXT: AtomicUsize = AtomicUsize::new(0);
    /// `cudaStreamWaitEvent` calls the fake has seen.
    ///
    /// The fake has no timeline, so a wait is not an ordering it can enforce; what
    /// it offers the two-lane tests is the record that the call reached the table
    /// with these handles, which is what a fork's join can be asserted against
    /// without a device.
    static WAIT_CALLS: AtomicUsize = AtomicUsize::new(0);
    /// Fake event handles: never dereferenced, only used as map keys.
    const EVENT_BASE: usize = 0x7f00_0000_0000;
    /// The node count the fake reports for a graph (`cudaGraphGetNodes`).
    ///
    /// The fake has no graph objects, so the count a capture path asks for is a
    /// value a test states: that is enough to prove the binding reaches the table
    /// and that the report carries the number, without a driver.
    static GRAPH_NODES: AtomicUsize = AtomicUsize::new(0);
    /// When set, a fresh allocation is filled with 0xA5 instead of zeroes.
    ///
    /// `cudaMalloc` hands back whatever was there, so a fake that always returns zeroes is kinder than the
    /// device and hides every "allocated but never written" defect - the class that cost three rounds on the
    /// mixture-of-experts gate. Off by default because it is global state shared by the parallel tests, and a
    /// test that turns it on must hold the device lock and turn it off again.
    static POISON: AtomicBool = AtomicBool::new(false);
    /// When set, `malloc` hands out real host memory instead of a reserved address.
    ///
    /// An arm whose entry is the host composition in this build (the mock shim
    /// links `_ref` bodies) cannot run against the reserved range: the body would
    /// dereference it on the CPU. Host backing keeps the buffers device-typed for
    /// their callers and lets that body read them; `reset` clears it.
    static HOST_BACKED: AtomicBool = AtomicBool::new(false);

    fn store() -> &'static Mutex<BTreeMap<usize, Vec<u8>>> {
        static STORE: OnceLock<Mutex<BTreeMap<usize, Vec<u8>>>> = OnceLock::new();
        STORE.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    /// The allocation whose block contains `ptr`.
    ///
    /// A 2-D copy names the first row's address, which for a column-interleaved
    /// destination is an interior pointer; the map is keyed by allocation base,
    /// so the fake resolves the block the way the driver does.
    fn enclosing(map: &BTreeMap<usize, Vec<u8>>, ptr: usize) -> Option<usize> {
        map.iter()
            .rev()
            .find(|(base, slot)| ptr >= **base && ptr - **base < slot.len())
            .map(|(base, _)| *base)
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct Counters {
        pub mallocs: usize,
        pub frees: usize,
        pub live: usize,
        pub h2d_bytes: usize,
        pub d2h_bytes: usize,
        pub host_allocations: usize,
        pub host_live: usize,
        pub async_h2d_bytes: usize,
        pub async_d2h_bytes: usize,
    }

    /// One `cudaStreamWaitEvent` the fake backend saw.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Wait {
        /// The stream that waits, as an address.
        pub stream: usize,
        /// The event waited on, as an address.
        pub event: usize,
        /// The flags the caller passed; the fake only accepts the default.
        pub flags: u32,
    }

    fn wait_log() -> &'static Mutex<Vec<Wait>> {
        static WAITS: OnceLock<Mutex<Vec<Wait>>> = OnceLock::new();
        WAITS.get_or_init(|| Mutex::new(Vec::new()))
    }

    /// How many waits the fake has served since the last [`reset`].
    pub fn wait_count() -> usize {
        WAIT_CALLS.load(Ordering::SeqCst)
    }

    /// The waits the fake has served, in call order.
    pub fn waits() -> Vec<Wait> {
        wait_log().lock().map(|waits| waits.clone()).unwrap_or_default()
    }

    /// Snapshot of every counter.
    pub fn counters() -> Counters {
        Counters {
            mallocs: MALLOCS.load(Ordering::SeqCst),
            frees: FREES.load(Ordering::SeqCst),
            live: LIVE.load(Ordering::SeqCst),
            h2d_bytes: H2D_BYTES.load(Ordering::SeqCst),
            d2h_bytes: D2H_BYTES.load(Ordering::SeqCst),
            host_allocations: HOST_ALLOCS.load(Ordering::SeqCst),
            host_live: HOST_LIVE.load(Ordering::SeqCst),
            async_h2d_bytes: ASYNC_H2D_BYTES.load(Ordering::SeqCst),
            async_d2h_bytes: ASYNC_D2H_BYTES.load(Ordering::SeqCst),
        }
    }

    /// Makes `event_record` leave the event incomplete until [`complete_events`].
    pub fn defer_events(on: bool) {
        EVENTS_DEFERRED.store(on, Ordering::SeqCst);
    }

    /// Marks every recorded event complete, the way a drained device would.
    pub fn complete_events() {
        if let Ok(mut events) = events().lock() {
            for done in events.values_mut() {
                *done = true;
            }
        }
    }

    fn events() -> &'static Mutex<BTreeMap<usize, bool>> {
        static EVENTS: OnceLock<Mutex<BTreeMap<usize, bool>>> = OnceLock::new();
        EVENTS.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    fn host_store() -> &'static Mutex<BTreeMap<usize, Vec<u8>>> {
        static STORE: OnceLock<Mutex<BTreeMap<usize, Vec<u8>>>> = OnceLock::new();
        STORE.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    fn host_alloc(bytes: usize) -> Result<*mut c_void, String> {
        let mut data = vec![0u8; bytes.max(1)];
        let address = data.as_mut_ptr() as usize;
        let mut map = host_store().lock().map_err(|e| e.to_string())?;
        map.insert(address, std::mem::take(&mut data));
        // The counters describe the test that holds the device-test lock. Code from a parallel
        // test (host-tier pages, the staging arena, the observers) reaches this fake through the
        // installed backend without the lock; its page is served as before, but it is not counted,
        // just as its `host_free` is ignored (seen as host_live 13 for 1 under the parallel CPU
        // gates). The next `reset` reclaims it.
        if caller_holds_serial() {
            HOST_ALLOCS.fetch_add(1, Ordering::SeqCst);
            HOST_LIVE.fetch_add(1, Ordering::SeqCst);
        }
        Ok(address as *mut c_void)
    }

    fn host_free(ptr: *mut c_void) -> Result<(), String> {
        // As `free`: a block released after its test dropped the device-test lock is left to the
        // next `reset` (a host address is a real allocation's, so it can be handed out again).
        if !caller_holds_serial() {
            return Ok(());
        }
        let address = ptr as usize;
        let mut map = host_store().lock().map_err(|e| e.to_string())?;
        if map.remove(&address).is_none() {
            return Err(format!("fake cudaFreeHost: {address:#x} was not allocated"));
        }
        HOST_LIVE.fetch_sub(1, Ordering::SeqCst);
        Ok(())
    }

    fn check_host(ptr: *const c_void) -> Result<usize, String> {
        let address = ptr as usize;
        if host_store().lock().map_err(|e| e.to_string())?.contains_key(&address) {
            Ok(address)
        } else {
            Err(format!("fake: {address:#x} is not page-locked host memory"))
        }
    }

    fn h2d_async(
        dst: *mut c_void,
        src: *const c_void,
        len: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        let host = check_host(src)?;
        let bytes = {
            let store = host_store().lock().map_err(|e| e.to_string())?;
            let slot = store.get(&host).expect("check_host just found it");
            if slot.len() < len {
                return Err(format!("fake cudaMemcpyAsync(H2D): {len} of {} bytes", slot.len()));
            }
            slot[..len].to_vec()
        };
        let address = dst as usize;
        let mut map = store().lock().map_err(|e| e.to_string())?;
        let slot = map.get_mut(&address).ok_or_else(|| format!("fake H2D async: {address:#x} unknown"))?;
        if slot.len() < len {
            return Err(format!("fake H2D async: {address:#x} holds {} bytes, writing {len}", slot.len()));
        }
        slot[..len].copy_from_slice(&bytes);
        H2D_BYTES.fetch_add(len, Ordering::SeqCst);
        ASYNC_H2D_BYTES.fetch_add(len, Ordering::SeqCst);
        Ok(())
    }

    fn d2h_async(
        dst: *mut c_void,
        src: *const c_void,
        len: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        let host = check_host(dst)?;
        let address = src as usize;
        let bytes = {
            let map = store().lock().map_err(|e| e.to_string())?;
            let slot = map.get(&address).ok_or_else(|| format!("fake D2H async: {address:#x} unknown"))?;
            if slot.len() < len {
                return Err(format!("fake D2H async: reading {len} of {} bytes", slot.len()));
            }
            slot[..len].to_vec()
        };
        let mut store = host_store().lock().map_err(|e| e.to_string())?;
        let slot = store.get_mut(&host).expect("check_host just found it");
        slot[..len].copy_from_slice(&bytes);
        D2H_BYTES.fetch_add(len, Ordering::SeqCst);
        ASYNC_D2H_BYTES.fetch_add(len, Ordering::SeqCst);
        Ok(())
    }

    fn d2d_async(
        dst: *mut c_void,
        src: *const c_void,
        len: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        let address = src as usize;
        let bytes = {
            let map = store().lock().map_err(|e| e.to_string())?;
            let slot = map.get(&address).ok_or_else(|| format!("fake D2D: {address:#x} unknown"))?;
            if slot.len() < len {
                return Err(format!("fake D2D: reading {len} of {} bytes", slot.len()));
            }
            slot[..len].to_vec()
        };
        let target = dst as usize;
        let mut map = store().lock().map_err(|e| e.to_string())?;
        let slot = map.get_mut(&target).ok_or_else(|| format!("fake D2D: {target:#x} unknown"))?;
        if slot.len() < len {
            return Err(format!("fake D2D: {target:#x} holds {} bytes, writing {len}", slot.len()));
        }
        slot[..len].copy_from_slice(&bytes);
        Ok(())
    }

    /// One batch call: every copy resolves the allocation that holds its address (an offset
    /// into a buffer, unlike `d2d_async`, which takes base addresses only), in list order. The
    /// call's stream, hint and copy count go to [`batch_log`].
    fn batch_async(
        dsts: &[*mut c_void],
        srcs: &[*const c_void],
        sizes: &[usize],
        stream: *mut c_void,
        hint: super::BatchHint,
    ) -> Result<(), String> {
        if dsts.len() != srcs.len() || dsts.len() != sizes.len() {
            return Err("fake batch D2D: list lengths differ".into());
        }
        let mut map = store().lock().map_err(|e| e.to_string())?;
        let locate = |map: &BTreeMap<usize, Vec<u8>>, address: usize, len: usize| -> Result<(usize, usize), String> {
            let (&base, bytes) = map.range(..=address).next_back()
                .ok_or_else(|| format!("fake batch D2D: {address:#x} unknown"))?;
            let offset = address - base;
            if offset + len > bytes.len() {
                return Err(format!("fake batch D2D: {address:#x} + {len} outside its {}-byte buffer", bytes.len()));
            }
            Ok((base, offset))
        };
        for ((&dst, &src), &len) in dsts.iter().zip(srcs).zip(sizes) {
            let (src_base, src_offset) = locate(&map, src as usize, len)?;
            let bytes = map[&src_base][src_offset..src_offset + len].to_vec();
            let (dst_base, dst_offset) = locate(&map, dst as usize, len)?;
            map.get_mut(&dst_base).expect("located")[dst_offset..dst_offset + len].copy_from_slice(&bytes);
        }
        BATCH_CALLS.fetch_add(1, Ordering::SeqCst);
        BATCH_COPIES.fetch_add(dsts.len(), Ordering::SeqCst);
        batch_calls().lock().map_err(|e| e.to_string())?.push(BatchCall { stream: stream as usize, hint, copies: dsts.len() });
        Ok(())
    }

    /// `(calls, copies)` of the batch copies since the last reset.
    pub fn batch_counts() -> (usize, usize) {
        (BATCH_CALLS.load(Ordering::SeqCst), BATCH_COPIES.load(Ordering::SeqCst))
    }

    /// One batch call the fake served.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct BatchCall {
        pub stream: usize,
        pub hint: super::BatchHint,
        pub copies: usize,
    }

    fn batch_calls() -> &'static Mutex<Vec<BatchCall>> {
        static CALLS: OnceLock<Mutex<Vec<BatchCall>>> = OnceLock::new();
        CALLS.get_or_init(|| Mutex::new(Vec::new()))
    }

    /// The batch calls since the last reset, in call order.
    pub fn batch_log() -> Vec<BatchCall> {
        batch_calls().lock().map(|calls| calls.clone()).unwrap_or_default()
    }

    /// A fake stream handle: a fresh address, distinct from every allocation and event.
    fn stream_new() -> Result<*mut c_void, String> {
        Ok((STREAM_BASE + STREAM_NEXT.fetch_add(1, Ordering::SeqCst) * 64) as *mut c_void)
    }

    fn d2d_2d_async(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        if width > spitch || width > dpitch {
            return Err(format!(
                "fake cudaMemcpy2DAsync: width {width} exceeds a pitch ({spitch}/{dpitch})"
            ));
        }
        let source = src as usize;
        let target = dst as usize;
        let mut map = store().lock().map_err(|e| e.to_string())?;
        for row in 0..height {
            let bytes = {
                let base = enclosing(&map, source)
                    .ok_or_else(|| format!("fake 2-D D2D: {source:#x} is not in an allocation"))?;
                let slot = &map[&base];
                let at = source - base + row * spitch;
                if at + width > slot.len() {
                    return Err(format!("fake 2-D D2D: source row {row} reads {width} of {} bytes", slot.len()));
                }
                slot[at..at + width].to_vec()
            };
            let base = enclosing(&map, target)
                .ok_or_else(|| format!("fake 2-D D2D: {target:#x} is not in an allocation"))?;
            let slot = map.get_mut(&base).expect("enclosing just found it");
            let at = target - base + row * dpitch;
            if at + width > slot.len() {
                return Err(format!("fake 2-D D2D: destination row {row} writes {width} of {} bytes", slot.len()));
            }
            slot[at..at + width].copy_from_slice(&bytes);
        }
        Ok(())
    }

    fn ev_new(_blocking: bool) -> Result<*mut c_void, String> {
        let slot = EVENT_NEXT.fetch_add(1, Ordering::SeqCst);
        let address = EVENT_BASE + slot * 64;
        events().lock().map_err(|e| e.to_string())?.insert(address, false);
        Ok(address as *mut c_void)
    }

    fn ev_record(event: *mut c_void, _stream: *mut c_void) -> Result<(), String> {
        let address = event as usize;
        let deferred = EVENTS_DEFERRED.load(Ordering::SeqCst);
        let mut events = events().lock().map_err(|e| e.to_string())?;
        let done = events.get_mut(&address).ok_or_else(|| format!("fake event {address:#x} unknown"))?;
        *done = !deferred;
        Ok(())
    }

    /// The fake's `cudaStreamWaitEvent`: records the join and refuses what the real
    /// entry refuses.
    ///
    /// It validates the same three arguments the real binding does - a live event
    /// handle, an explicit stream, the default flag - so a test that gets a call's
    /// shape wrong fails the way a device run would, then appends the wait to the
    /// log [`waits`] returns.
    fn stream_wait_event(
        stream: *mut c_void,
        event: *mut c_void,
        flags: u32,
    ) -> Result<(), String> {
        if event.is_null() {
            return Err("fake cudaStreamWaitEvent: the event handle is null".to_string());
        }
        if stream.is_null() {
            return Err(
                "fake cudaStreamWaitEvent: the stream is the legacy default stream".to_string(),
            );
        }
        if flags != 0 {
            return Err(format!(
                "fake cudaStreamWaitEvent: flags {flags} are not bound (only cudaEventWaitDefault)"
            ));
        }
        let address = event as usize;
        if !events().lock().map_err(|e| e.to_string())?.contains_key(&address) {
            return Err(format!("fake cudaStreamWaitEvent: event {address:#x} unknown"));
        }
        wait_log().lock().map_err(|e| e.to_string())?.push(Wait {
            stream: stream as usize,
            event: address,
            flags,
        });
        WAIT_CALLS.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn ev_query(event: *mut c_void) -> Result<bool, String> {
        let address = event as usize;
        events()
            .lock()
            .map_err(|e| e.to_string())?
            .get(&address)
            .copied()
            .ok_or_else(|| format!("fake event {address:#x} unknown"))
    }

    fn ev_sync(event: *mut c_void) -> Result<(), String> {
        let address = event as usize;
        let mut events = events().lock().map_err(|e| e.to_string())?;
        let done = events.get_mut(&address).ok_or_else(|| format!("fake event {address:#x} unknown"))?;
        *done = true;
        Ok(())
    }

    fn ev_free(event: *mut c_void) {
        let _ = events().lock().map(|mut events| events.remove(&(event as usize)));
    }

    /// Zeroes the counters and drops the stored bytes (call with the test lock held).
    /// Fills subsequent allocations with 0xA5, so a buffer that is never written is visibly not zero.
    pub fn poison_allocations(on: bool) {
        POISON.store(on, Ordering::SeqCst);
    }

    /// Backs subsequent device allocations with real host memory (`HOST_BACKED`).
    /// Call with the device lock held, before the buffers are made.
    pub fn host_backed_device_memory(on: bool) {
        HOST_BACKED.store(on, Ordering::SeqCst);
    }

    /// Whether this backend's device allocations are host memory.
    pub fn host_backed() -> bool {
        HOST_BACKED.load(Ordering::SeqCst)
    }

    pub fn reset() {
        // The staging arena outlives a test on purpose (the engine keeps its
        // page-locked pages for the process's life), but its slots name fake
        // device addresses and fake events that this reset invalidates. Dropping
        // them here keeps a later test from reusing a slot whose event no longer
        // exists.
        crate::copystage::release_staging();
        POISON.store(false, Ordering::SeqCst);
        HOST_BACKED.store(false, Ordering::SeqCst);
        // Synthetic addresses are process-wide identities. Slot ledgers can
        // outlive this backend's storage reset, so reusing a handle would let
        // an old graph slot intercept an unrelated allocation's free.
        //
        // Each map is cleared together with the counters that describe it, under that map's lock
        // (the lock `malloc` / `free` and `host_alloc` / `host_free` hold while they move them): a
        // free that ran between zeroing `live` and clearing the map would find its entry still there
        // and take `live` below zero for the test that holds the device-test lock.
        {
            let mut map = store().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            map.clear();
            MALLOCS.store(0, Ordering::SeqCst);
            FREES.store(0, Ordering::SeqCst);
            LIVE.store(0, Ordering::SeqCst);
        }
        {
            let mut map = host_store().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            map.clear();
            HOST_LIVE.store(0, Ordering::SeqCst);
            HOST_ALLOCS.store(0, Ordering::SeqCst);
        }
        H2D_BYTES.store(0, Ordering::SeqCst);
        D2H_BYTES.store(0, Ordering::SeqCst);
        FAIL_MALLOC.store(0, Ordering::SeqCst);
        ASYNC_H2D_BYTES.store(0, Ordering::SeqCst);
        ASYNC_D2H_BYTES.store(0, Ordering::SeqCst);
        BATCH_CALLS.store(0, Ordering::SeqCst);
        BATCH_COPIES.store(0, Ordering::SeqCst);
        batch_calls().lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clear();
        // Event handles are process-wide identities as the device addresses are (`NEXT` is never
        // reset either): a handle an earlier test still holds - a cached slot, a value captured
        // before its reset - must not name the first event the next test creates, or its free or
        // record would remove or complete that test's event ("fake event 0x7f0000000000 unknown",
        // seen intermittently under the parallel CPU gates).
        EVENTS_DEFERRED.store(false, Ordering::SeqCst);
        WAIT_CALLS.store(0, Ordering::SeqCst);
        if let Ok(mut waits) = wait_log().lock() {
            waits.clear();
        }
        if let Ok(mut events) = events().lock() {
            events.clear();
        }
    }

    /// Makes the next `n` allocations fail, to exercise the error path.
    pub fn fail_next_mallocs(n: usize) {
        FAIL_MALLOC.store(n, Ordering::SeqCst);
    }

    fn malloc(bytes: usize) -> Result<*mut c_void, String> {
        if FAIL_MALLOC.load(Ordering::SeqCst) > 0 {
            FAIL_MALLOC.fetch_sub(1, Ordering::SeqCst);
            return Err("fake cudaMalloc: out of memory".to_string());
        }
        // Zero, like `vec![0u8; bytes]` always did. A fake that returns zeroes is kinder than the device -
        // it hides every "allocated but never written" defect, which is the class that cost three rounds on
        // the mixture-of-experts gate - but poisoning the arena leaks across the parallel tests that share
        // this global store, so it is a separate change with its own isolation, not a rider on this fix.
        let fill = if POISON.load(Ordering::SeqCst) { 0xA5u8 } else { 0u8 };
        let mut data = vec![fill; bytes.max(1)];
        // Host-backed: the allocation's own address is the handle, so the entry
        // body that runs on the CPU can read it (see `HOST_BACKED`). The map owns
        // the `Vec`, exactly like a reserved-range slot, so `free` still releases it.
        let address = if HOST_BACKED.load(Ordering::SeqCst) {
            data.as_mut_ptr() as usize
        } else {
            BASE + NEXT.fetch_add(1, Ordering::SeqCst) * STRIDE
        };
        // The counters move under the map's lock, as `free` and `reset` move them: a count and the
        // map it describes never disagree for another thread (see `reset`).
        let mut map = store().lock().map_err(|e| e.to_string())?;
        map.insert(address, data);
        MALLOCS.fetch_add(1, Ordering::SeqCst);
        LIVE.fetch_add(1, Ordering::SeqCst);
        Ok(address as *mut c_void)
    }

    fn free(ptr: *mut c_void) -> Result<(), String> {
        // A free from a thread that does not hold the device-test lock belongs to a test that is
        // over: thread-local caches that own device buffers (the run-lifetime blocks of `decbuf`, for
        // one) are torn down when the test's thread exits, after its guard was dropped, while the next
        // test may already hold the lock. Such a free must not touch the map or the counters of the
        // test that holds it now: it would remove one of that test's entries when a host-backed
        // address is reused, or, landing inside that test's `reset`, take `live` below zero (seen as
        // 18446744073709551615 under the parallel CPU gates). The next `reset` reclaims the block.
        if !caller_holds_serial() {
            return Ok(());
        }
        let address = ptr as usize;
        let mut map = store().lock().map_err(|e| e.to_string())?;
        if map.remove(&address).is_none() {
            return Err(format!("fake cudaFree: {address:#x} was not allocated"));
        }
        FREES.fetch_add(1, Ordering::SeqCst);
        LIVE.fetch_sub(1, Ordering::SeqCst);
        Ok(())
    }

    fn h2d(dst: *mut c_void, src: &[u8]) -> Result<(), String> {
        let address = dst as usize;
        let mut map = store().lock().map_err(|e| e.to_string())?;
        let slot = map.get_mut(&address).ok_or_else(|| format!("fake H2D: {address:#x} unknown"))?;
        if slot.len() < src.len() {
            return Err(format!("fake H2D: {address:#x} holds {} bytes, writing {}", slot.len(), src.len()));
        }
        slot[..src.len()].copy_from_slice(src);
        H2D_BYTES.fetch_add(src.len(), Ordering::SeqCst);
        Ok(())
    }

    fn memset(dst: *mut c_void, value: u8, len: usize, _stream: *mut c_void) -> Result<(), String> {
        let address = dst as usize;
        let mut map = store().lock().map_err(|e| e.to_string())?;
        let slot = map.get_mut(&address).ok_or_else(|| format!("fake memset: {address:#x} unknown"))?;
        if slot.len() < len {
            return Err(format!("fake memset: {address:#x} holds {} bytes, filling {len}", slot.len()));
        }
        // Deliberately not counted as an H2D: zeroing a device buffer is not a transfer, and counting it
        // as one is what made this change break the tests that assert a round trip costs one transfer.
        slot[..len].fill(value);
        Ok(())
    }

    fn d2h(dst: &mut [u8], src: *const c_void) -> Result<(), String> {
        let address = src as usize;
        let map = store().lock().map_err(|e| e.to_string())?;
        let slot = map.get(&address).ok_or_else(|| format!("fake D2H: {address:#x} unknown"))?;
        if dst.len() > slot.len() {
            return Err(format!("fake D2H: reading {} of {} bytes", dst.len(), slot.len()));
        }
        dst.copy_from_slice(&slot[..dst.len()]);
        D2H_BYTES.fetch_add(dst.len(), Ordering::SeqCst);
        Ok(())
    }

    /// The fake's `cudaGraphGetNodes`: the count a test stated, for any non-null
    /// handle. A null handle is refused exactly as the real binding refuses it.
    fn graph_nodes(graph: *mut c_void) -> Result<usize, String> {
        if graph.is_null() {
            return Err("cudaGraphGetNodes: the graph handle is null".to_string());
        }
        Ok(GRAPH_NODES.load(Ordering::SeqCst))
    }

    /// States the node count the fake reports (tests only).
    pub fn set_graph_nodes(nodes: usize) {
        GRAPH_NODES.store(nodes, Ordering::SeqCst);
    }

    fn is_device(ptr: *const c_void) -> bool {
        let address = ptr as usize;
        // The reserved range is device memory by construction; a host-backed
        // allocation answers by the map, because its address is an ordinary host one.
        if address < BASE && !HOST_BACKED.load(Ordering::SeqCst) {
            return false;
        }
        store().lock().map(|map| map.contains_key(&address)).unwrap_or(false)
    }

    pub static OPS: CudaOps = CudaOps {
        name: "fake",
        malloc,
        free,
        h2d,
        d2h,
        is_device,
        memset,
        host_alloc,
        host_free,
        h2d_async,
        d2h_async,
        d2d_async,
        batch_async,
        stream_new,
        d2d_2d_async,
        graph_nodes,
        event_new: ev_new,
        event_record: ev_record,
        stream_wait_event,
        event_query: ev_query,
        event_sync: ev_sync,
        event_free: ev_free,
    };

    /// Switches to the fake backend. Does *not* clear anything: `reset` locks the
    /// allocation map, and a test that called this before taking the device lock
    /// would lock the map and the lock in the opposite order to every other test.
    pub fn install() {
        super::install(&OPS);
    }

    /// Installs the fake backend and zeroes its counters and map. Call while
    /// holding the device-test lock.
    pub fn install_clean() {
        super::install(&OPS);
        reset();
    }

    /// Switches the calling thread to device mode and installs the fake backend.
    /// Every device-mode test needs exactly this, and the thread scope is what
    /// keeps it from disturbing the parallel descriptor tests.
    pub fn enter_device_mode() {
        install_clean();
        super::set_thread_mode(Some(Mode::Device));
    }

    /// The process-wide lock every test that touches the fake backend serialises
    /// on.
    ///
    /// It lives here rather than beside one module's tests because two modules
    /// (the buffer tests and the copy-staging tests) mutate the same global
    /// backend, counters and staging arena, and two independent locks would not
    /// keep them apart.
    pub fn serial() -> std::sync::MutexGuard<'static, ()> {
        let guard = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        *SERIAL_HOLDER.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(std::thread::current().id());
        guard
    }

    static SERIAL: Mutex<()> = Mutex::new(());
    /// The thread that took [`serial`] last. It is not cleared when that guard drops (a
    /// `MutexGuard` runs no code of ours), so it names the holder only while the lock is held:
    /// [`caller_holds_serial`] asks the lock first.
    static SERIAL_HOLDER: Mutex<Option<std::thread::ThreadId>> = Mutex::new(None);

    /// Whether the calling thread holds [`serial`] now.
    ///
    /// A lock nobody holds is taken and released at once (`try_lock` succeeds, poisoned or not):
    /// not the caller's. A held lock is the caller's when the caller took it last. Between another
    /// thread's `lock` returning and its holder being recorded the answer names the previous holder;
    /// that thread has not reset or allocated yet, so a free it lets through finds the map as the
    /// previous test left it.
    fn caller_holds_serial() -> bool {
        match SERIAL.try_lock() {
            Ok(_) | Err(std::sync::TryLockError::Poisoned(_)) => false,
            Err(std::sync::TryLockError::WouldBlock) => {
                *SERIAL_HOLDER.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
                    == Some(std::thread::current().id())
            }
        }
    }

    /// Takes [`serial`] and enters device mode, holding the lock for the test.
    pub fn enter_device() -> std::sync::MutexGuard<'static, ()> {
        let guard = serial();
        enter_device_mode();
        guard
    }

    /// Leaves device mode (host buffers afterwards, fake still installed).
    pub fn leave_device_mode() {
        super::set_thread_mode(None);
    }

    mod lock_tests {
        use super::*;

        /// A free from a thread that does not hold the device-test lock - what a thread-local
        /// cache does when it is torn down after its test returned - leaves the map and the
        /// counters of the test that holds the lock alone; the holder's own frees still count, and
        /// a second free of the same block is still refused.
        #[test]
        fn a_free_without_the_device_lock_leaves_the_holders_backend_alone() {
            let _device = enter_device();
            let device = malloc(64).expect("fake device allocation") as usize;
            let host = host_alloc(64).expect("fake host allocation") as usize;
            std::thread::spawn(move || {
                free(device as *mut c_void).expect("ignored, not refused");
                host_free(host as *mut c_void).expect("ignored, not refused");
            })
            .join()
            .expect("the other thread");
            let after = counters();
            assert_eq!((after.live, after.frees, after.host_live), (1, 0, 1), "another thread's frees were ignored");
            free(device as *mut c_void).expect("the holder frees its block");
            host_free(host as *mut c_void).expect("the holder frees its page");
            let after = counters();
            assert_eq!((after.live, after.frees, after.host_live), (0, 1, 0));
            assert!(free(device as *mut c_void).is_err(), "a second free of the same block is refused");
        }

        /// A page-locked allocation from a thread that does not hold the device-test lock - a
        /// parallel test's host-tier, staging or observer code reaching the installed fake - leaves
        /// the counters of the test that holds the lock alone, as its free does; the page is still
        /// served and usable for copies.
        #[test]
        fn a_host_allocation_without_the_device_lock_leaves_the_holders_counters_alone() {
            let _device = enter_device();
            let host = host_alloc(64).expect("fake host allocation") as usize;
            let other = std::thread::spawn(|| host_alloc(64).expect("served, not refused") as usize)
                .join()
                .expect("the other thread");
            let after = counters();
            assert_eq!(
                (after.host_allocations, after.host_live),
                (1, 1),
                "another thread's host allocation was counted"
            );
            assert!(check_host(other as *const c_void).is_ok(), "the other thread's page is usable");
            host_free(host as *mut c_void).expect("the holder frees its page");
            let after = counters();
            assert_eq!((after.host_allocations, after.host_live), (1, 0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The allocation pool's out-of-memory retry keys on this: the runtime's
    /// cudaErrorMemoryAllocation as `fail` words it, and nothing else of that shape.
    #[test]
    fn out_of_memory_is_the_memory_allocation_error_only() {
        assert!(is_out_of_memory(&fail("cudaMalloc(5368709120)", 2)));
        assert!(is_out_of_memory("fake cudaMalloc: out of memory"));
        for other in [1, 20, 12, 700, 900] {
            assert!(!is_out_of_memory(&fail("cudaMalloc(64)", other)), "error {other}");
        }
    }

    /// A fake event handle created before a backend reset never names an event created after it:
    /// freeing or recording the stale handle leaves the new event alone.
    #[test]
    fn fake_event_handles_are_not_reused_across_a_reset() {
        let _device = fake::enter_device();
        let stale = event_new().unwrap();
        fake::reset();
        let fresh = event_new().unwrap();
        assert_ne!(stale, fresh, "a reset must not hand out an earlier event handle again");
        assert!(event_record(stale, std::ptr::dangling_mut()).is_err(), "the stale handle is unknown after the reset");
        event_free(stale);
        event_record(fresh, std::ptr::dangling_mut()).unwrap();
        assert!(event_query(fresh).unwrap());
        event_free(fresh);
    }

    /// The prefix cache's batch copy on the fake device: fragmented, out-of-order pages of
    /// two pools and a ring, at offsets inside their buffers, land in one batch call exactly
    /// where the ordered copies put them, and back again (install after capture).
    #[test]
    fn batch_copies_land_fragmented_pages_like_ordered_copies() {
        let _guard = fake::enter_device();
        let stream = 0x1 as *mut c_void;
        let page = 64;
        let alloc = |bytes: usize| (ops().malloc)(bytes).unwrap() as usize;
        let pattern = |seed: u8, len: usize| (0..len).map(|i| seed.wrapping_add((i * 7) as u8)).collect::<Vec<u8>>();
        let read = |address: usize, len: usize| {
            let mut bytes = vec![0; len];
            download_raw(&mut bytes, address as *const c_void).unwrap();
            bytes
        };
        // Two pools (a layer's main KV and index-K) for the slot and the cache, and a ring.
        let (slot_main, slot_index, slot_ring) = (alloc(8 * page), alloc(8 * page / 2), alloc(96));
        let (cache_main, cache_index, cache_ring) = (alloc(8 * page), alloc(8 * page / 2), alloc(3 * 96));
        for (seed, base, len) in [(1, slot_main, 8 * page), (2, slot_index, 4 * page), (3, slot_ring, 96),
                                  (4, cache_main, 8 * page), (5, cache_index, 4 * page), (6, cache_ring, 3 * 96)] {
            upload_raw(base as *mut c_void, &pattern(seed, len)).unwrap();
        }
        // Capture slot pages 0..4 into cache pages [6, 1, 3, 4] (runs 6 | 1 | 3-4) and the ring
        // into snapshot slot 2: what `prefix_cache_copies` builds for fragmented pages.
        let index_page = page / 2;
        let mut capture = Vec::new();
        for (slot_page, cache_page, run) in [(0, 6, 1), (1, 1, 1), (2, 3, 2)] {
            capture.push((cache_main + cache_page * page, slot_main + slot_page * page, run * page));
            capture.push((cache_index + cache_page * index_page, slot_index + slot_page * index_page, run * index_page));
        }
        capture.push((cache_ring + 2 * 96, slot_ring, 96));
        let ordered = |copies: &[(usize, usize, usize)], buffers: &[(usize, usize)]| {
            // The ordered copies on host images of the buffers.
            let mut images: Vec<(usize, Vec<u8>)> = buffers.iter().map(|&(base, len)| (base, read(base, len))).collect();
            for &(dst, src, len) in copies {
                let find = |images: &[(usize, Vec<u8>)], address: usize| {
                    images.iter().position(|(base, bytes)| *base <= address && address < base + bytes.len()).unwrap()
                };
                let (s, d) = (find(&images, src), find(&images, dst));
                let bytes = images[s].1[src - images[s].0..src - images[s].0 + len].to_vec();
                let offset = dst - images[d].0;
                images[d].1[offset..offset + len].copy_from_slice(&bytes);
            }
            images
        };
        let buffers = [(slot_main, 8 * page), (slot_index, 4 * page), (slot_ring, 96),
                       (cache_main, 8 * page), (cache_index, 4 * page), (cache_ring, 3 * 96)];
        let expected = ordered(&capture, &buffers);
        assert!(copies_independent(&capture));
        d2d_batch_async(&capture, stream).unwrap();
        assert_eq!(fake::batch_counts(), (1, capture.len()), "one batch call for all the copies");
        for (base, bytes) in &expected {
            assert_eq!(&read(*base, bytes.len()), bytes, "buffer {base:#x}");
        }
        // Install the same cache pages into slot pages 4..8 of the slot (the reverse direction).
        let install: Vec<_> = capture.iter().map(|&(cache, slot, len)| {
            let shift = if slot >= slot_main && slot < slot_main + 8 * page { 4 * page }
                        else if slot >= slot_index && slot < slot_index + 4 * page { 4 * index_page } else { 0 };
            (slot + shift, cache, len)
        }).collect();
        let expected = ordered(&install, &buffers);
        d2d_batch_async(&install, stream).unwrap();
        assert_eq!(fake::batch_counts(), (2, 2 * capture.len()));
        for (base, bytes) in &expected {
            assert_eq!(&read(*base, bytes.len()), bytes, "buffer {base:#x}");
        }
    }

    /// Copies that depend on each other are not batched: a destination overlapping another
    /// copy's destination (the later write wins) or source (the later copy reads the earlier
    /// one's result) goes one by one in list order. Zero-length copies are dropped and a single
    /// copy goes alone.
    #[test]
    fn dependent_copies_keep_their_order() {
        assert!(copies_independent(&[(0, 1000, 64), (64, 2000, 64), (128, 1064, 64)]), "touching ranges");
        assert!(!copies_independent(&[(0, 1000, 64), (32, 2000, 64)]), "destinations overlap");
        assert!(!copies_independent(&[(0, 1000, 64), (2000, 32, 64)]), "a source reads a destination");
        assert!(!copies_independent(&[(2000, 32, 64), (0, 1000, 64)]), "in either order");
        assert!(copies_independent(&[(0, 64, 64), (128, 192, 64)]), "a source right after a destination");
        let _guard = fake::enter_device();
        let stream = 0x1 as *mut c_void;
        let alloc = |bytes: usize| (ops().malloc)(bytes).unwrap() as usize;
        let (x, y, z) = (alloc(32), alloc(32), alloc(32));
        upload_raw(x as *mut c_void, &[1; 32]).unwrap();
        upload_raw(y as *mut c_void, &[2; 32]).unwrap();
        upload_raw(z as *mut c_void, &[3; 32]).unwrap();
        let read = |address: usize| {
            let mut bytes = vec![0; 32];
            download_raw(&mut bytes, address as *const c_void).unwrap();
            bytes
        };
        // y <- x, then z <- y: z ends with x's bytes, as the ordered copies give.
        d2d_batch_async(&[(y, x, 32), (z, y, 32)], stream).unwrap();
        assert_eq!((read(y), read(z)), (vec![1; 32], vec![1; 32]));
        // y <- z, then y <- x: the later write wins.
        upload_raw(z as *mut c_void, &[3; 32]).unwrap();
        d2d_batch_async(&[(y, z, 32), (y, x, 32)], stream).unwrap();
        assert_eq!(read(y), vec![1; 32]);
        d2d_batch_async(&[(y, z, 32), (x, z, 0)], stream).unwrap();
        assert_eq!(read(y), vec![3; 32], "a single copy after dropping the empty one");
        d2d_batch_async(&[], stream).unwrap();
        assert_eq!(fake::batch_counts(), (0, 0), "none of these went through the batch call");
        // The no-CUDA table names the missing runtime.
        let error = (missing::OPS.batch_async)(&[x as *mut c_void], &[y as *const c_void], &[32], stream, BatchHint::None).unwrap_err();
        assert!(error.contains("no CUDA"), "{error}");
    }

    /// The fake table's `cudaStreamWaitEvent`: the call reaches the backend with
    /// the caller's two handles, and the arguments the real binding refuses are
    /// refused here too.
    #[test]
    fn the_fake_backend_records_a_stream_wait() {
        let _guard = fake::enter_device();
        let primary = 0x1000 as *mut c_void;
        let lane = 0x2000 as *mut c_void;
        let _scope = ds41f_shim::stream::install(primary).expect("stream");
        let event = event_new().expect("event");
        event_record(event, primary).expect("record");
        // The binding is the join path: the wait closes a fork the phase recorded,
        // and a wait on an event that was never forked is refused by the ledger.
        ds41f_shim::stream::note_fork(event, primary).expect("the event is a fork point");
        let before = fake::wait_count();
        stream_wait_event(lane, event, 0).expect("the fake accepts the join");
        assert_eq!(fake::wait_count(), before + 1, "one call, one record");
        assert_eq!(
            fake::waits().last().copied().map(|wait| (wait.stream, wait.event, wait.flags)),
            Some((lane as usize, event as usize, 0)),
            "the wait names the caller's stream and the event it waits for"
        );
        // The three arguments the binding refuses, each for its own reason: a null
        // event has nothing to wait for, a null stream is the legacy default this
        // module keeps work off, and the external-event flag is not bound.
        assert!(stream_wait_event(lane, core::ptr::null_mut(), 0).is_err(), "a null event");
        assert!(
            stream_wait_event(core::ptr::null_mut(), event, 0).is_err(),
            "the legacy default stream"
        );
        assert!(stream_wait_event(lane, event, 1).is_err(), "flags the binding does not implement");
        assert!(
            stream_wait_event(lane, 0xdead_beef as *mut c_void, 0).is_err(),
            "an event handle the backend never minted"
        );
        assert_eq!(fake::wait_count(), before + 1, "a refused wait records nothing");
        event_free(event);
    }

    /// A build without a CUDA runtime answers the join through the stub, naming
    /// the missing capability instead of pretending the wait was enqueued.
    #[test]
    fn the_missing_backend_refuses_a_stream_wait() {
        // The table is called directly rather than installed: installing it would
        // change the process's backend under the tests that share this binary.
        let error = (missing::OPS.stream_wait_event)(1 as *mut c_void, 2 as *mut c_void, 0)
            .expect_err("the no-cuda table has no stream to wait with");
        assert!(error.contains("no CUDA"), "{error}");
    }

    /// The binding is the join: the wait is recorded as an operation of the lane it
    /// names, and the fork ledger closes the fork it waits on.
    #[test]
    fn the_wait_is_the_join_the_audit_reports() {
        let _guard = fake::enter_device();
        // The lane switch is pinned rather than read from the environment: the
        // shim compiled for this test binary is a normal dependency, not a test
        // build, so it would read an operator's DS41F_STREAM_LANES.
        ds41f_shim::stream::set_lane_switch_for_test(Some(true));
        let primary = 0x1000 as *mut c_void;
        let lane = 0x2000 as *mut c_void;
        let first = ds41f_shim::stream::install(primary).expect("primary");
        ds41f_shim::stream::audit_force_start();
        let second = ds41f_shim::stream::install_lane("indexer", lane).expect("lane");
        let event = event_new().expect("event");
        event_record(event, primary).expect("record the fork");
        ds41f_shim::stream::note_fork(event, primary).expect("the fork is a lane event");
        stream_wait_event(lane, event, 0).expect("the lane joins the fork");
        let snapshot = ds41f_shim::stream::audit_snapshot();
        assert_eq!(snapshot.open_forks, 0, "the fork was joined");
        assert_eq!(snapshot.forks.len(), 1);
        assert_eq!(snapshot.forks[0].waited_by, vec!["indexer".to_string()]);
        let wait_site = snapshot
            .all
            .iter()
            .find(|site| site.entry == STREAM_WAIT_ENTRY)
            .expect("the wait's call line is in the record");
        assert_eq!(wait_site.calls, 1);
        assert_eq!(wait_site.on_expected, 1, "the wait named the installed lane");
        assert_eq!(
            wait_site.streams,
            vec![(ds41f_shim::stream::describe(lane), 1)],
            "the wait is an operation of the lane it names"
        );
        assert_eq!(snapshot.lanes.len(), 2);
        assert_eq!(snapshot.lanes[1].joins, 1, "the lane's join is counted on the lane");
        assert!(snapshot.assert_joined().is_ok());
        ds41f_shim::stream::set_lane_switch_for_test(None);
        event_free(event);
        drop(second);
        drop(first);
    }
}

