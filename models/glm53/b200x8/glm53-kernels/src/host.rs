//! Host-side device primitives.
//!
//! Ported from the V4-Flash sibling crate's `DeviceBuf` / stream / event layer
//! (read-only reference; a cross-model dependency is barred by the isolation gate).
//! The contract is a method set plus invariants I-B1..I-B5, I-S1..I-S4, I-G3; keep
//! the public surface in step with it, since a grep-based contract gate compares the
//! two lists.
//!
//! Ordering note for `write`/`read`: kernels launched with `<<<>>>` land on the
//! calling thread's default stream (`build.rs` passes `--default-stream=per-thread`),
//! while a plain synchronous `cudaMemcpy` would go to the legacy NULL stream. Those
//! two are not implicitly ordered, so a copy queued on one does not wait for work
//! queued on the other. This module therefore queues copies on the per-thread
//! stream and synchronises that same stream, which restores FIFO ordering with the
//! kernels. The sibling crate paid for that lesson with a cross-stream race whose
//! symptom was a dirty read in a routing table.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use crate::{check_rt, Error, Result};
#[path = "host_observation.rs"]
pub mod observation;


/// `cudaStreamPerThread`, i.e. the per-thread default stream.
fn per_thread_stream() -> *mut c_void {
    2usize as *mut c_void
}

const H2D: i32 = 1;
const D2H: i32 = 2;
const D2D: i32 = 3;
/// `cudaHostAllocPortable`: visible to every device in the context group, not only
/// the one that allocated it.
const HOST_ALLOC_PORTABLE: u32 = 1;
/// `cudaHostAllocMapped`: the host pointer is device-accessible (UVA).
const HOST_ALLOC_MAPPED: u32 = 2;
/// `cudaHostRegisterDefault`: under UVA (64-bit Linux) the registered range is both
/// mapped and portable, the same as an `alloc_pinned` buffer.
const HOST_REGISTER_DEFAULT: u32 = 0;
/// `cudaStreamNonBlocking`: no implicit synchronisation with the legacy stream.
const STREAM_NON_BLOCKING: u32 = 1;
/// `cudaEventDisableTiming`: an ordering-only event (no elapsed-time support).
const EVENT_DISABLE_TIMING: u32 = 2;
/// `cudaStreamCaptureModeThreadLocal`: only this thread's illegal calls can
/// invalidate the capture, so a background host thread keeps working. Settled by
/// measurement: the `Global` alternative is *invalidated*
/// as soon as another thread does device work, which is exactly the MoE prefetch
/// thread's job.
const CAPTURE_THREAD_LOCAL: u32 = 1;

extern "C" {
    fn cudaGetDevice(dev: *mut i32) -> i32;
    fn cudaDeviceSynchronize() -> i32;
    fn cudaSetDevice(dev: i32) -> i32;
    fn cudaGetDeviceCount(count: *mut i32) -> i32;
    fn cudaDeviceCanAccessPeer(can: *mut i32, device: i32, peer: i32) -> i32;
    fn cudaDeviceEnablePeerAccess(peer: i32, flags: u32) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaFree(ptr: *mut c_void) -> i32;
    fn cudaHostAlloc(ptr: *mut *mut c_void, bytes: usize, flags: u32) -> i32;
    fn cudaFreeHost(ptr: *mut c_void) -> i32;
    fn cudaHostGetDevicePointer(dev: *mut *mut c_void, host: *mut c_void, flags: u32) -> i32;
    fn cudaHostRegister(ptr: *mut c_void, bytes: usize, flags: u32) -> i32;
    fn cudaHostUnregister(ptr: *mut c_void) -> i32;
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: i32,
        stream: *mut c_void,
    ) -> i32;
    fn glm53_small_copy(
        dst: *mut c_void,
        src: *const c_void,
        count: u32,
        unit: u32,
        blocks: u32,
        threads: u32,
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
    #[allow(clippy::too_many_arguments)]
    fn cudaMemcpyBatchAsync(
        dsts: *const *mut c_void,
        srcs: *const *const c_void,
        sizes: *const usize,
        count: usize,
        attrs: *const CopyAttributes,
        attrs_idxs: *const usize,
        num_attrs: usize,
        stream: *mut c_void,
    ) -> i32;
    fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> i32;
    fn cudaStreamDestroy(stream: *mut c_void) -> i32;
    fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
    fn cudaStreamQuery(stream: *mut c_void) -> i32;
    fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> i32;
    #[cfg(not(glm53_no_cuda))]
    fn cudaStreamIsCapturing(stream: *mut c_void, status: *mut i32) -> i32;
    fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> i32;
    fn cudaEventDestroy(event: *mut c_void) -> i32;
    fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
    fn cudaEventQuery(event: *mut c_void) -> i32;
    fn cudaEventSynchronize(event: *mut c_void) -> i32;
    fn cudaEventElapsedTime(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> i32;
    fn cudaStreamBeginCapture(stream: *mut c_void, mode: u32) -> i32;
    fn cudaStreamEndCapture(stream: *mut c_void, graph: *mut *mut c_void) -> i32;
    fn cudaGraphInstantiateWithFlags(exec: *mut *mut c_void, graph: *mut c_void, flags: u64)
        -> i32;
    fn cudaGraphLaunch(exec: *mut c_void, stream: *mut c_void) -> i32;
    fn cudaGraphDestroy(graph: *mut c_void) -> i32;
    fn cudaGraphExecDestroy(exec: *mut c_void) -> i32;
}

/// The device the calling thread currently targets.
fn current_device() -> i32 {
    let mut dev = 0i32;
    unsafe {
        observation::measure_call(observation::Operation::GetDevice, (0) as u64, || cudaGetDevice(&mut dev));
    }
    dev
}

/// `(free_bytes, total_bytes)` of the current device, from `cudaMemGetInfo`.
///
/// This is the one entry point the G-P5A1-9 three-way reconciliation is built on:
/// the device leg measures it before and after the
/// resident set and the arenas come up, so the free-memory drop can be compared
/// with the named byte terms rather than with a threshold.
///
/// A declarations-only build has no device to measure, so this is a named error
/// there and **never** a zero reading: a zero would let a stub run look like a
/// measurement (`free = 0, total = 0` is the shape a consumer would silently
/// accept). On hardware the first call also materialises the CUDA primary
/// context, so every reading taken afterwards is post-context; the context's own
/// footprint is therefore outside any delta measured from this call onward.
pub fn device_memory_info() -> Result<(u64, u64)> {
    if stub_mode() {
        return Err(Error(
            "device-memory: cudaMemGetInfo has no measurement in the declarations-only \
             (glm53_no_cuda) build; a stub run must never report device memory",
        ));
    }
    let mut free: usize = 0;
    let mut total: usize = 0;
    check_rt(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
    Ok((free as u64, total as u64))
}

/// The device the calling thread currently targets.
pub fn current_device_index() -> i32 {
    current_device()
}

/// Number of CUDA devices the runtime reports. A declarations-only build refuses
/// by name rather than reporting a plausible zero.
pub fn device_count() -> Result<u32> {
    if stub_mode() {
        return Err(Error(
            "device-memory: cudaGetDeviceCount has no answer in the declarations-only \
             (glm53_no_cuda) build; a stub run must never report a card count",
        ));
    }
    let mut count: i32 = 0;
    check_rt(unsafe { cudaGetDeviceCount(&mut count) }, "cudaGetDeviceCount")?;
    if count < 0 {
        return Err(Error("device-memory: cudaGetDeviceCount reported a negative count"));
    }
    Ok(count as u32)
}

/// Target device `dev` for subsequent allocations and launches on this thread.
///
/// This is the one entry point that makes a single-process multi-card run
/// possible: every [`DeviceBuf`] records the device current when it was
/// allocated, and every `<<<>>>` launch lands on the current device.
pub fn set_device(dev: i32) -> Result {
    if stub_mode() {
        return Err(Error(
            "device-memory: cudaSetDevice has no device in the declarations-only \
             (glm53_no_cuda) build",
        ));
    }
    if dev < 0 {
        return Err(Error("device-memory: cudaSetDevice was asked for a negative device"));
    }
    check_rt(unsafe { observation::measure_call(observation::Operation::SetDevice, (0) as u64, || cudaSetDevice(dev)) }, "cudaSetDevice")
}

/// Whether `device` can reach `peer`'s memory directly (peer access available).
pub fn can_access_peer(device: i32, peer: i32) -> Result<bool> {
    if stub_mode() {
        return Err(Error(
            "device-memory: cudaDeviceCanAccessPeer has no device in the \
             declarations-only (glm53_no_cuda) build",
        ));
    }
    let mut can: i32 = 0;
    check_rt(
        unsafe { cudaDeviceCanAccessPeer(&mut can, device, peer) },
        "cudaDeviceCanAccessPeer",
    )?;
    Ok(can == 1)
}

/// Establish peer access from the current device to `peer`.
///
/// `cudaErrorPeerAccessAlreadyEnabled` (704) is treated as success: the state the
/// caller asked for already holds. Anything else is a named refusal carrying the
/// runtime's code, never a silent no-op.
///
/// A runtime call also records its own return in the calling thread's sticky
/// last-error slot, and a kernel wrapper can only *peek* at that slot (see
/// `error.rs`). So the code this call recorded is consumed here, where it is known
/// to belong to this call: otherwise the benign 704 of a second bring-up over an
/// already-enabled pair is charged to the next kernel launch. That misattribution
/// is exactly what made an EP8 GPU run blame `sym copy across batched` for a peer
/// access that was already enabled, while the same kernel ran fine earlier in the
/// same process. A code that is neither this call's own return nor success is an
/// earlier latched error and is named, not swallowed.
pub fn enable_peer_access(peer: i32) -> Result {
    if stub_mode() {
        return Err(Error(
            "device-memory: cudaDeviceEnablePeerAccess has no device in the \
             declarations-only (glm53_no_cuda) build",
        ));
    }
    let rc = unsafe { cudaDeviceEnablePeerAccess(peer, 0) };
    if rc == 0 || rc == 704 {
        let recorded = crate::error::take_latched_code();
        if recorded != 0 && recorded != rc {
            return Err(crate::error::named_code(
                "cudaDeviceEnablePeerAccess",
                recorded,
            ));
        }
        Ok(())
    } else {
        Err(Error("device-memory: cudaDeviceEnablePeerAccess failed"))
    }
}

/// A synchronous device-to-device byte copy between two absolute device
/// pointers. Used by the per-segment fallback when peer access is unavailable
/// and by callers that hold explicit peer addresses.
///
/// # Safety
///
/// Both pointers must be valid for `bytes` reads/writes and must belong to
/// devices the calling thread can reach: a cross-card copy additionally needs
/// peer access established on the current device. The caller is responsible for
/// keeping the owning allocations alive for the duration of the call.
pub unsafe fn d2d_sync(dst: *mut c_void, src: *const c_void, bytes: usize) -> Result {
    if stub_mode() {
        return Err(Error(
            "device-memory: cudaMemcpy(DeviceToDevice) has no device in the \
             declarations-only (glm53_no_cuda) build",
        ));
    }
    if dst.is_null() || src.is_null() {
        return Err(Error("device-memory: a device-to-device copy needs two live pointers"));
    }
    check_rt(unsafe { observation::measure_copy_call(observation::Operation::Memcpy, (bytes) as u64, D2D, || cudaMemcpy(dst, src, bytes, D2D)) }, "cudaMemcpy d2d")
}

/// Submit an asynchronous device-to-device copy on `stream`.
///
/// The copy is ordered against every later operation on the same stream, so a
/// caller can reuse the source buffer for the next step without a host sync. This
/// is what lets the sharded expert step issue one copy per cell instead of fencing
/// the stream after every cell.
///
/// # Safety
///
/// Both pointers must be valid for `bytes` reads/writes and must belong to
/// devices the calling thread can reach: a cross-card copy additionally needs
/// peer access established on the current device. The caller is responsible for
/// keeping the owning allocations alive for the duration of the call.
pub unsafe fn d2d_async(
    stream: &Stream,
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
) -> Result {
    if stub_mode() {
        return Err(Error(
            "device-memory: cudaMemcpyAsync(DeviceToDevice) has no device in the \
             declarations-only (glm53_no_cuda) build",
        ));
    }
    if dst.is_null() || src.is_null() {
        return Err(Error("device-memory: a device-to-device copy needs two live pointers"));
    }
    check_rt(
        unsafe { observation::measure_copy_call(observation::Operation::MemcpyAsync, (bytes) as u64, D2D, || cudaMemcpyAsync(dst, src, bytes, D2D, stream.as_raw())) },
        "cudaMemcpyAsync d2d",
    )
}

/// One stream-ordered strided device-to-device copy: `height` rows of `width` bytes,
/// source rows `src_pitch` bytes apart, destination rows `dst_pitch` bytes apart.
///
/// Byte-identical to `height` calls of [`d2d_async`] on the same rows, but issued as a
/// single runtime call. `height == 0` is a no-op that issues nothing.
///
/// # Safety
///
/// Every row `r < height` must be valid for `width` bytes at `src + r * src_pitch`
/// (read) and `dst + r * dst_pitch` (write), on devices the calling thread can reach,
/// and the owning allocations must stay alive until the copy completes on `stream`.
pub unsafe fn d2d_2d_async(
    stream: &Stream,
    dst: *mut c_void,
    dst_pitch: usize,
    src: *const c_void,
    src_pitch: usize,
    width: usize,
    height: usize,
) -> Result {
    if height == 0 {
        return Ok(());
    }
    if stub_mode() {
        return Err(Error(
            "device-memory: cudaMemcpy2DAsync(DeviceToDevice) has no device in the \
             declarations-only (glm53_no_cuda) build",
        ));
    }
    if dst.is_null() || src.is_null() {
        return Err(Error("device-memory: a strided device copy needs two live pointers"));
    }
    if width == 0 || dst_pitch < width || src_pitch < width {
        return Err(Error("device-memory: a strided device copy needs pitches of at least the row width"));
    }
    let bytes = width.checked_mul(height).ok_or(Error("device-memory: strided copy extent overflows"))?;
    check_rt(
        unsafe {
            observation::measure_copy_call(observation::Operation::MemcpyAsync, bytes as u64, D2D, || {
                cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, height, D2D, stream.as_raw())
            })
        },
        "cudaMemcpy2DAsync d2d",
    )
}

/// `cudaMemcpyAttributes` (`cudaMemLocation` is a type and an id; unset here, they only
/// matter for managed or pageable memory).
#[repr(C)]
struct CopyAttributes {
    src_access_order: i32,
    src_location: [i32; 2],
    dst_location: [i32; 2],
    flags: u32,
}
/// `cudaMemcpySrcAccessOrderStream`: sources are read in stream order.
const SRC_ACCESS_ORDER_STREAM: i32 = 1;

/// Whether [`h2d_async`], [`d2h_async`] and [`DeviceBuf::read`] copy with a kernel.
static SMALL_COPY_KERNEL: AtomicBool = AtomicBool::new(false);

/// Copy the step's own small uploads and read-backs with a kernel over the pinned bytes, for the
/// whole process from now on.
///
/// A copy engine runs its work in the order it was queued, whatever the stream. On a B200 a 4 KB
/// upload of a step waits for every page of a host-tier load queued before it, and a 64-byte
/// read-back for every page written back (680 ms behind 38 GB); copies within the device do not
/// wait. A process with a host tier turns this on before its first step; without one the copy
/// engines are idle and the default, `cudaMemcpyAsync`, stays.
pub fn use_small_copy_kernel() {
    SMALL_COPY_KERNEL.store(true, Relaxed);
}

/// The largest copy the kernel takes; a larger one goes to a copy engine.
const SMALL_COPY_BYTES: usize = 1 << 20;

/// Whether the kernel makes a copy of `bytes`.
fn small_copy(bytes: usize) -> bool {
    SMALL_COPY_KERNEL.load(Relaxed) && (1..=SMALL_COPY_BYTES).contains(&bytes)
}

/// `(count, unit, blocks, threads)` of the launch: the widest element that both pointers and the
/// length allow, 256 threads a block, at most 16 blocks.
fn small_copy_launch(dst: usize, src: usize, bytes: usize) -> (u32, u32, u32, u32) {
    let unit = [8, 4].into_iter().find(|&unit| (dst | src | bytes).is_multiple_of(unit)).unwrap_or(1);
    let count = bytes / unit;
    (count as u32, unit as u32, count.div_ceil(256).clamp(1, 16) as u32, count.clamp(1, 256) as u32)
}

/// One copy between the device and pinned host memory on `stream`: the kernel when it is on and
/// the copy is small, else `cudaMemcpyAsync`. Returns the CUDA error code.
///
/// # Safety
/// Both sides are valid for `bytes` until the stream has run the copy, and the host side is
/// mapped pinned memory.
unsafe fn pinned_copy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32, stream: *mut c_void) -> i32 {
    if small_copy(bytes) {
        let (count, unit, blocks, threads) = small_copy_launch(dst as usize, src as usize, bytes);
        unsafe { glm53_small_copy(dst, src, count, unit, blocks, threads, stream) }
    } else {
        unsafe { cudaMemcpyAsync(dst, src, bytes, kind, stream) }
    }
}

/// Copies between device and pinned host memory, issued together to the copy engines
/// (`cudaMemcpyBatchAsync`): no kernel, so no SM is taken from the kernels of other streams.
#[derive(Default)]
pub struct HostCopies {
    dsts: Vec<*mut c_void>,
    srcs: Vec<*const c_void>,
    sizes: Vec<usize>,
}

impl HostCopies {
    pub fn push(&mut self, dst: usize, src: usize, bytes: usize) {
        self.dsts.push(dst as *mut c_void);
        self.srcs.push(src as *const c_void);
        self.sizes.push(bytes);
    }
    pub fn len(&self) -> usize {
        self.sizes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.sizes.is_empty()
    }
    /// `(dst, src, bytes)` of each copy.
    pub fn list(&self) -> Vec<(usize, usize, usize)> {
        (0..self.len()).map(|i| (self.dsts[i] as usize, self.srcs[i] as usize, self.sizes[i])).collect()
    }

    /// Enqueue copies `range` on `stream`, in no order among themselves.
    ///
    /// # Safety
    /// Every copy joins device memory to host memory registered with CUDA, in the direction
    /// `to_host` names; both sides stay valid until the stream has run them, and no two
    /// copies of the batch overlap.
    pub unsafe fn enqueue(&self, range: std::ops::Range<usize>, to_host: bool, stream: &Stream) -> Result {
        if range.is_empty() {
            return Ok(());
        }
        let (dsts, srcs, sizes) = (&self.dsts[range.clone()], &self.srcs[range.clone()], &self.sizes[range]);
        let attributes = CopyAttributes {
            src_access_order: SRC_ACCESS_ORDER_STREAM,
            src_location: [0; 2],
            dst_location: [0; 2],
            flags: 0,
        };
        let first = 0usize;
        let bytes = sizes.iter().sum::<usize>() as u64;
        let kind = if to_host { D2H } else { H2D };
        check_rt(
            // SAFETY: the three arrays hold `sizes.len()` entries and are read before the call
            // returns; the copies themselves are the caller's contract.
            unsafe {
                observation::measure_copy_call(observation::Operation::MemcpyAsync, bytes, kind, || {
                    cudaMemcpyBatchAsync(
                        dsts.as_ptr(),
                        srcs.as_ptr(),
                        sizes.as_ptr(),
                        sizes.len(),
                        &attributes,
                        &first,
                        1,
                        stream.as_raw(),
                    )
                })
            },
            "cudaMemcpyBatchAsync",
        )
    }
}

thread_local! {
    /// Capture nesting depth for this thread. A counter rather than a flag so a
    /// nested guard cannot clear the state while an outer capture is still open.
    static CAPTURE_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// Depth of registered captures (verify-step graphs): the owners that refuse every
    /// other capture accept these.
    static REGISTERED_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// The H2D copies of the current registered capture or stage-only pass, in order.
    static H2D_LAYOUT: RefCell<Option<Vec<H2dRecord>>> = const { RefCell::new(None) };
    /// While set, `h2d_async` only stages its bytes and records the copy (no CUDA call).
    static STAGE_ONLY: Cell<bool> = const { Cell::new(false) };
}

/// One H2D copy queued by [`h2d_async`]: its device destination, the pinned bytes it
/// reads and their length. A captured copy node reads these pinned bytes at
/// replay time, so a replay is valid only if the host staged the same layout again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct H2dRecord {
    pub dst: usize,
    pub stage: usize,
    pub bytes: usize,
}

/// Resets the registered-capture or stage-only state on every exit, panics included.
struct LayoutScope {
    registered: bool,
}

impl LayoutScope {
    fn open(registered: bool) -> Result<Self> {
        if STAGE_ONLY.with(|s| s.get()) || H2D_LAYOUT.with(|l| l.borrow().is_some()) {
            return Err(Error("a registered capture or stage-only pass is already open on this thread"));
        }
        H2D_LAYOUT.with(|l| *l.borrow_mut() = Some(Vec::new()));
        if registered {
            REGISTERED_DEPTH.with(|d| d.set(d.get() + 1));
        } else {
            STAGE_ONLY.with(|s| s.set(true));
        }
        Ok(Self { registered })
    }
    fn take(&self) -> Vec<H2dRecord> {
        H2D_LAYOUT.with(|l| l.borrow_mut().take()).unwrap_or_default()
    }
}

impl Drop for LayoutScope {
    fn drop(&mut self) {
        H2D_LAYOUT.with(|l| *l.borrow_mut() = None);
        if self.registered {
            REGISTERED_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        } else {
            STAGE_ONLY.with(|s| s.set(false));
        }
    }
}

/// Run `body` with every [`h2d_async`] reduced to its host staging copy, and return the
/// layout it would have queued (verify-graph replay: the host restages a captured step's
/// metadata before the graph launch). Refused inside a capture window.
pub fn stage_only<T>(body: impl FnOnce() -> T) -> Result<(T, Vec<H2dRecord>)> {
    if CaptureGuard::active() {
        return Err(Error("stage-only pass inside a capture window"));
    }
    let scope = LayoutScope::open(false)?;
    let value = body();
    Ok((value, scope.take()))
}

/// RAII marker for "this thread is inside a graph capture window".
///
/// The flag exists because several primitives are *illegal* while a stream is
/// being captured, and the runtime's reaction ranges from a clean error to an
/// invalidated capture. Primitives query [`CaptureGuard::active`] and refuse
/// early, with a message that names the legal alternative (I-G3). This is an
/// enhancement over the reference, which has no guard at all for `cudaMalloc` and
/// silently skips synchronisation elsewhere.
pub struct CaptureGuard(());

impl CaptureGuard {
    /// True while the calling thread is inside a capture window.
    pub fn active() -> bool {
        CAPTURE_DEPTH.with(|d| d.get()) > 0
    }

    /// True while the calling thread is inside a registered capture
    /// ([`Stream::with_registered_capture`]): the verify-step graph.
    pub fn registered() -> bool {
        REGISTERED_DEPTH.with(|d| d.get()) > 0
    }

    /// True when the caller must refuse device work: inside a capture window that is
    /// not a registered capture, or on a stream that some unregistered capture owns.
    pub fn refuses(stream: &Stream) -> Result<bool> {
        if Self::registered() {
            return Ok(false);
        }
        Ok(Self::active() || stream.is_capturing()?)
    }

    /// Raise the guard for as long as the returned value lives (crate-internal:
    /// capture windows are opened by [`Graph`], not by callers).
    pub(crate) fn enter() -> Self {
        CAPTURE_DEPTH.with(|d| d.set(d.get() + 1));
        CaptureGuard(())
    }
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        CAPTURE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// An owned device-visible allocation: VRAM (`cudaMalloc`) or mapped pinned host
/// memory (`cudaHostAlloc`, device-visible over PCIe). Byte-oriented: callers own
/// the element layout (I-B5).
#[path = "return_frame.rs"]
mod return_frame;
pub use return_frame::{ReturnFrameMetrics, ReturnFramePool};

pub struct DeviceBuf {
    ptr: *mut c_void,
    /// Non-null iff this is a pinned host allocation (I-B2).
    host: *mut c_void,
    bytes: usize,
    /// Device the buffer lives on; `-1` for pinned host memory (I-B2).
    dev: i32,
    /// Owning allocation vs non-owning view over foreign memory (I-B3).
    owned: bool,
    /// Length of the host mapping when `host` is a mapping pinned with
    /// `cudaHostRegister` ([`DeviceBuf::alloc_host_registered`]); 0 otherwise.
    mapped: usize,
    return_lease: Option<return_frame::Lease>,
    retained_parent: Option<std::sync::Arc<dyn std::any::Any+Send+Sync+std::panic::RefUnwindSafe>>,
}

// Send but NOT Sync (I-B4): a buffer may move between threads, but concurrent
// shared access to the raw pointers is not defended here.
unsafe impl Send for DeviceBuf {}

impl DeviceBuf {
    /// VRAM on the current device.
    pub fn alloc(bytes: usize) -> Result<Self> {
        // I-G3: an allocation is illegal inside a capture window - the runtime
        // refuses it, and a capture that has already been invalidated produces a
        // graph that looks fine until it is replayed. Fail here instead, where the
        // message can name the caller's mistake.
        if CaptureGuard::active() {
            return Err(Error(
                "cudaMalloc is illegal during graph capture (I-G3): allocate outside the window",
            ));
        }
        let mut ptr = std::ptr::null_mut();
        check_rt(
            unsafe { observation::measure_call(observation::Operation::Malloc, (bytes.max(1)) as u64, || cudaMalloc(&mut ptr, bytes.max(1))) },
            "cudaMalloc",
        )?;
        Ok(DeviceBuf {
            ptr,
            host: std::ptr::null_mut(),
            bytes,
            dev: current_device(),
            owned: true,
            mapped: 0,
            return_lease: None,
            retained_parent: None,
        })
    }

    /// Mapped pinned host memory; `ptr()` is device-visible. With UVA (64-bit
    /// Linux) the pointer is valid on every device. Portable matters on multi-GPU:
    /// without it the allocation is registered only in the allocating context, so
    /// another device reading the same host buffer is undefined.
    pub fn alloc_pinned(bytes: usize) -> Result<Self> {
        let mut host = std::ptr::null_mut();
        check_rt(
            unsafe {
                observation::measure_call(observation::Operation::HostAlloc, (bytes.max(1)) as u64, || cudaHostAlloc(
                    &mut host,
                    bytes.max(1),
                    HOST_ALLOC_PORTABLE | HOST_ALLOC_MAPPED,
                ))
            },
            "cudaHostAlloc",
        )?;
        let mut dev_ptr = std::ptr::null_mut();
        check_rt(
            unsafe { cudaHostGetDevicePointer(&mut dev_ptr, host, 0) },
            "cudaHostGetDevicePointer",
        )?;
        Ok(DeviceBuf {
            ptr: dev_ptr,
            host,
            bytes,
            dev: -1,
            owned: true,
            mapped: 0,
            return_lease: None,
            retained_parent: None,
        })
    }

    /// Mapped pinned host memory for a large pool, allocated the way SGLang allocates
    /// its host KV pool: a shared anonymous mapping whose pages are all faulted in
    /// first, then pinned with `cudaHostRegister` (default flags: mapped and portable
    /// under UVA, like [`Self::alloc_pinned`]). With a few hundred GiB per GPU and
    /// every GPU pinning at once, this pins several times faster than `cudaHostAlloc`,
    /// which faults and pins the pages itself. The pages start zeroed. Drop
    /// unregisters the range and unmaps it.
    pub fn alloc_host_registered(bytes: usize) -> Result<Self> {
        Self::alloc_host_registered_with(bytes, host_pages::MADV_POPULATE_WRITE)
    }

    /// [`Self::alloc_host_registered`] with the `madvise` advice that fills the pages
    /// as a parameter, so a test can take the fallback for kernels that lack it.
    fn alloc_host_registered_with(bytes: usize, populate: i32) -> Result<Self> {
        if CaptureGuard::active() {
            return Err(Error(
                "cudaHostRegister is illegal during graph capture (I-G3): allocate outside the window",
            ));
        }
        let len = host_pages::mapped_len(bytes)
            .ok_or(Error("host mapping: the size overflows when rounded up to whole pages"))?;
        let host = host_pages::map_filled(len, populate)
            .map_err(|e| crate::error::leak(format!("host mapping of {len} bytes: {e}")))?;
        if let Err(e) = check_rt(
            unsafe { cudaHostRegister(host, len, HOST_REGISTER_DEFAULT) },
            "cudaHostRegister",
        ) {
            host_pages::unmap(host, len);
            return Err(e);
        }
        let mut dev_ptr = std::ptr::null_mut();
        if let Err(e) = check_rt(
            unsafe { cudaHostGetDevicePointer(&mut dev_ptr, host, 0) },
            "cudaHostGetDevicePointer",
        ) {
            unsafe { cudaHostUnregister(host) };
            host_pages::unmap(host, len);
            return Err(e);
        }
        Ok(DeviceBuf {
            ptr: dev_ptr,
            host,
            bytes,
            dev: -1,
            owned: true,
            mapped: len,
            return_lease: None,
            retained_parent: None,
        })
    }

    /// A view retaining an actual external allocation owner and its reuse lease.
    ///
    /// # Safety
    /// The supplied owner must keep this exact device span alive until this view
    /// drops, and must prevent reuse until all actual GPU readers have completed
    /// or have a real queued stream dependency. The caller binds the device/context.
    pub unsafe fn from_retained_owner<T:std::any::Any+Send+Sync+std::panic::RefUnwindSafe>(
        ptr:*mut c_void,bytes:usize,device:i32,owner:std::sync::Arc<T>,
    )->Self {
        Self{ptr,host:std::ptr::null_mut(),bytes,dev:device,owned:false,mapped:0,
            return_lease:None,retained_parent:Some(owner)}
    }

    /// Non-owning view over foreign device memory on the current device. Drop does
    /// not free `ptr`: the owner (for example a peer's symmetric allocation)
    /// manages it (I-B3). Used to read straight out of another allocation without
    /// a D2D copy.
    pub fn from_dev_ptr(ptr: *mut c_void, bytes: usize) -> Self {
        DeviceBuf {
            ptr,
            host: std::ptr::null_mut(),
            bytes,
            dev: current_device(),
            owned: false,
            mapped: 0,
            return_lease: None,
            retained_parent: None,
        }
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Device this buffer lives on: the device current at allocation time, or for
    /// a `from_dev_ptr` view the device current when the view was created.
    pub fn device(&self) -> i32 {
        self.dev
    }

    /// True for direct VRAM or a lease retaining its real allocation owner; never a foreign view.
    /// Device payload loans use this tag before transferring storage lifetime.
    pub fn owns_device_storage(&self) -> bool {
        (self.owned || self.return_lease.is_some() || self.retained_parent.is_some()) && self.host.is_null() && self.dev >= 0 && !self.ptr.is_null()
    }

    pub fn is_pinned(&self) -> bool {
        !self.host.is_null()
    }

    pub fn ptr(&self) -> *const c_void {
        self.ptr
    }

    pub fn ptr_mut(&mut self) -> *mut c_void {
        self.ptr
    }

    /// Device pointer at a byte offset (slab arenas).
    pub fn ptr_at(&self, off: usize) -> *const c_void {
        debug_assert!(off <= self.bytes, "device pointer offset out of range");
        unsafe { (self.ptr as *const u8).add(off) as *const c_void }
    }

    /// Mutable device pointer at a byte offset (slab arenas).
    pub fn ptr_mut_at(&mut self, off: usize) -> *mut c_void {
        debug_assert!(off <= self.bytes, "device pointer offset out of range");
        unsafe { (self.ptr as *mut u8).add(off) as *mut c_void }
    }

    /// Copy host bytes into the buffer at a byte offset and wait for completion,
    /// so the caller may release the source afterwards.
    ///
    /// Refused inside a capture window (I-G3): the copy itself would be legal and
    /// would become a graph node, but *waiting for it* is not, so the function
    /// could not honour its "the source is free after return" contract. Callers
    /// staging data into a graph use `h2d_async` with an explicit stream instead.
    pub fn write(&mut self, off: usize, data: &[u8]) -> Result {
        // I-B1: the offset contract is checked before any CUDA call, so an
        // out-of-range request fails loudly instead of corrupting memory.
        assert!(off + data.len() <= self.bytes, "device write out of range");
        if CaptureGuard::active() {
            return Err(Error(
                "device write is illegal during graph capture (I-G3): use h2d_async on an explicit stream",
            ));
        }
        if !self.host.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    (self.host as *mut u8).add(off),
                    data.len(),
                )
            };
            return Ok(());
        }
        check_rt(
            unsafe {
                observation::measure_copy_call(observation::Operation::MemcpyAsync, (data.len()) as u64, H2D, || cudaMemcpyAsync(
                    (self.ptr as *mut u8).add(off) as *mut c_void,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    H2D,
                    per_thread_stream(),
                ))
            },
            "cudaMemcpyAsync h2d",
        )?;
        sync_per_thread()
    }

    /// Copy buffer bytes back into host memory and wait for completion. Refused
    /// inside a capture window for the same reason as [`DeviceBuf::write`]; the
    /// capture-time alternative is `d2h_async` plus an event (I-G3, I-P2).
    pub fn read(&self, off: usize, out: &mut [u8]) -> Result {
        assert!(off + out.len() <= self.bytes, "device read out of range");
        if CaptureGuard::active() {
            return Err(Error(
                "device read is illegal during graph capture (I-G3): use d2h_async on an explicit stream",
            ));
        }
        if small_copy(out.len()) {
            let stage = pinned_alloc(out.len());
            if !stage.is_null() {
                let copied = check_rt(
                    unsafe {
                        observation::measure_copy_call(observation::Operation::MemcpyAsync, (out.len()) as u64, D2H, || pinned_copy(
                            stage as *mut c_void,
                            (self.ptr as *const u8).add(off) as *const c_void,
                            out.len(),
                            D2H,
                            per_thread_stream(),
                        ))
                    },
                    "small copy d2h",
                )
                .and_then(|()| sync_per_thread());
                // A block whose copy may still run is not given back.
                copied?;
                unsafe { std::ptr::copy_nonoverlapping(stage, out.as_mut_ptr(), out.len()) };
                pinned_free(stage, out.len());
                return Ok(());
            }
        }
        check_rt(
            unsafe {
                observation::measure_copy_call(observation::Operation::MemcpyAsync, (out.len()) as u64, D2H, || cudaMemcpyAsync(
                    out.as_mut_ptr() as *mut c_void,
                    (self.ptr as *const u8).add(off) as *const c_void,
                    out.len(),
                    D2H,
                    per_thread_stream(),
                ))
            },
            "cudaMemcpyAsync d2h",
        )?;
        sync_per_thread()
    }

    pub fn read_f32(&self, n: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; n];
        self.read(0, as_bytes_mut(&mut v))?;
        Ok(v)
    }

    /// Read `n` f32 values starting at element offset `off`.
    pub fn read_f32_at(&self, off: usize, n: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; n];
        self.read(off * 4, as_bytes_mut(&mut v))?;
        Ok(v)
    }

    /// Host-side view of the first `n` f32 values of a pinned allocation: no copy,
    /// no allocation, valid while the buffer lives. `None` for plain VRAM buffers
    /// (`host` is null) and for out-of-range requests.
    pub fn host_f32(&self, n: usize) -> Option<&[f32]> {
        if self.host.is_null() || n * 4 > self.bytes {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(self.host as *const f32, n) })
    }

    /// Host-side view of the whole buffer as bytes, or `None` for a plain VRAM
    /// buffer. This is the byte-granular twin of [`DeviceBuf::host_f32`]: the host
    /// oracle reads BF16 / FP8 weights out of a pinned arena without a device round
    /// trip, so a host twin sees exactly the arena bytes the device leg sees.
    pub fn host_bytes(&self) -> Option<&[u8]> {
        if self.host.is_null() {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(self.host as *const u8, self.bytes) })
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.owned {
            // I-B3: a view over foreign memory must not free the owner's memory.
            return;
        }
        if self.host.is_null() {
            // Free with the owning device current, then restore the caller's.
            let cur = current_device();
            if self.dev >= 0 && self.dev != cur {
                unsafe {
                    observation::measure_call(observation::Operation::SetDevice, (0) as u64, || cudaSetDevice(self.dev));
                }
            }
            unsafe {
                observation::measure_call(observation::Operation::Free, (self.bytes.max(1)) as u64, || cudaFree(self.ptr));
            }
            if self.dev >= 0 && self.dev != cur {
                unsafe {
                    observation::measure_call(observation::Operation::SetDevice, (0) as u64, || cudaSetDevice(cur));
                }
            }
        } else if self.mapped > 0 {
            unsafe { cudaHostUnregister(self.host) };
            host_pages::unmap(self.host, self.mapped);
        } else {
            unsafe {
                observation::measure_call(observation::Operation::FreeHost, (self.bytes.max(1)) as u64, || cudaFreeHost(self.host));
            }
        }
    }
}

/// Shared anonymous host mappings for [`DeviceBuf::alloc_host_registered`] (Linux).
mod host_pages {
    use std::ffi::c_void;

    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_SHARED: i32 = 0x01;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MAP_POPULATE: i32 = 0x8000;
    const SC_PAGESIZE: i32 = 30;
    const EINVAL: i32 = 22;
    /// `MADV_POPULATE_WRITE` (Linux 5.14): faults every page in, writable, and
    /// reports a failure such as `ENOMEM` instead of leaving pages unpopulated.
    pub(super) const MADV_POPULATE_WRITE: i32 = 23;

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64)
            -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        fn sysconf(name: i32) -> i64;
    }

    /// `bytes` rounded up to whole pages, at least one; `None` on overflow.
    pub(super) fn mapped_len(bytes: usize) -> Option<usize> {
        let page = unsafe { sysconf(SC_PAGESIZE) };
        let page = if page > 0 { page as usize } else { 4096 };
        bytes.max(1).checked_next_multiple_of(page)
    }

    fn map(len: usize, extra_flags: i32) -> std::io::Result<*mut c_void> {
        let p = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_ANONYMOUS | extra_flags,
                -1,
                0,
            )
        };
        if p as isize == -1 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(p)
        }
    }

    /// A shared anonymous mapping of `len` bytes with every page already faulted in
    /// and writable, so `cudaHostRegister` pins real pages. The pages are filled by
    /// `madvise(populate)`; a kernel that does not know the advice (`EINVAL`) gets
    /// the mapping again with `MAP_POPULATE`. Asking for both would walk the mapping
    /// twice, and only the advice reports a failure to fill it.
    pub(super) fn map_filled(len: usize, populate: i32) -> std::io::Result<*mut c_void> {
        let p = map(len, 0)?;
        if unsafe { madvise(p, len, populate) } == 0 {
            return Ok(p);
        }
        let e = std::io::Error::last_os_error();
        unmap(p, len);
        if e.raw_os_error() != Some(EINVAL) {
            return Err(e);
        }
        map(len, MAP_POPULATE)
    }

    pub(super) fn unmap(p: *mut c_void, len: usize) {
        unsafe { munmap(p, len) };
    }
}

/// A CUDA stream. Owned unless built by [`Stream::from_raw`], in which case drop
/// must not destroy a handle the caller owns (I-S4).
pub struct Stream {
    raw: *mut c_void,
    owned: bool,
}

unsafe impl Send for Stream {}

impl Stream {
    /// Non-owning current-device PTDS for explicit admission queries.
    pub fn per_thread() -> Self { Self::from_raw(per_thread_stream()) }

    /// A non-blocking stream: no implicit synchronisation with the legacy default
    /// stream, so ordering is always explicit.
    ///
    /// Creating the first stream is also what completes context bring-up, so this is
    /// the named drain point for the thread's sticky last error (see
    /// `error::clear_latched`): from here on, a nonzero last error belongs to the
    /// leg's own calls instead of to whatever context creation left latched.
    pub fn new_nonblocking() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_rt(
            unsafe { observation::measure_call(observation::Operation::StreamCreate, (0) as u64, || cudaStreamCreateWithFlags(&mut raw, STREAM_NON_BLOCKING)) },
            "cudaStreamCreateWithFlags",
        )?;
        if let Err(e) = crate::error::clear_latched("cudaStreamCreateWithFlags") {
            unsafe { observation::measure_call(observation::Operation::StreamDestroy, (0) as u64, || cudaStreamDestroy(raw)) };
            return Err(e);
        }
        Ok(Stream { raw, owned: true })
    }

    /// Non-owning view over an existing handle (for example the per-thread default
    /// stream). Drop does not destroy it (I-S4).
    pub fn from_raw(raw: *mut c_void) -> Self {
        Stream { raw, owned: false }
    }

    pub fn as_raw(&self) -> *mut c_void {
        self.raw
    }

    /// Non-blocking `cudaStreamQuery`: `Ok(true)` when every operation enqueued on this
    /// stream so far has completed, `Ok(false)` while work is still running, and an error
    /// for a sticky failure of earlier asynchronous work.
    pub fn query_complete(&self) -> Result<bool> {
        let rc = unsafe { cudaStreamQuery(self.raw) };
        if rc == 0 {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            Err(Error(match rc {
                CUDA_ERROR_ILLEGAL_ADDRESS => "cudaStreamQuery (cudaError 700: illegal address)",
                _ => "cudaStreamQuery failed with an unexpected code",
            }))
        }
    }

    /// Query the actual runtime state before eager-only work, including external capture.
    /// Invalidated capture is still capturing until its owner calls EndCapture.
    pub fn is_capturing(&self) -> Result<bool> {
        #[cfg(glm53_no_cuda)]
        { Err(Error("device-stream: actual capture query requires CUDA; stub must not claim None")) }
        #[cfg(not(glm53_no_cuda))]
        {
            let mut status = 0i32;
            check_rt(unsafe { cudaStreamIsCapturing(self.raw, &mut status) }, "cudaStreamIsCapturing")?;
            Ok(status != 0)
        }
    }

    /// Scope the Rust allocation and synchronization guards to an external capture callback.
    pub fn with_external_capture_guard<T>(&self, body: impl FnOnce() -> T) -> Result<T> {
        if CaptureGuard::active() || !self.is_capturing()? {
            return Err(Error("external capture guard requires an active, externally owned capture"));
        }
        let _guard = CaptureGuard::enter();
        Ok(body())
    }

    /// [`Self::with_external_capture_guard`] for a registered (verify-graph) capture: the owners
    /// that refuse other captures accept this one, and every [`h2d_async`] in `body` is
    /// recorded. Returns the body's value and the H2D layout it queued.
    pub fn with_registered_capture<T>(&self, body: impl FnOnce() -> T) -> Result<(T, Vec<H2dRecord>)> {
        if CaptureGuard::active() || !self.is_capturing()? {
            return Err(Error("registered capture requires an active, externally owned capture"));
        }
        let _guard = CaptureGuard::enter();
        let scope = LayoutScope::open(true)?;
        let value = body();
        Ok((value, scope.take()))
    }

    /// Make this stream wait for an event's recorded work (I-S1: the event may
    /// have been recorded on another device).
    pub fn wait(&self, ev: &Event) -> Result {
        check_rt(
            unsafe { observation::measure_call(observation::Operation::StreamWaitEvent, (0) as u64, || cudaStreamWaitEvent(self.raw, ev.raw, 0)) },
            "cudaStreamWaitEvent",
        )
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.owned {
            unsafe {
                observation::measure_call(observation::Operation::StreamDestroy, (0) as u64, || cudaStreamDestroy(self.raw));
            }
        }
    }
}

/// Whether an event carries timestamps. The sibling crate encodes this in the
/// *type* (two event types); this crate keeps one type, as the interface contract lists a
/// single `Event` with two constructors, and enforces I-S3 by returning an error
/// from `elapsed_ms` instead. Registered as deviation D-W1-EVT-1.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EventKind {
    /// `cudaEventDisableTiming`: usable for ordering only.
    Ordering,
    /// Timing enabled: `elapsed_ms` is legal.
    Timing,
}

/// A CUDA event: ordering across streams/devices, or elapsed GPU time.
pub struct Event {
    raw: *mut c_void,
    kind: EventKind,
}

unsafe impl Send for Event {}

impl Event {
    /// Borrow the actual event handle while its real owner remains alive.
    ///
    /// # Safety
    /// Retain this event and every storage parent until all external users retire.
    /// Do not destroy the handle, and record it only on its owner device/stream.
    pub unsafe fn as_raw_borrowed(&self) -> *mut c_void { self.raw }

    /// An ordering-only event (no timestamps). This is the cross-device ordering
    /// primitive; recording on another device is not allowed later (I-S1).
    pub fn new_disable_timing() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_rt(
            unsafe { observation::measure_call(observation::Operation::EventCreate, (0) as u64, || cudaEventCreateWithFlags(&mut raw, EVENT_DISABLE_TIMING)) },
            "cudaEventCreateWithFlags(disable timing)",
        )?;
        Ok(Event {
            raw,
            kind: EventKind::Ordering,
        })
    }

    /// A timing-enabled event. Record two of these on one stream and ask for the
    /// elapsed GPU time between them.
    pub fn new_timing() -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check_rt(
            unsafe { observation::measure_call(observation::Operation::EventCreate, (0) as u64, || cudaEventCreateWithFlags(&mut raw, 0)) },
            "cudaEventCreateWithFlags(timing)",
        )?;
        Ok(Event {
            raw,
            kind: EventKind::Timing,
        })
    }

    /// Mark a point in a stream's work. The event must belong to the device that
    /// is current here (I-S1).
    pub fn record(&self, s: &Stream) -> Result {
        check_rt(
            unsafe { observation::measure_call(observation::Operation::EventRecord, (0) as u64, || cudaEventRecord(self.raw, s.as_raw())) },
            "cudaEventRecord",
        )
    }

    /// Make a stream wait for this event (legal across devices, I-S1).
    pub fn wait_on(&self, s: &Stream) -> Result {
        check_rt(
            unsafe { observation::measure_call(observation::Operation::StreamWaitEvent, (0) as u64, || cudaStreamWaitEvent(s.as_raw(), self.raw, 0)) },
            "cudaStreamWaitEvent",
        )
    }

    /// Non-blocking: `Ok(false)` means the recorded work has not finished yet.
    pub fn query(&self) -> Result<bool> {
        let rc = self.query_raw();
        if rc == 0 {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            Err(Error(match rc {
                CUDA_ERROR_ILLEGAL_ADDRESS => "cudaEventQuery (cudaError 700: illegal address)",
                _ => "cudaEventQuery failed with an unexpected code",
            }))
        }
    }

    /// Raw `cudaEventQuery` code (I-S2): `0` complete, `600` not ready, `700`
    /// illegal address, other values being sticky errors from earlier work. Kept
    /// as a raw code on purpose - turning it into a bool loses the ability to place
    /// a failure inside a long sequence of segments, which is the whole point of
    /// polling instead of draining.
    pub fn query_raw(&self) -> i32 {
        unsafe { cudaEventQuery(self.raw) }
    }

    /// Block the host until the recorded work completes.
    pub fn sync(&self) -> Result {
        check_rt(
            unsafe { observation::measure_call(observation::Operation::EventSync, (0) as u64, || cudaEventSynchronize(self.raw)) },
            "cudaEventSynchronize",
        )
    }

    /// GPU time between an earlier and this event, in milliseconds (timing events
    /// only, I-S3).
    pub fn elapsed_ms(&self, start: &Event) -> Result<f32> {
        if self.kind != EventKind::Timing || start.kind != EventKind::Timing {
            return Err(Error(
                "elapsed_ms requires timing-enabled events (I-S3): construct with new_timing()",
            ));
        }
        let mut ms: f32 = 0.0;
        check_rt(
            unsafe { cudaEventElapsedTime(&mut ms, start.raw, self.raw) },
            "cudaEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe {
            observation::measure_call(observation::Operation::EventDestroy, (0) as u64, || cudaEventDestroy(self.raw));
        }
    }
}

/// An instantiated CUDA graph: a recorded chain of launches replayed with one API
/// call. It owns the executable **and nothing else** (I-G4) - not the buffers the
/// chain touches, whose addresses are baked in at capture time and must therefore
/// outlive every [`Graph::launch`].
pub struct Graph {
    exec: *mut c_void,
    /// Device current at capture time. Capture and replay must agree (I-G1); the
    /// check is an addition over the reference, which only documents the rule.
    dev: i32,
    topology:Option<[usize;3]>,
}

unsafe impl Send for Graph {}

impl Graph {
    /// Record everything the closure enqueues on `stream` into a graph (nothing
    /// *executes* during capture), then instantiate it.
    ///
    /// `ThreadLocal` capture mode is deliberate (I-G1): another thread's device
    /// work must not invalidate this capture, because the MoE host prefetch thread
    /// works concurrently. Measured on B200: the `Global` alternative is
    /// invalidated (`cudaErrorStreamCaptureInvalidated`) as soon as a competing
    /// thread does device work, which is precisely the prefetch thread's job.
    ///
    /// Every successful BeginCapture is paired with EndCapture, including Err
    /// and panic. A panic is propagated with its original payload after capture
    /// cleanup; external buffer owners must remain alive until this call returns.
    pub fn capture_on<F: FnOnce() -> Result>(stream: &Stream, f: F) -> Result<Graph> {
        Self::capture_on_impl(stream,f,false,false).map(|(graph,_)|graph)
    }

    /// Capture and verify a complete native kernel/memset chain before instantiation.
    /// Counts are observed from this actual wrapper, not imported from a prototype.
    pub fn capture_on_traced<F:FnOnce()->Result>(stream:&Stream,f:F)->Result<Graph> {
        if stub_mode(){return Err(Error("graph topology requires actual CUDA; the body was not entered"));}
        Self::capture_on_impl(stream,f,true,false).map(|(graph,_)|graph)
    }

    fn capture_on_impl<F:FnOnce()->Result>(stream:&Stream,f:F,traced:bool,retain_source:bool)->Result<(Graph,*mut c_void)> {
        check_rt(
            unsafe { cudaStreamBeginCapture(stream.as_raw(), CAPTURE_THREAD_LOCAL) },
            "cudaStreamBeginCapture",
        )?;
        // The external caller retains every referenced allocation. Catch only
        // to close the CUDA capture, then preserve the original panic payload.
        let body = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = CaptureGuard::enter();
            f()
        }));
        let mut raw_graph = std::ptr::null_mut();
        let end = check_rt(
            unsafe { cudaStreamEndCapture(stream.as_raw(), &mut raw_graph) },
            "cudaStreamEndCapture",
        );
        if end.is_err() && !raw_graph.is_null() {
            eprintln!("graph capture: failed EndCapture returned an unknown graph; aborting with external owners live");
            std::process::abort();
        }
        let destroy = || {
            if !raw_graph.is_null() && unsafe { cudaGraphDestroy(raw_graph) } != 0 {
                eprintln!("graph capture: temporary graph retirement failed; aborting with external owners live");
                std::process::abort();
            }
        };
        match body {
            Err(payload) => {
                destroy();
                if let Err(error) = &end { eprintln!("graph capture: secondary EndCapture error during panic cleanup: {error}"); }
                std::panic::resume_unwind(payload);
            }
            Ok(Err(error)) => {
                destroy();
                if let Err(secondary) = &end { eprintln!("graph capture: secondary EndCapture error after body failure: {secondary}"); }
                return Err(error);
            }
            Ok(Ok(())) => (),
        }
        end?;
        if raw_graph.is_null() {
            return Err(Error("successful EndCapture returned a null graph"));
        }
        let topology=if traced {
            match inspect_native_graph_chain(raw_graph) {
                Ok(value)=>Some(value),Err(error)=>{destroy();return Err(error);}
            }
        }else{None};
        let mut exec = std::ptr::null_mut();
        let instantiate = check_rt(
            unsafe { cudaGraphInstantiateWithFlags(&mut exec, raw_graph, 0) },
            "cudaGraphInstantiateWithFlags",
        );
        if !retain_source || instantiate.is_err() || exec.is_null() { destroy(); }
        if instantiate.is_err() && !exec.is_null() {
            eprintln!("graph capture: failed instantiate returned an unknown executable; aborting with external owners live");
            std::process::abort();
        }
        instantiate?;
        if exec.is_null() {
            return Err(Error("successful graph instantiate returned a null executable"));
        }
        Ok((Graph {exec, dev: current_device(),topology},if retain_source {raw_graph}else{std::ptr::null_mut()}))
    }

    /// Convenience: capture on the calling thread's per-thread default stream,
    /// which is where `<<<>>>` launches land (`build.rs --default-stream=per-thread`).
    pub fn capture<F: FnOnce() -> Result>(f: F) -> Result<Graph> {
        let stream = Stream::from_raw(per_thread_stream());
        Self::capture_on(&stream, f)
    }

    /// Replay the recorded chain on `stream`. Every buffer the chain references
    /// must still be alive and at the same address (I-G4).
    /// Actual CUDA node, kernel and memset counts for an explicitly traced capture.
    pub fn captured_topology(&self)->Option<[usize;3]> {self.topology}

    pub fn launch(&self, stream: &Stream) -> Result {
        if self.exec.is_null() { return Err(Error("source-only graph has no standalone executable")); }
        let now = current_device();
        if now != self.dev {
            return Err(Error(
                "graph launch on a different device than its capture (I-G1)",
            ));
        }
        check_rt(
            unsafe { cudaGraphLaunch(self.exec, stream.as_raw()) },
            "cudaGraphLaunch",
        )
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        if self.exec.is_null() { return; }
        let selected = unsafe { observation::measure_call(observation::Operation::SetDevice, (0) as u64, || cudaSetDevice(self.dev)) };
        if selected != 0 {
            eprintln!("graph retirement: cudaSetDevice returned {selected}; aborting before external owners release");
            std::process::abort();
        }
        let retired = unsafe { cudaGraphExecDestroy(self.exec) };
        if retired != 0 {
            eprintln!("graph retirement: cudaGraphExecDestroy returned {retired}; aborting before external owners release");
            std::process::abort();
        }
        self.exec = std::ptr::null_mut();
    }
}

/// A source graph retained with its real stream for same-context child updates.
/// Capturing does not execute work. External allocation/module owners must still
/// outlive this object and the final completion of every parent that clones it.
pub struct RetainedGraph {
    graph: Option<Graph>,
    source: *mut c_void,
    stream: std::rc::Rc<Stream>,
    context: usize,
    thread: std::thread::ThreadId,
}

impl RetainedGraph {
    /// Capture the actual native chain while retaining its original source.
    ///
    /// # Safety
    /// Every allocation, bank, context and module referenced by `work` must stay
    /// alive until all parent launches have actually completed. The caller must
    /// drain the real stream before dropping any external owner, including on
    /// failure or panic. This type owns the stream, source and executable only.
    pub unsafe fn capture_on_traced<F: FnOnce() -> Result>(
        stream: std::rc::Rc<Stream>,
        work: F,
    ) -> Result<Self> {
        unsafe { Self::capture_impl(stream, work, true) }
    }

    /// Retain a native source containing the pre/post copy and kernel sequence.
    ///
    /// # Safety
    /// The complete allocation/module lifetime and final-completion requirements
    /// of `capture_on_traced` apply. Native parent admission validates the source.
    pub unsafe fn capture_on<F: FnOnce() -> Result>(stream: std::rc::Rc<Stream>, work: F) -> Result<Self> {
        unsafe { Self::capture_impl(stream, work, false) }
    }

    unsafe fn capture_impl<F: FnOnce() -> Result>(stream: std::rc::Rc<Stream>, work: F, traced: bool) -> Result<Self> {
        if stub_mode() {
            return Err(Error("retained source capture requires actual CUDA before entering the body"));
        }
        if CaptureGuard::active() || stream.is_capturing()? || !modules_loaded_eagerly()? {
            return Err(Error("retained source capture requires a cold eager-loaded owner stream"));
        }
        let context = driver_context_identity()?;
        let (graph, source) = Graph::capture_on_impl(&stream, work, traced, true)?;
        if source.is_null() {
            eprintln!("retained source capture lost its native source; aborting with external owners live");
            std::process::abort();
        }
        Ok(Self { graph: Some(graph), source, stream, context, thread: std::thread::current().id() })
    }

    fn admit_owner(&self) -> Result {
        if self.thread != std::thread::current().id()
            || self.graph.as_ref().is_none_or(|graph| graph.dev != current_device())
            || driver_context_identity()? != self.context
        {
            return Err(Error("retained source accessed by a foreign physical owner"));
        }
        Ok(())
    }

    /// The reference keeps this source owner and its actual stream borrowed.
    pub fn source(&self) -> Result<RetainedSource<'_>> {
        self.admit_owner()?;
        Ok(RetainedSource { owner: self })
    }

    pub fn launch(&self) -> Result {
        self.admit_owner()?;
        self.graph.as_ref().ok_or(Error("retained executable retired"))?.launch(&self.stream)
    }

    pub fn captured_topology(&self) -> Option<[usize; 3]> {
        self.graph.as_ref().and_then(Graph::captured_topology)
    }
}

/// A borrowed source handle is deliberately affine to the actual capture actor.
pub struct RetainedSource<'a> { owner: &'a RetainedGraph }
impl RetainedSource<'_> {
    /// Native APIs borrow this handle; they never acquire allocation ownership.
    ///
    /// # Safety
    /// A parent must retain the full original resource owner, not this integer,
    /// through its final launch completion and destruction. Native graph objects
    /// must never be mutated concurrently. Only the actual owner may use it.
    pub unsafe fn as_raw(&self) -> *mut c_void { self.owner.source }
    pub fn device(&self) -> i32 { self.owner.graph.as_ref().expect("borrowed retained graph").dev }
    pub fn context(&self) -> usize { self.owner.context }
    pub fn stream(&self) -> &Stream { &self.owner.stream }
}

impl Drop for RetainedGraph {
    fn drop(&mut self) {
        if self.admit_owner().is_err()
            || check_rt(unsafe { cudaStreamSynchronize(self.stream.as_raw()) }, "retained source final stream completion").is_err()
        {
            eprintln!("retained source retirement cannot prove actual completion; aborting with external owners live");
            std::process::abort();
        }
        drop(self.graph.take());
        if unsafe { cudaGraphDestroy(self.source) } != 0 {
            eprintln!("retained source retirement failed; aborting with external owners live");
            std::process::abort();
        }
        self.source = std::ptr::null_mut();
    }
}

#[cfg(all(test, glm53_no_cuda))]
mod retained_graph_stub_tests {
    use super::*;
    #[test]
    fn real_source_admission_refuses_before_capture_body_and_keeps_stream_owner() {
        let stream = std::rc::Rc::new(Stream::new_nonblocking().unwrap());
        let called = std::cell::Cell::new(false);
        let result = unsafe { RetainedGraph::capture_on_traced(std::rc::Rc::clone(&stream), || { called.set(true); Ok(()) }) };
        assert!(result.is_err());
        assert!(!called.get());
        assert_eq!(std::rc::Rc::strong_count(&stream), 1);
        let result = unsafe { RetainedGraph::capture_on(std::rc::Rc::clone(&stream), || { called.set(true); Ok(()) }) };
        assert!(result.is_err());
        assert!(!called.get());
        assert_eq!(std::rc::Rc::strong_count(&stream), 1);
    }
    #[test]
    fn actual_source_and_borrow_are_neither_send_nor_sync() {
        trait AmbiguousIfSend<A> { fn marker() {} }
        impl<T: ?Sized> AmbiguousIfSend<()> for T {}
        impl<T: ?Sized + Send> AmbiguousIfSend<u8> for T {}
        let _ = <RetainedGraph as AmbiguousIfSend<_>>::marker;
        let _ = <RetainedSource<'static> as AmbiguousIfSend<_>>::marker;
        trait AmbiguousIfSync<A> { fn marker() {} }
        impl<T: ?Sized> AmbiguousIfSync<()> for T {}
        impl<T: ?Sized + Sync> AmbiguousIfSync<u8> for T {}
        let _ = <RetainedGraph as AmbiguousIfSync<_>>::marker;
        let _ = <RetainedSource<'static> as AmbiguousIfSync<_>>::marker;
    }
}

/// `cudaErrorNotReady`: the queried work is still running (not a failure).
const CUDA_ERROR_NOT_READY: i32 = 600;
/// `cudaErrorIllegalAddress`: the context is already poisoned; every later call in
/// it will fail too.
const CUDA_ERROR_ILLEGAL_ADDRESS: i32 = 700;

/// Wait for every copy queued on the per-thread default stream. A no-op during a
/// capture window: synchronising a captured stream is illegal, and the caller
/// (a primitive that refuses capture-time work anyway) must not block here.
fn sync_per_thread() -> Result {
    if CaptureGuard::active() {
        return Ok(());
    }
    check_rt(
        unsafe { observation::measure_call(observation::Operation::StreamSync, (0) as u64, || cudaStreamSynchronize(per_thread_stream())) },
        "cudaStreamSynchronize per-thread",
    )
}

fn as_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}

/// Pinned staging pool: blocks keyed by **exact byte size** (I-P3). Reuse keeps the
/// steady state syscall-free; a block handed back here is *not* zeroed, so a caller
/// must treat a reused stage exactly like fresh memory.
fn pinned_pool() -> &'static Mutex<HashMap<usize, Vec<usize>>> {
    static POOL: OnceLock<Mutex<HashMap<usize, Vec<usize>>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

/// A pinned host block, from the pool when one of the same size is free, otherwise
/// freshly allocated. Null on failure, so a caller can fall back to pageable memory
/// (I-P3). This is a host-side syscall and must not be called inside a capture
/// window (I-P4).
pub fn pinned_alloc(bytes: usize) -> *mut u8 {
    // `assert!`, not `debug_assert!`: a release hardware run must refuse this too.
    // The check is cheap (one thread-local read) and the alternative - a pin syscall
    // inside a capture window - degrades silently, which is worse than stopping.
    assert!(
        !CaptureGuard::active(),
        "pinned_alloc is a host syscall and must not run during capture (I-P4)"
    );
    if let Some(ptr) = pinned_pool()
        .lock()
        .expect("pinned pool poisoned")
        .get_mut(&bytes)
        .and_then(Vec::pop)
    {
        return ptr as *mut u8;
    }
    let mut host = std::ptr::null_mut();
    let rc = unsafe {
        observation::measure_call(observation::Operation::HostAlloc, (bytes.max(1)) as u64, || cudaHostAlloc(
            &mut host,
            bytes.max(1),
            HOST_ALLOC_PORTABLE | HOST_ALLOC_MAPPED,
        ))
    };
    if rc == 0 {
        host as *mut u8
    } else {
        std::ptr::null_mut()
    }
}

/// Return a block to the pool (it is not freed, and not cleared). Null is ignored,
/// which lets callers free unconditionally after a failed allocation. Like
/// [`pinned_alloc`], this is a captured-window no-go (I-P4).
pub fn pinned_free(ptr: *mut u8, bytes: usize) {
    if ptr.is_null() {
        return;
    }
    // `assert!` for the same reason as in `pinned_alloc` (I-P4).
    assert!(
        !CaptureGuard::active(),
        "pinned_free must not run during capture (I-P4)"
    );
    pinned_pool()
        .lock()
        .expect("pinned pool poisoned")
        .entry(bytes)
        .or_default()
        .push(ptr as usize);
}

/// Stage host bytes into a pinned buffer and queue the H2D copy on `stream`
/// (I-P1). The host-side staging copy happens first, so the caller's `data` can go
/// away as soon as this returns; the *device* copy completes in stream order.
///
/// Legal inside a capture window (I-P4): with an explicit stream the copy becomes
/// a graph node ordered with the kernels around it - this is the capture-time
/// alternative to [`DeviceBuf::write`].
pub fn h2d_async(
    dst: &mut DeviceBuf,
    off: usize,
    data: &[u8],
    stage: &DeviceBuf,
    stage_off: usize,
    stream: &Stream,
) -> Result {
    assert!(off + data.len() <= dst.bytes, "h2d_async destination out of range");
    if !stage.is_pinned() {
        return Err(Error(
            "h2d_async needs a pinned stage DeviceBuf (I-P1): staging through pageable memory defeats the async copy",
        ));
    }
    assert!(
        stage_off + data.len() <= stage.bytes,
        "h2d_async stage out of range"
    );
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr(),
            (stage.host as *mut u8).add(stage_off),
            data.len(),
        );
    }
    let record = H2dRecord {
        dst: dst.ptr as usize + off,
        stage: stage.host as usize + stage_off,
        bytes: data.len(),
    };
    H2D_LAYOUT.with(|l| {
        if let Some(layout) = l.borrow_mut().as_mut() {
            layout.push(record);
        }
    });
    if STAGE_ONLY.with(|s| s.get()) {
        return Ok(());
    }
    check_rt(
        unsafe {
            observation::measure_copy_call(observation::Operation::MemcpyAsync, (data.len()) as u64, H2D, || pinned_copy(
                (dst.ptr as *mut u8).add(off) as *mut c_void,
                (stage.host as *const u8).add(stage_off) as *const c_void,
                data.len(),
                H2D,
                stream.as_raw(),
            ))
        },
        "cudaMemcpyAsync h2d (async)",
    )
}

/// Queue a D2H copy into a caller-held pinned stage on `stream` (I-P2). The host
/// does not block; the caller records an event right after this and synchronises it
/// before reading the stage bytes - the wait window is then free for other work.
/// The stage must not be reused before that synchronisation.
pub fn d2h_async(
    stage: &DeviceBuf,
    stage_off: usize,
    src: &DeviceBuf,
    off: usize,
    bytes: usize,
    stream: &Stream,
) -> Result {
    if !stage.is_pinned() {
        return Err(Error(
            "d2h_async needs a pinned stage DeviceBuf (I-P2): the result could not be read without a copy otherwise",
        ));
    }
    assert!(
        stage_off + bytes <= stage.bytes,
        "d2h_async stage out of range"
    );
    assert!(off + bytes <= src.bytes, "d2h_async source out of range");
    check_rt(
        unsafe {
            observation::measure_copy_call(observation::Operation::MemcpyAsync, (bytes) as u64, D2H, || pinned_copy(
                (stage.host as *mut u8).add(stage_off) as *mut c_void,
                (src.ptr as *const u8).add(off) as *const c_void,
                bytes,
                D2H,
                stream.as_raw(),
            ))
        },
        "cudaMemcpyAsync d2h (async)",
    )
}

/// Call counters, incremented by the declarations-only host stubs below. They are
/// defined in every build so tests can compile on hardware too; on hardware the
/// real runtime is linked and nothing increments them, which
/// [`stub_mode`] reports.
pub(crate) static MALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
pub(crate) static HOST_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
pub(crate) static FREE_CALLS: AtomicUsize = AtomicUsize::new(0);
pub(crate) static FREE_HOST_CALLS: AtomicUsize = AtomicUsize::new(0);
pub(crate) static STREAM_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
pub(crate) static EVENT_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
// Graph-call counters: (end-capture calls, graph destroys, exec destroys, stream handle
// seen by the last `cudaStreamBeginCapture`). Per thread: a capture runs and its graph is
// destroyed on the calling thread, and the tests that assert exact deltas would otherwise
// see the captures of tests running beside them.
thread_local! {
    pub(crate) static GRAPH_STUB_CALLS: std::cell::Cell<[usize; 4]> = const { std::cell::Cell::new([0; 4]) };
}
#[cfg(glm53_no_cuda)]
fn graph_stub(update: impl FnOnce(&mut [usize; 4])) {
    GRAPH_STUB_CALLS.with(|c| {
        let mut v = c.get();
        update(&mut v);
        c.set(v);
    });
}

/// What the declarations-only `cudaHostRegister` / `cudaHostUnregister` saw on this
/// thread. Per thread, like the graph counters, so tests running beside each other
/// do not see each other's calls.
#[cfg(glm53_no_cuda)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct HostRegisterStub {
    pub registers: usize,
    pub unregisters: usize,
    /// `(ptr, bytes, flags)` of the last register.
    pub last: (usize, usize, u32),
    pub last_unregistered: usize,
}
#[cfg(glm53_no_cuda)]
thread_local! {
    pub(crate) static HOST_REGISTER_STUB: Cell<HostRegisterStub> =
        const { Cell::new(HostRegisterStub { registers: 0, unregisters: 0, last: (0, 0, 0), last_unregistered: 0 }) };
}

/// The register / unregister calls the stubs saw on this thread.
#[cfg(all(test, glm53_no_cuda))]
pub(crate) fn stub_register_calls() -> HostRegisterStub {
    HOST_REGISTER_STUB.with(|c| c.get())
}

/// Only the declarations-only stubs count calls, so in a hardware build this
/// helper (like the stubs themselves) is not compiled.
#[cfg(glm53_no_cuda)]
fn bump(counter: &AtomicUsize) {
    counter.fetch_add(1, Relaxed);
}

/// True when the CUDA entry points are the declarations-only host stubs, i.e. the
/// sandbox build. Tests that need to observe stub activity use this to skip
/// loudly on hardware instead of asserting around a counter that never moves.
pub(crate) fn stub_mode() -> bool {
    cfg!(glm53_no_cuda)
}

/// `(device allocs, host allocs)` attempted so far. On hardware the real runtime
/// does the work, so the counters stay at zero.
pub(crate) fn stub_alloc_calls() -> (usize, usize) {
    (
        MALLOC_CALLS.load(Relaxed),
        HOST_ALLOC_CALLS.load(Relaxed),
    )
}

/// `(device frees, host frees)` performed by the stubs so far.
pub(crate) fn stub_free_calls() -> (usize, usize) {
    (
        FREE_CALLS.load(Relaxed),
        FREE_HOST_CALLS.load(Relaxed),
    )
}

/// `(stream destroys, event destroys)` performed so far. On hardware the real
/// runtime does the destroying, so the counters stay at zero.
pub(crate) fn stub_destroy_calls() -> (usize, usize) {
    (
        STREAM_DESTROY_CALLS.load(Relaxed),
        EVENT_DESTROY_CALLS.load(Relaxed),
    )
}

/// `(end-capture calls, graph destroys, exec destroys, last captured stream)`.
/// On hardware the real runtime does the work, so the counters stay at zero.
pub(crate) fn stub_graph_calls() -> (usize, usize, usize, usize) {
    let [ended, destroyed, exec_destroyed, stream] = GRAPH_STUB_CALLS.with(|c| c.get());
    (ended, destroyed, exec_destroyed, stream)
}

/// Drive the free / destroy paths once, so a test can prove the counters are live
/// (the known-bad direction of "a non-owning view must not free/destroy").
pub(crate) fn stub_touch_teardown_paths() {
    unsafe {
        cudaFree(std::ptr::null_mut());
        cudaFreeHost(std::ptr::null_mut());
        cudaStreamDestroy(std::ptr::null_mut());
        cudaEventDestroy(std::ptr::null_mut());
        cudaGraphDestroy(std::ptr::null_mut());
        cudaGraphExecDestroy(std::ptr::null_mut());
    }
}

// Host stubs for the declarations-only build (`glm53_no_cuda`): the sandbox has no
// CUDA driver, but a linked test binary still needs every referenced symbol.
// Memory allocation fails loudly (there is no memory to hand out). Handles are
// different: they are opaque tokens we only ever pass back to the runtime, never
// dereference, so the stubs hand out a synthetic non-null value and count the
// teardown calls. That is what lets the ownership and event-kind contracts be
// tested without a GPU. Signatures must match the declarations above exactly;
// every symbol is defined once.
#[cfg(glm53_no_cuda)]
mod host_stubs {
    use super::*;

    /// A synthetic, never-dereferenced handle.
    fn fake_handle(tag: usize) -> *mut c_void {
        (0xD541_0000usize ^ tag) as *mut c_void
    }

    #[no_mangle]
    pub extern "C" fn cudaGetDevice(dev: *mut i32) -> i32 {
        unsafe { *dev = 0 };
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaSetDevice(_dev: i32) -> i32 {
        0
    }

    /// One card is the most a GPU-less sandbox can honestly claim; the public
    /// `device_count` refuses before reaching this symbol.
    #[no_mangle]
    pub extern "C" fn cudaGetDeviceCount(count: *mut i32) -> i32 {
        unsafe { *count = 1 };
        0
    }

    /// No device, so no peer pair can be reached. The public wrappers refuse
    /// before reaching these symbols; they exist so the extern surface links.
    #[no_mangle]
    pub extern "C" fn cudaDeviceCanAccessPeer(can: *mut i32, _device: i32, _peer: i32) -> i32 {
        unsafe { *can = 0 };
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaDeviceEnablePeerAccess(_peer: i32, _flags: u32) -> i32 {
        1
    }

    #[no_mangle]
    pub extern "C" fn cudaMemcpy(
        _dst: *mut c_void,
        _src: *const c_void,
        _bytes: usize,
        _kind: i32,
    ) -> i32 {
        1
    }

    /// The declarations-only build has no device to query. `device_memory_info`
    /// refuses before reaching this symbol, and this definition keeps the extern
    /// surface link-complete; it deliberately does **not** write the out-params,
    /// so even a direct call could not yield a plausible `(free, total)` reading.
    #[no_mangle]
    pub extern "C" fn cudaMemGetInfo(_free: *mut usize, _total: *mut usize) -> i32 {
        100
    }

    /// The capacity worker's debug-only nsys window (`GLM53_DEBUG_PROFILE_EPOCHS`) calls
    /// the profiler API directly; without a device there is nothing to profile, and the
    /// nonzero status makes the worker report the refusal instead of a silent success.
    #[no_mangle]
    pub extern "C" fn cudaProfilerStart() -> i32 {
        1
    }

    #[no_mangle]
    pub extern "C" fn cudaProfilerStop() -> i32 {
        1
    }

    #[no_mangle]
    pub extern "C" fn cudaMalloc(_ptr: *mut *mut c_void, _bytes: usize) -> i32 {
        bump(&MALLOC_CALLS);
        1
    }

    #[no_mangle]
    pub extern "C" fn cudaFree(_ptr: *mut c_void) -> i32 {
        bump(&FREE_CALLS);
        0
    }

    /// Host memory is the one thing a GPU-less sandbox can fake *faithfully*: the
    /// contract under test is about real bytes in real memory, so this allocates
    /// for real. Device memory (`cudaMalloc`) deliberately keeps failing above,
    /// because a synthetic device pointer would be either a lie or a segfault.
    #[no_mangle]
    pub extern "C" fn cudaHostAlloc(ptr: *mut *mut c_void, bytes: usize, _flags: u32) -> i32 {
        bump(&HOST_ALLOC_CALLS);
        let layout = match std::alloc::Layout::from_size_align(bytes.max(1), 64) {
            Ok(l) => l,
            Err(_) => return 1,
        };
        let p = unsafe { std::alloc::alloc(layout) };
        if p.is_null() {
            return 1;
        }
        unsafe { *ptr = p as *mut c_void };
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaFreeHost(_ptr: *mut c_void) -> i32 {
        bump(&FREE_HOST_CALLS);
        0
    }

    /// UVA: on 64-bit Linux the device sees the host address. The stubs model that
    /// by handing back the same pointer.
    #[no_mangle]
    pub extern "C" fn cudaHostGetDevicePointer(
        dev: *mut *mut c_void,
        host: *mut c_void,
        _flags: u32,
    ) -> i32 {
        unsafe { *dev = host };
        0
    }

    /// Records the call on this thread (see [`stub_register_calls`]); the pages stay
    /// the caller's.
    #[no_mangle]
    pub extern "C" fn cudaHostRegister(ptr: *mut c_void, bytes: usize, flags: u32) -> i32 {
        HOST_REGISTER_STUB.with(|c| {
            let mut v = c.get();
            v.registers += 1;
            v.last = (ptr as usize, bytes, flags);
            c.set(v);
        });
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaHostUnregister(ptr: *mut c_void) -> i32 {
        HOST_REGISTER_STUB.with(|c| {
            let mut v = c.get();
            v.unregisters += 1;
            v.last_unregistered = ptr as usize;
            c.set(v);
        });
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaMemcpyAsync(
        _dst: *mut c_void,
        _src: *const c_void,
        _bytes: usize,
        _kind: i32,
        _stream: *mut c_void,
    ) -> i32 {
        1
    }

    /// Copies at once, so a test can read what the launch would have moved.
    #[no_mangle]
    pub extern "C" fn glm53_small_copy(
        dst: *mut c_void,
        src: *const c_void,
        count: u32,
        unit: u32,
        _blocks: u32,
        _threads: u32,
        _stream: *mut c_void,
    ) -> i32 {
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, count as usize * unit as usize) };
        0
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn cudaMemcpy2DAsync(
        _dst: *mut c_void,
        _dpitch: usize,
        _src: *const c_void,
        _spitch: usize,
        _width: usize,
        _height: usize,
        _kind: i32,
        _stream: *mut c_void,
    ) -> i32 {
        1
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn cudaMemcpyBatchAsync(
        _dsts: *const *mut c_void,
        _srcs: *const *const c_void,
        _sizes: *const usize,
        _count: usize,
        _attrs: *const CopyAttributes,
        _attrs_idxs: *const usize,
        _num_attrs: usize,
        _stream: *mut c_void,
    ) -> i32 {
        1
    }

    #[no_mangle]
    pub extern "C" fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, _flags: u32) -> i32 {
        unsafe { *stream = fake_handle(0x51) };
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaStreamDestroy(_stream: *mut c_void) -> i32 {
        bump(&STREAM_DESTROY_CALLS);
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaDeviceSynchronize() -> i32 {
        // No actual completion proof exists in declarations-only mode.
        1
    }

    #[no_mangle]
    pub extern "C" fn cudaStreamSynchronize(_stream: *mut c_void) -> i32 {
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaStreamWaitEvent(
        _stream: *mut c_void,
        _event: *mut c_void,
        _flags: u32,
    ) -> i32 {
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> i32 {
        unsafe { *event = fake_handle(0xE0 | flags as usize) };
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaEventDestroy(_event: *mut c_void) -> i32 {
        bump(&EVENT_DESTROY_CALLS);
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaEventRecord(_event: *mut c_void, _stream: *mut c_void) -> i32 {
        0
    }

    /// Not ready, which is the honest answer for work that never ran.
    #[no_mangle]
    pub extern "C" fn cudaEventQuery(_event: *mut c_void) -> i32 {
        CUDA_ERROR_NOT_READY
    }

    /// Never claims completion, so declarations-only callers keep their full fence path.
    #[no_mangle]
    pub extern "C" fn cudaStreamQuery(_stream: *mut c_void) -> i32 {
        CUDA_ERROR_NOT_READY
    }

    #[no_mangle]
    pub extern "C" fn cudaEventSynchronize(_event: *mut c_void) -> i32 {
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaEventElapsedTime(
        ms: *mut f32,
        _start: *mut c_void,
        _end: *mut c_void,
    ) -> i32 {
        unsafe { *ms = 0.0 };
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaStreamBeginCapture(stream: *mut c_void, _mode: u32) -> i32 {
        // Record which stream was targeted: the capture-vs-launch stream identity is
        // part of the contract, and a stub is the only place a test can observe it.
        graph_stub(|v| v[3] = stream as usize);
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaStreamEndCapture(_stream: *mut c_void, graph: *mut *mut c_void) -> i32 {
        graph_stub(|v| v[0] += 1);
        unsafe { *graph = fake_handle(0x63) };
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaGraphInstantiateWithFlags(
        exec: *mut *mut c_void,
        _graph: *mut c_void,
        _flags: u64,
    ) -> i32 {
        unsafe { *exec = fake_handle(0x64) };
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaGraphLaunch(_exec: *mut c_void, _stream: *mut c_void) -> i32 {
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaGraphDestroy(_graph: *mut c_void) -> i32 {
        graph_stub(|v| v[1] += 1);
        0
    }

    #[no_mangle]
    pub extern "C" fn cudaGraphExecDestroy(_exec: *mut c_void) -> i32 {
        graph_stub(|v| v[2] += 1);
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer a test may safely *touch*: real device memory where one exists, and a
    /// view over NULL only in the stub build, where no CUDA call can actually run.
    ///
    /// This exists because of a real crash: the hardware cycle (2026-09-22) segfaulted
    /// the test binary. Tests had used `from_dev_ptr(null, n)` as a harmless
    /// placeholder and then issued ordinary `write`/`read` calls against it. In the
    /// stub build that is harmless, but on a driver those calls turned into real
    /// copies to address 0.
    fn test_buf(bytes: usize) -> DeviceBuf {
        match DeviceBuf::alloc(bytes) {
            Ok(b) => b,
            Err(_) if stub_mode() => DeviceBuf::from_dev_ptr(std::ptr::null_mut(), bytes),
            Err(e) => panic!("device allocation failed on hardware: {}", e.0),
        }
    }

    /// The launch covers every byte once with the widest element the copy allows.
    #[test]
    fn a_small_copy_launch_covers_the_copy() {
        for (dst, src, bytes, want) in [
            (0x1000, 0x2000, 4, (1, 4, 1, 1)),
            (0x1000, 0x2000, 8, (1, 8, 1, 1)),
            (0x1000, 0x2004, 4096, (1024, 4, 4, 256)),
            (0x1000, 0x2000, 32768, (4096, 8, 16, 256)),
            (0x1000, 0x2000, 13, (13, 1, 1, 13)),
            (0x1001, 0x2000, 16, (16, 1, 1, 16)),
            (0x1000, 0x2000, SMALL_COPY_BYTES, (131072, 8, 16, 256)),
        ] {
            let got = small_copy_launch(dst, src, bytes);
            assert_eq!(got, want, "{dst:#x} {src:#x} {bytes}");
            assert_eq!(got.0 as usize * got.1 as usize, bytes);
        }
    }

    /// I-B2: a `from_dev_ptr` view is never reported as pinned, and it carries the
    /// current device (0 in every sandbox stub, a real id on hardware).
    #[test]
    fn view_is_not_pinned_and_carries_a_device() {
        let b = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 64);
        assert!(!b.is_pinned());
        assert_eq!(b.device(), current_device());
        assert_eq!(b.bytes(), 64);
    }

    /// I-B1: the offset contract must reject out-of-range access loudly. These are
    /// the checks that stand between a caller's arithmetic mistake and silent
    /// corruption of a neighbouring allocation.
    #[test]
    #[should_panic(expected = "device write out of range")]
    fn write_past_the_end_panics() {
        let mut b = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 8);
        let _ = b.write(4, &[0u8; 8]);
    }

    #[test]
    #[should_panic(expected = "device read out of range")]
    fn read_past_the_end_panics() {
        let b = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 8);
        let mut out = [0u8; 12];
        let _ = b.read(0, &mut out);
    }

    /// `ptr_at`/`ptr_mut_at` carry a `debug_assert!` by design (they sit in hot
    /// paths and the reference checks them in debug only), so this assertion is
    /// debug-only too. The byte-granular bounds contract that matters -
    /// `write`/`read` - uses `assert!` and therefore holds in release as well.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "device pointer offset out of range")]
    fn pointer_offset_past_the_end_panics() {
        let b = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 8);
        let _ = b.ptr_at(9);
    }

    /// I-B5: the buffer is byte-oriented, so the f32 helpers are element-to-byte
    /// conversions on top of the same bounds contract. 16 bytes holds 4 f32, so a
    /// request starting at element 3 for 2 elements (bytes 12..20) is out of range
    /// while element 2 for 2 (bytes 8..16) is exactly in range.
    #[test]
    #[should_panic(expected = "device read out of range")]
    fn f32_offset_is_converted_to_bytes() {
        let b = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 16);
        let _ = b.read_f32_at(3, 2);
    }

    #[test]
    fn f32_offset_within_range_reaches_the_cuda_path() {
        let b = test_buf(16);
        // In range: the request must get *past* the bounds check and reach CUDA
        // (where the outcome depends on the build: the stub fails, hardware may
        // accept the queued copy). The contract under test here is the element to
        // byte conversion, so the assertion is "did not panic".
        let out = std::panic::catch_unwind(|| b.read_f32_at(2, 2));
        assert!(out.is_ok(), "an in-range request must not panic");
        if stub_mode() {
            let e = out.expect("no panic").unwrap_err();
            assert!(e.0.contains("cudaMemcpyAsync d2h"), "unexpected: {}", e.0);
        }
        assert!(b.host_f32(4).is_none(), "a VRAM view exposes no host slice");
    }

    /// I-G3: the guard is off by default and, once raised, turns the three
    /// capture-illegal primitives into errors that name the legal alternative.
    /// The known-bad direction is the state *after* the guard drops: the same calls
    /// must get past the guard and reach CUDA (where the sandbox stub fails), which
    /// is what makes the assertions above about the guard rather than about the
    /// stub.
    #[test]
    fn capture_guard_gates_the_illegal_primitives() {
        assert!(!CaptureGuard::active(), "guard must start closed");

        {
            let _guard = CaptureGuard::enter();
            assert!(CaptureGuard::active(), "guard must be active inside the window");

            let e = match DeviceBuf::alloc(64) {
                Ok(_) => panic!("alloc must be refused inside a capture window"),
                Err(e) => e,
            };
            assert!(e.0.contains("cudaMalloc is illegal during graph capture"), "{}", e.0);

            let mut b = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 16);
            let e = b.write(0, &[0u8; 4]).unwrap_err();
            assert!(e.0.contains("device write is illegal during graph capture"), "{}", e.0);

            let e = b.read(0, &mut [0u8; 4]).unwrap_err();
            assert!(e.0.contains("device read is illegal during graph capture"), "{}", e.0);

            // An in-range capture-time call must not be rejected by the *bounds*
            // check either: the guard is the only reason it fails.
            let e = b.write(0, &[0u8; 16]).unwrap_err();
            assert!(e.0.contains("is illegal during graph capture"), "{}", e.0);
        }

        assert!(!CaptureGuard::active(), "guard must be released on drop");

        // Known-bad control: with the guard closed the same call must get *past* the
        // guard. On hardware it simply succeeds (a real buffer, a real copy); in the
        // stub build it fails because the stub cannot copy. Asserting "it fails" would
        // be stub-specific - and did fail on hardware 2026-09-22, the third and last
        // test that had encoded a stub-only expectation. What must hold in every build
        // is that the failure, if any, is not the capture rejection.
        let mut b = test_buf(16);
        if let Err(e) = b.write(0, &[0u8; 4]) {
            assert!(
                !e.0.contains("during graph capture"),
                "the guard is still gating after drop: {}",
                e.0
            );
        }
    }

    /// The guard is a depth counter, so an inner window closing must not clear the
    /// state an outer window still depends on.
    #[test]
    fn capture_guard_nests() {
        let outer = CaptureGuard::enter();
        {
            let _inner = CaptureGuard::enter();
            assert!(CaptureGuard::active());
        }
        assert!(CaptureGuard::active(), "inner drop cleared the outer window");
        drop(outer);
        assert!(!CaptureGuard::active());
    }

    /// I-S4 positive direction: an owned stream must be destroyed on drop. The
    /// reverse direction (a view must not) lives in `tests/w1_host.rs`, where the
    /// counter can be observed through the public hook.
    #[test]
    fn owned_stream_and_event_accept_record_and_wait() {
        let s = Stream::new_nonblocking().expect("stream create");
        let ev = Event::new_disable_timing().expect("event create");
        assert!(!s.as_raw().is_null());
        ev.record(&s).expect("record");
        s.wait(&ev).expect("stream wait");
        ev.wait_on(&s).expect("event wait_on");
    }

    /// I-S2: `query_raw` keeps the raw code and `query()` is its *derived* form - it
    /// must accept "not ready" as a value rather than turning it into an error. What
    /// an unrecorded event reports differs by build (the stub says not-ready; a real
    /// runtime treats a never-recorded event as complete), so the assertion pins the
    /// translation, not the runtime's answer.
    #[test]
    fn raw_query_keeps_the_code() {
        let ev = Event::new_disable_timing().expect("event creation");
        let raw = ev.query_raw();
        if stub_mode() {
            assert_eq!(raw, CUDA_ERROR_NOT_READY, "the stub's documented answer");
        }
        match raw {
            0 => assert!(ev.query().expect("complete is not an error")),
            CUDA_ERROR_NOT_READY => assert!(!ev.query().expect("not-ready is not an error")),
            other => panic!("unexpected query code {other}"),
        }
    }

    /// I-G3 inside a real capture window (public API): the guard is raised for the
    /// closure, so the primitives that are illegal while capturing must refuse. The
    /// known-bad direction is the same call outside a window, which must reach CUDA
    /// instead.
    #[test]
    fn capture_window_gates_the_primitives() {
        let inside = match Graph::capture(|| DeviceBuf::alloc(64).map(|_| ())) {
            Ok(_) => panic!("an illegal allocation must fail the capture"),
            Err(e) => e,
        };
        assert!(
            inside.0.contains("illegal during graph capture"),
            "expected the capture guard to fire, got: {}",
            inside.0
        );

        let outside = DeviceBuf::alloc(64);
        match outside {
            Ok(_) => {} // hardware: it simply works
            Err(e) => assert!(
                !e.0.contains("during graph capture"),
                "the guard is still raised outside a window: {}",
                e.0
            ),
        }
        assert!(!CaptureGuard::active(), "guard leaked past the capture");
    }

    /// I-G2: a failing closure must still unwind the capture, and the closure's own
    /// error must be the one reported.
    #[cfg(glm53_no_cuda)]
    #[test]
    fn closure_error_unwinds_the_capture() {
        let (end_before, _, _, _) = stub_graph_calls();
        let res = Graph::capture(|| Err(Error("boom inside the capture window")));
        let err = match res {
            Ok(_) => panic!("a failing closure must fail the capture"),
            Err(e) => e,
        };
        assert!(err.0.contains("boom inside the capture window"), "{}", err.0);
        let (end_after, _, _, _) = stub_graph_calls();
        assert_eq!(
            end_after,
            end_before + 1,
            "cudaStreamEndCapture must still run to unwind a failed closure (I-G2)"
        );
        assert!(!CaptureGuard::active(), "guard leaked on the error path");
    }

    #[cfg(glm53_no_cuda)]
    #[test]
    fn capture_err_and_panic_close_and_destroy_before_preserving_original_failures() {
        let (end, destroyed, execs, _) = stub_graph_calls();
        let error = Graph::capture(|| Err(Error("original capture body error"))).err().unwrap();
        assert_eq!(error.0, "original capture body error");
        let failed = std::panic::catch_unwind(|| {
            let _ = Graph::capture(|| std::panic::panic_any(73829u32));
        });
        let payload = failed.err().expect("capture must preserve panic propagation");
        assert_eq!(payload.downcast_ref::<u32>(), Some(&73829));
        assert!(!CaptureGuard::active());
        let (ended, retired, executable_retired, _) = stub_graph_calls();
        assert_eq!((ended, retired, executable_retired), (end + 2, destroyed + 2, execs));
        let graph = Graph::capture(|| Ok(())).expect("a fresh capture follows closed failures");
        let stream = Stream::new_nonblocking().unwrap();
        graph.launch(&stream).unwrap();
        drop(graph);
        let (ended, retired, executable_retired, _) = stub_graph_calls();
        assert_eq!((ended, retired, executable_retired), (end + 3, destroyed + 3, execs + 1));
    }

    /// `capture_on` must capture the stream it was handed, and the convenience
    /// `capture` must target the per-thread default stream - the two are not
    /// interchangeable once an explicit capture stream exists.
    #[cfg(glm53_no_cuda)]
    #[test]
    fn capture_targets_the_requested_stream() {
        let owned = Stream::new_nonblocking().expect("stub hands out a handle");
        let _ = Graph::capture_on(&owned, || Ok(())).expect("stub capture");
        let (_, _, _, seen) = stub_graph_calls();
        assert_eq!(seen, owned.as_raw() as usize, "captured the wrong stream");

        let _ = Graph::capture(|| Ok(())).expect("stub capture");
        let (_, _, _, seen) = stub_graph_calls();
        assert_eq!(
            seen,
            per_thread_stream() as usize,
            "capture() must use the per-thread default stream"
        );
    }

    /// I-G4: a graph owns its executable and nothing else. Dropping the stream it
    /// was captured on must not affect replay, and the executable must be released
    /// exactly once when the graph goes away.
    #[cfg(glm53_no_cuda)]
    #[test]
    fn graph_owns_only_the_executable() {
        let (_, _, exec_before, _) = stub_graph_calls();
        let graph = {
            let stream = Stream::new_nonblocking().expect("stub hands out a handle");
            Graph::capture_on(&stream, || Ok(())).expect("stub capture")
        }; // the capture stream is gone here
        let other = Stream::new_nonblocking().expect("stub hands out a handle");
        graph.launch(&other).expect("replay needs the executable, not the capture stream");
        drop(graph);
        let (_, _, exec_after, _) = stub_graph_calls();
        assert_eq!(
            exec_after,
            exec_before + 1,
            "the executable must be destroyed exactly once"
        );
    }

    /// I-P1/I-P2: both async copies demand a pinned stage, and say why: staging
    /// through pageable memory would silently give up the whole point of the async
    /// path.
    #[test]
    fn async_copies_require_a_pinned_stage() {
        let stream = Stream::new_nonblocking().expect("stub hands out a handle");
        let stage = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 64); // not pinned
        let mut dst = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 64);
        let e = h2d_async(&mut dst, 0, &[0u8; 8], &stage, 0, &stream).unwrap_err();
        assert!(e.0.contains("pinned stage"), "{}", e.0);
        let e = d2h_async(&stage, 0, &dst, 0, 8, &stream).unwrap_err();
        assert!(e.0.contains("pinned stage"), "{}", e.0);
    }

    /// I-P1: the host half of `h2d_async` is observable without a device - the
    /// caller's bytes must land in the pinned stage (that is what makes the source
    /// releasable on return), and the device half is a single queued copy.
    #[cfg(glm53_no_cuda)]
    #[test]
    fn h2d_async_stages_the_bytes_into_pinned_memory() {
        let stream = Stream::new_nonblocking().expect("stub hands out a handle");
        let stage = DeviceBuf::alloc_pinned(64).expect("host memory is real in the stub");
        let mut dst = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 64);
        let payload: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

        // Pre-fill with a sentinel: the pool hands back recycled blocks without
        // zeroing them (I-P3), so "did the write stay inside its range?" has to be
        // asked against known contents, not against an assumed zero.
        let sentinel = 0xA5u8;
        let stage_bytes = unsafe { std::slice::from_raw_parts_mut(stage.host as *mut u8, 64) };
        stage_bytes.fill(sentinel);

        let res = h2d_async(&mut dst, 0, &payload, &stage, 16, &stream);
        if cfg!(glm53_no_cuda) {
            // The stub cannot perform a device copy and says so - but that verdict
            // concerns the device half only.
            assert!(res.is_err(), "the stub must not pretend a device copy ran");
        } else {
            res.expect("hardware queues the copy");
        }

        // I-P1's host half, which is what lets the caller drop `data` on return:
        // the bytes are in the pinned stage before the copy is queued.
        assert!(stage.is_pinned());
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(stage.host as *const u8, 64) };
        assert_eq!(&bytes[16..24], &payload, "the source bytes were not staged");
        assert!(
            bytes[..16].iter().all(|b| *b == sentinel) && bytes[24..].iter().all(|b| *b == sentinel),
            "staging wrote outside stage_off"
        );
    }

    /// I-P3 stated as a positive contract: a block taken from the pool keeps the
    /// contents it had when it was returned, because the pool does not clear. Any
    /// caller reading a stage before its own copy completes will see exactly that
    /// stale data, so the rule has to be tested, not assumed.
    #[cfg(glm53_no_cuda)]
    #[test]
    fn pool_blocks_are_not_zeroed() {
        let first = pinned_alloc(64);
        assert!(!first.is_null());
        unsafe { std::slice::from_raw_parts_mut(first, 64) }.fill(0x5A);
        pinned_free(first, 64);

        let second = pinned_alloc(64);
        assert_eq!(first, second, "same size must reuse the block");
        let contents = unsafe { std::slice::from_raw_parts(second, 64) };
        assert!(
            contents.iter().all(|b| *b == 0x5A),
            "I-P3: a recycled block must not be cleared behind the caller's back"
        );
        pinned_free(second, 64);
    }

    /// The pinned path as a whole is host memory, so it is exercisable without a
    /// device: write bytes, read them back through the zero-copy host view.
    #[cfg(glm53_no_cuda)]
    #[test]
    fn pinned_write_and_host_view_round_trip() {
        let mut buf = DeviceBuf::alloc_pinned(32).expect("host memory is real in the stub");
        // Fresh host allocations are not zeroed either (they come from the process
        // allocator), so a sentinel - not an assumed zero - is what makes "the write
        // stayed in range" checkable.
        let sentinel = 0x3Cu8;
        unsafe { std::slice::from_raw_parts_mut(buf.host as *mut u8, 32) }.fill(sentinel);
        let payload: [u8; 8] = [9, 8, 7, 6, 5, 4, 3, 2];
        buf.write(8, &payload).expect("pinned writes are host copies");
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(buf.host as *const u8, 32) };
        assert_eq!(&bytes[8..16], &payload);
        assert!(
            bytes[..8].iter().all(|b| *b == sentinel) && bytes[16..].iter().all(|b| *b == sentinel),
            "the write touched bytes outside its range"
        );
        drop(buf);
    }

    /// Resident bytes of the mapping that starts at `addr`, from /proc/self/smaps;
    /// `None` when no mapping starts there.
    fn resident_bytes_of_mapping(addr: usize) -> Option<usize> {
        let smaps = std::fs::read_to_string("/proc/self/smaps").expect("smaps is readable");
        let mut in_mapping = false;
        for line in smaps.lines() {
            if let Some((range, _)) = line.split_once(' ') {
                if let Some((start, _)) = range.split_once('-') {
                    if let Ok(start) = usize::from_str_radix(start, 16) {
                        in_mapping = start == addr;
                        continue;
                    }
                }
            }
            if in_mapping {
                if let Some(kb) = line.strip_prefix("Rss:") {
                    let kb: usize = kb.trim().trim_end_matches("kB").trim().parse().expect("Rss in kB");
                    return Some(kb * 1024);
                }
            }
        }
        None
    }

    /// A registered host buffer: every page is resident before `cudaHostRegister`
    /// sees it, the whole page-rounded range is registered with the default flags,
    /// the device pointer is the UVA one, and the bytes start zeroed and round-trip.
    #[cfg(glm53_no_cuda)]
    #[test]
    fn host_registered_pages_are_filled_before_the_register() {
        let bytes = 3 * 4096 + 100;
        let before = stub_register_calls();
        let mut buf = DeviceBuf::alloc_host_registered(bytes).expect("mapping and stub register");
        let after = stub_register_calls();
        let len = host_pages::mapped_len(bytes).unwrap();
        assert_eq!(len % 4096, 0);
        assert!(len >= bytes);
        assert_eq!(after.registers, before.registers + 1, "one register per buffer");
        assert_eq!(after.last, (buf.host as usize, len, 0), "the whole mapping, default flags");
        assert_eq!(resident_bytes_of_mapping(buf.host as usize), Some(len), "every page is faulted in");
        assert!(buf.is_pinned());
        assert_eq!(buf.bytes(), bytes);
        assert_eq!(buf.ptr() as usize, buf.host as usize, "UVA: the device sees the host address");
        assert!(buf.host_bytes().unwrap().iter().all(|b| *b == 0), "anonymous pages start zeroed");
        let payload = [7u8; 16];
        buf.write(bytes - 16, &payload).expect("host copy");
        assert_eq!(&buf.host_bytes().unwrap()[bytes - 16..], &payload);
    }

    /// Drop unregisters the exact base it registered, unmaps the range, and does not
    /// go through `cudaFreeHost`.
    #[cfg(glm53_no_cuda)]
    #[test]
    fn host_registered_drop_unregisters_and_unmaps() {
        let buf = DeviceBuf::alloc_host_registered(1 << 20).expect("mapping and stub register");
        let base = buf.host as usize;
        let before = stub_register_calls();
        assert!(resident_bytes_of_mapping(base).is_some());
        drop(buf);
        let after = stub_register_calls();
        assert_eq!(after.unregisters, before.unregisters + 1, "one unregister per buffer");
        assert_eq!(after.last_unregistered, base);
        assert_eq!(resident_bytes_of_mapping(base), None, "the mapping is gone");
    }

    /// A kernel without the populate advice (`EINVAL`, here forced with an advice no
    /// kernel knows) still gets every page faulted in, through `MAP_POPULATE`.
    #[cfg(glm53_no_cuda)]
    #[test]
    fn host_registered_falls_back_to_map_populate() {
        let unknown_advice = 4095;
        let buf = DeviceBuf::alloc_host_registered_with(64 << 10, unknown_advice).expect("fallback mapping");
        assert_eq!(resident_bytes_of_mapping(buf.host as usize), Some(64 << 10));
    }

    /// A zero-byte request still maps (and registers) one page, as `alloc_pinned`
    /// allocates at least one byte; an overflowing size is a named error.
    #[cfg(glm53_no_cuda)]
    #[test]
    fn host_registered_sizes_round_to_whole_pages() {
        let buf = DeviceBuf::alloc_host_registered(0).expect("one page");
        assert_eq!(stub_register_calls().last.1, host_pages::mapped_len(1).unwrap());
        assert_eq!(buf.bytes(), 0);
        let err = DeviceBuf::alloc_host_registered(usize::MAX).err().expect("overflow is refused");
        assert!(err.0.contains("overflows"), "{}", err.0);
    }

    /// I-P3: the pool is keyed by exact size, so a block comes back at the same
    /// address, and a different size does not reuse it.
    #[cfg(glm53_no_cuda)]
    #[test]
    fn pinned_pool_reuses_by_exact_size() {
        let a = pinned_alloc(128);
        assert!(!a.is_null(), "the stub allocates host memory for real");
        pinned_free(a, 128);
        let b = pinned_alloc(128);
        assert_eq!(a, b, "a freed block of the same size must be reused");
        let c = pinned_alloc(256);
        assert_ne!(a, c, "a different size must not reuse the block");
        pinned_free(b, 128);
        pinned_free(c, 256);
    }

    /// G-P5A1-9: a declarations-only build must refuse to report device memory.
    /// The failure mode this pins is a stub that answers `(0, 0)`, which a consumer
    /// could not tell apart from a real "device full" measurement.
    #[cfg(glm53_no_cuda)]
    #[test]
    fn device_memory_info_is_a_named_refusal_in_a_stub_build() {
        let err = device_memory_info().expect_err("a stub build has no measurement");
        assert!(
            err.to_string().contains("glm53_no_cuda") && err.to_string().contains("never"),
            "the refusal must name the stub build and its no-measurement contract: {err}"
        );
    }

    /// I-P4: staging is a host syscall, so it must be refused inside a capture
    /// window - loudly in debug builds, and without leaking the thread-local guard
    /// even though the refusal is a panic.
    #[test]
    fn pinned_pool_calls_are_refused_during_capture() {
        let res = std::panic::catch_unwind(|| {
            let _ = Graph::capture(|| {
                let _ = pinned_alloc(64);
                Ok(())
            });
        });
        assert!(
            res.is_err(),
            "I-P4: pinned_alloc must be refused inside a capture window"
        );
        assert!(
            !CaptureGuard::active(),
            "the guard must still be released when the capture closure panics"
        );
    }

    /// I-S3: elapsed time is only meaningful for timing events, and asking the
    /// wrong kind must fail loudly instead of reporting a fabricated 0.
    #[test]
    fn elapsed_requires_timing_events() {
        let ordering = Event::new_disable_timing().expect("stub hands out a handle");
        let timing_a = Event::new_timing().expect("stub hands out a handle");
        let timing_b = Event::new_timing().expect("stub hands out a handle");

        let e = timing_b.elapsed_ms(&ordering).unwrap_err();
        assert!(e.0.contains("timing-enabled"), "{}", e.0);
        let e = ordering.elapsed_ms(&timing_a).unwrap_err();
        assert!(e.0.contains("timing-enabled"), "{}", e.0);

        // Both timing: allowed through. The stub reports 0 for events it never runs;
        // hardware needs the events recorded before elapsed time means anything, so
        // measure a real (possibly zero) interval there instead.
        if stub_mode() {
            assert_eq!(timing_b.elapsed_ms(&timing_a).expect("timing pair is legal"), 0.0);
        } else {
            let s = Stream::new_nonblocking().expect("stream create");
            timing_a.record(&s).expect("record start");
            timing_b.record(&s).expect("record end");
            timing_b.sync().expect("wait for both records");
            let ms = timing_b.elapsed_ms(&timing_a).expect("timing pair is legal");
            assert!(ms >= 0.0, "elapsed time must be non-negative, got {ms}");
        }
    }
}

#[cfg(test)]
mod r4_capture_admission_tests {
    use super::*;

    #[test]
    fn stub_runtime_capture_query_never_claims_a_real_none_state() {
        if !stub_mode() { return; }
        let stream = Stream::new_nonblocking().unwrap();
        let failure = stream.is_capturing().unwrap_err();
        assert!(failure.to_string().contains("stub must not claim None"));
    }
}

#[cfg(not(glm53_no_cuda))]
#[link(name="cuda")]
extern "C" {
    fn cuCtxGetCurrent(context:*mut *mut c_void)->i32;
    fn cuModuleGetLoadingMode(mode:*mut i32)->i32;
}

/// Actual current driver context; a declarations-only build refuses the query.
pub fn driver_context_identity()->Result<usize> {
    #[cfg(glm53_no_cuda)]
    {Err(Error("cuCtxGetCurrent requires a CUDA build"))}
    #[cfg(not(glm53_no_cuda))]
    {
        let mut context=std::ptr::null_mut();let status=unsafe{cuCtxGetCurrent(&mut context)};
        if status!=0 {return Err(Error(Box::leak(format!("cuCtxGetCurrent (driver error {status})").into_boxed_str())));}
        if context.is_null(){return Err(Error("cuCtxGetCurrent returned no actual context"));}
        Ok(context as usize)
    }
}
/// CUDA 13 SDK loading-mode enum: eager=1, lazy=2. No environment-only claim.
pub fn modules_loaded_eagerly()->Result<bool> {
    #[cfg(glm53_no_cuda)]
    {Err(Error("cuModuleGetLoadingMode requires a CUDA build"))}
    #[cfg(not(glm53_no_cuda))]
    {
        let mut mode=0;let status=unsafe{cuModuleGetLoadingMode(&mut mode)};
        if status!=0 {return Err(Error(Box::leak(format!("cuModuleGetLoadingMode (driver error {status})").into_boxed_str())));}
        match mode {1=>Ok(true),2=>Ok(false),_=>Err(Error("cuModuleGetLoadingMode returned an unknown mode"))}
    }
}
#[cfg(all(test,glm53_no_cuda))]
mod graph_driver_query_stub_tests {
    #[test] fn context_query_never_fabricates_a_device_owner(){assert!(super::driver_context_identity().is_err());}
    #[test] fn loading_query_never_fabricates_eager_cuda(){assert!(super::modules_loaded_eagerly().is_err());}
}

#[cfg(not(glm53_no_cuda))]
extern "C" {
    fn cudaGraphGetNodes(graph:*mut c_void,nodes:*mut *mut c_void,count:*mut usize)->i32;
    fn cudaGraphNodeGetType(node:*mut c_void,kind:*mut i32)->i32;
    // CUDA 13 SDK and libcudart.so.13 export the five-argument edge-data API.
    fn cudaGraphGetEdges(graph:*mut c_void,from:*mut *mut c_void,to:*mut *mut c_void,edge_data:*mut c_void,count:*mut usize)->i32;
}
// CUDA optional outputs use null when there is no actual output allocation.
// An empty Rust vector otherwise exposes a non-null sentinel to the C API.
#[cfg(any(not(glm53_no_cuda),test))]
fn graph_edge_output<T>(values:&mut[T])->*mut T {
    if values.is_empty(){std::ptr::null_mut()}else{values.as_mut_ptr()}
}
fn inspect_native_graph_chain(graph:*mut c_void)->Result<[usize;3]> {
    #[cfg(glm53_no_cuda)]
    {let _=graph;Err(Error("native graph topology requires actual CUDA"))}
    #[cfg(not(glm53_no_cuda))]
    {
        let mut count=0usize;
        check_rt(unsafe{cudaGraphGetNodes(graph,std::ptr::null_mut(),&mut count)},"cudaGraphGetNodes(count)")?;
        if count==0||count>4096{return Err(Error("native core graph has an invalid bounded node count"));}
        let expected=count;let mut nodes=vec![std::ptr::null_mut();count];
        check_rt(unsafe{cudaGraphGetNodes(graph,nodes.as_mut_ptr(),&mut count)},"cudaGraphGetNodes(nodes)")?;
        if count!=expected||nodes.iter().any(|p|p.is_null()){return Err(Error("native graph node inventory changed"));}
        let mut kernels=0;let mut memsets=0;
        for node in &nodes {
            let mut kind=-1;check_rt(unsafe{cudaGraphNodeGetType(*node,&mut kind)},"cudaGraphNodeGetType")?;
            match kind {0=>kernels+=1,2=>memsets+=1,_=>return Err(Error("native core graph contains an undeclared node type"))}
        }
        if kernels==0{return Err(Error("native core graph contains no mathematical launches"));}
        let mut edges=0usize;
        check_rt(unsafe{cudaGraphGetEdges(graph,std::ptr::null_mut(),std::ptr::null_mut(),std::ptr::null_mut(),&mut edges)},"cudaGraphGetEdges(count)")?;
        if edges!=count-1{return Err(Error("native core graph is not one complete chain"));}
        let mut from=vec![std::ptr::null_mut();edges];let mut to=from.clone();let mut data=vec![[0u8;8];edges];let expected_edges=edges;
        check_rt(unsafe{cudaGraphGetEdges(graph,graph_edge_output(&mut from),graph_edge_output(&mut to),graph_edge_output(&mut data).cast(),&mut edges)},"cudaGraphGetEdges(edges)")?;
        if edges!=expected_edges||data.iter().any(|value|*value!=[0;8]){return Err(Error("native core graph has unsupported dependency edge data"));}
        let mut incoming=vec![0usize;count];let mut next=vec![None;count];
        for (a,b) in from.into_iter().zip(to) {
            let a=nodes.iter().position(|&node|node==a).ok_or(Error("native graph edge has an unknown source"))?;
            let b=nodes.iter().position(|&node|node==b).ok_or(Error("native graph edge has an unknown destination"))?;
            if a==b||next[a].is_some()||incoming[b]!=0{return Err(Error("native core graph branched or repeated a dependency"));}
            incoming[b]+=1;next[a]=Some(b);
        }
        let roots:Vec<_>=incoming.iter().enumerate().filter_map(|(index,&n)|(n==0).then_some(index)).collect();
        if roots.len()!=1{return Err(Error("native core graph has no unique entry"));}
        let mut seen=vec![false;count];let mut current=Some(roots[0]);let mut visited=0;
        while let Some(index)=current {
            if seen[index]{return Err(Error("native core graph has a cyclic dependency"));}
            seen[index]=true;visited+=1;current=next[index];
        }
        if visited!=count{return Err(Error("native core graph has disconnected operations"));}
        Ok([count,kernels,memsets])
    }
}
#[cfg(all(test,glm53_no_cuda))]
mod native_topology_stub_tests {
    #[test] fn traced_capture_refuses_before_entering_a_fake_body() {
        let called=std::cell::Cell::new(false);let stream=super::Stream::new_nonblocking().unwrap();
        assert!(super::Graph::capture_on_traced(&stream,||{called.set(true);Ok(())}).is_err());
        assert!(!called.get());
    }
}

#[cfg(test)]
mod native_edge_output_tests {
    use super::graph_edge_output;
    use std::ffi::c_void;
    #[test]
    fn zero_edge_outputs_use_the_sdk_null_count_query_without_allocating_storage(){
        let mut from:Vec<*mut c_void>=Vec::new();let mut to:Vec<*mut c_void>=Vec::new();let mut data:Vec<[u8;8]>=Vec::new();
        assert!(!from.as_mut_ptr().is_null());assert!(!to.as_mut_ptr().is_null());assert!(!data.as_mut_ptr().is_null());
        assert!(graph_edge_output(&mut from).is_null());assert!(graph_edge_output(&mut to).is_null());assert!(graph_edge_output(&mut data).is_null());
        assert_eq!((from.len(),from.capacity(),to.len(),to.capacity(),data.len(),data.capacity()),(0,0,0,0,0,0));
    }
    #[test]
    fn nonempty_edge_outputs_preserve_every_original_real_allocation_and_extent(){
        for count in [1,15,4095]{
            let mut from=vec![std::ptr::null_mut::<c_void>();count];let mut to=from.clone();let mut data=vec![[0u8;8];count];
            let original=(from.as_mut_ptr(),to.as_mut_ptr(),data.as_mut_ptr());let capacities=(from.capacity(),to.capacity(),data.capacity());
            assert_eq!(graph_edge_output(&mut from),original.0);assert_eq!(graph_edge_output(&mut to),original.1);assert_eq!(graph_edge_output(&mut data),original.2);
            assert_eq!((from.len(),to.len(),data.len()),(count,count,count));assert_eq!((from.capacity(),to.capacity(),data.capacity()),capacities);
            assert_ne!(original.0,original.1);assert!(data.iter().all(|v|*v==[0;8]));
        }
    }
}

// Source graphs used only by a parent do not need standalone executables.
// CUDA graphConditionalNodes constructs body sources before instantiating only
// the final parent. Every original captured allocation owner remains external.
impl RetainedGraph {
    /// Capture a traced ordinary source for same-owner parent composition only.
    ///
    /// # Safety
    /// Retain all original banks, contexts, modules and operand allocations until
    /// the final parent and every retained source have retired on this actor.
    /// This object cannot be replayed independently; the actual parent must
    /// instantiate and validate every source before any parent launch.
    pub unsafe fn capture_source_only_on_traced<F: FnOnce() -> Result>(
        stream: std::rc::Rc<Stream>, f: F,
    ) -> Result<Self> {
        if stub_mode() { return Err(Error("source-only capture requires actual CUDA before entering the body")); }
        if CaptureGuard::active() || stream.is_capturing()? || !modules_loaded_eagerly()? {
            return Err(Error("source-only capture requires a cold eager-loaded owner stream"));
        }
        let context = driver_context_identity()?;
        let traced = true;
        check_rt(
            unsafe { cudaStreamBeginCapture(stream.as_raw(), CAPTURE_THREAD_LOCAL) },
            "cudaStreamBeginCapture",
        )?;
        // The external caller retains every referenced allocation. Catch only
        // to close the CUDA capture, then preserve the original panic payload.
        let body = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = CaptureGuard::enter();
            f()
        }));
        let mut raw_graph = std::ptr::null_mut();
        let end = check_rt(
            unsafe { cudaStreamEndCapture(stream.as_raw(), &mut raw_graph) },
            "cudaStreamEndCapture",
        );
        if end.is_err() && !raw_graph.is_null() {
            eprintln!("graph capture: failed EndCapture returned an unknown graph; aborting with external owners live");
            std::process::abort();
        }
        let destroy = || {
            if !raw_graph.is_null() && unsafe { cudaGraphDestroy(raw_graph) } != 0 {
                eprintln!("graph capture: temporary graph retirement failed; aborting with external owners live");
                std::process::abort();
            }
        };
        match body {
            Err(payload) => {
                destroy();
                if let Err(error) = &end { eprintln!("graph capture: secondary EndCapture error during panic cleanup: {error}"); }
                std::panic::resume_unwind(payload);
            }
            Ok(Err(error)) => {
                destroy();
                if let Err(secondary) = &end { eprintln!("graph capture: secondary EndCapture error after body failure: {secondary}"); }
                return Err(error);
            }
            Ok(Ok(())) => (),
        }
        end?;
        if raw_graph.is_null() {
            return Err(Error("successful EndCapture returned a null graph"));
        }
        let topology=if traced {
            match inspect_native_graph_chain(raw_graph) {
                Ok(value)=>Some(value),Err(error)=>{destroy();return Err(error);}
            }
        }else{None};
        let graph = Graph { exec: std::ptr::null_mut(), dev: current_device(), topology };
        Ok(Self { graph: Some(graph), source: raw_graph, stream, context,
            thread: std::thread::current().id() })
    }
    /// Report the physical standalone executable, without inventing an owner.
    pub fn has_standalone_executable(&self) -> bool {
        self.graph.as_ref().is_some_and(|graph| !graph.exec.is_null())
    }
}
#[cfg(all(test, glm53_no_cuda))]
mod source_only_capture_stub_tests {
    use super::*;
    #[test]
    fn source_only_stub_refuses_before_body_or_driver_access() {
        let called = std::cell::Cell::new(false);
        let stream = std::rc::Rc::new(Stream::per_thread());
        let result = unsafe { RetainedGraph::capture_source_only_on_traced(stream, || { called.set(true); Ok(()) }) };
        assert!(result.is_err()); assert!(!called.get());
    }
    #[test]
    fn source_only_standalone_launch_is_a_named_refusal_before_device_access() {
        let graph = Graph { exec: std::ptr::null_mut(), dev: 7, topology: Some([16,14,2]) };
        assert_eq!(graph.launch(&Stream::per_thread()).unwrap_err().0,
            "source-only graph has no standalone executable");
    }
}
