//! The S4 part of the CUDA device.
//!
//! - The custom all-reduce's storage as `CustomAllReduceV2._init_workspace` builds it: one symmetric
//!   allocation per rank, `[2 * world push slots | pull buffer | pull semaphores]`, mapped by every rank, and
//!   the multicast object every rank binds its allocation to (torch's `_SymmetricMemory.empty_strided_p2p` +
//!   `rendezvous`, whose CUDA backend uses the driver's virtual memory API: `cuMemCreate` with exportable
//!   handles, `cuMemMap` of each peer's handle, `cuMulticastCreate` / `AddDevice` / `BindMem`). The handles
//!   are POSIX file descriptors, passed between the rank processes over a Unix socket (`SCM_RIGHTS`), as
//!   torch's `IpcChannel` passes them. Only the layout and the pointers reach the competitor's kernels; how
//!   the memory is made changes no value.
//! - The torch sampler shim (`native/torch_sampler`): SGLang's greedy sampler ops on one logits row,
//!   through torch's own ATen ops on torch's current stream (the device's stream).
//!
//! [`load_s4`] opens and resolves everything with no CUDA call (the CPU pre-flight runs it).

use std::ffi::{c_void, CStr};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::net::{SocketAddr, UnixListener, UnixStream};
use std::path::Path;
use std::time::{Duration, Instant};

use super::cuda::{err, sym};
use super::kit::{Kit, TORCH_VERSION};
use super::rdv::Rendezvous;
use super::{DevPtr, Sampled, TOP_LOGPROBS};
use crate::Result;

macro_rules! bind {
    ($h:expr, $name:literal, $ty:ty) => {
        unsafe { std::mem::transmute::<*mut c_void, $ty>(sym($h, concat!($name, "\0").as_bytes())?) }
    };
}

const CU_MEM_ALLOCATION_TYPE_PINNED: u32 = 1;
const CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: u32 = 1;
const CU_MEM_LOCATION_TYPE_DEVICE: u32 = 1;
const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: u32 = 3;
const CU_MEM_ALLOC_GRANULARITY_MINIMUM: u32 = 0;
const CU_MULTICAST_GRANULARITY_MINIMUM: u32 = 0;
const CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED: i32 = 132;

/// `CUmemAllocationProp`.
#[repr(C)]
struct MemAllocProp {
    ty: u32,
    handle_types: u32,
    loc_type: u32,
    loc_id: i32,
    win32: *mut c_void,
    compression: u8,
    rdma: u8,
    usage: u16,
    reserved: [u8; 4],
}

/// `CUmemAccessDesc`.
#[repr(C)]
struct MemAccessDesc {
    loc_type: u32,
    loc_id: i32,
    flags: u32,
}

/// `CUmulticastObjectProp`.
#[repr(C)]
struct McProp {
    num_devices: u32,
    size: usize,
    handle_types: u64,
    flags: u64,
}

type CuDeviceGet = unsafe extern "C" fn(*mut i32, i32) -> i32;
type CuDeviceGetAttribute = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
type CuMemGetGranularity = unsafe extern "C" fn(*mut usize, *const MemAllocProp, u32) -> i32;
type CuMemCreate = unsafe extern "C" fn(*mut u64, usize, *const MemAllocProp, u64) -> i32;
type CuMemExport = unsafe extern "C" fn(*mut c_void, u64, u32, u64) -> i32;
type CuMemImport = unsafe extern "C" fn(*mut u64, *mut c_void, u32) -> i32;
type CuMemAddressReserve = unsafe extern "C" fn(*mut u64, usize, usize, u64, u64) -> i32;
type CuMemMap = unsafe extern "C" fn(u64, usize, usize, u64, u64) -> i32;
type CuMemSetAccess = unsafe extern "C" fn(u64, usize, *const MemAccessDesc, usize) -> i32;
type CuMcGetGranularity = unsafe extern "C" fn(*mut usize, *const McProp, u32) -> i32;
type CuMcCreate = unsafe extern "C" fn(*mut u64, *const McProp) -> i32;
type CuMcAddDevice = unsafe extern "C" fn(u64, i32) -> i32;
type CuMcBindMem = unsafe extern "C" fn(u64, usize, u64, usize, usize, u64) -> i32;
type CuGetErrorName = unsafe extern "C" fn(i32, *mut *const std::ffi::c_char) -> i32;

type SamplerVersion = unsafe extern "C" fn() -> *const std::ffi::c_char;
type SamplerLastError = unsafe extern "C" fn() -> *const std::ffi::c_char;
type SamplerCurrentStream = unsafe extern "C" fn(i32, *mut *mut c_void) -> i32;
type SamplerGreedy = unsafe extern "C" fn(*const c_void, i64, i32, i32, *mut i64, *mut u32, *mut i64, *mut u32) -> i32;
type SamplerGreedyRows = unsafe extern "C" fn(*const c_void, i64, i64, i32, i32, *mut i64, *mut u32, *mut i64, *mut u32) -> i32;
type SamplerRopeTable = unsafe extern "C" fn(i64, i64, f64, i32, *mut u16) -> i32;
type SamplerDraftTop1 = unsafe extern "C" fn(*const c_void, i64, i64, i32, *mut c_void, *mut c_void, *mut c_void) -> i32;
type SamplerArgmaxF32 = unsafe extern "C" fn(*const c_void, i64, i64, i32, *mut c_void) -> i32;
type SamplerTemperatureSoftmax = unsafe extern "C" fn(*const c_void, *const c_void, i64, i64, i32, *mut c_void) -> i32;
type SamplerEmbedRows = unsafe extern "C" fn(*const c_void, i64, *const c_void, i64, i64, i32, *mut c_void, *mut c_void) -> i32;
type SamplerDraftTop1Rows =
    unsafe extern "C" fn(*const c_void, i64, i64, *const c_void, i64, i32, *mut c_void, *mut c_void, *mut c_void, *mut c_void) -> i32;
type SamplerPoolBegin = unsafe extern "C" fn(i32, *mut c_void, *mut u64) -> i32;
type SamplerPoolEnd = unsafe extern "C" fn(i32, *const u64) -> i32;
type SamplerSpecLogprobs = unsafe extern "C" fn(
    *const c_void,
    i64,
    i64,
    *const c_void,
    i64,
    *const c_void,
    *const c_void,
    i32,
    i32,
    *mut c_void,
    *mut c_void,
    *mut c_void,
) -> i32;

/// The driver's virtual memory and multicast entry points.
pub(super) struct Vmm {
    device_get: CuDeviceGet,
    attribute: CuDeviceGetAttribute,
    granularity: CuMemGetGranularity,
    create: CuMemCreate,
    export: CuMemExport,
    import: CuMemImport,
    reserve: CuMemAddressReserve,
    map: CuMemMap,
    set_access: CuMemSetAccess,
    mc_granularity: CuMcGetGranularity,
    mc_create: CuMcCreate,
    mc_add_device: CuMcAddDevice,
    mc_bind: CuMcBindMem,
    error_name: CuGetErrorName,
}

/// The torch sampler shim's entry points.
pub(super) struct Sampler {
    version: SamplerVersion,
    last_error: SamplerLastError,
    current_stream: SamplerCurrentStream,
    greedy: SamplerGreedy,
    greedy_rows: SamplerGreedyRows,
    rope_table: SamplerRopeTable,
    draft_top1: SamplerDraftTop1,
    argmax_f32: SamplerArgmaxF32,
    temperature_softmax: SamplerTemperatureSoftmax,
    embed_rows: SamplerEmbedRows,
    draft_top1_rows: SamplerDraftTop1Rows,
    pool_begin: SamplerPoolBegin,
    pool_end: SamplerPoolEnd,
    spec_logprobs: SamplerSpecLogprobs,
}

/// Everything S4 resolves at load (no CUDA call).
pub(super) struct S4Loaded {
    pub(super) vmm: Vmm,
    pub(super) sampler: Sampler,
    pub symbols: usize,
}

/// Opens the sampler shim (after the kit's torch libraries, which the preload list has loaded) and resolves
/// the driver's virtual memory API; checks the shim's compiled torch version against the pin.
pub(super) fn load_s4(kit: &Kit, open_rec: &mut dyn FnMut(&Path, bool) -> Result<*mut c_void>) -> Result<S4Loaded> {
    let files = kit.s4.as_ref().ok_or_else(|| err("an S4 run needs an S4 kit"))?;
    let version_py = std::fs::read_to_string(&files.torch_version_py.path).map_err(|e| err(format!("read torch version.py: {e}")))?;
    if !version_py.lines().any(|l| l.trim() == format!("__version__ = '{TORCH_VERSION}+cu130'")) {
        return Err(err(format!("torch's version.py is not {TORCH_VERSION}+cu130")));
    }
    let h = open_rec(&files.sampler.path, false)?;
    let sampler = Sampler {
        version: bind!(h, "mimo26f_sampler_torch_version", SamplerVersion),
        last_error: bind!(h, "mimo26f_sampler_last_error", SamplerLastError),
        current_stream: bind!(h, "mimo26f_sampler_current_stream", SamplerCurrentStream),
        greedy: bind!(h, "mimo26f_sampler_greedy", SamplerGreedy),
        greedy_rows: bind!(h, "mimo26f_sampler_greedy_rows", SamplerGreedyRows),
        rope_table: bind!(h, "mimo26f_sampler_rope_table", SamplerRopeTable),
        draft_top1: bind!(h, "mimo26f_sampler_draft_top1", SamplerDraftTop1),
        argmax_f32: bind!(h, "mimo26f_sampler_argmax_f32", SamplerArgmaxF32),
        temperature_softmax: bind!(h, "mimo26f_sampler_temperature_softmax", SamplerTemperatureSoftmax),
        embed_rows: bind!(h, "mimo26f_sampler_embed_rows", SamplerEmbedRows),
        draft_top1_rows: bind!(h, "mimo26f_sampler_draft_top1_rows", SamplerDraftTop1Rows),
        pool_begin: bind!(h, "mimo26f_sampler_capture_pool_begin", SamplerPoolBegin),
        pool_end: bind!(h, "mimo26f_sampler_capture_pool_end", SamplerPoolEnd),
        spec_logprobs: bind!(h, "mimo26f_sampler_spec_logprobs", SamplerSpecLogprobs),
    };
    let v = unsafe { CStr::from_ptr((sampler.version)()) }.to_string_lossy().into_owned();
    if v != TORCH_VERSION {
        return Err(err(format!("the sampler shim was compiled against torch {v}, the pin is {TORCH_VERSION}")));
    }
    let ch = open_rec(Path::new("libcuda.so.1"), false)?;
    let vmm = Vmm {
        device_get: bind!(ch, "cuDeviceGet", CuDeviceGet),
        attribute: bind!(ch, "cuDeviceGetAttribute", CuDeviceGetAttribute),
        granularity: bind!(ch, "cuMemGetAllocationGranularity", CuMemGetGranularity),
        create: bind!(ch, "cuMemCreate", CuMemCreate),
        export: bind!(ch, "cuMemExportToShareableHandle", CuMemExport),
        import: bind!(ch, "cuMemImportFromShareableHandle", CuMemImport),
        reserve: bind!(ch, "cuMemAddressReserve", CuMemAddressReserve),
        map: bind!(ch, "cuMemMap", CuMemMap),
        set_access: bind!(ch, "cuMemSetAccess", CuMemSetAccess),
        mc_granularity: bind!(ch, "cuMulticastGetGranularity", CuMcGetGranularity),
        mc_create: bind!(ch, "cuMulticastCreate", CuMcCreate),
        mc_add_device: bind!(ch, "cuMulticastAddDevice", CuMcAddDevice),
        mc_bind: bind!(ch, "cuMulticastBindMem", CuMcBindMem),
        error_name: bind!(ch, "cuGetErrorName", CuGetErrorName),
    };
    Ok(S4Loaded { vmm, sampler, symbols: 13 + 15 })
}

impl Vmm {
    fn ok(&self, rc: i32, what: &str) -> Result<()> {
        if rc == 0 {
            return Ok(());
        }
        let mut name = std::ptr::null();
        let n = if unsafe { (self.error_name)(rc, &mut name) } == 0 && !name.is_null() {
            unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned()
        } else {
            "unknown".into()
        };
        Err(err(format!("{what}: CUresult {rc} {n}")))
    }
}

impl Sampler {
    fn error(&self) -> String {
        unsafe { CStr::from_ptr((self.last_error)()) }.to_string_lossy().into_owned()
    }

    /// torch's current stream on `device`, as the shim sees it.
    pub(super) fn current_stream(&self, device: i32) -> Result<*mut c_void> {
        let mut s = std::ptr::null_mut();
        if unsafe { (self.current_stream)(device, &mut s) } != 0 {
            return Err(err(format!("sampler: current stream: {}", self.error())));
        }
        Ok(s)
    }

    pub(super) fn greedy(&self, logits: DevPtr, vocab: usize, device: i32) -> Result<Sampled> {
        let (mut id, mut chosen) = (0i64, 0u32);
        let mut ids = [0i64; TOP_LOGPROBS];
        let mut bits = [0u32; TOP_LOGPROBS];
        let rc = unsafe {
            (self.greedy)(logits as *const c_void, vocab as i64, device, TOP_LOGPROBS as i32, &mut id, &mut chosen, ids.as_mut_ptr(), bits.as_mut_ptr())
        };
        if rc != 0 {
            return Err(err(format!("sampler: {}", self.error())));
        }
        Ok(Sampled { id, chosen_bits: chosen, top: ids.iter().copied().zip(bits.iter().copied()).collect() })
    }

    /// The greedy step on `rows` logits rows at once (`[rows, vocab]`), as the competitor samples a batch.
    pub(super) fn greedy_rows(&self, logits: DevPtr, rows: usize, vocab: usize, device: i32) -> Result<Vec<Sampled>> {
        let mut ids = vec![0i64; rows];
        let mut chosen = vec![0u32; rows];
        let mut top_ids = vec![0i64; rows * TOP_LOGPROBS];
        let mut top_bits = vec![0u32; rows * TOP_LOGPROBS];
        let rc = unsafe {
            (self.greedy_rows)(logits as *const c_void, rows as i64, vocab as i64, device, TOP_LOGPROBS as i32, ids.as_mut_ptr(),
                               chosen.as_mut_ptr(), top_ids.as_mut_ptr(), top_bits.as_mut_ptr())
        };
        if rc != 0 {
            return Err(err(format!("sampler: {}", self.error())));
        }
        Ok((0..rows)
            .map(|r| {
                let span = r * TOP_LOGPROBS..(r + 1) * TOP_LOGPROBS;
                Sampled { id: ids[r], chosen_bits: chosen[r], top: top_ids[span.clone()].iter().copied().zip(top_bits[span].iter().copied()).collect() }
            })
            .collect())
    }

    /// The competitor's rotary table of `rows` positions at `theta`: bf16 `[rows, dim]`, computed on `device`.
    pub(super) fn rope_table(&self, rows: usize, dim: usize, theta: f64, device: i32) -> Result<Vec<u16>> {
        let mut out = vec![0u16; rows * dim];
        if unsafe { (self.rope_table)(rows as i64, dim as i64, theta, device, out.as_mut_ptr()) } != 0 {
            return Err(err(format!("the rotary table: {}", self.error())));
        }
        Ok(out)
    }

    /// The MTP draft token on `rows` fp32 logits rows (see [`super::Device::draft_top1`]).
    pub(super) fn draft_top1(&self, logits: DevPtr, rows: usize, vocab: usize, device: i32, probs: DevPtr, p: DevPtr, index: DevPtr) -> Result<()> {
        let rc = unsafe {
            (self.draft_top1)(logits as *const c_void, rows as i64, vocab as i64, device, probs as *mut c_void, p as *mut c_void, index as *mut c_void)
        };
        if rc != 0 {
            return Err(err(format!("sampler: draft token: {}", self.error())));
        }
        Ok(())
    }

    /// The greedy verify's argmax on `rows` fp32 logits rows (see [`super::Device::argmax_f32`]).
    pub(super) fn argmax_f32(&self, logits: DevPtr, rows: usize, vocab: usize, device: i32, index: DevPtr) -> Result<()> {
        if unsafe { (self.argmax_f32)(logits as *const c_void, rows as i64, vocab as i64, device, index as *mut c_void) } != 0 {
            return Err(err(format!("sampler: argmax: {}", self.error())));
        }
        Ok(())
    }

    /// `softmax(logits / temperatures)` on `rows` fp32 logits rows (see [`super::Device::temperature_softmax`]).
    pub(super) fn temperature_softmax(&self, logits: DevPtr, temperatures: DevPtr, rows: usize, vocab: usize, device: i32, probs: DevPtr) -> Result<()> {
        let rc = unsafe {
            (self.temperature_softmax)(logits as *const c_void, temperatures as *const c_void, rows as i64, vocab as i64, device, probs as *mut c_void)
        };
        if rc != 0 {
            return Err(err(format!("sampler: temperature softmax: {}", self.error())));
        }
        Ok(())
    }

    /// The draft extend's embedding of `rows` device ids (see [`super::Device::embed_rows`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn embed_rows(&self, table: DevPtr, vocab: usize, hidden: usize, ids: DevPtr, rows: usize, device: i32, clamped: DevPtr, out: DevPtr) -> Result<()> {
        let rc = unsafe {
            (self.embed_rows)(ids as *const c_void, rows as i64, table as *const c_void, vocab as i64, hidden as i64, device, clamped as *mut c_void, out as *mut c_void)
        };
        if rc != 0 {
            return Err(err(format!("sampler: embedding: {}", self.error())));
        }
        Ok(())
    }

    /// The draft tokens of the selected logits rows (see [`super::Device::draft_top1_rows`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_top1_rows(&self, logits: DevPtr, rows: usize, vocab: usize, select: DevPtr, n: usize, device: i32, picked: DevPtr, probs: DevPtr, p: DevPtr, index: DevPtr) -> Result<()> {
        let rc = unsafe {
            (self.draft_top1_rows)(
                logits as *const c_void,
                rows as i64,
                vocab as i64,
                select as *const c_void,
                n as i64,
                device,
                picked as *mut c_void,
                probs as *mut c_void,
                p as *mut c_void,
                index as *mut c_void,
            )
        };
        if rc != 0 {
            return Err(err(format!("sampler: draft token rows: {}", self.error())));
        }
        Ok(())
    }

    /// Routes torch's allocations on `stream` to the private pool `pool` (a new one when it is `[0, 0]`, its id
    /// written back) while the engine captures `stream`.
    pub(super) fn capture_pool_begin(&self, device: i32, stream: *mut c_void, pool: &mut [u64; 2]) -> Result<()> {
        if unsafe { (self.pool_begin)(device, stream, pool.as_mut_ptr()) } != 0 {
            return Err(err(format!("sampler: capture pool: {}", self.error())));
        }
        Ok(())
    }

    /// Ends the routing [`Sampler::capture_pool_begin`] started (the pool stays).
    pub(super) fn capture_pool_end(&self, device: i32, pool: &[u64; 2]) -> Result<()> {
        if unsafe { (self.pool_end)(device, pool.as_ptr()) } != 0 {
            return Err(err(format!("sampler: capture pool end: {}", self.error())));
        }
        Ok(())
    }

    /// The MTP verify's logprobs (see [`super::SpecLogprobs`]), on torch's current stream of `device`.
    pub(super) fn spec_logprobs(&self, l: &super::SpecLogprobs, device: i32) -> Result<()> {
        let top = i32::try_from(l.top).map_err(|_| err("sampler: verify logprobs: too many top logprobs"))?;
        let rc = unsafe {
            (self.spec_logprobs)(
                l.logits as *const c_void,
                l.rows as i64,
                l.vocab as i64,
                l.index as *const c_void,
                l.m as i64,
                l.temps as *const c_void,
                l.predict as *const c_void,
                device,
                top,
                l.chosen as *mut c_void,
                l.values as *mut c_void,
                l.ids as *mut c_void,
            )
        };
        if rc != 0 {
            return Err(err(format!("sampler: verify logprobs: {}", self.error())));
        }
        Ok(())
    }
}

/// The symmetric allocation of one rank: every rank's mapping (rank order) and the multicast mapping.
#[derive(Clone, Debug)]
pub(super) struct Symmetric {
    pub(super) peers: Vec<DevPtr>,
    pub(super) multicast: DevPtr,
    pub(super) bytes: usize,
    pub(super) mapped_bytes: usize,
    pub(super) granularity: usize,
    pub(super) mc_granularity: usize,
}

fn round_up(x: usize, g: usize) -> usize {
    x.div_ceil(g) * g
}

/// The abstract Unix socket name of `rank`'s handle channel, unique to the rendezvous directory.
fn channel_name(rdv_tag: &str, rank: usize) -> String {
    format!("ig-mimo26f-{rdv_tag}-{rank}")
}

// sendmsg / recvmsg with one file descriptor (SCM_RIGHTS), x86_64 Linux layouts.
#[repr(C)]
struct IoVec {
    base: *mut c_void,
    len: usize,
}

#[repr(C)]
struct MsgHdr {
    name: *mut c_void,
    namelen: u32,
    iov: *mut IoVec,
    iovlen: usize,
    control: *mut c_void,
    controllen: usize,
    flags: i32,
}

#[repr(C)]
struct CmsgFd {
    len: usize,
    level: i32,
    ty: i32,
    fd: i32,
    pad: i32,
}

const SOL_SOCKET: i32 = 1;
const SCM_RIGHTS: i32 = 1;

unsafe extern "C" {
    fn sendmsg(fd: i32, msg: *const MsgHdr, flags: i32) -> isize;
    fn recvmsg(fd: i32, msg: *mut MsgHdr, flags: i32) -> isize;
}

/// Sends `tag` (8 bytes) with the descriptor `fd` over `s`.
fn send_fd(s: &UnixStream, tag: u64, fd: RawFd) -> Result<()> {
    let mut payload = tag.to_le_bytes();
    let mut iov = IoVec { base: payload.as_mut_ptr() as *mut c_void, len: 8 };
    let mut c = CmsgFd { len: 16 + 4, level: SOL_SOCKET, ty: SCM_RIGHTS, fd, pad: 0 };
    let msg = MsgHdr {
        name: std::ptr::null_mut(),
        namelen: 0,
        iov: &mut iov,
        iovlen: 1,
        control: &mut c as *mut CmsgFd as *mut c_void,
        controllen: std::mem::size_of::<CmsgFd>(),
        flags: 0,
    };
    let n = unsafe { sendmsg(s.as_raw_fd(), &msg, 0) };
    if n != 8 {
        return Err(err(format!("sendmsg (a handle descriptor): {}", std::io::Error::last_os_error())));
    }
    Ok(())
}

/// Receives one (tag, descriptor) from `s`.
fn recv_fd(s: &UnixStream) -> Result<(u64, OwnedFd)> {
    let mut payload = [0u8; 8];
    let mut iov = IoVec { base: payload.as_mut_ptr() as *mut c_void, len: 8 };
    let mut c = CmsgFd { len: 0, level: 0, ty: 0, fd: -1, pad: 0 };
    let mut msg = MsgHdr {
        name: std::ptr::null_mut(),
        namelen: 0,
        iov: &mut iov,
        iovlen: 1,
        control: &mut c as *mut CmsgFd as *mut c_void,
        controllen: std::mem::size_of::<CmsgFd>(),
        flags: 0,
    };
    let n = unsafe { recvmsg(s.as_raw_fd(), &mut msg, 0) };
    if n != 8 || c.level != SOL_SOCKET || c.ty != SCM_RIGHTS || c.fd < 0 {
        return Err(err(format!("recvmsg (a handle descriptor): {} bytes, {}", n, std::io::Error::last_os_error())));
    }
    Ok((u64::from_le_bytes(payload), unsafe { OwnedFd::from_raw_fd(c.fd) }))
}

/// This rank's handle channel: a listening abstract socket, bound before the first exchange.
pub(super) struct Channel {
    listener: UnixListener,
    tag: String,
}

impl Channel {
    pub(super) fn open(rdv: &Rendezvous, rdv_tag: &str) -> Result<Channel> {
        let addr = SocketAddr::from_abstract_name(channel_name(rdv_tag, rdv.rank).as_bytes()).map_err(|e| err(format!("socket name: {e}")))?;
        let listener = UnixListener::bind_addr(&addr).map_err(|e| err(format!("bind the handle channel: {e}")))?;
        Ok(Channel { listener, tag: rdv_tag.to_string() })
    }

    fn connect(&self, rank: usize, deadline: Duration) -> Result<UnixStream> {
        let addr = SocketAddr::from_abstract_name(channel_name(&self.tag, rank).as_bytes()).map_err(|e| err(format!("socket name: {e}")))?;
        let start = Instant::now();
        loop {
            match UnixStream::connect_addr(&addr) {
                Ok(s) => return Ok(s),
                Err(e) if start.elapsed() > deadline => return Err(err(format!("connect to rank {rank}'s handle channel: {e}"))),
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    }

    /// Sends `fd` (tagged `what` and this rank) to every rank in `to`.
    fn send_to(&self, to: &[usize], me: usize, what: u64, fd: RawFd) -> Result<()> {
        for &r in to {
            let mut s = self.connect(r, Duration::from_secs(120))?;
            send_fd(&s, (what << 8) | me as u64, fd)?;
            // Wait for the receiver to close its end, so the descriptor is in its process before ours goes.
            let mut b = [0u8; 1];
            let _ = s.read(&mut b);
            let _ = s.flush();
        }
        Ok(())
    }

    /// Accepts `n` descriptors tagged `what`; returns them by sending rank.
    fn receive(&self, n: usize, what: u64) -> Result<Vec<(usize, OwnedFd)>> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let (s, _) = self.listener.accept().map_err(|e| err(format!("accept on the handle channel: {e}")))?;
            let (tag, fd) = recv_fd(&s)?;
            if tag >> 8 != what {
                return Err(err(format!("the handle channel got message {} while waiting for {what}", tag >> 8)));
            }
            out.push(((tag & 0xff) as usize, fd));
            drop(s);
        }
        Ok(out)
    }
}

/// Builds the symmetric allocation of `bytes` on every rank of `rdv` (this rank's part on `device`), maps
/// every peer's, creates the multicast object (rank 0), adds every device, binds every rank's allocation and
/// maps the multicast range. `zero` zeroes this rank's allocation (stream ordered; the caller synchronizes
/// before the barrier that follows).
pub(super) fn build_symmetric(v: &Vmm, rdv: &Rendezvous, device: i32, bytes: usize, zero: &mut dyn FnMut(DevPtr, usize) -> Result<()>) -> Result<Symmetric> {
    let (rank, world) = (rdv.rank, rdv.world);
    let mut cu_dev = 0;
    v.ok(unsafe { (v.device_get)(&mut cu_dev, device) }, "cuDeviceGet")?;
    let mut mc_ok = 0;
    v.ok(unsafe { (v.attribute)(&mut mc_ok, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, cu_dev) }, "cuDeviceGetAttribute(multicast)")?;
    if mc_ok == 0 {
        return Err(err("the device has no multicast support; the competitor's log shows multicast = True"));
    }
    let prop = MemAllocProp {
        ty: CU_MEM_ALLOCATION_TYPE_PINNED,
        handle_types: CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
        loc_type: CU_MEM_LOCATION_TYPE_DEVICE,
        loc_id: device,
        win32: std::ptr::null_mut(),
        compression: 0,
        rdma: 0,
        usage: 0,
        reserved: [0; 4],
    };
    let mut gran = 0usize;
    v.ok(unsafe { (v.granularity)(&mut gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) }, "cuMemGetAllocationGranularity")?;
    let mut mcp = McProp { num_devices: world as u32, size: bytes, handle_types: CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR as u64, flags: 0 };
    let mut mc_gran = 0usize;
    v.ok(unsafe { (v.mc_granularity)(&mut mc_gran, &mcp, CU_MULTICAST_GRANULARITY_MINIMUM) }, "cuMulticastGetGranularity")?;
    let size = round_up(bytes, gran.max(mc_gran).max(1));
    mcp.size = size;
    // This rank's allocation, mapped and zeroed.
    let mut local = 0u64;
    v.ok(unsafe { (v.create)(&mut local, size, &prop, 0) }, "cuMemCreate")?;
    let access = MemAccessDesc { loc_type: CU_MEM_LOCATION_TYPE_DEVICE, loc_id: device, flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
    let map = |handle: u64| -> Result<DevPtr> {
        let mut va = 0u64;
        v.ok(unsafe { (v.reserve)(&mut va, size, gran.max(mc_gran), 0, 0) }, "cuMemAddressReserve")?;
        v.ok(unsafe { (v.map)(va, size, 0, handle, 0) }, "cuMemMap")?;
        v.ok(unsafe { (v.set_access)(va, size, &access, 1) }, "cuMemSetAccess")?;
        Ok(va)
    };
    let mine = map(local)?;
    zero(mine, size)?;
    let mut fd: i32 = -1;
    v.ok(unsafe { (v.export)(&mut fd as *mut i32 as *mut c_void, local, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) }, "cuMemExportToShareableHandle")?;
    let own_fd = unsafe { OwnedFd::from_raw_fd(fd) };
    // Every rank's handle to every other rank.
    let tag = rdv_tag(rdv);
    let ch = Channel::open(rdv, &tag)?;
    rdv.barrier("symmchannel")?;
    let others: Vec<usize> = (0..world).filter(|&r| r != rank).collect();
    let mut peers = vec![0u64; world];
    peers[rank] = mine;
    // Ranks in turn: rank s sends while the others receive (no rank blocks on a peer that is sending too).
    for s in 0..world {
        if s == rank {
            ch.send_to(&others, rank, 1, own_fd.as_raw_fd())?;
        } else {
            let got = ch.receive(1, 1)?;
            let (from, pfd) = got.into_iter().next().ok_or_else(|| err("no handle received"))?;
            if from != s {
                return Err(err(format!("expected rank {s}'s handle, got rank {from}'s")));
            }
            let mut h = 0u64;
            v.ok(unsafe { (v.import)(&mut h, pfd.as_raw_fd() as usize as *mut c_void, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) }, "cuMemImportFromShareableHandle")?;
            peers[s] = map(h)?;
        }
        rdv.barrier(&format!("symmpeer{s}"))?;
    }
    // The multicast object: rank 0 creates and shares it; every rank adds its device, then binds.
    let mut mc = 0u64;
    if rank == 0 {
        v.ok(unsafe { (v.mc_create)(&mut mc, &mcp) }, "cuMulticastCreate")?;
        let mut mfd: i32 = -1;
        v.ok(unsafe { (v.export)(&mut mfd as *mut i32 as *mut c_void, mc, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) }, "cuMemExportToShareableHandle (multicast)")?;
        let mfd = unsafe { OwnedFd::from_raw_fd(mfd) };
        ch.send_to(&others, rank, 2, mfd.as_raw_fd())?;
    } else {
        let got = ch.receive(1, 2)?;
        let (from, mfd) = got.into_iter().next().ok_or_else(|| err("no multicast handle received"))?;
        if from != 0 {
            return Err(err(format!("the multicast handle came from rank {from}")));
        }
        v.ok(unsafe { (v.import)(&mut mc, mfd.as_raw_fd() as usize as *mut c_void, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) }, "cuMemImportFromShareableHandle (multicast)")?;
    }
    v.ok(unsafe { (v.mc_add_device)(mc, cu_dev) }, "cuMulticastAddDevice")?;
    rdv.barrier("symmmcadd")?;
    v.ok(unsafe { (v.mc_bind)(mc, 0, local, 0, size, 0) }, "cuMulticastBindMem")?;
    rdv.barrier("symmmcbind")?;
    let multicast = map(mc)?;
    drop(own_fd);
    Ok(Symmetric { peers, multicast, bytes, mapped_bytes: size, granularity: gran, mc_granularity: mc_gran })
}

/// A short tag unique to the rendezvous directory (the abstract socket names of one run).
fn rdv_tag(rdv: &Rendezvous) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in rdv.dir().to_string_lossy().bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{h:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_structs_match_cuda_h() {
        assert_eq!(std::mem::size_of::<MemAllocProp>(), 32);
        assert_eq!(std::mem::size_of::<MemAccessDesc>(), 12);
        assert_eq!(std::mem::size_of::<McProp>(), 32);
        assert_eq!(std::mem::offset_of!(McProp, size), 8);
        assert_eq!(std::mem::size_of::<MsgHdr>(), 56);
        assert_eq!(std::mem::size_of::<CmsgFd>(), 24);
    }

    #[test]
    fn a_descriptor_crosses_the_channel_with_its_tag() {
        let dir = std::env::temp_dir().join(format!("mimo26f-s4-ch-{}", std::process::id()));
        let a = Rendezvous::new(&dir, 0, 2, Duration::from_secs(10)).unwrap();
        let b = Rendezvous::new(&dir, 1, 2, Duration::from_secs(10)).unwrap();
        let tag = rdv_tag(&a);
        let (ca, cb) = (Channel::open(&a, &tag).unwrap(), Channel::open(&b, &tag).unwrap());
        let file = std::fs::File::open("/proc/self/exe").unwrap();
        let t = std::thread::spawn(move || cb.receive(1, 7).unwrap());
        ca.send_to(&[1], 0, 7, file.as_raw_fd()).unwrap();
        let got = t.join().unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, 0);
        let p = std::fs::read_link(format!("/proc/self/fd/{}", got[0].1.as_raw_fd())).unwrap();
        assert_eq!(p, std::fs::read_link("/proc/self/exe").unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
