//! The S3 part of the CUDA device: the decode CUDA graphs of the device, one per graph key (a decode batch
//! size; key 1 is S3's and S4's only graph), each captured on the device's non-blocking stream in global
//! capture mode, as `torch.cuda.graph` captures on a torch pool stream, and replayed on it; the arena that
//! every allocation made during a capture comes from (so the graph's addresses stay valid for every
//! replay; the graphs share it from its start, as SGLang's graphs share one memory pool, since replays never
//! overlap and no graph reads what another left there), and the CuTe DSL TGV o_proj of SGLang's tactic 18
//! through the C ABI of its export header (three `{data, int32 shapes[3], int64 strides[2]}` tensors and
//! the stream).
//!
//! [`load_s3`] opens and resolves everything with no CUDA call (the CPU pre-flight runs it): the graph entry
//! points of the CUDA runtime the engine links, and the TGV library's module init, module load and launcher.

use std::ffi::c_void;
use std::path::Path;

use mimo26f_kernels::host::DeviceBuf;

use super::cuda::{err, sym, CudaDevice};
use super::kit::{file_sha256, Kit};
use super::DevPtr;
use crate::mimo::layer0::{HIDDEN, Q_HEADS, V_DIM};
use crate::Result;

macro_rules! bind {
    ($h:expr, $name:literal, $ty:ty) => {
        unsafe { std::mem::transmute::<*mut c_void, $ty>(sym($h, concat!($name, "\0").as_bytes())?) }
    };
}

use super::streams::CAPTURE_MODE_GLOBAL;
/// `cudaStreamCaptureStatusActive`.
const CAPTURE_STATUS_ACTIVE: i32 = 1;
/// Bytes of the capture arena (every allocation made while capturing; a decode step of batch size 1 needs
/// a few MiB per layer at most).
pub const CAPTURE_ARENA_BYTES: usize = 1 << 30;

type BeginCapture = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type EndCapture = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type IsCapturing = unsafe extern "C" fn(*mut c_void, *mut i32) -> i32;
type Instantiate = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> i32;
type GraphLaunch = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type GraphDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
type TgvModuleFn = unsafe extern "C" fn(*mut *mut c_void);
type TgvLaunch = unsafe extern "C" fn(*mut *mut c_void, i32);
type RtErrStr = unsafe extern "C" fn(i32) -> *const std::ffi::c_char;

/// One tensor of the TGV C ABI (`mimo26f_tgv_t18_Tensor_{a,b,c}_t`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TgvTensor {
    pub data: *mut c_void,
    pub dynamic_shapes: [i32; 3],
    pub dynamic_strides: [i64; 2],
}

/// The three tensors SGLang's `_to_cute_swap` hands the tactic-18 kernel for `x [m, 8192] @ W[4096, 8192]^T`
/// (kernel A = W as `(1, 4096, 8192)`, K contiguous; kernel B = x transposed `(1, 8192, m)`, K contiguous;
/// kernel C = out transposed `(1, 4096, m)`, N contiguous). Each tensor carries its three extents and the
/// strides of its two non-unit-stride dimensions in dimension order, the values torch's DLPack export of
/// those views holds (`p3-s3-checks.py call-args` derives them on the host from the competitor's code).
pub fn tgv_tensors(x: DevPtr, w: DevPtr, out: DevPtr, m: usize) -> [TgvTensor; 3] {
    let (n, k, m) = (HIDDEN as i64, (Q_HEADS * V_DIM) as i64, m as i64);
    [
        TgvTensor { data: w as *mut c_void, dynamic_shapes: [1, n as i32, k as i32], dynamic_strides: [k, k] },
        TgvTensor { data: x as *mut c_void, dynamic_shapes: [1, k as i32, m as i32], dynamic_strides: [m * k, k] },
        TgvTensor { data: out as *mut c_void, dynamic_shapes: [1, n as i32, m as i32], dynamic_strides: [m * n, n] },
    ]
}

/// Everything S3 resolves at load (no CUDA call).
pub(super) struct S3Loaded {
    begin: BeginCapture,
    end: EndCapture,
    is_capturing: IsCapturing,
    instantiate: Instantiate,
    launch: GraphLaunch,
    graph_destroy: GraphDestroy,
    err_str: RtErrStr,
    tgv_init: TgvModuleFn,
    tgv_load: TgvModuleFn,
    tgv_launch: TgvLaunch,
    pub symbols: usize,
}

/// The S3 runtime of an open device.
#[derive(Default)]
pub(super) struct S3State {
    /// The TGV module handle (`cudaLibrary_t`), loaded on this device.
    library: usize,
    capturing: bool,
    /// The instantiated graphs by key.
    execs: std::collections::BTreeMap<usize, usize>,
    /// The key [`CudaDevice::s3_begin_capture`], [`CudaDevice::s3_end_capture`] and
    /// [`CudaDevice::s3_replay`] act on (0 reads as 1).
    key: usize,
    arena: Option<DeviceBuf>,
    /// The arena's size when it is allocated (at the first capture): [`CAPTURE_ARENA_BYTES`] unless a larger
    /// size was reserved before.
    arena_bytes: usize,
    arena_used: usize,
    /// The bytes the capture took from the arena.
    pub arena_peak: usize,
    pub replays: usize,
}

/// Opens the TGV library and resolves the graph entry points of the CUDA runtime, no CUDA call.
pub(super) fn load_s3(kit: &Kit, open_rec: &mut dyn FnMut(&Path, bool) -> Result<*mut c_void>) -> Result<S3Loaded> {
    let files = kit.s3.as_ref().ok_or_else(|| err("an S3 run needs an S3 kit"))?;
    if file_sha256(&files.tgv.path)? != files.tgv.sha256 {
        return Err(err("the TGV library changed since the kit was verified"));
    }
    let global = std::ptr::null_mut();
    let begin: BeginCapture = bind!(global, "cudaStreamBeginCapture", BeginCapture);
    let end: EndCapture = bind!(global, "cudaStreamEndCapture", EndCapture);
    let is_capturing: IsCapturing = bind!(global, "cudaStreamIsCapturing", IsCapturing);
    let instantiate: Instantiate = bind!(global, "cudaGraphInstantiateWithFlags", Instantiate);
    let launch: GraphLaunch = bind!(global, "cudaGraphLaunch", GraphLaunch);
    let graph_destroy: GraphDestroy = bind!(global, "cudaGraphDestroy", GraphDestroy);
    let err_str: RtErrStr = bind!(global, "cudaGetErrorString", RtErrStr);
    let h = open_rec(&files.tgv.path, false)?;
    let tgv_init: TgvModuleFn = bind!(h, "_mlir_mimo26f_tgv_t18_cuda_init", TgvModuleFn);
    let tgv_load: TgvModuleFn = bind!(h, "_mlir_mimo26f_tgv_t18_cuda_load_to_device", TgvModuleFn);
    let tgv_launch: TgvLaunch = bind!(
        h,
        "_mlir_mimo26f_tgv_t18__mlir_ciface_cutlass__bmm_no_bias_TgvGemmCuteExtKernel_cta64x16x128_2cta1_pdl1_bias0_outbfloat16_Tensorgmemoi64i641_Tensorgmemoi641i64_Tensorgmemoi641i64_FakeStream",
        TgvLaunch
    );
    Ok(S3Loaded { begin, end, is_capturing, instantiate, launch, graph_destroy, err_str, tgv_init, tgv_load, tgv_launch, symbols: 7 + 3 })
}

fn rt_ok(l: &S3Loaded, rc: i32, what: &str) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let s = unsafe { (l.err_str)(rc) };
    let msg = if s.is_null() { String::new() } else { unsafe { std::ffi::CStr::from_ptr(s) }.to_string_lossy().into_owned() };
    Err(err(format!("{what}: CUDA error {rc} {msg}")))
}

/// Device-side S3 setup: the TGV module (`<name>_Kernel_Module_Load` of the export header, for this device
/// only).
pub(super) fn open_s3(l: &S3Loaded, device_id: i32) -> Result<S3State> {
    let mut library: *mut c_void = std::ptr::null_mut();
    let mut library_ptr: *mut *mut c_void = &mut library;
    let mut ret: i32 = 0;
    let mut init_args: [*mut c_void; 2] =
        [&mut library_ptr as *mut *mut *mut c_void as *mut c_void, &mut ret as *mut i32 as *mut c_void];
    unsafe { (l.tgv_init)(init_args.as_mut_ptr()) };
    rt_ok(l, ret, "TGV module init")?;
    let mut device = device_id;
    let mut load_args: [*mut c_void; 3] = [
        &mut library_ptr as *mut *mut *mut c_void as *mut c_void,
        &mut device as *mut i32 as *mut c_void,
        &mut ret as *mut i32 as *mut c_void,
    ];
    unsafe { (l.tgv_load)(load_args.as_mut_ptr()) };
    rt_ok(l, ret, "TGV module load")?;
    if library.is_null() {
        return Err(err("the TGV module init returned no library"));
    }
    Ok(S3State { library: library as usize, ..S3State::default() })
}

impl CudaDevice {
    fn s3_parts(&mut self) -> Result<(&S3Loaded, &mut S3State)> {
        let (l, s) = (self.s3_loaded.as_ref(), self.s3.as_mut());
        match (l, s) {
            (Some(l), Some(s)) => Ok((l, s)),
            _ => Err(err("the kit is not an S3 kit")),
        }
    }

    /// True while this device records its graph.
    pub(super) fn capturing(&self) -> bool {
        self.s3.as_ref().is_some_and(|s| s.capturing)
    }

    /// An allocation from the capture arena (while capturing).
    pub(super) fn arena_alloc(&mut self, bytes: usize) -> Result<DevPtr> {
        let (_, s) = self.s3_parts()?;
        let arena = s.arena.as_mut().ok_or_else(|| err("no capture arena"))?;
        let at = s.arena_used.div_ceil(256) * 256;
        if at + bytes.max(1) > arena.bytes() {
            return Err(err(format!("the capture arena ({} bytes) is exhausted", arena.bytes())));
        }
        s.arena_used = at + bytes.max(1);
        s.arena_peak = s.arena_peak.max(s.arena_used);
        Ok(arena.ptr_mut() as DevPtr + at as u64)
    }

    /// Selects the graph key the next capture or replay acts on.
    pub(super) fn s3_select(&mut self, key: usize) -> Result<()> {
        let (_, s) = self.s3_parts()?;
        if s.capturing {
            return Err(err("select a graph while capturing"));
        }
        if key == 0 {
            return Err(err("graph key 0"));
        }
        s.key = key;
        Ok(())
    }

    pub(super) fn s3_begin_capture(&mut self) -> Result<()> {
        // Every library must still reach the capturing stream (see [`CudaDevice::check_streams`]).
        self.check_streams()?;
        let stream = self.raw_stream();
        let (l, s) = self.s3_parts()?;
        let key = s.key.max(1);
        if s.capturing || s.execs.contains_key(&key) {
            return Err(err(format!("this device already holds its graph of key {key}")));
        }
        if s.arena.is_none() {
            let bytes = s.arena_bytes.max(CAPTURE_ARENA_BYTES);
            s.arena = Some(DeviceBuf::alloc(bytes).map_err(|e| err(format!("capture arena of {bytes} bytes: {e}")))?);
        }
        s.arena_used = 0;
        rt_ok(l, unsafe { (l.begin)(stream, CAPTURE_MODE_GLOBAL) }, "cudaStreamBeginCapture")?;
        s.capturing = true;
        Ok(())
    }

    /// Reserves a capture arena of at least `bytes` (refused once the arena is allocated smaller).
    pub(super) fn s3_reserve_arena(&mut self, bytes: usize) -> Result<()> {
        let (_, s) = self.s3_parts()?;
        match &s.arena {
            Some(a) if a.bytes() < bytes => Err(err(format!("the capture arena is allocated already ({} bytes, {bytes} asked)", a.bytes()))),
            Some(_) => Ok(()),
            None => {
                s.arena_bytes = s.arena_bytes.max(bytes);
                Ok(())
            }
        }
    }

    pub(super) fn s3_end_capture(&mut self) -> Result<()> {
        let stream = self.raw_stream();
        let (l, s) = self.s3_parts()?;
        if !s.capturing {
            return Err(err("end_capture without begin_capture"));
        }
        s.capturing = false;
        let mut graph = std::ptr::null_mut();
        rt_ok(l, unsafe { (l.end)(stream, &mut graph) }, "cudaStreamEndCapture")?;
        if graph.is_null() {
            return Err(err("cudaStreamEndCapture returned no graph"));
        }
        let mut exec = std::ptr::null_mut();
        let r = rt_ok(l, unsafe { (l.instantiate)(&mut exec, graph, 0) }, "cudaGraphInstantiateWithFlags");
        unsafe { (l.graph_destroy)(graph) };
        r?;
        s.execs.insert(s.key.max(1), exec as usize);
        Ok(())
    }

    pub(super) fn s3_replay(&mut self) -> Result<()> {
        let stream = self.raw_stream();
        let (l, s) = self.s3_parts()?;
        let exec = s.execs.get(&s.key.max(1)).copied().unwrap_or(0);
        if s.capturing || exec == 0 {
            return Err(err(format!("no instantiated graph of key {} to replay", s.key.max(1))));
        }
        let mut status = 0;
        rt_ok(l, unsafe { (l.is_capturing)(stream, &mut status) }, "cudaStreamIsCapturing")?;
        if status == CAPTURE_STATUS_ACTIVE {
            return Err(err("replay on a capturing stream"));
        }
        rt_ok(l, unsafe { (l.launch)(exec as *mut c_void, stream) }, "cudaGraphLaunch")?;
        s.replays += 1;
        Ok(())
    }

    pub(super) fn s3_tgv(&mut self, a: DevPtr, w: DevPtr, c: DevPtr, m: usize) -> Result<()> {
        if !(1..=16).contains(&m) {
            return Err(err(format!("the TGV o_proj runs 1..=16 rows, not {m}")));
        }
        let mut stream = self.raw_stream();
        let (l, s) = self.s3_parts()?;
        if s.library == 0 {
            return Err(err("the TGV module is not loaded"));
        }
        let [mut ta, mut tb, mut tc] = tgv_tensors(a, w, c, m);
        let mut ret: i32 = 0;
        let mut args: [*mut c_void; 5] = [
            &mut ta as *mut TgvTensor as *mut c_void,
            &mut tb as *mut TgvTensor as *mut c_void,
            &mut tc as *mut TgvTensor as *mut c_void,
            &mut stream as *mut *mut c_void as *mut c_void,
            &mut ret as *mut i32 as *mut c_void,
        ];
        unsafe { (l.tgv_launch)(args.as_mut_ptr(), 5) };
        rt_ok(l, ret, "TGV launch")
    }

    /// The capture arena's peak use and the replay count (for the run report).
    pub fn graph_stats(&self) -> (usize, usize) {
        self.s3.as_ref().map_or((0, 0), |s| (s.arena_peak, s.replays))
    }

    /// The keys of the instantiated graphs.
    pub fn graph_keys(&self) -> Vec<usize> {
        self.s3.as_ref().map_or(Vec::new(), |s| s.execs.keys().copied().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tgv_tensor_is_the_header_struct() {
        assert_eq!(std::mem::size_of::<TgvTensor>(), 40);
        assert_eq!(std::mem::offset_of!(TgvTensor, dynamic_shapes), 8);
        assert_eq!(std::mem::offset_of!(TgvTensor, dynamic_strides), 24);
    }

    #[test]
    fn tgv_tensors_are_the_competitor_views() {
        // The values torch's DLPack export gives for x [1, 8192], W [4096, 8192], out [1, 4096] after
        // `_to_cute_swap` (layout (2, 1, 1)).
        let [a, b, c] = tgv_tensors(0x100, 0x200, 0x300, 1);
        assert_eq!((a.data as u64, a.dynamic_shapes, a.dynamic_strides), (0x200, [1, 4096, 8192], [8192, 8192]));
        assert_eq!((b.data as u64, b.dynamic_shapes, b.dynamic_strides), (0x100, [1, 8192, 1], [8192, 8192]));
        assert_eq!((c.data as u64, c.dynamic_shapes, c.dynamic_strides), (0x300, [1, 4096, 1], [4096, 4096]));
        let [_, b8, c8] = tgv_tensors(0x100, 0x200, 0x300, 8);
        assert_eq!((b8.dynamic_shapes, b8.dynamic_strides), ([1, 8192, 8], [65536, 8192]));
        assert_eq!((c8.dynamic_shapes, c8.dynamic_strides), ([1, 4096, 8], [32768, 4096]));
    }
}
