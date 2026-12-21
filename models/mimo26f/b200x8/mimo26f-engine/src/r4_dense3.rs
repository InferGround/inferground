//! Native3 Rust projection qualified through full-byte and stream replay in broker job 8901.
use crate::{Error, Result};
use mimo26f_kernels::fp8_layout::Fp8ScaleFmt;
use mimo26f_kernels::mimo26f::{act_quant, r4_group_rows};
use mimo26f_kernels::{current_device_index, set_device, DeviceBuf, Event, Stream};
use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::rc::Rc;
use std::thread::ThreadId;

use crate::r4_dense::DENSE_LIMIT;
const M1_SCRATCH: usize = 28672 * 2;
const SCRATCH: usize = 3 * 28672 * 2;
const Q_BYTES: usize = 3 * 16384;
const SA_BYTES: usize = 3 * 128 * 4;
const OWNED_BYTES: usize = SCRATCH + Q_BYTES + 2 * SA_BYTES;
const LIBRARY: &str =
    "r4tj-cold-native3-b4b0c5a423a8aa5e466524dace1dfd7093b20c3d16cb8f8f8e74d46b69b72aef.so";
const SHAPES: [(u32, u32); 10] = [
    (128, 6144),
    (576, 6144),
    (2048, 6144),
    (4096, 2048),
    (6144, 2048),
    (6144, 12288),
    (6144, 16384),
    (12288, 6144),
    (16384, 2048),
    (28672, 512),
];

fn error(message: impl AsRef<str>) -> Error {
    Error::new(format!("r4-dense3: {}", message.as_ref()))
}
fn kernel<T, E: std::fmt::Display>(value: std::result::Result<T, E>) -> Result<T> {
    value.map_err(|e| error(e.to_string()))
}

pub(crate) fn enabled(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(error("IG_MIMO26F_R4_CUTLASS_DENSE3 must be 0 or 1")),
    }
}
fn shape(rows: u32, n: u32, k: u32) -> Result<usize> {
    if rows != 3 {
        return Err(error("this adapter requires exactly three rows"));
    }
    SHAPES
        .iter()
        .position(|&pair| pair == (n, k))
        .ok_or_else(|| error("projection is outside the qualified checkpoint geometry"))
}

#[derive(Clone, Debug)]
pub(crate) struct Config {
    library: PathBuf,
}
impl Config {
    pub fn from_env() -> Result<Option<Self>> {
        let requested = match std::env::var("IG_MIMO26F_R4_CUTLASS_DENSE3") {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(_) => return Err(error("dense opt-in value must be Unicode")),
        };
        if !enabled(requested.as_deref())? {
            return Ok(None);
        }
        if crate::r4_dense::Config::from_env()?.is_none() {
            return Err(error(
                "prepared M1 dense mode and its original-budget reserve are required",
            ));
        }
        let library = PathBuf::from(
            std::env::var_os("IG_MIMO26F_R4_DENSE3_LIBRARY")
                .ok_or_else(|| error("qualified dense library path required"))?,
        );
        Self::path(&library)?;
        Ok(Some(Self { library }))
    }
    fn path(path: &Path) -> Result<()> {
        if !path.is_absolute()
            || path.file_name().and_then(|s| s.to_str()) != Some(LIBRARY)
            || path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(error(
                "absolute path of the qualified dense library required",
            ));
        }
        Ok(())
    }
}

type Create = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type Call = unsafe extern "C" fn(*mut c_void) -> i32;
type Bytes = unsafe extern "C" fn(*mut c_void) -> usize;
type Geometry = unsafe extern "C" fn(i32, i32, i32) -> i32;
type LastError = unsafe extern "C" fn() -> *const c_char;
type Version = unsafe extern "C" fn() -> i32;
type Count = unsafe extern "C" fn(*mut c_void) -> u64;
type Enqueue = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    i32,
    *const c_void,
    usize,
    *const c_void,
    usize,
    *const f32,
    usize,
    *const f32,
    usize,
    *mut f32,
    usize,
    *mut c_void,
    usize,
    *mut c_void,
) -> i32;

#[cfg(target_os = "linux")]
#[link(name = "dl")]
extern "C" {
    fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
    fn dlerror() -> *const c_char;
}
struct Module(NonNull<c_void>);
impl Module {
    #[cfg(target_os = "linux")]
    fn open(path: &Path) -> Result<Self> {
        Config::path(path)?;
        let metadata = std::fs::symlink_metadata(path).map_err(|e| error(e.to_string()))?;
        if !metadata.file_type().is_file() || metadata.len() != 1180800 {
            return Err(error(
                "qualified dense library extent or file type mismatch",
            ));
        }
        let path = CString::new(
            path.to_str()
                .ok_or_else(|| error("library path must be UTF-8"))?,
        )
        .map_err(|_| error("NUL in library path"))?;
        NonNull::new(unsafe { dlopen(path.as_ptr(), 2) })
            .map(Self)
            .ok_or_else(|| error(Self::diagnostic()))
    }
    #[cfg(not(target_os = "linux"))]
    fn open(_path: &Path) -> Result<Self> {
        Err(error("qualified dense backend requires Linux"))
    }
    #[cfg(target_os = "linux")]
    fn diagnostic() -> String {
        let raw = unsafe { dlerror() };
        if raw.is_null() {
            "dynamic library operation failed".into()
        } else {
            unsafe { CStr::from_ptr(raw) }
                .to_string_lossy()
                .into_owned()
        }
    }
    #[cfg(target_os = "linux")]
    fn symbol(&self, name: &'static [u8]) -> Result<*mut c_void> {
        let name =
            CStr::from_bytes_with_nul(name).map_err(|_| error("invalid static symbol name"))?;
        unsafe {
            dlerror();
        }
        NonNull::new(unsafe { dlsym(self.0.as_ptr(), name.as_ptr()) })
            .map(NonNull::as_ptr)
            .ok_or_else(|| error(Self::diagnostic()))
    }
    #[cfg(not(target_os = "linux"))]
    fn symbol(&self, _name: &'static [u8]) -> Result<*mut c_void> {
        Err(error("dynamic symbols require Linux"))
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if unsafe { dlclose(self.0.as_ptr()) } != 0 {
            eprintln!("r4-dense3: drained module could not be unloaded");
        }
    }
}
struct Library {
    _module: Module,
    create: Create,
    enqueue: Enqueue,
    finish: Call,
    destroy: Call,
    bytes: Bytes,
    last_error: LastError,
    pack_launches: Count,
    gemm_launches: Count,
    launches: Count,
}
impl Library {
    fn open(path: &Path) -> Result<Rc<Self>> {
        let module = Module::open(path)?;
        macro_rules! symbol {
            ($name:literal,$ty:ty) => {
                unsafe {
                    std::mem::transmute::<*mut c_void, $ty>(
                        module.symbol(concat!($name, "\0").as_bytes())?,
                    )
                }
            };
        }
        let create = symbol!("mimo26f_r4_dense3_create", Create);
        let enqueue = symbol!("mimo26f_r4_dense3_enqueue_native3", Enqueue);
        let finish = symbol!("mimo26f_r4_dense3_finish", Call);
        let destroy = symbol!("mimo26f_r4_dense3_destroy", Call);
        let bytes = symbol!("mimo26f_r4_dense3_bytes", Bytes);
        let last_error = symbol!("mimo26f_r4_dense3_error", LastError);
        let geometry = symbol!("mimo26f_r4_dense3_geometry", Geometry);
        let version = symbol!("mimo26f_r4_dense3_api_version", Version);
        if unsafe { version() } != 3 {
            return Err(error("native3 C ABI version mismatch"));
        }
        let pack_launches = symbol!("mimo26f_r4_dense3_pack_launches", Count);
        let gemm_launches = symbol!("mimo26f_r4_dense3_gemm_launches", Count);
        let launches = symbol!("mimo26f_r4_dense3_launches", Count);
        for (n, k) in SHAPES {
            if unsafe { geometry(3, n as i32, k as i32) } != 0 {
                return Err(error(
                    "qualified geometry symbol disagrees with the frozen inventory",
                ));
            }
        }
        if unsafe { geometry(8, 2048, 6144) } == 0 {
            return Err(error("library unexpectedly admits an unqualified batch"));
        }
        Ok(Rc::new(Self {
            _module: module,
            create,
            enqueue,
            finish,
            destroy,
            bytes,
            last_error,
            pack_launches,
            gemm_launches,
            launches,
        }))
    }
    fn failure(&self) -> Error {
        let raw = unsafe { (self.last_error)() };
        error(if raw.is_null() {
            "qualified dense C ABI returned an error".into()
        } else {
            unsafe { CStr::from_ptr(raw) }
                .to_string_lossy()
                .into_owned()
        })
    }
    fn check(&self, status: i32) -> Result<()> {
        if status == 0 {
            Ok(())
        } else {
            Err(self.failure())
        }
    }
}
struct Context {
    raw: NonNull<c_void>,
    library: Rc<Library>,
    owner: i32,
}
impl Context {
    fn new(library: Rc<Library>, owner: i32) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        library.check(unsafe { (library.create)(&mut raw) })?;
        let raw = NonNull::new(raw).ok_or_else(|| error("qualified dense create returned null"))?;
        let context = Self {
            raw,
            library,
            owner,
        };
        if unsafe { (context.library.bytes)(raw.as_ptr()) } != 0 {
            return Err(error(
                "qualified dense context requires zero device workspace",
            ));
        }
        Ok(context)
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        if set_device(self.owner).is_err()
            || unsafe { (self.library.finish)(self.raw.as_ptr()) } != 0
            || unsafe { (self.library.destroy)(self.raw.as_ptr()) } != 0
        {
            eprintln!("r4-dense3: context destruction could not prove a complete drain");
            std::process::abort();
        }
    }
}

struct Backend {
    context: Context,
    scratch: DeviceBuf,
    q: DeviceBuf,
    sa: DeviceBuf,
    packed: DeviceBuf,
    last_k: Option<u32>,
    reader: Rc<Event>,
    drain: Rc<Event>,
    owner: i32,
    thread: ThreadId,
    path: PathBuf,
    pending: bool,
    poisoned: bool,
    calls: [u64; 10],
}
impl Backend {
    fn new(config: &Config, owner: i32) -> Result<Self> {
        if mimo26f_kernels::is_stub_build() {
            return Err(error("CUDA build required"));
        }
        let context = Context::new(Library::open(&config.library)?, owner)?;
        let scratch = kernel(DeviceBuf::alloc(SCRATCH))?;
        let q = kernel(DeviceBuf::alloc(Q_BYTES))?;
        let sa = kernel(DeviceBuf::alloc(SA_BYTES))?;
        let packed = kernel(DeviceBuf::alloc(SA_BYTES))?;
        if scratch.bytes() + q.bytes() + sa.bytes() + packed.bytes() + M1_SCRATCH > DENSE_LIMIT {
            return Err(error(
                "dense explicit storage exceeds its original-budget partition",
            ));
        }
        Ok(Self {
            context,
            scratch,
            q,
            sa,
            packed,
            last_k: None,
            reader: Rc::new(kernel(Event::new_disable_timing())?),
            drain: Rc::new(kernel(Event::new_disable_timing())?),
            owner,
            thread: std::thread::current().id(),
            path: config.library.clone(),
            pending: false,
            poisoned: false,
            calls: [0; 10],
        })
    }
    fn validate(
        &self,
        x: &DeviceBuf,
        weight: &DeviceBuf,
        sb: &DeviceBuf,
        output: &DeviceBuf,
        rows: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        shape(rows, n, k)?;
        for buffer in [x, weight, sb, output] {
            if buffer.device() != self.owner {
                return Err(error("projection buffer has a foreign owner"));
            }
        }
        if x.bytes() < rows as usize * k as usize * 4
            || weight.bytes() < n as usize * k as usize
            || sb.bytes() < n.div_ceil(128) as usize * (k / 128) as usize * 4
            || output.bytes() < rows as usize * n as usize * 4
        {
            return Err(error("projection extent refused before quantization"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        stream: &Stream,
        x: &DeviceBuf,
        weight: &DeviceBuf,
        sb: &DeviceBuf,
        output: &mut DeviceBuf,
        rows: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        let index = shape(rows, n, k)?;
        // This is the original quantizer entry and native row-major F32 scale format.
        kernel(act_quant::act_quant_dynamic_f32(
            stream,
            x,
            &mut self.q,
            &mut self.sa,
            rows,
            k,
            Fp8ScaleFmt::F32,
        ))?;
        let context = &self.context;
        context.library.check(unsafe {
            (context.library.enqueue)(
                context.raw.as_ptr(),
                rows as i32,
                n as i32,
                k as i32,
                self.q.ptr(),
                rows as usize * k as usize,
                weight.ptr(),
                weight.bytes(),
                self.sa.ptr() as *const f32,
                rows as usize * (k / 128) as usize * 4,
                sb.ptr() as *const f32,
                sb.bytes(),
                self.packed.ptr_mut() as *mut f32,
                rows as usize * (k / 128) as usize * 4,
                self.scratch.ptr_mut(),
                rows as usize * n as usize * 2,
                stream.as_raw(),
            )
        })?;
        kernel(r4_group_rows::widen(
            stream,
            &self.scratch,
            output,
            rows as usize * n as usize,
        ))?;
        self.calls[index] = self.calls[index]
            .checked_add(1)
            .ok_or_else(|| error("dense dispatch counter overflow"))?;
        self.last_k = Some(k);
        Ok(())
    }
}
impl Drop for Backend {
    fn drop(&mut self) {
        if set_device(self.owner).is_err() || (self.pending && self.reader.sync().is_err()) {
            eprintln!("r4-dense3: last-reader drain failed with owned storage live");
            std::process::abort();
        }
    }
}
struct RoundGuard<'a> {
    stream: &'a Stream,
    event: Rc<Event>,
    owner: i32,
    armed: bool,
}
impl Drop for RoundGuard<'_> {
    fn drop(&mut self) {
        if self.armed
            && set_device(self.owner)
                .and_then(|_| self.event.record(self.stream))
                .and_then(|_| self.event.sync())
                .is_err()
        {
            eprintln!("r4-dense3: projection drain failed with borrowed storage live");
            std::process::abort();
        }
    }
}
thread_local! { static OWNER:RefCell<Option<Backend>>=const {RefCell::new(None)}; }

pub(crate) fn configure(config: &Config) -> Result<()> {
    if mimo26f_kernels::is_stub_build() {
        return Err(error("CUDA build required for dense preparation"));
    }
    let owner = current_device_index();
    OWNER.with(|slot| {
        let mut slot = slot
            .try_borrow_mut()
            .map_err(|_| error("dense owner is already borrowed"))?;
        if let Some(backend) = slot.as_ref() {
            if backend.owner != owner || backend.path != config.library || backend.poisoned {
                return Err(error("prepared owner identity changed or was poisoned"));
            }
            return Ok(());
        }
        *slot = Some(Backend::new(config, owner)?);
        Ok(())
    })
}

fn eager_stream(stream: &Stream) -> Result<()> {
    if stream.as_raw().is_null()
        || mimo26f_kernels::CaptureGuard::active()
        || kernel(stream.is_capturing())?
    {
        return Err(error(
            "dense projection requires an explicit eager caller stream",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project(
    stream: &Stream,
    weight: &DeviceBuf,
    sb: &DeviceBuf,
    x: &DeviceBuf,
    rows: u32,
    k: u32,
    n: u32,
    output: &mut DeviceBuf,
) -> Result<()> {
    shape(rows, n, k)?;
    eager_stream(stream)?;
    OWNER.with(|slot| {
        let mut slot = slot
            .try_borrow_mut()
            .map_err(|_| error("dense projection is not reentrant"))?;
        let backend = slot
            .as_mut()
            .ok_or_else(|| error("dense backend was not prepared on this owner thread"))?;
        if backend.poisoned
            || backend.owner != current_device_index()
            || backend.thread != std::thread::current().id()
        {
            return Err(error("dense owner mismatch or poisoned projection"));
        }
        backend.validate(x, weight, sb, output, rows, k, n)?;
        backend.poisoned = true;
        let mut guard = RoundGuard {
            stream,
            event: Rc::clone(&backend.drain),
            owner: backend.owner,
            armed: true,
        };
        if backend.pending {
            kernel(stream.wait(&backend.reader))?;
        }
        backend.run(stream, x, weight, sb, output, rows, k, n)?;
        kernel(backend.reader.record(stream))?;
        backend.pending = true;
        backend.poisoned = false;
        guard.armed = false;
        Ok(())
    })
}

/// Complete borrowed inputs and outputs before their caller scope releases them.
pub(crate) fn finish() -> Result<()> {
    OWNER.with(|slot| {
        let mut slot = slot
            .try_borrow_mut()
            .map_err(|_| error("dense finish during a projection"))?;
        let backend = slot
            .as_mut()
            .ok_or_else(|| error("dense owner was not prepared"))?;
        if backend.owner != current_device_index() || backend.thread != std::thread::current().id()
        {
            return Err(error("dense finish on a foreign owner"));
        }
        if backend.pending {
            kernel(backend.reader.sync())?;
        }
        backend
            .context
            .library
            .check(unsafe { (backend.context.library.finish)(backend.context.raw.as_ptr()) })?;
        backend.pending = false;
        Ok(())
    })
}

pub(crate) fn line() -> Result<String> {
    OWNER.with(|slot| {
        let slot = slot.try_borrow().map_err(|_| error("dense witness during projection"))?;
        let b = slot.as_ref().ok_or_else(|| error("no prepared dense owner"))?;
        if b.poisoned { return Err(error("witness for poisoned dense owner")); }
        let library = &b.context.library;
        let pack = unsafe { (library.pack_launches)(b.context.raw.as_ptr()) };
        let gemm = unsafe { (library.gemm_launches)(b.context.raw.as_ptr()) };
        let total = unsafe { (library.launches)(b.context.raw.as_ptr()) };
        let calls = b.calls.iter().sum::<u64>();
        if pack != calls || gemm != calls || total != pack + gemm {
            return Err(error("actual C ABI counters disagree with Rust dispatch"));
        }
        Ok(format!("r4-dense3 kernel=cutlass_sm100_dense_fp8_native3 owner={} calls={} geometry_calls={:?} pack_launches={} gemm_launches={} total_launches={} device_bytes={} q_bytes={} native_scale_bytes={} packed_scale_bytes={} bf16_bytes={} reserved_m1_scratch_bytes={} combined_reserved_bytes={} pinned_bytes=0 limit_bytes={} quality=UNJUDGED",
            b.owner, calls, b.calls, pack, gemm, total, OWNED_BYTES, Q_BYTES, SA_BYTES, SA_BYTES,
            SCRATCH, M1_SCRATCH, OWNED_BYTES + M1_SCRATCH, DENSE_LIMIT))
    })
}

#[cfg(test)]
pub(crate) fn snapshot(k: u32) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    finish()?;
    OWNER.with(|slot| {
        let slot = slot
            .try_borrow()
            .map_err(|_| error("quantizer snapshot during projection"))?;
        let b = slot
            .as_ref()
            .ok_or_else(|| error("no prepared dense owner"))?;
        if b.last_k != Some(k) {
            return Err(error("snapshot geometry differs from last projection"));
        }
        let mut q = vec![0; 3 * k as usize];
        let mut sa = vec![0; 3 * (k / 128) as usize * 4];
        let mut packed = vec![0; sa.len()];
        kernel(b.q.read(0, &mut q))?;
        kernel(b.sa.read(0, &mut sa))?;
        kernel(b.packed.read(0, &mut packed))?;
        Ok((q, sa, packed))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_and_shared_dense_partition_are_bounded() {
        for (n, k) in SHAPES {
            assert!(shape(3, n, k).is_ok());
        }
        for m in [0, 1, 2, 4, 8] {
            assert!(shape(m, 2048, 6144).is_err());
        }
        assert!(shape(3, 999, 6144).is_err());
        assert_eq!(OWNED_BYTES, 224256);
        assert_eq!(OWNED_BYTES + M1_SCRATCH, 281600);
        const {
            assert!(OWNED_BYTES + M1_SCRATCH < DENSE_LIMIT);
        }
    }
    #[test]
    fn selection_and_path_admission_remain_explicit() {
        assert!(!enabled(None).unwrap());
        assert!(!enabled(Some("0")).unwrap());
        assert!(enabled(Some("1")).unwrap());
        for value in ["", "true", "3"] {
            assert!(enabled(Some(value)).is_err());
        }
        assert!(Config::path(&PathBuf::from("/opt/inferground").join(LIBRARY)).is_ok());
        assert!(Config::path(Path::new(LIBRARY)).is_err());
        assert!(Config::path(Path::new("/tmp/unqualified.so")).is_err());
    }
    #[test]
    fn stub_actual_capture_query_refuses_the_projection_stream() {
        if !mimo26f_kernels::is_stub_build() {
            return;
        }
        let stream = Stream::new_nonblocking().unwrap();
        assert!(eager_stream(&stream).is_err());
    }
}
