//! Qualified one-row dense provider, owned only by its prepared attention thread.
use crate::{Error, Result};
use mimo26f_kernels::mimo26f::r4_group_rows;
use mimo26f_kernels::{current_device_index, set_device, DeviceBuf, Event, Stream};
use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::rc::Rc;
use std::thread::ThreadId;

pub(crate) const DENSE_LIMIT: usize = 1024 * 1024;
pub(crate) const GROUPED_LIMIT: usize = 7 * 1024 * 1024;
const SCRATCH: usize = 28672 * 2;
const LIBRARY: &str =
    "r4mz-dense-persistent-dad03c57dea4c2425b192c0c7639938b6c2339be03334fadfce3d739c8dfbf7f.so";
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
    Error::new(format!("r4-dense: {}", message.as_ref()))
}
fn kernel<T, E: std::fmt::Display>(value: std::result::Result<T, E>) -> Result<T> {
    value.map_err(|e| error(e.to_string()))
}

pub(crate) fn enabled(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(error("IG_MIMO26F_R4_CUTLASS_DENSE must be 0 or 1")),
    }
}
fn shape(rows: u32, n: u32, k: u32) -> Result<usize> {
    if rows != 1 {
        return Err(error("only one row is qualified"));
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
        let requested = match std::env::var("IG_MIMO26F_R4_CUTLASS_DENSE") {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(_) => return Err(error("dense opt-in value must be Unicode")),
        };
        if !enabled(requested.as_deref())? {
            return Ok(None);
        }
        if crate::r4_grouped_moe::Config::from_env()?.is_none() {
            return Err(error(
                "qualified grouped mode and its original-budget reserve are required",
            ));
        }
        let library = PathBuf::from(
            std::env::var_os("IG_MIMO26F_R4_DENSE_LIBRARY")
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
        if !metadata.file_type().is_file() || metadata.len() != 1158704 {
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
            eprintln!("r4-dense: drained module could not be unloaded");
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
        let create = symbol!("mimo26f_r4_dense_create", Create);
        let enqueue = symbol!("mimo26f_r4_dense_enqueue", Enqueue);
        let finish = symbol!("mimo26f_r4_dense_finish", Call);
        let destroy = symbol!("mimo26f_r4_dense_destroy", Call);
        let bytes = symbol!("mimo26f_r4_dense_bytes", Bytes);
        let last_error = symbol!("mimo26f_r4_dense_error", LastError);
        let geometry = symbol!("mimo26f_r4_dense_geometry", Geometry);
        for (n, k) in SHAPES {
            if unsafe { geometry(1, n as i32, k as i32) } != 0 {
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
            eprintln!("r4-dense: context destruction could not prove a complete drain");
            std::process::abort();
        }
    }
}

pub(crate) struct Backend {
    context: Context,
    scratch: DeviceBuf,
    reader: Rc<Event>,
    drain: Rc<Event>,
    owner: i32,
    thread: ThreadId,
    path: PathBuf,
    pending: bool,
    poisoned: bool,
    calls: [u64; 10],
    host_profile:bool,submit_ns:u64,widen_ns:u64,
}
impl Backend {
    fn new(config: &Config, owner: i32) -> Result<Self> {
        if mimo26f_kernels::is_stub_build() {
            return Err(error("CUDA build required"));
        }
        let context = Context::new(Library::open(&config.library)?, owner)?;
        let scratch = kernel(DeviceBuf::alloc(SCRATCH))?;
        if scratch.bytes() > DENSE_LIMIT {
            return Err(error(
                "dense explicit storage exceeds its original-budget partition",
            ));
        }
        Ok(Self {
            context,
            scratch,
            reader: Rc::new(kernel(Event::new_disable_timing())?),
            drain: Rc::new(kernel(Event::new_disable_timing())?),
            owner,
            thread: std::thread::current().id(),
            path: config.library.clone(),
            pending: false,
            poisoned: false,
            calls: [0; 10],
            host_profile:crate::r4_grouped_moe::expert_graphs::host_profile_requested()?,submit_ns:0,widen_ns:0,
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        stream: &Stream,
        q: &DeviceBuf,
        sa: &DeviceBuf,
        weight: &DeviceBuf,
        sb: &DeviceBuf,
        output: &mut DeviceBuf,
        rows: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        let index = shape(rows, n, k)?;
        for buffer in [q, sa, weight, sb, &*output] {
            if buffer.device() != self.owner {
                return Err(error("projection buffer has a foreign owner"));
            }
        }
        let context = &self.context;
        let submitted=self.host_profile.then(std::time::Instant::now);
        context.library.check(unsafe {
            (context.library.enqueue)(
                context.raw.as_ptr(),
                rows as i32,
                n as i32,
                k as i32,
                q.ptr(),
                q.bytes(),
                weight.ptr(),
                weight.bytes(),
                sa.ptr() as *const f32,
                sa.bytes(),
                sb.ptr() as *const f32,
                sb.bytes(),
                self.scratch.ptr_mut(),
                self.scratch.bytes(),
                stream.as_raw(),
            )
        })?;
        self.submit_ns=self.submit_ns.saturating_add(crate::r4_grouped_moe::expert_graphs::elapsed_ns(submitted));
        let widened=self.host_profile.then(std::time::Instant::now);
        kernel(r4_group_rows::widen(
            stream,
            &self.scratch,
            output,
            n as usize,
        ))?;
        self.widen_ns=self.widen_ns.saturating_add(crate::r4_grouped_moe::expert_graphs::elapsed_ns(widened));
        self.calls[index] = self.calls[index]
            .checked_add(1)
            .ok_or_else(|| error("dense dispatch counter overflow"))?;
        Ok(())
    }
}
impl Drop for Backend {
    fn drop(&mut self) {
        if set_device(self.owner).is_err() || (self.pending && self.reader.sync().is_err()) {
            eprintln!("r4-dense: last-reader drain failed with owned storage live");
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
            eprintln!("r4-dense: projection drain failed with borrowed storage live");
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

pub(crate) fn projection<T>(
    stream: &Stream,
    rows: u32,
    n: u32,
    k: u32,
    f: impl FnOnce(&mut Backend) -> Result<T>,
) -> Result<T> {
    shape(rows, n, k)?;
    if stream.as_raw().is_null()
        || mimo26f_kernels::CaptureGuard::active()
        || kernel(stream.is_capturing())?
    {
        return Err(error(
            "dense projection requires an explicit eager caller stream",
        ));
    }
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
        let result = f(backend)?;
        kernel(backend.reader.record(stream))?;
        backend.pending = true;
        backend.poisoned = false;
        guard.armed = false;
        Ok(result)
    })
}

pub(crate) fn line() -> Result<String> {
    OWNER.with(|slot| {
        let slot=slot.try_borrow().map_err(|_|error("dense witness requested during a projection"))?;
        let b=slot.as_ref().ok_or_else(||error("no prepared dense owner for this witness"))?;
        let line=format!("r4-dense kernel=cutlass_sm100_dense_fp8 owner={} calls={} geometry_calls={:?} device_bytes={} pinned_bytes=0 limit_bytes={} quality=UNJUDGED",
            b.owner,b.calls.iter().sum::<u64>(),b.calls,b.scratch.bytes(),DENSE_LIMIT);
        Ok(if b.host_profile {format!("{line} host_submit_wall_ns={} host_widen_submit_wall_ns={} host_profile_gpu_api_calls_added=0 host_profile_includes_driver_wait=1",b.submit_ns,b.widen_ns)}else{line})
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frozen_geometry_and_old_budget_partition_are_explicit() {
        for (n, k) in SHAPES {
            assert!(shape(1, n, k).is_ok());
        }
        for (m, n, k) in [
            (0, 2048, 6144),
            (8, 2048, 6144),
            (1, 999, 6144),
            (1, 576, 6143),
        ] {
            assert!(shape(m, n, k).is_err());
        }
        assert_eq!(SCRATCH, 57344);
        const {
            assert!(SCRATCH < DENSE_LIMIT);
        };
        assert_eq!(DENSE_LIMIT + GROUPED_LIMIT, crate::r4_grouped_moe::RESERVE);
        const {
            assert!(6819840 + 22272 < GROUPED_LIMIT);
        };
    }
    #[test]
    fn stub_capture_admission_precedes_the_quantizer_callback() {
        if !mimo26f_kernels::is_stub_build() {
            return;
        }
        let stream = Stream::new_nonblocking().unwrap();
        let called = std::cell::Cell::new(false);
        let result = projection(&stream, 1, 2048, 6144, |_| {
            called.set(true);
            Ok(())
        });
        assert!(result.is_err());
        assert!(!called.get());
    }

    #[test]
    fn opt_in_and_qualified_file_identity_refuse_unrecognized_inputs() {
        assert!(!enabled(None).unwrap());
        assert!(!enabled(Some("0")).unwrap());
        assert!(enabled(Some("1")).unwrap());
        for value in ["", "true", "2"] {
            assert!(enabled(Some(value)).is_err());
        }
        assert!(Config::path(&PathBuf::from("/opt/inferground").join(LIBRARY)).is_ok());
        assert!(Config::path(Path::new(LIBRARY)).is_err());
        assert!(Config::path(Path::new("/tmp/unqualified.so")).is_err());
        assert!(Config::path(&PathBuf::from("/tmp/../tmp").join(LIBRARY)).is_err());
    }
}
