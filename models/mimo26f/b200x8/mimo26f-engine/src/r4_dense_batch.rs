//! Explicit borrowed wide projection; no production dispatcher is connected yet.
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

const LIBRARY: &str =
    "r5al-dense-batch64-f304c0f552cece4b709819f4c21fd713206e5bce8557bc19c94cd1246a604cae.so";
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
    Error::new(format!("r4-dense-batch: {}", message.as_ref()))
}
fn kernel<T, E: std::fmt::Display>(value: std::result::Result<T, E>) -> Result<T> {
    value.map_err(|e| error(e.to_string()))
}

pub(crate) fn enabled(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(error("IG_MIMO26F_R4_CUTLASS_DENSE_BATCH must be 0 or 1")),
    }
}
fn shape(rows: u32, n: u32, k: u32) -> Result<usize> {
    if !matches!(rows, 32 | 64) {
        return Err(error("this adapter requires thirty-two or sixty-four rows"));
    }
    SHAPES
        .iter()
        .position(|&pair| pair == (n, k))
        .map(|index| index + if rows == 64 { 10 } else { 0 })
        .ok_or_else(|| error("projection is outside the qualified checkpoint geometry"))
}

#[derive(Clone, Debug)]
pub(crate) struct Config {
    library: PathBuf,
}
impl Config {
    pub fn from_env() -> Result<Option<Self>> {
        let requested = match std::env::var("IG_MIMO26F_R4_CUTLASS_DENSE_BATCH") {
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
            std::env::var_os("IG_MIMO26F_R4_DENSE_BATCH_LIBRARY")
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
        if !metadata.file_type().is_file() || metadata.len() != 1180936 {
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
            eprintln!("r4-dense-batch: drained module could not be unloaded");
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
        let create = symbol!("mimo26f_r4_dense_batch_create", Create);
        let enqueue = symbol!("mimo26f_r4_dense_batch_enqueue_native3", Enqueue);
        let finish = symbol!("mimo26f_r4_dense_batch_finish", Call);
        let destroy = symbol!("mimo26f_r4_dense_batch_destroy", Call);
        let bytes = symbol!("mimo26f_r4_dense_batch_bytes", Bytes);
        let last_error = symbol!("mimo26f_r4_dense_batch_error", LastError);
        let geometry = symbol!("mimo26f_r4_dense_batch_geometry", Geometry);
        let version = symbol!("mimo26f_r4_dense_batch_api_version", Version);
        if unsafe { version() } != 4 {
            return Err(error("native3 C ABI version mismatch"));
        }
        let pack_launches = symbol!("mimo26f_r4_dense_batch_pack_launches", Count);
        let gemm_launches = symbol!("mimo26f_r4_dense_batch_gemm_launches", Count);
        let launches = symbol!("mimo26f_r4_dense_batch_launches", Count);
        for (rows, n, k) in [1, 3, 32, 64]
            .into_iter()
            .flat_map(|rows| SHAPES.into_iter().map(move |(n, k)| (rows, n, k)))
        {
            if unsafe { geometry(rows, n as i32, k as i32) } != 0 {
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
            eprintln!("r4-dense-batch: context destruction could not prove a complete drain");
            std::process::abort();
        }
    }
}
pub(crate) struct CallerScratch<'a> {
    pub q: &'a mut DeviceBuf,
    pub native_scale: &'a mut DeviceBuf,
    pub packed_scale: &'a mut DeviceBuf,
    pub bf16: &'a mut DeviceBuf,
}

fn extents(rows: u32, n: u32, k: u32) -> Result<[usize; 8]> {
    shape(rows, n, k)?;
    let (m, n, k) = (rows as usize, n as usize, k as usize);
    Ok([
        m * k * 4,
        n * k,
        n.div_ceil(128) * (k / 128) * 4,
        m * n * 4,
        m * k,
        m * (k / 128) * 4,
        m * (k / 128) * 4,
        m * n * 2,
    ])
}

fn intervals(addresses: [usize; 8], sizes: [usize; 8]) -> Result<()> {
    let mut ends = [0; 8];
    for i in 0..8 {
        if addresses[i] == 0 || addresses[i] % 16 != 0 || sizes[i] == 0 {
            return Err(error("borrowed projection pointer or extent refused"));
        }
        ends[i] = addresses[i]
            .checked_add(sizes[i])
            .ok_or_else(|| error("borrowed projection interval overflow"))?;
    }
    for i in 0..8 {
        for j in i + 1..8 {
            if (i >= 3 || j >= 3) && addresses[i] < ends[j] && addresses[j] < ends[i] {
                return Err(error(
                    "borrowed projection write interval aliases another tensor",
                ));
            }
        }
    }
    Ok(())
}

struct Backend {
    context: Context,
    reader: Rc<Event>,
    drain: Rc<Event>,
    owner: i32,
    thread: ThreadId,
    path: PathBuf,
    pending: bool,
    poisoned: bool,
    calls: [u64; 20],
}
impl Backend {
    fn new(config: &Config, owner: i32) -> Result<Self> {
        Ok(Self {
            context: Context::new(Library::open(&config.library)?, owner)?,
            reader: Rc::new(kernel(Event::new_disable_timing())?),
            drain: Rc::new(kernel(Event::new_disable_timing())?),
            owner,
            thread: std::thread::current().id(),
            path: config.library.clone(),
            pending: false,
            poisoned: false,
            calls: [0; 20],
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn validate(
        &self,
        x: &DeviceBuf,
        weight: &DeviceBuf,
        sb: &DeviceBuf,
        output: &DeviceBuf,
        scratch: &CallerScratch<'_>,
        rows: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        let sizes = extents(rows, n, k)?;
        let buffers = [
            x,
            weight,
            sb,
            output,
            &*scratch.q,
            &*scratch.native_scale,
            &*scratch.packed_scale,
            &*scratch.bf16,
        ];
        let mut addresses = [0; 8];
        for (i, buffer) in buffers.into_iter().enumerate() {
            if buffer.device() != self.owner || buffer.bytes() < sizes[i] {
                return Err(error("borrowed projection extent or device mismatch"));
            }
            addresses[i] = buffer.ptr() as usize;
        }
        intervals(addresses, sizes)
    }
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        stream: &Stream,
        x: &DeviceBuf,
        weight: &DeviceBuf,
        sb: &DeviceBuf,
        output: &mut DeviceBuf,
        scratch: &mut CallerScratch<'_>,
        rows: u32,
        k: u32,
        n: u32,
    ) -> Result<()> {
        let index = shape(rows, n, k)?;
        kernel(act_quant::act_quant_dynamic_f32(
            stream,
            x,
            scratch.q,
            scratch.native_scale,
            rows,
            k,
            Fp8ScaleFmt::F32,
        ))?;
        let sizes = extents(rows, n, k)?;
        let context = &self.context;
        context.library.check(unsafe {
            (context.library.enqueue)(
                context.raw.as_ptr(),
                rows as i32,
                n as i32,
                k as i32,
                scratch.q.ptr(),
                sizes[4],
                weight.ptr(),
                sizes[1],
                scratch.native_scale.ptr().cast(),
                sizes[5],
                sb.ptr().cast(),
                sizes[2],
                scratch.packed_scale.ptr_mut().cast(),
                sizes[6],
                scratch.bf16.ptr_mut(),
                sizes[7],
                stream.as_raw(),
            )
        })?;
        kernel(r4_group_rows::widen(
            stream,
            scratch.bf16,
            output,
            rows as usize * n as usize,
        ))?;
        self.calls[index] = self.calls[index]
            .checked_add(1)
            .ok_or_else(|| error("wide dispatch counter overflow"))?;
        Ok(())
    }
}
impl Drop for Backend {
    fn drop(&mut self) {
        if set_device(self.owner).is_err() || (self.pending && self.reader.sync().is_err()) {
            eprintln!("r4-dense-batch: reader drain failed with caller storage required live");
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
            eprintln!("r4-dense-batch: failed projection drain requires all borrowed owners live");
            std::process::abort();
        }
    }
}
thread_local! {static OWNER:RefCell<Option<Backend>>=const {RefCell::new(None)};}

pub(crate) fn configure(config: &Config) -> Result<()> {
    if mimo26f_kernels::is_stub_build() {
        return Err(error("CUDA build required for wide dense preparation"));
    }
    let owner = current_device_index();
    OWNER.with(|slot| {
        let mut slot = slot
            .try_borrow_mut()
            .map_err(|_| error("wide owner is already borrowed"))?;
        if let Some(backend) = slot.as_ref() {
            if backend.owner != owner
                || backend.path != config.library
                || backend.poisoned
                || backend.thread != std::thread::current().id()
            {
                return Err(error("wide owner identity changed or was poisoned"));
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
            "wide projection requires an explicit eager caller stream",
        ));
    }
    Ok(())
}

/// Caller-owned tensors must remain live until finish or a covering full-stream drain.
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
    scratch: &mut CallerScratch<'_>,
) -> Result<()> {
    shape(rows, n, k)?;
    eager_stream(stream)?;
    OWNER.with(|slot| {
        let mut slot = slot
            .try_borrow_mut()
            .map_err(|_| error("wide projection is not reentrant"))?;
        let backend = slot
            .as_mut()
            .ok_or_else(|| error("wide owner was not cold-prepared"))?;
        if backend.poisoned
            || backend.owner != current_device_index()
            || backend.thread != std::thread::current().id()
        {
            return Err(error("wide projection owner mismatch or poisoned context"));
        }
        backend.validate(x, weight, sb, output, scratch, rows, k, n)?;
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
        backend.run(stream, x, weight, sb, output, scratch, rows, k, n)?;
        kernel(backend.reader.record(stream))?;
        backend.pending = true;
        backend.poisoned = false;
        guard.armed = false;
        Ok(())
    })
}

pub(crate) fn finish() -> Result<()> {
    OWNER.with(|slot| {
        let mut slot = slot
            .try_borrow_mut()
            .map_err(|_| error("wide finish during projection"))?;
        let b = slot
            .as_mut()
            .ok_or_else(|| error("wide owner was not prepared"))?;
        if b.owner != current_device_index() || b.thread != std::thread::current().id() {
            return Err(error("wide finish on foreign owner"));
        }
        if b.pending {
            kernel(b.reader.sync())?;
        }
        b.context
            .library
            .check(unsafe { (b.context.library.finish)(b.context.raw.as_ptr()) })?;
        b.pending = false;
        Ok(())
    })
}

pub(crate) fn line() -> Result<String> {
    OWNER.with(|slot| {
        let slot=slot.try_borrow().map_err(|_|error("wide witness during projection"))?;
        let b=slot.as_ref().ok_or_else(||error("wide owner was not prepared"))?;
        if b.poisoned{return Err(error("wide witness for poisoned owner"));}
        let library=&b.context.library;let raw=b.context.raw.as_ptr();
        let pack=unsafe {(library.pack_launches)(raw)};let gemm=unsafe {(library.gemm_launches)(raw)};
        let total=unsafe {(library.launches)(raw)};let calls=b.calls.iter().sum::<u64>();
        if pack!=calls || gemm!=calls || total!=pack+gemm{return Err(error("actual wide C ABI counters disagree with dispatch"));}
        Ok(format!("r4-dense-batch owner={} calls={} geometry_calls={:?} pack_launches={} gemm_launches={} total_launches={} context_device_bytes=0 private_matrix_bytes=0 caller_workspace_contract_bytes={} quality=UNJUDGED",
            b.owner,calls,b.calls,pack,gemm,total,crate::r4_prefill_workspace::MATRIX_BUDGET))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wide_extents_match_the_explicit_caller_role_capacity() {
        for rows in [32, 64] {
            for (n, k) in SHAPES {
                let sizes = extents(rows, n, k).unwrap();
                assert_eq!(sizes[4], rows as usize * k as usize);
                assert_eq!(sizes[5], sizes[6]);
                assert_eq!(sizes[7] * 2, sizes[3]);
                assert!(
                    sizes[4] <= 64 * 16384
                        && sizes[5] <= 64 * 128 * 4
                        && sizes[7] <= 64 * 28672 * 2
                );
            }
        }
        for rows in [0, 1, 3, 8, 31, 33, 63, 65, 512] {
            assert!(extents(rows, 2048, 6144).is_err());
        }
        assert!(extents(32, 128, 128).is_err());
    }
    #[test]
    fn every_borrowed_write_overlap_is_refused_before_quantization() {
        let sizes = extents(64, 2048, 6144).unwrap();
        let addresses = std::array::from_fn(|i| 0x10000000 + i * 0x10000000);
        intervals(addresses, sizes).unwrap();
        for i in 0..8 {
            for j in i + 1..8 {
                if i < 3 && j < 3 {
                    continue;
                }
                let mut bad = addresses;
                bad[j] = bad[i];
                assert!(intervals(bad, sizes).is_err());
            }
        }
        for i in 0..8 {
            let mut bad = addresses;
            bad[i] = 0;
            assert!(intervals(bad, sizes).is_err());
            bad[i] = addresses[i] + 1;
            assert!(intervals(bad, sizes).is_err());
            bad[i] = usize::MAX - 15;
            assert!(intervals(bad, sizes).is_err());
        }
        let mut shared = addresses;
        shared[1] = shared[0];
        intervals(shared, sizes).unwrap();
    }
    #[test]
    fn wide_path_and_opt_in_are_explicit() {
        assert!(!enabled(None).unwrap());
        assert!(!enabled(Some("0")).unwrap());
        assert!(enabled(Some("1")).unwrap());
        for value in ["", "32", "64", "true"] {
            assert!(enabled(Some(value)).is_err());
        }
        assert!(Config::path(&PathBuf::from("/opt/inferground").join(LIBRARY)).is_ok());
        assert!(Config::path(Path::new(LIBRARY)).is_err());
        assert!(Config::path(Path::new("/tmp/unqualified.so")).is_err());
    }
}

#[cfg(all(test, target_os = "linux", mimo26f_internal))]
#[path = "r4_dense_batch_qualification.rs"]
mod device_qualification;
