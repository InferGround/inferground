//! Pro native EP transport: vLLM AgRs/pynccl call sequences, explicit F32 sum.
//! The NCCL ABI is loaded at runtime; no Torch or legacy BF16 adapter is linked.
use super::{pro_ops::ProOperatorOwner, DeviceBuf, ProRank, Result};
use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    path::{Path, PathBuf},
    rc::Rc,
    sync::OnceLock,
};
type P = *mut c_void;
#[repr(C)]
#[derive(Clone, Copy)]
struct UniqueId {
    bytes: [u8; 128],
}
#[link(name = "dl")]
extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> P;
    fn dlsym(handle: P, name: *const c_char) -> P;
    fn dlclose(handle: P) -> c_int;
    fn dlerror() -> *const c_char;
}
/// The leading fields of glibc's `struct dl_phdr_info` (the rest is never read).
#[repr(C)]
struct DlPhdrInfo {
    addr: usize,
    name: *const c_char,
}
extern "C" {
    fn dl_iterate_phdr(
        callback: unsafe extern "C" fn(*mut DlPhdrInfo, usize, *mut c_void) -> c_int,
        data: *mut c_void,
    ) -> c_int;
}

/// One NCCL per process. The worker opens NCCL by absolute path
/// before any Torch-linked artifact (the MegaMoE, compressor and C4 bridges, the D-4a
/// torch ops); `libtorch_cuda.so` then resolves its `DT_NEEDED libnccl.so.2` by soname
/// to this copy. Opened the other way round, Torch would map the copy next to its own
/// RPATH first and this absolute-path open would map a second file. The path of the
/// first successful open is kept here; [`assert_single_nccl`] checks the process maps.
static LOADED: OnceLock<PathBuf> = OnceLock::new();

fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// The NCCL library this process opened through [`ProNccl`], if any.
pub(in crate::real) fn loaded_library() -> Option<&'static Path> {
    LOADED.get().map(PathBuf::as_path)
}

/// Every object currently mapped by the dynamic loader, as the loader names it.
fn loaded_objects() -> Vec<PathBuf> {
    unsafe extern "C" fn collect(info: *mut DlPhdrInfo, _size: usize, data: *mut c_void) -> c_int {
        let names = &mut *data.cast::<Vec<PathBuf>>();
        let name = (*info).name;
        if !name.is_null() {
            use std::os::unix::ffi::OsStrExt;
            let bytes = CStr::from_ptr(name).to_bytes();
            if !bytes.is_empty() {
                names.push(PathBuf::from(std::ffi::OsStr::from_bytes(bytes)));
            }
        }
        0
    }
    let mut names = Vec::<PathBuf>::new();
    unsafe { dl_iterate_phdr(collect, (&mut names as *mut Vec<PathBuf>).cast()) };
    names
}

/// The distinct NCCL files among `objects` (`libnccl.so*`, not the `libnccl-net`
/// plugins), canonicalized.
fn nccl_copies(objects: &[PathBuf]) -> Vec<PathBuf> {
    let mut copies: Vec<PathBuf> = objects
        .iter()
        .filter(|path| path.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.starts_with("libnccl.so")))
        .map(|path| canonical(path))
        .collect();
    copies.sort();
    copies.dedup();
    copies
}

fn single_nccl_verdict(copies: &[PathBuf], expected: Option<&Path>, context: &str) -> Result<()> {
    let ok = match expected {
        Some(expected) => copies.len() == 1 && copies[0] == expected,
        None => copies.len() <= 1,
    };
    if ok {
        return Ok(());
    }
    Err(format!("Pro NCCL must be mapped exactly once ({context}): opened {expected:?}, mapped {copies:?}").into())
}

/// Fail loudly unless exactly one NCCL file is mapped and it is the one [`ProNccl`]
/// opened (at most one when this process never opened NCCL itself).
pub(in crate::real) fn assert_single_nccl(context: &str) -> Result<()> {
    single_nccl_verdict(&nccl_copies(&loaded_objects()), loaded_library(), context)
}
struct Api {
    handle: P,
    unique: unsafe extern "C" fn(*mut UniqueId) -> c_int,
    init: unsafe extern "C" fn(*mut P, c_int, UniqueId, c_int) -> c_int,
    abort: unsafe extern "C" fn(P) -> c_int,
    version: unsafe extern "C" fn(*mut c_int) -> c_int,
    error: unsafe extern "C" fn(c_int) -> *const c_char,
    start: unsafe extern "C" fn() -> c_int,
    end: unsafe extern "C" fn() -> c_int,
    ag: unsafe extern "C" fn(*const c_void, P, usize, c_int, P, P) -> c_int,
    broadcast: unsafe extern "C" fn(*const c_void, P, usize, c_int, c_int, P, P) -> c_int,
    rs: unsafe extern "C" fn(*const c_void, P, usize, c_int, c_int, P, P) -> c_int,
    reduce: unsafe extern "C" fn(*const c_void, P, usize, c_int, c_int, c_int, P, P) -> c_int,
}
unsafe fn symbol<T: Copy>(handle: P, name: &str) -> Result<T> {
    let name = CString::new(name)?;
    let value = dlsym(handle, name.as_ptr());
    if value.is_null() || std::mem::size_of::<T>() != std::mem::size_of::<P>() {
        return Err("NCCL required ABI symbol missing".into());
    }
    Ok(std::mem::transmute_copy(&value))
}
impl Api {
    fn load(path: &Path) -> Result<Rc<Self>> {
        use std::os::unix::ffi::OsStrExt;
        let c = CString::new(path.as_os_str().as_bytes())?;
        let handle = unsafe { dlopen(c.as_ptr(), 2) };
        if handle.is_null() {
            let p = unsafe { dlerror() };
            let text = if p.is_null() {
                "unknown loader error".into()
            } else {
                unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
            };
            return Err(format!("Pro NCCL load: {text}").into());
        }
        let opened = canonical(path);
        if LOADED.get_or_init(|| opened.clone()) != &opened {
            unsafe { dlclose(handle) };
            return Err(format!("Pro NCCL: {opened:?} would be a second copy next to {:?}", LOADED.get()).into());
        }
        let result: Result<Self> = (|| unsafe {
            Ok(Self {
                handle,
                unique: symbol(handle, "ncclGetUniqueId")?,
                init: symbol(handle, "ncclCommInitRank")?,
                abort: symbol(handle, "ncclCommAbort")?,
                version: symbol(handle, "ncclGetVersion")?,
                error: symbol(handle, "ncclGetErrorString")?,
                start: symbol(handle, "ncclGroupStart")?,
                end: symbol(handle, "ncclGroupEnd")?,
                ag: symbol(handle, "ncclAllGather")?,
                broadcast: symbol(handle, "ncclBroadcast")?,
                rs: symbol(handle, "ncclReduceScatter")?,
                reduce: symbol(handle, "ncclReduce")?,
            })
        })();
        match result {
            Ok(api) => Ok(Rc::new(api)),
            Err(e) => {
                unsafe {
                    dlclose(handle);
                };
                Err(e)
            }
        }
    }
    fn check(&self, rc: c_int, op: &str) -> Result<()> {
        if rc != 0 {
            let message = unsafe { CStr::from_ptr((self.error)(rc)) }.to_string_lossy();
            return Err(format!("Pro NCCL {op}: {rc}: {message}").into());
        }
        Ok(())
    }
}
impl Drop for Api {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.handle);
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum ProCollectiveDtype {
    Bf16,
    F32,
    I32,
}
impl ProCollectiveDtype {
    fn code(self) -> c_int {
        match self {
            Self::Bf16 => 9,
            Self::F32 => 7,
            Self::I32 => 2,
        }
    }
    fn bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            _ => 4,
        }
    }
}
#[derive(Debug)]
pub struct ProCollectivePlan {
    pub sizes: [usize; 8],
    pub offsets: [usize; 8],
    pub total: usize,
    pub uniform: bool,
    pub send_bytes: usize,
    pub recv_bytes: usize,
    pub cols: usize,
    pub dtype: ProCollectiveDtype,
}
impl ProCollectivePlan {
    pub fn new(
        sizes: [usize; 8],
        rank: ProRank,
        cols: usize,
        dtype: ProCollectiveDtype,
    ) -> Result<Self> {
        if sizes.iter().any(|&n| n > 128) || cols == 0 || cols > 65536 {
            return Err("Pro collective extent exceeds one DP chunk".into());
        }
        let mut offsets = [0; 8];
        let mut total = 0usize;
        for (i, &n) in sizes.iter().enumerate() {
            offsets[i] = total;
            total = total.checked_add(n).ok_or("Pro collective rows overflow")?;
        }
        if total == 0 {
            return Err("Pro collective requires an active DP contributor".into());
        }
        let row = cols
            .checked_mul(dtype.bytes())
            .ok_or("Pro collective byte overflow")?;
        Ok(Self {
            sizes,
            offsets,
            total,
            uniform: sizes.iter().all(|&n| n == sizes[0]),
            send_bytes: sizes[rank.rank()]
                .checked_mul(row)
                .ok_or("Pro send overflow")?,
            recv_bytes: total.checked_mul(row).ok_or("Pro receive overflow")?,
            cols,
            dtype,
        })
    }
}
pub struct ProNccl {
    api: Rc<Api>,
    comm: P,
    rank: ProRank,
    owner: ProOperatorOwner,
    pub version: i32,
    pub dispatch_calls: u64,
    pub combine_calls: u64,
}
impl ProNccl {
    pub fn unique_id(library: &Path) -> Result<Vec<u8>> {
        let api = Api::load(library)?;
        let mut id = UniqueId { bytes: [0; 128] };
        api.check(unsafe { (api.unique)(&mut id) }, "GetUniqueId")?;
        Ok(id.bytes.to_vec())
    }
    pub fn new(
        library: &Path,
        uid: &[u8],
        rank: ProRank,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        if uid.len() != 128 || device != rank.rank() as i32 {
            return Err("Pro NCCL rank/device/UID contract mismatch".into());
        }
        let owner = ProOperatorOwner::new(device, reserve)?;
        let api = Api::load(library)?;
        let mut id = UniqueId { bytes: [0; 128] };
        id.bytes.copy_from_slice(uid);
        let mut comm = std::ptr::null_mut();
        api.check(
            unsafe { (api.init)(&mut comm, 8, id, rank.rank() as c_int) },
            "CommInitRank",
        )?;
        if comm.is_null() {
            return Err("Pro NCCL returned null communicator".into());
        }
        let mut instance = Self {
            api,
            comm,
            rank,
            owner,
            version: 0,
            dispatch_calls: 0,
            combine_calls: 0,
        };
        instance.api.check(
            unsafe { (instance.api.version)(&mut instance.version) },
            "GetVersion",
        )?;
        Ok(instance)
    }
    fn buffers(&self, a: &DeviceBuf, an: usize, b: &DeviceBuf, bn: usize) -> Result<()> {
        self.owner.check()?;
        for (buffer, bytes) in [(a, an), (b, bn)] {
            if buffer.bytes() < bytes
                || buffer.device() != self.rank.rank() as i32
                || buffer.is_pinned()
            {
                return Err("Pro NCCL needs bounded resident buffers on its owner".into());
            }
        }
        let ap = a.ptr() as usize;
        let bp = b.ptr() as usize;
        if an > 0
            && bn > 0
            && !(ap.checked_add(an).is_some_and(|end| end <= bp)
                || bp.checked_add(bn).is_some_and(|end| end <= ap))
        {
            return Err("Pro NCCL send/receive owners overlap".into());
        }
        Ok(())
    }
    fn group(&self, body: impl FnOnce() -> Result<()>) -> Result<()> {
        self.api
            .check(unsafe { (self.api.start)() }, "GroupStart")?;
        let result = body();
        let end = self.api.check(unsafe { (self.api.end)() }, "GroupEnd");
        result.and(end)
    }
    /// R3 online expert balance: all-gather `words` I32 words of every rank on the per-thread
    /// stream; `out` receives 8 x `words`, rank major. Every rank calls it at the same point.
    pub(super) fn gather_words(&self, input: &DeviceBuf, out: &mut DeviceBuf, words: usize) -> Result<()> {
        if words == 0 {
            return Err("Pro NCCL word gather needs a nonempty extent".into());
        }
        self.buffers(input, words * 4, out, words * 4 * 8)?;
        self.uniform_all_gather(input, out, words, ProCollectiveDtype::I32)
    }

    pub fn all_gatherv(
        &mut self,
        input: &DeviceBuf,
        out: &mut DeviceBuf,
        sizes: [usize; 8],
        cols: usize,
        dtype: ProCollectiveDtype,
    ) -> Result<()> {
        self.typed_all_gatherv(input, out, sizes, cols, dtype)?;
        self.dispatch_calls += 1;
        Ok(())
    }

    pub(super) fn gather_head_hidden(
        &mut self, input: &DeviceBuf, out: &mut DeviceBuf, sizes: [usize; 8],
    ) -> Result<()> {
        self.typed_all_gatherv(input, out, sizes, 7168, ProCollectiveDtype::Bf16)
    }

    pub(super) fn gather_head_logits(
        &mut self, input: &DeviceBuf, out: &mut DeviceBuf, rows: usize,
    ) -> Result<()> {
        if !(1..=256).contains(&rows) {
            return Err("Pro TP8 head gather requires 1..256 global rows".into());
        }
        let count = rows * 16160;
        self.buffers(input, count * 2, out, count * 2 * 8)?;
        self.uniform_all_gather(input, out, count, ProCollectiveDtype::Bf16)?;
        ig_kernels::sync_per_thread()?;
        Ok(())
    }

    /// # Safety
    /// Every TP8 peer must enqueue identical geometry and order on its
    /// capture stream. The buffers and communicator outlive the graph.
    pub(super) unsafe fn enqueue_bf16_head_all_gather(
        &self, input: &DeviceBuf, out: &mut DeviceBuf, count: usize, stream: P,
    ) -> Result<()> {
        // R2 E-21: also the 64-row MTP verify head pass.
        let admitted = crate::pro_schedule::DECODE_GRAPH_BUCKETS.into_iter()
            .chain([64])
            .any(|rows| count == rows * 7168 || count == rows * 8 * 16160);
        if stream as usize <= 2 || !admitted {
            return Err("Pro captured TP8 all-gather requires a pinned bucket extent".into());
        }
        self.buffers(input, count * 2, out, count * 2 * 8)?;
        self.api.check(unsafe {
            (self.api.ag)(input.ptr(), out.ptr_mut(), count, ProCollectiveDtype::Bf16.code(),
                          self.comm, stream)
        }, "captured TP8 head AllGather")
    }

    fn uniform_all_gather(
        &self, input: &DeviceBuf, out: &mut DeviceBuf, count: usize,
        dtype: ProCollectiveDtype,
    ) -> Result<()> {
        self.api.check(
            unsafe {
                (self.api.ag)(input.ptr(), out.ptr_mut(), count, dtype.code(), self.comm, 2usize as P)
            },
            "AllGather",
        )
    }

    fn typed_all_gatherv(
        &self, input: &DeviceBuf, out: &mut DeviceBuf, sizes: [usize; 8],
        cols: usize, dtype: ProCollectiveDtype,
    ) -> Result<()> {
        let plan = ProCollectivePlan::new(sizes, self.rank, cols, dtype)?;
        self.buffers(input, plan.send_bytes, out, plan.recv_bytes)?;
        if plan.uniform {
            self.uniform_all_gather(input, out, sizes[0] * cols, dtype)?;
        } else {
            let stream = 2usize as P;
            self.group(|| {
                for (root, &rows) in sizes.iter().enumerate() {
                    if rows == 0 {
                        continue;
                    }
                    let dst = out.ptr_mut_at(plan.offsets[root] * cols * dtype.bytes());
                    let src = if root == self.rank.rank() {
                        input.ptr()
                    } else {
                        dst.cast_const()
                    };
                    self.api.check(
                        unsafe {
                            (self.api.broadcast)(
                                src,
                                dst,
                                rows * cols,
                                dtype.code(),
                                root as i32,
                                self.comm,
                                stream,
                            )
                        },
                        "Broadcast",
                    )?;
                }
                Ok(())
            })?;
        }
        ig_kernels::sync_per_thread()?;
        Ok(())
    }
    pub fn reduce_scatter_f32(
        &mut self,
        input: &DeviceBuf,
        out: &mut DeviceBuf,
        sizes: [usize; 8],
        cols: usize,
    ) -> Result<()> {
        let p = ProCollectivePlan::new(sizes, self.rank, cols, ProCollectiveDtype::F32)?;
        self.buffers(input, p.recv_bytes, out, p.send_bytes)?;
        let stream = 2usize as P;
        if p.uniform {
            self.api.check(
                unsafe {
                    (self.api.rs)(
                        input.ptr(),
                        out.ptr_mut(),
                        sizes[0] * cols,
                        7,
                        0,
                        self.comm,
                        stream,
                    )
                },
                "ReduceScatterF32",
            )?;
        } else {
            self.group(|| {
                for (root, &rows) in sizes.iter().enumerate() {
                    if rows == 0 {
                        continue;
                    }
                    let recv = if root == self.rank.rank() {
                        out.ptr_mut()
                    } else {
                        std::ptr::null_mut()
                    };
                    self.api.check(
                        unsafe {
                            (self.api.reduce)(
                                input.ptr_at(p.offsets[root] * cols * 4),
                                recv,
                                rows * cols,
                                7,
                                0,
                                root as i32,
                                self.comm,
                                stream,
                            )
                        },
                        "ReduceF32",
                    )?;
                }
                Ok(())
            })?;
        }
        ig_kernels::sync_per_thread()?;
        self.combine_calls += 1;
        Ok(())
    }
}
impl Drop for ProNccl {
    fn drop(&mut self) {
        if !self.comm.is_null() {
            unsafe {
                (self.api.abort)(self.comm);
            };
            self.comm = std::ptr::null_mut();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn plans_keep_idle_ranks_and_f32_bytes() {
        let r = ProRank::new(7, 8).unwrap();
        let p =
            ProCollectivePlan::new([128, 0, 0, 0, 0, 0, 0, 0], r, 7168, ProCollectiveDtype::F32)
                .unwrap();
        assert_eq!(
            (p.total, p.send_bytes, p.recv_bytes, p.uniform),
            (128, 0, 128 * 7168 * 4, false)
        );
        let p = ProCollectivePlan::new([8; 8], r, 6, ProCollectiveDtype::I32).unwrap();
        assert_eq!(
            (p.offsets[7], p.send_bytes, p.recv_bytes),
            (56, 8 * 6 * 4, 64 * 6 * 4)
        );
        assert_eq!(ProCollectiveDtype::F32.code(), 7);
        assert_eq!(ProCollectiveDtype::Bf16.code(), 9);
    }
    #[test]
    fn reject_empty_overflow_and_missing_runtime() {
        let r = ProRank::new(0, 8).unwrap();
        for (s, c) in [
            ([0; 8], 7168),
            ([129; 8], 7168),
            ([1; 8], 0),
            ([1; 8], usize::MAX),
        ] {
            assert!(ProCollectivePlan::new(s, r, c, ProCollectiveDtype::F32).is_err());
        }
        assert!(ProNccl::unique_id(Path::new("/nonexistent/pro-nccl-library.so")).is_err());
    }
    #[test]
    fn the_loader_lists_mapped_objects() {
        // The FFI walk itself: the test binary always maps the C library.
        let objects = loaded_objects();
        assert!(objects.iter().any(|path| path.to_string_lossy().contains("libc.so")), "{objects:?}");
        // No NCCL is opened by the unit tests, so the process check holds trivially.
        assert!(assert_single_nccl("unit test").is_ok());
    }
    #[test]
    fn nccl_copies_are_counted_by_file_and_plugins_are_ignored() {
        let dir = std::env::temp_dir().join(format!("pro-nccl-copies-{}", std::process::id()));
        let (venv_a, venv_b) = (dir.join("a"), dir.join("b"));
        for venv in [&venv_a, &venv_b] {
            std::fs::create_dir_all(venv).unwrap();
            std::fs::write(venv.join("libnccl.so.2"), b"same bytes").unwrap();
        }
        std::os::unix::fs::symlink(venv_a.join("libnccl.so.2"), dir.join("libnccl.so")).unwrap();
        let a = canonical(&venv_a.join("libnccl.so.2"));
        let b = canonical(&venv_b.join("libnccl.so.2"));
        // A symlink and its target are one file; a plugin is not NCCL itself.
        let one = nccl_copies(&[
            venv_a.join("libnccl.so.2"),
            dir.join("libnccl.so"),
            PathBuf::from("/opt/x/libnccl-net.so"),
            PathBuf::from("/lib/libc.so.6"),
        ]);
        assert_eq!(one, vec![a.clone()]);
        assert!(single_nccl_verdict(&one, Some(&a), "t").is_ok());
        // The same bytes in a second venv are a second copy.
        let two = nccl_copies(&[venv_a.join("libnccl.so.2"), venv_b.join("libnccl.so.2")]);
        assert_eq!(two.len(), 2);
        assert!(single_nccl_verdict(&two, Some(&a), "t").is_err());
        // Only the other venv's copy mapped: not the file this process opened.
        assert!(single_nccl_verdict(&[b.clone()], Some(&a), "t").is_err());
        // Opened but nothing mapped any more, or never opened: at most one copy.
        assert!(single_nccl_verdict(&[], Some(&a), "t").is_err());
        assert!(single_nccl_verdict(&[], None, "t").is_ok());
        assert!(single_nccl_verdict(&[b], None, "t").is_ok());
        assert!(single_nccl_verdict(&two, None, "t").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
