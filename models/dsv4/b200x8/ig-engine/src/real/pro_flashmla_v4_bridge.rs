//! Linux device-borrowing interface to the exact FlashMLA 1.0.0 legacy op.

use crate::pro_flashmla_v4::DecodeLayout;
use ig_kernels::DeviceBuf;
use std::{
    error::Error,
    ffi::{c_char, c_int, c_void, CStr, CString},
    fmt,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    marker::PhantomData,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::ffi::OsStrExt,
    },
    path::Path,
    process::{Command, Stdio},
    ptr::{null_mut, NonNull},
    rc::Rc,
};

const LEGACY_BYTES: u64 = 13_974_808;
const LEGACY_SHA256: &str = "21aa2460ea63db67a3dd33ec3d43b8c045f9657ed6ed27efea2955039b875451";
const MFD_CLOEXEC: c_int = 1;
const MFD_ALLOW_SEALING: c_int = 2;
const F_ADD_SEALS: c_int = 1033;
const REQUIRED_SEALS: c_int = 0x0f;
const PAGED_NATIVE_PROFILE: u32 = 4;
const PAGED_WIDE_PROFILE: u32 = 5;
const PAGED_NATIVE_MAX_BATCH: u32 = 2;
const RTLD_NOW: c_int = 2;
const RTLD_NODELETE: c_int = 0x1000;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Debug)]
pub struct FlashMlaV4BridgeError {
    pub status: c_int,
    pub message: String,
}

impl FlashMlaV4BridgeError {
    pub fn work_uncertain(&self) -> bool {
        self.status == 3
    }
}

impl fmt::Display for FlashMlaV4BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "FlashMLA V4 bridge status {}: {}",
            self.status, self.message
        )
    }
}

impl Error for FlashMlaV4BridgeError {}

#[repr(C)]
#[derive(Clone, Copy)]
struct DeviceSpan {
    ptr: *mut c_void,
    bytes: u64,
}

impl DeviceSpan {
    fn absent() -> Self {
        Self {
            ptr: null_mut(),
            bytes: 0,
        }
    }

    fn input(buffer: &DeviceBuf) -> Self {
        Self {
            ptr: buffer.ptr().cast_mut(),
            bytes: buffer.bytes() as u64,
        }
    }

    fn output(buffer: &mut DeviceBuf) -> Self {
        Self {
            ptr: buffer.ptr_mut(),
            bytes: buffer.bytes() as u64,
        }
    }
}

#[repr(C)]
pub(super) struct RawBuffers {
    q_bf16: DeviceSpan,
    swa_u8: DeviceSpan,
    swa_indices_i32: DeviceSpan,
    swa_lengths_i32: DeviceSpan,
    attn_sink_f32: DeviceSpan,
    extra_u8: DeviceSpan,
    extra_indices_i32: DeviceSpan,
    extra_lengths_i32: DeviceSpan,
    output_bf16: DeviceSpan,
    output_lse_f32: DeviceSpan,
}

pub struct ExtraKv<'a> {
    pub cache: &'a DeviceBuf,
    pub indices: &'a DeviceBuf,
    pub lengths: &'a DeviceBuf,
}

pub struct BorrowedDecode<'a> {
    pub q_bf16: &'a DeviceBuf,
    pub swa_u8: &'a DeviceBuf,
    pub swa_indices_i32: &'a DeviceBuf,
    pub swa_lengths_i32: &'a DeviceBuf,
    pub attn_sink_f32: &'a DeviceBuf,
    pub extra: Option<ExtraKv<'a>>,
    pub output_bf16: &'a mut DeviceBuf,
    pub output_lse_f32: Option<&'a mut DeviceBuf>,
}

impl BorrowedDecode<'_> {
    pub(super) fn raw(self) -> RawBuffers {
        let (extra_u8, extra_indices_i32, extra_lengths_i32) = self.extra.map_or_else(
            || {
                (
                    DeviceSpan::absent(),
                    DeviceSpan::absent(),
                    DeviceSpan::absent(),
                )
            },
            |extra| {
                (
                    DeviceSpan::input(extra.cache),
                    DeviceSpan::input(extra.indices),
                    DeviceSpan::input(extra.lengths),
                )
            },
        );
        RawBuffers {
            q_bf16: DeviceSpan::input(self.q_bf16),
            swa_u8: DeviceSpan::input(self.swa_u8),
            swa_indices_i32: DeviceSpan::input(self.swa_indices_i32),
            swa_lengths_i32: DeviceSpan::input(self.swa_lengths_i32),
            attn_sink_f32: DeviceSpan::input(self.attn_sink_f32),
            extra_u8,
            extra_indices_i32,
            extra_lengths_i32,
            output_bf16: DeviceSpan::output(self.output_bf16),
            output_lse_f32: self
                .output_lse_f32
                .map_or_else(DeviceSpan::absent, DeviceSpan::output),
        }
    }
}

type OpenFn = unsafe extern "C" fn(c_int, *mut c_char, usize) -> c_int;
type DecodeFn = unsafe extern "C" fn(
    *const DecodeLayout,
    *const RawBuffers,
    u32,
    i32,
    *mut c_void,
    *mut c_char,
    usize,
) -> c_int;

type GraphCreateFn = unsafe extern "C" fn(
    *const DecodeLayout,
    *const RawBuffers,
    u32,
    i32,
    *mut c_void,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
type GraphPreludeFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type GraphCreatePreludeFn = unsafe extern "C" fn(
    *const DecodeLayout,
    *const RawBuffers,
    u32,
    i32,
    *mut c_void,
    GraphPreludeFn,
    *mut c_void,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
type BlockGraphCreateFn = unsafe extern "C" fn(
    i32,
    *mut c_void,
    GraphPreludeFn,
    *mut c_void,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
#[repr(C)]
struct BlockDecodeBinding {
    layout: DecodeLayout,
    buffers: RawBuffers,
    profile: u32,
}

/// `DsProFlashMlaV4BlockDecodeV2`: a binding and its split-KV schedule group.
#[repr(C)]
struct BlockDecodeBindingV2 {
    decode: BlockDecodeBinding,
    schedule_group: u32,
}

/// R2 E: the split-KV schedule group of a block decode, or 0 for a fresh
/// schedule per decode. With `IG_PRO_FLASHMLA_SCHEDULE=shared`, decodes of one
/// compression role and lane share the first one's schedule, as SGLang shares
/// one `FlashMLASchedMeta` per compression ratio: per-row SWA and compressed
/// lengths derive from the same positions in every layer of a role.
pub(super) fn schedule_group(role: crate::pro_flashmla_v4::Compression, lane: usize) -> u32 {
    use crate::pro_flashmla_v4::Compression;
    if std::env::var("IG_PRO_FLASHMLA_SCHEDULE").as_deref() != Ok("shared") {
        return 0;
    }
    let class = match role {
        Compression::None => 1,
        Compression::C4 => 2,
        Compression::C128 => 3,
    };
    lane as u32 * 4 + class
}

type BlockDecodeEnqueueFn = unsafe extern "C" fn(*mut c_void, usize, *mut c_void, *mut c_char, usize) -> c_int;
/// R2 E-16: `ds_pro_flashmla_v4_block_enqueue_decode_borrowed`.
type BlockDecodeBorrowedFn =
    unsafe extern "C" fn(*mut c_void, usize, *mut c_void, *mut *const c_void, *mut c_char, usize) -> c_int;
type BlockDecodeCallback = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> c_int;
type BlockDecodeCreateFn = unsafe extern "C" fn(
    i32, *mut c_void, *const c_void, usize, BlockDecodeCallback,
    *mut c_void, *mut *mut c_void, *mut c_char, usize,
) -> c_int;

/// A capability for one synchronous parent capture callback.
pub(super) struct BlockDecodeCapture<'a> {
    capture: NonNull<c_void>,
    stream: *mut c_void,
    enqueue: BlockDecodeEnqueueFn,
    borrowed: Option<BlockDecodeBorrowedFn>,
    _callback: PhantomData<&'a mut c_void>,
}

impl BlockDecodeCapture<'_> {
    pub(super) fn stream(&self) -> *mut c_void {
        self.stream
    }

    pub(super) fn enqueue_decode(&mut self, index: usize) -> Result<()> {
        let mut error = [0; 512];
        let status = unsafe {
            (self.enqueue)(self.capture.as_ptr(), index, self.stream(), error.as_mut_ptr(), error.len())
        };
        checked(status, &error)
    }

    /// R2 E-16: [`Self::enqueue_decode`] without the output D2D copy; returns the
    /// FlashMLA op's own BF16 output, which the graph retains until destruction.
    pub(super) fn enqueue_decode_borrowed(&mut self, index: usize) -> Result<*const c_void> {
        let borrowed = self.borrowed.ok_or("FlashMLA bridge lacks the borrowed block decode")?;
        let mut error = [0; 512];
        let mut output = std::ptr::null();
        let status = unsafe {
            borrowed(self.capture.as_ptr(), index, self.stream(), &mut output, error.as_mut_ptr(), error.len())
        };
        checked(status, &error)?;
        if output.is_null() {
            return Err("FlashMLA borrowed block decode returned no output".into());
        }
        Ok(output)
    }
}

type GraphStepFn = unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> c_int;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

unsafe extern "C" {
    fn memfd_create(name: *const c_char, flags: u32) -> c_int;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
}

fn last_dl_error() -> Box<dyn Error> {
    let error = unsafe { dlerror() };
    if error.is_null() {
        "FlashMLA dynamic loader error".into()
    } else {
        unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned()
            .into()
    }
}

pub(super) struct Library(NonNull<c_void>);

impl Library {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let path = CString::new(path.as_os_str().as_bytes())?;
        NonNull::new(unsafe { dlopen(path.as_ptr(), RTLD_NOW | RTLD_NODELETE) })
            .map(Self)
            .ok_or_else(last_dl_error)
    }

    pub(super) fn symbol(&self, name: &CStr) -> Result<NonNull<c_void>> {
        NonNull::new(unsafe { dlsym(self.0.as_ptr(), name.as_ptr()) }).ok_or_else(last_dl_error)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { dlclose(self.0.as_ptr()) };
    }
}

pub(super) fn checked(status: c_int, buffer: &[c_char]) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let message = unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Err(Box::new(FlashMlaV4BridgeError { status, message }))
}

pub(super) fn verified_legacy(path: &Path) -> Result<File> {
    let source = File::open(path)?;
    if !source.metadata()?.is_file() || source.metadata()?.len() != LEGACY_BYTES {
        return Err("FlashMLA legacy ELF extent differs from the pinned wheel".into());
    }
    let fd = unsafe {
        memfd_create(
            c"ig-pro-flashmla-v4".as_ptr(),
            (MFD_CLOEXEC | MFD_ALLOW_SEALING) as u32,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error().into());
    }
    let mut sealed = unsafe { File::from_raw_fd(fd) };
    if io::copy(&mut source.take(LEGACY_BYTES + 1), &mut sealed)? != LEGACY_BYTES {
        return Err("FlashMLA legacy ELF changed while copying".into());
    }
    if unsafe { fcntl(fd, F_ADD_SEALS, REQUIRED_SEALS) } != 0 {
        return Err(io::Error::last_os_error().into());
    }
    sealed.seek(SeekFrom::Start(0))?;
    let digest = Command::new("sha256sum")
        .stdin(Stdio::from(sealed.try_clone()?))
        .output()?;
    if !digest.status.success()
        || std::str::from_utf8(&digest.stdout)?
            .split_whitespace()
            .next()
            != Some(LEGACY_SHA256)
    {
        return Err("FlashMLA legacy ELF SHA256 differs from the pinned wheel".into());
    }
    sealed.seek(SeekFrom::Start(0))?;
    Ok(sealed)
}

/// Keeps the bridge and its process-wide Torch registration alive. The owning
/// rank uses it from its original CUDA host thread.
pub struct FlashMlaV4Bridge {
    decode: DecodeFn,
    _library: Rc<Library>,
    _owner_thread: PhantomData<Rc<()>>,
}

impl FlashMlaV4Bridge {
    pub fn load(bridge_so: &Path, legacy_so: &Path) -> Result<Self> {
        if !bridge_so.is_absolute() || !legacy_so.is_absolute() {
            return Err("FlashMLA bridge and legacy ELF paths must be absolute".into());
        }
        let verified = verified_legacy(legacy_so)?;
        let library = Library::open(bridge_so)?;
        let open = library.symbol(c"ds_pro_flashmla_v4_open")?;
        let decode = library.symbol(c"ds_pro_flashmla_v4_decode")?;
        let open = unsafe { std::mem::transmute::<*mut c_void, OpenFn>(open.as_ptr()) };
        let decode = unsafe { std::mem::transmute::<*mut c_void, DecodeFn>(decode.as_ptr()) };
        let mut error = [0; 512];
        checked(
            unsafe { open(verified.as_raw_fd(), error.as_mut_ptr(), error.len()) },
            &error,
        )?;
        Ok(Self {
            decode,
            _library: Rc::new(library),
            _owner_thread: PhantomData,
        })
    }

    /// The caller owns the CUDA stream and keeps it alive on this thread. All
    /// resident buffers and index contents must match the prepared slot rows.
    /// A work-uncertain error requires poisoning the model and its cohort.
    ///
    /// # Safety
    /// stream must be a valid CUDA stream for the current owner device, with
    /// producer dependencies already enqueued. The caller must retain any
    /// borrowed allocations until worker teardown if the stream cannot drain.
    pub(super) unsafe fn decode_paged_on_stream(
        &self,
        layout: &DecodeLayout,
        buffers: BorrowedDecode<'_>,
        device: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe { self.decode_prebound_on_stream(layout, &buffers.raw(), device, stream) }
    }

    /// # Safety
    /// Identical to decode_paged_on_stream. All raw spans must stay live.
    pub(super) unsafe fn decode_prebound_on_stream(
        &self, layout: &DecodeLayout, raw: &RawBuffers, device: i32, stream: *mut c_void,
    ) -> Result<()> {
        let mut error = [0; 512];
        let status = unsafe {
            (self.decode)(
                layout,
                raw,
                paged_profile(layout.batch),
                device,
                stream,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        checked(status, &error)
    }

    /// Capture borrowed static buffers with resident producers. The prelude is
    /// invoked synchronously during warmup and capture and is never retained.
    ///
    /// Safety: all buffer allocations and the stream must remain fixed and live
    /// until graph destruction. The caller must serialize writes and replay.
    pub(super) unsafe fn capture_graph_with_prelude<'a, F>(
        &'a self,
        layout: &DecodeLayout,
        buffers: RawBuffers,
        device: i32,
        stream: *mut c_void,
        prelude: F,
    ) -> Result<FlashMlaV4Graph<'a>>
    where
        F: FnMut(*mut c_void) -> Result<()>,
    {
        let graph = unsafe { self.capture_resident_graph(layout, buffers, device, stream, prelude) }?;
        Ok(FlashMlaV4Graph { graph, _buffers: PhantomData })
    }

    /// The caller owns every captured allocation and must release this handle first.
    pub(super) unsafe fn capture_resident_graph<F>(
        &self,
        layout: &DecodeLayout,
        buffers: RawBuffers,
        device: i32,
        stream: *mut c_void,
        mut prelude: F,
    ) -> Result<ResidentFlashMlaV4Graph>
    where
        F: FnMut(*mut c_void) -> Result<()>,
    {
        struct Call<'a, F> {
            prelude: &'a mut F,
            failure: Option<Box<dyn Error>>,
        }
        unsafe extern "C" fn invoke<F>(state: *mut c_void, stream: *mut c_void) -> c_int
        where
            F: FnMut(*mut c_void) -> Result<()>,
        {
            let state = unsafe { &mut *state.cast::<Call<'_, F>>() };
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.prelude)(stream)));
            match result {
                Ok(Ok(())) => 0,
                Ok(Err(error)) => {
                    state.failure = Some(error);
                    1
                }
                Err(_) => {
                    state.failure = Some("FlashMLA resident prelude panicked".into());
                    1
                }
            }
        }

        let create = self
            ._library
            .symbol(c"ds_pro_flashmla_v4_graph_create_with_prelude")?;
        let replay = self._library.symbol(c"ds_pro_flashmla_v4_graph_replay")?;
        let destroy = self._library.symbol(c"ds_pro_flashmla_v4_graph_destroy")?;
        let create =
            unsafe { std::mem::transmute::<*mut c_void, GraphCreatePreludeFn>(create.as_ptr()) };
        let replay = unsafe { std::mem::transmute::<*mut c_void, GraphStepFn>(replay.as_ptr()) };
        let destroy = unsafe { std::mem::transmute::<*mut c_void, GraphStepFn>(destroy.as_ptr()) };
        let mut graph = null_mut();
        let mut error = [0; 512];
        let mut state = Call {
            prelude: &mut prelude,
            failure: None,
        };
        let status = unsafe {
            create(
                layout,
                &buffers,
                paged_profile(layout.batch),
                device,
                stream,
                invoke::<F>,
                (&mut state as *mut Call<'_, F>).cast(),
                &mut graph,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if let Err(error) = checked(status, &error) {
            if status == 3 {
                // Neither the graph's resources nor its external borrows may
                // be released when CUDA or the Torch allocator is uncertain.
                eprintln!("Uncertain FlashMLA resident capture: {error}");
                std::process::abort();
            }
            return Err(state.failure.unwrap_or(error));
        }
        let graph = NonNull::new(graph).ok_or("FlashMLA resident capture returned no owner")?;
        Ok(ResidentFlashMlaV4Graph {
            graph: Some(graph),
            replay,
            destroy,
            _library: Rc::clone(&self._library),
        })
    }

    /// Record a caller-owned operator block in the Torch allocator's graph pool.
    /// Warm up and restore state on all EP ranks before calling this method.
    ///
    /// # Safety
    /// Enqueue on the supplied stream. Any participating stream must join
    /// this stream's capture by an event and rejoin the origin before the
    /// callback returns. The caller retains participating streams, events,
    /// captured addresses and kernel assets until graph destruction.
    pub(super) unsafe fn capture_block<F>(
        &self,
        device: i32,
        stream: *mut c_void,
        mut enqueue: F,
    ) -> Result<ResidentFlashMlaV4Graph>
    where
        F: FnMut(*mut c_void) -> Result<()>,
    {
        struct Call<'a, F> {
            enqueue: &'a mut F,
            failure: Option<Box<dyn Error>>,
        }
        unsafe extern "C" fn invoke<F>(context: *mut c_void, stream: *mut c_void) -> c_int
        where
            F: FnMut(*mut c_void) -> Result<()>,
        {
            let state = unsafe { &mut *context.cast::<Call<'_, F>>() };
            let call =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.enqueue)(stream)));
            state.failure = match call {
                Ok(Ok(())) => return 0,
                Ok(Err(error)) => Some(error),
                Err(_) => Some("Pro block graph callback panicked".into()),
            };
            1
        }
        let create = self._library.symbol(c"ds_pro_flashmla_v4_graph_create_block")?;
        let replay = self._library.symbol(c"ds_pro_flashmla_v4_graph_replay")?;
        let destroy = self._library.symbol(c"ds_pro_flashmla_v4_graph_destroy")?;
        let create: BlockGraphCreateFn = unsafe { std::mem::transmute(create.as_ptr()) };
        let replay: GraphStepFn = unsafe { std::mem::transmute(replay.as_ptr()) };
        let destroy: GraphStepFn = unsafe { std::mem::transmute(destroy.as_ptr()) };
        let mut graph = null_mut();
        let mut error = [0; 512];
        let mut state = Call { enqueue: &mut enqueue, failure: None };
        let status = unsafe {
            create(
                device, stream, invoke::<F>, (&mut state as *mut Call<'_, F>).cast(),
                &mut graph, error.as_mut_ptr(), error.len(),
            )
        };
        if let Err(error) = checked(status, &error) {
            if status == 3 {
                eprintln!("Uncertain Pro block capture: {error}");
                std::process::abort();
            }
            return Err(state.failure.unwrap_or(error));
        }
        let graph = NonNull::new(graph).ok_or("Pro block capture returned no graph owner")?;
        Ok(ResidentFlashMlaV4Graph {
            graph: Some(graph), replay, destroy, _library: Rc::clone(&self._library),
        })
    }

    /// Record a block which can enqueue paged FlashMLA between its producers
    /// and consumers. The Torch graph owns the boxed output and schedule.
    ///
    /// # Safety
    /// Warm the exact operators and restore state before capture. Enqueue every
    /// registered decode once in registration order. The stream and all other
    /// captured storage must remain fixed through graph destruction. Stage any
    /// changes to borrowed buffers at the same addresses on the capture stream
    /// or through a joined event. Use the callback's stream for its launches.
    pub(super) unsafe fn capture_block_with_decode<F>(
        &self,
        device: i32,
        stream: *mut c_void,
        decode: Vec<(DecodeLayout, RawBuffers)>,
        groups: Vec<u32>,
        mut capture: F,
    ) -> Result<ResidentFlashMlaV4Graph>
    where
        F: FnMut(&mut BlockDecodeCapture<'_>) -> Result<()>,
    {
        struct Call<'a, F> {
            capture: &'a mut F,
            enqueue: BlockDecodeEnqueueFn,
            borrowed: Option<BlockDecodeBorrowedFn>,
            failure: Option<Box<dyn Error>>,
        }
        unsafe extern "C" fn invoke<F>(
            context: *mut c_void,
            stream: *mut c_void,
            capture: *mut c_void,
        ) -> c_int
        where
            F: FnMut(&mut BlockDecodeCapture<'_>) -> Result<()>,
        {
            let state = unsafe { &mut *context.cast::<Call<'_, F>>() };
            let Some(capture) = NonNull::new(capture) else {
                state.failure = Some("Pro block decode callback lacks its capture owner".into());
                return 1;
            };
            let mut borrowed = BlockDecodeCapture {
                capture, stream, enqueue: state.enqueue, borrowed: state.borrowed, _callback: PhantomData,
            };
            state.failure = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                (state.capture)(&mut borrowed)
            })) {
                Ok(Ok(())) => return 0,
                Ok(Err(error)) => Some(error),
                Err(_) => Some("Pro block decode callback panicked".into()),
            };
            1
        }

        if groups.len() != decode.len() {
            return Err("Pro block decode schedule groups differ from its decodes".into());
        }
        let shared = groups.iter().any(|&group| group != 0);
        let create = if shared {
            self._library.symbol(c"ds_pro_flashmla_v4_graph_create_block_with_decode_v2")
                .map_err(|_| "Shared FlashMLA schedules require the v2 block bridge")?
        } else {
            self._library.symbol(c"ds_pro_flashmla_v4_graph_create_block_with_decode")?
        };
        let enqueue = self._library.symbol(c"ds_pro_flashmla_v4_block_enqueue_decode")?;
        let replay = self._library.symbol(c"ds_pro_flashmla_v4_graph_replay")?;
        let destroy = self._library.symbol(c"ds_pro_flashmla_v4_graph_destroy")?;
        let create: BlockDecodeCreateFn = unsafe { std::mem::transmute(create.as_ptr()) };
        let enqueue: BlockDecodeEnqueueFn = unsafe { std::mem::transmute(enqueue.as_ptr()) };
        let borrowed: Option<BlockDecodeBorrowedFn> = self._library
            .symbol(c"ds_pro_flashmla_v4_block_enqueue_decode_borrowed").ok()
            .map(|symbol| unsafe { std::mem::transmute(symbol.as_ptr()) });
        let replay: GraphStepFn = unsafe { std::mem::transmute(replay.as_ptr()) };
        let destroy: GraphStepFn = unsafe { std::mem::transmute(destroy.as_ptr()) };
        let binding = |(layout, buffers): (DecodeLayout, RawBuffers)| BlockDecodeBinding {
            layout, buffers, profile: paged_profile(layout.batch),
        };
        // Both stay alive through creation; the entry reads one at its stride.
        let (plain, grouped) = if shared {
            (Vec::new(), decode.into_iter().zip(groups).map(|(decode, schedule_group)| {
                BlockDecodeBindingV2 { decode: binding(decode), schedule_group }
            }).collect::<Vec<_>>())
        } else {
            (decode.into_iter().map(binding).collect::<Vec<_>>(), Vec::new())
        };
        let (pointer, count) = if shared {
            (grouped.as_ptr().cast::<c_void>(), grouped.len())
        } else {
            (plain.as_ptr().cast::<c_void>(), plain.len())
        };
        let mut graph = null_mut();
        let mut error = [0; 512];
        let mut state = Call { capture: &mut capture, enqueue, borrowed, failure: None };
        let status = unsafe {
            create(
                device, stream, pointer, count, invoke::<F>,
                (&mut state as *mut Call<'_, F>).cast(), &mut graph, error.as_mut_ptr(), error.len(),
            )
        };
        if let Err(error) = checked(status, &error) {
            if status == 3 {
                eprintln!("Uncertain Pro block decode capture: {error}");
                if let Some(failure) = &state.failure {
                    eprintln!("Pro block decode capture callback failed: {failure}");
                }
                std::process::abort();
            }
            return Err(state.failure.unwrap_or(error));
        }
        let graph = NonNull::new(graph).ok_or("Pro block decode capture returned no graph owner")?;
        Ok(ResidentFlashMlaV4Graph {
            graph: Some(graph), replay, destroy, _library: Rc::clone(&self._library),
        })
    }

    /// Warm the exact op and capture one fixed-shape leaf on a borrowed stream.
    ///
    /// # Safety
    /// The stream and device buffers must satisfy decode_paged_on_stream's contract,
    /// and remain live and fixed until the graph is destroyed. Use a real side
    /// stream, with producers ordered on it. If capture reports
    /// uncertain work, tear down the worker before releasing borrowed allocations.
    pub unsafe fn capture_graph_on_stream<'a>(
        &'a self,
        layout: &DecodeLayout,
        buffers: BorrowedDecode<'a>,
        device: i32,
        stream: *mut c_void,
    ) -> Result<FlashMlaV4Graph<'a>> {
        let create = self._library.symbol(c"ds_pro_flashmla_v4_graph_create")?;
        let replay = self._library.symbol(c"ds_pro_flashmla_v4_graph_replay")?;
        let destroy = self._library.symbol(c"ds_pro_flashmla_v4_graph_destroy")?;
        let create = unsafe { std::mem::transmute::<*mut c_void, GraphCreateFn>(create.as_ptr()) };
        let replay = unsafe { std::mem::transmute::<*mut c_void, GraphStepFn>(replay.as_ptr()) };
        let destroy = unsafe { std::mem::transmute::<*mut c_void, GraphStepFn>(destroy.as_ptr()) };
        let raw = buffers.raw();
        let mut graph = null_mut();
        let mut error = [0; 512];
        let status = unsafe {
            create(
                layout,
                &raw,
                paged_profile(layout.batch),
                device,
                stream,
                &mut graph,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        checked(status, &error)?;
        let graph = NonNull::new(graph).ok_or("FlashMLA graph capture returned no owner")?;
        Ok(FlashMlaV4Graph {
            graph: ResidentFlashMlaV4Graph {
                graph: Some(graph),
                replay,
                destroy,
                _library: Rc::clone(&self._library),
            },
            _buffers: PhantomData,
        })
    }
}

pub struct FlashMlaV4Graph<'a> {
    graph: ResidentFlashMlaV4Graph,
    _buffers: PhantomData<(&'a FlashMlaV4Bridge, BorrowedDecode<'a>)>,
}

impl FlashMlaV4Graph<'_> {
    /// The capture stream and all device buffers must stay live through drain.
    pub unsafe fn replay(&mut self) -> Result<()> {
        unsafe { self.graph.replay() }
    }

    pub fn drain_and_destroy(&mut self) -> Result<()> {
        self.graph.drain_and_destroy()
    }
}

pub(super) struct ResidentFlashMlaV4Graph {
    graph: Option<NonNull<c_void>>,
    replay: GraphStepFn,
    destroy: GraphStepFn,
    _library: Rc<Library>,
}

impl ResidentFlashMlaV4Graph {
    /// Enqueue the graph on its capture stream. Same-address producer updates
    /// and consumers must be ordered on that stream or by explicit events.
    ///
    /// # Safety
    /// The owner stream and captured allocations must remain valid through
    /// drain, including when the caller intentionally leaks this graph.
    pub unsafe fn replay(&mut self) -> Result<()> {
        let graph = self.graph.ok_or("FlashMLA graph already destroyed")?;
        let mut error = [0; 512];
        let status = unsafe { (self.replay)(graph.as_ptr(), error.as_mut_ptr(), error.len()) };
        checked(status, &error)
    }

    pub fn drain_and_destroy(&mut self) -> Result<()> {
        if let Some(graph) = self.graph {
            let mut error = [0; 512];
            let status = unsafe { (self.destroy)(graph.as_ptr(), error.as_mut_ptr(), error.len()) };
            checked(status, &error)?;
            self.graph = None;
        }
        Ok(())
    }
}

impl Drop for ResidentFlashMlaV4Graph {
    fn drop(&mut self) {
        if let Err(error) = self.drain_and_destroy() {
            eprintln!("FlashMLA graph owner could not safely release captured buffers: {error}");
            // Returning from Drop would end the Rust borrow while GPU work may
            // still use those addresses. Exit this worker instead.
            std::process::abort();
        }
    }
}

fn paged_profile(batch: u32) -> u32 {
    if batch <= PAGED_NATIVE_MAX_BATCH {
        PAGED_NATIVE_PROFILE
    } else {
        PAGED_WIDE_PROFILE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn block_capture_enqueue_preserves_the_registered_parent_and_stream() {
        struct Fixture {
            stream: *mut c_void,
            next: usize,
            failed: bool,
        }
        unsafe extern "C" fn enqueue(
            graph: *mut c_void, index: usize, stream: *mut c_void,
            _error: *mut c_char, _bytes: usize,
        ) -> c_int {
            let fixture = unsafe { &mut *graph.cast::<Fixture>() };
            if fixture.failed || fixture.stream != stream || fixture.next != index {
                fixture.failed = true;
                return 1;
            }
            fixture.next += 1;
            0
        }
        let stream = std::ptr::dangling_mut::<c_void>();
        let mut fixture = Fixture { stream, next: 0, failed: false };
        let mut callback = BlockDecodeCapture {
            capture: NonNull::from(&mut fixture).cast(),
            stream,
            enqueue,
            borrowed: None,
            _callback: PhantomData,
        };
        assert_eq!(callback.stream(), stream);
        callback.enqueue_decode(0).unwrap();
        assert!(callback.enqueue_decode(0).is_err());
        assert!(callback.enqueue_decode(1).is_err());
        assert_eq!(fixture.next, 1);
        assert!(fixture.failed);
    }

    #[test]
    fn preserves_small_paged_profile_and_selects_wide_profile_at_three_rows() {
        for batch in 1..=32 {
            assert_eq!(paged_profile(batch), if batch <= 2 { 4 } else { 5 });
        }
    }

    #[test]
    fn rust_buffer_abi_matches_c_header() {
        assert_eq!(size_of::<DeviceSpan>(), 16);
        assert_eq!(size_of::<RawBuffers>(), 160);
        assert_eq!(offset_of!(RawBuffers, extra_u8), 80);
        assert_eq!(offset_of!(RawBuffers, output_bf16), 128);
        assert_eq!(offset_of!(RawBuffers, output_lse_f32), 144);
    }

    #[test]
    fn exact_wheel_member_can_be_copied_to_a_sealed_fd_without_loading() {
        let Some(path) = std::env::var_os("IG_TEST_FLASHMLA_V4_LEGACY_ELF") else {
            return;
        };
        let file = verified_legacy(Path::new(&path)).unwrap();
        const F_GET_SEALS: c_int = 1034;
        assert_eq!(
            unsafe { fcntl(file.as_raw_fd(), F_GET_SEALS) } & REQUIRED_SEALS,
            REQUIRED_SEALS
        );
        assert_eq!(file.metadata().unwrap().len(), LEGACY_BYTES);
    }
}
