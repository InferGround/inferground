//! Single-GPU bit-identity probe of the B32 Q-LoRA RMSNorm launcher.
//!
//! Compares, byte for byte, the in-repo launcher (`ig_engine::ProQLoraNorm`: the pinned
//! CuTe cubin through `cuLaunchKernelEx`) against the TVM-FFI path it replaced:
//! the old B32 bridge `libpro-q-lora-rmsnorm-b32.so` for the decode buckets (1, 2, 4, 8,
//! 12, 16, 24, 32 rows: the only row counts it opens) and the CuTe module's TVM-FFI entry
//! `__tvm_ffi_dsv4_q_lora_rmsnorm_bf16_strided` called directly for every row count. Inputs
//! are random BF16 rows of stride 2048 (the first 1536 columns are normalized), a random or
//! given 1536 gamma, eps 1e-6; each row count runs eagerly and inside a CUDA graph capture
//! (both paths captured, replayed, compared). One line per case, then
//! `QLORA_PROBE PASS|FAIL`; the exit status is non-zero on any mismatch or error.
//!
//! Nothing is compiled; every library and module path is explicit, so it runs against an
//! installed release kernels tree. Writes only under `--out` (a new or empty directory).
//!
//! Usage:
//!   pro-qlora-probe (--cubin FILE | --cubin-from Q_LORA_RMSNORM_SO) --bridge LIB --kernel Q_LORA_RMSNORM_SO
//!                   --tvm-ffi LIBTVM_FFI --cute-runtime LIBCUTE_DSL_RUNTIME --out DIR
//!                   [--device N] [--rows 1-32,64,128,8192] [--gamma RAW_BF16_FILE] [--seed N]
//!   pro-qlora-probe --self-test-cpu (same arguments): argument parsing, file hashes, the
//!                   cubin checks and the launch configuration / parameter packing, no CUDA
//!   pro-qlora-probe --version
use ig_engine::{
    ProQLoraLaunch, ProQLoraNorm, ProQLoraOperands, ProQLoraParams, PRO_Q_LORA_CUBIN_SHA256, PRO_Q_LORA_EPS,
    PRO_Q_LORA_WIDTH,
};
use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    io::Write,
    path::{Path, PathBuf},
};

type R<T> = Result<T, Box<dyn std::error::Error>>;

const STRIDE: usize = 2048;
const BRIDGE_ROWS: [usize; 8] = [1, 2, 4, 8, 12, 16, 24, 32];
/// cudaStreamPerThread / CU_STREAM_PER_THREAD: every launch, capture and copy uses it.
const PT_STREAM: *mut c_void = 2 as *mut c_void;

struct Args {
    cubin: Option<PathBuf>,
    cubin_from: Option<PathBuf>,
    bridge: PathBuf,
    kernel: PathBuf,
    tvm_ffi: PathBuf,
    cute_runtime: PathBuf,
    out: PathBuf,
    device: i32,
    rows: Vec<usize>,
    gamma: Option<PathBuf>,
    seed: u64,
    self_test: bool,
}

const USAGE: &str = "usage: pro-qlora-probe [--self-test-cpu] (--cubin FILE | --cubin-from Q_LORA_RMSNORM_SO) --bridge LIB \
--kernel Q_LORA_RMSNORM_SO --tvm-ffi LIB --cute-runtime LIB --out DIR [--device N] [--rows LIST] [--gamma FILE] [--seed N] | --version";

fn parse_rows(text: &str) -> R<Vec<usize>> {
    let mut rows = Vec::new();
    for part in text.split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => rows.extend(a.parse::<usize>()?..=b.parse::<usize>()?),
            None => rows.push(part.parse()?),
        }
    }
    if rows.is_empty() || rows.iter().any(|&r| r == 0 || r > 8192) {
        return Err(format!("--rows {text}: row counts must be 1..=8192").into());
    }
    Ok(rows)
}

fn parse_args(argv: &[String]) -> R<Args> {
    let mut map = std::collections::BTreeMap::new();
    let mut self_test = false;
    let mut it = argv.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--self-test-cpu" => self_test = true,
            "--cubin" | "--cubin-from" | "--bridge" | "--kernel" | "--tvm-ffi" | "--cute-runtime" | "--out" | "--device"
            | "--rows" | "--gamma" | "--seed" => {
                let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
                if map.insert(flag.clone(), value.clone()).is_some() {
                    return Err(format!("{flag} given twice").into());
                }
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}").into()),
        }
    }
    let path = |flag: &str| -> R<Option<PathBuf>> {
        map.get(flag)
            .map(|value| {
                let path = PathBuf::from(value);
                if !path.is_absolute() {
                    return Err(format!("{flag} {value}: an absolute path is required").into());
                }
                Ok(path)
            })
            .transpose()
    };
    let file = |flag: &str| -> R<PathBuf> {
        let path = path(flag)?.ok_or_else(|| format!("{flag} is required\n{USAGE}"))?;
        if !path.is_file() {
            return Err(format!("{flag} {}: not a file", path.display()).into());
        }
        Ok(path)
    };
    let (cubin, cubin_from) = (path("--cubin")?, path("--cubin-from")?);
    if cubin.is_some() == cubin_from.is_some() {
        return Err(format!("exactly one of --cubin and --cubin-from is required\n{USAGE}").into());
    }
    for source in cubin.iter().chain(&cubin_from) {
        if !source.is_file() {
            return Err(format!("{}: not a file", source.display()).into());
        }
    }
    Ok(Args {
        cubin,
        cubin_from,
        bridge: file("--bridge")?,
        kernel: file("--kernel")?,
        tvm_ffi: file("--tvm-ffi")?,
        cute_runtime: file("--cute-runtime")?,
        out: path("--out")?.ok_or_else(|| format!("--out is required\n{USAGE}"))?,
        device: map.get("--device").map(|v| v.parse()).transpose()?.unwrap_or(0),
        rows: parse_rows(map.get("--rows").map_or("1-32,64,128,8192", String::as_str))?,
        gamma: path("--gamma")?,
        seed: map.get("--seed").map(|v| v.parse()).transpose()?.unwrap_or(0x51_1a_0c_0d),
        self_test,
    })
}

fn sha256_file(path: &Path) -> R<String> {
    let bytes = std::fs::read(path)?;
    Ok(ring::digest::digest(&ring::digest::SHA256, &bytes).as_ref().iter().map(|b| format!("{b:02x}")).collect())
}

/// The cubin from `--cubin`, or extracted from `--cubin-from`; with `--kernel` the two
/// sources must hold the same bytes.
fn load_cubin(args: &Args) -> R<(Vec<u8>, &'static str)> {
    let module = |path: &Path| -> R<Vec<u8>> { ig_engine::pro_q_lora_cubin_from_module(&std::fs::read(path)?) };
    let (cubin, source) = match (&args.cubin, &args.cubin_from) {
        (Some(path), None) => {
            let bytes = std::fs::read(path)?;
            ig_engine::pro_q_lora_check_cubin(&bytes)?;
            (bytes, "file")
        }
        (None, Some(path)) => (module(path)?, "extracted"),
        _ => unreachable!("parse_args admits exactly one cubin source"),
    };
    if module(&args.kernel)? != cubin {
        return Err("the --kernel module embeds a different cubin".into());
    }
    Ok((cubin, source))
}

struct Report {
    file: std::fs::File,
    lines: Vec<String>,
}

impl Report {
    fn open(out: &Path) -> R<Self> {
        if out.exists() && std::fs::read_dir(out)?.next().is_some() {
            return Err(format!("--out {} exists and is not empty", out.display()).into());
        }
        std::fs::create_dir_all(out)?;
        Ok(Self { file: std::fs::File::create(out.join("probe.txt"))?, lines: Vec::new() })
    }
    fn line(&mut self, text: String) -> R<()> {
        println!("{text}");
        writeln!(self.file, "{text}")?;
        self.lines.push(text);
        Ok(())
    }
}

fn self_test(args: &Args, report: &mut Report) -> R<bool> {
    let (cubin, source) = load_cubin(args)?;
    report.line(format!("QLORA_SELF_TEST cubin {source} sha256 {} bytes {}", PRO_Q_LORA_CUBIN_SHA256, cubin.len()))?;
    for (name, path) in [("bridge", &args.bridge), ("kernel", &args.kernel), ("tvm_ffi", &args.tvm_ffi), ("cute_runtime", &args.cute_runtime)] {
        report.line(format!("QLORA_SELF_TEST {name} {} sha256 {}", path.display(), sha256_file(path)?))?;
    }
    let mut ok = true;
    for &rows in &args.rows {
        let launch = ProQLoraLaunch::for_rows(rows)?;
        let op = ProQLoraOperands { x: 0x1000_0000, x_stride: STRIDE, w: 0x2000_0000, y: 0x3000_0000, y_stride: PRO_Q_LORA_WIDTH, rows };
        let params = ProQLoraParams::pack(op, PRO_Q_LORA_EPS)?;
        let q = |at: usize| u64::from_le_bytes(params.0[at..at + 8].try_into().unwrap());
        let good = launch.grid == [rows.div_ceil(4) as u32, 1, 1]
            && launch.block == [128, 1, 1]
            && launch.shared_bytes == 12_304
            && [q(0x00), q(0x08), q(0x10), q(0x18), q(0x20), q(0x28), q(0x30), q(0x38)]
                == [op.x, rows as u64, STRIDE as u64, op.w, op.y, rows as u64, PRO_Q_LORA_WIDTH as u64, rows as u64]
            && params.0[0x40..0x44] == 1e-6_f32.to_le_bytes();
        ok &= good;
        report.line(format!(
            "QLORA_SELF_TEST rows={rows} grid={:?} block={:?} smem={} params={} {}",
            launch.grid, launch.block, launch.shared_bytes,
            params.0.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            if good { "ok" } else { "BAD" }
        ))?;
    }
    report.line(format!("QLORA_PROBE SELF_TEST {}", if ok { "PASS" } else { "FAIL" }))?;
    Ok(ok)
}

// ---------------------------------------------------------------------------
// The TVM-FFI paths (old bridge, direct call)

struct Dl(*mut c_void);

impl Dl {
    fn open(path: &Path) -> R<Self> {
        let c = CString::new(path.as_os_str().as_encoded_bytes())?;
        // As the in-repo M8192 bridge: local, resident for the process.
        let handle = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE) };
        if handle.is_null() {
            let error = unsafe { libc::dlerror() };
            let text = if error.is_null() { "dlopen failed".into() } else { unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned() };
            return Err(format!("{}: {text}", path.display()).into());
        }
        Ok(Self(handle))
    }
    /// # Safety
    /// `T` is the exported function's exact pointer type.
    unsafe fn symbol<T: Copy>(&self, name: &CStr) -> R<T> {
        let address = unsafe { libc::dlsym(self.0, name.as_ptr()) };
        if address.is_null() {
            return Err(format!("missing symbol {}", name.to_string_lossy()).into());
        }
        Ok(unsafe { std::mem::transmute_copy(&address) })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DlDevice {
    device_type: i32,
    device_id: i32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct DlDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}
#[repr(C)]
struct DlTensor {
    data: *mut c_void,
    device: DlDevice,
    ndim: i32,
    dtype: DlDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}
/// `TVMFFIAny`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Any {
    type_index: i32,
    zero_padding: u32,
    value: u64,
}

const KDL_CUDA: i32 = 2;
const KDL_BFLOAT: u8 = 4;
const TVMFFI_NONE: i32 = 0;
const TVMFFI_INT: i32 = 1;
const TVMFFI_FLOAT: i32 = 3;
const TVMFFI_DLTENSOR_PTR: i32 = 7;
const TVMFFI_STATIC_OBJECT_BEGIN: i32 = 64;

type SafeCall = unsafe extern "C" fn(*mut c_void, *const Any, i32, *mut Any) -> c_int;
type EnvSetStream = unsafe extern "C" fn(i32, i32, *mut c_void, *mut *mut c_void) -> c_int;
type MoveFromRaised = unsafe extern "C" fn(*mut *mut c_void);
type DecRef = unsafe extern "C" fn(*mut c_void) -> c_int;

/// `__tvm_ffi_dsv4_q_lora_rmsnorm_bf16_strided` with the arguments the old bridges pass.
struct FfiNorm {
    call: SafeCall,
    set_stream: EnvSetStream,
    take_error: MoveFromRaised,
    dec_ref: DecRef,
    device: i32,
    _libraries: [Dl; 3],
}

impl FfiNorm {
    fn open(args: &Args) -> R<Self> {
        let ffi = Dl::open(&args.tvm_ffi)?;
        let cute = Dl::open(&args.cute_runtime)?;
        let kernel = Dl::open(&args.kernel)?;
        unsafe {
            Ok(Self {
                call: kernel.symbol(c"__tvm_ffi_dsv4_q_lora_rmsnorm_bf16_strided")?,
                set_stream: ffi.symbol(c"TVMFFIEnvSetStream")?,
                take_error: ffi.symbol(c"TVMFFIErrorMoveFromRaised")?,
                dec_ref: ffi.symbol(c"TVMFFIObjectDecRef")?,
                device: args.device,
                _libraries: [ffi, cute, kernel],
            })
        }
    }

    fn raised(&self, operation: &str) -> Box<dyn std::error::Error> {
        let mut error = std::ptr::null_mut();
        unsafe { (self.take_error)(&mut error) };
        let mut message = String::new();
        if !error.is_null() {
            // TVMFFIErrorCell after the 24-byte object header: kind, then message (data, size).
            let cell = unsafe { error.cast::<u8>().add(24 + 16).cast::<(*const u8, usize)>().read() };
            if !cell.0.is_null() {
                message = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(cell.0, cell.1.min(800)) }).into_owned();
            }
            unsafe { (self.dec_ref)(error) };
        }
        format!("{operation}: {message}").into()
    }

    /// # Safety
    /// Resident operands; `stream` belongs to the current context.
    unsafe fn enqueue(&self, x: &ig_kernels::DeviceBuf, w: &ig_kernels::DeviceBuf, y: &ig_kernels::DeviceBuf, rows: usize, stream: *mut c_void) -> R<()> {
        let device = DlDevice { device_type: KDL_CUDA, device_id: self.device };
        let bf16 = DlDataType { code: KDL_BFLOAT, bits: 16, lanes: 1 };
        let (mut x_shape, mut x_strides) = ([rows as i64, PRO_Q_LORA_WIDTH as i64], [STRIDE as i64, 1]);
        let (mut w_shape, mut w_strides) = ([PRO_Q_LORA_WIDTH as i64], [1i64]);
        let (mut y_shape, mut y_strides) = ([rows as i64, PRO_Q_LORA_WIDTH as i64], [PRO_Q_LORA_WIDTH as i64, 1]);
        let tensor = |data: *const c_void, ndim, shape: &mut [i64], strides: &mut [i64]| DlTensor {
            data: data.cast_mut(), device, ndim, dtype: bf16, shape: shape.as_mut_ptr(), strides: strides.as_mut_ptr(), byte_offset: 0,
        };
        let source = tensor(x.ptr(), 2, &mut x_shape, &mut x_strides);
        let weight = tensor(w.ptr(), 1, &mut w_shape, &mut w_strides);
        let destination = tensor(y.ptr(), 2, &mut y_shape, &mut y_strides);
        let pointer = |t: &DlTensor| Any { type_index: TVMFFI_DLTENSOR_PTR, zero_padding: 0, value: t as *const DlTensor as u64 };
        let call_args = [
            pointer(&source),
            pointer(&weight),
            pointer(&destination),
            Any { type_index: TVMFFI_INT, zero_padding: 0, value: rows as i64 as u64 },
            Any { type_index: TVMFFI_FLOAT, zero_padding: 0, value: 1e-6_f64.to_bits() },
        ];
        let mut prior = std::ptr::null_mut();
        if unsafe { (self.set_stream)(KDL_CUDA, self.device, stream, &mut prior) } != 0 {
            return Err(self.raised("TVMFFIEnvSetStream"));
        }
        let mut result = Any { type_index: TVMFFI_NONE, zero_padding: 0, value: 0 };
        let status = unsafe { (self.call)(std::ptr::null_mut(), call_args.as_ptr(), call_args.len() as i32, &mut result) };
        if unsafe { (self.set_stream)(KDL_CUDA, self.device, prior, std::ptr::null_mut()) } != 0 {
            return Err(self.raised("TVMFFIEnvSetStream (restore)"));
        }
        if status != 0 {
            return Err(self.raised("TVM-FFI q_lora_rmsnorm call"));
        }
        if result.type_index >= TVMFFI_STATIC_OBJECT_BEGIN && result.value != 0 {
            unsafe { (self.dec_ref)(result.value as *mut c_void) };
        }
        Ok(())
    }
}

type BridgeOpenRows = unsafe extern "C" fn(*mut *mut c_void, u32, c_int, *const c_char, *const c_char, *const c_char) -> c_int;
type BridgeEnqueue = unsafe extern "C" fn(*mut c_void, *const c_void, u64, *const c_void, u64, *mut c_void, u64, *mut c_void) -> c_int;
type BridgeClose = unsafe extern "C" fn(*mut c_void);
type BridgeError = unsafe extern "C" fn() -> *const c_char;

/// The old B32 bridge (no source in the repository), as the engine used to call it.
struct Bridge {
    open_rows: BridgeOpenRows,
    enqueue: BridgeEnqueue,
    close: BridgeClose,
    error: BridgeError,
    paths: [CString; 3],
    _library: Dl,
}

/// One bridge plan: bound to one stream and, for captures, to its eager spans.
struct BridgePlan<'a> {
    bridge: &'a Bridge,
    handle: *mut c_void,
}

impl Bridge {
    fn open(args: &Args) -> R<Self> {
        let library = Dl::open(&args.bridge)?;
        let c = |p: &Path| CString::new(p.as_os_str().as_encoded_bytes());
        unsafe {
            Ok(Self {
                open_rows: library.symbol(c"ds_pro_q_lora_rmsnorm_open_rows")?,
                enqueue: library.symbol(c"ds_pro_q_lora_rmsnorm_b32_enqueue")?,
                close: library.symbol(c"ds_pro_q_lora_rmsnorm_b32_close")?,
                error: library.symbol(c"ds_pro_q_lora_rmsnorm_b32_last_error")?,
                paths: [c(&args.tvm_ffi)?, c(&args.cute_runtime)?, c(&args.kernel)?],
                _library: library,
            })
        }
    }
    fn failed(&self, operation: &str) -> Box<dyn std::error::Error> {
        let text = unsafe { (self.error)() };
        let detail = if text.is_null() { String::new() } else { unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned() };
        format!("old bridge {operation}: {detail}").into()
    }
    fn plan(&self, rows: usize, device: i32) -> R<BridgePlan<'_>> {
        let mut handle = std::ptr::null_mut();
        let [ffi, cute, kernel] = &self.paths;
        if unsafe { (self.open_rows)(&mut handle, rows as u32, device, ffi.as_ptr(), cute.as_ptr(), kernel.as_ptr()) } != 0 || handle.is_null() {
            return Err(self.failed("open"));
        }
        Ok(BridgePlan { bridge: self, handle })
    }
}

impl BridgePlan<'_> {
    unsafe fn enqueue(&self, x: &ig_kernels::DeviceBuf, w: &ig_kernels::DeviceBuf, y: &ig_kernels::DeviceBuf, stream: *mut c_void) -> R<()> {
        let b = self.bridge;
        if unsafe { (b.enqueue)(self.handle, x.ptr(), x.bytes() as u64, w.ptr(), w.bytes() as u64, y.ptr().cast_mut(), y.bytes() as u64, stream) } != 0 {
            return Err(b.failed("enqueue"));
        }
        Ok(())
    }
}

impl Drop for BridgePlan<'_> {
    fn drop(&mut self) {
        unsafe { (self.bridge.close)(self.handle) };
    }
}

// ---------------------------------------------------------------------------

struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn bf16(value: f32) -> [u8; 2] {
    let bits = value.to_bits();
    (((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16).to_le_bytes()
}

/// Rows of stride 2048, each scaled by 2^(row % 17 - 8), values in [-3, 3) times the scale.
fn random_rows(rows: usize, rng: &mut SplitMix) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(rows * STRIDE * 2);
    for row in 0..rows {
        let scale = 2f32.powi((row % 17) as i32 - 8);
        for _ in 0..STRIDE {
            bytes.extend_from_slice(&bf16((rng.uniform() * 6.0 - 3.0) * scale));
        }
    }
    bytes
}

/// (differing BF16 elements, first differing element, largest ordered distance, 0xffff
/// elements left in `new`).
fn compare(new: &[u8], reference: &[u8]) -> (usize, Option<usize>, u32, usize) {
    let ordered = |v: u16| if v & 0x8000 != 0 { 0x7fff - (v & 0x7fff) as i32 } else { 0x8000 + v as i32 };
    let (mut differ, mut first, mut distance, mut unwritten) = (0, None, 0, 0);
    for (index, (a, b)) in new.chunks_exact(2).zip(reference.chunks_exact(2)).enumerate() {
        let (a, b) = (u16::from_le_bytes([a[0], a[1]]), u16::from_le_bytes([b[0], b[1]]));
        unwritten += usize::from(a == 0xffff);
        if a != b {
            differ += 1;
            first.get_or_insert(index);
            distance = distance.max(ordered(a).abs_diff(ordered(b)));
        }
    }
    (differ, first, distance, unwritten)
}

/// Stream capture through the driver API of the process's libcuda (the B32 graphs capture
/// the same way: thread-local mode on the launch stream, instantiated without flags).
struct Capture {
    begin: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    end: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int,
    instantiate: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> c_int,
    launch: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    destroy_graph: unsafe extern "C" fn(*mut c_void) -> c_int,
    destroy_exec: unsafe extern "C" fn(*mut c_void) -> c_int,
    _library: Dl,
}

/// An instantiated graph; replays on the per-thread stream.
struct Exec<'a> {
    capture: &'a Capture,
    exec: *mut c_void,
}

impl Capture {
    fn open() -> R<Self> {
        let library = Dl::open(Path::new("libcuda.so.1"))?;
        unsafe {
            Ok(Self {
                begin: library.symbol(c"cuStreamBeginCapture_v2")?,
                end: library.symbol(c"cuStreamEndCapture")?,
                instantiate: library.symbol(c"cuGraphInstantiateWithFlags")?,
                launch: library.symbol(c"cuGraphLaunch")?,
                destroy_graph: library.symbol(c"cuGraphDestroy")?,
                destroy_exec: library.symbol(c"cuGraphExecDestroy")?,
                _library: library,
            })
        }
    }

    fn record(&self, body: impl FnOnce() -> R<()>) -> R<Exec<'_>> {
        const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
        let status = unsafe { (self.begin)(PT_STREAM, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        if status != 0 {
            return Err(format!("cuStreamBeginCapture failed ({status})").into());
        }
        let result = body();
        let mut graph = std::ptr::null_mut();
        let ended = unsafe { (self.end)(PT_STREAM, &mut graph) };
        result?;
        if ended != 0 || graph.is_null() {
            return Err(format!("cuStreamEndCapture failed ({ended})").into());
        }
        let mut exec = std::ptr::null_mut();
        let instantiated = unsafe { (self.instantiate)(&mut exec, graph, 0) };
        unsafe { (self.destroy_graph)(graph) };
        if instantiated != 0 || exec.is_null() {
            return Err(format!("cuGraphInstantiateWithFlags failed ({instantiated})").into());
        }
        Ok(Exec { capture: self, exec })
    }
}

impl Exec<'_> {
    fn launch(&self) -> R<()> {
        let status = unsafe { (self.capture.launch)(self.exec, PT_STREAM) };
        if status != 0 {
            return Err(format!("cuGraphLaunch failed ({status})").into());
        }
        Ok(())
    }
}

impl Drop for Exec<'_> {
    fn drop(&mut self) {
        unsafe { (self.capture.destroy_exec)(self.exec) };
    }
}

fn run_gpu(args: &Args, report: &mut Report) -> R<bool> {
    use ig_kernels::DeviceBuf;
    let (cubin, source) = load_cubin(args)?;
    ig_kernels::set_device(args.device).map_err(|e| e.to_string())?;
    // Creates the primary context on this thread before the driver-level loads.
    let mut gamma_dev = DeviceBuf::alloc(PRO_Q_LORA_WIDTH * 2).map_err(|e| e.to_string())?;
    let mut rng = SplitMix(args.seed);
    let gamma = match &args.gamma {
        Some(path) => {
            let bytes = std::fs::read(path)?;
            if bytes.len() != PRO_Q_LORA_WIDTH * 2 {
                return Err(format!("--gamma {}: {} bytes, not 3072 raw BF16", path.display(), bytes.len()).into());
            }
            bytes
        }
        None => (0..PRO_Q_LORA_WIDTH).flat_map(|_| bf16(0.5 + rng.uniform())).collect(),
    };
    gamma_dev.write(0, &gamma).map_err(|e| e.to_string())?;
    let norm = ProQLoraNorm::load(&cubin)?;
    let (device, static_shared, max_dynamic) = norm.attributes();
    let ffi = FfiNorm::open(args)?;
    let bridge = Bridge::open(args)?;
    let graphs_api = Capture::open()?;
    report.line(format!(
        "QLORA_PROBE_START git_sha {} cubin {source} {} device {device} static_smem {static_shared} max_dynamic_smem {max_dynamic} rows {:?} gamma {} seed {:#x}",
        env!("IG_GIT_SHA"), &PRO_Q_LORA_CUBIN_SHA256[..16], args.rows,
        args.gamma.as_ref().map_or("random".into(), |p| p.display().to_string()), args.seed,
    ))?;
    let (mut cases, mut failed) = (0usize, 0usize);
    for &rows in &args.rows {
        let x_host = random_rows(rows, &mut rng);
        let mut x = DeviceBuf::alloc(x_host.len()).map_err(|e| e.to_string())?;
        x.write(0, &x_host).map_err(|e| e.to_string())?;
        let out_bytes = rows * PRO_Q_LORA_WIDTH * 2;
        let mut y_new = DeviceBuf::alloc(out_bytes).map_err(|e| e.to_string())?;
        let mut y_ref = DeviceBuf::alloc(out_bytes).map_err(|e| e.to_string())?;
        let poison = vec![0xffu8; out_bytes];
        let plan = if BRIDGE_ROWS.contains(&rows) { Some(bridge.plan(rows, args.device)?) } else { None };
        let mut new_out = vec![0u8; out_bytes];
        let mut ref_out = vec![0u8; out_bytes];
        let mut graphs: Vec<Exec<'_>> = Vec::new();
        for mode in ["eager", "graph"] {
            // The new launcher.
            y_new.write(0, &poison).map_err(|e| e.to_string())?;
            let launch_new = |y: &mut DeviceBuf| -> R<()> { unsafe { norm.enqueue(&x, &gamma_dev, y, rows, PT_STREAM) } };
            if mode == "eager" {
                launch_new(&mut y_new)?;
            } else {
                let graph = graphs_api.record(|| launch_new(&mut y_new))?;
                graph.launch()?;
                graphs.push(graph);
            }
            ig_kernels::sync_per_thread().map_err(|e| e.to_string())?;
            y_new.read(0, &mut new_out).map_err(|e| e.to_string())?;
            for reference in ["bridge", "tvm_ffi"] {
                if reference == "bridge" && plan.is_none() {
                    continue;
                }
                y_ref.write(0, &poison).map_err(|e| e.to_string())?;
                let launch_ref = |y: &DeviceBuf| -> R<()> {
                    match (&plan, reference) {
                        (Some(plan), "bridge") => unsafe { plan.enqueue(&x, &gamma_dev, y, PT_STREAM) },
                        _ => unsafe { ffi.enqueue(&x, &gamma_dev, y, rows, PT_STREAM) },
                    }
                };
                if mode == "eager" {
                    launch_ref(&y_ref)?;
                } else {
                    let graph = graphs_api.record(|| launch_ref(&y_ref))?;
                    graph.launch()?;
                    graphs.push(graph);
                }
                ig_kernels::sync_per_thread().map_err(|e| e.to_string())?;
                y_ref.read(0, &mut ref_out).map_err(|e| e.to_string())?;
                let (differ, first, distance, unwritten) = compare(&new_out, &ref_out);
                let pass = differ == 0 && unwritten == 0 && new_out.len() == out_bytes;
                cases += 1;
                failed += usize::from(!pass);
                report.line(format!(
                    "QLORA_CASE rows={rows} mode={mode} ref={reference} bytes={out_bytes} differ={differ} first={} max_bf16_steps={distance} unwritten={unwritten} {}",
                    first.map_or("-".into(), |i| format!("r{}c{}", i / PRO_Q_LORA_WIDTH, i % PRO_Q_LORA_WIDTH)),
                    if pass { "PASS" } else { "FAIL" }
                ))?;
            }
        }
        // Graphs before the bridge plan and the buffers they captured.
        drop(graphs);
        drop(plan);
    }
    let pass = failed == 0 && cases > 0;
    report.line(format!("QLORA_PROBE {} cases={cases} failed={failed} launches_new={}", if pass { "PASS" } else { "FAIL" }, norm.launches()))?;
    Ok(pass)
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.iter().any(|a| a == "--version") {
        println!("pro-qlora-probe git_sha {}", env!("IG_GIT_SHA"));
        return;
    }
    let args = match parse_args(&argv) {
        Ok(args) => args,
        Err(error) => {
            eprintln!("pro-qlora-probe: {error}");
            println!("QLORA_PROBE FAIL (arguments)");
            std::process::exit(2);
        }
    };
    let result = Report::open(&args.out).and_then(|mut report| {
        let pass = if args.self_test { self_test(&args, &mut report) } else { run_gpu(&args, &mut report) };
        match pass {
            Ok(pass) => Ok(pass),
            Err(error) => {
                report.line(format!("QLORA_PROBE FAIL error: {error}"))?;
                Ok(false)
            }
        }
    });
    match result {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(error) => {
            eprintln!("pro-qlora-probe: {error}");
            println!("QLORA_PROBE FAIL error: {error}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_and_arguments_parse() {
        assert_eq!(parse_rows("1-4,64,8192").unwrap(), vec![1, 2, 3, 4, 64, 8192]);
        assert!(parse_rows("0").is_err() && parse_rows("8193").is_err() && parse_rows("").is_err());
        let argv = |extra: &[&str]| -> Vec<String> { extra.iter().map(|s| s.to_string()).collect() };
        // Missing or relative paths are refused before anything runs.
        assert!(parse_args(&argv(&["--self-test-cpu"])).is_err());
        assert!(parse_args(&argv(&["--cubin", "relative.cubin"])).is_err());
        assert!(parse_args(&argv(&["--bogus"])).is_err());
        let this = std::env::current_exe().unwrap().display().to_string();
        let full = |cubin: &str| {
            argv(&["--self-test-cpu", cubin, &this, "--bridge", &this, "--kernel", &this, "--tvm-ffi", &this,
                   "--cute-runtime", &this, "--out", "/nonexistent/out", "--rows", "1,64"])
        };
        let args = parse_args(&full("--cubin")).unwrap();
        assert!(args.self_test && args.cubin.is_some() && args.rows == [1, 64] && args.device == 0);
        assert!(parse_args(&full("--cubin-from")).unwrap().cubin_from.is_some());
        let mut both = full("--cubin");
        both.extend(argv(&["--cubin-from", &this]));
        assert!(parse_args(&both).is_err());
        // The test binary is no cubin and embeds none.
        assert!(load_cubin(&args).is_err());
    }

    #[test]
    fn bf16_compare_counts_steps() {
        assert_eq!(bf16(1.0), [0x80, 0x3f]);
        let a = [bf16(1.0), bf16(-2.0)].concat();
        assert_eq!(compare(&a, &a), (0, None, 0, 0));
        let b = [[0x81, 0x3f], bf16(-2.0)].concat();
        assert_eq!(compare(&b, &a), (1, Some(0), 1, 0));
        assert_eq!(compare(&[0xff, 0xff], &[0, 0]).3, 1);
        // +0 and -0 are one step apart in the ordering.
        assert_eq!(compare(&[0, 0x80], &[0, 0]).2, 1);
        assert_eq!((std::mem::size_of::<Any>(), std::mem::size_of::<DlTensor>()), (16, 48));
    }
}
