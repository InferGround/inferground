//! Rank-local native GLM-5.3 MoE decode owner.
use crate::forward_device::{HostBytes, fence_kernel_writes};
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use glm53f_kernels::glm53f::megamoe::interleave_async;
use glm53f_kernels::host::{DeviceBuf, Event, Stream, current_device_index, d2d_async};
use serde_json::Value;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

type Raw = *mut c_void;
const HIDDEN: usize = crate::flash_contract::HIDDEN;
const INTERMEDIATE: usize = crate::flash_contract::MOE_INTERMEDIATE;
const LOCAL_EXPERTS: usize = crate::flash_contract::LOCAL_EXPERTS;
const TOP_K: usize = crate::flash_contract::TOP_K;
const FIRST_LAYER: u16 = crate::flash_contract::FIRST_DENSE;
const END_LAYER: u16 = crate::flash_contract::LAYERS as u16;
/// With the MTP layer every pass also runs layer 45, which has its own 288 experts.
const MTP_END_LAYER: u16 = END_LAYER + 1;
const MAX_M: usize = 1024;
const MAX_INPUT: usize = 128;
const _: () = assert!(MAX_INPUT == crate::serving_batch::MAX_DECODE_ROWS);
const EXPANDED: usize = (8 * MAX_INPUT * TOP_K + LOCAL_EXPERTS * 127).div_ceil(128) * 128;
pub const COOKIE_BYTES: usize = 128;
#[path = "r5_native_moe_budget.rs"]
mod budget;

/// Debug-only measurement (`GLM53F_DEBUG_R10F_DECODE_QUANTIZED=1`): accept a decode layer
/// library that exports the quantized-input-frame verify entry.
fn decode_quantized_requested() -> bool {
    std::env::var("GLM53F_DEBUG_R10F_DECODE_QUANTIZED").as_deref() == Ok("1")
}
pub(crate) fn bf16_input_requested() -> Result<bool> {
    match std::env::var("GLM53F_R6_BF16_MLP_INPUT").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(error("GLM53F_R6_BF16_MLP_INPUT must be 0 or 1")),
    }
}

/// `GLM53F_MEGA_MOE_VERIFY=1`: the verify steps of the trunk's routed layers run DeepGEMM's
/// Mega MoE kernel. Their banks are made its layout at load (gate/up rows interleaved in
/// place, which the prefill layer reads through its interleaved entry) and keep the Mega MoE
/// scales beside the release ones. The MTP layer keeps the release bank.
///
/// A served rank always has it set: the serve launcher passes `1` (the default since
/// 2026.12.14) unless the launching environment sets `0` (`serve_launch::MEGA_MOE_VERIFY`).
/// Unset is off, for a process started some other way.
pub(crate) fn mega_requested() -> Result<bool> {
    match std::env::var("GLM53F_MEGA_MOE_VERIFY").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(error("GLM53F_MEGA_MOE_VERIFY must be 0 or 1")),
    }
}

/// `GLM53F_MEGA_MOE_EXTEND=1`: the extend steps' routed layers (3..77) run Mega MoE too, each
/// rank's call with its own rows; the symmetric buffer grows from 1,920 to 5,760 tokens per
/// rank (about 1.4 GiB more per GPU) and the verify calls use that buffer's kernels. Unset or
/// `0` keeps extend steps on the release path. Needs `GLM53F_MEGA_MOE_VERIFY=1` and the extend
/// kernels in the deepgemm kernel group. The serve launcher sets it on every worker, on by
/// default with Mega MoE verify (`serve_launch::worker_mega_moe_extend`); a process started
/// some other way keeps unset = off.
pub(crate) fn mega_extend_requested() -> Result<bool> {
    match std::env::var("GLM53F_MEGA_MOE_EXTEND").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(error("GLM53F_MEGA_MOE_EXTEND must be 0 or 1")),
    }
}

/// True 1x32 MXFP8 UE8M0 weight packing for Mega MoE trunk layers (routed + shared experts):
/// enabled by default whenever both verify and extend run through Mega MoE (so no 128x128
/// DeepGEMM kernel reads trunk layers 3..44) and no debug comparison switch is active.
/// Set `GLM53F_MEGA_MXFP8_1X32=0` to revert to coarse 128x128 UE8M0 replicated 4x.
pub(crate) fn mega_mxfp8_requested() -> Result<bool> {
    if !mega_requested()? || !mega_extend_requested()? {
        return Ok(false);
    }
    if InterleaveCheck::requested()?.is_some() || mega_debug_switch("GLM53F_DEBUG_MEGA_COMPARE")? {
        return Ok(false);
    }
    match std::env::var("GLM53F_MEGA_MXFP8_1X32").as_deref() {
        Ok("1") | Err(std::env::VarError::NotPresent) => Ok(true),
        Ok("0") => Ok(false),
        _ => Err(error("GLM53F_MEGA_MXFP8_1X32 must be 0 or 1")),
    }
}

/// `GLM53F_MEGA_MOE_FAST_MATH=1`: the Mega MoE kernel's SwiGLU uses the fast exponential
/// (its other cached kernel); the default is the exact one.
fn mega_fast_math() -> Result<bool> {
    match std::env::var("GLM53F_MEGA_MOE_FAST_MATH").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(error("GLM53F_MEGA_MOE_FAST_MATH must be 0 or 1")),
    }
}

/// A debug switch of Mega MoE verify, 0 or 1 (unset is 0).
fn mega_debug_switch(name: &str) -> Result<bool> {
    match std::env::var(name).as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(error(format!("{name} must be 0 or 1"))),
    }
}

/// The rows of every Mega MoE verify call: live rows first, then padding the route masks.
pub(crate) const MEGA_ROWS: usize = mega::ROWS;
/// Most rows of one Mega MoE extend call (`GLM53F_MEGA_MOE_EXTEND`): a step's rows on a rank.
pub(crate) const MEGA_EXTEND_ROWS: usize = mega::EXTEND_ROWS;

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r5-native-moe: {message}"))
}

fn alloc(bytes: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(bytes).map_err(error)
}

fn raw(buf: &DeviceBuf) -> Raw {
    buf.ptr().cast_mut().cast()
}

fn status(code: i32, operation: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(error(format!("{operation} returned {code}")))
    }
}

fn read_manifest(dir: &Path) -> Result<Value> {
    let data = std::fs::read(dir.join("manifest.json")).map_err(error)?;
    serde_json::from_slice(&data).map_err(error)
}

fn module(dir: &Path, manifest: &Value, file: &'static str) -> Result<Module> {
    let item = &manifest["modules"][file];
    let field = |key| {
        item[key]
            .as_u64()
            .ok_or_else(|| error(format!("missing {file} {key}")))
    };
    Module::open(
        dir,
        Identity {
            file,
            bytes: usize::try_from(field("bytes")?).map_err(error)?,
            fnv1a64: field("fnv1a64")?,
        },
    )
}

macro_rules! symbol {
    ($module:ident, $name:literal, $ty:ty) => {{ unsafe { std::mem::transmute::<Raw, $ty>($module.symbol(concat!($name, "\0").as_bytes())?) } }};
}

macro_rules! process_symbol {
    ($name:literal, $ty:ty) => {{
        unsafe {
            std::mem::transmute::<Raw, $ty>(Module::process_symbol(
                concat!($name, "\0").as_bytes(),
            )?)
        }
    }};
}

#[repr(C)]
struct Matrix {
    data: Raw,
    bytes: u64,
    rows: i64,
    columns: i64,
    row_stride: i64,
    column_stride: i64,
}

impl Matrix {
    fn view(data: &DeviceBuf, rows: i64, columns: i64, element_bytes: i64) -> Self {
        Self {
            data: raw(data),
            bytes: (rows * columns * element_bytes) as u64,
            rows,
            columns,
            row_stride: columns,
            column_stride: 1,
        }
    }
}

#[repr(C)]
struct LayerError {
    stage: i32,
    status: i32,
}

type Cookie = unsafe extern "C" fn(Raw, usize) -> i32;
type Initialize = unsafe extern "C" fn(Raw, *const c_char, *const c_char) -> i32;
type OpenComm = unsafe extern "C" fn(i32, *const u8, usize, *mut Raw) -> i32;
type Close = unsafe extern "C" fn(Raw) -> i32;
type Open =
    unsafe extern "C" fn(i32, *const c_char, *const c_char, *const c_char, Raw, *mut Raw) -> i32;
type Bind = unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, Raw, Raw) -> i32;
type Retire = unsafe extern "C" fn(Raw, Raw, u64) -> i32;
type PrepareRoute = unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, Raw, Raw, Raw, u32) -> i32;
/// Quantized input: `r10_moe_prepare_route_ids_rows`, route ids and weights only.
type PrepareIds = unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, Raw, u32) -> i32;
type PrepareRouteStatus =
    unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, Raw, Raw, Raw, u32, Raw) -> i32;
type Pack = unsafe extern "C" fn(i32, Raw, i64, i64, Raw, Raw, Raw, Raw) -> i32;
type LastError = unsafe extern "C" fn() -> *const c_char;
type Launch = unsafe extern "C" fn(
    *const [usize; 12],
    Raw,
    i32,
    Raw,
    u64,
    i64,
    Raw,
    *const Matrix,
    *const Matrix,
    *const [Raw; 4],
    *const [Raw; 11],
    *mut Matrix,
    *mut LayerError,
) -> i32;
/// Low-latency verify transport: `r10_moe_decode_ll` of liblayer.so.
type LowLatencyLaunch = unsafe extern "C" fn(
    *const [usize; 12],
    *const [usize; 2],
    Raw,
    i32,
    Raw,
    i64,
    Raw,
    *const Matrix,
    *const Matrix,
    *const [Raw; 4],
    *const [Raw; 11],
    *mut Matrix,
    *mut LayerError,
) -> i32;
type LowLatencyOpen = unsafe extern "C" fn(i32, Raw, *mut Raw) -> i32;
type LoadImage = unsafe extern "C" fn(*mut Raw, *const u8) -> i32;
type LoadKernel = unsafe extern "C" fn(*mut Raw, Raw, *const c_char) -> i32;

pub fn unique_id(directory: &Path) -> Result<[u8; COOKIE_BYTES]> {
    let manifest = read_manifest(directory)?;
    let transport = module(directory, &manifest, "libtransport.so")?;
    let make = symbol!(transport, "r5_ep_nccl_unique_id", Cookie);
    let mut cookie = [0; COOKIE_BYTES];
    status(
        unsafe { make(cookie.as_mut_ptr().cast(), cookie.len()) },
        "get NCCL ID",
    )?;
    Ok(cookie)
}

/// A dependency root of the moe bundle (`deepgemm_root`, `deep_ep_root`, `nccl_root`,
/// `cuda_root`): named by the manifest of a measured stage, or, for an installed build whose
/// manifest carries no host path, by the variable the launcher sets
/// (`serve_launch::MOE_ROOTS`). Exactly one of the two.
fn dependency_root(manifest: &Value, key: &str) -> Result<CString> {
    let variable = crate::serve_launch::MOE_ROOTS
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, v)| *v)
        .ok_or_else(|| error(format!("unknown dependency root {key}")))?;
    let from_env = std::env::var(variable).ok().filter(|v| !v.is_empty());
    CString::new(pick_root(manifest, key, variable, from_env)?).map_err(error)
}

fn pick_root(manifest: &Value, key: &str, variable: &str, from_env: Option<String>) -> Result<String> {
    let value = match (manifest[key].as_str(), from_env) {
        (Some(_), Some(_)) => {
            return Err(error(format!(
                "{key} is named by both the moe manifest and {variable}"
            )))
        }
        (Some(v), None) => v.to_owned(),
        (None, Some(v)) => v,
        (None, None) => {
            return Err(error(format!(
                "missing {key} (neither the moe manifest nor {variable} names it)"
            )))
        }
    };
    if !Path::new(&value).is_absolute() {
        return Err(error(format!("{key} must be an absolute path")));
    }
    Ok(value)
}

#[cfg(test)]
mod dependency_root_tests {
    use super::pick_root;
    use serde_json::json;

    #[test]
    fn a_root_comes_from_exactly_one_of_the_manifest_and_the_launcher() {
        let stage = json!({"cuda_root": "/usr/local/cuda"});
        let v = "GLM53F_MOE_CUDA_ROOT";
        assert_eq!(pick_root(&stage, "cuda_root", v, None).unwrap(), "/usr/local/cuda");
        assert_eq!(pick_root(&json!({}), "cuda_root", v, Some("/opt/cuda".into())).unwrap(), "/opt/cuda");
        assert!(pick_root(&stage, "cuda_root", v, Some("/opt/cuda".into())).is_err());
        assert!(pick_root(&json!({}), "cuda_root", v, None).is_err());
        assert!(pick_root(&json!({}), "cuda_root", v, Some("cuda".into())).is_err());
    }
}

fn load_kernel(dir: &Path, manifest: &Value, file: &str, entry: &'static [u8]) -> Result<Raw> {
    let row = &manifest["kernels"][file];
    let path = dir.join(file);
    let meta = std::fs::symlink_metadata(&path).map_err(error)?;
    let image = std::fs::read(&path).map_err(error)?;
    if !meta.is_file()
        || row["bytes"].as_u64() != Some(image.len() as u64)
        || row["fnv1a64"].as_u64() != Some(crate::forward_device::fnv1a64_bytes(&image))
    {
        return Err(error(format!("kernel identity mismatch for {file}")));
    }
    let load = process_symbol!("cuModuleLoadData", LoadImage);
    let function = process_symbol!("cuModuleGetFunction", LoadKernel);
    let mut handle = ptr::null_mut();
    status(
        unsafe { load(&mut handle, image.as_ptr()) },
        "load exact MoE cubin",
    )?;
    let mut entry_ptr = ptr::null_mut();
    status(
        unsafe { function(&mut entry_ptr, handle, entry.as_ptr().cast()) },
        "resolve exact MoE kernel",
    )?;
    // The loaded CUmodule is retained by the one rank process until its CUDA context exits.
    Ok(entry_ptr)
}

fn diagnostic(get: LastError) -> String {
    let raw = unsafe { get() };
    if raw.is_null() {
        return "no native diagnostic".into();
    }
    unsafe { CStr::from_ptr(raw) }
        .to_string_lossy()
        .into_owned()
}

struct Bank {
    gate_up: DeviceBuf,
    gate_up_scales: DeviceBuf,
    down: DeviceBuf,
    down_scales: DeviceBuf,
    /// The gate/up weight rows (and their scales) are interleaved in runs of 8, the layout of
    /// DeepGEMM's Mega MoE kernel: only the prefill layer and Mega MoE read such a bank.
    interleaved: bool,
    /// The Mega MoE scales of this bank's weights.
    mega: Option<MegaScales>,
}

/// One UE8M0 exponent per row and 32 columns, four to an int32 word, in the UTCCP order the
/// Mega MoE kernel reads (`mega::mega_scales`); the gate/up rows in the bank's interleaved
/// order.
struct MegaScales {
    gate_up: DeviceBuf,
    down: DeviceBuf,
}

/// Load-time scratch of the in-place interleave: one expert's gate/up weights and one
/// layer's gate/up scales.
struct InterleaveStage {
    weights: DeviceBuf,
    scales: DeviceBuf,
    fence: Event,
}

impl InterleaveStage {
    fn alloc() -> Result<Self> {
        Ok(Self {
            weights: alloc(2 * INTERMEDIATE * HIDDEN)?,
            scales: alloc(LOCAL_EXPERTS * 2 * INTERMEDIATE * (HIDDEN / 512) * 4)?,
            fence: Event::new_disable_timing().map_err(error)?,
        })
    }
}

/// The Mega MoE scales (`mega::mega_scales`) of `groups` packed projections of `rows` x
/// `columns` whose release scales are `release` (complete, not interleaved), in a new buffer.
pub(crate) fn upload_mega_scales(
    release: &DeviceBuf,
    groups: usize,
    rows: usize,
    columns: usize,
    interleave: bool,
) -> Result<DeviceBuf> {
    let mut bytes = vec![0u8; release.bytes()];
    release.read(0, &mut bytes).map_err(error)?;
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect();
    let mega = mega::mega_scales(&words, groups, rows, columns, interleave)?;
    let bytes: Vec<u8> = mega.iter().flat_map(|word| word.to_le_bytes()).collect();
    let mut buffer = alloc(bytes.len())?;
    buffer.write(0, &bytes).map_err(error)?;
    Ok(buffer)
}

impl Bank {
    fn alloc() -> Result<Self> {
        Ok(Self {
            gate_up: alloc(LOCAL_EXPERTS * 2 * INTERMEDIATE * HIDDEN)?,
            gate_up_scales: alloc(LOCAL_EXPERTS * 2 * INTERMEDIATE * (HIDDEN / 512) * 4)?,
            down: alloc(LOCAL_EXPERTS * HIDDEN * INTERMEDIATE)?,
            down_scales: alloc(LOCAL_EXPERTS * HIDDEN * (INTERMEDIATE / 512) * 4)?,
            interleaved: false,
            mega: None,
        })
    }

    /// Allocate a bank directly in Mega MoE 1x32 MXFP8 layout (interleaved gate/up weights and
    /// UTCCP-ordered 1x32 UE8M0 scales; no unused 128x128 release scales).
    fn alloc_mega_mxfp8() -> Result<(Self, usize)> {
        let gate_up_rows = 2 * INTERMEDIATE;
        let mega_gu = alloc(LOCAL_EXPERTS * (HIDDEN / 128) * gate_up_rows * 4)?;
        let mega_down = alloc(LOCAL_EXPERTS * (INTERMEDIATE / 128) * HIDDEN * 4)?;
        let scale_bytes = mega_gu.bytes() + mega_down.bytes();
        let bank = Self {
            gate_up: alloc(LOCAL_EXPERTS * gate_up_rows * HIDDEN)?,
            gate_up_scales: DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 0),
            down: alloc(LOCAL_EXPERTS * HIDDEN * INTERMEDIATE)?,
            down_scales: DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 0),
            interleaved: true,
            mega: Some(MegaScales { gate_up: mega_gu, down: mega_down }),
        };
        Ok((bank, scale_bytes))
    }

    /// Make this packed bank the Mega MoE layout: derive the Mega MoE scales from the
    /// release scales, then interleave the gate/up weights (one expert at a time through
    /// `stage`) and their release scales in place. Returns the bytes the Mega MoE scales add.
    fn prepare_mega(&mut self, stream: &Stream, stage: &InterleaveStage) -> Result<usize> {
        if self.interleaved || self.mega.is_some() {
            return Err(error("a bank is made the Mega MoE layout once"));
        }
        let gate_up_rows = 2 * INTERMEDIATE;
        let scales = MegaScales {
            gate_up: upload_mega_scales(&self.gate_up_scales, LOCAL_EXPERTS, gate_up_rows, HIDDEN, true)?,
            down: upload_mega_scales(&self.down_scales, LOCAL_EXPERTS, HIDDEN, INTERMEDIATE, false)?,
        };
        let expert = gate_up_rows * HIDDEN;
        for local in 0..LOCAL_EXPERTS {
            let slot = DeviceBuf::from_dev_ptr(self.gate_up.ptr_at(local * expert).cast_mut(), expert);
            // Safety: the stage and the slot each hold one expert's weights; both stay alive
            // until the fence below, and the stream orders the copy before the interleave.
            unsafe { d2d_async(stream, stage.weights.ptr().cast_mut(), slot.ptr(), expert) }.map_err(error)?;
            interleave_async(stream, &slot, &stage.weights, 1, gate_up_rows, HIDDEN).map_err(error)?;
        }
        let scale_bytes = self.gate_up_scales.bytes();
        if stage.scales.bytes() < scale_bytes {
            return Err(error("the interleave stage is smaller than a layer's gate/up scales"));
        }
        // Safety: as above, for the layer's gate/up scales.
        unsafe { d2d_async(stream, stage.scales.ptr().cast_mut(), self.gate_up_scales.ptr(), scale_bytes) }
            .map_err(error)?;
        interleave_async(
            stream,
            &self.gate_up_scales,
            &stage.scales,
            LOCAL_EXPERTS * (HIDDEN / 512),
            gate_up_rows,
            4,
        )
        .map_err(error)?;
        fence_kernel_writes(stream, &stage.fence, "Mega MoE bank interleave")?;
        let added = scales.gate_up.bytes() + scales.down.bytes();
        self.interleaved = true;
        self.mega = Some(scales);
        Ok(added)
    }

    fn abi(&self) -> [Raw; 4] {
        [
            raw(&self.gate_up),
            raw(&self.gate_up_scales),
            raw(&self.down),
            raw(&self.down_scales),
        ]
    }
}

/// Debug switch `GLM53F_DEBUG_INTERLEAVE_CHECK`: every extend layer runs a second round on the
/// same staged rows and the two combine results are compared byte for byte; the first
/// (release) result is the one handed on. With `1` the second round reads a copy of the
/// layer's gate/up weights and scales interleaved in runs of 8 (the order of DeepGEMM's Mega
/// MoE kernel) through the prefill library's interleaved entry; with `control` it reads the
/// release bank again, the round-to-round yardstick. Every rank prints one
/// `GLM53F_INTERLEAVE_CHECK` line per pass and one per mismatching layer. Extend passes only,
/// without the combine overlap; for qualification runs, never for serving.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CheckMode {
    Interleaved,
    Control,
}

struct InterleaveCheck {
    mode: CheckMode,
    gate_up: DeviceBuf,
    gate_up_scales: DeviceBuf,
    release: DeviceBuf,
    host: [Vec<u8>; 2],
    fence: Event,
    compared_layers: u64,
    compared_rows: u64,
    mismatched_layers: u64,
}

impl InterleaveCheck {
    fn requested() -> Result<Option<CheckMode>> {
        match std::env::var("GLM53F_DEBUG_INTERLEAVE_CHECK").as_deref() {
            Err(_) | Ok("") | Ok("0") => Ok(None),
            Ok("1") => Ok(Some(CheckMode::Interleaved)),
            Ok("control") => Ok(Some(CheckMode::Control)),
            Ok(_) => Err(error("GLM53F_DEBUG_INTERLEAVE_CHECK must be 0, 1 or control")),
        }
    }

    fn alloc(mode: CheckMode, rows: usize) -> Result<Self> {
        let bytes = rows * HIDDEN * 2;
        Ok(Self {
            mode,
            gate_up: alloc(LOCAL_EXPERTS * 2 * INTERMEDIATE * HIDDEN)?,
            gate_up_scales: alloc(LOCAL_EXPERTS * 2 * INTERMEDIATE * (HIDDEN / 512) * 4)?,
            release: alloc(bytes)?,
            host: [vec![0; bytes], vec![0; bytes]],
            fence: Event::new_disable_timing().map_err(error)?,
            compared_layers: 0,
            compared_rows: 0,
            mismatched_layers: 0,
        })
    }

    /// Write the interleaved copy of `bank`'s gate/up weights and scales on `stream`.
    fn interleave(&self, stream: &Stream, bank: &Bank) -> Result<()> {
        interleave_async(stream, &self.gate_up, &bank.gate_up, LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN)
            .map_err(error)?;
        interleave_async(
            stream,
            &self.gate_up_scales,
            &bank.gate_up_scales,
            LOCAL_EXPERTS * (HIDDEN / 512),
            2 * INTERMEDIATE,
            4,
        )
        .map_err(error)
    }

    /// Compare the saved release result with `second` (both complete), count and report.
    fn compare(&mut self, rank: i32, layer: u16, rows: i64, second: &Matrix) -> Result<()> {
        let bytes = rows as usize * HIDDEN * 2;
        let [release, other] = &mut self.host;
        self.release.read(0, &mut release[..bytes]).map_err(error)?;
        DeviceBuf::from_dev_ptr(second.data.cast(), bytes)
            .read(0, &mut other[..bytes])
            .map_err(error)?;
        self.compared_layers += 1;
        self.compared_rows += rows as u64;
        if release[..bytes] != other[..bytes] {
            self.mismatched_layers += 1;
            let differing = release[..bytes].iter().zip(&other[..bytes]).filter(|(a, b)| a != b).count();
            let first = release[..bytes].iter().zip(&other[..bytes]).position(|(a, b)| a != b).unwrap_or(0);
            eprintln!(
                "GLM53F_INTERLEAVE_CHECK rank={rank} mode={:?} layer={layer} rows={rows} mismatched_bytes={differing} first_row={} first_column={}",
                self.mode,
                first / (HIDDEN * 2),
                first % (HIDDEN * 2) / 2
            );
        }
        Ok(())
    }
}

/// Mega MoE verify (and extend, with `GLM53F_MEGA_MOE_EXTEND`): DeepGEMM's entries, the
/// symmetric buffer every rank mapped, the C10/TVM stream scope and the padded route the
/// router writes for each layer. `R` below is the buffer's most rows of one call
/// (`MEGA_ROWS`, or `MEGA_EXTEND_ROWS` with extend on).
struct MegaVerify {
    ffi: mega::Ffi,
    buffer: mega::SymBuffer,
    scope: mega::Scope,
    fast_math: bool,
    /// `i` at byte offset `16 * i` for i in 0..=R: the live-row count of the router's padded
    /// top-k, passed by address (16-byte aligned, as the native top-k requires).
    live_rows: DeviceBuf,
    /// `[R][TOP_K]` int32 expert ids, -1 past the live rows.
    ids: DeviceBuf,
    /// `[R][TOP_K]` FP32 weights times the routed scaling factor, 0 past the live rows.
    weights: DeviceBuf,
    /// Shared-expert scale copies per call: 1, or under a debug switch 0
    /// (`GLM53F_DEBUG_MEGA_SKIP_SHARED_SF=1`: the shared expert reads stale scales) or 2
    /// (`GLM53F_DEBUG_MEGA_SHARED_SF_TWICE=1`: the same data written twice, to time one copy).
    shared_sf_copies: u8,
    /// Debug only (`GLM53F_DEBUG_MEGA_COMPARE=1`): Mega MoE beside the release path.
    probe: Option<MegaProbe>,
}

impl MegaVerify {
    const LIVE_STRIDE: usize = 16;

    fn open(ffi: mega::Ffi, buffer: mega::SymBuffer, scope: Raw) -> Result<Self> {
        let rows = buffer.capacity.rows();
        let mut live_rows = alloc((rows + 1) * Self::LIVE_STRIDE)?;
        let mut table = vec![0u8; live_rows.bytes()];
        for (rows, entry) in table.chunks_exact_mut(Self::LIVE_STRIDE).enumerate() {
            entry[..4].copy_from_slice(&(rows as i32).to_le_bytes());
        }
        live_rows.write(0, &table).map_err(error)?;
        let probe = if mega_debug_switch("GLM53F_DEBUG_MEGA_COMPARE")? { Some(MegaProbe::alloc(rows)?) } else { None };
        Ok(Self {
            ffi,
            buffer,
            scope: unsafe { std::mem::transmute::<Raw, mega::Scope>(scope) },
            fast_math: mega_fast_math()?,
            live_rows,
            ids: alloc(rows * TOP_K * 4)?,
            weights: alloc(rows * TOP_K * 4)?,
            shared_sf_copies: mega::shared_sf_copies(
                mega_debug_switch("GLM53F_DEBUG_MEGA_SKIP_SHARED_SF")?,
                mega_debug_switch("GLM53F_DEBUG_MEGA_SHARED_SF_TWICE")?,
            )?,
            probe,
        })
    }

    /// The buffer takes extend calls (`GLM53F_MEGA_MOE_EXTEND`).
    fn extend(&self) -> bool {
        self.buffer.capacity == mega::Capacity::Extend
    }

    /// Extend passes serve Mega MoE: extend calls on, and no comparison (which serves the
    /// release path and runs the extend calls beside it).
    fn serves_extend(&self) -> bool {
        self.extend() && self.probe.is_none()
    }
}

/// Debug-only comparison (`GLM53F_DEBUG_MEGA_COMPARE=1`): on every extend-pass layer of the
/// Mega MoE range, rows of the MLP input are staged before the release path (shared MLP, MoE,
/// merge) runs on them; after it, every rank runs Mega MoE on the staged rows (idle ranks with
/// none) and the two contributions are compared on the host. The release result is the one
/// served. Without `GLM53F_MEGA_MOE_EXTEND` the first `MEGA_ROWS` rows are staged and run as a
/// padded verify call; with it, all rows, as the extend call that would serve them (the extend
/// kernel of its row count). Every compared layer waits on the host, so a run with it on is
/// not a timing run. The first `SF_CHECKS` calls also check the shared-expert scale copy
/// against the host row table.
struct MegaProbe {
    input: DeviceBuf,
    output: DeviceBuf,
    staged_rows: Option<usize>,
    stats: CompareStats,
}

impl MegaProbe {
    const SF_CHECKS: usize = 8;

    /// Staging for up to `rows` rows (the buffer's most rows of one call).
    fn alloc(rows: usize) -> Result<Self> {
        Ok(Self {
            input: alloc(rows * HIDDEN * 2)?,
            output: alloc(rows * HIDDEN * 2)?,
            staged_rows: None,
            stats: CompareStats::default(),
        })
    }
}

/// One comparison of BF16 rows: DeepGEMM's `calc_diff` (1 - 2 sum(xy) / (sum(x^2) + sum(y^2)),
/// in f64, 0 when both are zero), the largest absolute difference and the non-finite values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Diff {
    pub calc_diff: f64,
    pub max_abs: f64,
    pub nonfinite: usize,
}

pub(crate) fn bf16_diff(x: &[u8], y: &[u8]) -> Diff {
    let value = |b: &[u8]| f64::from(f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16));
    let (mut xy, mut xx, mut yy, mut max_abs, mut nonfinite) = (0f64, 0f64, 0f64, 0f64, 0usize);
    for (a, b) in x.chunks_exact(2).zip(y.chunks_exact(2)) {
        let (a, b) = (value(a), value(b));
        if !a.is_finite() || !b.is_finite() {
            nonfinite += 1;
            continue;
        }
        xy += a * b;
        xx += a * a;
        yy += b * b;
        max_abs = max_abs.max((a - b).abs());
    }
    let denominator = xx + yy;
    let calc_diff = if denominator == 0.0 { 0.0 } else { 1.0 - 2.0 * xy / denominator };
    Diff { calc_diff, max_abs, nonfinite }
}

#[derive(Default)]
struct CompareStats {
    compares: u64,
    idle: u64,
    rows: u64,
    sum: f64,
    worst: Option<(f64, u16, usize)>,
    over: u64,
    nonfinite: u64,
    sf_checks: usize,
    sf_mismatched: usize,
    alarms: u32,
    /// (BLOCK_M, Mega MoE calls with it), idle calls included, in first-call order.
    block_m_calls: Vec<(usize, u64)>,
}

impl CompareStats {
    const LIMIT: f64 = 0.01;
    const FIRST_LINES: u64 = 75;
    const SUMMARY_EVERY: u64 = 750;
    const ALARM_LINES: u32 = 50;

    fn record(&mut self, rank: i32, layer: u16, rows: usize, diff: Diff) {
        self.compares += 1;
        self.rows += rows as u64;
        self.sum += diff.calc_diff;
        if self.worst.is_none_or(|(worst, _, _)| diff.calc_diff > worst) {
            self.worst = Some((diff.calc_diff, layer, rows));
        }
        let alarm = diff.calc_diff >= Self::LIMIT || diff.nonfinite > 0;
        self.over += u64::from(diff.calc_diff >= Self::LIMIT);
        self.nonfinite += diff.nonfinite as u64;
        if alarm && self.alarms < Self::ALARM_LINES {
            self.alarms += 1;
            eprintln!(
                "GLM53F_MEGA_COMPARE_ALARM rank={rank} layer={layer} rows={rows} calc_diff={:.3e} max_abs={:.4e} nonfinite={}",
                diff.calc_diff, diff.max_abs, diff.nonfinite
            );
        } else if self.compares <= Self::FIRST_LINES {
            eprintln!(
                "GLM53F_MEGA_COMPARE rank={rank} layer={layer} rows={rows} calc_diff={:.3e} max_abs={:.4e}",
                diff.calc_diff, diff.max_abs
            );
        }
        if self.compares % Self::SUMMARY_EVERY == 0 {
            self.summary(rank);
        }
    }

    /// Count one Mega MoE call that ran with `block_m`.
    fn call(&mut self, block_m: usize) {
        match self.block_m_calls.iter_mut().find(|(b, _)| *b == block_m) {
            Some((_, calls)) => *calls += 1,
            None => self.block_m_calls.push((block_m, 1)),
        }
    }

    fn summary(&self, rank: i32) {
        let (worst, layer, rows) = self.worst.unwrap_or((0.0, 0, 0));
        let mut block_m_calls = self.block_m_calls.clone();
        block_m_calls.sort_unstable();
        let block_m_calls: Vec<String> = block_m_calls.iter().map(|(b, n)| format!("{b}:{n}")).collect();
        eprintln!(
            "GLM53F_MEGA_COMPARE_SUMMARY rank={rank} compares={} idle_calls={} rows={} mean={:.3e} worst={:.3e} worst_layer={layer} worst_rows={rows} over_0.01={} nonfinite={} sf_checks={} sf_mismatched_words={} block_m_calls={}",
            self.compares,
            self.idle,
            self.rows,
            if self.compares == 0 { 0.0 } else { self.sum / self.compares as f64 },
            worst,
            self.over,
            self.nonfinite,
            self.sf_checks,
            self.sf_mismatched,
            block_m_calls.join(",")
        );
    }
}

struct ColdPack<'a> {
    rank: i32,
    stream: &'a Stream,
    pack: Pack,
    last_error: LastError,
    weights: DeviceBuf,
    scales: DeviceBuf,
    fence: Event,
}

impl ColdPack<'_> {
    /// The checkpoint reads of one packed projection group, in packing order.
    fn requests(prefix: &str, projections: &[&str], shape: (usize, usize)) -> Vec<(String, usize)> {
        let (n, k) = shape;
        let length = (n / projections.len()) * k;
        let scale_len = length / (128 * 128) * 4;
        let mut requests = Vec::with_capacity(projections.len() * 2);
        for role in projections {
            requests.push((format!("{prefix}.{role}.weight"), length));
            requests.push((format!("{prefix}.{role}.weight_scale_inv"), scale_len));
        }
        requests
    }

    /// Pack one projection group from its already read checkpoint bytes.
    fn one(
        &mut self,
        bytes: &[Vec<u8>],
        prefix: &str,
        projections: &[&str],
        shape: (usize, usize),
        local: usize,
        packed: (&DeviceBuf, &DeviceBuf),
    ) -> Result<()> {
        let (n, k) = shape;
        let length = (n / projections.len()) * k;
        let scale_len = length / (128 * 128) * 4;
        let requests = Self::requests(prefix, projections, shape);
        if bytes.len() != requests.len()
            || bytes
                .iter()
                .zip(&requests)
                .any(|(row, (_, size))| row.len() != *size)
        {
            return Err(error(format!("wrong checkpoint extent at {prefix}")));
        }
        use crate::forward_device::capacity_worker::startup_detail as detail;
        let copied = std::time::Instant::now();
        for (index, pair) in bytes.chunks_exact(2).enumerate() {
            self.weights
                .write(index * length, &pair[0])
                .map_err(error)?;
            self.scales
                .write(index * scale_len, &pair[1])
                .map_err(error)?;
        }
        detail::add(&detail::EXPERT_COPY_NS, copied);
        let packed_at = std::time::Instant::now();
        let output = packed.0.ptr_at(local * n * k).cast_mut().cast();
        let scale_out = packed.1.ptr_at(local * n * (k / 512) * 4).cast_mut().cast();
        let rc = unsafe {
            (self.pack)(
                self.rank,
                self.stream.as_raw(),
                n as i64,
                k as i64,
                raw(&self.weights),
                raw(&self.scales),
                output,
                scale_out,
            )
        };
        if fence_kernel_writes(self.stream, &self.fence, "cold native expert packing").is_err() {
            eprintln!("r5-native-moe: cold packing completion is unknown");
            std::process::abort();
        }
        detail::add(&detail::EXPERT_PACK_NS, packed_at);
        if rc != 0 {
            return Err(error(format!(
                "pack {prefix}: {}",
                diagnostic(self.last_error)
            )));
        }
        Ok(())
    }

    /// Requantize one expert projection directly from checkpoint block-FP8 bytes into SM100
    /// Mega MoE 1x32 MXFP8 weights (interleaved when `interleave`) and UTCCP 1x32 UE8M0 scales.
    #[allow(clippy::too_many_arguments)]
    fn one_mega_mxfp8(
        &mut self,
        bytes: &[Vec<u8>],
        prefix: &str,
        projections: &[&str],
        shape: (usize, usize),
        local: usize,
        packed: (&DeviceBuf, &DeviceBuf),
        interleave: bool,
    ) -> Result<()> {
        let (n, k) = shape;
        let length = (n / projections.len()) * k;
        let scale_len = length / (128 * 128) * 4;
        let requests = Self::requests(prefix, projections, shape);
        if bytes.len() != requests.len()
            || bytes.iter().zip(&requests).any(|(row, (_, size))| row.len() != *size)
        {
            return Err(error(format!("wrong checkpoint extent at {prefix}")));
        }
        use crate::forward_device::capacity_worker::startup_detail as detail;
        let copied = std::time::Instant::now();
        for (index, pair) in bytes.chunks_exact(2).enumerate() {
            self.weights.write(index * length, &pair[0]).map_err(error)?;
            self.scales.write(index * scale_len, &pair[1]).map_err(error)?;
        }
        detail::add(&detail::EXPERT_COPY_NS, copied);
        let packed_at = std::time::Instant::now();
        let w_bytes = n * k;
        let s_bytes = (k / 128) * n * 4;
        let dst_w = DeviceBuf::from_dev_ptr(packed.0.ptr_at(local * w_bytes).cast_mut(), w_bytes);
        let dst_s = DeviceBuf::from_dev_ptr(packed.1.ptr_at(local * s_bytes).cast_mut(), s_bytes);
        glm53f_kernels::glm53f::megamoe::pack_mxfp8_1x32_async(
            self.stream,
            &self.weights,
            &self.scales,
            &dst_w,
            &dst_s,
            n,
            k,
            interleave,
        )
        .map_err(error)?;
        if fence_kernel_writes(self.stream, &self.fence, "cold mega mxfp8 expert packing").is_err() {
            eprintln!("r5-native-moe: cold mega mxfp8 packing completion is unknown");
            std::process::abort();
        }
        detail::add(&detail::EXPERT_PACK_NS, packed_at);
        Ok(())
    }
}

/// The process-lifetime low-latency transport session and its entry points.
struct LowLatency {
    session: usize,
    ops: [usize; 2],
    launch: LowLatencyLaunch,
    last_error: LastError,
}

struct Session {
    id: usize,
    comm: usize,
    close: Close,
    abort: Close,
    last_error: LastError,
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.id != 0 && unsafe { (self.close)(self.id as Raw) } != 0 {
            eprintln!("r5-native-moe: close: {}", diagnostic(self.last_error));
            std::process::abort();
        }
        if self.comm != 0 && unsafe { (self.abort)(self.comm as Raw) } != 0 {
            eprintln!("r5-native-moe: NCCL retirement failed");
            std::process::abort();
        }
    }
}

pub type Bf16Consumer<'a> = dyn FnMut(&DeviceBuf) -> Result<()> + 'a;

pub enum Output<'a> {
    F32(&'a mut DeviceBuf),
    ConsumeBf16(&'a mut Bf16Consumer<'a>),
}

pub struct Active<'a> {
    pub input: &'a DeviceBuf,
    pub input_bf16: bool,
    pub ids: &'a DeviceBuf,
    pub weights: &'a DeviceBuf,
    pub output: Output<'a>,
}

#[path = "r5_native_moe_prefill.rs"]
mod prefill;

#[path = "r5_native_moe_mega.rs"]
mod mega;

/// Combine overlap: a submitted extend layer, its combine still running.
struct Pending {
    layer: u16,
    rows: i64,
    result: Matrix,
}

pub struct Runtime {
    session: Session,
    prefill: Option<prefill::Prefill>,
    extend: bool,
    /// Normal-capacity sessions only: the masked decode layer matches this session.
    decode_capable: bool,
    /// Verify (non-extend) passes go through DeepEP's low-latency transport.
    low_latency: Option<LowLatency>,
    /// Quantized input: entries for input rows the caller already quantized into the transport frame
    /// (route ids only, and the decode layer without its input quantization).
    prepare_ids: Option<PrepareIds>,
    decode_quantized: Option<Launch>,
    /// Quantized-input bisection (bundle key `quantized_input_variant: "dense_frame_only"`): the
    /// shared MLP still quantizes into the frame, but the MoE quantizes its rows again.
    dense_frame_only: bool,
    /// Combine overlap (bundle key `extend_combine_overlap_sms`): the extend combine runs on
    /// DeepEP's communication stream with this many SMs while the caller computes beside it.
    combine_overlap_sms: Option<i32>,
    /// Combine overlap: the layer whose asynchronous combine was submitted and not yet finished.
    pending: Option<Pending>,
    /// Bundle key `deepgemm_pdl`: DeepGEMM launches with PDL in this process.
    deepgemm_pdl: bool,
    /// The transport library's verify-step graph entry points, when it links them.
    verify_graph: Option<crate::verify_graph::Api>,
    geometry: budget::Geometry,
    owner: ThreadId,
    rank: i32,
    bound_stream: usize,
    pub stream: Arc<Mutex<Stream>>,
    launch: Launch,
    prepare_route: PrepareRoute,
    prepare_route_bf16: Option<PrepareRoute>,
    prepare_route_status: Option<PrepareRouteStatus>,
    retire: Retire,
    ops: [usize; 12],
    bank: Vec<Bank>,
    scratch: Vec<DeviceBuf>,
    bf16: DeviceBuf,
    ids: DeviceBuf,
    routes: DeviceBuf,
    invalid: DeviceBuf,
    sequence: u64,
    next_layer: u16,
    /// One past the last routed layer of every pass: 78, or 79 with the MTP layer.
    end_layer: u16,
    failed: bool,
    /// Debug: the gate/up interleave check of extend layers.
    check: Option<InterleaveCheck>,
    /// Verify passes of the trunk's routed layers run Mega MoE.
    mega: Option<MegaVerify>,
}

impl Runtime {
    pub fn new(
        dir: &Path,
        rank: i32,
        stream: Arc<Mutex<Stream>>,
        src: &dyn HostBytes,
        cookie: &[u8; COOKIE_BYTES],
    ) -> Result<Self> {
        Self::new_with_geometry(
            dir,
            rank,
            stream,
            src,
            cookie,
            budget::Geometry::legacy(),
            END_LAYER,
        )
    }
    /// The capacity owner; `mtp` adds the MTP layer 78's local experts as a last layer.
    pub(crate) fn new_normal_capacity(
        dir: &Path,
        rank: i32,
        stream: Arc<Mutex<Stream>>,
        src: &dyn HostBytes,
        cookie: &[u8; COOKIE_BYTES],
        mtp: bool,
    ) -> Result<Self> {
        Self::new_with_geometry(
            dir,
            rank,
            stream,
            src,
            cookie,
            budget::Geometry::capacity_normal(prefill::Config::normal_input_capacity()?),
            if mtp { MTP_END_LAYER } else { END_LAYER },
        )
    }
    fn new_with_geometry(
        dir: &Path,
        rank: i32,
        stream: Arc<Mutex<Stream>>,
        src: &dyn HostBytes,
        cookie: &[u8; COOKIE_BYTES],
        geometry: budget::Geometry,
        end_layer: u16,
    ) -> Result<Self> {
        if !(0..8).contains(&rank) || current_device_index() != rank {
            return Err(error("expected the rank's current device"));
        }
        let manifest = read_manifest(dir)?;
        let config = prefill::Config::requested()?;
        if geometry.normal_only && (config.is_none() || !bf16_input_requested()?) {
            return Err(error(
                "explicit normal-capacity profile requires its BF16 prefill backend",
            ));
        }

        let transport = match config.as_ref() {
            Some(config) => config.transport()?,
            None => module(dir, &manifest, "libtransport.so")?,
        };
        if geometry.normal_only {
            let tokens = symbol!(
                transport,
                "r5_ep_token_capacity",
                unsafe extern "C" fn() -> i32
            );
            let grouped = symbol!(
                transport,
                "r5_ep_group_capacity",
                unsafe extern "C" fn() -> i32
            );
            if unsafe { tokens() } != geometry.input as i32
                || unsafe { grouped() } != geometry.grouped as i32
            {
                return Err(error(
                    "ordinary transport capacity differs from its workspace ledger",
                ));
            }
        }
        let gemm = module(dir, &manifest, "libgemm.so")?;
        let quant = module(dir, &manifest, "libquant.so")?;
        let repack = module(dir, &manifest, "librepack.so")?;
        let flat = module(dir, &manifest, "libinput_quant.so")?;
        let prefill = config
            .as_ref()
            .map(|config| config.open(&transport, &flat, geometry))
            .transpose()?;
        let activation = module(dir, &manifest, "libactivation_quant.so")?;
        let layer = module(dir, &manifest, "liblayer.so")?;
        // A bundle that sets `low_latency_verify` routes every verify pass through
        // DeepEP's low-latency (NVSHMEM, NVLink P2P) transport; extend passes keep the
        // normal-capacity session.
        let dense_frame_only = match &manifest["quantized_input_variant"] {
            Value::Null => false,
            Value::String(variant) if variant == "dense_frame_only" => true,
            _ => return Err(error("unknown quantized_input_variant")),
        };
        let combine_overlap_sms = match &manifest["extend_combine_overlap_sms"] {
            Value::Null => None,
            Value::Number(sms) => match sms.as_u64() {
                Some(sms @ 2..=146) if sms % 2 == 0 => Some(sms as i32),
                _ => return Err(error("extend_combine_overlap_sms must be even, in 2..=146")),
            },
            _ => return Err(error("extend_combine_overlap_sms must be a number")),
        };
        let deepgemm_pdl = match &manifest["deepgemm_pdl"] {
            Value::Null => false,
            Value::Bool(flag) => *flag,
            _ => return Err(error("deepgemm_pdl must be a boolean")),
        };
        if combine_overlap_sms.is_some()
            && !prefill.as_ref().is_some_and(|prefill| prefill.accepts_async_combine())
        {
            return Err(error("extend_combine_overlap_sms needs the asynchronous combine libraries"));
        }
        let low_latency_requested = match &manifest["low_latency_verify"] {
            Value::Null => false,
            Value::Bool(flag) => *flag,
            _ => return Err(error("low_latency_verify must be a boolean")),
        };
        let low_latency_symbols = if low_latency_requested {
            if !geometry.normal_only {
                return Err(error("the low-latency transport serves the capacity profile only"));
            }
            let slab_rows = symbol!(layer, "r10_moe_decode_ll_slab_rows", unsafe extern "C" fn() -> i32);
            if unsafe { slab_rows() } != MAX_M as i32 {
                return Err(error("low-latency slab rows differ from the masked GEMM rows"));
            }
            Some((
                symbol!(transport, "r10_ep_ll_open", LowLatencyOpen),
                [
                    transport.symbol(b"r10_ep_ll_dispatch\0")? as usize,
                    transport.symbol(b"r10_ep_ll_combine\0")? as usize,
                ],
                symbol!(layer, "r10_moe_decode_ll", LowLatencyLaunch),
                symbol!(transport, "r10_ep_ll_last_error", LastError),
            ))
        } else {
            None
        };
        // A normal-capacity session may also serve decode steps through the masked layer
        // when that layer was built for this session's expanded row count and the
        // combine source can hold every expanded row. Older layer builds lack the symbol
        // and keep decode on the normal transport.
        let decode_capable = !geometry.normal_only || low_latency_requested || match layer.symbol(b"r5_moe_decode_group_capacity\0") {
            Ok(raw) => {
                let capacity = unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(raw) };
                let built = unsafe { capacity() };
                built == geometry.grouped as i32 && geometry.output >= geometry.grouped
            }
            Err(_) => false,
        };
        let packing = module(dir, &manifest, "libweight_pack.so")?;
        let route = module(dir, &manifest, "libroute_frame.so")?;
        if geometry.normal_only {
            let capacity = symbol!(
                route,
                "r5_route_token_capacity",
                unsafe extern "C" fn() -> i32
            );
            if unsafe { capacity() } != geometry.input as i32 {
                return Err(error(
                    "route staging capacity differs from ordinary transport",
                ));
            }
        }

        let route_status = crate::r7_bf16_chain::requested(crate::r7_bf16_chain::MOE_STATUS)?;
        if route_status
            && (!bf16_input_requested()?
                || !crate::r7_status_reset::requested(crate::r7_status_reset::Owner::Moe)?)
        {
            return Err(error(
                "route status requires BF16 input and the idle SM reset",
            ));
        }
        let launch = if route_status {
            symbol!(layer, "r7_moe_decode_route_status", Launch)
        } else {
            symbol!(layer, "r5_moe_decode_eager", Launch)
        };
        let initializer = module(dir, &manifest, "libdeepgemm_init.so")?;
        let init = symbol!(initializer, "r5_deepgemm_initialize", Initialize);
        let vendor_init = Module::process_symbol(b"__tvm_ffi_init\0")?;
        let package = dependency_root(&manifest, "deepgemm_root")?;
        let cuda = dependency_root(&manifest, "cuda_root")?;
        status(
            unsafe { init(vendor_init, package.as_ptr(), cuda.as_ptr()) },
            "initialize DeepGEMM provider",
        )?;
        let prepare_route = symbol!(route, "r5_moe_prepare_route_rows", PrepareRoute);
        // Each mode admits quantized input when its layer library has the entry: the
        // prefill layer for extend passes, the decode layer for verify passes.
        let prepare_ids = route
            .symbol(b"r10_moe_prepare_route_ids_rows\0")
            .ok()
            .filter(|_| !route_status)
            .map(|raw| unsafe { std::mem::transmute::<Raw, PrepareIds>(raw) });
        let decode_quantized = layer
            .symbol(b"r10_moe_decode_quantized\0")
            .ok()
            .filter(|_| !route_status && decode_quantized_requested())
            .map(|raw| unsafe { std::mem::transmute::<Raw, Launch>(raw) });
        let prepare_route_bf16 = if bf16_input_requested()? {
            Some(symbol!(
                route,
                "r6_moe_prepare_bf16_route_rows",
                PrepareRoute
            ))
        } else {
            None
        };
        let prepare_route_status = if route_status {
            type Prepare = unsafe extern "C" fn() -> i32;
            let prepare = symbol!(route, "r7_moe_prepare_route_status", Prepare);
            status(unsafe { prepare() }, "preload fused route status producer")?;
            eprintln!("GLM53F_R7_MOE_STATUS_IN_ROUTE rank={rank} prepared=1");
            Some(symbol!(
                route,
                "r7_moe_prepare_bf16_route_status",
                PrepareRouteStatus
            ))
        } else {
            None
        };
        let retire = symbol!(transport, "r5_ep_retire_ordered", Retire);
        let check = symbol!(transport, "r5_ep_last_error", LastError);
        // The bundle key `sm_status_reset` turns the idle-SM status reset on for production
        // stages, whose workers see no GLM53F_R7_* environment: the expand's overflow flag is
        // cleared by a one-word kernel instead of a memset, which in a CUDA graph is a
        // non-kernel node with several microseconds of scheduling around it.
        let sm_status_reset = crate::r7_status_reset::requested(crate::r7_status_reset::Owner::Moe)?
            || match &manifest["sm_status_reset"] {
                Value::Null | Value::Bool(false) => false,
                Value::Bool(true) => true,
                _ => return Err(error("sm_status_reset must be a boolean")),
            };
        let expand = if sm_status_reset {
            type BindStatusReset = unsafe extern "C" fn(Raw) -> i32;
            let reset = load_kernel(dir, &manifest, "reset.cubin", b"glm53f_r7_zero_u32\0")?;
            let bind_reset = symbol!(repack, "r7_moe_bind_status_reset", BindStatusReset);
            status(unsafe { bind_reset(reset) }, "preload MoE SM status reset")?;
            eprintln!("GLM53F_R7_MOE_STATUS_RESET rank={rank} prepared=1");
            repack.symbol(b"r7_moe_expand\0")?
        } else {
            repack.symbol(b"r5_moe_expand\0")?
        };
        let ops = [
            transport.symbol(b"r5_ep_dispatch\0")?,
            transport.symbol(b"r5_ep_combine\0")?,
            quant.symbol(b"r5_moe_quantize\0")?,
            expand,
            repack.symbol(b"r5_moe_compact\0")?,
            gemm.symbol(b"r5_deepgemm_masked_on_stream\0")?,
            flat.symbol(b"__tvm_ffi_per_token_group_quant\0")?,
            activation.symbol(b"__tvm_ffi_per_token_group_quant\0")?,
            Module::process_symbol(b"__tvm_ffi_m_grouped_fp8_fp4_gemm_nt_masked\0")?,
            Module::process_symbol(b"TVMFFIEnvSetStream\0")?,
            load_kernel(
                dir,
                &manifest,
                "expand.cubin",
                b"_fwd_kernel_expand_to_masked_slab\0",
            )?,
            load_kernel(
                dir,
                &manifest,
                "compact.cubin",
                b"_fwd_kernel_masked_slab_to_expand\0",
            )?,
        ]
        .map(|address| address as usize);
        let mega_verify = mega_requested()?;
        let mega_extend = mega_extend_requested()?;
        if mega_extend {
            if !mega_verify {
                return Err(error("GLM53F_MEGA_MOE_EXTEND needs GLM53F_MEGA_MOE_VERIFY=1"));
            }
            let cache = std::env::var_os("DG_JIT_CACHE_DIR").map(std::path::PathBuf::from);
            mega::check_extend_entries(cache.as_deref(), mega_fast_math()?)?;
        }
        if mega_verify {
            if !prefill.as_ref().is_some_and(|prefill| prefill.accepts_interleaved()) {
                return Err(error(
                    "GLM53F_MEGA_MOE_VERIFY needs a prefill library that reads interleaved banks; this \
                     install's prefill kernel group predates it (GLM53F_MEGA_MOE_VERIFY=0 turns it off)",
                ));
            }
            if InterleaveCheck::requested()?.is_some() {
                return Err(error(
                    "GLM53F_DEBUG_INTERLEAVE_CHECK interleaves release banks and cannot run with \
                     GLM53F_MEGA_MOE_VERIFY (on by default; set GLM53F_MEGA_MOE_VERIFY=0)",
                ));
            }
        }
        let mega_mxfp8 = mega_mxfp8_requested()?;
        let banks = {
            let compute = stream.lock().map_err(error)?;
            let stage = if mega_verify && !mega_mxfp8 { Some(InterleaveStage::alloc()?) } else { None };
            let mut mega_bytes = 0;
            let mut pack = ColdPack {
                rank,
                stream: &compute,
                pack: symbol!(packing, "r5_moe_pack_expert_weights", Pack),
                last_error: symbol!(packing, "r5_moe_weight_pack_last_error", LastError),
                weights: alloc(2 * INTERMEDIATE * HIDDEN)?,
                scales: alloc(2 * INTERMEDIATE * HIDDEN / (128 * 128) * 4)?,
                fence: Event::new_disable_timing().map_err(error)?,
            };
            const GATE_UP: (&[&str], (usize, usize)) = (&["gate_proj", "up_proj"], (2 * INTERMEDIATE, HIDDEN));
            const DOWN: (&[&str], (usize, usize)) = (&["down_proj"], (HIDDEN, INTERMEDIATE));
            let mut banks = Vec::with_capacity(usize::from(end_layer - FIRST_LAYER));
            for layer in FIRST_LAYER..end_layer {
                let use_mxfp8 = mega_mxfp8 && layer < END_LAYER;
                let mut bank = if use_mxfp8 {
                    let (b, sb) = Bank::alloc_mega_mxfp8()?;
                    mega_bytes += sb;
                    b
                } else {
                    Bank::alloc()?
                };
                // One batched (parallel, byte-preserving) read of the layer's local experts.
                let prefixes: Vec<_> = (0..LOCAL_EXPERTS)
                    .map(|local| {
                        let expert = rank as usize * LOCAL_EXPERTS + local;
                        format!("model.language_model.layers.{layer}.mlp.experts.{expert}")
                    })
                    .collect();
                let mut requests = Vec::new();
                for prefix in &prefixes {
                    requests.extend(ColdPack::requests(prefix, GATE_UP.0, GATE_UP.1));
                    requests.extend(ColdPack::requests(prefix, DOWN.0, DOWN.1));
                }
                let bytes = src.bytes_for_many(&requests)?;
                if bytes.len() != requests.len() {
                    return Err(error(format!("layer {layer} expert read count changed")));
                }
                let (gate_up_reads, down_reads) = (2 * GATE_UP.0.len(), 2 * DOWN.0.len());
                for (local, (prefix, group)) in prefixes
                    .iter()
                    .zip(bytes.chunks_exact(gate_up_reads + down_reads))
                    .enumerate()
                {
                    if use_mxfp8 {
                        let mega_scales = bank.mega.as_ref().expect("allocated above");
                        pack.one_mega_mxfp8(
                            &group[..gate_up_reads],
                            prefix,
                            GATE_UP.0,
                            GATE_UP.1,
                            local,
                            (&bank.gate_up, &mega_scales.gate_up),
                            true,
                        )?;
                        pack.one_mega_mxfp8(
                            &group[gate_up_reads..],
                            prefix,
                            DOWN.0,
                            DOWN.1,
                            local,
                            (&bank.down, &mega_scales.down),
                            false,
                        )?;
                    } else {
                        pack.one(
                            &group[..gate_up_reads],
                            prefix,
                            GATE_UP.0,
                            GATE_UP.1,
                            local,
                            (&bank.gate_up, &bank.gate_up_scales),
                        )?;
                        pack.one(
                            &group[gate_up_reads..],
                            prefix,
                            DOWN.0,
                            DOWN.1,
                            local,
                            (&bank.down, &bank.down_scales),
                        )?;
                    }
                }
                if let Some(stage) = stage.as_ref().filter(|_| layer < END_LAYER) {
                    mega_bytes += bank.prepare_mega(&compute, stage)?;
                }
                banks.push(bank);
            }
            if mega_verify {
                let layers = banks.iter().filter(|bank| bank.mega.is_some()).count();
                eprintln!(
                    "GLM53F_MEGA_MOE_VERIFY rank={rank} interleaved_layers={layers} scale_bytes={mega_bytes} mxfp8_1x32={}",
                    usize::from(mega_mxfp8)
                );
            }
            banks
        };
        let sizes = geometry.scratch_bytes();
        let scratch = sizes.into_iter().map(alloc).collect::<Result<Vec<_>>>()?;
        let ids = alloc(geometry.input * TOP_K * 8)?;
        let routes = alloc(geometry.input * TOP_K * 4)?;
        let bf16 = alloc(geometry.input * HIDDEN * 2)?;
        let interleave_check = match InterleaveCheck::requested()? {
            Some(_) if !prefill.as_ref().is_some_and(|prefill| prefill.accepts_interleaved()) => {
                return Err(error(
                    "GLM53F_DEBUG_INTERLEAVE_CHECK needs a prefill library that reads interleaved banks",
                ));
            }
            Some(mode) => {
                eprintln!("GLM53F_INTERLEAVE_CHECK rank={rank} mode={mode:?} enabled=1");
                Some(InterleaveCheck::alloc(mode, geometry.input)?)
            }
            None => None,
        };
        let mut invalid = alloc(4)?;
        invalid.write(0, &[0; 4]).map_err(error)?;
        let roots = [
            dependency_root(&manifest, "deep_ep_root")?,
            dependency_root(&manifest, "cuda_root")?,
            dependency_root(&manifest, "nccl_root")?,
        ];
        crate::forward_device::capacity_worker::startup_mark("experts_packed");
        let mut comm = ptr::null_mut();
        let nccl_open = symbol!(transport, "r5_ep_nccl_open", OpenComm);
        let mut session = Session {
            id: 0,
            comm: 0,
            close: symbol!(transport, "r5_ep_close", Close),
            abort: symbol!(transport, "r5_ep_nccl_abort", Close),
            last_error: check,
        };
        status(
            unsafe { nccl_open(rank, cookie.as_ptr(), cookie.len(), &mut comm) },
            "open NCCL communicator",
        )?;
        session.comm = comm as usize;
        crate::forward_device::capacity_worker::startup_mark("nccl_open");
        // The symmetric buffer is exchanged on the communicator before DeepEP uses it.
        let mega = if mega_verify {
            let scope = prefill
                .as_ref()
                .ok_or_else(|| error("Mega MoE verify needs the prefill library"))?
                .stream_scope()?;
            let ffi = mega::Ffi::open()?;
            let buffer = {
                let compute = stream.lock().map_err(error)?;
                let capacity = if mega_extend { mega::Capacity::Extend } else { mega::Capacity::Verify };
                mega::SymBuffer::open(&ffi, &session, rank, &compute, capacity)?
            };
            let verify = MegaVerify::open(ffi, buffer, scope)?;
            eprintln!(
                "GLM53F_MEGA_MOE_VERIFY rank={rank} symmetric_bytes={} fast_math={} debug_compare={} debug_skip_shared_sf={} debug_shared_sf_twice={}",
                verify.buffer.local.bytes(),
                u8::from(verify.fast_math),
                u8::from(verify.probe.is_some()),
                u8::from(verify.shared_sf_copies == 0),
                u8::from(verify.shared_sf_copies == 2)
            );
            if verify.extend() {
                let block_m: Vec<String> = verify.buffer.tables.block_m().iter().map(usize::to_string).collect();
                eprintln!(
                    "GLM53F_MEGA_MOE_EXTEND rank={rank} rows={MEGA_EXTEND_ROWS} max_tokens={} block_m={}",
                    verify.buffer.capacity.max_tokens(),
                    block_m.join(",")
                );
            }
            crate::forward_device::capacity_worker::startup_mark("mega_moe_open");
            Some(verify)
        } else {
            None
        };
        let mut id = ptr::null_mut();
        let open = symbol!(transport, "r5_ep_open", Open);
        if unsafe {
            open(
                rank,
                roots[0].as_ptr(),
                roots[1].as_ptr(),
                roots[2].as_ptr(),
                comm,
                &mut id,
            )
        } != 0
        {
            return Err(error(diagnostic(check)));
        }
        session.id = id as usize;
        crate::forward_device::capacity_worker::startup_mark("deepep_open");
        let bind = symbol!(transport, "r5_ep_bind_frame", Bind);
        let bound_stream = {
            let compute = stream.lock().map_err(error)?;
            let raw_stream = compute.as_raw();
            let result = unsafe {
                bind(
                    id,
                    raw_stream,
                    raw(&scratch[0]),
                    raw(&scratch[1]),
                    raw(&ids),
                    raw(&routes),
                    raw(&scratch[10]),
                )
            };
            if result != 0 {
                return Err(error(diagnostic(check)));
            }
            raw_stream as usize
        };
        if prepare_ids.is_some() {
            eprintln!(
                "GLM53F_R10F_QUANTIZED_MOE_INPUT rank={rank} extend={} verify={}",
                u8::from(prefill.as_ref().is_some_and(|prefill| prefill.accepts_quantized())),
                u8::from(decode_quantized.is_some())
            );
        }
        let low_latency = match low_latency_symbols {
            Some((open, ops, launch, last_error)) => {
                let mut session = ptr::null_mut();
                if unsafe { open(rank, comm, &mut session) } != 0 {
                    return Err(error(format!("open low-latency transport: {}", diagnostic(last_error))));
                }
                crate::forward_device::capacity_worker::startup_mark("deepep_ll_open");
                eprintln!("GLM53F_R10_LOW_LATENCY_VERIFY rank={rank} opened=1");
                Some(LowLatency { session: session as usize, ops, launch, last_error })
            }
            None => None,
        };
        // A transport built with --verify-graph links the verify-step graph entries.
        let verify_graph = match transport.symbol(b"glm53f_verify_graph_begin\0") {
            Ok(begin) => Some(unsafe {
                crate::verify_graph::Api::from_symbols(
                    begin,
                    transport.symbol(b"glm53f_verify_graph_end\0")?,
                    transport.symbol(b"glm53f_verify_graph_launch\0")?,
                    transport.symbol(b"glm53f_verify_graph_destroy\0")?,
                    transport.symbol(b"glm53f_verify_graph_last_error\0")?,
                )
            }),
            Err(_) => None,
        };
        // Function pointers and driver images are valid for the process-owned rank lifetime.
        std::mem::forget((
            transport, gemm, quant, repack, flat, activation, layer, packing, route,
        ));
        Ok(Self {
            session,
            prefill,
            extend: geometry.normal_only,
            decode_capable,
            low_latency,
            prepare_ids,
            decode_quantized,
            dense_frame_only,
            combine_overlap_sms,
            pending: None,
            deepgemm_pdl,
            verify_graph,
            geometry,
            owner: thread::current().id(),
            rank,
            bound_stream,
            stream,
            launch,
            prepare_route,
            prepare_route_bf16,
            prepare_route_status,
            retire,
            ops,
            bank: banks,
            scratch,
            bf16,
            ids,
            routes,
            invalid,
            sequence: 0,
            next_layer: FIRST_LAYER,
            end_layer,
            failed: false,
            check: interleave_check,
            mega,
        })
    }

    pub(super) fn set_extend(&mut self, extend: bool) -> Result<()> {
        if self.geometry.normal_only && !extend && !self.decode_capable {
            return Err(error(
                "normal-capacity storage cannot enter the masked transport",
            ));
        }

        if self.failed
            || self.pending.is_some()
            || self.next_layer != FIRST_LAYER
            || self.owner != thread::current().id()
        {
            return Err(error(
                "native collective mode can change only between healthy trunk passes",
            ));
        }
        self.extend = extend && self.prefill.is_some();
        Ok(())
    }

    /// Make the next pass the MTP layer alone: between healthy passes, the next layer
    /// becomes the last routed one, and running it wraps back to the first as usual.
    pub(super) fn begin_last(&mut self) -> Result<()> {
        if self.failed
            || self.pending.is_some()
            || self.next_layer != FIRST_LAYER
            || self.end_layer != MTP_END_LAYER
            || self.owner != thread::current().id()
        {
            return Err(error("an MTP-only pass needs the MTP layer between healthy passes"));
        }
        self.next_layer = self.end_layer - 1;
        Ok(())
    }

    pub(super) fn expects_extend(&self) -> bool {
        self.prefill.is_none() || self.extend
    }

    /// Quantized input: the bundles let a caller quantize the input rows straight into the transport
    /// frame (`input_frame`) with the quantizer the layer would use, and pass them with
    /// `run_quantized`. Not with the low-latency transport, which quantizes inside its dispatch.
    pub(crate) fn accepts_quantized(&self) -> bool {
        let layer = match self.prefill.as_ref().filter(|_| self.extend) {
            Some(prefill) => prefill.accepts_quantized(),
            None => self.decode_quantized.is_some() && self.low_latency.is_none(),
        };
        layer && self.prepare_ids.is_some()
    }

    /// The FP8 rows and UE8M0 scales (MN-major, rows padded to 4) the next dispatch reads.
    pub(crate) fn input_frame(&self) -> (&DeviceBuf, &DeviceBuf) {
        (&self.scratch[0], &self.scratch[1])
    }

    /// As `run`, with `active.input` already quantized into `input_frame` on this stream.
    pub(crate) fn run_quantized(&mut self, stream: &Stream, layer: u16, active: Active<'_>) -> Result<()> {
        if !self.accepts_quantized() || !active.input_bf16 {
            return Err(error("quantized MoE input is not admitted by these bundles"));
        }
        let quantized = !self.dense_frame_only;
        self.run_checked(stream, layer, Some(active), quantized)
    }

    pub fn run(&mut self, stream: &Stream, layer: u16, active: Option<Active<'_>>) -> Result<()> {
        self.run_checked(stream, layer, active, false)
    }

    /// Mega MoE runs `layer` of this pass: a routed trunk layer of a verify (decode) pass,
    /// with Mega MoE verify on, or of an extend pass with `GLM53F_MEGA_MOE_EXTEND` on too.
    /// Callers then use [`Self::run_mega`] instead of `run`.
    pub(crate) fn mega_runs(&self, layer: u16) -> bool {
        self.mega.as_ref().is_some_and(|mega| !self.extend || mega.serves_extend())
            && (FIRST_LAYER..END_LAYER).contains(&layer)
    }

    /// The rows of this pass's Mega MoE call for `live` live rows: when the extend-sized
    /// symmetric buffer is active (`mega.serves_extend()`), both extend and verify passes use
    /// `live.max(2)` (picking `BLOCK_M = 16/32` on low-concurrency C1/C16/C64 instead of padding
    /// to 128 rows / `BLOCK_M = 64`), unless `GLM53F_MEGA_VERIFY_DYNAMIC=0`. Without extend
    /// kernels, verify passes pad to `MEGA_ROWS`.
    pub(crate) fn mega_call_rows(&self, live: usize) -> Result<usize> {
        static DYNAMIC_VERIFY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dynamic_verify = *DYNAMIC_VERIFY
            .get_or_init(|| std::env::var("GLM53F_MEGA_VERIFY_DYNAMIC").as_deref() != Ok("0"));
        let mega = self.mega.as_ref().ok_or_else(|| error("Mega MoE verify is off"))?;
        let (call, most) = if mega.serves_extend() && (self.extend || dynamic_verify) {
            (live.max(2), if self.extend { MEGA_EXTEND_ROWS } else { MEGA_ROWS })
        } else {
            (MEGA_ROWS, MEGA_ROWS)
        };
        if live > most {
            return Err(error(format!("{live} rows exceed the Mega MoE call's {most}")));
        }
        Ok(call)
    }

    /// The buffers of the padded route Mega MoE reads, for the router to write: `call` rows of
    /// int32 ids and of scaled FP32 weights, and the device int equal to `live` (at most
    /// `call`).
    pub(crate) fn mega_route(&self, live: usize, call: usize) -> Result<(DeviceBuf, DeviceBuf, DeviceBuf)> {
        let mega = self.mega.as_ref().ok_or_else(|| error("Mega MoE verify is off"))?;
        let most = mega.buffer.capacity.rows();
        if live > call || call > most {
            return Err(error(format!("{live} live rows in a Mega MoE call of {call} rows (at most {most})")));
        }
        let view = |buffer: &DeviceBuf, offset: usize, bytes: usize| {
            DeviceBuf::from_dev_ptr(buffer.ptr_at(offset).cast_mut(), bytes)
        };
        Ok((
            view(&mega.ids, 0, call * TOP_K * 4),
            view(&mega.weights, 0, call * TOP_K * 4),
            view(&mega.live_rows, live * MegaVerify::LIVE_STRIDE, 4),
        ))
    }

    /// Whether Mega MoE verify is on for this process.
    pub(crate) fn mega_enabled(&self) -> bool {
        self.mega.is_some()
    }

    /// Run layer `layer` through Mega MoE on the route in [`Self::mega_route`]'s buffers, a
    /// call of `rows` rows ([`Self::mega_call_rows`]). `input` and `output` hold `rows` BF16
    /// rows and may be one buffer (only the pre-dispatch reads the input); `shared` is the
    /// layer's shared expert in the Mega MoE layout (GateUp, its Mega MoE scales, Down, its
    /// Mega MoE scales). The output is the routed experts, weighted by the scaled route, plus
    /// the shared expert. Every rank runs every layer, idle ranks with no live rows.
    pub(crate) fn run_mega(
        &mut self,
        stream: &Stream,
        layer: u16,
        rows: usize,
        input: &DeviceBuf,
        output: &DeviceBuf,
        shared: [Raw; 4],
    ) -> Result<()> {
        if self.failed
            || self.owner != thread::current().id()
            || current_device_index() != self.rank
            || stream.as_raw() as usize != self.bound_stream
            || layer != self.next_layer
            || self.pending.is_some()
            || !self.mega_runs(layer)
        {
            return Err(error("failed owner, wrong actor, unexpected layer order or no Mega MoE layer"));
        }
        let result = self.mega_call(stream, layer, rows, input, output, shared, None);
        match &result {
            Ok(()) => self.next_layer = if layer + 1 == self.end_layer { FIRST_LAYER } else { layer + 1 },
            Err(error) => {
                eprintln!("r5-native-moe: rank={} layer={layer} Mega MoE: {error}", self.rank);
                self.failed = true;
            }
        }
        result
    }

    /// One Mega MoE call of layer `layer` with `rows` rows (no layer bookkeeping): `MEGA_ROWS`
    /// on a verify pass, 1..=`MEGA_EXTEND_ROWS` on an extend pass.
    #[allow(clippy::too_many_arguments)]
    fn mega_call(
        &self,
        stream: &Stream,
        layer: u16,
        rows: usize,
        input: &DeviceBuf,
        output: &DeviceBuf,
        shared: [Raw; 4],
        check: Option<&mut usize>,
    ) -> Result<()> {
        let mega = self.mega.as_ref().ok_or_else(|| error("Mega MoE verify is off"))?;
        let bytes = rows * HIDDEN * 2;
        let rows_ok = if self.extend {
            (1..=MEGA_EXTEND_ROWS).contains(&rows)
        } else if mega.serves_extend() {
            (1..=MEGA_ROWS).contains(&rows)
        } else {
            rows == MEGA_ROWS
        };
        if !rows_ok || input.bytes() < bytes || output.bytes() < bytes || shared.iter().any(|pointer| pointer.is_null()) {
            return Err(error(format!("a Mega MoE call of {rows} rows needs that many BF16 rows and the shared expert")));
        }
        let bank = &self.bank[usize::from(layer - FIRST_LAYER)];
        let scales = bank
            .mega
            .as_ref()
            .filter(|_| bank.interleaved)
            .ok_or_else(|| error(format!("layer {layer} bank is not in the Mega MoE layout")))?;
        let weights = mega::LayerWeights {
            gate_up: raw(&bank.gate_up),
            gate_up_scales: raw(&scales.gate_up),
            down: raw(&bank.down),
            down_scales: raw(&scales.down),
            shared_gate_up: shared[0],
            shared_gate_up_scales: shared[1],
            shared_down: shared[2],
            shared_down_scales: shared[3],
        };
        let io = mega::LayerIo {
            rows,
            input: raw(input),
            ids: raw(&mega.ids),
            weights: raw(&mega.weights),
            output: raw(output),
        };
        mega::run_layer(
            mega.scope,
            &mega.ffi,
            &mega.buffer,
            self.rank,
            stream,
            &weights,
            &io,
            mega.fast_math,
            mega.shared_sf_copies,
            check,
        )
    }

    /// Debug only: whether `GLM53F_DEBUG_MEGA_COMPARE` compares this layer (an extend pass of a
    /// layer in the Mega MoE range).
    pub(crate) fn mega_compares(&self, layer: u16) -> bool {
        self.mega.as_ref().is_some_and(|mega| mega.probe.is_some())
            && self.extend
            && (FIRST_LAYER..END_LAYER).contains(&layer)
    }

    /// Debug only: stage the first rows (at most the buffer's most rows of one call:
    /// `MEGA_ROWS`, or all of an extend pass's with `GLM53F_MEGA_MOE_EXTEND`) of the MLP input
    /// `input` of `rows` rows for the comparison, before the release path consumes it.
    pub(crate) fn mega_probe_stage(&mut self, stream: &Stream, input: &DeviceBuf, rows: usize) -> Result<()> {
        let mega = self.mega.as_mut().ok_or_else(|| error("no Mega MoE comparison"))?;
        let staged = rows.min(mega.buffer.capacity.rows());
        let probe = mega.probe.as_mut().ok_or_else(|| error("no Mega MoE comparison"))?;
        if probe.staged_rows.is_some() || input.bytes() < staged * HIDDEN * 2 {
            return Err(error("Mega MoE comparison staged twice or from a short input"));
        }
        if staged > 0 {
            unsafe { d2d_async(stream, probe.input.ptr().cast_mut(), input.ptr(), staged * HIDDEN * 2) }.map_err(error)?;
        }
        probe.staged_rows = Some(staged);
        Ok(())
    }

    /// Debug only: the staged rows, the rows of their Mega MoE call ([`Self::mega_probe_call_rows`])
    /// and the staging buffer, for the router.
    pub(crate) fn mega_probe_staged(&self) -> Result<(usize, usize, DeviceBuf)> {
        let mega = self.mega.as_ref().ok_or_else(|| error("no Mega MoE comparison"))?;
        let probe = mega.probe.as_ref().ok_or_else(|| error("no Mega MoE comparison"))?;
        let rows = probe.staged_rows.ok_or_else(|| error("Mega MoE comparison without staged rows"))?;
        let call = Self::mega_probe_call_rows(mega, rows);
        Ok((rows, call, DeviceBuf::from_dev_ptr(probe.input.ptr().cast_mut(), probe.input.bytes())))
    }

    /// The rows of a comparison's Mega MoE call for `staged` rows: a padded verify call
    /// (`MEGA_ROWS`), or with extend calls on the extend call that would serve them.
    fn mega_probe_call_rows(mega: &MegaVerify, staged: usize) -> usize {
        if mega.extend() { staged.max(2) } else { MEGA_ROWS }
    }

    /// Debug only: after the release path of extend layer `layer` wrote `release` (its first
    /// staged rows), run Mega MoE on the staged rows with the route the router wrote into
    /// [`Self::mega_route`]'s buffers, wait, and compare. Leaves the layer bookkeeping as the
    /// release path left it.
    pub(crate) fn mega_probe_run(&mut self, stream: &Stream, layer: u16, release: &DeviceBuf, shared: [Raw; 4]) -> Result<()> {
        if self.failed
            || self.owner != thread::current().id()
            || current_device_index() != self.rank
            || stream.as_raw() as usize != self.bound_stream
            || self.pending.is_some()
            || !self.mega_compares(layer)
        {
            return Err(error("failed owner, wrong actor or no Mega MoE comparison on this layer"));
        }
        let (rows, call, input, output, check) = {
            let mega = self.mega.as_mut().ok_or_else(|| error("no Mega MoE comparison"))?;
            let probe = mega.probe.as_mut().ok_or_else(|| error("no Mega MoE comparison"))?;
            let rows = probe.staged_rows.take().ok_or_else(|| error("Mega MoE comparison without staged rows"))?;
            let call = Self::mega_probe_call_rows(mega, rows);
            let probe = mega.probe.as_ref().expect("probe checked above");
            let view = |buffer: &DeviceBuf| DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), buffer.bytes());
            (rows, call, view(&probe.input), view(&probe.output), probe.stats.sf_checks < MegaProbe::SF_CHECKS)
        };
        if release.bytes() < rows * HIDDEN * 2 {
            return Err(error("the release contribution is shorter than the staged rows"));
        }
        let mut mismatched = 0usize;
        let ran = self.mega_call(stream, layer, call, &input, &output, shared, check.then_some(&mut mismatched));
        let read = ran.and_then(|()| {
            fence_kernel_writes(stream, &Event::new_disable_timing().map_err(error)?, "Mega MoE comparison")?;
            let mut mega_rows = vec![0u8; rows * HIDDEN * 2];
            let mut release_rows = vec![0u8; rows * HIDDEN * 2];
            output.read(0, &mut mega_rows).map_err(error)?;
            release.read(0, &mut release_rows).map_err(error)?;
            Ok((mega_rows, release_rows))
        });
        let (mega_rows, release_rows) = match read {
            Ok(rows) => rows,
            Err(e) => {
                eprintln!("r5-native-moe: rank={} layer={layer} Mega MoE comparison: {e}", self.rank);
                self.failed = true;
                return Err(e);
            }
        };
        let rank = self.rank;
        let mega = self.mega.as_mut().expect("probe checked above");
        let block_m = mega.buffer.tables.get(call).map_or(0, |(_, block_m)| block_m);
        let stats = &mut mega.probe.as_mut().expect("probe checked above").stats;
        stats.call(block_m);
        if check {
            stats.sf_checks += 1;
            stats.sf_mismatched += mismatched;
            eprintln!("GLM53F_MEGA_SHARED_SF_CHECK rank={rank} layer={layer} tokens={call} mismatched_words={mismatched}");
        }
        if rows == 0 {
            stats.idle += 1;
        } else {
            stats.record(rank, layer, rows, bf16_diff(&mega_rows, &release_rows));
        }
        Ok(())
    }

    fn run_checked(
        &mut self,
        stream: &Stream,
        layer: u16,
        active: Option<Active<'_>>,
        quantized: bool,
    ) -> Result<()> {
        if self.failed
            || self.owner != thread::current().id()
            || current_device_index() != self.rank
            || stream.as_raw() as usize != self.bound_stream
            || layer != self.next_layer
            || self.pending.is_some()
        {
            return Err(error(
                "failed owner, wrong actor, or unexpected layer order",
            ));
        }
        if self.extend && crate::debug_route_counts::enabled() {
            if let Some(active) = &active {
                crate::debug_route_counts::record_layer(self.rank as usize, stream, layer, active.ids)?;
            }
        }
        let result = self.run_layer(stream, layer, active, quantized);
        if result.is_ok() {
            self.next_layer = if layer + 1 == self.end_layer {
                FIRST_LAYER
            } else {
                layer + 1
            };
        } else if let Err(error) = &result {
            eprintln!("r5-native-moe: rank={} layer={layer}: {error}", self.rank);
            self.failed = true;
        }
        result
    }

    fn stage_route_frame(
        &self,
        stream: Raw,
        inputs: (&DeviceBuf, &DeviceBuf, &DeviceBuf),
        rows: u32,
        input_bf16: bool,
        quantized: bool,
    ) -> Result<()> {
        let (input, ids, weights) = inputs;
        if quantized {
            let prepare = self
                .prepare_ids
                .ok_or_else(|| error("quantized route staging is not loaded"))?;
            return status(
                unsafe {
                    prepare(
                        stream,
                        raw(ids),
                        raw(weights),
                        raw(&self.ids),
                        raw(&self.routes),
                        raw(&self.invalid),
                        rows,
                    )
                },
                "prepare local route ids",
            );
        }
        if !self.extend {
            if let Some(prepare) = self.prepare_route_status {
                if !input_bf16 || rows != 1 || self.scratch[5].bytes() != 4 {
                    return Err(error("route status requires one active BF16 decode row"));
                }
                return status(
                    unsafe {
                        prepare(
                            stream,
                            raw(input),
                            raw(ids),
                            raw(weights),
                            raw(&self.bf16),
                            raw(&self.ids),
                            raw(&self.routes),
                            raw(&self.invalid),
                            rows,
                            raw(&self.scratch[5]),
                        )
                    },
                    "prepare local route and overflow status",
                );
            }
        }
        let prepare = if input_bf16 {
            self.prepare_route_bf16
                .ok_or_else(|| error("BF16 source was not admitted"))?
        } else {
            self.prepare_route
        };
        status(
            unsafe {
                prepare(
                    stream,
                    raw(input),
                    raw(ids),
                    raw(weights),
                    raw(&self.bf16),
                    raw(&self.ids),
                    raw(&self.routes),
                    raw(&self.invalid),
                    rows,
                )
            },
            "prepare local route frame",
        )
    }

    fn run_layer(
        &mut self,
        stream: &Stream,
        layer: u16,
        active: Option<Active<'_>>,
        quantized: bool,
    ) -> Result<()> {
        let st = stream.as_raw();
        let (source, output) = match active {
            Some(active) => (
                Some((active.input, active.input_bf16, active.ids, active.weights)),
                Some(active.output),
            ),
            None => (None, None),
        };
        let input_bf16 = source.is_some_and(|source| source.1);
        let output_valid = |rows: usize| match &output {
            Some(Output::F32(output)) => output.bytes() == rows * HIDDEN * 4,
            // The consumer reads the combine result before retirement (any row count).
            Some(Output::ConsumeBf16(_)) => input_bf16,
            None => true,
        };
        let rows = self.stage_rows(st, source, output_valid, quantized)?;
        if self.extend && self.check.is_some() {
            let result = self.run_interleave_check(stream, layer, rows, quantized)?;
            if let Some(output) = output {
                self.consume_result(stream, rows, &result, output)?;
            }
            return self.retire_round(st);
        }
        let (result, low_latency) = self.submit_layer(st, layer, rows, quantized, None, false)?;
        if let Some(output) = output {
            self.consume_result(stream, rows, &result, output)?;
        }
        // A low-latency round ends with its combine; its output stays valid until the next one,
        // which this stream orders after the consumer enqueued above.
        if !low_latency {
            self.retire_round(st)?;
        }
        Ok(())
    }

    /// The interleave check of one staged extend layer: the release round, its result saved
    /// and the round retired, then the second round (see [`InterleaveCheck`]) and the byte
    /// comparison. Returns the saved release result; the caller retires the second round.
    fn run_interleave_check(&mut self, stream: &Stream, layer: u16, rows: i64, quantized: bool) -> Result<Matrix> {
        let st = stream.as_raw();
        let (first, _) = self.submit_layer(st, layer, rows, quantized, None, false)?;
        let bytes = rows as usize * HIDDEN * 2;
        let check = self.check.as_ref().ok_or_else(|| error("no interleave check"))?;
        // Safety: both buffers hold `bytes` bytes (the result extent was checked) and live
        // past the stream synchronization below.
        unsafe { d2d_async(stream, check.release.ptr_at(0).cast_mut(), first.data.cast_const(), bytes) }
            .map_err(error)?;
        self.retire_round(st)?;
        let interleaved = check.mode == CheckMode::Interleaved;
        if interleaved {
            check.interleave(stream, &self.bank[usize::from(layer - FIRST_LAYER)])?;
        }
        let (second, _) = self.submit_layer(st, layer, rows, quantized, None, interleaved)?;
        let check = self.check.as_mut().ok_or_else(|| error("no interleave check"))?;
        fence_kernel_writes(stream, &check.fence, "interleave check")?;
        check.compare(self.rank, layer, rows, &second)?;
        if layer + 1 == self.end_layer {
            eprintln!(
                "GLM53F_INTERLEAVE_CHECK rank={} mode={:?} compared_layers={} compared_rows={} mismatched_layers={}",
                self.rank, check.mode, check.compared_layers, check.compared_rows, check.mismatched_layers
            );
        }
        Ok(Matrix {
            data: check.release.ptr_at(0).cast_mut().cast(),
            bytes: bytes as u64,
            rows,
            columns: HIDDEN as i64,
            row_stride: HIDDEN as i64,
            column_stride: 1,
        })
    }

    /// Validate and stage the active rows (or the extend pass's dummy row); returns the rows.
    fn stage_rows(
        &self,
        st: Raw,
        source: Option<(&DeviceBuf, bool, &DeviceBuf, &DeviceBuf)>,
        output_valid: impl Fn(usize) -> bool,
        quantized: bool,
    ) -> Result<i64> {
        let prefill = self.prefill.as_ref().filter(|_| self.extend);
        if let Some((input, input_bf16, ids, weights)) = source {
            let scalar_bytes = if input_bf16 { 2 } else { 4 };
            let rows = input.bytes() / (HIDDEN * scalar_bytes);
            // The masked decode layer accepts at most MAX_INPUT rows per rank.
            let limit = if prefill.is_some() { self.geometry.input } else { MAX_INPUT.min(self.geometry.input) };
            if !(1..=limit).contains(&rows)
                || input.bytes() != rows * HIDDEN * scalar_bytes
                || !output_valid(rows)
                || ids.bytes() != rows * TOP_K * 4
                || weights.bytes() != rows * TOP_K * 4
            {
                return Err(error("unexpected active source geometry"));
            }
            self.stage_route_frame(st, (input, ids, weights), rows as u32, input_bf16, quantized)?;
            Ok(rows as i64)
        } else if let Some(prefill) = prefill {
            self.stage_route_frame(st, prefill.dummy(), 1, false, false)?;
            Ok(1)
        } else {
            Ok(0)
        }
    }

    /// Run the staged rows through dispatch, experts and combine. With `combine_sms` (extend
    /// passes only) the combine is left running on the communication stream and the
    /// result's data is valid only after `wait`. With `checked_copy` the experts read the
    /// interleave check's copy of the gate/up weights. Returns the result and whether the
    /// low-latency transport served it.
    fn submit_layer(
        &mut self,
        st: Raw,
        layer: u16,
        rows: i64,
        quantized: bool,
        combine_sms: Option<i32>,
        checked_copy: bool,
    ) -> Result<(Matrix, bool)> {
        let prefill = self.prefill.as_ref().filter(|_| self.extend);
        if combine_sms.is_some() && (prefill.is_none() || !quantized) {
            return Err(error("an asynchronous combine serves quantized extend layers only"));
        }
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| error("ticket sequence exhausted"))?;
        let ids = Matrix::view(&self.ids, rows, TOP_K as i64, 8);
        let routes = Matrix::view(&self.routes, rows, TOP_K as i64, 4);
        let scratch = std::array::from_fn(|index| raw(&self.scratch[index]));
        let bank = &self.bank[usize::from(layer - FIRST_LAYER)];
        let (weights, interleaved) = match (checked_copy, &self.check) {
            (false, _) => (bank.abi(), bank.interleaved),
            (true, Some(check)) => (
                [raw(&check.gate_up), raw(&check.gate_up_scales), raw(&bank.down), raw(&bank.down_scales)],
                true,
            ),
            (true, None) => return Err(error("no interleave check")),
        };
        match prefill {
            Some(prefill) if interleaved && !prefill.accepts_interleaved() => {
                return Err(error(format!(
                    "layer {layer}: the prefill library cannot read interleaved gate/up weights"
                )));
            }
            None if interleaved => {
                return Err(error(format!(
                    "layer {layer}: interleaved gate/up weights are read only by the prefill layer"
                )));
            }
            _ => {}
        }
        let mut result = Matrix {
            data: ptr::null_mut(),
            bytes: 0,
            rows: 0,
            columns: 0,
            row_stride: 0,
            column_stride: 0,
        };
        let mut cause = LayerError {
            stage: 0,
            status: 0,
        };
        let low_latency = self.low_latency.as_ref().filter(|_| prefill.is_none());
        let rc = if let Some(prefill) = prefill {
            match combine_sms {
                Some(sms) => prefill.submit_async(
                    &self.session,
                    self.rank,
                    st,
                    self.sequence,
                    rows,
                    &ids,
                    &routes,
                    &weights,
                    &scratch,
                    &mut result,
                    &mut cause,
                    sms,
                    interleaved,
                ),
                None => prefill.submit(
                    &self.session,
                    self.rank,
                    st,
                    self.sequence,
                    rows,
                    (!quantized).then_some(&self.bf16),
                    &ids,
                    &routes,
                    &weights,
                    &scratch,
                    &mut result,
                    &mut cause,
                    interleaved,
                ),
            }
        } else if let Some(ll) = low_latency {
            unsafe {
                (ll.launch)(
                    &self.ops,
                    &ll.ops,
                    ll.session as Raw,
                    self.rank,
                    st,
                    rows,
                    raw(&self.bf16),
                    &ids,
                    &routes,
                    &weights,
                    &scratch,
                    &mut result,
                    &mut cause,
                )
            }
        } else {
            let launch = match (quantized, self.decode_quantized) {
                (true, Some(decode)) => decode,
                (true, None) => return Err(error("quantized decode layer is not loaded")),
                (false, _) => self.launch,
            };
            unsafe {
                launch(
                    &self.ops,
                    self.session.id as Raw,
                    self.rank,
                    st,
                    self.sequence,
                    rows,
                    raw(&self.bf16),
                    &ids,
                    &routes,
                    &weights,
                    &scratch,
                    &mut result,
                    &mut cause,
                )
            }
        };
        if rc != 0 {
            let last_error = low_latency.map_or(self.session.last_error, |ll| ll.last_error);
            return Err(error(format!(
                "layer {layer} native stage {} status {}: {}",
                cause.stage,
                cause.status,
                diagnostic(last_error)
            )));
        }
        if result.rows != rows
            || result.columns != HIDDEN as i64
            || result.bytes != rows as u64 * HIDDEN as u64 * 2
        {
            return Err(error("incorrect combine result extent"));
        }
        Ok((result, low_latency.is_some()))
    }

    /// Hand the combine result (its data complete on this stream) to `output`.
    fn consume_result(&self, stream: &Stream, rows: i64, result: &Matrix, output: Output<'_>) -> Result<()> {
        if result.data.is_null() || result.row_stride != HIDDEN as i64 || result.column_stride != 1 {
            return Err(error("combine did not return a contiguous BF16 row"));
        }
        let view = DeviceBuf::from_dev_ptr(result.data.cast(), result.bytes as usize);
        match output {
            Output::F32(output) => {
                crate::forward_device::r5_widen_on_decode_stream(stream, &view, output, rows as usize * HIDDEN)
                    .map_err(error)
            }
            Output::ConsumeBf16(consume) => consume(&view),
        }
    }

    fn retire_round(&self, st: Raw) -> Result<()> {
        let rc = unsafe { (self.retire)(self.session.id as Raw, st, self.sequence) };
        if rc != 0 {
            return Err(error(diagnostic(self.session.last_error)));
        }
        Ok(())
    }

    /// The bundle asks for DeepGEMM's programmatic dependent launch.
    pub(crate) fn deepgemm_pdl_requested(&self) -> bool {
        self.deepgemm_pdl
    }

    /// The current pass is an extend pass (otherwise a decode or verify pass).
    pub(crate) fn extend_pass(&self) -> bool {
        self.extend
    }

    /// The bundle asks for the extend combine overlap.
    pub(crate) fn combine_overlap_requested(&self) -> bool {
        self.combine_overlap_sms.is_some()
    }

    /// The extend combine may run beside the caller's compute, with this many SMs.
    pub(crate) fn combine_overlap(&self) -> Option<i32> {
        self.combine_overlap_sms
            .filter(|_| self.extend && self.accepts_quantized() && !self.dense_frame_only && self.check.is_none())
    }

    /// `run_quantized` up to the combine, which is left running on DeepEP's
    /// communication stream. The caller may then enqueue compute on `stream` that does not
    /// write the input frame or this layer's MoE scratch, and must call `finish_overlapped`
    /// for the same layer before anything else.
    pub(crate) fn submit_overlapped(
        &mut self,
        stream: &Stream,
        layer: u16,
        input: &DeviceBuf,
        ids: &DeviceBuf,
        weights: &DeviceBuf,
    ) -> Result<()> {
        let sms = self
            .combine_overlap()
            .ok_or_else(|| error("the combine overlap is not admitted by these bundles"))?;
        if self.failed
            || self.owner != thread::current().id()
            || current_device_index() != self.rank
            || stream.as_raw() as usize != self.bound_stream
            || layer != self.next_layer
            || self.pending.is_some()
        {
            return Err(error("failed owner, wrong actor, or unexpected layer order"));
        }
        if crate::debug_route_counts::enabled() {
            crate::debug_route_counts::record_layer(self.rank as usize, stream, layer, ids)?;
        }
        let st = stream.as_raw();
        let submitted = self
            .stage_rows(st, Some((input, true, ids, weights)), |_| true, true)
            .and_then(|rows| {
                self.submit_layer(st, layer, rows, true, Some(sms), false)
                    .map(|(result, _)| Pending { layer, rows, result })
            });
        match submitted {
            Ok(pending) => {
                self.pending = Some(pending);
                Ok(())
            }
            Err(error) => {
                eprintln!("r5-native-moe: rank={} layer={layer}: {error}", self.rank);
                self.failed = true;
                Err(error)
            }
        }
    }

    /// Wait for the layer's combine on `stream`, hand its result to `output` and
    /// retire the round.
    pub(crate) fn finish_overlapped(&mut self, stream: &Stream, layer: u16, output: Output<'_>) -> Result<()> {
        if self.failed
            || self.owner != thread::current().id()
            || current_device_index() != self.rank
            || stream.as_raw() as usize != self.bound_stream
            || layer != self.next_layer
            || self.pending.as_ref().is_none_or(|pending| pending.layer != layer)
        {
            self.failed = true;
            return Err(error("no submitted combine for this layer"));
        }
        let pending = self.pending.take().expect("checked above");
        let result = self.finish_pending(stream, pending, output);
        match &result {
            Ok(()) => {
                self.next_layer = if layer + 1 == self.end_layer { FIRST_LAYER } else { layer + 1 };
            }
            Err(error) => {
                eprintln!("r5-native-moe: rank={} layer={layer}: {error}", self.rank);
                self.failed = true;
            }
        }
        result
    }

    fn finish_pending(&self, stream: &Stream, pending: Pending, output: Output<'_>) -> Result<()> {
        let st = stream.as_raw();
        if let Output::F32(output) = &output {
            if output.bytes() != pending.rows as usize * HIDDEN * 4 {
                return Err(error("unexpected active output geometry"));
            }
        }
        let prefill = self
            .prefill
            .as_ref()
            .filter(|_| self.extend)
            .ok_or_else(|| error("an asynchronous combine needs the extend transport"))?;
        let wait = || -> Result<()> {
            match prefill.wait(&self.session, st, self.sequence) {
                0 => Ok(()),
                _ => Err(error(format!("combine wait: {}", diagnostic(self.session.last_error)))),
            }
        };
        // Negative control of the c1 gate (digest builds only): merge before the combine
        // completes, which must change the outputs.
        #[cfg(feature = "digest")]
        let early = std::env::var("GLM53F_DEBUG_MERGE_BEFORE_COMBINE_WAIT").as_deref() == Ok("1");
        #[cfg(not(feature = "digest"))]
        let early = false;
        if !early {
            wait()?;
        }
        self.consume_result(stream, pending.rows, &pending.result, output)?;
        if early {
            wait()?;
        }
        self.retire_round(st)
    }

    pub(crate) fn decode_flags(&self) -> &DeviceBuf {
        &self.invalid
    }

    pub(crate) fn check_host_sequence(&self) -> Result<()> {
        if self.next_layer != FIRST_LAYER || self.failed || self.pending.is_some() {
            return Err(error("incomplete native expert sequence"));
        }
        Ok(())
    }

    /// The verify-step graph entry points of this session's transport library.
    pub fn verify_graph(&self) -> Option<crate::verify_graph::Api> {
        self.verify_graph
    }
    pub fn check_after_drain(&self) -> Result<()> {
        self.check_host_sequence()?;
        let mut flag = [0; 4];
        self.invalid.read(0, &mut flag).map_err(error)?;
        if flag != [0; 4] {
            return Err(error("invalid route observed on the device"));
        }
        Ok(())
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        if self.failed
            || self.owner != thread::current().id()
            || current_device_index() != self.rank
        {
            eprintln!("r5-native-moe: cannot safely retire the rank owner");
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod mega_compare_tests {
    use super::{bf16_diff, CompareStats};

    #[test]
    fn compare_stats_count_calls_per_block_m() {
        let mut stats = CompareStats::default();
        for block_m in [240, 16, 240, 64, 240] {
            stats.call(block_m);
        }
        assert_eq!(stats.block_m_calls, [(240, 3), (16, 1), (64, 1)]);
    }

    fn bf16(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()
    }

    #[test]
    fn calc_diff_follows_deepgemm() {
        let x = bf16(&[1.0, -2.0, 0.5, 4.0]);
        assert_eq!(bf16_diff(&x, &x).calc_diff, 0.0);
        // y = 2x: 1 - 2 * 2 / (1 + 4) = 0.2.
        let y = bf16(&[2.0, -4.0, 1.0, 8.0]);
        let diff = bf16_diff(&x, &y);
        assert!((diff.calc_diff - 0.2).abs() < 1e-12);
        assert_eq!((diff.max_abs, diff.nonfinite), (4.0, 0));
        let zero = bf16(&[0.0; 4]);
        assert_eq!(bf16_diff(&zero, &zero).calc_diff, 0.0);
        // Non-finite values are counted and left out of the sums.
        let z = bf16(&[1.0, f32::NAN, 0.5, f32::INFINITY]);
        let diff = bf16_diff(&x, &z);
        assert_eq!(diff.nonfinite, 2);
        assert_eq!(diff.calc_diff, 0.0);
    }
}
