//! Rank-local native GLM-5.3 MoE decode owner.
use crate::forward_device::{HostBytes, fence_kernel_writes};
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use hy4f_kernels::host::{DeviceBuf, Event, Stream, current_device_index, d2d_async};
use hy4f_kernels::hy4f::megamoe::interleave_async;
use serde_json::Value;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

type Raw = *mut c_void;
/// Hy4f LatentMoE routed-expert hidden width (`1536`, post `routed_expert_down_proj`).
const HIDDEN: usize = crate::hy4f_contract::ROUTED_EXPERT_HIDDEN as usize;
const INTERMEDIATE: usize = crate::hy4f_contract::MOE_INTERMEDIATE as usize;
const LOCAL_EXPERTS: usize = crate::hy4f_contract::LOCAL_EXPERTS;
const TOP_K: usize = crate::hy4f_contract::TOP_K as usize;
/// The first routed layer: Hy4f's dense MLP is layer 0 only.
const FIRST_LAYER: u16 = crate::hy4f_contract::FIRST_DENSE;
const END_LAYER: u16 = crate::hy4f_contract::LAYERS as u16;
/// Legacy MTP end layer (Hy4f uses DFly2, never MTP).
const MTP_END_LAYER: u16 = END_LAYER + 1;
const MAX_M: usize = 1024;
const MAX_INPUT: usize = 128;
const _: () = assert!(MAX_INPUT == crate::serving_batch::MAX_DECODE_ROWS);
const EXPANDED: usize = 2 * INTERMEDIATE;
pub const COOKIE_BYTES: usize = 128;
#[path = "r5_native_moe_budget.rs"]
pub(crate) mod budget;
// The scheduler bounds every step's rows by this workspace and geometry (serve_scheduler.rs).
const _: () = assert!(
    budget::NORMAL_GROUPED == crate::serve_scheduler::PREFILL_WORKSPACE_ROWS
        && LOCAL_EXPERTS == crate::serve_scheduler::EP_LOCAL_EXPERTS
        && TOP_K == crate::serve_scheduler::EP_TOP_K
);

/// Debug-only measurement (`HY4F_DEBUG_R10F_DECODE_QUANTIZED=1`): accept a decode layer
/// library that exports the quantized-input-frame verify entry.
fn decode_quantized_requested() -> bool {
    std::env::var("HY4F_DEBUG_R10F_DECODE_QUANTIZED").as_deref() == Ok("1")
}
pub(crate) fn bf16_input_requested() -> Result<bool> {
    match std::env::var("HY4F_R6_BF16_MLP_INPUT").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(error("HY4F_R6_BF16_MLP_INPUT must be 0 or 1")),
    }
}

/// `HY4F_MEGA_MOE=1` (unset: off; hy4f-serve's launcher sets it for every worker while
/// `[scheduler] mega_moe` is on; off by default): the routed experts of every MoE layer of every
/// step run DeepGEMM's Mega MoE kernel (dispatch, both expert GEMMs, the clamped SwiGLU and the combine
/// in one kernel). The banks take its layout at load (gate/up rows interleaved in place, one
/// scale per 32 columns beside the release scales), so the release path cannot run in the same
/// process. The shared expert stays outside the kernel and runs before it. Outputs are not
/// bitwise equal to the release path's: the kernel quantizes activations per 32 columns.
pub(crate) fn mega_requested() -> Result<bool> {
    match std::env::var("HY4F_MEGA_MOE").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(error("HY4F_MEGA_MOE must be 0 or 1")),
    }
}

/// Most rows of one Mega MoE call: a step's rows on one rank.
pub(crate) const MEGA_ROWS: usize = mega::ROWS;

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
        let v = "HY4F_MOE_CUDA_ROOT";
        assert_eq!(pick_root(&stage, "cuda_root", v, None).unwrap(), "/usr/local/cuda");
        assert_eq!(pick_root(&json!({}), "cuda_root", v, Some("/opt/cuda".into())).unwrap(), "/opt/cuda");
        assert!(pick_root(&stage, "cuda_root", v, Some("/opt/cuda".into())).is_err());
        assert!(pick_root(&json!({}), "cuda_root", v, None).is_err());
        assert!(pick_root(&json!({}), "cuda_root", v, Some("cuda".into())).is_err());
    }
}

#[cfg(test)]
mod routed_bank_tests {
    use super::*;

    /// 77 banks, layers 1..=77, of 93,012,885,504 weight bytes
    /// (77 x 32 x 3 x 2048 x 6144) and 726,663,168 scale bytes, 93,739,548,672 in all.
    #[test]
    fn the_trunk_banks_are_p3_section_2_4s_figures() {
        let w13 = LOCAL_EXPERTS * 2 * INTERMEDIATE * HIDDEN;
        let s13 = LOCAL_EXPERTS * 2 * INTERMEDIATE * (HIDDEN / 128);
        let w2 = LOCAL_EXPERTS * HIDDEN * INTERMEDIATE;
        let s2 = LOCAL_EXPERTS * HIDDEN * (INTERMEDIATE / 128);
        assert_eq!(Bank::BYTES, [w13, s13, w2, s2]);
        let layer = ((Bank::BYTES[0] + Bank::BYTES[2]) as u64, (Bank::BYTES[1] + Bank::BYTES[3]) as u64);
        let banks = usize::from(END_LAYER - FIRST_LAYER);
        let trunk = RoutedBankBytes::of(FIRST_LAYER, std::iter::repeat_n(layer, banks));
        assert_eq!(
            trunk,
            RoutedBankBytes {
                banks,
                first_layer: 1,
                last_layer: 41,
                weight_bytes: (banks as u64) * (LOCAL_EXPERTS as u64) * 3 * (INTERMEDIATE as u64) * (HIDDEN as u64),
                scale_bytes: (banks as u64) * ((s13 + s2) as u64),
            }
        );
        let mtp = RoutedBankBytes::of(FIRST_LAYER, std::iter::repeat_n(layer, usize::from(MTP_END_LAYER - FIRST_LAYER)));
        assert_eq!((mtp.banks, mtp.first_layer, mtp.last_layer), (42, 1, 42));
        let none = RoutedBankBytes::of(FIRST_LAYER, std::iter::empty());
        assert_eq!((none.banks, none.last_layer, none.weight_bytes, none.scale_bytes), (0, 1, 0, 0));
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
    /// The gate/up weight rows (and their release scales) are interleaved in runs of 8, the
    /// layout of DeepGEMM's Mega MoE kernel: only Mega MoE reads such a bank.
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
            scales: alloc(Bank::BYTES[1])?,
            fence: Event::new_disable_timing().map_err(error)?,
        })
    }
}

/// The Mega MoE scales (`mega::mega_scales`) of `groups` packed projections of `rows` x
/// `columns` whose release scales are `release` (complete, not interleaved), in a new buffer.
fn upload_mega_scales(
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
    /// Bytes of one layer's bank: the gate/up and down FP8 weights of this rank's 32 experts and
    /// their per-row UE8M0 scales, packed four to an int32 (one word per 512 columns).
    const BYTES: [usize; 4] = [
        LOCAL_EXPERTS * 2 * INTERMEDIATE * HIDDEN,
        LOCAL_EXPERTS * 2 * INTERMEDIATE * (HIDDEN / 512) * 4,
        LOCAL_EXPERTS * HIDDEN * INTERMEDIATE,
        LOCAL_EXPERTS * HIDDEN * (INTERMEDIATE / 512) * 4,
    ];

    fn alloc() -> Result<Self> {
        let [gate_up, gate_up_scales, down, down_scales] = Self::BYTES;
        Ok(Self {
            gate_up: alloc(gate_up)?,
            gate_up_scales: alloc(gate_up_scales)?,
            down: alloc(down)?,
            down_scales: alloc(down_scales)?,
            interleaved: false,
            mega: None,
        })
    }

    /// Bytes the Mega MoE scales of one layer's bank add: four times the release scales.
    const MEGA_SCALE_BYTES: usize = 4 * (Self::BYTES[1] + Self::BYTES[3]);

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
        if added != Self::MEGA_SCALE_BYTES {
            return Err(error("the Mega MoE scales are not four times the release scales"));
        }
        self.interleaved = true;
        self.mega = Some(scales);
        Ok(added)
    }

    /// The allocated bytes: (weights, scales), the Mega MoE scales included.
    fn bytes(&self) -> (u64, u64) {
        let size = |buffer: &DeviceBuf| buffer.bytes() as u64;
        let mega = self.mega.as_ref().map_or(0, |scales| size(&scales.gate_up) + size(&scales.down));
        (size(&self.gate_up) + size(&self.down), size(&self.gate_up_scales) + size(&self.down_scales) + mega)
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

/// This rank's routed expert banks as allocated (checked on every
/// rank): one bank per routed layer from `first_layer` to `last_layer`, the FP8 weights and the
/// UE8M0 scales apart, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedBankBytes {
    pub banks: usize,
    pub first_layer: u16,
    pub last_layer: u16,
    pub weight_bytes: u64,
    pub scale_bytes: u64,
}

impl RoutedBankBytes {
    /// The report of banks of the given (weight, scale) bytes, the first one of layer `first_layer`.
    fn of(first_layer: u16, banks: impl ExactSizeIterator<Item = (u64, u64)>) -> Self {
        let count = banks.len();
        let (weight_bytes, scale_bytes) = banks.fold((0, 0), |(w, s), (bw, bs)| (w + bw, s + bs));
        Self {
            banks: count,
            first_layer,
            last_layer: first_layer + count.saturating_sub(1) as u16,
            weight_bytes,
            scale_bytes,
        }
    }

    /// The `ready` event's `routed_bank` object.
    pub fn json(&self) -> Value {
        serde_json::json!({
            "banks": self.banks,
            "first_layer": self.first_layer,
            "last_layer": self.last_layer,
            "weight_bytes": self.weight_bytes,
            "scale_bytes": self.scale_bytes,
            "bytes": self.weight_bytes + self.scale_bytes,
        })
    }
}

/// The extend layer's expert-aligned workspace after a pass (the layer dump, format 4): the routed
/// experts' gate/up GEMM runs inside the prefill layer library's one call, which hands back only
/// the combine result, but it reads and writes buffers this owner passes it (`prefill_layer.c`
/// `grouped_layer`), and these views read them. Valid after the pass (the stream synchronized)
/// until the next one; a round above `capacity` rows ran in a block the library allocated and
/// freed instead.
pub(crate) struct ExpertWorkspace<'a> {
    /// The gate/up GEMM's A rows (workspace slot 2), FP8 E4M3 [capacity, 6144].
    pub input: &'a DeviceBuf,
    /// Their UE8M0 scale words (slot 3), MN-major with the round's row count as pitch: word w of
    /// row r at `w * total + r`, four 128-column scales per word.
    pub scales: &'a DeviceBuf,
    /// The gate/up GEMM's output (slot 6), BF16 [capacity, 4096] (gate columns first).
    pub gate_up: &'a DeviceBuf,
    /// The local expert of each row (slot 11), I32 [capacity].
    pub groups: &'a DeviceBuf,
    /// The per-expert ends (slot 12), I32 [32].
    pub ends: &'a DeviceBuf,
    /// Rows the workspace holds.
    pub capacity: usize,
}

/// The workspace bound the prefill layer library lowers for a test (`prefill_layer.c`); a
/// round above it runs in a block the library frees, out of the dump's reach.
const LOWERED_GROUPED_ROWS: &str = "HY4F_DEBUG_PREFILL_GROUPED_ROWS";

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
    /// Pack one 3D-packed expert slice `[n, k]` (FP8) + BF16 `[n/128, k/128]` scales directly.
    fn one_packed_bf16_scales(
        &mut self,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        label: &str,
        shape: (usize, usize),
        local: usize,
        packed: (&DeviceBuf, &DeviceBuf),
    ) -> Result<()> {
        let (n, k) = shape;
        let expected_w = n * k;
        let expected_s = (n / 128) * (k / 128) * 2;
        if weight_bytes.len() != expected_w || scale_bytes.len() != expected_s {
            return Err(error(format!(
                "wrong 3D-packed expert extent at {label}: got ({}, {}), expected ({expected_w}, {expected_s})",
                weight_bytes.len(),
                scale_bytes.len()
            )));
        }
        use crate::forward_device::capacity_worker::startup_detail as detail;
        let copied = std::time::Instant::now();
        self.weights.write(0, weight_bytes).map_err(error)?;
        self.scales.write(0, scale_bytes).map_err(error)?;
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
                "pack {label}: {}",
                diagnostic(self.last_error)
            )));
        }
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

/// Mega MoE (`HY4F_MEGA_MOE`): DeepGEMM's entries, the symmetric buffer every rank mapped, the
/// C10/TVM stream scope, and the two masked rows an idle rank runs.
struct Mega {
    ffi: mega::Ffi,
    buffer: mega::SymBuffer,
    scope: mega::Scope,
    /// `[IDLE_ROWS][TOP_K]` int32 expert ids, all -1 (no expert).
    idle_ids: DeviceBuf,
    /// `[IDLE_ROWS][TOP_K]` FP32 weights, all 0.
    idle_weights: DeviceBuf,
    /// `[IDLE_ROWS][HIDDEN]` BF16 zeros, the idle call's input.
    idle_input: DeviceBuf,
    /// `[IDLE_ROWS][HIDDEN]` BF16, the idle call's output (never read).
    idle_output: DeviceBuf,
}

impl Mega {
    /// Rows of an idle rank's call: every rank runs every layer, an idle one on masked rows.
    const IDLE_ROWS: usize = 2;

    fn open(ffi: mega::Ffi, buffer: mega::SymBuffer, scope: Raw) -> Result<Self> {
        let mut idle_ids = alloc(Self::IDLE_ROWS * TOP_K * 4)?;
        let mut idle_weights = alloc(Self::IDLE_ROWS * TOP_K * 4)?;
        let mut idle_input = alloc(Self::IDLE_ROWS * HIDDEN * 2)?;
        idle_ids.write(0, &[0xff; Self::IDLE_ROWS * TOP_K * 4]).map_err(error)?;
        idle_weights.write(0, &[0; Self::IDLE_ROWS * TOP_K * 4]).map_err(error)?;
        idle_input.write(0, &vec![0; Self::IDLE_ROWS * HIDDEN * 2]).map_err(error)?;
        Ok(Self {
            ffi,
            buffer,
            scope: unsafe { std::mem::transmute::<Raw, mega::Scope>(scope) },
            idle_ids,
            idle_weights,
            idle_input,
            idle_output: alloc(Self::IDLE_ROWS * HIDDEN * 2)?,
        })
    }
}
pub(crate) use prefill::UNUSED_SLOT_BYTES as PREFILL_UNUSED_SLOT_BYTES;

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
    /// With the combine source shared ([`Runtime::new_normal_capacity`]'s `share_combine_source`):
    /// the one allocation that holds slots 2 and 6 and, over both, slot 10 (`scratch[2]`, `[6]` and
    /// `[10]` are views into it).
    _shared_slots: Option<DeviceBuf>,
    bf16: DeviceBuf,
    ids: DeviceBuf,
    routes: DeviceBuf,
    invalid: DeviceBuf,
    sequence: u64,
    next_layer: u16,
    /// One past the last routed layer of every pass: 78, or 79 with the MTP layer.
    end_layer: u16,
    failed: bool,
    /// Every routed layer runs Mega MoE (`HY4F_MEGA_MOE`); the banks are in its layout.
    mega: Option<Mega>,
}

impl Runtime {
    /// The live NCCL communicator of the eight ranks this session opened (a pooled prefill splits
    /// its exchange communicator off it).
    pub(crate) fn communicator(&self) -> usize {
        self.session.comm
    }
    pub fn new(
        dir: &Path,
        rank: i32,
        stream: Arc<Mutex<Stream>>,
        src: &dyn HostBytes,
        cookie: &[u8; COOKIE_BYTES],
    ) -> Result<Self> {
        let runtime = Self::new_with_geometry(
            dir,
            rank,
            stream,
            src,
            cookie,
            budget::Geometry::legacy(),
            END_LAYER,
            false,
        )?;
        runtime.log_quantized_input(None);
        Ok(runtime)
    }

    /// The open log of the quantized MoE input (`HY4F_R10F_QUANTIZED_MOE_INPUT`), as it runs: `extend`
    /// (the prefill layer takes the frame's quantized rows) and `verify` (the decode layer does),
    /// each only where some MoE layer's shared MLP quantizes into that frame, which a shared expert
    /// served at BF16 does not. The capacity owner passes how many MoE layers have an FP8 shared
    /// expert (`fp8_shared_layers`, also logged); the legacy owner passes `None` and logs the
    /// bundle's entries.
    pub(crate) fn log_quantized_input(&self, fp8_shared_layers: Option<usize>) {
        if self.prepare_ids.is_none() {
            return;
        }
        let used = fp8_shared_layers != Some(0);
        let extend = used && self.prefill.as_ref().is_some_and(|prefill| prefill.accepts_quantized());
        let verify = used && self.decode_quantized.is_some() && self.low_latency.is_none();
        let layers = fp8_shared_layers.map_or(String::new(), |n| format!(" fp8_shared_layers={n}"));
        eprintln!(
            "HY4F_R10F_QUANTIZED_MOE_INPUT rank={} extend={} verify={}{layers}",
            self.rank,
            u8::from(extend),
            u8::from(verify)
        );
    }
    /// The capacity owner; `mtp` adds the MTP layer 78's local experts as a last layer.
    /// `share_combine_source` places workspace slot 10 (the combine source, written by the layer's
    /// gather or weighted sum after its last read of slots 2 and 6) over slots 2 and 6, one
    /// allocation for the three. The combine reads slot 10 on DeepEP's communication stream, and the
    /// compute stream waits for it before anything later runs there (the combine's own wait on that
    /// stream, or `r10_ep_combine_wait` with combine overlap); the round then retires in that
    /// stream's order (`r5_ep_retire_ordered`), so every later write of slot 2 or 6 follows the
    /// combine's reads. The layer dump, which reads slots 2 and 6 after the layer, needs them apart.
    pub(crate) fn new_normal_capacity(
        dir: &Path,
        rank: i32,
        stream: Arc<Mutex<Stream>>,
        src: &dyn HostBytes,
        cookie: &[u8; COOKIE_BYTES],
        mtp: bool,
        share_combine_source: bool,
    ) -> Result<Self> {
        Self::new_with_geometry(
            dir,
            rank,
            stream,
            src,
            cookie,
            budget::Geometry::capacity_normal(prefill::Config::normal_input_capacity()?),
            if mtp { MTP_END_LAYER } else { END_LAYER },
            share_combine_source,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn new_with_geometry(
        dir: &Path,
        rank: i32,
        stream: Arc<Mutex<Stream>>,
        src: &dyn HostBytes,
        cookie: &[u8; COOKIE_BYTES],
        geometry: budget::Geometry,
        end_layer: u16,
        share_combine_source: bool,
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
        // Hy4f: the routed experts' SwiGLU clamp + FP8 quantization, SGLang's own masked module
        // (silu_and_mul_masked_post_quant, built by SGLang's loader; native/r5_moe/clamp.h). The
        // decode layer calls it through hy4f_moe_clamp_masked.
        let activation = module(dir, &manifest, "libhy4f_clamp_masked.so")?;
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
            .filter(|_| !route_status)
            .map(|raw| unsafe { std::mem::transmute::<Raw, Launch>(raw) });
        // The official decode layer (the shipped liblayer built from its decode_layer.c) has no
        // quantized verify entry. A rebuilt layer that exports it would silently turn on the
        // verify side of quantized input, which was measured and not adopted (504/510); refuse it
        // unless the measurement switch asks for it.
        if decode_quantized.is_some() && !decode_quantized_requested() {
            return Err(error(
                "the decode layer library exports r10_moe_decode_quantized (the quantized-input verify entry, not \
                 adopted); build liblayer from the frozen decode_layer.c or set \
                 HY4F_DEBUG_R10F_DECODE_QUANTIZED=1 for a measurement",
            ));
        }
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
            eprintln!("HY4F_R7_MOE_STATUS_IN_ROUTE rank={rank} prepared=1");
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
        // stages, whose workers see no HY4F_R7_* environment: the expand's overflow flag is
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
            let reset = load_kernel(dir, &manifest, "reset.cubin", b"hy4f_r7_zero_u32\0")?;
            let bind_reset = symbol!(repack, "r7_moe_bind_status_reset", BindStatusReset);
            status(unsafe { bind_reset(reset) }, "preload MoE SM status reset")?;
            eprintln!("HY4F_R7_MOE_STATUS_RESET rank={rank} prepared=1");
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
            activation.symbol(b"__tvm_ffi_run\0")?,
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
        let mega_on = mega_requested()?;
        if mega_on {
            if !geometry.normal_only || prefill.is_none() {
                return Err(error("HY4F_MEGA_MOE serves the capacity owner with its prefill library only"));
            }
            let cache = std::env::var_os("DG_JIT_CACHE_DIR").map(std::path::PathBuf::from);
            mega::check_entries(cache.as_deref())?;
        }
        let banks = {
            let compute = stream.lock().map_err(error)?;
            let stage = if mega_on { Some(InterleaveStage::alloc()?) } else { None };
            let mut mega_bytes = 0;
            let mut pack = ColdPack {
                rank,
                stream: &compute,
                pack: symbol!(packing, "r5_moe_pack_expert_weights_bf16_scales", Pack),
                last_error: symbol!(packing, "r5_moe_weight_pack_last_error", LastError),
                weights: alloc(2 * INTERMEDIATE * HIDDEN)?,
                scales: alloc(2 * INTERMEDIATE * HIDDEN / (128 * 128) * 2)?,
                fence: Event::new_disable_timing().map_err(error)?,
            };
            let gu_w_one = 2 * INTERMEDIATE * HIDDEN;
            let gu_s_one = (2 * INTERMEDIATE / 128) * (HIDDEN / 128) * 2;
            let dn_w_one = HIDDEN * INTERMEDIATE;
            let dn_s_one = (HIDDEN / 128) * (INTERMEDIATE / 128) * 2;
            let rank_first = rank as usize * LOCAL_EXPERTS;
            let mut banks = Vec::with_capacity(usize::from(end_layer - FIRST_LAYER));
            for layer in FIRST_LAYER..end_layer {
                let mut bank = Bank::alloc()?;
                // Hy4f stores routed experts as 3D packed FP8 tensors + BF16 *_scale_inv:
                // slice this rank's 64 experts directly by byte offset without reading other ranks.
                let gu_w = src.bytes_at(
                    &format!("model.layers.{layer}.mlp.experts.gate_up_proj"),
                    (rank_first * gu_w_one) as u64,
                    LOCAL_EXPERTS * gu_w_one,
                )?;
                let gu_s = src.bytes_at(
                    &format!("model.layers.{layer}.mlp.experts.gate_up_proj_scale_inv"),
                    (rank_first * gu_s_one) as u64,
                    LOCAL_EXPERTS * gu_s_one,
                )?;
                let dn_w = src.bytes_at(
                    &format!("model.layers.{layer}.mlp.experts.down_proj"),
                    (rank_first * dn_w_one) as u64,
                    LOCAL_EXPERTS * dn_w_one,
                )?;
                let dn_s = src.bytes_at(
                    &format!("model.layers.{layer}.mlp.experts.down_proj_scale_inv"),
                    (rank_first * dn_s_one) as u64,
                    LOCAL_EXPERTS * dn_s_one,
                )?;
                for local in 0..LOCAL_EXPERTS {
                    let expert = rank_first + local;
                    pack.one_packed_bf16_scales(
                        &gu_w[local * gu_w_one..(local + 1) * gu_w_one],
                        &gu_s[local * gu_s_one..(local + 1) * gu_s_one],
                        &format!("model.layers.{layer}.mlp.experts[{expert}].gate_up_proj"),
                        (2 * INTERMEDIATE, HIDDEN),
                        local,
                        (&bank.gate_up, &bank.gate_up_scales),
                    )?;
                    pack.one_packed_bf16_scales(
                        &dn_w[local * dn_w_one..(local + 1) * dn_w_one],
                        &dn_s[local * dn_s_one..(local + 1) * dn_s_one],
                        &format!("model.layers.{layer}.mlp.experts[{expert}].down_proj"),
                        (HIDDEN, INTERMEDIATE),
                        local,
                        (&bank.down, &bank.down_scales),
                    )?;
                }
                if let Some(stage) = &stage {
                    mega_bytes += bank.prepare_mega(&compute, stage)?;
                }
                banks.push(bank);
            }
            if mega_on {
                eprintln!("HY4F_MEGA_MOE rank={rank} interleaved_layers={} scale_bytes={mega_bytes}", banks.len());
            }
            banks
        };
        let sizes = geometry.scratch_bytes();
        let (scratch, shared_slots) = if share_combine_source {
            let (union, offsets) = budget::shared_combine_layout(&sizes);
            let union = alloc(union)?;
            let scratch = sizes
                .iter()
                .enumerate()
                .map(|(slot, &bytes)| match offsets[slot] {
                    Some(offset) => Ok(DeviceBuf::from_dev_ptr(union.ptr_at(offset).cast_mut(), bytes)),
                    None => alloc(bytes),
                })
                .collect::<Result<Vec<_>>>()?;
            (scratch, Some(union))
        } else {
            (sizes.into_iter().map(alloc).collect::<Result<Vec<_>>>()?, None)
        };
        let ids = alloc(geometry.input * TOP_K * 8)?;
        let routes = alloc(geometry.input * TOP_K * 4)?;
        let bf16 = alloc(geometry.input * HIDDEN * 2)?;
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
        let mega = if mega_on {
            let scope = prefill
                .as_ref()
                .ok_or_else(|| error("Mega MoE needs the prefill library"))?
                .stream_scope()?;
            let ffi = mega::Ffi::open()?;
            let buffer = {
                let compute = stream.lock().map_err(error)?;
                mega::SymBuffer::open(&ffi, &session, rank, &compute)?
            };
            let block_m: Vec<String> = buffer.block_m.iter().map(usize::to_string).collect();
            eprintln!(
                "HY4F_MEGA_MOE rank={rank} symmetric_bytes={} rows={MEGA_ROWS} max_tokens={} block_m={}",
                buffer.local.bytes(),
                mega::MAX_TOKENS,
                block_m.join(",")
            );
            let mega = Mega::open(ffi, buffer, scope)?;
            crate::forward_device::capacity_worker::startup_mark("mega_moe_open");
            Some(mega)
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
        let low_latency = match low_latency_symbols {
            Some((open, ops, launch, last_error)) => {
                let mut session = ptr::null_mut();
                if unsafe { open(rank, comm, &mut session) } != 0 {
                    return Err(error(format!("open low-latency transport: {}", diagnostic(last_error))));
                }
                crate::forward_device::capacity_worker::startup_mark("deepep_ll_open");
                eprintln!("HY4F_R10_LOW_LATENCY_VERIFY rank={rank} opened=1");
                Some(LowLatency { session: session as usize, ops, launch, last_error })
            }
            None => None,
        };
        // A transport built with --verify-graph links the verify-step graph entries.
        let verify_graph = match transport.symbol(b"hy4f_verify_graph_begin\0") {
            Ok(begin) => Some(unsafe {
                crate::verify_graph::Api::from_symbols(
                    begin,
                    transport.symbol(b"hy4f_verify_graph_end\0")?,
                    transport.symbol(b"hy4f_verify_graph_launch\0")?,
                    transport.symbol(b"hy4f_verify_graph_destroy\0")?,
                    transport.symbol(b"hy4f_verify_graph_last_error\0")?,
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
            _shared_slots: shared_slots,
            bf16,
            ids,
            routes,
            invalid,
            sequence: 0,
            next_layer: FIRST_LAYER,
            end_layer,
            failed: false,
            mega,
        })
    }

    /// Mega MoE is on for this process: callers use [`Self::run_mega`] and
    /// [`Self::run_mega_idle`] for every routed layer instead of `run`.
    pub(crate) fn mega_enabled(&self) -> bool {
        self.mega.is_some()
    }

    /// Run layer `layer` through Mega MoE: `rows` rows (1..=`MEGA_ROWS`) of BF16 `input`, their
    /// route (`ids` int32 `[rows][8]`, `weights` FP32 `[rows][8]`, not scaled by the routed
    /// scaling factor), and `output`, `rows` BF16 rows that receive the routed experts' weighted
    /// sum. `output` must not be `input`'s buffer when the caller still reads the input.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_mega(
        &mut self,
        stream: &Stream,
        layer: u16,
        rows: usize,
        input: &DeviceBuf,
        ids: &DeviceBuf,
        weights: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        let io = mega::LayerIo { rows, input: raw(input), ids: raw(ids), weights: raw(weights), output: raw(output) };
        let sized = input.bytes() >= rows * HIDDEN * 2
            && output.bytes() >= rows * HIDDEN * 2
            && ids.bytes() >= rows * TOP_K * 4
            && weights.bytes() >= rows * TOP_K * 4;
        self.mega_checked(stream, layer, io, sized)
    }

    /// An idle rank's Mega MoE call of layer `layer`: masked rows, so that this rank's experts
    /// serve the other ranks' rows.
    pub(crate) fn run_mega_idle(&mut self, stream: &Stream, layer: u16) -> Result<()> {
        let io = {
            let mega = self.mega.as_ref().ok_or_else(|| error("Mega MoE is off"))?;
            mega::LayerIo {
                rows: Mega::IDLE_ROWS,
                input: raw(&mega.idle_input),
                ids: raw(&mega.idle_ids),
                weights: raw(&mega.idle_weights),
                output: raw(&mega.idle_output),
            }
        };
        self.mega_checked(stream, layer, io, true)
    }

    fn mega_checked(&mut self, stream: &Stream, layer: u16, io: mega::LayerIo, sized: bool) -> Result<()> {
        if self.failed
            || self.owner != thread::current().id()
            || current_device_index() != self.rank
            || stream.as_raw() as usize != self.bound_stream
            || layer != self.next_layer
            || self.pending.is_some()
            || self.mega.is_none()
        {
            return Err(error("failed owner, wrong actor, unexpected layer order or Mega MoE off"));
        }
        let result = if sized {
            self.mega_call(stream, layer, &io)
        } else {
            Err(error(format!("a Mega MoE call of {} rows needs that many input, route and output rows", io.rows)))
        };
        match &result {
            Ok(()) => self.next_layer = if layer + 1 == self.end_layer { FIRST_LAYER } else { layer + 1 },
            Err(error) => {
                eprintln!("r5-native-moe: rank={} layer={layer} Mega MoE: {error}", self.rank);
                self.failed = true;
            }
        }
        result
    }

    fn mega_call(&self, stream: &Stream, layer: u16, io: &mega::LayerIo) -> Result<()> {
        let mega = self.mega.as_ref().ok_or_else(|| error("Mega MoE is off"))?;
        let bank = self
            .bank
            .get(usize::from(layer.wrapping_sub(FIRST_LAYER)))
            .ok_or_else(|| error(format!("layer {layer} has no routed bank")))?;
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
        };
        mega::run_layer(mega.scope, &mega.ffi, &mega.buffer, self.rank, stream, &weights, io)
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
        if self.mega.is_some() {
            return Err(error("the banks are in the Mega MoE layout (HY4F_MEGA_MOE); the release layer cannot read them"));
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
        let (result, low_latency) = self.submit_layer(st, layer, rows, quantized, None)?;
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
    /// result's data is valid only after `wait`. Returns the result and whether the
    /// low-latency transport served it.
    fn submit_layer(
        &mut self,
        st: Raw,
        layer: u16,
        rows: i64,
        quantized: bool,
        combine_sms: Option<i32>,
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
        let weights = self.bank[usize::from(layer - FIRST_LAYER)].abi();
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
            // Stage 10 is the prefill layer's overflow workspace (prefill_layer.c): its
            // HY4F_PREFILL_GROUPED_OVERFLOW_FAILED line carries this ticket.
            let overflow = if prefill.is_some() && cause.stage == 10 {
                format!(" (overflow workspace, ticket {})", self.sequence)
            } else {
                String::new()
            };
            return Err(error(format!(
                "layer {layer} native stage {} status {}{overflow}: {}",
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

    /// The layer dump (format 4): the expert-aligned workspace of the current extend pass (see
    /// [`ExpertWorkspace`]); refused outside an extend pass of the normal-capacity prefill layer.
    /// A view of the gate/up workspace (slot 6): the dense layer's SwiGLU input rows
    /// (`r5_native_dense::Runtime::adopt_dense_gate_up`).
    pub(crate) fn gate_up_slot(&self) -> DeviceBuf {
        DeviceBuf::from_dev_ptr(self.scratch[6].ptr().cast_mut(), self.scratch[6].bytes())
    }

    /// Whether slot 10 shares its allocation with slots 2 and 6.
    pub(crate) fn shares_combine_source(&self) -> bool {
        self._shared_slots.is_some()
    }

    pub(crate) fn expert_workspace(&self) -> Result<ExpertWorkspace<'_>> {
        if self._shared_slots.is_some() {
            return Err(error("the layer dump reads slots 2 and 6 after the layer; the combine source shares them"));
        }
        let prefill = self
            .prefill
            .as_ref()
            .filter(|_| self.extend && self.geometry.normal_only && self.pending.is_none())
            .ok_or_else(|| error("the expert-aligned workspace belongs to a finished normal-capacity extend pass"))?;
        if std::env::var_os(LOWERED_GROUPED_ROWS).is_some_and(|v| !v.is_empty()) {
            return Err(error(format!("{LOWERED_GROUPED_ROWS} moves rounds out of the workspace the dump reads")));
        }
        let (groups, ends) = prefill.scatter_rows();
        let capacity = self.geometry.grouped;
        let (input, scales, gate_up) = (&self.scratch[2], &self.scratch[3], &self.scratch[6]);
        if input.bytes() < capacity * HIDDEN
            || scales.bytes() < capacity * (HIDDEN / 512) * 4
            || gate_up.bytes() < capacity * 2 * INTERMEDIATE * 2
            || groups.bytes() < capacity * 4
            || ends.bytes() != LOCAL_EXPERTS * 4
        {
            return Err(error("the expert-aligned workspace is smaller than its rows"));
        }
        Ok(ExpertWorkspace { input, scales, gate_up, groups, ends, capacity })
    }

    /// The layer dump (format 4): set the per-expert ends to -1 before a dumped extend pass. The layer
    /// library writes all 32 whenever this rank receives rows and leaves them otherwise, so the
    /// mark tells a pass without rows from ends a previous pass left. Waits for `stream` first
    /// (earlier passes read the ends there); no computed value changes.
    pub(crate) fn mark_expert_ends(&mut self, stream: &Stream) -> Result<()> {
        if !self.extend || self.pending.is_some() || stream.as_raw() as usize != self.bound_stream {
            return Err(error("the expert ends are marked between extend passes, on the owner's stream"));
        }
        let prefill = self.prefill.as_mut().ok_or_else(|| error("no prefill layer"))?;
        if crate::forward_device::sync_kernel_writes(stream, "expert ends mark").is_err() {
            eprintln!("r5-native-moe: unknown completion before the expert ends mark; abort with owners live");
            std::process::abort();
        }
        prefill.expert_ends_mut().write(0, &[0xff; LOCAL_EXPERTS * 4]).map_err(error)
    }

    /// The routed expert banks this owner allocated, from the buffers themselves.
    pub fn routed_bank_bytes(&self) -> RoutedBankBytes {
        RoutedBankBytes::of(FIRST_LAYER, self.bank.iter().map(Bank::bytes))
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
            .filter(|_| self.mega.is_none() && self.extend && self.accepts_quantized() && !self.dense_frame_only)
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
        let st = stream.as_raw();
        let submitted = self
            .stage_rows(st, Some((input, true, ids, weights)), |_| true, true)
            .and_then(|rows| {
                self.submit_layer(st, layer, rows, true, Some(sms))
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
        let early = std::env::var("HY4F_DEBUG_MERGE_BEFORE_COMBINE_WAIT").as_deref() == Ok("1");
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
