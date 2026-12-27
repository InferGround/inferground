//! Eager absorbed MLA on a single process-owned GLM-5.3 rank.
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use hy4f_kernels::elementwise;
use hy4f_kernels::hy4f::r4_group_rows;
use hy4f_kernels::host::{current_device_index, DeviceBuf, Event, Stream};
use serde_json::Value;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

type Raw = *mut c_void;
pub(crate) const HEADS: usize = 64;
const LATENT: usize = 512;
const QUERY: usize = 256;
const VALUE: usize = 256;
const ROW: usize = 576;
const INDEX_WIDTH: usize = 2048;
const PAGE: usize = 64;
const LAYERS: usize = crate::hy4f_contract::LAYERS as usize;
static ADMITTED: AtomicBool = AtomicBool::new(false);

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r5-native-mla: {message}"))
}

fn alloc(bytes: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(bytes).map_err(error)
}

fn raw(buffer: &DeviceBuf) -> Raw {
    buffer.ptr().cast_mut().cast()
}

fn stage(status: i32, name: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(error(format!("{name} returned {status}")))
    }
}

#[repr(C)]
struct Tensor {
    data: Raw,
    device_type: i32,
    device_id: i32,
    ndim: i32,
    code: u8,
    bits: u8,
    lanes: u16,
    shape: *const i64,
    strides: *const i64,
    offset: u64,
}

impl Tensor {
    fn new(buffer: Raw, rank: i32, code: u8, bits: u8, shape: &[i64], strides: &[i64]) -> Self {
        Self {
            data: buffer,
            device_type: 2,
            device_id: rank,
            ndim: shape.len() as i32,
            code,
            bits,
            lanes: 1,
            shape: shape.as_ptr(),
            strides: strides.as_ptr(),
            offset: 0,
        }
    }
}

#[repr(C)]
struct Decode {
    out: *const Tensor,
    query: *const Tensor,
    kv: *const Tensor,
    workspace: *const Tensor,
    counter: *const Tensor,
    tables: *const Tensor,
    lengths: *const Tensor,
    max_kv_len: i64,
    sm_count: i64,
    scale: f64,
    enable_pdl: i32,
    /// The layer's attention sinks, float32 `[HEADS]` (Hy4f, P3 S1). Last, so the fields before it
    /// keep the layout the BF16 adapter (`r5_flashinfer/sparse_mla.c`) reads; only the FP8
    /// adapter (`native/capacity/fp8_sparse_mla.c`) reads it, and refuses a call without it.
    sinks: *const Tensor,
}

#[repr(C)]
struct Cubin {
    path: *const c_char,
    sha256: *const c_char,
    data: *const u8,
    bytes: i32,
}

type Bind = unsafe extern "C" fn(i32, Raw) -> i32;
type SmCount = unsafe extern "C" fn(i32, *mut i32) -> i32;
type Prepare = unsafe extern "C" fn(i32, Raw, Raw, Raw, Raw, Raw) -> i32;
/// hy4f_mla_prepare_absorb_bf16(rank, stream, weight, key, value): Hy4f's BF16 kv_b, no scale.
type PrepareBf16 = unsafe extern "C" fn(i32, Raw, Raw, Raw, Raw) -> i32;
type Bmm = unsafe extern "C" fn(i32, Raw, i32, i64, Raw, i64, i64, Raw, Raw) -> i32;
type AbsorbError = unsafe extern "C" fn() -> *const c_char;
type Join = unsafe extern "C" fn(Raw, Raw, Raw, Raw, u32) -> i32;
type Store = unsafe extern "C" fn(Raw, Raw, Raw, Raw, u32, u32, u32, u32, u32, Raw, Raw) -> i32;
type Index =
    unsafe extern "C" fn(Raw, Raw, Raw, u32, u32, u32, u32, u32, u32, u32, Raw, Raw, Raw) -> i32;
type DecodeGraphFrame = unsafe extern "C" fn(
    Raw, Raw, Raw, Raw, u32, u32, u32, u32, Raw, Raw, Raw, Raw, Raw, Raw,
) -> i32;
type SafeCall = unsafe extern "C" fn(Raw, Raw, i32, Raw) -> i32;
type SetStream = unsafe extern "C" fn(i32, i32, Raw, *mut Raw) -> i32;
type Adapter = unsafe extern "C" fn(SafeCall, SetStream, Raw, *const Decode) -> i32;
type Register = unsafe extern "C" fn(Raw, Raw, *const Cubin, usize) -> i32;
type Misses = unsafe extern "C" fn() -> u32;

struct Ops {
    bmm: Bmm,
    absorb_error: AbsorbError,
    join: Join,
    store: Store,
    index: Index,
    graph_frame: Option<DecodeGraphFrame>,
    adapter: Adapter,
    decode: SafeCall,
    set_stream: SetStream,
    misses: Misses,
}

struct Layer {
    key: DeviceBuf,
    value: DeviceBuf,
}

pub(super) struct Position<'a> {
    pub(super) table: &'a DeviceBuf,
    pub(super) live: &'a DeviceBuf,
    pub(super) request: u32,
    pub(super) token: u32,
    pub(super) logical_indices: &'a DeviceBuf,
    pub(super) count: u32,
}

pub(super) struct Runtime {
    ops: Ops,
    prefill: Option<PrefillOps>,
    pub(super) device_rope: bool,
    pub(super) bf16_rope: Option<crate::r7_bf16_chain::Runtime>,
    pub(super) qkv_config_eps: bool,
    pub(super) stream: Arc<Mutex<Stream>>,
    actor: ThreadId,
    rank: i32,
    stride: u32,
    blocks: u32,
    sm_count: i64,
    scale: f64,
    layers: Vec<Layer>,
    cache: DeviceBuf,
    q_bf16: DeviceBuf,
    absorbed: DeviceBuf,
    joined: DeviceBuf,
    latent_out: DeviceBuf,
    value_out: DeviceBuf,
    workspace: DeviceBuf,
    counter: DeviceBuf,
    indices: DeviceBuf,
    ascending_indices: Option<DeviceBuf>,
    length: DeviceBuf,
    flags: DeviceBuf,
    launched: usize,
    fused_ticket: Option<(u16, [usize; 8])>,
}

fn field_u64(row: &Value, key: &str) -> Result<u64> {
    row[key]
        .as_u64()
        .ok_or_else(|| error(format!("missing {key}")))
}

fn checked_bytes(path: &Path, row: &Value) -> Result<Vec<u8>> {
    let expected = field_u64(row, "bytes")?;
    let meta = std::fs::symlink_metadata(path).map_err(error)?;
    if !meta.is_file() || meta.len() != expected {
        return Err(error(format!(
            "incorrect file extent or type for {}",
            path.display()
        )));
    }
    let data = std::fs::read(path).map_err(error)?;
    if data.len() as u64 != expected
        || crate::forward_device::fnv1a64_bytes(&data) != field_u64(row, "fnv1a64")?
    {
        return Err(error(format!(
            "file identity mismatch for {}",
            path.display()
        )));
    }
    Ok(data)
}

type CubinImage = (CString, CString, Vec<u8>);

/// Where an installed tree keeps a cubin the SDK manifest names but the SDK directory does not
/// hold: the FlashInfer cubin wheel next to it, `<kernels>/hy4f/flashinfer-cubin/
/// flashinfer_cubin/cubins/<key>`. The release asset of the SDK leaves its 47 trtllm-gen FMHA
/// cubins out because they are byte-identical to that wheel's; the
/// extent, FNV and SHA-256 checks hold for either location.
fn wheel_cubin(dir: &Path, key: &str) -> Result<PathBuf> {
    let mut path = dir
        .parent()
        .ok_or_else(|| error("SDK directory has no parent"))?
        .join("flashinfer-cubin/flashinfer_cubin/cubins");
    let mut parts = 0;
    for part in key.split('/').filter(|part| !part.is_empty()) {
        if !matches!(Path::new(part).components().next(), Some(Component::Normal(_)))
            || Path::new(part).components().count() != 1
        {
            return Err(error("cubin key requires relative normal path parts"));
        }
        path.push(part);
        parts += 1;
    }
    if parts == 0 {
        return Err(error("empty cubin key"));
    }
    Ok(path)
}

/// The SDK directory's own copy of a cubin when it has one (measured stage layouts), else the
/// wheel's ([`wheel_cubin`]).
fn local_or_wheel(dir: &Path, file: &Path, key: &str) -> Result<PathBuf> {
    let local = dir.join(file);
    if std::fs::symlink_metadata(&local).is_ok() {
        return Ok(local);
    }
    wheel_cubin(dir, key)
}

fn images(dir: &Path, cfg: &Value) -> Result<Vec<CubinImage>> {
    let rows = cfg["cubins"]
        .as_array()
        .ok_or_else(|| error("missing cubins"))?;
    rows.iter()
        .map(|row| {
            let file = row["file"]
                .as_str()
                .ok_or_else(|| error("missing cubin filename"))?;
            let file = Path::new(file);
            if file.is_absolute()
                || file
                    .components()
                    .any(|part| !matches!(part, Component::Normal(_)))
            {
                return Err(error("cubins require relative normal paths"));
            }
            let key = row["key"]
                .as_str()
                .ok_or_else(|| error("missing cubin key"))?;
            let sha = row["sha256"]
                .as_str()
                .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                .ok_or_else(|| error("invalid cubin SHA-256"))?;
            Ok((
                CString::new(key).map_err(error)?,
                CString::new(sha).map_err(error)?,
                checked_bytes(&local_or_wheel(dir, file, key)?, row)?,
            ))
        })
        .collect()
}

macro_rules! symbol {
    ($module:ident, $name:literal, $ty:ty) => {{
        // Each static symbol is defined by the model-private native ABI.
        unsafe { std::mem::transmute::<Raw, $ty>($module.symbol(concat!($name, "\0").as_bytes())?) }
    }};
}

impl Runtime {
    pub(super) fn new(
        directory: &Path,
        stream: Arc<Mutex<Stream>>,
        rank: i32,
        stride: u32,
        blocks: u32,
        scale: f64,
        mut weight: impl FnMut(u16) -> Result<(DeviceBuf, DeviceBuf)>,
    ) -> Result<Self> {
        if !(0..8).contains(&rank)
            || current_device_index() != rank
            || stride == 0
            || blocks == 0
            || blocks > (i32::MAX as u32 / 128)
            || !(scale.is_finite() && scale > 0.0)
        {
            return Err(error("invalid rank, geometry, or scale"));
        }
        let qkv_config_eps = match std::env::var("HY4F_R5_NATIVE_QKV_CONFIG_EPS").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err(error("HY4F_R5_NATIVE_QKV_CONFIG_EPS must be 0 or 1")),
        };
        let cfg: Value =
            serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).map_err(error)?)
                .map_err(error)?;
        let open = |file| {
            let row = &cfg["modules"][file];
            Module::open(
                directory,
                Identity {
                    file,
                    bytes: usize::try_from(field_u64(row, "bytes")?).map_err(error)?,
                    fnv1a64: field_u64(row, "fnv1a64")?,
                },
            )
        };
        let host = open("libfmha.so")?;
        let adapter = open("libadapter.so")?;
        let absorb = open("libabsorb.so")?;
        let frame = open("libframe.so")?;
        let sm_status_reset = crate::r7_status_reset::requested(crate::r7_status_reset::Owner::Mla)?;
        let graph_frame = match std::env::var("HY4F_R5_NATIVE_MLA_DYNAMIC").as_deref() {
            Ok("1") if sm_status_reset => {
                type PrepareStatusReset = unsafe extern "C" fn() -> i32;
                let prepare_reset = symbol!(frame, "r7_mla_prepare_status_reset", PrepareStatusReset);
                stage(unsafe { prepare_reset() }, "preload MLA SM status reset")?;
                eprintln!("HY4F_R7_MLA_STATUS_RESET rank={} prepared=1", current_device_index());
                Some(symbol!(frame, "r7_mla_decode_graph_frame", DecodeGraphFrame))
            }
            Ok("1") => Some(symbol!(frame, "r5_mla_decode_graph_frame", DecodeGraphFrame)),
            Ok("0") | Err(std::env::VarError::NotPresent) if !sm_status_reset => None,
            Ok("0") | Err(std::env::VarError::NotPresent) => {
                return Err(error("MLA SM status reset requires live dynamic MLA"));
            }
            _ => return Err(error("HY4F_R5_NATIVE_MLA_DYNAMIC must be 0 or 1")),
        };
        let ops = Ops {
            bmm: symbol!(absorb, "r5_mla_absorb_bmm", Bmm),
            absorb_error: symbol!(absorb, "r5_mla_absorb_last_error", AbsorbError),
            join: symbol!(frame, "r5_mla_join_query", Join),
            store: symbol!(frame, "r5_mla_store_hnd_position", Store),
            index: symbol!(frame, "r5_mla_index_sparse_pages", Index),
            graph_frame,
            adapter: symbol!(adapter, "r5_flashinfer_sparse_mla", Adapter),
            decode: symbol!(host, "__tvm_ffi_trtllm_paged_attention_decode", SafeCall),
            set_stream: unsafe {
                std::mem::transmute::<Raw, SetStream>(Module::process_symbol(
                    b"TVMFFIEnvSetStream\0",
                )?)
            },
            misses: symbol!(adapter, "r5_fmha_cubin_misses", Misses),
        };
        let prefill = if native_prefill_requested()? {
            Some(PrefillOps {
                adapter: symbol!(adapter, "r5_flashinfer_ragged_prefill", RaggedAdapter),
                entry: symbol!(host, "__tvm_ffi_trtllm_ragged_attention", SafeCall),
                store: symbol!(frame, "r5_mla_store_hnd_prefix", Store),
            })
        } else {
            None
        };
        let bind = symbol!(absorb, "r5_mla_bind_compute_stream", Bind);
        let prepare = symbol!(absorb, "r5_mla_prepare_absorb_weights", Prepare);
        let register = symbol!(adapter, "r5_fmha_register_cubins", Register);
        let callback = host.symbol(b"FlashInferSetCubinCallback\0")?;
        let current = host.symbol(b"FlashInferSetCurrentCubin\0")?;
        let images = images(directory, &cfg)?;
        let sm_count_query = symbol!(frame, "r5_mla_sm_count", SmCount);
        let mut sm_count = 0;
        stage(
            unsafe { sm_count_query(rank, &mut sm_count) },
            "query SM count",
        )?;
        if images.is_empty() || !(1..=256).contains(&sm_count) {
            return Err(error("invalid qualified assets or workspace"));
        }
        let workspace = 384 * 1024 * 1024;
        let counter = HEADS.max(sm_count as usize).next_multiple_of(8) * 4;
        let cache_bytes = (blocks as usize)
            .checked_mul(128 * LAYERS * ROW * 2)
            .ok_or_else(|| error("cache size overflow"))?;
        let device_rope = match std::env::var("HY4F_R5_NATIVE_DEVICE_ROPE").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err(error("HY4F_R5_NATIVE_DEVICE_ROPE must be 0 or 1")),
        };
        let fused = crate::r7_bf16_chain::requested(crate::r7_bf16_chain::FUSED)?;
        if fused && (!crate::r7_bf16_chain::requested(crate::r7_bf16_chain::ROPE)?
            || !crate::r7_bf16_chain::requested(crate::r7_bf16_chain::VALUE)?) {
            return Err(error("fused BF16 frame requires both BF16 chains"));
        }
        let bf16_rope = if crate::r7_bf16_chain::requested(crate::r7_bf16_chain::ROPE)? {
            if !device_rope || graph_frame.is_none() {
                return Err(error("BF16 RoPE requires live native device RoPE"));
            }
            let bound = stream.lock().map_err(error)?;
            Some(crate::r7_bf16_chain::Runtime::open(directory, &cfg, &bound, stream.clone())?)
        } else { None };
        let mut runtime = Self {
            ops,
            prefill,
            device_rope,
            bf16_rope,
            qkv_config_eps,
            stream: stream.clone(),
            actor: thread::current().id(),
            rank,
            stride,
            blocks,
            sm_count: i64::from(sm_count),
            scale,
            layers: Vec::with_capacity(LAYERS),
            cache: alloc(cache_bytes)?,
            q_bf16: alloc(HEADS * QUERY * 2)?,
            absorbed: alloc(HEADS * LATENT * 2)?,
            joined: alloc(HEADS * ROW * 2)?,
            latent_out: alloc(HEADS * LATENT * 2)?,
            value_out: alloc(HEADS * VALUE * 2)?,
            workspace: alloc(workspace)?,
            counter: alloc(counter)?,
            indices: alloc(INDEX_WIDTH * 4)?,
            ascending_indices: graph_frame.map(|_| alloc(128 * 4)).transpose()?,
            length: alloc(4)?,
            flags: alloc(LAYERS * 8)?,
            launched: 0,
            fused_ticket: None,
        };
        if let Some(indices) = runtime.ascending_indices.as_mut() {
            let bytes: Vec<u8> = (0..128u32).flat_map(u32::to_le_bytes).collect();
            indices.write(0, &bytes).map_err(error)?;
        }
        runtime.counter.write(0, &vec![0; counter]).map_err(error)?;
        runtime.flags.write(0, &[0; LAYERS * 8]).map_err(error)?;
        let stream = stream.lock().map_err(error)?;
        let st = stream.as_raw();
        stage(unsafe { bind(rank, st) }, "bind absorbed BMM stream")?;
        let fence = Event::new_disable_timing().map_err(error)?;
        for layer in 0..LAYERS {
            let (fp8, scales) = weight(layer as u16)?;
            if fp8.bytes() != HEADS * (192 + VALUE) * LATENT || scales.bytes() != 224 * 4 * 4 {
                return Err(error(format!(
                    "layer {layer} has an invalid absorbed weight extent"
                )));
            }
            let entry = Layer {
                key: alloc(HEADS * LATENT * 192 * 2)?,
                value: alloc(HEADS * LATENT * VALUE * 2)?,
            };
            let status = unsafe {
                prepare(
                    rank,
                    st,
                    raw(&fp8),
                    raw(&scales),
                    raw(&entry.key),
                    raw(&entry.value),
                )
            };
            // A failed preparation may already have launched work on the layer buffers.
            if crate::forward_device::fence_kernel_writes(&stream, &fence, "native absorbed weights")
                .is_err()
            {
                eprintln!("r5-native-mla: cold weight drain failed");
                std::process::abort();
            }
            runtime.check_absorb(status, "prepare absorbed weights")?;
            runtime.layers.push(entry);
        }
        let cubins: Vec<_> = images
            .iter()
            .map(|(path, sha, data)| {
                Ok(Cubin {
                    path: path.as_ptr(),
                    sha256: sha.as_ptr(),
                    data: data.as_ptr(),
                    bytes: i32::try_from(data.len()).map_err(error)?,
                })
            })
            .collect::<Result<_>>()?;
        if ADMITTED.swap(true, Ordering::AcqRel) {
            return Err(error(
                "the native FlashInfer owner is already installed in this process",
            ));
        }
        stage(
            unsafe { register(callback, current, cubins.as_ptr(), cubins.len()) },
            "register exact cubins",
        )?;
        // FlashInfer retains these callback targets and image pointers for the process.
        std::mem::forget((host, adapter, absorb, frame, cubins, images));
        Ok(runtime)
    }

    fn check_absorb(&self, status: i32, name: &str) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        let diagnostic = unsafe { (self.ops.absorb_error)() };
        if diagnostic.is_null() {
            return stage(status, name);
        }
        Err(error(format!(
            "{name}: {}",
            unsafe { CStr::from_ptr(diagnostic) }.to_string_lossy()
        )))
    }

    pub(super) fn uses_live_decode_frame(&self) -> bool {
        self.ascending_indices.is_some()
    }

    pub(super) fn ascending_index_view(&self, count: u32) -> Result<DeviceBuf> {
        let indices = self.ascending_indices.as_ref()
            .filter(|_| (1..=128).contains(&count))
            .ok_or_else(|| error("immutable native index view is unavailable"))?;
        Ok(DeviceBuf::from_dev_ptr(indices.ptr().cast_mut(), count as usize * 4))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_fused_frame(
        &mut self, stream: &Stream, layer: u16, frame: crate::r7_bf16_chain::Frame<'_>,
        table: &DeviceBuf, packed: &DeviceBuf, payload: &DeviceBuf,
        rope: &DeviceBuf, query: &DeviceBuf,
    ) -> Result<()> {
        if self.actor != thread::current().id() || self.rank != current_device_index()
            || usize::from(layer) != self.launched || self.fused_ticket.is_some()
            || self.ops.graph_frame.is_none() || frame.positions != 128
            || table.bytes() < self.stride as usize * 4 || packed.bytes() != 2624 * 2
            || payload.bytes() != LATENT * 2 || rope.bytes() != 64 * 2
            || query.bytes() != HEADS * QUERY * 2 {
            return Err(error("fused frame has an invalid producer epoch or buffer extent"));
        }
        let logical = self.ascending_indices.as_ref()
            .ok_or_else(|| error("fused frame requires immutable ascending indices"))?;
        let hnd = self.cache.ptr_at(layer as usize * self.blocks as usize * 128 * ROW * 2)
            .cast_mut().cast();
        let invalid = self.flags.ptr_at(layer as usize * 8).cast_mut().cast();
        let args = crate::r7_bf16_chain::FusedFrame {
            pointers: [raw(query), raw(packed), raw(payload), raw(frame.cos), raw(frame.sin),
                raw(frame.live), raw(table), raw(logical), raw(rope), hnd, raw(&self.indices),
                raw(&self.length), invalid],
            stride: self.stride, block_tokens: 128, blocks: self.blocks, capacity: 128,
        };
        self.bf16_rope.as_ref().ok_or_else(|| error("fused RoPE owner missing"))?
            .fused(stream, frame, &args)?;
        self.fused_ticket = Some((layer, [stream.as_raw() as usize, args.pointers[5] as usize,
            raw(table) as usize, raw(logical) as usize, raw(payload) as usize,
            raw(rope) as usize, raw(query) as usize, raw(&self.indices) as usize]));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &mut self,
        stream: &Stream,
        layer: u16,
        pos: Position<'_>,
        payload: &DeviceBuf,
        rope: &DeviceBuf,
        q: &DeviceBuf,
        out: &mut DeviceBuf,
        output_bf16: bool,
    ) -> Result<()> {
        let output_width = if output_bf16 { 2 } else { 4 };
        if self.actor != thread::current().id()
            || self.rank != current_device_index()
            || pos.token >= 128
            || pos.count != pos.token + 1
            || q.bytes() != HEADS * QUERY * if self.bf16_rope.is_some() { 2 } else { 4 }
            || payload.bytes() != LATENT * 2
            || rope.bytes() != (ROW - LATENT) * 2
            || out.bytes() != HEADS * VALUE * output_width
        {
            return Err(error("unexpected owner, position, or row extent"));
        }
        if usize::from(layer) != self.launched {
            return Err(error("layers must run once in increasing order"));
        }
        let bank = self
            .layers
            .get(layer as usize)
            .ok_or_else(|| error("invalid trunk layer"))?;
        let hnd = self
            .cache
            .ptr_at(layer as usize * self.blocks as usize * 128 * ROW * 2)
            .cast_mut()
            .cast();
        let invalid = self.flags.ptr_at(layer as usize * 8).cast_mut();
        let invalid_index = self.flags.ptr_at(layer as usize * 8 + 4).cast_mut();
        let st = stream.as_raw();
        let max_kv_len = if let Some(frame) = self.ops.graph_frame {
            // The admitted plain arena has one request row; all logical indices
            // below the live length are produced in this same stream.
            if pos.request != 0 || pos.live.bytes() != 16 || pos.logical_indices.bytes() < pos.count as usize * 4 {
                return Err(error("dynamic MLA requires the fixed plain request and live index view"));
            }
            if self.bf16_rope.as_ref().is_some_and(|rope| rope.is_fused()) {
                let expected = (layer, [st as usize, raw(pos.live) as usize,
                    raw(pos.table) as usize, raw(pos.logical_indices) as usize,
                    raw(payload) as usize, raw(rope) as usize, raw(q) as usize,
                    raw(&self.indices) as usize]);
                if self.fused_ticket.take() != Some(expected) {
                    return Err(error("fused MLA consumer lacks its same-layer producer ticket"));
                }
            } else {
            stage(
                unsafe {
                    frame(
                        st, raw(pos.live), raw(pos.table), raw(pos.logical_indices),
                        self.stride, 128, self.blocks, 128, raw(payload), raw(rope), hnd,
                        raw(&self.indices), raw(&self.length), invalid,
                    )
                },
                "write live HND KV and map physical indices",
            )?;
            }
            128
        } else {
            stage(
                unsafe {
                    (self.ops.store)(
                        st,
                        raw(payload),
                        raw(rope),
                        raw(pos.table),
                        self.stride,
                        128,
                        self.blocks,
                        pos.request,
                        pos.token,
                        hnd,
                        invalid.cast(),
                    )
                },
                "write HND KV",
            )?;
            stage(
                unsafe {
                    (self.ops.index)(
                        st,
                        raw(pos.logical_indices),
                        raw(pos.table),
                        self.stride,
                        128,
                        self.blocks,
                        pos.request,
                        pos.token + 1,
                        pos.count,
                        INDEX_WIDTH as u32,
                        raw(&self.indices),
                        raw(&self.length),
                        invalid_index.cast(),
                    )
                },
                "map physical indices",
            )?;
            i64::from(pos.token) + 1
        };
        if self.bf16_rope.is_none() {
            elementwise::narrow_f32_bf16_device(stream, q, &mut self.q_bf16, HEADS * QUERY)
                .map_err(error)?;
        }
        let query_input = if self.bf16_rope.is_some() { q } else { &self.q_bf16 };
        self.check_absorb(
            unsafe {
                (self.ops.bmm)(
                    self.rank,
                    st,
                    0,
                    1,
                    raw(query_input),
                    (HEADS * QUERY) as i64,
                    QUERY as i64,
                    raw(&bank.key),
                    raw(&self.absorbed),
                )
            },
            "absorb K",
        )?;
        stage(
            unsafe {
                (self.ops.join)(
                    st,
                    raw(&self.absorbed),
                    raw(query_input),
                    raw(&self.joined),
                    1,
                )
            },
            "join RoPE",
        )?;

        let kv_shape = [i64::from(self.blocks) * 2, 1, PAGE as i64, ROW as i64];
        let workspace_shape = [self.workspace.bytes() as i64];
        let counter_shape = [self.counter.bytes() as i64];
        let output = Tensor::new(
            raw(&self.latent_out),
            self.rank,
            4,
            16,
            &[1, 1, 64, 512],
            &[32768, 32768, 512, 1],
        );
        let query = Tensor::new(
            raw(&self.joined),
            self.rank,
            4,
            16,
            &[1, 64, 576],
            &[36864, 576, 1],
        );
        let kv = Tensor::new(hnd, self.rank, 4, 16, &kv_shape, &[36864, 36864, 576, 1]);
        let workspace = Tensor::new(
            raw(&self.workspace),
            self.rank,
            1,
            8,
            &workspace_shape,
            &[1],
        );
        let counter = Tensor::new(raw(&self.counter), self.rank, 1, 8, &counter_shape, &[1]);
        let indices = Tensor::new(
            raw(&self.indices),
            self.rank,
            0,
            32,
            &[1, 1, INDEX_WIDTH as i64],
            &[2048, 2048, 1],
        );
        let length = Tensor::new(raw(&self.length), self.rank, 0, 32, &[1], &[1]);
        let args = Decode {
            out: &output,
            query: &query,
            kv: &kv,
            workspace: &workspace,
            counter: &counter,
            tables: &indices,
            lengths: &length,
            max_kv_len,
            sm_count: self.sm_count,
            scale: self.scale,
            enable_pdl: 1,
            // The legacy BF16 research decode takes no sinks; forward_device refuses to prepare it
            // for a Hy4f configuration (attention_sinks::refuse_sinkless_path).
            sinks: std::ptr::null(),
        };
        stage(
            unsafe { (self.ops.adapter)(self.ops.decode, self.ops.set_stream, st, &args) },
            "FlashInfer sparse MLA",
        )?;
        self.check_absorb(
            unsafe {
                (self.ops.bmm)(
                    self.rank,
                    st,
                    1,
                    1,
                    raw(&self.latent_out),
                    (HEADS * LATENT) as i64,
                    LATENT as i64,
                    raw(&bank.value),
                    if output_bf16 { raw(out) } else { raw(&self.value_out) },
                )
            },
            "restore V",
        )?;
        if !output_bf16 {
            crate::forward_device::r5_widen_on_decode_stream(stream, &self.value_out, out, HEADS * VALUE)
                .map_err(error)?;
        }
        self.launched += 1;
        Ok(())
    }

    pub(super) fn finish_decode_submission(&mut self) -> Result<()> {
        if self.launched != LAYERS {
            return Err(error(format!(
                "expected 78 native layers, ran {}",
                self.launched
            )));
        }
        self.launched = 0;
        Ok(())
    }

    pub(super) fn check_after_drain(&mut self) -> Result<()> {
        self.finish_decode_submission()?;
        self.check_decode_flags()
    }

    pub(super) fn check_decode_flags(&self) -> Result<()> {
        let mut flags = [0u8; LAYERS * 8];
        self.flags.read(0, &mut flags).map_err(error)?;
        self.check_decode_snapshot(&flags)
    }

    pub(crate) fn decode_flags(&self) -> &DeviceBuf {
        &self.flags
    }

    pub(crate) fn check_decode_snapshot(&self, flags: &[u8]) -> Result<()> {
        if flags.len() != LAYERS * 8 {
            return Err(error("incorrect decode flag snapshot size"));
        }
        if let Some(layer) = flags
            .chunks_exact(8)
            .position(|slot| slot.iter().any(|&flag| flag != 0))
        {
            return Err(error(format!(
                "unmapped KV or sparse index at layer {layer}"
            )));
        }
        if unsafe { (self.ops.misses)() } != 0 {
            return Err(error("FlashInfer requested an unregistered cubin"));
        }
        Ok(())
    }
}

#[repr(C)]
struct Ragged {
    out: *const Tensor,
    query: *const Tensor,
    key: *const Tensor,
    value: *const Tensor,
    workspace: *const Tensor,
    lengths: *const Tensor,
    cumulative_query: *const Tensor,
    cumulative_kv: *const Tensor,
    max_query_len: i64,
    max_kv_len: i64,
    sm_count: i64,
    scale: f64,
}

type RaggedAdapter = unsafe extern "C" fn(SafeCall, SetStream, Raw, *const Ragged) -> i32;

#[derive(Clone, Copy)]
struct PrefillOps {
    adapter: RaggedAdapter,
    entry: SafeCall,
    store: Store,
}

pub(super) struct Prefill {
    rows: usize,
    query: DeviceBuf,
    key: DeviceBuf,
    value: DeviceBuf,
    out: DeviceBuf,
    length: DeviceBuf,
    cumulative: DeviceBuf,
}

impl Runtime {
    pub(super) fn new_prefill(&self, rows: usize) -> Result<Prefill> {
        if self.prefill.is_none() || !matches!(rows, 3 | 32 | 64) {
            return Err(error("unqualified native ragged prefill"));
        }
        let bytes = rows * HEADS * QUERY * 2;
        let mut length = alloc(4)?;
        let mut cumulative = alloc(8)?;
        length
            .write(0, &(rows as i32).to_le_bytes())
            .map_err(error)?;
        cumulative.write(0, &[0; 4]).map_err(error)?;
        cumulative
            .write(4, &(rows as i32).to_le_bytes())
            .map_err(error)?;
        Ok(Prefill {
            rows,
            query: alloc(bytes)?,
            key: alloc(bytes)?,
            value: alloc(bytes)?,
            out: alloc(bytes)?,
            length,
            cumulative,
        })
    }

    pub(super) fn store_prefill(
        &self,
        stream: &Stream,
        layer: u16,
        table: &DeviceBuf,
        request: u32,
        payload: &DeviceBuf,
        rope: &DeviceBuf,
    ) -> Result<()> {
        let ops = self
            .prefill
            .ok_or_else(|| error("ragged writer was not cold-prepared"))?;
        let rows = payload.bytes() / (LATENT * 2);
        if self.actor != thread::current().id()
            || self.rank != current_device_index()
            || usize::from(layer) >= LAYERS
            || !matches!(rows, 3 | 32 | 64)
            || payload.bytes() != rows * LATENT * 2
            || rope.bytes() != rows * (ROW - LATENT) * 2
        {
            return Err(error("unexpected owner or prefix write geometry"));
        }
        let cache = self
            .cache
            .ptr_at(usize::from(layer) * self.blocks as usize * 128 * ROW * 2);
        let invalid = self.flags.ptr_at(usize::from(layer) * 8);
        let rc = unsafe {
            (ops.store)(
                stream.as_raw(),
                raw(payload),
                raw(rope),
                raw(table),
                self.stride,
                128,
                self.blocks,
                request,
                rows as u32,
                cache.cast_mut().cast(),
                invalid.cast_mut().cast(),
            )
        };
        stage(rc, "write ragged HND prefix")
    }

    pub(super) fn prefill_attention(
        &self,
        stream: &Stream,
        work: &mut Prefill,
        inputs: [&DeviceBuf; 3],
        output: &mut DeviceBuf,
    ) -> Result<()> {
        let ops = self
            .prefill
            .ok_or_else(|| error("ragged attention was not cold-prepared"))?;
        let elems = work.rows * HEADS * QUERY;
        if self.actor != thread::current().id()
            || self.rank != current_device_index()
            || inputs.iter().any(|buffer| buffer.bytes() != elems * 4)
            || output.bytes() != elems * 4
        {
            return Err(error("unexpected owner or ragged QKV geometry"));
        }
        for (src, dst) in inputs
            .into_iter()
            .zip([&mut work.query, &mut work.key, &mut work.value])
        {
            elementwise::narrow_f32_bf16_device(stream, src, dst, elems).map_err(error)?;
        }
        let shape = [work.rows as i64, HEADS as i64, QUERY as i64];
        let stride = [(HEADS * QUERY) as i64, QUERY as i64, 1];
        let [out, query, key, value] = [&work.out, &work.query, &work.key, &work.value]
            .map(|buf| Tensor::new(raw(buf), self.rank, 4, 16, &shape, &stride));
        let workspace_shape = [self.workspace.bytes() as i64];
        let workspace = Tensor::new(
            raw(&self.workspace),
            self.rank,
            1,
            8,
            &workspace_shape,
            &[1],
        );
        let lengths = Tensor::new(raw(&work.length), self.rank, 0, 32, &[1], &[1]);
        let cumulative = Tensor::new(raw(&work.cumulative), self.rank, 0, 32, &[2], &[1]);
        let args = Ragged {
            out: &out,
            query: &query,
            key: &key,
            value: &value,
            workspace: &workspace,
            lengths: &lengths,
            cumulative_query: &cumulative,
            cumulative_kv: &cumulative,
            max_query_len: work.rows as i64,
            max_kv_len: work.rows as i64,
            sm_count: self.sm_count,
            scale: self.scale,
        };
        stage(
            unsafe { (ops.adapter)(ops.entry, self.ops.set_stream, stream.as_raw(), &args) },
            "FlashInfer causal ragged prefill",
        )?;
        r4_group_rows::widen(stream, &work.out, output, elems).map_err(error)
    }

    pub(super) fn check_prefill_after_drain(&self) -> Result<()> {
        let mut flags = [0; LAYERS * 8];
        self.flags.read(0, &mut flags).map_err(error)?;
        if let Some(layer) = flags
            .chunks_exact(8)
            .position(|slot| slot[..4].iter().any(|&flag| flag != 0))
        {
            return Err(error(format!("unmapped ragged KV at layer {layer}")));
        }
        if unsafe { (self.ops.misses)() } != 0 {
            return Err(error("FlashInfer requested an unregistered ragged cubin"));
        }
        Ok(())
    }
}

pub(crate) fn native_prefill_requested() -> Result<bool> {
    match std::env::var("HY4F_R5_NATIVE_PREFILL").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(error("HY4F_R5_NATIVE_PREFILL must be 0 or 1")),
    }
}

// Opt-in packed consumer over one external main cache; shares the registry once.
pub(crate) mod packed;

#[allow(dead_code)]
pub(crate) mod projection;
