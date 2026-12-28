//! Real resident NN layers for the independent, bounded capacity bring-up path.
//! Attention storage and request ownership remain in their single serving owners.
use super::{
    EagerForwardDevice, HostBytes, r5_native_head, r5_native_qkv_norm, r5_native_router,
    r5_widen_on_decode_stream, sync_kernel_writes,
};
use crate::r4_qualified_library::{Identity, Module};
use crate::r5_native_dense::{Input, Role, Runtime as Dense};
use crate::r5_native_moe::{Active, COOKIE_BYTES, Output, Runtime as Moe};
use crate::{Error, Result};
use glm53f_kernels::glm53f::elementwise;
use glm53f_kernels::host::{DeviceBuf, Stream, current_device_index, d2d_2d_async, d2d_async, h2d_async};
use std::ffi::c_void;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

#[path = "capacity_cold_memory.rs"]
mod cold_memory;
#[path = "capacity_flash.rs"]
mod flash;
#[cfg(test)]
pub(crate) use flash::available_disk_bytes;
pub(crate) use flash::{
    enforce_kda_disk_cap, touch_kda_file, write_kda_disk_bounded, CompletedKdaDownload, CopyDrain,
    KdaDiskPolicy,
};
#[path = "capacity_moe_observation.rs"]
mod observation;
#[path = "capacity_retained_weights.rs"]
mod retained_weights;

const MAX_ROWS: usize = crate::serving_batch::MAX_STEP_ROWS;
const HEAD_ROWS: usize = 32 * (1 + crate::serving_batch::MAX_MTP_DRAFTS);
/// Logits rows of one BF16 -> F32 widening launch.
const WIDEN_LOGIT_ROWS: usize = 4096 * HIDDEN / VOCAB;
const _: () = assert!(WIDEN_LOGIT_ROWS >= 64);
/// Trunk layer count (45: 34 KDA + 11 NoPE DSA).
pub(super) const TRUNK_LAYERS: u16 = crate::flash_contract::LAYERS as u16;
/// The MTP layer (Layer 45): runs after the trunk's LM head, over the same plan rows.
pub(super) const MTP_LAYER: u16 = crate::flash_contract::MTP_LAYER as u16;
const HIDDEN: usize = crate::flash_contract::HIDDEN;
const VOCAB: usize = crate::flash_contract::VOCAB;
const Q_LORA: usize = crate::flash_contract::Q_LORA_RANK;
const KV_LORA: usize = crate::flash_contract::KV_LORA_RANK;
const PACKED: usize = Q_LORA + KV_LORA;
#[cfg(target_endian = "little")]
#[inline]
fn u32_le_bytes(values: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}
#[cfg(target_endian = "little")]
#[inline]
fn i32_le_bytes(values: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}
type Raw = *mut c_void;
fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-nn: {value}"))
}
fn alloc(bytes: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(bytes).map_err(error)
}
fn view(buffer: &DeviceBuf, bytes: usize) -> DeviceBuf {
    assert!(bytes <= buffer.bytes());
    DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), bytes)
}
fn raw(buffer: &DeviceBuf) -> Raw {
    buffer.ptr().cast_mut().cast()
}

/// Exact manifest identity is admitted before any NN module is loaded.
#[derive(Clone)]
pub struct Bundle {
    pub directory: PathBuf,
    pub manifest_sha256: String,
}
impl Bundle {
    pub fn verify(&self) -> Result<serde_json::Value> {
        let metadata = std::fs::symlink_metadata(&self.directory).map_err(error)?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(error("bundle must be an actual directory"));
        }
        let path = self.directory.join("manifest.json");
        let bytes = std::fs::read(&path).map_err(error)?;
        if crate::mtp_head::sha256_hex(&bytes) != self.manifest_sha256 {
            return Err(error("bundle manifest SHA changed"));
        }
        let manifest: serde_json::Value = serde_json::from_slice(&bytes).map_err(error)?;
        for field in ["modules", "runtime_modules", "kernels"] {
            if let Some(entries) = manifest[field].as_object() {
                for (name, row) in entries {
                    self.file(name, row)?;
                }
            }
        }
        if let Some(entries) = manifest["topk_objects"].as_array() {
            for row in entries {
                let name = row["path"]
                    .as_str()
                    .ok_or_else(|| error("missing top-k image name"))?;
                self.file(name, row)?;
            }
        }
        Ok(manifest)
    }
    fn file(&self, name: &str, row: &serde_json::Value) -> Result<()> {
        if Path::new(name).file_name().and_then(|x| x.to_str()) != Some(name) {
            return Err(error("bundle member must be a basename"));
        }
        // The norm group's release asset leaves the CuTe DSL runtime to its wheel; the norm
        // runtime loads it from the same place.
        let path = if name == r5_native_qkv_norm::CUTE_RUNTIME {
            r5_native_qkv_norm::cute_runtime_directory(&self.directory).join(name)
        } else {
            self.directory.join(name)
        };
        let metadata = std::fs::symlink_metadata(&path).map_err(error)?;
        if !metadata.is_file() || row["bytes"].as_u64() != Some(metadata.len()) {
            return Err(error("bundle member type or extent changed"));
        }
        let actual = crate::mtp_head::sha256_hex(&std::fs::read(path).map_err(error)?);
        if row["sha256"].as_str() != Some(&actual) {
            return Err(error("bundle member SHA changed"));
        }
        Ok(())
    }
}

pub struct Bundles {
    pub dense: Bundle,
    pub norm: Bundle,
    pub head: Bundle,
    pub router: Bundle,
    pub moe: Bundle,
    pub prefill: Bundle,
}
struct IndexWeight {
    merged: DeviceBuf,
    gamma: DeviceBuf,
    beta: DeviceBuf,
}
type Open = unsafe extern "C" fn(i32, Raw, Raw, usize, *mut Raw) -> i32;
type Close = unsafe extern "C" fn(Raw) -> i32;
type Project = unsafe extern "C" fn(Raw, Raw, Raw, Raw, i32) -> i32;
struct IndexLinear {
    _module: Module,
    _workspace: DeviceBuf,
    handle: Raw,
    project: Project,
    close: Close,
    weights: Vec<Option<IndexWeight>>,
    pointer: usize,
    max_rows: usize,
}
impl IndexLinear {
    fn open(
        bundle: &Bundle,
        stream: &Stream,
        f: &EagerForwardDevice,
        full_layers: &[u16],
        max_rows: usize,
        mtp: bool,
    ) -> Result<Self> {
        if !(1..=MAX_ROWS).contains(&max_rows) {
            return Err(error("invalid indexer projection row budget"));
        }
        let manifest = bundle.verify()?;
        let row = &manifest["modules"]["libhead.so"];
        let module = Module::open(
            &bundle.directory,
            Identity {
                file: "libhead.so",
                bytes: row["bytes"]
                    .as_u64()
                    .ok_or_else(|| error("missing head size"))? as usize,
                fnv1a64: row["fnv1a64"]
                    .as_u64()
                    .ok_or_else(|| error("missing head identity"))?,
            },
        )?;
        if max_rows > 64 {
            let capacity = unsafe {
                std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(
                    module.symbol(b"r5_cublas_capacity_rows\0")?,
                )
            };
            if unsafe { capacity() } < max_rows as i32 {
                return Err(error("indexer C ABI row capacity is too small"));
            }
        }
        let open =
            unsafe { std::mem::transmute::<Raw, Open>(module.symbol(b"r5_cublas_head_open\0")?) };
        let close =
            unsafe { std::mem::transmute::<Raw, Close>(module.symbol(b"r5_cublas_head_close\0")?) };
        let project =
            unsafe { std::mem::transmute::<Raw, Project>(module.symbol(b"r5_cublas_dsa_k_mm\0")?) };
        let workspace = alloc(32 << 20)?;
        let mut handle = std::ptr::null_mut();
        let status = unsafe {
            open(
                current_device_index(),
                stream.as_raw(),
                raw(&workspace),
                workspace.bytes(),
                &mut handle,
            )
        };
        if status != 0 || handle.is_null() {
            return Err(error("indexer cuBLAS open failed"));
        }
        let mut value = Self {
            _module: module,
            _workspace: workspace,
            handle,
            project,
            close,
            weights: Vec::with_capacity(usize::from(MTP_LAYER) + 1),
            pointer: stream.as_raw() as usize,
            max_rows,
        };
        for layer in 0..if mtp { MTP_LAYER + 1 } else { MTP_LAYER } {
            if !full_layers.contains(&layer) && layer != MTP_LAYER {
                value.weights.push(None);
                continue;
            }
            let wk = f.resident_view(layer, "self_attn.indexer.wk.weight")?;
            let gate = f.resident_view(layer, "self_attn.indexer.weights_proj.weight")?;
            if wk.bytes() != 128 * HIDDEN * 2 || gate.bytes() != 32 * HIDDEN * 2 {
                return Err(error("indexer wk or gate checkpoint extent changed"));
            }
            let merged = alloc(160 * HIDDEN * 2)?;
            let gamma = f.resident_bf16_f32(layer, "self_attn.indexer.k_norm.weight", 128)?;
            let beta = f.resident_bf16_f32(layer, "self_attn.indexer.k_norm.bias", 128)?;
            let prepared = (|| {
                unsafe {
                    d2d_async(stream, merged.ptr().cast_mut().cast(), raw(&wk), wk.bytes())
                }
                .map_err(error)?;
                unsafe {
                    d2d_async(
                        stream,
                        merged.ptr_at(wk.bytes()).cast_mut().cast(),
                        raw(&gate),
                        gate.bytes(),
                    )
                }
                .map_err(error)
            })();
            // Keep every temporary allocation alive through failure as well as success.
            if sync_kernel_writes(stream, "capacity actual indexer weight preparation").is_err() {
                eprintln!("capacity-nn: unknown cold preparation; abort with all owners live");
                std::process::abort();
            }
            prepared?;
            value.weights.push(Some(IndexWeight {
                merged,
                gamma,
                beta,
            }));
        }
        Ok(value)
    }
    fn run(
        &self,
        stream: &Stream,
        layer: u16,
        rows: usize,
        input: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<Option<(&DeviceBuf, &DeviceBuf)>> {
        let Some(weight) = self
            .weights
            .get(layer as usize)
            .ok_or_else(|| error("indexer layer is outside model"))?
            .as_ref()
        else {
            return Ok(None);
        };
        if self.pointer != stream.as_raw() as usize
            || !(1..=self.max_rows).contains(&rows)
            || input.bytes() != rows * HIDDEN * 2
            || output.bytes() != rows * 160 * 2
        {
            return Err(error("indexer input, row count or actual stream changed"));
        }
        let status = unsafe {
            (self.project)(
                self.handle,
                raw(&weight.merged),
                raw(input),
                raw(output),
                rows as i32,
            )
        };
        if status != 0 {
            return Err(error(format!("indexer projection returned {status}")));
        }
        Ok(Some((&weight.gamma, &weight.beta)))
    }
}
impl Drop for IndexLinear {
    fn drop(&mut self) {
        let stream = Stream::from_raw(self.pointer as Raw);
        if sync_kernel_writes(&stream, "capacity indexer projection final reader").is_err()
            || unsafe { (self.close)(self.handle) } != 0
        {
            eprintln!("capacity-nn: indexer completion unknown; abort with all owners live");
            std::process::abort();
        }
    }
}

type EhOpen = unsafe extern "C" fn(i32, Raw, Raw, usize, *mut Raw) -> i32;
type EhProj = unsafe extern "C" fn(Raw, Raw, Raw, Raw, i32) -> i32;
type HeadMm = unsafe extern "C" fn(Raw, Raw, Raw, Raw, i32) -> i32;
/// The MTP layer's input and output stages: `eh_proj` over
/// `cat(enorm(embed(next ids)), hnorm(target final hidden))` into the residual stream,
/// and the draft logits of the output rows.
struct Mtp {
    _module: Module,
    _workspace: DeviceBuf,
    handle: Raw,
    eh_proj: EhProj,
    /// The LM head over up to 64 rows in one cuBLAS call.
    head_mm: HeadMm,
    head_input: DeviceBuf,
    head_output: DeviceBuf,
    close: Close,
    pointer: usize,
    /// One normalized half at a time, `[rows, HIDDEN]` BF16.
    normed: DeviceBuf,
    /// `[rows, 2 * HIDDEN]` BF16, embedding half first.
    concat: DeviceBuf,
    ids: DeviceBuf,
    dest: DeviceBuf,
    stage: DeviceBuf,
    logits: DeviceBuf,
    /// Post-`shared_head.norm` hidden of each draft row, the second draft's input,
    /// and the row indices that gather into and out of it.
    hidden_out: DeviceBuf,
    hidden_in: DeviceBuf,
    out_index: DeviceBuf,
    in_index: DeviceBuf,
    max_rows: usize,
    max_outputs: usize,
}
impl Mtp {
    fn open(
        leaf: &crate::serving_dsa::Library,
        stream: &Stream,
        max_rows: usize,
        max_outputs: usize,
    ) -> Result<Self> {
        let module = Module::open(
            &leaf.directory,
            Identity {
                file: "libmtp.so",
                bytes: leaf.bytes,
                fnv1a64: leaf.fnv1a64,
            },
        )?;
        let capacity = unsafe {
            std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(
                module.symbol(b"glm53f_mtp_capacity_rows\0")?,
            )
        };
        if unsafe { capacity() } < max_rows as i32 {
            return Err(error("MTP projection row capacity is too small"));
        }
        // The batched head takes 96 rows unless the leaf says otherwise (newer leaves: 128 rows for
        // three drafts).
        let head_rows = match module.symbol(b"glm53f_mtp_head_rows\0") {
            Ok(raw) => unsafe { std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(raw)() },
            Err(_) => 96,
        };
        if head_rows < max_outputs as i32 {
            return Err(error("MTP leaf head row capacity is too small for the draft count"));
        }
        let open = unsafe { std::mem::transmute::<Raw, EhOpen>(module.symbol(b"glm53f_mtp_open\0")?) };
        let eh_proj =
            unsafe { std::mem::transmute::<Raw, EhProj>(module.symbol(b"glm53f_mtp_eh_proj\0")?) };
        let close =
            unsafe { std::mem::transmute::<Raw, Close>(module.symbol(b"glm53f_mtp_close\0")?) };
        let head_mm =
            unsafe { std::mem::transmute::<Raw, HeadMm>(module.symbol(b"glm53f_mtp_head_mm\0")?) };
        let workspace = alloc(32 << 20)?;
        let mut handle = std::ptr::null_mut();
        let status = unsafe {
            open(
                current_device_index(),
                stream.as_raw(),
                raw(&workspace),
                workspace.bytes(),
                &mut handle,
            )
        };
        if status != 0 || handle.is_null() {
            return Err(error(format!("MTP cuBLAS open returned {status}")));
        }
        Ok(Self {
            _module: module,
            _workspace: workspace,
            handle,
            eh_proj,
            head_mm,
            head_input: alloc(max_outputs * HIDDEN * 2)?,
            head_output: alloc(max_outputs * VOCAB * 2)?,
            close,
            pointer: stream.as_raw() as usize,
            normed: alloc(max_rows * HIDDEN * 2)?,
            concat: alloc(max_rows * 2 * HIDDEN * 2)?,
            ids: alloc(max_rows * 4)?,
            dest: alloc(max_outputs * 4)?,
            // Regions: ids, dest, out_index, in_index.
            stage: DeviceBuf::alloc_pinned((max_rows + 3 * max_outputs) * 4).map_err(error)?,
            logits: alloc(max_outputs * VOCAB * 4)?,
            hidden_out: alloc(max_outputs * HIDDEN * 2)?,
            hidden_in: alloc(max_outputs * HIDDEN * 2)?,
            out_index: alloc(max_outputs * 4)?,
            in_index: alloc(max_outputs * 4)?,
            max_rows,
            max_outputs,
        })
    }
    fn project(&self, stream: &Stream, weight: &DeviceBuf, rows: usize, output: &DeviceBuf) -> Result<()> {
        if self.pointer != stream.as_raw() as usize
            || !(1..=self.max_rows).contains(&rows)
            || weight.bytes() != HIDDEN * 2 * HIDDEN * 2
            || output.bytes() != rows * HIDDEN * 2
        {
            return Err(error("MTP projection weight, rows or stream changed"));
        }
        let status = unsafe {
            (self.eh_proj)(self.handle, raw(weight), raw(&self.concat), raw(output), rows as i32)
        };
        if status != 0 {
            return Err(error(format!("MTP eh_proj returned {status}")));
        }
        Ok(())
    }
}
impl Mtp {
    /// LM head logits of `rows` F32 hidden rows in one GEMM: the same BF16 narrowing,
    /// cuBLAS GEMM shape and BF16 -> F32 widening as `r5_native_head::run_rows`, except
    /// that it is not split into calls of 8 rows.
    fn head(
        &self,
        stream: &Stream,
        weight: &DeviceBuf,
        inputs: &DeviceBuf,
        logits: &mut DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        if self.pointer != stream.as_raw() as usize
            || !(1..=self.max_outputs.min(HEAD_ROWS)).contains(&rows)
            || weight.bytes() != VOCAB * HIDDEN * 2
            || inputs.bytes() != rows * HIDDEN * 4
            || logits.bytes() != rows * VOCAB * 4
        {
            return Err(error("batched head stream or geometry refused"));
        }
        let mut operand = view(&self.head_input, rows * HIDDEN * 2);
        elementwise::narrow_f32_bf16_device(stream, inputs, &mut operand, rows * HIDDEN)
            .map_err(error)?;
        let status = unsafe {
            (self.head_mm)(self.handle, raw(weight), raw(&operand), raw(&self.head_output), rows as i32)
        };
        if status != 0 {
            return Err(error(format!("batched head returned {status}")));
        }
        // One launch widens at most `WIDEN_LOGIT_ROWS` rows of logits (the kernel's value
        // bound); more rows (up to 256 with seven drafts) take one launch per part.
        for start in (0..rows).step_by(WIDEN_LOGIT_ROWS) {
            let count = WIDEN_LOGIT_ROWS.min(rows - start);
            let input = DeviceBuf::from_dev_ptr(
                self.head_output.ptr_at(start * VOCAB * 2).cast_mut(),
                count * VOCAB * 2,
            );
            let mut output =
                DeviceBuf::from_dev_ptr(logits.ptr_at(start * VOCAB * 4).cast_mut(), count * VOCAB * 4);
            r5_widen_on_decode_stream(stream, &input, &mut output, count * VOCAB).map_err(error)?;
        }
        Ok(())
    }
}
impl Drop for Mtp {
    fn drop(&mut self) {
        let stream = Stream::from_raw(self.pointer as Raw);
        if sync_kernel_writes(&stream, "capacity MTP projection final reader").is_err()
            || unsafe { (self.close)(self.handle) } != 0
        {
            eprintln!("capacity-nn: MTP projection completion unknown; abort with all owners live");
            std::process::abort();
        }
    }
}

struct Scratch {
    embedding: DeviceBuf,
    embedding_f32: DeviceBuf,
    packed: DeviceBuf,
    qa: DeviceBuf,
    latent: DeviceBuf,
    query: DeviceBuf,
    kv: DeviceBuf,
    index_query: DeviceBuf,
    index_key: DeviceBuf,
    shared: DeviceBuf,
    routed: DeviceBuf,
    weights: DeviceBuf,
    ids: DeviceBuf,
    head_input: DeviceBuf,
    logits: DeviceBuf,
    /// Step token ids at a fixed device address and their pinned staging.
    token_ids: DeviceBuf,
    token_stage: DeviceBuf,
}
impl Scratch {
    fn open(max_rows: usize, max_outputs: usize) -> Result<Self> {
        Ok(Self {
            embedding: alloc(max_rows * HIDDEN * 2)?,
            embedding_f32: alloc(max_rows * HIDDEN * 4)?,
            packed: alloc(max_rows * PACKED * 2)?,
            qa: alloc(max_rows * Q_LORA * 2)?,
            latent: alloc(max_rows * KV_LORA * 2)?,
            query: alloc(max_rows * 64 * 256 * 2)?,
            kv: alloc(max_rows * KV_LORA * 2)?,
            index_query: alloc(max_rows * 32 * 128 * 2)?,
            index_key: alloc(max_rows * 160 * 2)?,
            shared: alloc(max_rows * HIDDEN * 4)?,
            routed: alloc(max_rows * HIDDEN * 4)?,
            weights: alloc(max_rows * 8 * 4)?,
            ids: alloc(max_rows * 8 * 4)?,
            head_input: alloc(max_outputs * HIDDEN * 4)?,
            logits: alloc(max_outputs * VOCAB * 4)?,
            token_ids: alloc(max_rows * 4)?,
            token_stage: DeviceBuf::alloc_pinned(max_rows * 4).map_err(error)?,
        })
    }
}
pub(super) struct IndexProjection<'a> {
    pub query: DeviceBuf,
    pub k_norm: DeviceBuf,
    pub weights_f32: DeviceBuf,
    pub compress_gate: DeviceBuf,
    pub compress_ape: &'a DeviceBuf,
}
/// Non-owning views cannot escape the actual native NN owner's borrow.
pub(super) struct Projections<'a> {
    pub query: DeviceBuf,
    pub kv: DeviceBuf,
    pub latent: DeviceBuf,
    pub index: Option<IndexProjection<'a>>,
    _owner: PhantomData<&'a Layers>,
}

/// The NN owner's per-step host state without its epoch (verify graphs): what a captured verify
/// step leaves, which every replay of that step must leave as well.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HostState {
    rows: usize,
    next_layer: u16,
    awaiting_attention: bool,
    head_done: bool,
    mtp_ready: bool,
    active: bool,
}
/// Resident NN dependencies precede the actual checkpoint owner in drop order.
pub(super) struct Layers {
    mtp: Option<Mtp>,
    moe: Moe,
    norm: r5_native_qkv_norm::Runtime,
    dense: Dense,
    index: IndexLinear,
    head: r5_native_head::Runtime,
    router: r5_native_router::Runtime,
    scratch: Scratch,
    mhc: flash::MhcRuntime,
    kda: flash::KdaRuntime,
    kpool_proj: flash::KpoolProjRuntime,
    vision: Option<crate::vision_runtime::VisionRuntime>,
    weights: retained_weights::Weights,
    owner: Arc<Mutex<Stream>>,
    pointer: usize,
    actor: ThreadId,
    rank: i32,
    epoch: u64,
    active: bool,
    poisoned: bool,
    rows: usize,
    max_rows: usize,
    next_layer: u16,
    awaiting_attention: bool,
    /// 78, or 79 with the MTP layer.
    layer_end: u16,
    /// The trunk's LM head ran this step (only then may the MTP layer begin).
    head_done: bool,
    /// `mtp_begin` wrote the MTP layer's residual stream this step.
    mtp_ready: bool,
    /// Deferred FFN `mhc.post` of the previous trunk layer (`0..TRUNK_LAYERS-1`) so it fuses
    /// directly with the next layer's attention `mhc.pre_rmsnorm` (`contribution_bf16` holds `mlp_out`).
    pending_ffn_post: bool,
    /// True when any local row has `causal_len > INDEX_TOPK (2048)` so DSA Indexer `wq_b` is needed.
    long_kpool: bool,
    observe_moe_boundary: bool,
    /// Verify passes fork the shared MLP onto the dense owner's shared stream.
    verify_shared_overlap: bool,
    /// Debug only (`GLM53F_DEBUG_MOE_LAYER_EVENTS`): the timing bracket of one layer's MLP half.
    layer_events: Option<crate::debug_moe_layer_events::LayerEvents>,
    /// Debug only (`GLM53F_DEBUG_MOE_EXTEND_EVENTS`): the timing brackets of every routed trunk
    /// layer's MLP half in extend passes.
    extend_events: Option<crate::debug_moe_layer_events::ExtendEvents>,
    /// Debug only (`GLM53F_DEBUG_STEP_BREAKDOWN=1`, rank 0): per-component step breakdown.
    step_breakdown: Option<crate::debug_moe_layer_events::StepBreakdown>,
    cold_retirement: (u64, u64),
    compact_retirement: (u64, u64, u64, u64),
}
impl Layers {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn open(
        mut f: EagerForwardDevice,
        source: &dyn HostBytes,
        bundles: &Bundles,
        owner: Arc<Mutex<Stream>>,
        rank: u8,
        cookie: &[u8; COOKIE_BYTES],
        full_layers: &[u16],
        max_rows: usize,
        max_outputs: usize,
        expanded_kda_pool: bool,
        mtp_leaf: Option<&crate::serving_dsa::Library>,
    ) -> Result<Self> {
        if !(1..=MAX_ROWS).contains(&max_rows)
            || !(1..=max_rows).contains(&max_outputs)
            || max_outputs > r5_native_head::MAX_ROWS
        {
            return Err(error("invalid complete NN row budget"));
        }
        let mtp = mtp_leaf.is_some();
        if mtp && max_rows <= 64 {
            return Err(error("the MTP layer requires the normal-capacity MoE owner"));
        }
        let layer_end = if mtp { MTP_LAYER + 1 } else { MTP_LAYER };
        if glm53f_kernels::is_stub_build() {
            return Err(error("a CUDA build is required"));
        }
        for bundle in [
            &bundles.dense,
            &bundles.norm,
            &bundles.head,
            &bundles.router,
            &bundles.moe,
            &bundles.prefill,
        ] {
            bundle.verify()?;
        }
        if f.cfg.layers != TRUNK_LAYERS
            || f.cfg.mtp_head
            || !f.cfg.compute.is_device()
            || f.cfg.eps <= 0.0
            || f.cfg.top_k != 8
            || !f.cfg.norm_topk_prob
            || f.cfg.routed_scaling != 2.5
            || f.kv.is_some()
            || f.r5_native_mla.is_some()
            || f.r5_native_moe.is_some()
            || f.r5_native_dense.is_some()
            || f.r5_native_qkv_norm.is_some()
            || f.forward_id != 0
            || f.ledger.resident_bytes == 0
            || current_device_index() != i32::from(rank)
        {
            return Err(error(
                "capacity NN requires a cold, complete resident trunk with no legacy KV owner",
            ));
        }
        if std::env::var_os("GLM53F_R5_NATIVE_PREFILL_MOE_DIR").as_deref()
            != Some(bundles.prefill.directory.as_os_str())
            || !crate::r5_native_moe::bf16_input_requested()?
        {
            return Err(error(
                "explicit normal-transport prefill bundle and BF16 MoE input are required",
            ));
        }
        if full_layers != crate::flash_contract::FULL_LAYERS {
            return Err(error(
                "capacity DSA schedule must match GLM-5.3-Flash 11-layer FULL_LAYERS",
            ));
        }
        super::capacity_worker::startup_mark("nn_checked");
        let eps = f.cfg.eps;
        let observe_moe_boundary = observation::requested()?;
        let mla_bf16 = std::env::var("GLM53F_MLA_BF16").as_deref() != Ok("0");
        let dense_bf16 =
            !observe_moe_boundary && std::env::var("GLM53F_DENSE_BF16").as_deref() != Ok("0");
        let mega_mxfp8 = !observe_moe_boundary && crate::r5_native_moe::mega_mxfp8_requested()?;
        if rank == 0 {
            eprintln!(
                "GLM53F_P2_PRECISION rank=0 mla_bf16={} dense_bf16={} mega_mxfp8_1x32={}",
                usize::from(mla_bf16),
                usize::from(dense_bf16),
                usize::from(mega_mxfp8),
            );
        }
        let mut dense = Dense::open_capacity(&bundles.dense.directory, owner.clone(), max_rows)?;
        dense.configure_bf16_mlp(&bundles.prefill.directory)?;
        {
            let stream = owner.lock().map_err(error)?;
            for layer in 0..layer_end {
                let prefix = if layer < 3 {
                    "mlp"
                } else {
                    "mlp.shared_experts"
                };
                let gate = format!("{prefix}.gate_proj.weight");
                let up = format!("{prefix}.up_proj.weight");
                let down = format!("{prefix}.down_proj.weight");
                let mut roles: Vec<(Role, Vec<&str>)> = vec![
                    (Role::GateUp, vec![gate.as_str(), up.as_str()]),
                    (Role::Down, vec![down.as_str()]),
                ];
                if crate::flash_contract::is_dsa_layer(usize::from(layer)) {
                    roles.push((
                        Role::QkvA,
                        vec![
                            "self_attn.q_a_proj.weight",
                            "self_attn.kv_a_proj_with_mqa.weight",
                        ],
                    ));
                    roles.push((Role::QueryB, vec!["self_attn.q_b_proj.weight"]));
                    roles.push((Role::AttentionOut, vec!["self_attn.o_proj.weight"]));
                }
                for (role, names) in roles {
                    let inputs = names
                        .iter()
                        .map(|name| {
                            let slot = f.resident_slot(layer, name)?;
                            let shape = f
                                .shapes
                                .get(&slot.name)
                                .ok_or_else(|| error("missing actual checkpoint shape"))?;
                            Ok(Input {
                                weight: f.resident_view(layer, name)?,
                                scales: f.resident_view(
                                    layer,
                                    &format!("{name}{}", crate::weights::SCALE_SUFFIX),
                                )?,
                                n: shape.out_dim as usize,
                                k: shape.in_dim as usize,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let is_mla_role = matches!(role, Role::QkvA | Role::QueryB | Role::AttentionOut);
                    let is_dense_mlp = layer < 3 && matches!(role, Role::GateUp | Role::Down);
                    let is_trunk_shared = (3..TRUNK_LAYERS).contains(&layer)
                        && matches!(role, Role::GateUp | Role::Down);
                    if (is_mla_role && mla_bf16) || (is_dense_mlp && dense_bf16) {
                        dense.pack_bf16(&stream, layer, role, &inputs)?;
                    } else if is_trunk_shared && mega_mxfp8 {
                        dense.pack_mega_shared_1x32(&stream, layer, role, &inputs)?;
                    } else {
                        dense.pack(&stream, layer, role, &inputs)?;
                    }
                }
            }
        }
        super::capacity_worker::startup_mark("dense_packed");
        let index = {
            let stream = owner.lock().map_err(error)?;
            IndexLinear::open(&bundles.head, &stream, &f, full_layers, max_rows, mtp)?
        };
        let mut head = r5_native_head::Runtime::open(&bundles.head.directory, owner.clone())?;
        let mut router = r5_native_router::Runtime::open_capacity(
            &bundles.router.directory,
            owner.clone(),
            max_rows,
        )?;
        super::capacity_worker::startup_mark("head_router_open");
        let moe = if max_rows > 64 {
            Moe::new_normal_capacity(
                &bundles.moe.directory,
                i32::from(rank),
                owner.clone(),
                source,
                cookie,
                mtp,
            )?
        } else {
            Moe::new(
                &bundles.moe.directory,
                i32::from(rank),
                owner.clone(),
                source,
                cookie,
            )?
        };
        super::capacity_worker::startup_mark("moe_open");
        super::capacity_worker::startup_detail::report("moe_open");
        let bf16_gemm_cublas = !matches!(
            std::env::var("GLM53F_BF16_GEMM").as_deref(),
            Ok("deepgemm") | Ok("DEEPGEMM") | Ok("deepgemm_det")
        );
        if !bf16_gemm_cublas {
            head.enable_deepgemm_bf16(&bundles.head.directory)?;
            router.enable_deepgemm_bf16(&bundles.head.directory)?;
        }
        if rank == 0 {
            eprintln!(
                "GLM53F_BF16_GEMM rank=0 backend={}",
                if bf16_gemm_cublas { "cublas" } else { "deepgemm_det" }
            );
        }
        // A MoE bundle that asks for the combine overlap needs the prefill bundle's
        // quantize-only and GEMM-only entries in the dense owner.
        // Process-wide DeepGEMM PDL, set before the first forward pass.
        if moe.deepgemm_pdl_requested() {
            dense.enable_deepgemm_pdl(&bundles.prefill.directory)?;
            eprintln!("GLM53F_R10G_DEEPGEMM_PDL rank={rank} enabled=1");
        }
        if moe.combine_overlap_requested() {
            dense.configure_combine_overlap(&bundles.prefill.directory)?;
            eprintln!(
                "GLM53F_R10C_COMBINE_OVERLAP rank={rank} combine_sms={}",
                moe.combine_overlap().unwrap_or(0)
            );
        }
        // Mega MoE verify reads the shared experts of the routed trunk layers in its own
        // layout; they are interleaved in place and the BF16 MLP follows (the MTP layer's
        // stays as packed). The startup check of that layout runs the BF16 MLP, whose GEMMs
        // need DeepGEMM, which the MoE runtime initializes; so this follows the MoE runtime
        // and the process-wide DeepGEMM settings above.
        if crate::r5_native_moe::mega_requested()? {
            let stream = owner.lock().map_err(error)?;
            dense.prepare_mega_shared(&stream, &bundles.prefill.directory, 3..TRUNK_LAYERS)?;
        }
        if !f.trace.is_empty() || f.forward_id != 0 {
            return Err(error(
                "legacy streaming history cannot enter capacity cold retirement",
            ));
        }
        {
            let stream = owner.lock().map_err(error)?;
            if sync_kernel_writes(
                &stream,
                "capacity native cold readers before unused storage retirement",
            )
            .is_err()
            {
                eprintln!("capacity-nn: unknown cold completion; abort with all owners live");
                std::process::abort();
            }
        }
        let before = glm53f_kernels::host::device_memory_info().map_err(error)?.0;
        let retired = cold_memory::retire_unused(&mut f.streamed)?;
        let after = glm53f_kernels::host::device_memory_info().map_err(error)?.0;
        let gain = after
            .checked_sub(before)
            .filter(|&gain| gain >= retired)
            .ok_or_else(|| {
                error("unused streaming storage retirement was not credited by the device")
            })?;
        let retained = {
            let stream = owner.lock().map_err(error)?;
            retained_weights::Weights::open(owner.clone(), &stream, &f, mtp)?
        };
        super::capacity_worker::startup_mark("retained_weights_open");
        let original_resident_bytes = f.resident.bytes() as u64;
        let before_raw_retirement = glm53f_kernels::host::device_memory_info().map_err(error)?.0;
        drop(f);
        let after_raw_retirement = glm53f_kernels::host::device_memory_info().map_err(error)?.0;
        let raw_free_gain = after_raw_retirement
            .checked_sub(before_raw_retirement)
            .filter(|&gain| gain >= original_resident_bytes)
            .ok_or_else(|| error("raw checkpoint retirement was not credited by the device"))?;
        let compact_retirement = (
            original_resident_bytes,
            retained.bytes(),
            retained.compared_bytes(),
            raw_free_gain,
        );
        let weights = (0..layer_end)
            .map(|layer| {
                if crate::flash_contract::is_dsa_layer(usize::from(layer)) {
                    Ok([
                        retained.view(layer, "self_attn.q_a_layernorm.weight")?,
                        retained.view(layer, "self_attn.kv_a_layernorm.weight")?,
                    ])
                } else {
                    Ok([
                        DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 0),
                        DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 0),
                    ])
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let residual = r5_native_qkv_norm::ResidualWeights {
            layers: (0..layer_end)
                .map(|layer| {
                    Ok([
                        retained.view(layer, "input_layernorm.weight")?,
                        retained.view(layer, "post_attention_layernorm.weight")?,
                    ])
                })
                .collect::<Result<Vec<_>>>()?,
            head: retained.view(super::GLOBAL_LAYER, "norm.weight")?,
        };
        let norm = r5_native_qkv_norm::Runtime::open_capacity(
            &bundles.norm.directory,
            owner.clone(),
            weights,
            eps,
            Some(residual),
            max_rows,
        )?;
        let mhc = flash::MhcRuntime::open(max_rows)?;
        let (kda, kpool_proj) = {
            let stream = owner.lock().map_err(error)?;
            let default_kda_slots = if mtp {
                if expanded_kda_pool { 528 } else { 448 }
            } else {
                192
            };
            let kda_slots = std::env::var("GLM53F_KDA_SLOTS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n >= 64)
                .unwrap_or(default_kda_slots);
            let kda = flash::KdaRuntime::open(
                &stream,
                &retained,
                max_rows,
                kda_slots,
            )?;
            let kpool_proj = flash::KpoolProjRuntime::open(&stream, &retained, max_rows, mtp)?;
            (kda, kpool_proj)
        };
        let pointer = owner.lock().map_err(error)?.as_raw() as usize;
        let mtp = match mtp_leaf {
            Some(leaf) => {
                let stream = owner.lock().map_err(error)?;
                Some(Mtp::open(leaf, &stream, max_rows, max_outputs)?)
            }
            None => None,
        };
        let layer_events = match crate::debug_moe_layer_events::layer()? {
            Some(layer) => Some(crate::debug_moe_layer_events::LayerEvents::open(layer, rank.into(), moe.mega_enabled())?),
            None => None,
        };
        let extend_events = match crate::debug_moe_layer_events::extend_directory()? {
            Some(directory) => Some(crate::debug_moe_layer_events::ExtendEvents::open(rank.into(), &directory)?),
            None => None,
        };
        let step_breakdown = if rank == 0 && crate::debug_moe_layer_events::StepBreakdown::requested() {
            Some(crate::debug_moe_layer_events::StepBreakdown::open()?)
        } else {
            None
        };
        if observe_moe_boundary && moe.mega_enabled() {
            return Err(error("the MoE boundary observation and Mega MoE verify are exclusive"));
        }
        if observe_moe_boundary && extend_events.is_some() {
            return Err(error("the MoE boundary observation and the extend MoE timing are exclusive"));
        }
        Ok(Self {
            mtp,
            moe,
            norm,
            dense,
            index,
            head,
            router,
            scratch: Scratch::open(max_rows, max_outputs)?,
            mhc,
            kda,
            kpool_proj,
            vision: None,
            weights: retained,
            owner,
            pointer,
            actor: thread::current().id(),
            rank: i32::from(rank),
            epoch: 0,
            active: false,
            poisoned: false,
            rows: 0,
            max_rows,
            next_layer: 0,
            awaiting_attention: false,
            layer_end,
            head_done: false,
            mtp_ready: false,
            pending_ffn_post: false,
            long_kpool: true,
            observe_moe_boundary,
            verify_shared_overlap: false,
            layer_events,
            extend_events,
            step_breakdown,
            cold_retirement: (retired, gain),
            compact_retirement,
        })
    }
    /// From now on, verify passes of at most `rows` rows compute the shared MLP on
    /// a second stream beside the router and the MoE (cold, before the first pass).
    pub(super) fn enable_verify_shared_overlap(&mut self, rows: usize) -> Result<()> {
        if self.poisoned || self.active || self.actor != thread::current().id() || self.verify_shared_overlap {
            return Err(error("the verify shared overlap is enabled once, between passes"));
        }
        self.dense.configure_verify_shared_overlap(rows)?;
        self.verify_shared_overlap = true;
        Ok(())
    }
    fn check(&self, stream: &Stream) -> Result<()> {
        if self.poisoned
            || self.actor != thread::current().id()
            || self.rank != current_device_index()
            || self.pointer != stream.as_raw() as usize
            || glm53f_kernels::CaptureGuard::refuses(stream).map_err(error)?
        {
            return Err(error("foreign, captured or poisoned NN owner"));
        }
        Ok(())
    }
    /// Load the 24-layer `Glm5NextVisionModel` tower weights onto this rank's GPU.
    /// Set whether any local row exceeds `INDEX_TOPK` (2048) tokens in the current step;
    /// when false (short context <= 2048), DSA `full_kpool` attends all causal tokens and
    /// skips MQA scoring, so `wq_b` projection (`12.6 MB x 12` layers) can be skipped safely.
    pub(super) fn set_long_kpool(&mut self, long_kpool: bool) {
        self.long_kpool = long_kpool;
    }

    pub(super) fn enable_vision(&mut self, checkpoint_dir: &Path) -> Result<()> {
        if self.poisoned || self.active || self.actor != thread::current().id() || self.vision.is_some() {
            return Err(error("vision tower can be enabled only once between passes"));
        }
        self.vision = Some(crate::vision_runtime::VisionRuntime::open(checkpoint_dir)?);
        Ok(())
    }

    /// Encode one aligned `[height, width, 3]` u8 RGB image into `[N_merged, 4096]` BF16
    /// vision embeddings on `stream`.
    pub(super) fn encode_vision_image(
        &mut self,
        stream: &Stream,
        attention: &mut crate::r5_native_mla::packed::Decoder,
        height: u32,
        width: u32,
        rgb_u8: &[u8],
    ) -> Result<DeviceBuf> {
        self.check(stream)?;
        let vit = self
            .vision
            .as_mut()
            .ok_or_else(|| error("vision image reached a rank whose vision tower is off"))?;
        vit.encode(stream, &self.head, attention, height, width, rgb_u8)
    }

    #[allow(dead_code)]
    pub(super) fn download_kda_snapshot(&mut self, stream: &Stream, block_id: u32) -> Result<Option<Vec<u8>>> {
        self.check(stream)?;
        self.kda.download_snapshot(stream, block_id)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_kda_download_snapshot(
        &mut self,
        stream: &Stream,
        block_id: u32,
        prefix_len: usize,
        hash: String,
        disk_policy: Option<flash::KdaDiskPolicy>,
        anchor: bool,
        rank: u8,
        completed: &mut Vec<flash::CompletedKdaDownload>,
    ) -> Result<bool> {
        self.check(stream)?;
        self.kda
            .enqueue_download_snapshot(stream, block_id, prefix_len, hash, disk_policy, anchor, rank, completed)
    }

    pub(super) fn poll_kda_downloads(
        &mut self,
        stream: &Stream,
        completed: &mut Vec<flash::CompletedKdaDownload>,
    ) -> Result<()> {
        self.check(stream)?;
        self.kda.poll_downloads(stream, completed)
    }

    pub(super) fn drain_kda_downloads(
        &mut self,
        stream: &Stream,
        which: flash::CopyDrain<'_>,
        completed: &mut Vec<flash::CompletedKdaDownload>,
    ) -> Result<()> {
        self.check(stream)?;
        self.kda.drain_downloads(stream, which, completed)
    }

    pub(super) fn drain_kda_disk_writes(&self) {
        self.kda.drain_disk_writes();
    }

    pub(super) fn recycle_kda_download_buffer(&self, buf: Vec<u8>) {
        self.kda.recycle_download_buffer(buf);
    }

    pub(super) fn upload_kda_snapshot(&mut self, stream: &Stream, block_id: u32, bytes: &[u8]) -> Result<bool> {
        self.check(stream)?;
        self.kda.upload_snapshot(stream, block_id, bytes)
    }

    pub(super) fn kda_force_serial(&self) -> bool {
        self.kda.force_serial()
    }

    pub(super) fn replay_kda_lazy_verify(
        &mut self,
        stream: &Stream,
        repairs: &[crate::kda_state::KdaLazyRepair],
    ) -> Result<()> {
        self.check(stream)?;
        self.kda.replay_lazy_verify(stream, repairs)
    }

    pub(super) fn begin(
        &mut self,
        stream: &Stream,
        epoch: u64,
        token_ids: &[u32],
        extend: bool,
    ) -> Result<()> {
        self.begin_with_vision(stream, epoch, token_ids, extend, &[])
    }

    pub(super) fn begin_with_vision(
        &mut self,
        stream: &Stream,
        epoch: u64,
        token_ids: &[u32],
        extend: bool,
        vision_pieces: &[crate::serve_vision::VisionEmbedPiece],
    ) -> Result<()> {
        self.check(stream)?;
        if self.active
            || epoch <= self.epoch
            || token_ids.len() > self.max_rows
            || token_ids.iter().any(|&t| t as usize >= VOCAB)
        {
            return Err(error(
                "epoch, packed rows or token ids refused before embedding",
            ));
        }
        // Extend steps use the normal transport; decode steps the masked one when the
        // MoE owner supports it for this session (it refuses otherwise).
        self.moe.set_extend(extend)?;
        self.mhc.set_extend(extend);
        self.rows = token_ids.len();
        self.next_layer = 0;
        self.awaiting_attention = false;
        self.head_done = false;
        self.mtp_ready = false;
        self.pending_ffn_post = false;
        self.epoch = epoch;
        self.active = true;
        if self.rows == 0 {
            return Ok(());
        }
        let embedding = self
            .weights
            .view(super::GLOBAL_LAYER, "embed_tokens.weight")?;
        if embedding.bytes() != VOCAB * HIDDEN * 2 {
            return Err(error("actual embedding checkpoint extent changed"));
        }
        // Token ids go to a fixed device buffer and one gather kernel copies the rows
        // (byte for byte what the former per-row copies did). The pinned staging is reused
        // only after the previous step's final drain, so no wait is needed here.
        h2d_async(
            &mut self.scratch.token_ids,
            0,
            u32_le_bytes(token_ids),
            &self.scratch.token_stage,
            0,
            stream,
        )
        .map_err(error)?;
        glm53f_kernels::glm53f::r4_group_rows::embedding_gather(
            stream,
            &embedding,
            &mut view(&self.scratch.embedding, self.rows * HIDDEN * 2),
            &self.scratch.token_ids,
            self.rows,
            VOCAB,
            HIDDEN * 2,
        )
        .map_err(error)?;
        // Overwrite `<|image|>` embedding rows with encoded vision embeddings before mHC expand.
        for piece in vision_pieces {
            if piece.dst_row + piece.rows > self.rows {
                return Err(error("vision embedding piece exceeds step rows"));
            }
            let bytes = piece.rows * HIDDEN * 2;
            let dst = self.scratch.embedding.ptr_at(piece.dst_row * HIDDEN * 2).cast_mut();
            let src = unsafe { piece.src_ptr.cast::<u8>().add(piece.src_row * HIDDEN * 2).cast() };
            unsafe { d2d_async(stream, dst, src, bytes) }.map_err(error)?;
        }
        // GLM-5.3-Flash: expand [rows, 4096] BF16 embeddings into 4 identical mHC streams.
        let emb_bf16 = view(&self.scratch.embedding, self.rows * HIDDEN * 2);
        self.mhc.expand(stream, &emb_bf16, self.rows)?;
        r5_widen_on_decode_stream(
            stream,
            &emb_bf16,
            &mut view(&self.scratch.embedding_f32, self.rows * HIDDEN * 4),
            self.rows * HIDDEN,
        )
        .map_err(error)
    }

    /// Stage KDA sequence state slots and varlen cumulative lengths once per step.
    pub(super) fn stage_kda_meta(
        &mut self,
        stream: &Stream,
        init_slots: &[i32],
        out_slots: &[i32],
        cu_seqlens: &[i32],
        save_every_step: bool,
        lazy_verify: bool,
    ) -> Result<()> {
        self.kda
            .stage_step_meta(stream, init_slots, out_slots, cu_seqlens, save_every_step, lazy_verify)
    }

    /// Access the rank-local KDA state slot allocator (for request allocation/rollback/retire).
    pub(super) fn kda_pool_mut(&mut self) -> &mut crate::kda_state::KdaStatePool {
        &mut self.kda.pool
    }

    /// Execute one complete KDA linear-attention trunk layer (mHC attn pre -> KDA -> mHC attn post
    /// -> mHC ffn pre -> Dense/MoE MLP -> mHC ffn post).
    pub(super) fn run_kda_layer(
        &mut self,
        stream: &Stream,
        layer: u16,
        batch: usize,
        save_every_step: bool,
    ) -> Result<()> {
        self.check(stream)?;
        if !self.active
            || self.awaiting_attention
            || self.next_layer != layer
            || !crate::flash_contract::is_kda_layer(usize::from(layer))
        {
            return Err(error("unexpected KDA layer execution state"));
        }
        let n = self.rows;
        if n == 0 {
            if self.moe.mega_runs(layer) {
                self.mega_layer(stream, layer, 0)?;
            } else if layer >= 3 {
                self.moe.run(stream, layer, None)?;
            }
            self.next_layer += 1;
            return Ok(());
        }
        let mut since = std::time::Instant::now();
        if layer == 0 {
            if let Some(bd) = self.step_breakdown.as_mut() {
                bd.mark(crate::debug_moe_layer_events::StepBreakdown::TRUNK_START, stream)?;
            }
        }
        if layer == 4 {
            if let Some(bd) = self.step_breakdown.as_mut() {
                bd.mark(crate::debug_moe_layer_events::StepBreakdown::KDA_START, stream)?;
            }
        }
        // 1. Fused (previous layer ffn mHC post +) mHC attn pre + input_layernorm -> KDA.
        let ln_w = self.weights.view(layer, "input_layernorm.weight")?;
        let mut norm_out = self.norm.contribution_bf16(stream, n)?;
        if self.pending_ffn_post {
            let prev_mlp = view(&norm_out, n * HIDDEN * 2);
            self.mhc.post_and_next_pre_rmsnorm(
                stream,
                &self.head,
                &self.weights,
                &prev_mlp,
                layer,
                false,
                &ln_w,
                &mut norm_out,
                n,
            )?;
            self.pending_ffn_post = false;
        } else {
            self.mhc
                .pre_rmsnorm(stream, &self.head, &self.weights, layer, false, &ln_w, &mut norm_out, n)?;
        }
        if layer == 4 {
            if let Some(bd) = self.step_breakdown.as_mut() {
                bd.mark(crate::debug_moe_layer_events::StepBreakdown::KDA_MHC_PRE, stream)?;
            }
        }
        let kda_bd = if layer == 4 { self.step_breakdown.as_mut() } else { None };
        let attn_out = self.kda.run_attention(
            stream,
            &self.head,
            &self.weights,
            layer,
            &norm_out,
            n,
            batch,
            save_every_step,
            kda_bd,
        )?;
        // 2. Fused mHC attn post + mHC ffn pre + post_attention_layernorm -> Dense/MoE MLP.
        let ffn_ln_w = self.weights.view(layer, "post_attention_layernorm.weight")?;
        let mut mlp_in = self.norm.contribution_bf16(stream, n)?;
        self.mhc.post_and_next_pre_rmsnorm(
            stream,
            &self.head,
            &self.weights,
            &attn_out,
            layer,
            true,
            &ffn_ln_w,
            &mut mlp_in,
            n,
        )?;
        if layer == 4 {
            if let Some(bd) = self.step_breakdown.as_mut() {
                bd.mark(crate::debug_moe_layer_events::StepBreakdown::KDA_MHC_MID, stream)?;
            }
        }
        self.mlp_bf16(stream, layer, n, &mlp_in, &mut since)?;
        if layer + 1 < TRUNK_LAYERS {
            // Defer ffn mHC post so it fuses directly into layer+1's attention mHC pre_rmsnorm.
            self.pending_ffn_post = true;
        } else {
            let mlp_out = self.norm.contribution_bf16(stream, n)?;
            self.mhc.post(stream, &mlp_out, n)?;
        }
        if layer == 4 {
            if let Some(bd) = self.step_breakdown.as_mut() {
                bd.mark(crate::debug_moe_layer_events::StepBreakdown::KDA_END, stream)?;
            }
        }
        if layer == TRUNK_LAYERS - 1 {
            if let Some(bd) = self.step_breakdown.as_mut() {
                bd.mark(crate::debug_moe_layer_events::StepBreakdown::TRUNK_END, stream)?;
            }
        }
        self.next_layer += 1;
        Ok(())
    }
    pub(super) fn prepare<'a>(
        &'a mut self,
        stream: &Stream,
        layer: u16,
    ) -> Result<Projections<'a>> {
        self.check(stream)?;
        if !self.active
            || self.awaiting_attention
            || self.next_layer != layer
            || layer >= self.layer_end
            || (layer == MTP_LAYER && !self.mtp_ready)
        {
            return Err(error("unexpected NN attention phase or layer"));
        }
        self.awaiting_attention = true;
        let n = self.rows;
        let query = view(&self.scratch.query, n * 64 * 256 * 2);
        let kv = view(&self.scratch.kv, n * KV_LORA * 2);
        let latent = view(&self.scratch.latent, n * KV_LORA * 2);
        if n == 0 {
            return Ok(Projections {
                query,
                kv,
                latent,
                index: None,
                _owner: PhantomData,
            });
        }
        let mut since = std::time::Instant::now();
        if layer == 7 {
            if let Some(bd) = self.step_breakdown.as_mut() {
                bd.mark(crate::debug_moe_layer_events::StepBreakdown::DSA_START, stream)?;
            }
        }
        let input = if layer == MTP_LAYER {
            // MTP Layer 45 has NO mHC; starts from its eh_proj residual stream (`mtp_begin`).
            self.norm.start_bf16(stream, layer, n)?
        } else {
            // Trunk DSA layer: fused (prev ffn mHC post +) mHC attn pre + input_layernorm.
            let ln_w = self.weights.view(layer, "input_layernorm.weight")?;
            let mut norm_out = self.norm.contribution_bf16(stream, n)?;
            if self.pending_ffn_post {
                let prev_mlp = view(&norm_out, n * HIDDEN * 2);
                self.mhc.post_and_next_pre_rmsnorm(
                    stream,
                    &self.head,
                    &self.weights,
                    &prev_mlp,
                    layer,
                    false,
                    &ln_w,
                    &mut norm_out,
                    n,
                )?;
                self.pending_ffn_post = false;
            } else {
                self.mhc
                    .pre_rmsnorm(stream, &self.head, &self.weights, layer, false, &ln_w, &mut norm_out, n)?;
            }
            norm_out
        };
        capacity_digest!(stream, layer, "layer_input", &input, n * HIDDEN * 2, n);
        super::capacity::host_mark(13, &mut since);
        let packed = view(&self.scratch.packed, n * PACKED * 2);
        if let Some(w) = self.dense.bf16_weight(layer, Role::QkvA) {
            self.head.bf16_gemm_nt(
                stream,
                w.ptr().cast(),
                input.ptr().cast(),
                packed.ptr().cast_mut().cast(),
                n,
                PACKED,
                HIDDEN,
                false,
            )?;
        } else {
            self.dense
                .project_capacity_bf16_to(stream, layer, Role::QkvA, n, &input, &packed)?;
        }
        capacity_digest!(stream, layer, "qkv_a", &packed, n * PACKED * 2, n);
        super::capacity::host_mark(14, &mut since);
        let mut qa = view(&self.scratch.qa, n * Q_LORA * 2);
        self.norm.qkv(
            stream,
            layer,
            n,
            &packed,
            &mut qa,
            &mut view(&latent, latent.bytes()),
            true,
        )?;
        capacity_digest!(stream, layer, "q_a", &qa, n * Q_LORA * 2, n);
        capacity_digest!(stream, layer, "latent", &latent, n * KV_LORA * 2, n);
        super::capacity::host_mark(15, &mut since);
        if let Some(w) = self.dense.bf16_weight(layer, Role::QueryB) {
            self.head.bf16_gemm_nt(
                stream,
                w.ptr().cast(),
                qa.ptr().cast(),
                query.ptr().cast_mut().cast(),
                n,
                64 * 256,
                Q_LORA,
                false,
            )?;
        } else {
            self.dense
                .project_capacity_bf16_to(stream, layer, Role::QueryB, n, &qa, &query)?;
        }
        capacity_digest!(stream, layer, "query", &query, n * 64 * 256 * 2, n);
        super::capacity::host_mark(16, &mut since);
        // NoPE MLA: copy the 512-dim KV latent segment at column offset Q_LORA (1536).
        unsafe {
            d2d_2d_async(
                stream,
                kv.ptr_at(0).cast_mut().cast(),
                KV_LORA * 2,
                packed.ptr_at(Q_LORA * 2).cast(),
                PACKED * 2,
                KV_LORA * 2,
                n,
            )
        }
        .map_err(error)?;
        capacity_digest!(stream, layer, "kv", &kv, n * KV_LORA * 2, n);
        super::capacity::host_mark(17, &mut since);
        let index = if let Some(dsa_slot) = crate::flash_contract::dsa_layer_slot(usize::from(layer)) {
            let iq = view(&self.kpool_proj.q_bf16, n * 32 * 128 * 2);
            let mut k_raw = view(&self.kpool_proj.k_raw_bf16, n * 128 * 2);
            let mut k_norm = view(&self.kpool_proj.k_norm_bf16, n * 128 * 2);
            let mut w_fp32 = view(&self.kpool_proj.w_fp32, n * 32 * 4);
            let mut gate = view(&self.kpool_proj.gate_bf16, n * 128 * 2);

            let wq_b = self.weights.view(layer, "self_attn.indexer.wq_b.weight")?;
            let wk = self.weights.view(layer, "self_attn.indexer.wk.weight")?;
            let w_proj = self.weights.view(layer, "self_attn.indexer.weights_proj.weight")?;
            let w_gate = self.weights.view(layer, "self_attn.indexer.index_kpool_compress_gate")?;
            let k_norm_w = self.weights.view(layer, "self_attn.indexer.k_norm.weight")?;
            let k_norm_b = self.weights.view(layer, "self_attn.indexer.k_norm.bias")?;

            // 1. q = qa @ wq_b^T -> [n, 4096] BF16 (only consumed when max causal_len > 2048).
            if self.long_kpool || cfg!(feature = "digest") {
                self.head.bf16_gemm_nt(
                    stream,
                    wq_b.ptr().cast(),
                    qa.ptr().cast(),
                    iq.ptr().cast_mut().cast(),
                    n,
                    4096,
                    Q_LORA,
                    false,
                )?;
            }
            // 2-4. k_raw, weights (FP32), and compress_gate from `input[n, 4096]`:
            // fused 3-in-1 SM100 kernel for decode/verify (`n <= 128`, non-DeepGEMM),
            // reading `input` once instead of 3 separate cuBLAS launches.
            if n <= 128 && !self.head.is_deepgemm_enabled() {
                glm53f_kernels::glm53f::flash_ops::kpool_proj_fused(
                    stream,
                    &input,
                    &wk,
                    &w_proj,
                    &w_gate,
                    &mut k_raw,
                    &mut w_fp32,
                    &mut gate,
                    n,
                )
                .map_err(error)?;
            } else {
                self.head.bf16_gemm_nt(
                    stream,
                    wk.ptr().cast(),
                    input.ptr().cast(),
                    k_raw.ptr().cast_mut().cast(),
                    n,
                    128,
                    HIDDEN,
                    false,
                )?;
                self.head.bf16_gemm_nt(
                    stream,
                    w_proj.ptr().cast(),
                    input.ptr().cast(),
                    w_fp32.ptr().cast_mut().cast(),
                    n,
                    32,
                    HIDDEN,
                    true,
                )?;
                self.head.bf16_gemm_nt(
                    stream,
                    w_gate.ptr().cast(),
                    input.ptr().cast(),
                    gate.ptr().cast_mut().cast(),
                    n,
                    128,
                    HIDDEN,
                    false,
                )?;
            }
            glm53f_kernels::glm53f::flash_ops::kpool_knorm(
                stream,
                &k_raw,
                &k_norm_w,
                &k_norm_b,
                &mut k_norm,
                n,
                crate::flash_contract::HC_EPS,
            )
            .map_err(error)?;
            capacity_digest!(stream, layer, "index_query", &iq, n * 4096 * 2, n);
            Some(IndexProjection {
                query: iq,
                k_norm,
                weights_f32: w_fp32,
                compress_gate: gate,
                compress_ape: &self.kpool_proj.ape_f32[dsa_slot],
            })
        } else {
            None
        };
        super::capacity::host_mark(18, &mut since);
        Ok(Projections {
            query,
            kv,
            latent,
            index,
            _owner: PhantomData,
        })
    }
    pub(super) fn finish_layer(
        &mut self,
        stream: &Stream,
        layer: u16,
        attention: &DeviceBuf,
    ) -> Result<()> {
        self.check(stream)?;
        if !self.active
            || !self.awaiting_attention
            || self.next_layer != layer
            || attention.bytes() != self.rows * 64 * 256 * 2
        {
            return Err(error(
                "unexpected NN contribution phase or restored attention extent",
            ));
        }
        let n = self.rows;
        let timed = !self.moe.extend_pass() && self.layer_events.as_ref().is_some_and(|e| e.layer() == layer);
        let extend_timed = self.moe.extend_pass()
            && self.extend_events.is_some()
            && crate::debug_moe_layer_events::extend_layer(layer);
        let compared = self.moe.mega_compares(layer);
        if n == 0 {
            if timed {
                self.layer_events.as_mut().expect("timed").begin(stream)?;
            }
            if compared {
                self.moe.mega_probe_stage(stream, &view(&self.scratch.shared, 0), 0)?;
            }
            if extend_timed {
                let mega = self.moe.mega_runs(layer);
                self.extend_events.as_mut().expect("extend timed").begin(stream, layer, mega)?;
            }
            if self.moe.mega_runs(layer) {
                self.mega_layer(stream, layer, 0)?;
            } else if layer >= 3 {
                self.moe.run(stream, layer, None)?;
            }
            if extend_timed {
                self.extend_events.as_mut().expect("extend timed").end(stream, layer)?;
            }
            if compared {
                self.mega_compare(stream, layer)?;
            }
            if timed {
                self.layer_events.as_mut().expect("timed").end(stream)?;
            }
        } else {
            let mut since = std::time::Instant::now();
            let contribution = self.norm.contribution_bf16(stream, n)?;
            if let Some(w) = self.dense.bf16_weight(layer, Role::AttentionOut) {
                self.head.bf16_gemm_nt(
                    stream,
                    w.ptr().cast(),
                    attention.ptr().cast(),
                    contribution.ptr().cast_mut().cast(),
                    n,
                    HIDDEN,
                    64 * 256,
                    false,
                )?;
            } else {
                self.dense.project_attention_contribution(
                    stream,
                    layer,
                    n as u32,
                    attention,
                    &contribution,
                    true,
                )?;
            }
            super::capacity::host_mark(7, &mut since);
            capacity_digest!(stream, layer, "attention_contribution", &contribution, n * HIDDEN * 2, n);
            let mlp = if layer < MTP_LAYER {
                // Trunk DSA layer: fused mHC attn post + mHC ffn pre + post_attention_layernorm.
                let ffn_ln_w = self.weights.view(layer, "post_attention_layernorm.weight")?;
                let mut mlp_in = self.norm.contribution_bf16(stream, n)?;
                self.mhc.post_and_next_pre_rmsnorm(
                    stream,
                    &self.head,
                    &self.weights,
                    &contribution,
                    layer,
                    true,
                    &ffn_ln_w,
                    &mut mlp_in,
                    n,
                )?;
                mlp_in
            } else {
                self.norm.after_attention_bf16(stream, layer, n)?
            };
            super::capacity::host_mark(8, &mut since);
            if layer == 7 {
                if let Some(bd) = self.step_breakdown.as_mut() {
                    bd.mark(crate::debug_moe_layer_events::StepBreakdown::DSA_ATTN_END, stream)?;
                }
            }
            capacity_digest!(stream, layer, "mlp_input", &mlp, n * HIDDEN * 2, n);
            if self.observe_moe_boundary {
                // The MoE boundary observation captures the F32 operands of the merge.
                let mut shared = view(&self.scratch.shared, n * HIDDEN * 4);
                self.dense
                    .project_bf16_mlp(stream, layer, n as u32, &mlp, &mut shared, true)?;
                super::capacity::host_mark(9, &mut since);
                capacity_digest!(stream, layer, "shared", &shared, n * HIDDEN * 4, n);
                let contribution = if layer >= 3 {
                    let mut ids = view(&self.scratch.ids, n * 8 * 4);
                    let mut weights = view(&self.scratch.weights, n * 8 * 4);
                    self.router.route(
                        stream,
                        &mlp,
                        &self.weights.view(layer, "mlp.gate.weight")?,
                        &self
                            .weights
                            .view(layer, "mlp.gate.e_score_correction_bias")?,
                        &mut weights,
                        &mut ids,
                        n,
                        true,
                    )?;
                    super::capacity::host_mark(10, &mut since);
                    capacity_digest!(stream, layer, "router_ids", &ids, n * 8 * 4, n);
                    capacity_digest!(stream, layer, "router_weights", &weights, n * 8 * 4, n);
                    let mut routed = view(&self.scratch.routed, n * HIDDEN * 4);
                    self.moe.run(
                        stream,
                        layer,
                        Some(Active {
                            input: &mlp,
                            input_bf16: true,
                            ids: &ids,
                            weights: &weights,
                            output: Output::F32(&mut routed),
                        }),
                    )?;
                    super::capacity::host_mark(11, &mut since);
                    capacity_digest!(stream, layer, "routed", &routed, n * HIDDEN * 4, n);
                    if self.observe_moe_boundary && self.epoch == 1 && layer == 3 {
                        observation::capture(stream, self.rank, self.epoch, layer, "shared", &shared)?;
                        observation::capture(stream, self.rank, self.epoch, layer, "routed", &routed)?;
                    }
                    self.router
                        .merge(stream, &mut routed, &shared, n * HIDDEN)?;
                    capacity_digest!(stream, layer, "merged", &routed, n * HIDDEN * 4, n);
                    if self.observe_moe_boundary && self.epoch == 1 && layer == 3 {
                        observation::capture(stream, self.rank, self.epoch, layer, "merged", &routed)?;
                    }
                    routed
                } else {
                    shared
                };
                self.norm.save_contribution(stream, n, &contribution)?;
                super::capacity::host_mark(12, &mut since);
            } else {
                if timed {
                    self.layer_events.as_mut().expect("timed").begin(stream)?;
                }
                if compared {
                    self.moe.mega_probe_stage(stream, &mlp, n)?;
                }
                if extend_timed {
                    let mega = self.moe.mega_runs(layer);
                    self.extend_events.as_mut().expect("extend timed").begin(stream, layer, mega)?;
                }
                self.mlp_bf16(stream, layer, n, &mlp, &mut since)?;
                if layer < MTP_LAYER {
                    if layer + 1 < TRUNK_LAYERS {
                        self.pending_ffn_post = true;
                    } else {
                        let mlp_out = self.norm.contribution_bf16(stream, n)?;
                        self.mhc.post(stream, &mlp_out, n)?;
                    }
                }
                if layer == 7 {
                    if let Some(bd) = self.step_breakdown.as_mut() {
                        bd.mark(crate::debug_moe_layer_events::StepBreakdown::DSA_END, stream)?;
                    }
                }
                if extend_timed {
                    self.extend_events.as_mut().expect("extend timed").end(stream, layer)?;
                }
                if compared {
                    self.mega_compare(stream, layer)?;
                }
                if timed {
                    self.layer_events.as_mut().expect("timed").end(stream)?;
                }
            }
        }
        self.awaiting_attention = false;
        self.next_layer += 1;
        Ok(())
    }
    /// A routed layer through Mega MoE (a verify layer, or an extend layer with
    /// `GLM53F_MEGA_MOE_EXTEND`), `n` live rows (none on an idle rank, which still runs it with
    /// every other rank). The router writes the padded route of the call's rows, the routed
    /// scaling factor folded into its weights, and Mega MoE writes the routed experts plus the
    /// shared expert into the contribution buffer, whose first `n` rows hold its input (the
    /// post-attention norm writes the MLP input there). Replaces the shared MLP, the MoE and
    /// the merge.
    fn mega_layer(&mut self, stream: &Stream, layer: u16, n: usize) -> Result<()> {
        let rows = self.moe.mega_call_rows(n)?;
        let buffer = self.norm.contribution_bf16(stream, rows)?;
        self.mega_route(stream, layer, n, rows, &buffer)?;
        let shared = self.dense.mega_shared(layer)?;
        self.moe.run_mega(stream, layer, rows, &buffer, &buffer, shared)
    }
    /// The route of the first `n` rows of `buffer`, padded to `rows` and scaled, into the MoE
    /// owner's Mega MoE route buffers.
    fn mega_route(&mut self, stream: &Stream, layer: u16, n: usize, rows: usize, buffer: &DeviceBuf) -> Result<()> {
        let input = view(buffer, n * HIDDEN * 2);
        let (mut ids, mut weights, live) = self.moe.mega_route(n, rows)?;
        self.router.route_padded_scaled(
            stream,
            &input,
            &self.weights.view(layer, "mlp.gate.weight")?,
            &self.weights.view(layer, "mlp.gate.e_score_correction_bias")?,
            &mut weights,
            &mut ids,
            n,
            rows,
            &live,
        )
    }
    /// Debug only (`GLM53F_DEBUG_MEGA_COMPARE`): after the release path of an extend layer,
    /// Mega MoE on the rows staged before it, compared with the release contribution.
    fn mega_compare(&mut self, stream: &Stream, layer: u16) -> Result<()> {
        let (rows, call, staged) = self.moe.mega_probe_staged()?;
        self.mega_route(stream, layer, rows, call, &staged)?;
        let shared = self.dense.mega_shared(layer)?;
        let release = if rows == 0 { view(&self.scratch.shared, 0) } else { self.norm.contribution_bf16(stream, rows)? };
        self.moe.mega_probe_run(stream, layer, &release, shared)
    }
    /// Debug only (`GLM53F_DEBUG_MOE_LAYER_EVENTS`, `GLM53F_DEBUG_MOE_EXTEND_EVENTS`): after the
    /// final wait of a step, read the bracketed times (`graph`: 0 eager, 1 captured, 2
    /// replayed).
    pub(super) fn take_layer_events(&mut self, graph: u8, rows: usize, extend: bool) -> Result<()> {
        if let Some(events) = self.layer_events.as_mut() {
            events.take(graph, rows, extend)?;
        }
        if let Some(events) = self.extend_events.as_mut() {
            events.take(self.epoch, rows, extend)?;
        }
        if let Some(bd) = self.step_breakdown.as_mut() {
            bd.take(graph, rows, extend)?;
        }
        Ok(())
    }

    /// The MLP half of a layer on BF16 operands. The shared (or dense) MLP writes
    /// BF16; on MoE layers the combine result is merged with it straight into the
    /// contribution buffer (`bf16(fma(routed, 2.5, shared))`), and on the dense layers the
    /// down projection writes the contribution itself. Bitwise equal to the F32 path, whose
    /// widenings are exact, whose merge rounds to BF16 and whose narrowing is the identity.
    fn mlp_bf16(
        &mut self,
        stream: &Stream,
        layer: u16,
        n: usize,
        mlp: &DeviceBuf,
        since: &mut std::time::Instant,
    ) -> Result<()> {
        // `mlp` is the contribution buffer: the shared MLP's gate/up GEMM and the MoE route
        // frame copy consume it, in stream order, before either writer below.
        let mut contribution = self.norm.contribution_bf16(stream, n)?;
        if layer < 3 {
            if let (Some(w_up), Some(w_down)) = (
                self.dense.bf16_weight(layer, Role::GateUp),
                self.dense.bf16_weight(layer, Role::Down),
            ) {
                const DENSE_INTER: usize = 12288;
                let (gate_up_buf, mut act_buf) = self.dense.bf16_mlp_scratch(n, DENSE_INTER)?;
                self.head.bf16_gemm_nt(
                    stream,
                    w_up.ptr().cast(),
                    mlp.ptr().cast(),
                    gate_up_buf.ptr().cast_mut().cast(),
                    n,
                    2 * DENSE_INTER,
                    HIDDEN,
                    false,
                )?;
                glm53f_kernels::glm53f::flash_ops::swiglu_clamped_bf16(
                    stream,
                    &gate_up_buf,
                    &mut act_buf,
                    n,
                    DENSE_INTER,
                    crate::flash_contract::SWIGLU_LIMIT,
                )
                .map_err(error)?;
                self.head.bf16_gemm_nt(
                    stream,
                    w_down.ptr().cast(),
                    act_buf.ptr().cast(),
                    contribution.ptr().cast_mut().cast(),
                    n,
                    HIDDEN,
                    DENSE_INTER,
                    false,
                )?;
            } else {
                self.dense
                    .project_bf16_mlp_to_bf16(stream, layer, n as u32, mlp, &mut contribution, true)?;
            }
            super::capacity::host_mark(9, since);
            capacity_digest!(stream, layer, "merged_bf16", &contribution, n * HIDDEN * 2, n);
            super::capacity::host_mark(12, since);
            return Ok(());
        }
        if self.moe.mega_runs(layer) {
            super::capacity::host_mark(9, since);
            self.mega_layer(stream, layer, n)?;
            super::capacity::host_mark(11, since);
            capacity_digest!(stream, layer, "merged_bf16", &self.norm.contribution_bf16(stream, n)?, n * HIDDEN * 2, n);
            super::capacity::host_mark(12, since);
            return Ok(());
        }
        let mut shared = view(&self.scratch.shared, n * HIDDEN * 2);
        // Combine overlap: quantize the rows into the MoE frame, route, submit the MoE with its
        // combine left on DeepEP's communication stream, compute the shared MLP from the frame
        // beside it on the SMs the combine leaves, then wait for the combine and merge.
        if let Some(combine_sms) = self.moe.combine_overlap().filter(|_| self.dense.overlaps_combine()) {
            self.dense.quantize_into_frame(stream, n as u32, mlp, self.moe.input_frame())?;
            super::capacity::host_mark(9, since);
            let mut ids = view(&self.scratch.ids, n * 8 * 4);
            let mut weights = view(&self.scratch.weights, n * 8 * 4);
            self.router.route(
                stream,
                mlp,
                &self.weights.view(layer, "mlp.gate.weight")?,
                &self.weights.view(layer, "mlp.gate.e_score_correction_bias")?,
                &mut weights,
                &mut ids,
                n,
                true,
            )?;
            super::capacity::host_mark(10, since);
            capacity_digest!(stream, layer, "router_ids", &ids, n * 8 * 4, n);
            capacity_digest!(stream, layer, "router_weights", &weights, n * 8 * 4, n);
            self.moe.submit_overlapped(stream, layer, mlp, &ids, &weights)?;
            self.dense.project_bf16_mlp_from_frame(
                stream,
                layer,
                n as u32,
                self.moe.input_frame(),
                &mut shared,
                combine_sms,
            )?;
            capacity_digest!(stream, layer, "shared_bf16", &shared, n * HIDDEN * 2, n);
            let router = &self.router;
            let mut merge = |routed: &DeviceBuf| -> Result<()> {
                router.merge_bf16(stream, routed, &shared, &mut contribution, n * HIDDEN)
            };
            self.moe.finish_overlapped(stream, layer, Output::ConsumeBf16(&mut merge))?;
            super::capacity::host_mark(11, since);
            capacity_digest!(stream, layer, "merged_bf16", &self.norm.contribution_bf16(stream, n)?, n * HIDDEN * 2, n);
            super::capacity::host_mark(12, since);
            return Ok(());
        }
        // On a verify pass whose MoE quantizes its own rows, the shared MLP runs on
        // the dense owner's shared stream from here, beside the router, the dispatch and the
        // expert GEMMs (the dispatch and the combine leave 84 SMs idle), and the merge waits
        // for it. Same kernels and operands as the path below, so the contribution is
        // bitwise unchanged.
        if self.verify_shared_overlap
            && !self.moe.extend_pass()
            && !self.moe.accepts_quantized()
            && n <= self.dense.verify_shared_rows()
        {
            self.dense.fork_verify_shared_mlp(stream, layer, n as u32, mlp, &mut shared)?;
            super::capacity::host_mark(9, since);
            let mut ids = view(&self.scratch.ids, n * 8 * 4);
            let mut weights = view(&self.scratch.weights, n * 8 * 4);
            self.router.route(
                stream,
                mlp,
                &self.weights.view(layer, "mlp.gate.weight")?,
                &self.weights.view(layer, "mlp.gate.e_score_correction_bias")?,
                &mut weights,
                &mut ids,
                n,
                true,
            )?;
            super::capacity::host_mark(10, since);
            let (router, dense) = (&self.router, &self.dense);
            let joined = std::cell::Cell::new(false);
            let mut merge = |routed: &DeviceBuf| -> Result<()> {
                dense.join_shared(stream)?;
                joined.set(true);
                router.merge_bf16(stream, routed, &shared, &mut contribution, n * HIDDEN)
            };
            let active = Active {
                input: mlp,
                input_bf16: true,
                ids: &ids,
                weights: &weights,
                output: Output::ConsumeBf16(&mut merge),
            };
            let ran = self.moe.run(stream, layer, Some(active));
            // The branch rejoins `stream` even when the MoE did not reach the merge.
            if !joined.get() {
                self.dense.join_shared(stream)?;
            }
            ran?;
            super::capacity::host_mark(11, since);
            super::capacity::host_mark(12, since);
            return Ok(());
        }
        // With bundles that admit it, the shared gate/up quantization writes the MoE
        // transport frame (same quantizer, same rows), and the MoE skips its own.
        let quantized = self.moe.accepts_quantized();
        // Negative control (digest builds only): the MoE still skips its quantization but the
        // frame keeps the previous layer's rows, so the G2 gate must see a difference.
        #[cfg(feature = "digest")]
        let stale_frame = quantized
            && std::env::var("GLM53F_DEBUG_STALE_MOE_FRAME").as_deref() == Ok("1");
        #[cfg(not(feature = "digest"))]
        let stale_frame = false;
        if quantized && !stale_frame {
            let frame = self.moe.input_frame();
            self.dense.project_bf16_mlp_to_bf16_quantizing_into(
                stream, layer, n as u32, mlp, &mut shared, frame,
            )?;
        } else {
            self.dense
                .project_bf16_mlp_to_bf16(stream, layer, n as u32, mlp, &mut shared, true)?;
        }
        super::capacity::host_mark(9, since);
        capacity_digest!(stream, layer, "shared_bf16", &shared, n * HIDDEN * 2, n);
        let mut ids = view(&self.scratch.ids, n * 8 * 4);
        let mut weights = view(&self.scratch.weights, n * 8 * 4);
        self.router.route(
            stream,
            mlp,
            &self.weights.view(layer, "mlp.gate.weight")?,
            &self.weights.view(layer, "mlp.gate.e_score_correction_bias")?,
            &mut weights,
            &mut ids,
            n,
            true,
        )?;
        super::capacity::host_mark(10, since);
        capacity_digest!(stream, layer, "router_ids", &ids, n * 8 * 4, n);
        capacity_digest!(stream, layer, "router_weights", &weights, n * 8 * 4, n);
        let router = &self.router;
        let mut merge = |routed: &DeviceBuf| -> Result<()> {
            router.merge_bf16(stream, routed, &shared, &mut contribution, n * HIDDEN)
        };
        let active = Active {
            input: mlp,
            input_bf16: true,
            ids: &ids,
            weights: &weights,
            output: Output::ConsumeBf16(&mut merge),
        };
        if quantized {
            self.moe.run_quantized(stream, layer, active)?;
        } else {
            self.moe.run(stream, layer, Some(active))?;
        }
        super::capacity::host_mark(11, since);
        capacity_digest!(stream, layer, "merged_bf16", &self.norm.contribution_bf16(stream, n)?, n * HIDDEN * 2, n);
        super::capacity::host_mark(12, since);
        Ok(())
    }
    /// `wide` computes the trunk head in one GEMM (verify steps); otherwise in the
    /// qualified calls of 8 rows, which keeps extend outputs bitwise unchanged.
    pub(super) fn finish(
        &mut self,
        stream: &Stream,
        last_rows: &[usize],
        wide: bool,
    ) -> Result<Vec<DeviceBuf>> {
        self.check(stream)?;
        if !self.active
            || self.next_layer != MTP_LAYER
            || self.awaiting_attention
            || self.head_done
            || last_rows.len() > self.scratch.logits.bytes() / (VOCAB * 4)
            || last_rows.iter().any(|&row| row >= self.rows)
            || last_rows
                .iter()
                .enumerate()
                .any(|(i, row)| last_rows[..i].contains(row))
        {
            return Err(error(
                "incomplete NN epoch or invalid per-request output rows",
            ));
        }
        let mut outputs = Vec::with_capacity(last_rows.len());
        // GLM-5.3-Flash: collapse the 4 mHC streams by unweighted mean before model.norm.
        if self.rows > 0 {
            let mut mean_h = self.norm.carried_bf16(stream, self.rows)?;
            self.mhc.mean_to(stream, &mut mean_h, self.rows)?;
            let norm_w = self.weights.view(super::GLOBAL_LAYER, "norm.weight")?;
            let norm_out = self.norm.contribution_bf16(stream, self.rows)?;
            self.norm.plain_bf16(stream, self.rows, &mean_h, &norm_w, &norm_out)?;
        }
        if !last_rows.is_empty() {
            let weight = self.weights.view(super::GLOBAL_LAYER, "lm_head.weight")?;
            let count = last_rows.len();
            let mut block = view(&self.scratch.logits, count * VOCAB * 4);
            let _ = wide;
            if last_rows.iter().enumerate().all(|(index, &row)| index == row) {
                // Every verify row is an output row: project contiguous BF16 hidden directly
                // without an intermediate F32 widen -> BF16 narrow round-trip.
                let inputs_bf16 = self.norm.contribution_bf16(stream, count)?;
                self.head
                    .run_rows_bf16(stream, &weight, &inputs_bf16, &mut block, count)?;
            } else {
                for (index, &row) in last_rows.iter().enumerate() {
                    let mut input = DeviceBuf::from_dev_ptr(
                        self.scratch.head_input.ptr_at(index * HIDDEN * 4).cast_mut(),
                        HIDDEN * 4,
                    );
                    self.norm.final_row(stream, self.rows, row, &mut input)?;
                }
                let inputs = view(&self.scratch.head_input, count * HIDDEN * 4);
                self.head.run_rows(stream, &weight, &inputs, &mut block, count)?;
            }
            for index in 0..count {
                outputs.push(DeviceBuf::from_dev_ptr(
                    self.scratch.logits.ptr_at(index * VOCAB * 4).cast_mut(),
                    VOCAB * 4,
                ));
            }
        }
        self.head_done = true;
        // Without the MTP layer the step ends here.
        self.active = self.mtp.is_some();
        Ok(outputs)
    }
    /// Start the MTP layer after the trunk's LM head. `ids` holds each local row's
    /// next token (the row's input token one position later); `dest[i]` names the row
    /// whose next token is this step's greedy output `i` (or is -1), written on the device
    /// from `keys` without a host round trip. The target final hidden of every row is in the
    /// residual stream's normalized output, which this consumes before layer 78 reuses it.
    pub(super) fn mtp_begin(
        &mut self,
        stream: &Stream,
        ids: &[u32],
        dest: &[i32],
        keys: &DeviceBuf,
    ) -> Result<()> {
        self.check(stream)?;
        let n = self.rows;
        let Some(mtp) = self.mtp.as_mut() else {
            return Err(error("the MTP layer is not hosted"));
        };
        if !self.active
            || !self.head_done
            || self.mtp_ready
            || self.awaiting_attention
            || self.next_layer != MTP_LAYER
            || ids.len() != n
            || dest.len() > mtp.max_outputs
            || ids.iter().any(|&t| t as usize >= VOCAB)
            || dest.iter().any(|&row| row >= 0 && row as usize >= n)
        {
            return Err(error("unexpected MTP phase, next ids or output rows"));
        }
        self.mtp_ready = true;
        if n == 0 {
            return Ok(());
        }
        h2d_async(&mut mtp.ids, 0, u32_le_bytes(ids), &mtp.stage, 0, stream).map_err(error)?;
        if !dest.is_empty() {
            h2d_async(
                &mut mtp.dest,
                0,
                i32_le_bytes(dest),
                &mtp.stage,
                mtp.max_rows * 4,
                stream,
            )
            .map_err(error)?;
            glm53f_kernels::glm53f::r4_group_rows::mtp_patch_ids(
                stream,
                &mut mtp.ids,
                keys,
                &mtp.dest,
                dest.len(),
                n,
                VOCAB,
            )
            .map_err(error)?;
        }
        let hidden = self.norm.contribution_bf16(stream, n)?;
        self.mtp_project(stream, n, &hidden)
    }
    /// Start a step of the MTP layer alone (the second draft), after a completed
    /// step: one row per request, `ids` its first draft, `hidden_rows[i]` the index of its
    /// draft row among the last step's draft rows, whose post-norm hidden it reads. Every
    /// rank calls this in the same steps (the layer's MoE is collective), possibly with
    /// no rows; `extend` is the step's collective mode.
    pub(super) fn begin_mtp_only(
        &mut self,
        stream: &Stream,
        ids: &[u32],
        hidden_rows: &[u32],
        extend: bool,
    ) -> Result<()> {
        self.check(stream)?;
        let Some(mtp) = self.mtp.as_mut() else {
            return Err(error("the MTP layer is not hosted"));
        };
        if self.active
            || ids.len() != hidden_rows.len()
            || ids.len() > mtp.max_outputs
            || ids.iter().any(|&t| t as usize >= VOCAB)
            || hidden_rows.iter().any(|&r| r as usize >= mtp.max_outputs)
        {
            return Err(error("MTP-only step refused: active owner, ids or hidden rows"));
        }
        self.moe.set_extend(extend)?;
        self.mhc.set_extend(extend);
        self.moe.begin_last()?;
        let n = ids.len();
        self.rows = n;
        self.next_layer = MTP_LAYER;
        self.awaiting_attention = false;
        self.head_done = true;
        self.mtp_ready = true;
        self.pending_ffn_post = false;
        self.active = true;
        if n == 0 {
            return Ok(());
        }
        h2d_async(&mut mtp.ids, 0, u32_le_bytes(ids), &mtp.stage, 0, stream).map_err(error)?;
        let mut index = view(&mtp.in_index, n * 4);
        h2d_async(
            &mut index,
            0,
            u32_le_bytes(hidden_rows),
            &mtp.stage,
            (mtp.max_rows + 2 * mtp.max_outputs) * 4,
            stream,
        )
        .map_err(error)?;
        let hidden = view(&mtp.hidden_in, n * HIDDEN * 2);
        glm53f_kernels::glm53f::r4_group_rows::embedding_gather(
            stream,
            &mtp.hidden_out,
            &mut view(&hidden, n * HIDDEN * 2),
            &index,
            n,
            mtp.max_outputs,
            HIDDEN * 2,
        )
        .map_err(error)?;
        self.mtp_project(stream, n, &hidden)
    }
    /// Start a chained follow-up MTP pass (Draft 3 immediately after Draft 2 on the same stream)
    /// without a host synchronization: token ids are unpacked on device directly from the previous
    /// pass's greedy `keys` and the post-norm hidden is read in place from `contribution_bf16`.
    pub(super) fn begin_mtp_chained(
        &mut self,
        stream: &Stream,
        count: usize,
        keys: &DeviceBuf,
        extend: bool,
    ) -> Result<()> {
        self.check(stream)?;
        let Some(mtp) = self.mtp.as_mut() else {
            return Err(error("the MTP layer is not hosted"));
        };
        if self.active || count > mtp.max_outputs {
            return Err(error("chained MTP step refused: active owner or row count"));
        }
        self.moe.set_extend(extend)?;
        self.mhc.set_extend(extend);
        self.moe.begin_last()?;
        self.rows = count;
        self.next_layer = MTP_LAYER;
        self.awaiting_attention = false;
        self.head_done = true;
        self.mtp_ready = true;
        self.pending_ffn_post = false;
        self.active = true;
        if count == 0 {
            return Ok(());
        }
        let mut dest = [0i32; HEAD_ROWS];
        for (i, slot) in dest.iter_mut().take(count).enumerate() {
            *slot = i as i32;
        }
        h2d_async(
            &mut mtp.dest,
            0,
            i32_le_bytes(&dest[..count]),
            &mtp.stage,
            mtp.max_rows * 4,
            stream,
        )
        .map_err(error)?;
        glm53f_kernels::glm53f::r4_group_rows::mtp_patch_ids(
            stream,
            &mut mtp.ids,
            keys,
            &mtp.dest,
            count,
            count,
            VOCAB,
        )
        .map_err(error)?;
        let hidden = self.norm.contribution_bf16(stream, count)?;
        self.mtp_project(stream, count, &hidden)
    }
    /// The MTP layer's input stage over `n` rows whose next ids are in the MTP id buffer:
    /// `eh_proj(cat(enorm(embed(ids)), hnorm(hidden)))` into the residual stream, SGLang's
    /// order. `hidden` is `[n, HIDDEN]` BF16 and is read before layer 78 reuses it.
    fn mtp_project(&self, stream: &Stream, n: usize, hidden: &DeviceBuf) -> Result<()> {
        let Some(mtp) = self.mtp.as_ref() else {
            return Err(error("the MTP layer is not hosted"));
        };
        // hnorm(target final hidden) into the second half, then enorm(embedding) into
        // the first: SGLang's cat(enorm(e), hnorm(h)).
        let normed = view(&mtp.normed, n * HIDDEN * 2);
        let halves = [
            (
                view(hidden, n * HIDDEN * 2),
                retained_weights::MTP_HNORM,
                HIDDEN * 2,
            ),
            (
                view(&self.scratch.embedding, n * HIDDEN * 2),
                retained_weights::MTP_ENORM,
                0,
            ),
        ];
        // Negative control of the G-accept gate (digest builds only): cat(h, e).
        #[cfg(feature = "digest")]
        let halves = if super::capacity::mtp_debug_input() == Some("swapped") {
            let [(h, hw, ho), (e, ew, eo)] = halves;
            [(h, hw, eo), (e, ew, ho)]
        } else {
            halves
        };
        for (index, (input, weight, offset)) in halves.into_iter().enumerate() {
            if index == 1 {
                let embedding = self
                    .weights
                    .view(super::GLOBAL_LAYER, "embed_tokens.weight")?;
                glm53f_kernels::glm53f::r4_group_rows::embedding_gather(
                    stream,
                    &embedding,
                    &mut view(&self.scratch.embedding, n * HIDDEN * 2),
                    &mtp.ids,
                    n,
                    VOCAB,
                    HIDDEN * 2,
                )
                .map_err(error)?;
            }
            let weight = self.weights.view(super::GLOBAL_LAYER, weight)?;
            self.norm.plain_bf16(stream, n, &input, &weight, &normed)?;
            unsafe {
                d2d_2d_async(
                    stream,
                    mtp.concat.ptr_at(offset).cast_mut().cast(),
                    2 * HIDDEN * 2,
                    normed.ptr().cast(),
                    HIDDEN * 2,
                    HIDDEN * 2,
                    n,
                )
            }
            .map_err(error)?;
        }
        let carried = self.norm.carried_bf16(stream, n)?;
        let weight = self
            .weights
            .view(super::GLOBAL_LAYER, retained_weights::MTP_EH_PROJ)?;
        mtp.project(stream, &weight, n, &carried)
    }
    /// Finish the MTP layer: `shared_head.norm` and the shared LM head over the output
    /// rows, whose logits are the drafts (one per output, in `last_rows` order).
    pub(super) fn mtp_finish(
        &mut self,
        stream: &Stream,
        last_rows: &[usize],
    ) -> Result<Vec<DeviceBuf>> {
        self.check(stream)?;
        let Some(mtp) = self.mtp.as_ref() else {
            return Err(error("the MTP layer is not hosted"));
        };
        if !self.active
            || !self.mtp_ready
            || self.awaiting_attention
            || self.next_layer != MTP_LAYER + 1
            || last_rows.len() > mtp.max_outputs
            || last_rows.iter().any(|&row| row >= self.rows)
        {
            return Err(error("incomplete MTP layer or invalid draft rows"));
        }
        let mut outputs = Vec::with_capacity(last_rows.len());
        if !last_rows.is_empty() {
            let norm = self
                .weights
                .view(super::GLOBAL_LAYER, retained_weights::MTP_HEAD_NORM)?;
            self.norm.final_norm_with(stream, self.rows, &norm)?;
            let weight = self.weights.view(super::GLOBAL_LAYER, "lm_head.weight")?;
            let count = last_rows.len();
            // Keep each draft row's post-norm hidden: the second draft's input, as
            // vLLM and SGLang recycle it.
            let mut row_ids = [0u32; HEAD_ROWS];
            for (dst, &r) in row_ids.iter_mut().zip(last_rows) {
                *dst = r as u32;
            }
            let mut index = view(&mtp.out_index, count * 4);
            h2d_async(
                &mut index,
                0,
                u32_le_bytes(&row_ids[..count]),
                &mtp.stage,
                (mtp.max_rows + mtp.max_outputs) * 4,
                stream,
            )
            .map_err(error)?;
            glm53f_kernels::glm53f::r4_group_rows::embedding_gather(
                stream,
                &self.norm.contribution_bf16(stream, self.rows)?,
                &mut view(&mtp.hidden_out, count * HIDDEN * 2),
                &index,
                count,
                self.rows,
                HIDDEN * 2,
            )
            .map_err(error)?;
            let inputs_bf16 = view(&mtp.hidden_out, count * HIDDEN * 2);
            let mut block = view(&mtp.logits, count * VOCAB * 4);
            self.head
                .run_rows_bf16(stream, &weight, &inputs_bf16, &mut block, count)?;
            for index in 0..count {
                outputs.push(DeviceBuf::from_dev_ptr(
                    mtp.logits.ptr_at(index * VOCAB * 4).cast_mut(),
                    VOCAB * 4,
                ));
            }
        }
        self.active = false;
        Ok(outputs)
    }
    /// Finish a contiguous `0..count` MTP-only pass directly from `contribution_bf16` without
    /// staging `out_index` or gathering `hidden_out` (used inside chained Draft 2 + Draft 3).
    pub(super) fn mtp_finish_chained(
        &mut self,
        stream: &Stream,
        count: usize,
    ) -> Result<Vec<DeviceBuf>> {
        self.check(stream)?;
        let Some(mtp) = self.mtp.as_ref() else {
            return Err(error("the MTP layer is not hosted"));
        };
        if !self.active
            || !self.mtp_ready
            || self.awaiting_attention
            || self.next_layer != MTP_LAYER + 1
            || count != self.rows
            || count > mtp.max_outputs
        {
            return Err(error("incomplete chained MTP layer or invalid row count"));
        }
        let mut outputs = Vec::with_capacity(count);
        if count > 0 {
            let norm = self
                .weights
                .view(super::GLOBAL_LAYER, retained_weights::MTP_HEAD_NORM)?;
            self.norm.final_norm_with(stream, count, &norm)?;
            let weight = self.weights.view(super::GLOBAL_LAYER, "lm_head.weight")?;
            let inputs_bf16 = self.norm.contribution_bf16(stream, count)?;
            let mut block = view(&mtp.logits, count * VOCAB * 4);
            self.head
                .run_rows_bf16(stream, &weight, &inputs_bf16, &mut block, count)?;
            for index in 0..count {
                outputs.push(DeviceBuf::from_dev_ptr(
                    mtp.logits.ptr_at(index * VOCAB * 4).cast_mut(),
                    VOCAB * 4,
                ));
            }
        }
        self.active = false;
        Ok(outputs)
    }
    /// The complete forward has drained the actual stream before this check.
    /// The verify-step graph entry points of the MoE transport library.
    pub(super) fn verify_graph(&self) -> Option<crate::verify_graph::Api> {
        self.moe.verify_graph()
    }
    pub(super) fn host_state(&self) -> HostState {
        HostState {
            rows: self.rows,
            next_layer: self.next_layer,
            awaiting_attention: self.awaiting_attention,
            head_done: self.head_done,
            mtp_ready: self.mtp_ready,
            active: self.active,
        }
    }
    /// Restage a captured verify step for its replay: the refusals of `begin`,
    /// `mtp_begin` and `mtp_finish` and the bytes their H2D copies read, without device
    /// work. The caller runs this inside `glm53f_kernels::host::stage_only` and then
    /// replays the graph. Leaves `end`, the captured step's final state, under this
    /// `epoch`. Returns the trunk and the MTP logits rows the replay writes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn restage_verify(
        &mut self,
        stream: &Stream,
        epoch: u64,
        token_ids: &[u32],
        mtp_ids: &[u32],
        mtp_dest: &[i32],
        last_rows: &[usize],
        end: HostState,
    ) -> Result<(Vec<DeviceBuf>, Vec<DeviceBuf>)> {
        self.check(stream)?;
        let n = token_ids.len();
        let count = last_rows.len();
        let Some(mtp) = self.mtp.as_mut() else {
            return Err(error("the MTP layer is not hosted"));
        };
        if self.active
            || epoch <= self.epoch
            || n > self.max_rows
            || n != end.rows
            || end.active
            || token_ids.iter().any(|&t| t as usize >= VOCAB)
            || mtp_ids.len() != n
            || mtp_dest.len() > mtp.max_outputs
            || mtp_ids.iter().any(|&t| t as usize >= VOCAB)
            || mtp_dest.iter().any(|&row| row >= 0 && row as usize >= n)
            || count != n
            || count > mtp.max_outputs
            || count > self.scratch.logits.bytes() / (VOCAB * 4)
            // The captured heads widened the batch prefix in one launch.
            || last_rows.iter().enumerate().any(|(index, &row)| index != row || row >= n)
        {
            return Err(error("a replayed verify step differs from its captured form"));
        }
        self.moe.set_extend(false)?;
        // A rank without rows (idle) stages nothing: its steps only join the collectives.
        if n > 0 {
            h2d_async(
                &mut self.scratch.token_ids,
                0,
                u32_le_bytes(token_ids),
                &self.scratch.token_stage,
                0,
                stream,
            )
            .map_err(error)?;
            h2d_async(&mut mtp.ids, 0, u32_le_bytes(mtp_ids), &mtp.stage, 0, stream)
                .map_err(error)?;
            if !mtp_dest.is_empty() {
                h2d_async(
                    &mut mtp.dest,
                    0,
                    i32_le_bytes(mtp_dest),
                    &mtp.stage,
                    mtp.max_rows * 4,
                    stream,
                )
                .map_err(error)?;
            }
            let mut row_ids = [0u32; HEAD_ROWS];
            for (dst, &r) in row_ids.iter_mut().zip(last_rows) {
                *dst = r as u32;
            }
            let mut index = view(&mtp.out_index, count * 4);
            h2d_async(
                &mut index,
                0,
                u32_le_bytes(&row_ids[..count]),
                &mtp.stage,
                (mtp.max_rows + mtp.max_outputs) * 4,
                stream,
            )
            .map_err(error)?;
        }
        let rows_of = |buffer: &DeviceBuf| {
            (0..count)
                .map(|index| DeviceBuf::from_dev_ptr(buffer.ptr_at(index * VOCAB * 4).cast_mut(), VOCAB * 4))
                .collect::<Vec<_>>()
        };
        let outputs = (rows_of(&self.scratch.logits), rows_of(&mtp.logits));
        self.epoch = epoch;
        self.rows = end.rows;
        self.next_layer = end.next_layer;
        self.awaiting_attention = end.awaiting_attention;
        self.head_done = end.head_done;
        self.mtp_ready = end.mtp_ready;
        self.pending_ffn_post = false;
        self.active = end.active;
        Ok(outputs)
    }
    /// Restage a captured MTP-only step for its replay: the refusals of
    /// `begin_mtp_only` and `mtp_finish` and the bytes their H2D copies read, without device
    /// work and without the MoE pass bookkeeping (the pass leaves it where it began). Run
    /// inside `glm53f_kernels::host::stage_only`. Leaves `end`, the captured step's final
    /// state. Returns the draft logits rows the replay writes.
    pub(super) fn restage_mtp_only(
        &mut self,
        stream: &Stream,
        ids: &[u32],
        hidden_rows: &[u32],
        last_rows: &[usize],
        end: HostState,
    ) -> Result<Vec<DeviceBuf>> {
        self.check(stream)?;
        let n = ids.len();
        let Some(mtp) = self.mtp.as_mut() else {
            return Err(error("the MTP layer is not hosted"));
        };
        if self.active
            || n != hidden_rows.len()
            || n > mtp.max_outputs
            || n != end.rows
            || end.active
            || ids.iter().any(|&t| t as usize >= VOCAB)
            || hidden_rows.iter().any(|&r| r as usize >= mtp.max_outputs)
            || last_rows.len() != n
            || last_rows.iter().enumerate().any(|(index, &row)| index != row)
        {
            return Err(error("a replayed MTP-only step differs from its captured form"));
        }
        self.moe.set_extend(false)?;
        if n > 0 {
            h2d_async(&mut mtp.ids, 0, u32_le_bytes(ids), &mtp.stage, 0, stream).map_err(error)?;
            let mut index = view(&mtp.in_index, n * 4);
            h2d_async(
                &mut index,
                0,
                u32_le_bytes(hidden_rows),
                &mtp.stage,
                (mtp.max_rows + 2 * mtp.max_outputs) * 4,
                stream,
            )
            .map_err(error)?;
            let mut row_ids = [0u32; HEAD_ROWS];
            for (dst, &r) in row_ids.iter_mut().zip(last_rows) {
                *dst = r as u32;
            }
            let mut index = view(&mtp.out_index, n * 4);
            h2d_async(
                &mut index,
                0,
                u32_le_bytes(&row_ids[..n]),
                &mtp.stage,
                (mtp.max_rows + mtp.max_outputs) * 4,
                stream,
            )
            .map_err(error)?;
        }
        let outputs = (0..n)
            .map(|index| DeviceBuf::from_dev_ptr(mtp.logits.ptr_at(index * VOCAB * 4).cast_mut(), VOCAB * 4))
            .collect();
        self.rows = end.rows;
        self.next_layer = end.next_layer;
        self.awaiting_attention = end.awaiting_attention;
        self.head_done = end.head_done;
        self.mtp_ready = end.mtp_ready;
        self.pending_ffn_post = false;
        self.active = end.active;
        Ok(outputs)
    }
    /// Restage a captured 2-pass chained MTP graph (Draft 2 + Draft 3) inside `stage_only`.
    pub(super) fn restage_mtp_chain(
        &mut self,
        stream: &Stream,
        ids: &[u32],
        hidden_rows: &[u32],
        end: HostState,
    ) -> Result<()> {
        self.check(stream)?;
        let n = ids.len();
        let Some(mtp) = self.mtp.as_mut() else {
            return Err(error("the MTP layer is not hosted"));
        };
        if self.active
            || n != hidden_rows.len()
            || n > mtp.max_outputs
            || n != end.rows
            || end.active
            || ids.iter().any(|&t| t as usize >= VOCAB)
            || hidden_rows.iter().any(|&r| r as usize >= mtp.max_outputs)
        {
            return Err(error("a replayed chained MTP step differs from its captured form"));
        }
        self.moe.set_extend(false)?;
        if n > 0 {
            h2d_async(&mut mtp.ids, 0, u32_le_bytes(ids), &mtp.stage, 0, stream).map_err(error)?;
            let mut index = view(&mtp.in_index, n * 4);
            h2d_async(
                &mut index,
                0,
                u32_le_bytes(hidden_rows),
                &mtp.stage,
                (mtp.max_rows + 2 * mtp.max_outputs) * 4,
                stream,
            )
            .map_err(error)?;
            let mut dest = [0i32; HEAD_ROWS];
            for (i, slot) in dest.iter_mut().take(n).enumerate() {
                *slot = i as i32;
            }
            h2d_async(
                &mut mtp.dest,
                0,
                i32_le_bytes(&dest[..n]),
                &mtp.stage,
                mtp.max_rows * 4,
                stream,
            )
            .map_err(error)?;
        }
        self.rows = end.rows;
        self.next_layer = end.next_layer;
        self.awaiting_attention = end.awaiting_attention;
        self.head_done = end.head_done;
        self.mtp_ready = end.mtp_ready;
        self.pending_ffn_post = false;
        self.active = end.active;
        Ok(())
    }
    pub(super) fn cold_retirement(&self) -> (u64, u64) {
        self.cold_retirement
    }
    pub(super) fn check_completed(&self) -> Result<()> {
        if self.active || self.next_layer != self.layer_end || self.awaiting_attention {
            return Err(error("incomplete NN sequence at the final drain"));
        }
        self.moe.check_after_drain()
    }
    pub(super) fn poison(&mut self) {
        self.poisoned = true;
    }
    pub(super) fn compact_retirement(&self) -> (u64, u64, u64, u64) {
        self.compact_retirement
    }
}
impl Drop for Layers {
    fn drop(&mut self) {
        let _retain_actual_stream = &self.owner;
        let stream = Stream::from_raw(self.pointer as Raw);
        if self.actor != thread::current().id()
            || self.rank != current_device_index()
            || sync_kernel_writes(&stream, "capacity NN final reader").is_err()
        {
            eprintln!("capacity-nn: unknown final completion; abort with all owners live");
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn active_bundle_requires_exact_files_and_takes_any_install_root() {
        let name = format!(
            "glm53f-capacity-bundle-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(name);
        std::fs::create_dir(&root).unwrap();
        let body = b"CPU identity fixture";
        let image = root.join("libfixture.so");
        std::fs::write(&image, body).unwrap();
        let mut manifest = serde_json::json!({"modules":{"libfixture.so":{
            "bytes":body.len(),"sha256":crate::mtp_head::sha256_hex(body)}}});
        let pin = |value: &serde_json::Value| {
            let bytes = serde_json::to_vec(value).unwrap();
            std::fs::write(root.join("manifest.json"), &bytes).unwrap();
            Bundle {
                directory: root.clone(),
                manifest_sha256: crate::mtp_head::sha256_hex(&bytes),
            }
        };
        let good = pin(&manifest);
        good.verify().unwrap();
        std::fs::write(&image, b"changed").unwrap();
        assert!(good.verify().is_err());
        std::fs::write(&image, body).unwrap();
        let mut wrong = good.clone();
        wrong.manifest_sha256 = "0".repeat(64);
        assert!(wrong.verify().is_err());
        // Dependency roots under /srv (an ordinary install location) do not fail the bundle.
        manifest["ep_cache"] = serde_json::json!("/srv/llm/inferground-kernels/glm53f/deepep");
        pin(&manifest).verify().unwrap();
        manifest.as_object_mut().unwrap().remove("ep_cache");
        manifest["modules"].as_object_mut().unwrap().insert(
            "../outside.so".into(),
            serde_json::json!({"bytes":1,"sha256":"ignored"}),
        );
        assert!(pin(&manifest).verify().is_err());
        #[cfg(unix)]
        {
            manifest["modules"]
                .as_object_mut()
                .unwrap()
                .remove("../outside.so");
            let pin = pin(&manifest);
            std::fs::rename(&image, root.join("actual-bytes")).unwrap();
            std::os::unix::fs::symlink(root.join("actual-bytes"), &image).unwrap();
            assert!(pin.verify().is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}
