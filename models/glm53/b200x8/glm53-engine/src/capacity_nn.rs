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
use glm53_kernels::glm53::elementwise;
use glm53_kernels::host::{DeviceBuf, Stream, current_device_index, d2d_2d_async, d2d_async, h2d_async};
use std::ffi::c_void;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

#[path = "capacity_cold_memory.rs"]
mod cold_memory;
#[path = "capacity_moe_observation.rs"]
mod observation;
#[path = "capacity_retained_weights.rs"]
mod retained_weights;

const MAX_ROWS: usize = crate::serving_batch::MAX_STEP_ROWS;
/// Rows of one batched head GEMM (`glm53_mtp_head_mm`): 32 requests x (1 + 3 drafts). The MTP
/// leaf states its own bound (96 in older leaves); a step of more rows needs the newer leaf.
const HEAD_ROWS: usize = 32 * (1 + crate::serving_batch::MAX_MTP_DRAFTS);
/// Logits rows of one BF16 -> F32 widening launch: the kernel takes at most 4,096 x 6,144
/// values (`glm53_r4_group_widen`), 162 rows of the vocabulary.
const WIDEN_LOGIT_ROWS: usize = 4096 * HIDDEN / VOCAB;
const _: () = assert!(WIDEN_LOGIT_ROWS >= 128);
/// The MTP layer: it runs after the trunk's LM head, over the same plan rows.
pub(super) const MTP_LAYER: u16 = 78;
const HIDDEN: usize = 6144;
const VOCAB: usize = 154880;
const PACKED: usize = 2624;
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
            weights: Vec::with_capacity(79),
            pointer: stream.as_raw() as usize,
            max_rows,
        };
        // The MTP layer 78 runs its own indexer, outside the trunk schedule.
        for layer in 0..if mtp { 79 } else { 78 } {
            if !full_layers.contains(&layer) && layer != MTP_LAYER {
                value.weights.push(None);
                continue;
            }
            let wk =
                f.resident_fp8_f32(layer, "self_attn.indexer.wk.weight", 128, HIDDEN as u32)?;
            let gate = f.resident_view(layer, "self_attn.indexer.weights_proj.weight")?;
            if gate.bytes() != 32 * HIDDEN * 2 {
                return Err(error("indexer gate checkpoint extent changed"));
            }
            let merged = alloc(160 * HIDDEN * 2)?;
            let mut first = view(&merged, 128 * HIDDEN * 2);
            let gamma = f.resident_bf16_f32(layer, "self_attn.indexer.k_norm.weight", 128)?;
            let beta = f.resident_bf16_f32(layer, "self_attn.indexer.k_norm.bias", 128)?;
            let prepared = (|| {
                elementwise::narrow_f32_bf16_device(stream, &wk, &mut first, 128 * HIDDEN)
                    .map_err(error)?;
                unsafe {
                    d2d_async(
                        stream,
                        merged.ptr_at(first.bytes()).cast_mut().cast(),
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
                module.symbol(b"glm53_mtp_capacity_rows\0")?,
            )
        };
        if unsafe { capacity() } < max_rows as i32 {
            return Err(error("MTP projection row capacity is too small"));
        }
        // The batched head takes 96 rows unless the leaf says otherwise (newer leaves: 128 rows for
        // three drafts).
        let head_rows = match module.symbol(b"glm53_mtp_head_rows\0") {
            Ok(raw) => unsafe { std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(raw)() },
            Err(_) => 96,
        };
        if head_rows < max_outputs as i32 {
            return Err(error("MTP leaf head row capacity is too small for the draft count"));
        }
        let open = unsafe { std::mem::transmute::<Raw, EhOpen>(module.symbol(b"glm53_mtp_open\0")?) };
        let eh_proj =
            unsafe { std::mem::transmute::<Raw, EhProj>(module.symbol(b"glm53_mtp_eh_proj\0")?) };
        let close =
            unsafe { std::mem::transmute::<Raw, Close>(module.symbol(b"glm53_mtp_close\0")?) };
        let head_mm =
            unsafe { std::mem::transmute::<Raw, HeadMm>(module.symbol(b"glm53_mtp_head_mm\0")?) };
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
            qa: alloc(max_rows * 2048 * 2)?,
            latent: alloc(max_rows * 512 * 2)?,
            query: alloc(max_rows * 64 * 256 * 2)?,
            kv: alloc(max_rows * 576 * 2)?,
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
    pub key_and_gates: DeviceBuf,
    pub gamma: &'a DeviceBuf,
    pub beta: &'a DeviceBuf,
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
    observe_moe_boundary: bool,
    /// Verify passes fork the shared MLP onto the dense owner's shared stream.
    verify_shared_overlap: bool,
    /// Debug only (`GLM53_DEBUG_MOE_LAYER_EVENTS`): the timing bracket of one layer's MLP half.
    layer_events: Option<crate::debug_moe_layer_events::LayerEvents>,
    /// Debug only (`GLM53_DEBUG_MOE_EXTEND_EVENTS`): the timing brackets of every routed trunk
    /// layer's MLP half in extend passes.
    extend_events: Option<crate::debug_moe_layer_events::ExtendEvents>,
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
        if glm53_kernels::is_stub_build() {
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
        if f.cfg.layers != 78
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
        if std::env::var_os("GLM53_R5_NATIVE_PREFILL_MOE_DIR").as_deref()
            != Some(bundles.prefill.directory.as_os_str())
            || !crate::r5_native_moe::bf16_input_requested()?
        {
            return Err(error(
                "explicit normal-transport prefill bundle and BF16 MoE input are required",
            ));
        }
        if full_layers.len() != 21
            || full_layers.first() != Some(&0)
            || full_layers.last().is_none_or(|&layer| layer >= 78)
            || full_layers.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(error(
                "capacity full/shared schedule must come from the complete checkpoint",
            ));
        }
        super::capacity_worker::startup_mark("nn_checked");
        let eps = f.cfg.eps;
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
                let mut roles = vec![
                    (
                        Role::QkvA,
                        vec![
                            "self_attn.q_a_proj.weight",
                            "self_attn.kv_a_proj_with_mqa.weight",
                        ],
                    ),
                    (Role::QueryB, vec!["self_attn.q_b_proj.weight"]),
                    (Role::AttentionOut, vec!["self_attn.o_proj.weight"]),
                    (Role::GateUp, vec![gate.as_str(), up.as_str()]),
                    (Role::Down, vec![down.as_str()]),
                ];
                if full_layers.contains(&layer) || layer == MTP_LAYER {
                    roles.push((Role::IndexQuery, vec!["self_attn.indexer.wq_b.weight"]));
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
                    dense.pack(&stream, layer, role, &inputs)?;
                }
            }
        }
        super::capacity_worker::startup_mark("dense_packed");
        let index = {
            let stream = owner.lock().map_err(error)?;
            IndexLinear::open(&bundles.head, &stream, &f, full_layers, max_rows, mtp)?
        };
        let head = r5_native_head::Runtime::open(&bundles.head.directory, owner.clone())?;
        let router = r5_native_router::Runtime::open_capacity(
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
        // A MoE bundle that asks for the combine overlap needs the prefill bundle's
        // quantize-only and GEMM-only entries in the dense owner.
        // Process-wide DeepGEMM PDL, set before the first forward pass.
        if moe.deepgemm_pdl_requested() {
            dense.enable_deepgemm_pdl(&bundles.prefill.directory)?;
            eprintln!("GLM53_R10G_DEEPGEMM_PDL rank={rank} enabled=1");
        }
        if moe.combine_overlap_requested() {
            dense.configure_combine_overlap(&bundles.prefill.directory)?;
            eprintln!(
                "GLM53_R10C_COMBINE_OVERLAP rank={rank} combine_sms={}",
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
            dense.prepare_mega_shared(&stream, &bundles.prefill.directory, 3..78)?;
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
        let before = glm53_kernels::host::device_memory_info().map_err(error)?.0;
        let retired = cold_memory::retire_unused(&mut f.streamed)?;
        let after = glm53_kernels::host::device_memory_info().map_err(error)?.0;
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
        let before_raw_retirement = glm53_kernels::host::device_memory_info().map_err(error)?.0;
        drop(f);
        let after_raw_retirement = glm53_kernels::host::device_memory_info().map_err(error)?.0;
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
                Ok([
                    retained.view(layer, "self_attn.q_a_layernorm.weight")?,
                    retained.view(layer, "self_attn.kv_a_layernorm.weight")?,
                ])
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
            head: retained.view(super::GLOBAL_LAYER, "model.norm.weight")?,
        };
        let norm = r5_native_qkv_norm::Runtime::open_capacity(
            &bundles.norm.directory,
            owner.clone(),
            weights,
            eps,
            Some(residual),
            max_rows,
        )?;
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
        let observe_moe_boundary = observation::requested()?;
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
            observe_moe_boundary,
            verify_shared_overlap: false,
            layer_events,
            extend_events,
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
            || glm53_kernels::CaptureGuard::refuses(stream).map_err(error)?
        {
            return Err(error("foreign, captured or poisoned NN owner"));
        }
        Ok(())
    }
    pub(super) fn begin(
        &mut self,
        stream: &Stream,
        epoch: u64,
        token_ids: &[u32],
        extend: bool,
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
        self.rows = token_ids.len();
        self.next_layer = 0;
        self.awaiting_attention = false;
        self.head_done = false;
        self.mtp_ready = false;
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
        let ids: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        h2d_async(&mut self.scratch.token_ids, 0, &ids, &self.scratch.token_stage, 0, stream)
            .map_err(error)?;
        glm53_kernels::glm53::r4_group_rows::embedding_gather(
            stream,
            &embedding,
            &mut view(&self.scratch.embedding, self.rows * HIDDEN * 2),
            &self.scratch.token_ids,
            self.rows,
            VOCAB,
            HIDDEN * 2,
        )
        .map_err(error)?;
        r5_widen_on_decode_stream(
            stream,
            &view(&self.scratch.embedding, self.rows * HIDDEN * 2),
            &mut view(&self.scratch.embedding_f32, self.rows * HIDDEN * 4),
            self.rows * HIDDEN,
        )
        .map_err(error)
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
        let kv = view(&self.scratch.kv, n * 576 * 2);
        let latent = view(&self.scratch.latent, n * 512 * 2);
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
        let input = if layer == MTP_LAYER {
            // The MTP residual stream starts from its eh_proj output (`mtp_begin`).
            self.norm.start_bf16(stream, layer, n)?
        } else {
            self.norm.before_layer_bf16(
                stream,
                layer,
                n,
                &view(&self.scratch.embedding_f32, n * HIDDEN * 4),
            )?
        };
        capacity_digest!(stream, layer, "layer_input", &input, n * HIDDEN * 2, n);
        super::capacity::host_mark(13, &mut since);
        let packed = view(&self.scratch.packed, n * PACKED * 2);
        self.dense
            .project_capacity_bf16_to(stream, layer, Role::QkvA, n, &input, &packed)?;
        capacity_digest!(stream, layer, "qkv_a", &packed, n * PACKED * 2, n);
        super::capacity::host_mark(14, &mut since);
        let mut qa = view(&self.scratch.qa, n * 2048 * 2);
        self.norm.qkv(
            stream,
            layer,
            n,
            &packed,
            &mut qa,
            &mut view(&latent, latent.bytes()),
            true,
        )?;
        capacity_digest!(stream, layer, "q_a", &qa, n * 2048 * 2, n);
        capacity_digest!(stream, layer, "latent", &latent, n * 512 * 2, n);
        super::capacity::host_mark(15, &mut since);
        self.dense
            .project_capacity_bf16_to(stream, layer, Role::QueryB, n, &qa, &query)?;
        capacity_digest!(stream, layer, "query", &query, n * 64 * 256 * 2, n);
        super::capacity::host_mark(16, &mut since);
        // Exact strided split: one strided CUDA D2D copy of every row's 576-wide KV
        // segment, byte-identical to the former per-row copies, no arithmetic.
        unsafe {
            d2d_2d_async(
                stream,
                kv.ptr_at(0).cast_mut().cast(),
                576 * 2,
                packed.ptr_at(2048 * 2).cast(),
                PACKED * 2,
                576 * 2,
                n,
            )
        }
        .map_err(error)?;
        capacity_digest!(stream, layer, "kv", &kv, n * 576 * 2, n);
        super::capacity::host_mark(17, &mut since);
        let key = view(&self.scratch.index_key, n * 160 * 2);
        let index = if let Some((gamma, beta)) = self.index.run(stream, layer, n, &input, &key)? {
            let iq = view(&self.scratch.index_query, n * 4096 * 2);
            self.dense
                .project_capacity_bf16_to(stream, layer, Role::IndexQuery, n, &qa, &iq)?;
            capacity_digest!(stream, layer, "index_key", &key, n * 160 * 2, n);
            capacity_digest!(stream, layer, "index_query", &iq, n * 4096 * 2, n);
            Some(IndexProjection {
                query: iq,
                key_and_gates: key,
                gamma,
                beta,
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
            self.dense.project_attention_contribution(
                stream,
                layer,
                n as u32,
                attention,
                &contribution,
                true,
            )?;
            super::capacity::host_mark(7, &mut since);
            capacity_digest!(stream, layer, "attention_contribution", &contribution, n * HIDDEN * 2, n);
            let mlp = self.norm.after_attention_bf16(stream, layer, n)?;
            super::capacity::host_mark(8, &mut since);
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
    /// `GLM53_MEGA_MOE_EXTEND`), `n` live rows (none on an idle rank, which still runs it with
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
    /// Debug only (`GLM53_DEBUG_MEGA_COMPARE`): after the release path of an extend layer,
    /// Mega MoE on the rows staged before it, compared with the release contribution.
    fn mega_compare(&mut self, stream: &Stream, layer: u16) -> Result<()> {
        let (rows, call, staged) = self.moe.mega_probe_staged()?;
        self.mega_route(stream, layer, rows, call, &staged)?;
        let shared = self.dense.mega_shared(layer)?;
        let release = if rows == 0 { view(&self.scratch.shared, 0) } else { self.norm.contribution_bf16(stream, rows)? };
        self.moe.mega_probe_run(stream, layer, &release, shared)
    }
    /// Debug only (`GLM53_DEBUG_MOE_LAYER_EVENTS`, `GLM53_DEBUG_MOE_EXTEND_EVENTS`): after the
    /// final wait of a step, read the bracketed times (`graph`: 0 eager, 1 captured, 2
    /// replayed).
    pub(super) fn take_layer_events(&mut self, graph: u8, rows: usize, extend: bool) -> Result<()> {
        if let Some(events) = self.layer_events.as_mut() {
            events.take(graph, rows, extend)?;
        }
        if let Some(events) = self.extend_events.as_mut() {
            events.take(self.epoch, rows, extend)?;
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
            self.dense
                .project_bf16_mlp_to_bf16(stream, layer, n as u32, mlp, &mut contribution, true)?;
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
            && std::env::var("GLM53_DEBUG_STALE_MOE_FRAME").as_deref() == Ok("1");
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
        // The MTP layer reads every row's final hidden, output or not.
        if last_rows.is_empty() && self.mtp.is_some() && self.rows > 0 {
            self.norm.final_norm(stream, self.rows)?;
        }
        if !last_rows.is_empty() {
            self.norm.final_norm(stream, self.rows)?;
            let weight = self.weights.view(super::GLOBAL_LAYER, "lm_head.weight")?;
            let count = last_rows.len();
            if last_rows.iter().enumerate().all(|(index, &row)| index == row) {
                // Every verify row is an output row: the batch prefix widens in one launch
                // instead of one launch per row, byte for byte the same values.
                let mut inputs = view(&self.scratch.head_input, count * HIDDEN * 4);
                self.norm.final_rows(stream, self.rows, count, &mut inputs)?;
            } else {
                for (index, &row) in last_rows.iter().enumerate() {
                    let mut input = DeviceBuf::from_dev_ptr(
                        self.scratch.head_input.ptr_at(index * HIDDEN * 4).cast_mut(),
                        HIDDEN * 4,
                    );
                    self.norm.final_row(stream, self.rows, row, &mut input)?;
                }
            }
            let inputs = view(&self.scratch.head_input, count * HIDDEN * 4);
            let mut block = view(&self.scratch.logits, count * VOCAB * 4);
            match self.mtp.as_ref().filter(|_| wide) {
                Some(mtp) => mtp.head(stream, &weight, &inputs, &mut block, count)?,
                None => self.head.run_rows(stream, &weight, &inputs, &mut block, count)?,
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
        let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        h2d_async(&mut mtp.ids, 0, &bytes, &mtp.stage, 0, stream).map_err(error)?;
        if !dest.is_empty() {
            let bytes: Vec<u8> = dest.iter().flat_map(|t| t.to_le_bytes()).collect();
            h2d_async(&mut mtp.dest, 0, &bytes, &mtp.stage, mtp.max_rows * 4, stream)
                .map_err(error)?;
            glm53_kernels::glm53::r4_group_rows::mtp_patch_ids(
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
        self.moe.begin_last()?;
        let n = ids.len();
        self.rows = n;
        self.next_layer = MTP_LAYER;
        self.awaiting_attention = false;
        self.head_done = true;
        self.mtp_ready = true;
        self.active = true;
        if n == 0 {
            return Ok(());
        }
        let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        h2d_async(&mut mtp.ids, 0, &bytes, &mtp.stage, 0, stream).map_err(error)?;
        let bytes: Vec<u8> = hidden_rows.iter().flat_map(|t| t.to_le_bytes()).collect();
        let mut index = view(&mtp.in_index, n * 4);
        h2d_async(&mut index, 0, &bytes, &mtp.stage, (mtp.max_rows + 2 * mtp.max_outputs) * 4, stream)
            .map_err(error)?;
        let hidden = view(&mtp.hidden_in, n * HIDDEN * 2);
        glm53_kernels::glm53::r4_group_rows::embedding_gather(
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
                glm53_kernels::glm53::r4_group_rows::embedding_gather(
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
            let rows: Vec<u8> = last_rows.iter().flat_map(|&r| (r as u32).to_le_bytes()).collect();
            let mut index = view(&mtp.out_index, count * 4);
            h2d_async(&mut index, 0, &rows, &mtp.stage, (mtp.max_rows + mtp.max_outputs) * 4, stream)
                .map_err(error)?;
            glm53_kernels::glm53::r4_group_rows::embedding_gather(
                stream,
                &self.norm.contribution_bf16(stream, self.rows)?,
                &mut view(&mtp.hidden_out, count * HIDDEN * 2),
                &index,
                count,
                self.rows,
                HIDDEN * 2,
            )
            .map_err(error)?;
            // The head input is those gathered BF16 rows widened in one launch,
            // byte for byte what one `final_row` launch per draft row wrote.
            r5_widen_on_decode_stream(
                stream,
                &view(&mtp.hidden_out, count * HIDDEN * 2),
                &mut view(&self.scratch.head_input, count * HIDDEN * 4),
                count * HIDDEN,
            )
            .map_err(error)?;
            let inputs = view(&self.scratch.head_input, count * HIDDEN * 4);
            let mut block = view(&mtp.logits, count * VOCAB * 4);
            // The draft head never feeds a target row, so it always takes one GEMM.
            mtp.head(stream, &weight, &inputs, &mut block, count)?;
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
    /// work. The caller runs this inside `glm53_kernels::host::stage_only` and then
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
            let ids: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
            h2d_async(&mut self.scratch.token_ids, 0, &ids, &self.scratch.token_stage, 0, stream)
                .map_err(error)?;
            let bytes: Vec<u8> = mtp_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
            h2d_async(&mut mtp.ids, 0, &bytes, &mtp.stage, 0, stream).map_err(error)?;
            if !mtp_dest.is_empty() {
                let bytes: Vec<u8> = mtp_dest.iter().flat_map(|t| t.to_le_bytes()).collect();
                h2d_async(&mut mtp.dest, 0, &bytes, &mtp.stage, mtp.max_rows * 4, stream)
                    .map_err(error)?;
            }
            let rows: Vec<u8> = last_rows.iter().flat_map(|&r| (r as u32).to_le_bytes()).collect();
            let mut index = view(&mtp.out_index, count * 4);
            h2d_async(&mut index, 0, &rows, &mtp.stage, (mtp.max_rows + mtp.max_outputs) * 4, stream)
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
        self.active = end.active;
        Ok(outputs)
    }
    /// Restage a captured MTP-only step for its replay: the refusals of
    /// `begin_mtp_only` and `mtp_finish` and the bytes their H2D copies read, without device
    /// work and without the MoE pass bookkeeping (the pass leaves it where it began). Run
    /// inside `glm53_kernels::host::stage_only`. Leaves `end`, the captured step's final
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
            let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
            h2d_async(&mut mtp.ids, 0, &bytes, &mtp.stage, 0, stream).map_err(error)?;
            let bytes: Vec<u8> = hidden_rows.iter().flat_map(|t| t.to_le_bytes()).collect();
            let mut index = view(&mtp.in_index, n * 4);
            h2d_async(&mut index, 0, &bytes, &mtp.stage, (mtp.max_rows + 2 * mtp.max_outputs) * 4, stream)
                .map_err(error)?;
            let rows: Vec<u8> = last_rows.iter().flat_map(|&r| (r as u32).to_le_bytes()).collect();
            let mut index = view(&mtp.out_index, n * 4);
            h2d_async(&mut index, 0, &rows, &mtp.stage, (mtp.max_rows + mtp.max_outputs) * 4, stream)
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
        self.active = end.active;
        Ok(outputs)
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
            "glm53-capacity-bundle-{}-{}",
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
        manifest["ep_cache"] = serde_json::json!("/srv/llm/inferground-kernels/glm53/deepep");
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
