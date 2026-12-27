//! Real resident NN layers for the independent, bounded capacity bring-up path.
//! Attention storage and request ownership remain in their single serving owners.
use super::{
    EagerForwardDevice, HostBytes, r5_native_head, r5_native_qkv_norm, r5_native_router,
    r5_widen_on_decode_stream, sync_kernel_writes,
};
use super::capacity::dfly;
use crate::r4_qualified_library::{Identity, Module};
use crate::r5_native_dense::{Bf16Input, Input, Role, Runtime as Dense};
use crate::r5_native_moe::{Active, COOKIE_BYTES, Output, Runtime as Moe};
use crate::{Error, Result};
use hy4f_kernels::hy4f::elementwise;
use hy4f_kernels::host::{DeviceBuf, Stream, current_device_index, d2d_2d_async, d2d_async, h2d_async};
use std::ffi::c_void;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

#[path = "capacity_engram.rs"]
pub(crate) mod engram;
#[path = "capacity_cold_memory.rs"]
mod cold_memory;
#[path = "capacity_index_dump.rs"]
pub(crate) mod index_dump;
#[path = "capacity_layer_dump.rs"]
mod layer_dump;
#[path = "capacity_moe_observation.rs"]
mod observation;
#[path = "capacity_retained_weights.rs"]
mod retained_weights;

const MAX_ROWS: usize = crate::serving_batch::MAX_STEP_ROWS;
/// Rows of one batched head GEMM (`hy4f_mtp_head_mm`): 32 requests x (1 + 3 drafts). The MTP
/// leaf states its own bound (96 in older leaves); a step of more rows needs the newer leaf.
const HEAD_ROWS: usize = 32 * (1 + crate::serving_batch::MAX_MTP_DRAFTS);
/// Logits rows of one BF16 -> F32 widening launch.
const WIDEN_LOGIT_ROWS: usize = 4096 * HIDDEN / VOCAB;
const _: () = assert!(WIDEN_LOGIT_ROWS >= 64);
/// The trunk's layers, from the model contract (Hy4f: 0..=41); the capacity path's layer bound.
pub(super) const TRUNK_LAYERS: u16 = crate::hy4f_contract::LAYERS as u16;
/// Legacy MTP layer index (Hy4f uses DFly2, never MTP).
pub(super) const MTP_LAYER: u16 = TRUNK_LAYERS;
const HIDDEN: usize = crate::hy4f_contract::HIDDEN;
const VOCAB: usize = crate::hy4f_contract::VOCAB;
const QA_WIDTH: usize = crate::hy4f_contract::Q_LORA_RANK as usize;
const PACKED: usize = QA_WIDTH + crate::hy4f_contract::KV_LORA_RANK as usize + crate::hy4f_contract::ROPE_DIM as usize;
const TOP_K: usize = crate::hy4f_contract::TOP_K as usize;
const LATENT: usize = crate::hy4f_contract::ROUTED_EXPERT_HIDDEN as usize;
/// Debug switch (0 or 1; absent is 0), for an A/B on one binary: 1 runs a shared expert the revert
/// table serves at BF16 before the router, its GEMMs on every SM, and lets the MoE quantize its own
/// rows, instead of beside the MoE combine. The two give the same bits; the overlap is shorter.
pub(super) const SHARED_BF16_SERIAL: &str = "HY4F_DEBUG_SHARED_BF16_SERIAL";
/// The SMs of one B200 (this hardware profile's device).
const B200_SMS: i32 = 148;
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
/// The resident slot `name` of `layer` as the checkpoint's BF16 `[n, k]` with its shape: planned
/// BF16 and exactly `2 n k` bytes, refused by name otherwise (a cast FP8 slot is half as long and
/// is planned F8E4M3). The projections the revert table serves at BF16 (`weights::BF16_REVERT`) are
/// read this way.
fn bf16_slot(f: &EagerForwardDevice, layer: u16, name: &str) -> Result<(DeviceBuf, usize, usize)> {
    let slot = f.resident_slot(layer, name)?;
    let shape = f
        .shapes
        .get(&slot.name)
        .ok_or_else(|| error(format!("layer {layer} {name}: no checkpoint shape")))?;
    let (n, k) = (shape.out_dim as usize, shape.in_dim as usize);
    let buffer = f.resident_view(layer, name)?;
    if f.shapes.dtype(&slot.name) != Some(&crate::weights::Dtype::BF16) || buffer.bytes() != n * k * 2 {
        return Err(error(format!(
            "layer {layer} {name}: planned {:?} in {} B, the checkpoint's BF16 [{n}, {k}] needs {} B",
            f.shapes.dtype(&slot.name),
            buffer.bytes(),
            n * k * 2
        )));
    }
    Ok((buffer, n, k))
}

/// The layer dump (format 4): the two BF16 operands of `moe_merge_bf16`, from inside the MoE's merge consumer
/// (where the layers' other owners are borrowed): the routed experts' combined output and the
/// shared expert's output, both complete on `stream` there.
#[cold]
fn dump_merge_operands(
    dump: &mut Option<layer_dump::Dump>,
    stream: &Stream,
    layer: u16,
    routed: &DeviceBuf,
    shared: &DeviceBuf,
) -> Result<()> {
    let dump = dump.as_mut().ok_or_else(|| error("a layer dump flag without its dump"))?;
    dump.capture(stream, Some(layer), layer_dump::Point::RoutedOut, routed)?;
    dump.capture(stream, Some(layer), layer_dump::Point::SharedOut, shared)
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
    /// The P3 stage A kernels (`r5_native_stage_a`): the output gate's sigmoid-mul and,
    /// once its runtime is wired, the iHC.
    pub stage_a: Bundle,
    /// The hpc iHC kernel group (`r5_ihc_hpc`, `[scheduler] ihc_hpc`): with a directory, the iHC
    /// runs on hpc-ops' pre, fused post_pre and head instead of the stage A pre and post (another
    /// reduction order: the outputs change); `None` (the default), the stage A kernels.
    pub ihc_hpc: Option<std::path::PathBuf>,
}
struct IndexWeight {
    token_key_proj: DeviceBuf,
    head_weight_proj: DeviceBuf,
    /// `[128]` BF16 `token_key_norm.weight`.
    token_key_norm: DeviceBuf,
    /// `[128, 128]` F32 `key_value_projection.weight`.
    w_val: DeviceBuf,
    /// `[128, 128]` F32 `key_gate_projection.weight`.
    w_gate: DeviceBuf,
    /// `[4, 128]` F32 `intra_group_ape`.
    ape: DeviceBuf,
    /// `[128]` F32 `key_norm.weight`.
    key_norm: DeviceBuf,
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
    /// With `batch_invariant` on: DeepGEMM's deterministic BF16 GEMM (n 160, BF16 out), the variant
    /// measured invariant in the rows on one GPU; off, the derivation's cuBLAS call.
    bf16: Option<super::r5_native_bf16::Bf16Gemm>,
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
            weights: Vec::with_capacity(usize::from(TRUNK_LAYERS)),
            pointer: stream.as_raw() as usize,
            max_rows,
            bf16: Some(super::r5_native_bf16::Bf16Gemm::open(
                &bundle.directory,
                &manifest["modules"],
                max_rows,
            )?),
        };
        let _ = mtp;
        for layer in 0..TRUNK_LAYERS {
            if !full_layers.contains(&layer) {
                value.weights.push(None);
                continue;
            }
            let (tk_src, tk_n, tk_k) = bf16_slot(
                f,
                layer,
                "self_attn.compressed_indexer.token_key_projection.weight",
            )?;
            let (hw_src, hw_n, hw_k) = bf16_slot(
                f,
                layer,
                "self_attn.compressed_indexer.head_weight_projection.weight",
            )?;
            if (tk_n, tk_k) != (128, HIDDEN) || (hw_n, hw_k) != (16, HIDDEN) {
                return Err(error(format!(
                    "layer {layer} compressed_indexer projections [{tk_n},{tk_k}]/[{hw_n},{hw_k}] mismatch"
                )));
            }
            let token_key_proj = alloc(128 * HIDDEN * 2)?;
            let head_weight_proj = alloc(16 * HIDDEN * 2)?;
            let tkn_src = f.resident_view(layer, "self_attn.compressed_indexer.token_key_norm.weight")?;
            let wv_src = f.resident_view(layer, "self_attn.compressed_indexer.key_value_projection.weight")?;
            let wg_src = f.resident_view(layer, "self_attn.compressed_indexer.key_gate_projection.weight")?;
            let ape_src = f.resident_view(layer, "self_attn.compressed_indexer.intra_group_ape")?;
            let kn_src = f.resident_view(layer, "self_attn.compressed_indexer.key_norm.weight")?;
            if tkn_src.bytes() != 128 * 2
                || wv_src.bytes() != 128 * 128 * 4
                || wg_src.bytes() != 128 * 128 * 4
                || ape_src.bytes() != 4 * 128 * 4
                || kn_src.bytes() != 128 * 4
            {
                return Err(error(format!("layer {layer} compressed_indexer parameter extents mismatch")));
            }
            let token_key_norm = alloc(128 * 2)?;
            let w_val = alloc(128 * 128 * 4)?;
            let w_gate = alloc(128 * 128 * 4)?;
            let ape = alloc(4 * 128 * 4)?;
            let key_norm = alloc(128 * 4)?;
            let prepared = (|| {
                unsafe { d2d_async(stream, raw(&token_key_proj), raw(&tk_src), tk_src.bytes()) }.map_err(error)?;
                unsafe { d2d_async(stream, raw(&head_weight_proj), raw(&hw_src), hw_src.bytes()) }.map_err(error)?;
                unsafe { d2d_async(stream, raw(&token_key_norm), raw(&tkn_src), tkn_src.bytes()) }.map_err(error)?;
                unsafe { d2d_async(stream, raw(&w_val), raw(&wv_src), wv_src.bytes()) }.map_err(error)?;
                unsafe { d2d_async(stream, raw(&w_gate), raw(&wg_src), wg_src.bytes()) }.map_err(error)?;
                unsafe { d2d_async(stream, raw(&ape), raw(&ape_src), ape_src.bytes()) }.map_err(error)?;
                unsafe { d2d_async(stream, raw(&key_norm), raw(&kn_src), kn_src.bytes()) }.map_err(error)
            })();
            if sync_kernel_writes(stream, "capacity compressed_indexer weight preparation").is_err() {
                eprintln!("capacity-nn: unknown cold preparation; abort with all owners live");
                std::process::abort();
            }
            prepared?;
            value.weights.push(Some(IndexWeight {
                token_key_proj,
                head_weight_proj,
                token_key_norm,
                w_val,
                w_gate,
                ape,
                key_norm,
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
    ) -> Result<Option<&IndexWeight>> {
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
            || output.bytes() < rows * 144 * 2
        {
            return Err(error("indexer input, row count or actual stream changed"));
        }
        let bf16 = self
            .bf16
            .as_ref()
            .ok_or_else(|| error("compressed_indexer requires libhy4f_bf16.so"))?;
        // First [rows, 128] BF16: raw token keys; next [rows, 16] BF16: raw head weights.
        bf16.gemm_bf16(stream, raw(input), raw(&weight.token_key_proj), raw(output), rows, 128, HIDDEN)?;
        bf16.gemm_bf16(
            stream,
            raw(input),
            raw(&weight.head_weight_proj),
            output.ptr_at(rows * 128 * 2).cast_mut().cast(),
            rows,
            16,
            HIDDEN,
        )?;
        Ok(Some(weight))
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
                module.symbol(b"hy4f_mtp_capacity_rows\0")?,
            )
        };
        if unsafe { capacity() } < max_rows as i32 {
            return Err(error("MTP projection row capacity is too small"));
        }
        // The batched head takes 96 rows unless the leaf says otherwise (newer leaves: 128 rows for
        // three drafts).
        let head_rows = match module.symbol(b"hy4f_mtp_head_rows\0") {
            Ok(raw) => unsafe { std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(raw)() },
            Err(_) => 96,
        };
        if head_rows < max_outputs as i32 {
            return Err(error("MTP leaf head row capacity is too small for the draft count"));
        }
        let open = unsafe { std::mem::transmute::<Raw, EhOpen>(module.symbol(b"hy4f_mtp_open\0")?) };
        let eh_proj =
            unsafe { std::mem::transmute::<Raw, EhProj>(module.symbol(b"hy4f_mtp_eh_proj\0")?) };
        let close =
            unsafe { std::mem::transmute::<Raw, Close>(module.symbol(b"hy4f_mtp_close\0")?) };
        let head_mm =
            unsafe { std::mem::transmute::<Raw, HeadMm>(module.symbol(b"hy4f_mtp_head_mm\0")?) };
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

/// The DFly2 draft's NN state: W1's shared vectors and the draft pass's workspace. The draft
/// layers' banks, norms and sinks live in the dense, norm, projection and decoder owners at
/// keys `DFLY_FIRST_KEY..` (W1 packs them); the draft reuses the step scratch, the residual
/// buffers and the trunk head, all idle once the target step is complete.
pub(super) struct DflyNn {
    weights: dfly::w1::DflyWeights,
    /// The trunk head rows' final hidden of the last target step, head order,
    /// `[max_outputs, HIDDEN]` BF16 (the lm_head input).
    target_hidden: DeviceBuf,
    /// Rows `target_hidden` holds this step.
    target_rows: usize,
    max_outputs: usize,
    max_requests: usize,
    /// Rows of every draft block: K + 1 (the bonus token and K mask tokens).
    block: usize,
    /// `[max_requests, HIDDEN]` BF16 each: block row 0 (the bonus embedding), the fusion's
    /// output, the gathered hidden, one normalized half, the correction delta and the corrected
    /// hidden.
    e0: DeviceBuf,
    fused: DeviceBuf,
    hidden: DeviceBuf,
    normed: DeviceBuf,
    delta: DeviceBuf,
    corrected: DeviceBuf,
    /// `[max_requests, 2 * HIDDEN]` BF16: the fusion's and the correction's concatenated input.
    concat: DeviceBuf,
    /// The head's F32 input rows and logits, `[max_requests, HIDDEN]` and `[max_requests, VOCAB]`.
    head_input: DeviceBuf,
    logits: DeviceBuf,
    /// Device u32 / i32 of the draft pass: the previous token per request, each request's head
    /// row, and the identity row map of the greedy-key patch.
    ids: DeviceBuf,
    sources: DeviceBuf,
    dest: DeviceBuf,
    /// Pinned: ids, sources, dest.
    stage: DeviceBuf,
    pass: Option<DflyPass>,
}
/// The draft pass in progress: its rows (`requests * block`), the next draft layer and whether
/// that layer waits for its attention.
#[derive(Clone, Copy, Debug)]
struct DflyPass {
    rows: usize,
    requests: usize,
    next: usize,
    awaiting_attention: bool,
    /// `dfly_final_norm` ran: the residual stream holds the draft's final hidden.
    final_normed: bool,
}
/// The draft layer's projections (views of the step scratch) for its MLA append and attention.
pub(super) struct DflyProjections<'a> {
    pub query: DeviceBuf,
    pub kv: DeviceBuf,
    pub latent: DeviceBuf,
    _owner: PhantomData<&'a Layers>,
}
impl DflyNn {
    /// Device bytes of the draft's NN workspace (W1 counts them in the startup bound).
    pub(super) fn device_bytes(max_outputs: usize, max_requests: usize) -> usize {
        max_outputs * HIDDEN * 2
            + 6 * max_requests * HIDDEN * 2
            + max_requests * 2 * HIDDEN * 2
            + max_requests * HIDDEN * 4
            + max_requests * VOCAB * 4
            + 3 * max_requests * 4
    }
    fn open(weights: dfly::w1::DflyWeights, max_outputs: usize, max_requests: usize, block: usize) -> Result<Self> {
        if [weights.enorm(), weights.hnorm(), weights.fusion_gate(), weights.hidden_norm(), weights.embed_norm(), weights.final_norm()]
            .iter()
            .any(|w| w.bytes() != HIDDEN * 2)
        {
            return Err(error("DFly shared vectors must be [3072] BF16"));
        }
        let rows = |width: usize| alloc(max_requests * width);
        Ok(Self {
            weights,
            target_hidden: alloc(max_outputs * HIDDEN * 2)?,
            target_rows: 0,
            max_outputs,
            max_requests,
            block,
            e0: rows(HIDDEN * 2)?,
            fused: rows(HIDDEN * 2)?,
            hidden: rows(HIDDEN * 2)?,
            normed: rows(HIDDEN * 2)?,
            delta: rows(HIDDEN * 2)?,
            corrected: rows(HIDDEN * 2)?,
            concat: rows(2 * HIDDEN * 2)?,
            head_input: rows(HIDDEN * 4)?,
            logits: rows(VOCAB * 4)?,
            ids: rows(4)?,
            sources: rows(4)?,
            dest: rows(4)?,
            stage: DeviceBuf::alloc_pinned(3 * max_requests * 4).map_err(error)?,
            pass: None,
        })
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
    /// Hy4f LatentMoE routed input (`[max_rows, 1536]` BF16) after `routed_expert_down_proj`.
    latent_in: DeviceBuf,
    /// Hy4f LatentMoE routed output (`[max_rows, 3072]` BF16) after `routed_expert_up_proj`.
    routed_up: DeviceBuf,
    weights: DeviceBuf,
    ids: DeviceBuf,
    head_input: DeviceBuf,
    logits: DeviceBuf,
    /// The trunk head's compact rows: each output row's iHC streams
    /// [max_outputs, 4, 6144] BF16, last MLP output [max_outputs, 6144] BF16 and MLP post weights
    /// [max_outputs, 4] F32, gathered there when the output rows are not the step's first rows.
    head_x: DeviceBuf,
    head_output: DeviceBuf,
    head_post: DeviceBuf,
    /// The attention output gate's logits, `linear_gate(h)` [rows, 16384] BF16.
    gate: DeviceBuf,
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
            qa: alloc(max_rows * QA_WIDTH * 2)?,
            latent: alloc(max_rows * 512 * 2)?,
            query: alloc(max_rows * 64 * 256 * 2)?,
            kv: alloc(max_rows * 576 * 2)?,
            index_query: alloc(max_rows * 16 * 128 * 2)?,
            index_key: alloc(max_rows * 144 * 2)?,
            shared: alloc(max_rows * HIDDEN * 4)?,
            routed: alloc(max_rows * HIDDEN * 4)?,
            latent_in: alloc(max_rows * LATENT * 2)?,
            routed_up: alloc(max_rows * HIDDEN * 2)?,
            weights: alloc(max_rows * TOP_K * 4)?,
            ids: alloc(max_rows * TOP_K * 4)?,
            head_input: alloc(max_outputs * HIDDEN * 4)?,
            logits: alloc(max_outputs * VOCAB * 4)?,
            head_x: alloc(max_outputs * HC * HIDDEN * 2)?,
            head_output: alloc(max_outputs * HIDDEN * 2)?,
            head_post: alloc(max_outputs * HC * 4)?,
            gate: alloc(max_rows * crate::hy4f_contract::OUTPUT_GATE_WIDTH * 2)?,
            token_ids: alloc(max_rows * 4)?,
            token_stage: DeviceBuf::alloc_pinned(max_rows * 4).map_err(error)?,
        })
    }
}
/// Hy4f's iHC: the 4-channel residual stream and the per-set weights, on the rank's
/// device, laid out for the stage-a kernels (every pointer 16-byte aligned, as the AOT
/// specialization requires).
const HC: usize = crate::hy4f_contract::HC_MULT as usize;
const HC_DIM: usize = crate::hy4f_contract::HC_DIM;
/// One pre set's hc_scale [2] F32 sits in a 16-byte slot so every set's pointer is aligned.
const IHC_SCALE_SLOT: usize = 4;
/// Stage 1's partial sums per row: 24 splits of 9 floats (SGLang's per-token path).
const IHC_PART_FLOATS: usize = 24 * 9;

/// The head's weights in a pre kernel's layout (the head runs on the pre
/// kernel): hc_fn zero-padded to 8 rows, hc_base [b, 0], hc_scale [s, 0] in its 16-byte slot.
fn pad_head(head_fn: &[f32], head_base: &[f32], head_scale: &[f32]) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    if head_fn.len() != HC * HC_DIM || head_base.len() != HC || head_scale.len() != 1 {
        return Err(error("iHC head weight extents refused"));
    }
    let mut fn8 = head_fn.to_vec();
    fn8.resize(2 * HC * HC_DIM, 0.0);
    let mut base8 = head_base.to_vec();
    base8.resize(2 * HC, 0.0);
    let mut scale = vec![0.0f32; IHC_SCALE_SLOT];
    scale[0] = head_scale[0];
    Ok((fn8, base8, scale))
}

/// Criterion P (checked by an internal iHC oracle): the padding a head on a pre kernel needs is
/// exactly zero (hc_fn rows 4..7, hc_base[4..], hc_scale[1..]). It only feeds the discarded post
/// half, so the outputs cannot show a missing one; the buffers are checked before upload.
fn head_padding_ok(fn8: &[f32], base8: &[f32], scale: &[f32]) -> bool {
    fn8.len() == 2 * HC * HC_DIM
        && base8.len() == 2 * HC
        && scale.len() == IHC_SCALE_SLOT
        && fn8[HC * HC_DIM..].iter().all(|v| v.to_bits() == 0)
        && base8[HC..].iter().all(|v| v.to_bits() == 0)
        && scale[1..].iter().all(|v| v.to_bits() == 0)
}

/// The rows the trunk head's last iHC post, head pre and model.norm run on:
/// only the rows that produce logits need them. Each of those kernels computes a row from
/// that row's operands alone (the stage-a kernels launch one program per row and take no row count;
/// the norm reduces within a row), so moving a row to another index or running it beside fewer rows
/// leaves its values bitwise unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeadRows {
    /// Every step row, in place: the MTP layer reads every row's final hidden. Output `i` is then
    /// widened from step row `last_rows[i]`.
    All,
    /// The output rows are the step's first rows in order (`last_rows[i] == i`): the first
    /// `last_rows.len()` rows in place, with no gather.
    Prefix,
    /// Step row `last_rows[i]` is gathered into compact row `i` (the head scratch) first.
    Gather,
}

/// [`HeadRows`] of a step whose output rows are `last_rows` (distinct, in output order);
/// `every_row` when a later stage reads every row's final hidden (the MTP layer).
fn head_rows(last_rows: &[usize], every_row: bool) -> HeadRows {
    if every_row {
        HeadRows::All
    } else if last_rows.iter().enumerate().all(|(index, &row)| index == row) {
        HeadRows::Prefix
    } else {
        HeadRows::Gather
    }
}

/// The gather of [`HeadRows::Gather`] as maximal runs of consecutive step rows, in output order:
/// `(compact, step, rows)` copies step rows `step..step + rows` into compact rows
/// `compact..compact + rows` (one copy per operand and run). Compact row `i` is step row
/// `last_rows[i]`, and the runs cover compact rows `0..last_rows.len()` exactly once.
fn head_row_runs(last_rows: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (compact, &row) in last_rows.iter().enumerate() {
        match runs.last_mut() {
            Some((_, step, rows)) if *step + *rows == row => *rows += 1,
            _ => runs.push((compact, row, 1)),
        }
    }
    runs
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_values(name: &str, bytes: &[u8], count: usize) -> Result<Vec<f32>> {
    if bytes.len() != count * 4 {
        return Err(error(format!("iHC weight {name} extent refused")));
    }
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn upload(name: &str, values: &[f32]) -> Result<DeviceBuf> {
    let bytes = f32_bytes(values);
    let mut buffer = alloc(bytes.len())?;
    buffer.write(0, &bytes).map_err(|e| error(format!("iHC upload {name}: {e}")))?;
    Ok(buffer)
}

struct Ihc {
    /// 78 layers x 2 sets x [8, 24576] F32 (set = 2 * layer + part).
    pre_fn: DeviceBuf,
    /// 156 x [8] F32.
    pre_base: DeviceBuf,
    /// 156 x a 16-byte slot holding [2] F32.
    pre_scale: DeviceBuf,
    head_fn: DeviceBuf,
    head_base: DeviceBuf,
    head_scale: DeviceBuf,
    /// The residual streams [max_rows, 4, 6144] BF16.
    x: DeviceBuf,
    /// The post weights [max_rows, 4] F32 of the attention and the MLP pre, and the head's
    /// (written by the pre kernel, never read).
    post: [DeviceBuf; 3],
    /// Stage 1's partial sums [max_rows, 24, 9] F32.
    part: DeviceBuf,
}

#[derive(Clone, Copy)]
enum IhcSet {
    Attn = 0,
    Mlp = 1,
}

impl Ihc {
    /// Every iHC weight through the loader (the plan's F32 iHC roles, finiteness-scanned on read),
    /// padded and uploaded on the current device.
    fn open(source: &dyn HostBytes, max_rows: usize) -> Result<Self> {
        let layers = crate::hy4f_contract::LAYERS as usize;
        let sets = 2 * layers;
        let mut pre_fn = Vec::with_capacity(sets * 2 * HC * HC_DIM);
        let mut pre_base = Vec::with_capacity(sets * 2 * HC);
        let mut pre_scale = Vec::with_capacity(sets * IHC_SCALE_SLOT);
        for layer in 0..layers {
            for part in ["hc_attn_layer", "hc_mlp_layer"] {
                let prefix = format!("model.layers.{layer}.{part}.hc_pre");
                let read = |field: &str, count: usize| -> Result<Vec<f32>> {
                    let name = format!("{prefix}.{field}");
                    f32_values(&name, &source.bytes_for(&name, count * 4)?, count)
                };
                pre_fn.extend(read("hc_fn", 2 * HC * HC_DIM)?);
                pre_base.extend(read("hc_base", 2 * HC)?);
                let scale = read("hc_scale", 2)?;
                pre_scale.extend([scale[0], scale[1], 0.0, 0.0]);
            }
        }
        let read = |field: &str, count: usize| -> Result<Vec<f32>> {
            let name = format!("model.hc_head.{field}");
            f32_values(&name, &source.bytes_for(&name, count * 4)?, count)
        };
        let (fn8, base8, scale) =
            pad_head(&read("hc_head_fn", HC * HC_DIM)?, &read("hc_head_base", HC)?, &read("hc_head_scale", 1)?)?;
        if !head_padding_ok(&fn8, &base8, &scale) {
            return Err(error("iHC head padding is not zero (criterion P)"));
        }
        let post = [alloc(max_rows * HC * 4)?, alloc(max_rows * HC * 4)?, alloc(max_rows * HC * 4)?];
        Ok(Self {
            pre_fn: upload("hc_fn", &pre_fn)?,
            pre_base: upload("hc_base", &pre_base)?,
            pre_scale: upload("hc_scale", &pre_scale)?,
            head_fn: upload("hc_head_fn", &fn8)?,
            head_base: upload("hc_head_base", &base8)?,
            head_scale: upload("hc_head_scale", &scale)?,
            x: alloc(max_rows * HC * HIDDEN * 2)?,
            post,
            part: alloc(max_rows * IHC_PART_FLOATS * 4)?,
        })
    }

    /// One pre set's (hc_fn, hc_scale, hc_base) views.
    fn set(&self, layer: u16, which: IhcSet) -> (DeviceBuf, DeviceBuf, DeviceBuf) {
        let set = 2 * usize::from(layer) + which as usize;
        let at = |buffer: &DeviceBuf, offset: usize, bytes: usize| {
            DeviceBuf::from_dev_ptr(buffer.ptr_at(offset).cast_mut(), bytes)
        };
        (
            at(&self.pre_fn, set * 2 * HC * HC_DIM * 4, 2 * HC * HC_DIM * 4),
            at(&self.pre_scale, set * IHC_SCALE_SLOT * 4, 2 * 4),
            at(&self.pre_base, set * 2 * HC * 4, 2 * HC * 4),
        )
    }
}

pub(super) struct IndexProjection<'a> {
    pub query: DeviceBuf,
    pub key_and_gates: DeviceBuf,
    pub token_key_norm: &'a DeviceBuf,
    pub w_val: &'a DeviceBuf,
    pub w_gate: &'a DeviceBuf,
    pub ape: &'a DeviceBuf,
    pub key_norm: &'a DeviceBuf,
}
/// Non-owning views cannot escape the actual native NN owner's borrow.
pub(super) struct Projections<'a> {
    pub query: DeviceBuf,
    pub kv: DeviceBuf,
    pub latent: DeviceBuf,
    pub index: Option<IndexProjection<'a>>,
    /// The index dump on a dumped layer (`capacity_index_dump.rs`), else None: the DSA call's one check.
    pub index_dump: Option<&'a mut index_dump::Dump>,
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
    /// The output gate's sigmoid-mul (and the iHC once its runtime is wired), on the rank's thread and device.
    stage_a: crate::r5_native_stage_a::StageA,
    /// Hy4f's 4-channel residual stream and iHC weights (the iHC runtime).
    ihc: Ihc,
    /// The hpc iHC (`Bundles::ihc_hpc`): opened only when its group is given.
    ihc_hpc: Option<crate::r5_ihc_hpc::IhcHpc>,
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
    /// The raw per-layer dump (`capacity_layer_dump.rs`), present only when its switch is set.
    dump: Option<layer_dump::Dump>,
    /// This step is dumped (set by `begin`): with the next flag, the forward's only check per point.
    dump_epoch: bool,
    /// The layer `prepare` opened is dumped.
    dump_layer: bool,
    /// The indexer dump (`capacity_index_dump.rs`), present only when its switch is set.
    index_dump: Option<index_dump::Dump>,
    /// This step is index-dumped (set by `begin`).
    index_dump_epoch: bool,
    /// The layer `prepare` opened is index-dumped: the forward's only check at each of the dump's sites.
    index_dump_layer: bool,
    /// Verify passes fork the shared MLP onto the dense owner's shared stream.
    verify_shared_overlap: bool,
    /// [`Self::set_share_qkv_gate_quant`]: the output gate's projection reuses q_a's quantization.
    share_qkv_gate_quant: bool,
    /// The prefill bundle's directory (its `libprefill.so` holds the GEMM-only entry).
    prefill_directory: std::path::PathBuf,
    /// A shared expert the revert table serves at BF16 runs beside the MoE combine on extend
    /// passes when the bundles admit the combine overlap: on unless [`SHARED_BF16_SERIAL`] is 1 or
    /// the BF16 GEMM's wrapper refuses the lowered SM count.
    shared_bf16_overlap: bool,
    cold_retirement: (u64, u64),
    compact_retirement: (u64, u64, u64, u64),
    /// DFly2's weights (`open_dfly_weights`), until `install_dfly` takes them into its state.
    dfly_weights: Option<dfly::w1::DflyWeights>,
    /// The DFly2 draft's NN state (`install_dfly`), absent without the drafter.
    dfly: Option<DflyNn>,
    /// Hy4f 4-layer relay Engram runtime (host THP tables + small device weights + async H2D).
    engram: Option<engram::EngramRuntime>,
    /// Dedicated BF16 GEMM handle for Engram `[5*3072, 1536]` fused K/V projection.
    engram_bf16: Option<super::r5_native_bf16::Bf16Gemm>,
    /// Checkpoint RMSNorm epsilon (for sandwich norms & DFly2 post_proj_norm).
    eps: f32,
    /// Launch session cookie shared across all 8 ranks (for NVLink P2P Engram IPC rendezvous).
    cookie: [u8; COOKIE_BYTES],
}
impl Layers {
    /// `batch_invariant` for the head and the router: on, both take DeepGEMM's
    /// deterministic BF16 GEMM for every row count; off, both stay as derived. Before any launch
    /// or graph capture, like the decoder's switch.
    /// The output gate's projection as the GEMM alone on the FP8 rows and scales q_a's projection
    /// quantized from the same normed rows (`Options::share_qkv_gate_quant`): one quantization fewer
    /// per trunk and draft layer, the same bits. Once, before any launch or graph capture; off
    /// leaves the two quantizing projections and loads nothing.
    pub(super) fn set_share_qkv_gate_quant(&mut self, on: bool) -> Result<()> {
        if on && !self.share_qkv_gate_quant {
            self.dense.configure_gemm_only(&self.prefill_directory)?;
            self.share_qkv_gate_quant = true;
        }
        Ok(())
    }

    pub(super) fn set_batch_invariant(&mut self, on: bool) -> Result<()> {
        self.head.set_batch_invariant(on)?;
        self.router.set_batch_invariant(on)?;
        // The indexer projection: the head group's libhy4f_bf16.so, BF16 out.
        self.index.bf16 = if on { Some(self.head.open_bf16(self.index.max_rows)?) } else { None };
        Ok(())
    }
    /// The MoE transport's NCCL communicator of the eight ranks.
    pub(super) fn moe_communicator(&self) -> usize {
        self.moe.communicator()
    }

    /// The end of weight loading, once, before the KV pool's startup bound is checked: the libtorch
    /// caching allocator returns its cached, unused blocks (the weight pack's ATen temporaries) to the
    /// driver. The startup log records the device's free memory and the allocator's reserved bytes
    /// around the call (`HY4F_STARTUP_EMPTY_CACHE`). A non-zero status of `hy4f_bf16_empty_cache` (a
    /// device index out of range, or an exception from the allocator) is logged with reserved bytes
    /// of -1 and the start goes on, as the startup bound still decides; a `libhy4f_bf16.so` that does
    /// not match the manifest or lacks the export fails the start.
    pub(super) fn empty_torch_cache(&self) -> Result<()> {
        {
            let stream = self.owner.lock().map_err(error)?;
            sync_kernel_writes(&stream, "capacity weight loading before the allocator's cache is returned")?;
        }
        let free_before = hy4f_kernels::host::device_memory_info().map_err(error)?.0;
        let returned = self.head.empty_torch_cache()?;
        let free_after = hy4f_kernels::host::device_memory_info().map_err(error)?.0;
        let (status, reserved_before, reserved_after) = match returned {
            Ok((before, after)) => (0, before, after),
            Err(status) => (status, -1, -1),
        };
        eprintln!(
            "HY4F_STARTUP_EMPTY_CACHE {{\"rank\":{},\"status\":{status},\"free_before\":{free_before},\"free_after\":{free_after},\"returned\":{},\"torch_reserved_before\":{reserved_before},\"torch_reserved_after\":{reserved_after}}}",
            self.rank,
            free_after.saturating_sub(free_before)
        );
        Ok(())
    }

    /// After the cache is returned, before free memory is read: the torch cache's reserve on the rank
    /// stream, where DeepEP allocates its per-round tensors (`hy4f_bf16_reserve_cache`: a large segment
    /// of `large` bytes and `small` bytes in 1 MiB small-pool blocks, taken and freed, so they stay
    /// cached for those tensors). The allocator's reserved bytes before and after, or the wrapper's
    /// status, which the caller turns into a startup error (`capacity::reserve_outcome`); a
    /// `libhy4f_bf16.so` that lacks the export fails the start here.
    pub(super) fn reserve_torch_cache(&self, large: u64, small: u64) -> Result<std::result::Result<(i64, i64), i32>> {
        let raw = self.owner.lock().map_err(error)?.as_raw();
        self.head.reserve_torch_cache(raw, large, small)
    }

    /// After the reserve: the allocator's counters on this device (`hy4f_bf16_cache_stats`) and the
    /// reset of its peaks (`hy4f_bf16_reset_cache_peaks`), from the head group's `libhy4f_bf16.so`; a
    /// library that lacks either export fails the start here.
    pub(super) fn open_cache_counters(&self) -> Result<super::r5_native_bf16::CacheCounters> {
        self.head.open_cache_counters()
    }

    /// A handle of the head group's `libhy4f_bf16.so` for the absorbed bmm under `batch_invariant`.
    pub(super) fn open_bf16(&self, rows: usize) -> Result<super::r5_native_bf16::Bf16Gemm> {
        self.head.open_bf16(rows)
    }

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
        // The dump's switch is read first and its directory created last (a refused open leaves none).
        let dump = layer_dump::requested()?;
        let index_dump = index_dump::requested()?;
        // The dump's merge operands (format 4) are the BF16 MLP path's; the MoE boundary
        // observation runs the F32 merge instead, so the two are not combined.
        let observe_moe_boundary = observation::requested()?;
        if dump.is_some() && observe_moe_boundary {
            return Err(error("the layer dump and the MoE boundary observation are exclusive"));
        }
        let mtp = mtp_leaf.is_some();
        if mtp && max_rows <= 64 {
            return Err(error("the MTP layer requires the normal-capacity MoE owner"));
        }
        let layer_end = if mtp { TRUNK_LAYERS + 1 } else { TRUNK_LAYERS };
        if hy4f_kernels::is_stub_build() {
            return Err(error("a CUDA build is required"));
        }
        for bundle in [
            &bundles.dense,
            &bundles.norm,
            &bundles.head,
            &bundles.router,
            &bundles.moe,
            &bundles.prefill,
            &bundles.stage_a,
        ] {
            bundle.verify()?;
        }
        if f.cfg.layers != TRUNK_LAYERS
            || f.cfg.mtp_head
            || !f.cfg.compute.is_device()
            || f.cfg.eps <= 0.0
            || f.cfg.top_k != TOP_K as u32
            || !f.cfg.norm_topk_prob
            || f.cfg.routed_scaling != crate::hy4f_contract::ROUTED_SCALING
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
        if std::env::var_os("HY4F_R5_NATIVE_PREFILL_MOE_DIR").as_deref()
            != Some(bundles.prefill.directory.as_os_str())
            || !crate::r5_native_moe::bf16_input_requested()?
        {
            return Err(error(
                "explicit normal-transport prefill bundle and BF16 MoE input are required",
            ));
        }
        if full_layers.len() != crate::hy4f_contract::FULL_LAYERS.len()
            || full_layers.first() != Some(&0)
            || full_layers.last().is_none_or(|&layer| layer >= TRUNK_LAYERS)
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
        // The projections the revert table serves at the checkpoint's BF16 (`weights::BF16_REVERT`)
        // run on DeepGEMM's deterministic BF16 GEMM of the head group's libhy4f_bf16.so, whether
        // batch_invariant is on or off (no other BF16 GEMM of those shapes is loaded); with no
        // BF16 bank the library is not opened here.
        let bf16_banks = crate::r5_native_dense::bf16_banks();
        if !bf16_banks.is_empty() {
            dense.configure_bf16_gemm(super::r5_native_bf16::Bf16Gemm::open(
                &bundles.head.directory,
                &bundles.head.verify()?["modules"],
                max_rows,
            )?)?;
        }
        {
            let stream = owner.lock().map_err(error)?;
            for layer in 0..layer_end {
                let prefix = if layer < crate::hy4f_contract::FIRST_DENSE {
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
                    (Role::AttentionGate, vec!["self_attn.linear_gate.weight"]),
                    (Role::Down, vec![down.as_str()]),
                ];
                // A dense layer's gate and up (2 x 18432) are packed apart and run as two GEMMs;
                // the shared experts' (2 x 2048) stay fused.
                if layer < crate::hy4f_contract::FIRST_DENSE {
                    roles.push((Role::DenseGate, vec![gate.as_str()]));
                    roles.push((Role::DenseUp, vec![up.as_str()]));
                } else {
                    roles.push((Role::GateUp, vec![gate.as_str(), up.as_str()]));
                    roles.push((Role::RoutedDown, vec!["mlp.routed_expert_down_proj.weight"]));
                    roles.push((Role::RoutedUp, vec!["mlp.routed_expert_up_proj.weight"]));
                }
                if full_layers.contains(&layer) || layer == MTP_LAYER {
                    roles.push((Role::IndexQuery, vec!["self_attn.compressed_indexer.query_projection.weight"]));
                }
                for (role, names) in roles {
                    if crate::r5_native_dense::role_is_bf16(layer, role) {
                        // The checkpoint's BF16 weight, no FP8 pack and no scale.
                        let inputs = names
                            .iter()
                            .map(|name| {
                                let (weight, n, k) = bf16_slot(&f, layer, name)?;
                                Ok(Bf16Input { weight, n, k })
                            })
                            .collect::<Result<Vec<_>>>()?;
                        dense.pack_bf16(&stream, layer, role, &inputs)?;
                        continue;
                    }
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
        // Every role the revert table names is a BF16 bank, and nothing else is one.
        if !bf16_banks.iter().all(|&(layer, role)| dense.is_bf16(layer, role))
            || dense.bf16_bytes() != crate::r5_native_dense::bf16_bank_total_bytes()
        {
            return Err(error(format!(
                "the BF16 banks hold {} B, the revert table's {} projections at the checkpoint's BF16 need {} B",
                dense.bf16_bytes(),
                bf16_banks.len(),
                crate::r5_native_dense::bf16_bank_total_bytes()
            )));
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
        let stage_a = crate::r5_native_stage_a::StageA::open(&bundles.stage_a.directory)?;
        let ihc = Ihc::open(source, max_rows)?;
        let ihc_hpc = bundles.ihc_hpc.as_deref().map(crate::r5_ihc_hpc::IhcHpc::open).transpose()?;
        eprintln!("HY4F_IHC_HPC rank={rank} on={}", u8::from(ihc_hpc.is_some()));
        // One Mega MoE call takes at most MEGA_ROWS rows; a larger chunk is refused before the
        // owner allocates the symmetric buffer.
        if max_rows > crate::r5_native_moe::MEGA_ROWS && crate::r5_native_moe::mega_requested()? {
            return Err(error(format!(
                "HY4F_MEGA_MOE takes at most {} rows of a step on a rank; chunk_rows is {max_rows}",
                crate::r5_native_moe::MEGA_ROWS
            )));
        }
        let moe = if max_rows > 64 {
            // The combine source shares slots 2 and 6 unless the layer dump reads them after a layer.
            Moe::new_normal_capacity(
                &bundles.moe.directory,
                i32::from(rank),
                owner.clone(),
                source,
                cookie,
                mtp,
                dump.is_none(),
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
        // Every rank's Mega MoE line, on or off, after the owner's own lines (c256ab's switch check reads the last).
        eprintln!("HY4F_MEGA_MOE rank={rank} on={}", u8::from(moe.mega_enabled()));
        // The dense layer has no MoE: its SwiGLU input rows live in the MoE's gate/up workspace.
        let shared_swiglu = dense.adopt_dense_gate_up(moe.gate_up_slot())?;
        eprintln!(
            "HY4F_STARTUP_SHARED_WORKSPACE rank={rank} dense_swiglu_in_moe_slot6={} combine_source_in_moe_slots_2_6={}",
            u8::from(shared_swiglu),
            u8::from(moe.shares_combine_source())
        );
        // A MoE bundle that asks for the combine overlap needs the prefill bundle's
        // quantize-only and GEMM-only entries in the dense owner.
        // Process-wide DeepGEMM PDL, set before the first forward pass.
        if moe.deepgemm_pdl_requested() {
            dense.enable_deepgemm_pdl(&bundles.prefill.directory)?;
            eprintln!("HY4F_R10G_DEEPGEMM_PDL rank={rank} enabled=1");
        }
        // The combine overlap of the MoE layers (extend passes, when the bundle asks for it): a
        // shared expert that is an FP8 pack quantizes its rows into the MoE frame and runs from it
        // beside the combine; one the revert table serves at BF16 (gate/up and down) quantizes the
        // same rows into the frame for the MoE alone (the MoE's own quantizer, the same bytes) and
        // runs on its BF16 rows beside the combine, its BF16 GEMMs at the lowered SM count
        // (`libhy4f_bf16.so` admits it for those two shapes, with the same bits). With
        // `HY4F_DEBUG_SHARED_BF16_SERIAL=1`, or with a wrapper that refuses the lowered count (one built
        // before it admitted it), a BF16 one runs before the router instead, every SM, and the MoE
        // quantizes its own rows: the same bits. With no layer of either kind the overlap is not set
        // up. HY4F_R10F_QUANTIZED_MOE_INPUT counts the FP8 shared MLPs that write the frame; the BF16
        // ones beside the combine are counted on HY4F_R10C_COMBINE_OVERLAP, with the reason when
        // they stay serial.
        let moe_layers = crate::hy4f_contract::FIRST_DENSE..crate::hy4f_contract::LAYERS as u16;
        let fp8_shared_layers = moe_layers.clone().filter(|&layer| !dense.is_bf16(layer, Role::GateUp)).count();
        let bf16_shared_layers =
            moe_layers.filter(|&layer| dense.is_bf16(layer, Role::GateUp) && dense.is_bf16(layer, Role::Down)).count();
        let serial_requested = crate::r7_bf16_chain::requested(SHARED_BF16_SERIAL)?;
        let wrapper_admits = dense.bf16_admits_shared_overlap(B200_SMS);
        let bf16_shared_beside =
            if !serial_requested && wrapper_admits && moe.combine_overlap_requested() { bf16_shared_layers } else { 0 };
        let shared_bf16_overlap = bf16_shared_beside > 0;
        moe.log_quantized_input(Some(fp8_shared_layers));
        // The BF16 GEMMs beside the combine run at the one lowered count the wrapper admits.
        if let Some(sms) = moe.combine_overlap().filter(|_| shared_bf16_overlap) {
            if B200_SMS - sms != super::r5_native_bf16::SHARED_OVERLAP_SMS {
                return Err(error(format!(
                    "a combine on {sms} SMs leaves DeepGEMM {} of {B200_SMS}; the BF16 shared expert's GEMMs run beside \
                     it at {} only (set {SHARED_BF16_SERIAL}=1 to run them before the router)",
                    B200_SMS - sms,
                    super::r5_native_bf16::SHARED_OVERLAP_SMS
                )));
            }
        }
        if moe.combine_overlap_requested() {
            let overlapped = fp8_shared_layers + bf16_shared_beside;
            if overlapped > 0 {
                dense.configure_combine_overlap(&bundles.prefill.directory)?;
            }
            let serial = match (bf16_shared_layers, serial_requested, wrapper_admits) {
                (0, _, _) => "none",
                (_, true, _) => "switch",
                (_, false, false) => "wrapper",
                _ => "no",
            };
            eprintln!(
                "HY4F_R10C_COMBINE_OVERLAP rank={rank} combine_sms={} fp8_shared_layers={fp8_shared_layers} \
                 bf16_shared_layers={bf16_shared_beside} bf16_shared_serial={serial}",
                if overlapped > 0 { moe.combine_overlap().unwrap_or(0) } else { 0 }
            );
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
        let (retired, gain) = if f.streamed.bytes() > 0 {
            let before = hy4f_kernels::host::device_memory_info().map_err(error)?.0;
            let retired = cold_memory::retire_unused(&mut f.streamed)?;
            let after = hy4f_kernels::host::device_memory_info().map_err(error)?.0;
            let gain = after
                .checked_sub(before)
                .filter(|&gain| gain >= retired)
                .ok_or_else(|| {
                    error("unused streaming storage retirement was not credited by the device")
                })?;
            (retired, gain)
        } else {
            (0, 0)
        };
        let retained = {
            let stream = owner.lock().map_err(error)?;
            retained_weights::Weights::open(owner.clone(), &stream, &f, mtp)?
        };
        super::capacity_worker::startup_mark("retained_weights_open");
        let original_resident_bytes = f.resident.bytes() as u64;
        let before_raw_retirement = hy4f_kernels::host::device_memory_info().map_err(error)?.0;
        drop(f);
        let after_raw_retirement = hy4f_kernels::host::device_memory_info().map_err(error)?.0;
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
        let scratch = Scratch::open(max_rows, max_outputs)?;
        let dump = dump.map(|config| layer_dump::Dump::open(config, i32::from(rank))).transpose()?;
        let index_dump = index_dump.map(|config| index_dump::Dump::open(config, i32::from(rank))).transpose()?;
        let engram_bf16 = Some(super::r5_native_bf16::Bf16Gemm::open(
            &bundles.head.directory,
            &bundles.head.verify()?["modules"],
            max_rows,
        )?);
        Ok(Self {
            mtp,
            moe,
            norm,
            dense,
            index,
            head,
            router,
            stage_a,
            ihc,
            ihc_hpc,
            scratch,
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
            dump,
            dump_epoch: false,
            dump_layer: false,
            index_dump,
            index_dump_epoch: false,
            index_dump_layer: false,
            verify_shared_overlap: false,
            share_qkv_gate_quant: false,
            prefill_directory: bundles.prefill.directory.clone(),
            shared_bf16_overlap,
            cold_retirement: (retired, gain),
            compact_retirement,
            dfly_weights: None,
            dfly: None,
            engram: None,
            engram_bf16,
            eps: eps as f32,
            cookie: *cookie,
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
            || hy4f_kernels::CaptureGuard::refuses(stream).map_err(error)?
        {
            return Err(error("foreign, captured or poisoned NN owner"));
        }
        Ok(())
    }
    /// Open the Engram runtime (8-GPU NVLink P2P sharded by default, or Host-mmap via `HY4F_ENGRAM_MODE=host`).
    pub(super) fn open_engram(&mut self, checkpoint: &Path) -> Result<()> {
        if self.engram.is_some() || self.active {
            return Err(error("Engram opens once, cold"));
        }
        self.engram = Some(engram::EngramRuntime::open(
            checkpoint,
            self.rank as u8,
            &self.cookie,
            self.max_rows,
        )?);
        Ok(())
    }

    /// Stage Engram inputs for the current step (12 B/tok H2D for NVLink P2P, or slot 0 relay for Host-mmap).
    pub(super) fn begin_engram(
        &mut self,
        stream: &Stream,
        tokens: &[i32],
        lookbacks: &[hy4f_kernels::engram_hash::RequestLookback],
    ) -> Result<()> {
        if let Some(engram) = self.engram.as_mut() {
            engram.begin_step(stream, tokens, lookbacks)?;
        }
        Ok(())
    }

    /// iHC-3072 pre (`hy4f_ihc3072_pre`): reduces the 4 residual streams `[rows, 4, 3072]` into
    /// the carried buffer `[rows, 3072]` and writes post weights `[rows, 4]`.
    fn ihc_pre(&mut self, stream: &Stream, layer: u16, which: IhcSet, rows: usize) -> Result<()> {
        let (hc_fn, hc_scale, hc_base) = self.ihc.set(layer, which);
        let x = view(&self.ihc.x, rows * HC * HIDDEN * 2);
        self.ihc_pre_with(stream, &x, (&hc_fn, &hc_scale, &hc_base), which as usize, rows)
    }

    fn ihc_pre_with(
        &mut self,
        stream: &Stream,
        x: &DeviceBuf,
        (hc_fn, hc_scale, hc_base): (&DeviceBuf, &DeviceBuf, &DeviceBuf),
        post: usize,
        rows: usize,
    ) -> Result<()> {
        let y = self.norm.carried_bf16(stream, rows)?;
        let post_buf = view(&self.ihc.post[post], rows * HC * 4);
        unsafe {
            hy4f_kernels::hy4f::ihc3072::launch_ihc3072_pre(
                x.ptr(),
                hc_fn.ptr().cast::<f32>(),
                hc_scale.ptr().cast::<f32>(),
                hc_base.ptr().cast::<f32>(),
                y.ptr().cast_mut(),
                post_buf.ptr().cast_mut().cast::<f32>(),
                self.ihc.part.ptr().cast_mut().cast::<f32>(),
                rows as i32,
                stream,
            )
            .map_err(error)
        }
    }

    /// Fused iHC-3072 post (with sandwich RMSNorm) -> next pre -> layer RMSNorm (`which_ln`: 0 attn, 1 mlp).
    /// Bitwise identical to `ihc_post_with_norm` + `ihc_pre` + `ihc_norm_bf16`, in a single kernel launch.
    #[allow(clippy::too_many_arguments)]
    fn ihc_post_pre_norm(
        &mut self,
        stream: &Stream,
        prev_which: IhcSet,
        sandwich_norm_w: &DeviceBuf,
        next_layer: u16,
        next_which: IhcSet,
        which_ln: usize,
        rows: usize,
    ) -> Result<DeviceBuf> {
        let (ln_w_ptr, out_buf) = self.norm.ihc_norm_weight_ptr(stream, next_layer, rows, which_ln)?;
        let x = view(&self.ihc.x, rows * HC * HIDDEN * 2);
        let prev_post = view(&self.ihc.post[prev_which as usize], rows * HC * 4);
        let next_post = view(&self.ihc.post[next_which as usize], rows * HC * 4);
        let (hc_fn, hc_scale, hc_base) = self.ihc.set(next_layer, next_which);
        unsafe {
            hy4f_kernels::hy4f::ihc3072::launch_ihc3072_post_pre_norm(
                x.ptr().cast_mut(),
                out_buf.ptr(),
                prev_post.ptr().cast::<f32>(),
                sandwich_norm_w.ptr(),
                hc_fn.ptr().cast::<f32>(),
                hc_scale.ptr().cast::<f32>(),
                hc_base.ptr().cast::<f32>(),
                ln_w_ptr,
                out_buf.ptr().cast_mut(),
                next_post.ptr().cast_mut().cast::<f32>(),
                self.ihc.part.ptr().cast_mut().cast::<f32>(),
                self.ihc.post[2].ptr().cast_mut().cast::<f32>(),
                rows as i32,
                self.eps,
                stream,
            )
            .map_err(error)?;
        }
        Ok(out_buf)
    }

    /// iHC-3072 post with fused sandwich RMSNorm (`hy4f_ihc3072_post`):
    /// `x = BF16(post * rmsnorm(contribution, sandwich_norm_w) + x)` in place.
    fn ihc_post_with_norm(
        &mut self,
        stream: &Stream,
        which: IhcSet,
        sandwich_norm_w: Option<&DeviceBuf>,
        rows: usize,
    ) -> Result<()> {
        let output = self.norm.contribution_bf16(stream, rows)?;
        let x = view(&self.ihc.x, rows * HC * HIDDEN * 2);
        let post = view(&self.ihc.post[which as usize], rows * HC * 4);
        let norm_ptr = sandwich_norm_w.map_or(std::ptr::null(), |w| w.ptr());
        unsafe {
            hy4f_kernels::hy4f::ihc3072::launch_ihc3072_post(
                x.ptr().cast_mut(),
                output.ptr(),
                post.ptr().cast::<f32>(),
                norm_ptr,
                rows as i32,
                stream,
            )
            .map_err(error)
        }
    }

    /// Legacy unnormalized iHC post helper (kept for diagnostics).
    #[allow(dead_code)]
    fn ihc_post(&mut self, stream: &Stream, which: IhcSet, rows: usize) -> Result<()> {
        self.ihc_post_with_norm(stream, which, None, rows)
    }

    /// The iHC on the hpc group (`[scheduler] ihc_hpc`): with `prev`, hpc-ops' fused post_pre (the
    /// sublayer output in the contribution buffer joins the residual streams in place with `prev`'s
    /// post weights, then `layer`'s `next` pre reduces them); without (layer 0's attention), its pre
    /// alone. The pre's outputs land where the stage A pre's do: the carried buffer and `next`'s post
    /// weights. post_pre's scratch ([rows, 3, 9] F32) is the stage A pre's partial-sum buffer.
    fn ihc_hpc_step(&mut self, stream: &Stream, layer: u16, prev: Option<IhcSet>, next: IhcSet, rows: usize) -> Result<()> {
        let hpc = self.ihc_hpc.as_ref().ok_or_else(|| error("the hpc iHC group is not open"))?;
        let (hc_fn, hc_scale, hc_base) = self.ihc.set(layer, next);
        let mut z = self.norm.carried_bf16(stream, rows)?;
        let mut post_out = view(&self.ihc.post[next as usize], rows * HC * 4);
        let mut x = view(&self.ihc.x, rows * HC * HIDDEN * 2);
        match prev {
            None => hpc.pre(stream, &x, (&hc_fn, &hc_scale, &hc_base), &mut z, &mut post_out, rows),
            Some(prev) => {
                let xa = self.norm.contribution_bf16(stream, rows)?;
                let post_in = view(&self.ihc.post[prev as usize], rows * HC * 4);
                let mut scratch = view(&self.ihc.part, rows * crate::r5_ihc_hpc::SCRATCH_ROW_FLOATS * 4);
                hpc.post_pre(
                    stream,
                    &xa,
                    &mut x,
                    &post_in,
                    (&hc_fn, &hc_scale, &hc_base),
                    &mut scratch,
                    &mut z,
                    &mut post_out,
                    rows,
                )
            }
        }
    }

    /// [`HeadRows::Gather`]: step row `last_rows[i]` of the residual streams, of the last MLP
    /// output (the contribution buffer) and of the MLP post weights into compact row `i` of the
    /// head scratch, one stream-ordered copy per operand and run of consecutive step rows. Byte
    /// copies: compact row `i` holds exactly the bytes the full-rows head reads at that step row.
    fn gather_head_rows(&self, stream: &Stream, last_rows: &[usize]) -> Result<()> {
        let output = self.norm.contribution_bf16(stream, self.rows)?;
        let x = view(&self.ihc.x, self.rows * HC * HIDDEN * 2);
        let post = view(&self.ihc.post[IhcSet::Mlp as usize], self.rows * HC * 4);
        for (compact, step, rows) in head_row_runs(last_rows) {
            for (target, source, row_bytes) in [
                (&self.scratch.head_x, &x, HC * HIDDEN * 2),
                (&self.scratch.head_output, &output, HIDDEN * 2),
                (&self.scratch.head_post, &post, HC * 4),
            ] {
                // Both spans inside their buffers: the step rows below `self.rows`, the compact
                // rows below the head scratch's `max_outputs`.
                if (step + rows) * row_bytes > source.bytes() || (compact + rows) * row_bytes > target.bytes() {
                    return Err(error("an output row is outside the step or the head scratch"));
                }
                unsafe {
                    d2d_async(
                        stream,
                        target.ptr_at(compact * row_bytes).cast_mut(),
                        source.ptr_at(step * row_bytes),
                        rows * row_bytes,
                    )
                }
                .map_err(error)?;
            }
        }
        Ok(())
    }

    /// The layer dump: one point of this step into the layer dump (only under `dump_epoch` or `dump_layer`).
    #[cold]
    fn dump_point(
        &mut self,
        stream: &Stream,
        layer: Option<u16>,
        point: layer_dump::Point,
        value: &DeviceBuf,
    ) -> Result<()> {
        self.dump
            .as_mut()
            .ok_or_else(|| error("a layer dump flag without its dump"))?
            .capture(stream, layer, point, value)
    }

    /// The layer dump: the iHC streams [rows, 4, 6144] as they are now.
    #[cold]
    fn dump_streams(&mut self, stream: &Stream, layer: Option<u16>, point: layer_dump::Point) -> Result<()> {
        let x = view(&self.ihc.x, self.rows * HC * HIDDEN * 2);
        self.dump_point(stream, layer, point, &x)
    }

    /// The layer dump: a head point (`finish`) over the rows the head ran on: every step row in order
    /// (`step_rows` None), or compact row `i` = step row `step_rows[i]`, which the index records.
    #[cold]
    fn dump_head_point(
        &mut self,
        stream: &Stream,
        point: layer_dump::Point,
        value: &DeviceBuf,
        step_rows: Option<&[usize]>,
    ) -> Result<()> {
        self.dump
            .as_mut()
            .ok_or_else(|| error("a layer dump flag without its dump"))?
            .capture_rows(stream, None, point, value, step_rows)
    }

    /// The layer dump (format 3): the router's output on an MoE layer, the ids and weights its top-k just wrote
    /// into the scratch buffers, read before the MoE reads them.
    #[cold]
    fn dump_router(&mut self, stream: &Stream, layer: u16, rows: usize) -> Result<()> {
        let top_k = crate::hy4f_contract::TOP_K as usize;
        let ids = view(&self.scratch.ids, rows * top_k * 4);
        let weights = view(&self.scratch.weights, rows * top_k * 4);
        self.dump_point(stream, Some(layer), layer_dump::Point::RouterIds, &ids)?;
        self.dump_point(stream, Some(layer), layer_dump::Point::RouterWeights, &weights)
    }

    /// The layer dump (format 4): before a dumped layer's MoE on an extend pass, mark the scatter's per-expert
    /// ends, so the routed gate/up rows read afterwards are this pass's (`mark_expert_ends`).
    #[cold]
    fn arm_expert_rows(&mut self, stream: &Stream) -> Result<()> {
        if self.dump_layer && self.moe.extend_pass() {
            self.moe.mark_expert_ends(stream)?;
        }
        Ok(())
    }

    /// The layer dump (format 4): after a dumped MoE layer's MoE and merge, the gate/up GEMM outputs: the
    /// shared expert's over the step's `rows` (none on an idle rank; `fork`: the verify shared
    /// stream's), and on an extend pass this rank's routed rows from the expert-aligned workspace.
    #[cold]
    fn dump_gate_ups(&mut self, stream: &Stream, layer: u16, rows: usize, fork: bool) -> Result<()> {
        if rows > 0 {
            let shared = self.dense.shared_gate_up(layer, rows, fork)?;
            self.dump_point(stream, Some(layer), layer_dump::Point::SharedGateUp, &shared)?;
        }
        if self.moe.extend_pass() {
            let workspace = self.moe.expert_workspace()?;
            self.dump
                .as_mut()
                .ok_or_else(|| error("a layer dump flag without its dump"))?
                .capture_expert_rows(stream, layer, &workspace)?;
        }
        Ok(())
    }

    /// The layer dump: a pre's outputs, its reduced row (the carried buffer, before the sublayer's norm) and
    /// its set's post weights.
    #[cold]
    fn dump_pre(&mut self, stream: &Stream, layer: u16, which: IhcSet) -> Result<()> {
        let (reduced, post) = match which {
            IhcSet::Attn => (layer_dump::Point::AttnReduced, layer_dump::Point::PostAttn),
            IhcSet::Mlp => (layer_dump::Point::MlpReduced, layer_dump::Point::PostMlp),
        };
        let carried = self.norm.carried_bf16(stream, self.rows)?;
        self.dump_point(stream, Some(layer), reduced, &carried)?;
        let weights = view(&self.ihc.post[which as usize], self.rows * HC * 4);
        self.dump_point(stream, Some(layer), post, &weights)
    }

    /// Opens a step: stages token ids and runs device embedding + iHC initialization.
    pub(super) fn begin(
        &mut self,
        stream: &Stream,
        epoch: u64,
        token_ids: &[u32],
        vision: &[crate::serve_vision::EmbeddingPiece],
        extend: bool,
    ) -> Result<()> {
        self.stage_tokens(stream, epoch, token_ids, vision, extend)?;
        self.begin_device(stream, vision)
    }

    /// Host validation and async H2D upload of `token_ids` (runs before CUDA graph capture/replay).
    pub(super) fn stage_tokens(
        &mut self,
        stream: &Stream,
        epoch: u64,
        token_ids: &[u32],
        vision: &[crate::serve_vision::EmbeddingPiece],
        extend: bool,
    ) -> Result<()> {
        self.check(stream)?;
        if self.active
            || epoch <= self.epoch
            || token_ids.len() > self.max_rows
            || token_ids.iter().any(|&t| t as usize >= VOCAB)
            || crate::serve_vision::check_pieces(vision, token_ids.len()).is_err()
        {
            return Err(error(
                "epoch, packed rows or token ids refused before embedding",
            ));
        }
        // The layer dump: a dumped step opens its directory before any device work of the step.
        self.dump_epoch = match self.dump.as_mut() {
            Some(dump) => dump.begin_epoch(epoch, token_ids, extend)?,
            None => false,
        };
        self.dump_layer = false;
        self.index_dump_epoch = match self.index_dump.as_mut() {
            Some(dump) => dump.begin_epoch(epoch, token_ids)?,
            None => false,
        };
        self.index_dump_layer = false;
        self.moe.set_extend(extend)?;
        self.rows = token_ids.len();
        self.next_layer = 0;
        self.awaiting_attention = false;
        self.head_done = false;
        self.mtp_ready = false;
        self.epoch = epoch;
        self.active = true;
        if let Some(dfly) = self.dfly.as_mut() {
            dfly.target_rows = 0;
        }
        if self.rows == 0 {
            return Ok(());
        }
        let ids: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        h2d_async(&mut self.scratch.token_ids, 0, &ids, &self.scratch.token_stage, 0, stream)
            .map_err(error)
    }

    /// Pure device-side embedding gather, vision overlay, widen, and 4-channel iHC seed
    /// (CUDA-graph capturable when `vision` is empty and `dump_epoch` is false).
    pub(super) fn begin_device(
        &mut self,
        stream: &Stream,
        vision: &[crate::serve_vision::EmbeddingPiece],
    ) -> Result<()> {
        if self.rows == 0 {
            return Ok(());
        }
        let embedding = self
            .weights
            .view(super::GLOBAL_LAYER, "embed_tokens.weight")?;
        if embedding.bytes() != VOCAB * HIDDEN * 2 {
            return Err(error("actual embedding checkpoint extent changed"));
        }
        hy4f_kernels::hy4f::r4_group_rows::embedding_gather(
            stream,
            &embedding,
            &mut view(&self.scratch.embedding, self.rows * HIDDEN * 2),
            &self.scratch.token_ids,
            self.rows,
            VOCAB,
            HIDDEN * 2,
        )
        .map_err(error)?;
        // P6: the image pad rows of the step take the vision tower's rows.
        let embedding = &self.scratch.embedding;
        crate::serve_vision::apply_pieces(vision, |dst, src, bytes| {
            // SAFETY: `check_pieces` kept every piece inside the step's rows of the embedding
            // scratch; the source rows are live encode cache rows on this device (the caller's
            // contract).
            unsafe {
                d2d_async(stream, embedding.ptr_at(dst).cast_mut().cast(), src as *const std::ffi::c_void, bytes)
            }
            .map_err(|e| crate::Error::new(format!("capacity-nn: image embedding copy: {e}")))
        })?;
        r5_widen_on_decode_stream(
            stream,
            &view(&self.scratch.embedding, self.rows * HIDDEN * 2),
            &mut view(&self.scratch.embedding_f32, self.rows * HIDDEN * 4),
            self.rows * HIDDEN,
        )
        .map_err(error)?;
        // The iHC residual starts as the embedding row on every channel (SGLang:
        // hidden_states.unsqueeze(1).repeat(1, hc_mult, 1)): one strided copy per channel.
        for channel in 0..HC {
            unsafe {
                d2d_2d_async(
                    stream,
                    self.ihc.x.ptr_at(channel * HIDDEN * 2).cast_mut().cast(),
                    HC * HIDDEN * 2,
                    self.scratch.embedding.ptr().cast(),
                    HIDDEN * 2,
                    HIDDEN * 2,
                    self.rows,
                )
            }
            .map_err(error)?;
        }
        if self.dump_epoch {
            self.dump_streams(stream, None, layer_dump::Point::X0)?;
        }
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
        self.dump_layer = self.dump_epoch && self.dump.as_ref().is_some_and(|dump| dump.selects_layer(layer));
        self.index_dump_layer = index_dump::layer_flag(self.index_dump.as_ref(), self.index_dump_epoch, layer);
        let n = self.rows;
        let heads = crate::hy4f_contract::layer_heads(usize::from(layer));
        let gate_width = heads * crate::hy4f_contract::V_HEAD_DIM as usize;
        let query = view(&self.scratch.query, n * heads * 256 * 2);
        let kv = view(&self.scratch.kv, n * 576 * 2);
        let latent = view(&self.scratch.latent, n * 512 * 2);
        if n == 0 {
            return Ok(Projections {
                query,
                kv,
                latent,
                index: None,
                index_dump: None,
                _owner: PhantomData,
            });
        }
        let mut since = std::time::Instant::now();
        let input = if layer == MTP_LAYER {
            self.norm.start_bf16(stream, layer, n)?
        } else if layer > 0
            && !crate::hy4f_contract::is_engram_layer(usize::from(layer))
            && !self.dump_layer
        {
            // Fused MLP post (sandwich norm) -> Attn pre -> Attn input RMSNorm in 1 kernel launch.
            let prev = layer - 1;
            let norm_name = if prev < crate::hy4f_contract::FIRST_DENSE {
                "mlp.post_fc2_norm.weight"
            } else {
                "mlp.combine_output_norm.weight"
            };
            let norm_w = self.weights.view(prev, norm_name)?;
            self.ihc_post_pre_norm(stream, IhcSet::Mlp, &norm_w, layer, IhcSet::Attn, 0, n)?
        } else {
            // Flush previous layer's MLP output with its sandwich norm (L0: post_fc2_norm,
            // L1..41: combine_output_norm) into the 4-stream iHC state.
            if layer > 0 {
                let prev = layer - 1;
                let norm_name = if prev < crate::hy4f_contract::FIRST_DENSE {
                    "mlp.post_fc2_norm.weight"
                } else {
                    "mlp.combine_output_norm.weight"
                };
                let norm_w = self.weights.view(prev, norm_name)?;
                self.ihc_post_with_norm(stream, IhcSet::Mlp, Some(&norm_w), n)?;
            }
            // Engram entry at L ∈ {1, 11, 21, 31}, BEFORE hc_attn_layer.pre.
            if crate::hy4f_contract::is_engram_layer(usize::from(layer)) {
                if let (Some(engram), Some(bf16)) = (self.engram.as_mut(), self.engram_bf16.as_ref()) {
                    let mut x = view(&self.ihc.x, n * HC * HIDDEN * 2);
                    engram.apply_layer(stream, bf16, layer, &mut x, n)?;
                }
            }
            if self.dump_layer {
                self.dump_streams(stream, Some(layer), layer_dump::Point::XIn)?;
            }
            self.ihc_pre(stream, layer, IhcSet::Attn, n)?;
            if self.dump_layer {
                self.dump_pre(stream, layer, IhcSet::Attn)?;
            }
            self.norm.ihc_norm_bf16(stream, layer, n, 0)?
        };
        capacity_digest!(stream, layer, "layer_input", &input, n * HIDDEN * 2, n);
        if self.dump_layer {
            self.dump_point(stream, Some(layer), layer_dump::Point::AttnIn, &input)?;
        }
        super::capacity::host_mark(13, &mut since);
        let packed = view(&self.scratch.packed, n * PACKED * 2);
        let gate = view(&self.scratch.gate, n * gate_width * 2);
        let overlap_gate = self.verify_shared_overlap
            && n <= self.dense.verify_shared_rows()
            && !self.dump_layer
            && !cfg!(feature = "digest");
        if overlap_gate {
            // Fork AttentionGate onto the side stream so it overlaps with QkvA, qkv norms,
            // QueryB, KV copy, and DSA index projections; joined before FMHA runs.
            self.dense
                .fork_capacity_bf16_to(stream, layer, Role::AttentionGate, n, &input, &gate)?;
            self.dense
                .project_capacity_bf16_to(stream, layer, Role::QkvA, n, &input, &packed)?;
        } else {
            self.dense.project_capacity_pair_bf16_to(
                stream,
                layer,
                n,
                &input,
                (Role::QkvA, &packed),
                (Role::AttentionGate, &gate),
                self.share_qkv_gate_quant,
            )?;
        }
        capacity_digest!(stream, layer, "qkv_a", &packed, n * PACKED * 2, n);
        capacity_digest!(stream, layer, "attention_gate", &gate, n * gate_width * 2, n);
        if self.dump_layer {
            self.dump_point(stream, Some(layer), layer_dump::Point::Gate, &gate)?;
        }
        super::capacity::host_mark(14, &mut since);
        let mut qa = view(&self.scratch.qa, n * QA_WIDTH * 2);
        self.norm.qkv(
            stream,
            layer,
            n,
            &packed,
            &mut qa,
            &mut view(&latent, latent.bytes()),
            true,
        )?;
        capacity_digest!(stream, layer, "q_a", &qa, n * QA_WIDTH * 2, n);
        capacity_digest!(stream, layer, "latent", &latent, n * 512 * 2, n);
        super::capacity::host_mark(15, &mut since);
        self.dense
            .project_capacity_bf16_to(stream, layer, Role::QueryB, n, &qa, &query)?;
        capacity_digest!(stream, layer, "query", &query, n * heads * 256 * 2, n);
        super::capacity::host_mark(16, &mut since);
        unsafe {
            d2d_2d_async(
                stream,
                kv.ptr_at(0).cast_mut().cast(),
                576 * 2,
                packed.ptr_at(QA_WIDTH * 2).cast(),
                PACKED * 2,
                576 * 2,
                n,
            )
        }
        .map_err(error)?;
        capacity_digest!(stream, layer, "kv", &kv, n * 576 * 2, n);
        super::capacity::host_mark(17, &mut since);
        let key = view(&self.scratch.index_key, n * 144 * 2);
        let index = if let Some(iw) = self.index.run(stream, layer, n, &input, &key)? {
            let iq = view(&self.scratch.index_query, n * 16 * 128 * 2);
            self.dense
                .project_capacity_bf16_to(stream, layer, Role::IndexQuery, n, &qa, &iq)?;
            capacity_digest!(stream, layer, "index_key", &key, n * 144 * 2, n);
            capacity_digest!(stream, layer, "index_query", &iq, n * 16 * 128 * 2, n);
            Some(IndexProjection {
                query: iq,
                key_and_gates: key,
                token_key_norm: &iw.token_key_norm,
                w_val: &iw.w_val,
                w_gate: &iw.w_gate,
                ape: &iw.ape,
                key_norm: &iw.key_norm,
            })
        } else {
            None
        };
        if self.index_dump_layer {
            let dump = self.index_dump.as_mut().ok_or_else(|| error("an index dump flag without its dump"))?;
            index_dump::capture_inputs(dump, stream, layer, &input, &qa, index.as_ref().map(|i| (&i.key_and_gates, &i.query)))?;
        }
        if overlap_gate {
            self.dense.join_shared(stream)?;
        }
        super::capacity::host_mark(18, &mut since);
        Ok(Projections {
            query,
            kv,
            latent,
            index,
            // The DSA call's half of the index dump (its scores and selection), on a dumped layer only.
            index_dump: if self.index_dump_layer { self.index_dump.as_mut() } else { None },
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
        let heads = crate::hy4f_contract::layer_heads(usize::from(layer));
        let gate_width = heads * crate::hy4f_contract::V_HEAD_DIM as usize;
        if !self.active
            || !self.awaiting_attention
            || self.next_layer != layer
            || attention.bytes() != self.rows * gate_width * 2
        {
            return Err(error(
                "unexpected NN contribution phase or restored attention extent",
            ));
        }
        let n = self.rows;
        if n == 0 {
            if layer >= crate::hy4f_contract::FIRST_DENSE && self.moe.mega_enabled() {
                self.moe.run_mega_idle(stream, layer)?;
            } else if layer >= crate::hy4f_contract::FIRST_DENSE {
                self.arm_expert_rows(stream)?;
                self.moe.run(stream, layer, None)?;
                if self.dump_layer {
                    self.dump_gate_ups(stream, layer, 0, false)?;
                }
            }
        } else {
            let mut since = std::time::Instant::now();
            let gate = view(&self.scratch.gate, n * gate_width * 2);
            if self.dump_layer {
                self.dump_point(stream, Some(layer), layer_dump::Point::AttnOut, attention)?;
            }
            unsafe {
                hy4f_kernels::hy4f::ihc3072::launch_sigmoid_mul_bf16(
                    attention.ptr().cast_mut(),
                    attention.ptr(),
                    gate.ptr(),
                    n * gate_width,
                    stream,
                )
                .map_err(error)?;
            }
            capacity_digest!(stream, layer, "gated_attention", attention, n * gate_width * 2, n);
            if self.dump_layer {
                self.dump_point(stream, Some(layer), layer_dump::Point::AttnGated, attention)?;
            }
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
            if self.dump_layer {
                self.dump_point(stream, Some(layer), layer_dump::Point::AttnProj, &contribution)?;
            }
            // Hy4f sandwich norm after o_proj fused with iHC-3072 post -> MLP pre -> MLP RMSNorm.
            let post_proj_norm = self.weights.view(layer, "self_attn.post_proj_norm.weight")?;
            let mlp = if !self.dump_layer {
                self.ihc_post_pre_norm(stream, IhcSet::Attn, &post_proj_norm, layer, IhcSet::Mlp, 1, n)?
            } else {
                self.ihc_post_with_norm(stream, IhcSet::Attn, Some(&post_proj_norm), n)?;
                self.dump_streams(stream, Some(layer), layer_dump::Point::XMid)?;
                self.ihc_pre(stream, layer, IhcSet::Mlp, n)?;
                self.dump_pre(stream, layer, IhcSet::Mlp)?;
                self.norm.ihc_norm_bf16(stream, layer, n, 1)?
            };
            super::capacity::host_mark(8, &mut since);
            capacity_digest!(stream, layer, "mlp_input", &mlp, n * HIDDEN * 2, n);
            if self.dump_layer {
                self.dump_point(stream, Some(layer), layer_dump::Point::MlpIn, &mlp)?;
            }
            self.mlp_bf16(stream, layer, n, &mlp, &mut since)?;
            if self.dump_layer {
                let output = self.norm.contribution_bf16(stream, n)?;
                self.dump_point(stream, Some(layer), layer_dump::Point::MlpOut, &output)?;
            }
        }
        self.awaiting_attention = false;
        self.next_layer += 1;
        Ok(())
    }
    /// Hy4f MLP half of a layer on BF16 operands:
    /// - Layer 0: Dense BF16 MLP (`3072 -> 13824 -> 3072`, no clamp).
    /// - Layers 1..41 (LatentMoE):
    ///   1. Shared expert BF16 MLP (`3072 -> 1536 -> 3072`, no clamp) -> `shared`
    ///   2. Router (`512`, top-16 sigmoid + bias, renorm * `3.998`) on `mlp` -> `(ids, weights)`
    ///   3. `routed_expert_down_proj` (`3072 -> 1536` BF16) -> `latent_in`
    ///   4. DeepEP EP8 + 64 local FP8 experts (`1536 -> 1536`, SwiGLU clamp `10.0`) -> `routed_latent`
    ///   5. `routed_expert_up_proj` (`1536 -> 3072` BF16) -> `routed_up`
    ///   6. Unscaled BF16 merge `contribution = routed_up + shared` (sandwich norm `combine_output_norm`
    ///      is fused into the immediately following `ihc3072_post`).
    fn mlp_bf16(
        &mut self,
        stream: &Stream,
        layer: u16,
        n: usize,
        mlp: &DeviceBuf,
        since: &mut std::time::Instant,
    ) -> Result<()> {
        let mut contribution = self.norm.contribution_bf16(stream, n)?;
        if layer < crate::hy4f_contract::FIRST_DENSE {
            self.dense
                .project_bf16_mlp_to_bf16(stream, layer, n as u32, mlp, &mut contribution, true)?;
            super::capacity::host_mark(9, since);
            capacity_digest!(stream, layer, "merged_bf16", &contribution, n * HIDDEN * 2, n);
            super::capacity::host_mark(12, since);
            return Ok(());
        }
        if self.moe.mega_enabled() {
            return self.mega_layer(stream, layer, n, mlp, since);
        }
        let mut shared = view(&self.scratch.shared, n * HIDDEN * 2);
        // Combine overlap (bitwise identical): quantize latent_in into MoE frame, submit MoE
        // with combine left on DeepEP's comm stream, run the BF16 shared expert beside it on
        // the remaining 84 SMs, then wait for combine, project routed_up, and merge.
        let shared_bf16 = self.dense.is_bf16(layer, Role::GateUp);
        let beside_combine =
            shared_bf16 && self.shared_bf16_overlap && self.dense.is_bf16(layer, Role::Down);
        if let Some(combine_sms) =
            self.moe.combine_overlap().filter(|_| self.dense.overlaps_combine() && beside_combine)
        {
            let mut ids = view(&self.scratch.ids, n * TOP_K * 4);
            let mut weights = view(&self.scratch.weights, n * TOP_K * 4);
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
            capacity_digest!(stream, layer, "router_ids", &ids, n * TOP_K * 4, n);
            capacity_digest!(stream, layer, "router_weights", &weights, n * TOP_K * 4, n);
            if self.dump_layer {
                self.dump_router(stream, layer, n)?;
            }
            let latent_in = view(&self.scratch.latent_in, n * LATENT * 2);
            self.dense
                .project_capacity_bf16_to(stream, layer, Role::RoutedDown, n, mlp, &latent_in)?;
            self.dense
                .quantize_into_frame(stream, n as u32, &latent_in, self.moe.input_frame())?;
            super::capacity::host_mark(9, since);
            self.arm_expert_rows(stream)?;
            self.moe.submit_overlapped(stream, layer, &latent_in, &ids, &weights)?;
            self.dense.project_bf16_mlp_to_bf16_beside_combine(
                stream,
                layer,
                n as u32,
                mlp,
                &mut shared,
                combine_sms,
            )?;
            capacity_digest!(stream, layer, "shared_bf16", &shared, n * HIDDEN * 2, n);
            let routed_up = view(&self.scratch.routed_up, n * HIDDEN * 2);
            let (dense, router, dump, dump_layer) = (&self.dense, &self.router, &mut self.dump, self.dump_layer);
            let mut merge = |routed_latent: &DeviceBuf| -> Result<()> {
                dense.project_capacity_bf16_to(stream, layer, Role::RoutedUp, n, routed_latent, &routed_up)?;
                if dump_layer {
                    dump_merge_operands(dump, stream, layer, &routed_up, &shared)?;
                }
                router.merge_bf16(stream, &routed_up, &shared, &mut contribution, n * HIDDEN)
            };
            self.moe.finish_overlapped(stream, layer, Output::ConsumeBf16(&mut merge))?;
            if self.dump_layer {
                self.dump_gate_ups(stream, layer, n, false)?;
            }
            super::capacity::host_mark(11, since);
            capacity_digest!(stream, layer, "merged_bf16", &self.norm.contribution_bf16(stream, n)?, n * HIDDEN * 2, n);
            super::capacity::host_mark(12, since);
            return Ok(());
        }
        // Serial fallback: shared expert BF16 MLP before router/MoE.
        self.dense
            .project_bf16_mlp_to_bf16(stream, layer, n as u32, mlp, &mut shared, true)?;
        super::capacity::host_mark(9, since);
        capacity_digest!(stream, layer, "shared_bf16", &shared, n * HIDDEN * 2, n);
        // 2. Router (512 experts, top-16, renorm * 3.998 inside topk).
        let mut ids = view(&self.scratch.ids, n * TOP_K * 4);
        let mut weights = view(&self.scratch.weights, n * TOP_K * 4);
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
        capacity_digest!(stream, layer, "router_ids", &ids, n * TOP_K * 4, n);
        capacity_digest!(stream, layer, "router_weights", &weights, n * TOP_K * 4, n);
        if self.dump_layer {
            self.dump_router(stream, layer, n)?;
        }
        // 3. LatentMoE down-projection (3072 -> 1536 BF16).
        let latent_in = view(&self.scratch.latent_in, n * LATENT * 2);
        self.dense
            .project_capacity_bf16_to(stream, layer, Role::RoutedDown, n, mlp, &latent_in)?;
        self.arm_expert_rows(stream)?;
        // 4-6. DeepEP EP8 in 1536 latent dim -> routed_expert_up_proj (1536 -> 3072) -> merge with shared.
        let routed_up = view(&self.scratch.routed_up, n * HIDDEN * 2);
        let (dense, router, dump, dump_layer) = (&self.dense, &self.router, &mut self.dump, self.dump_layer);
        let mut merge = |routed_latent: &DeviceBuf| -> Result<()> {
            dense.project_capacity_bf16_to(stream, layer, Role::RoutedUp, n, routed_latent, &routed_up)?;
            if dump_layer {
                dump_merge_operands(dump, stream, layer, &routed_up, &shared)?;
            }
            router.merge_bf16(stream, &routed_up, &shared, &mut contribution, n * HIDDEN)
        };
        let active = Active {
            input: &latent_in,
            input_bf16: true,
            ids: &ids,
            weights: &weights,
            output: Output::ConsumeBf16(&mut merge),
        };
        self.moe.run(stream, layer, Some(active))?;
        if self.dump_layer {
            self.dump_gate_ups(stream, layer, n, false)?;
        }
        super::capacity::host_mark(11, since);
        capacity_digest!(stream, layer, "merged_bf16", &self.norm.contribution_bf16(stream, n)?, n * HIDDEN * 2, n);
        super::capacity::host_mark(12, since);
        Ok(())
    }
    /// The MoE half of a layer with Mega MoE (`HY4F_MEGA_MOE`): the shared expert alone on the
    /// stream, the router, then DeepGEMM's fused kernel (dispatch, the routed experts, combine)
    /// and the release merge, `bf16(fma(routed, routed_scaling, shared))`. The shared expert
    /// cannot run beside the fused kernel's combine as it does beside the release combine: the
    /// kernel holds every SM from its dispatch to its combine.
    fn mega_layer(
        &mut self,
        stream: &Stream,
        layer: u16,
        n: usize,
        mlp: &DeviceBuf,
        since: &mut std::time::Instant,
    ) -> Result<()> {
        if self.dump_layer {
            return Err(error("the layer dump reads the release MoE layer's workspace; not with HY4F_MEGA_MOE"));
        }
        // `mlp` is the contribution buffer: the shared MLP, the router and the fused kernel's
        // pre-dispatch read it, in stream order, before the merge writes it.
        let mut contribution = self.norm.contribution_bf16(stream, n)?;
        let mut shared = view(&self.scratch.shared, n * HIDDEN * 2);
        let overlap_shared = self.verify_shared_overlap
            && n <= self.dense.verify_shared_rows()
            && !cfg!(feature = "digest");
        if overlap_shared {
            // Fork the shared BF16 MLP onto the side stream beside router + routed_down, then join
            // BEFORE persistent 148-SM Mega MoE launches (deadlock-free, bitwise identical, and
            // captured as a parallel fork/join DAG inside Mega MoE CUDA graphs).
            self.dense
                .fork_verify_shared_mlp(stream, layer, n as u32, mlp, &mut shared)?;
        } else {
            self.dense
                .project_bf16_mlp_to_bf16(stream, layer, n as u32, mlp, &mut shared, true)?;
        }
        super::capacity::host_mark(9, since);
        if !overlap_shared {
            capacity_digest!(stream, layer, "shared_bf16", &shared, n * HIDDEN * 2, n);
        }
        let mut ids = view(&self.scratch.ids, n * TOP_K * 4);
        let mut weights = view(&self.scratch.weights, n * TOP_K * 4);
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
        capacity_digest!(stream, layer, "router_ids", &ids, n * TOP_K * 4, n);
        capacity_digest!(stream, layer, "router_weights", &weights, n * TOP_K * 4, n);
        // LatentMoE down-projection (3072 -> 1536 BF16), Mega MoE in 1536 latent dim, up-projection (1536 -> 3072 BF16).
        let latent_in = view(&self.scratch.latent_in, n * LATENT * 2);
        self.dense
            .project_capacity_bf16_to(stream, layer, Role::RoutedDown, n, mlp, &latent_in)?;
        if overlap_shared {
            self.dense.join_shared(stream)?;
        }
        let routed_latent = view(&self.scratch.routed, n * LATENT * 2);
        self.moe.run_mega(stream, layer, n, &latent_in, &ids, &weights, &routed_latent)?;
        let routed_up = view(&self.scratch.routed_up, n * HIDDEN * 2);
        self.dense
            .project_capacity_bf16_to(stream, layer, Role::RoutedUp, n, &routed_latent, &routed_up)?;
        self.router.merge_bf16(stream, &routed_up, &shared, &mut contribution, n * HIDDEN)?;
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
            || self.next_layer != TRUNK_LAYERS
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
            let count = last_rows.len();
            // iHC: the last MLP output joins the residual streams, the head (on the pre kernel,
            // its weights zero-padded, criterion P) reduces them, then model.norm. Only the
            // output rows need them: they run on `count` rows in output
            // order (compact row i = step row last_rows[i]), the step's first rows in place or
            // the gathered rows in the head scratch; with the MTP layer, on every row in place.
            // `count` is at most `max_outputs` (the logits bound above), the head scratch's rows.
            let plan = head_rows(last_rows, self.mtp.is_some());
            let (run, step_rows) = match plan {
                HeadRows::All => (self.rows, None),
                HeadRows::Prefix | HeadRows::Gather => (count, Some(last_rows)),
            };
            let (x, output, post) = if plan == HeadRows::Gather {
                self.gather_head_rows(stream, last_rows)?;
                (
                    view(&self.scratch.head_x, run * HC * HIDDEN * 2),
                    view(&self.scratch.head_output, run * HIDDEN * 2),
                    view(&self.scratch.head_post, run * HC * 4),
                )
            } else {
                (
                    view(&self.ihc.x, run * HC * HIDDEN * 2),
                    self.norm.contribution_bf16(stream, run)?,
                    view(&self.ihc.post[IhcSet::Mlp as usize], run * HC * 4),
                )
            };
            // Final layer's MLP output joins residual streams with combine_output_norm, then iHC-3072 head.
            let final_mlp_norm = self.weights.view(TRUNK_LAYERS - 1, "mlp.combine_output_norm.weight")?;
            unsafe {
                hy4f_kernels::hy4f::ihc3072::launch_ihc3072_post(
                    x.ptr().cast_mut(),
                    output.ptr(),
                    post.ptr().cast::<f32>(),
                    final_mlp_norm.ptr(),
                    run as i32,
                    stream,
                )
                .map_err(error)?;
            }
            if self.dump_epoch {
                self.dump_head_point(stream, layer_dump::Point::XFinal, &x, step_rows)?;
            }
            let out = self.norm.carried_bf16(stream, run)?;
            unsafe {
                hy4f_kernels::hy4f::ihc3072::launch_ihc3072_head(
                    x.ptr(),
                    self.ihc.head_fn.ptr().cast::<f32>(),
                    self.ihc.head_scale.ptr().cast::<f32>(),
                    self.ihc.head_base.ptr().cast::<f32>(),
                    out.ptr().cast_mut(),
                    self.ihc.part.ptr().cast_mut().cast::<f32>(),
                    run as i32,
                    stream,
                )
                .map_err(error)?;
            }
            if self.dump_epoch {
                let reduced = self.norm.carried_bf16(stream, run)?;
                self.dump_head_point(stream, layer_dump::Point::HeadReduced, &reduced, step_rows)?;
            }
            self.norm.ihc_final_norm_bf16(stream, run)?;
            if self.dump_epoch {
                let normed = self.norm.contribution_bf16(stream, run)?;
                self.dump_head_point(stream, layer_dump::Point::FinalNorm, &normed, step_rows)?;
            }
            // DFly: the head rows' final hidden (the lm_head input), the slot-0 fusion's input
            // of the draft pass after this step; output row i is row i here (no MTP layer).
            if self.dfly.is_some() {
                self.dfly_capture(stream, plan, count)?;
            }
            let weight = self.weights.view(super::GLOBAL_LAYER, "lm_head.weight")?;
            if plan != HeadRows::All || last_rows.iter().enumerate().all(|(index, &row)| index == row) {
                // Output i sits in row i (the compact rows, or every verify row an output row):
                // the prefix widens in one launch instead of one launch per row, byte for byte
                // the same values.
                let mut inputs = view(&self.scratch.head_input, count * HIDDEN * 4);
                self.norm.final_rows(stream, run, count, &mut inputs)?;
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
        if self.dump_epoch {
            // The step's dump ends with the trunk head: its index, written atomically.
            self.dump_epoch = false;
            self.dump_layer = false;
            self.dump
                .as_mut()
                .ok_or_else(|| error("a layer dump flag without its dump"))?
                .finish_epoch()?;
        }
        if self.index_dump_epoch {
            // The index dump's step ends with the trunk head as well.
            self.index_dump_epoch = false;
            self.index_dump_layer = false;
            self.index_dump
                .as_mut()
                .ok_or_else(|| error("an index dump flag without its dump"))?
                .finish_epoch()?;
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
            || self.next_layer != TRUNK_LAYERS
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
            hy4f_kernels::hy4f::r4_group_rows::mtp_patch_ids(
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
        hy4f_kernels::hy4f::r4_group_rows::embedding_gather(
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
                hy4f_kernels::hy4f::r4_group_rows::embedding_gather(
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
            hy4f_kernels::hy4f::r4_group_rows::embedding_gather(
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
    /// Whether Mega MoE is active on this NN owner.
    pub(super) fn is_mega_moe(&self) -> bool {
        self.moe.mega_enabled()
    }
    /// Whether Engram uses the CUDA-graph-capturable NVLink P2P backend (or is absent).
    pub(super) fn engram_is_nvlink_p2p(&self) -> bool {
        self.engram.as_ref().is_none_or(|e| e.is_nvlink_p2p())
    }
    /// Whether any diagnostic dump selects `epoch` (dumped steps must stay eager).
    pub(super) fn dump_selects_epoch(&self, epoch: u64) -> bool {
        self.dump.as_ref().is_some_and(|d| d.selects_epoch(epoch)) || self.index_dump.is_some()
    }
    /// Advance host state after replaying a captured Mega MoE + DFly2 target graph (`stage_tokens`
    /// already ran before replay) and return the output logits row views.
    pub(super) fn finish_mega_graph_replay(&mut self, rows: usize, end: HostState) -> Vec<DeviceBuf> {
        self.rows = end.rows;
        self.next_layer = end.next_layer;
        self.awaiting_attention = end.awaiting_attention;
        self.head_done = end.head_done;
        self.mtp_ready = end.mtp_ready;
        self.active = end.active;
        if let Some(dfly) = self.dfly.as_mut() {
            dfly.target_rows = rows;
        }
        (0..rows)
            .map(|index| {
                DeviceBuf::from_dev_ptr(self.scratch.logits.ptr_at(index * VOCAB * 4).cast_mut(), VOCAB * 4)
            })
            .collect()
    }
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
    /// work. The caller runs this inside `hy4f_kernels::host::stage_only` and then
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
        if self.dump.as_ref().is_some_and(|dump| dump.selects_epoch(epoch)) {
            return Err(error("a dumped step must run eagerly, not as a graph replay"));
        }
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
    /// inside `hy4f_kernels::host::stage_only`. Leaves `end`, the captured step's final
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
    /// This rank's routed expert banks as allocated (the `ready` event's `routed_bank`).
    pub(super) fn routed_bank_bytes(&self) -> crate::r5_native_moe::RoutedBankBytes {
        self.moe.routed_bank_bytes()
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
/// The DFly2 draft pass on the NN owner (see `capacity_dfly.rs`): after a complete target step,
/// `dfly_begin` (block embedding and slot-0 fusion), per draft layer `dfly_prepare` and
/// `dfly_finish_layer` around the caller's MLA append and sparse attention, then `dfly_heads`
/// (final norm, hidden correction and LM head per draft slot, chained on the device).
impl Layers {
    /// DFly2's weights, after the target's dense banks are packed and the (trunk-only) norm
    /// runtime opened: the draft layers' and the shared key's dense packs, the draft layers'
    /// norms (norm sets 78 to 82) and the shared vectors (`DflyWeights::open`). Once, cold.
    pub(super) fn open_dfly_weights(&mut self, source: &dfly::w1::DflyCheckpoint) -> Result<()> {
        if self.dfly_weights.is_some() || self.dfly.is_some() || self.mtp.is_some() || self.active {
            return Err(error("DFly2's weights load once, cold, without the MTP layer"));
        }
        let stream = self.owner.lock().map_err(error)?;
        let weights = dfly::w1::DflyWeights::open(self.owner.clone(), &stream, source, &mut self.dense, &mut self.norm)?;
        drop(stream);
        eprintln!(
            "HY4F_DFLY_WEIGHTS rank={} entries={} dense_bytes={}",
            self.rank,
            source.table().len(),
            weights.dense_bytes()
        );
        self.dfly_weights = Some(weights);
        Ok(())
    }

    /// Install the drafter with its weights (`open_dfly_weights`), for at most `max_requests`
    /// requests a pass, `max_outputs` head rows a step and draft blocks of `block` rows (K + 1, 2
    /// to `dfly::BLOCK`) (cold, after the startup memory check, before the first step).
    pub(super) fn install_dfly(&mut self, max_outputs: usize, max_requests: usize, block: usize) -> Result<()> {
        if self.dfly.is_some()
            || self.dfly_weights.is_none()
            || self.mtp.is_some()
            || self.active
            || max_requests == 0
            || !(2..=dfly::BLOCK).contains(&block)
            || max_requests * block > max_outputs
            || max_requests * block > self.max_rows
            || max_outputs > self.scratch.head_input.bytes() / (HIDDEN * 4)
        {
            return Err(error("the drafter is installed once, cold, without the MTP layer, within the row budgets"));
        }
        let weights = self.dfly_weights.take().ok_or_else(|| error("DFly2's weights are not open"))?;
        self.dfly = Some(DflyNn::open(weights, max_outputs, max_requests, block)?);
        Ok(())
    }

    /// `finish`: the first `count` final-norm rows (the head rows, in output order) into the
    /// drafter's target hidden.
    fn dfly_capture(&mut self, stream: &Stream, plan: HeadRows, count: usize) -> Result<()> {
        let dfly = self.dfly.as_mut().ok_or_else(|| error("the drafter is not installed"))?;
        if plan == HeadRows::All || count > dfly.max_outputs {
            return Err(error("the drafter's target hidden needs the head rows first, within its rows"));
        }
        let normed = self.norm.contribution_bf16(stream, count)?;
        unsafe { d2d_async(stream, dfly.target_hidden.ptr().cast_mut(), normed.ptr(), count * HIDDEN * 2) }
            .map_err(error)?;
        dfly.target_rows = count;
        Ok(())
    }

    /// Host validation and async H2D staging for a DFly2 draft pass (all H2D runs before CUDA
    /// graph capture/replay: block token ids, target head sources, initial bonus tokens, and
    /// identity patch destinations).
    pub(super) fn dfly_stage_pass(
        &mut self,
        stream: &Stream,
        ids: &[u32],
        sources: &[u32],
        bonus: &[u32],
    ) -> Result<()> {
        self.check(stream)?;
        let requests = sources.len();
        let rows = ids.len();
        {
            let dfly = self.dfly.as_ref().ok_or_else(|| error("the drafter is not installed"))?;
            if self.active
                || dfly.pass.is_some()
                || requests == 0
                || requests > dfly.max_requests
                || rows != requests * dfly.block
                || rows > self.max_rows
                || bonus.len() != requests
                || ids.iter().any(|&t| t as usize >= VOCAB)
                || bonus.iter().any(|&t| t as usize >= VOCAB)
                || sources.iter().any(|&row| row as usize >= dfly.target_rows)
            {
                return Err(error("draft pass refused: an open step, rows, tokens or a source outside the target rows"));
            }
        }
        let id_bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        h2d_async(&mut self.scratch.token_ids, 0, &id_bytes, &self.scratch.token_stage, 0, stream).map_err(error)?;
        let dfly = self.dfly.as_mut().ok_or_else(|| error("the drafter is not installed"))?;
        let src_bytes: Vec<u8> = sources.iter().flat_map(|t| t.to_le_bytes()).collect();
        h2d_async(&mut dfly.sources, 0, &src_bytes, &dfly.stage, dfly.max_requests * 4, stream).map_err(error)?;
        let bonus_bytes: Vec<u8> = bonus.iter().flat_map(|t| t.to_le_bytes()).collect();
        h2d_async(&mut dfly.ids, 0, &bonus_bytes, &dfly.stage, 0, stream).map_err(error)?;
        let identity: Vec<u8> = (0..requests as i32).flat_map(i32::to_le_bytes).collect();
        h2d_async(&mut dfly.dest, 0, &identity, &dfly.stage, 2 * dfly.max_requests * 4, stream).map_err(error)?;
        Ok(())
    }

    /// Pure device-side DFly2 embedding gather and slot-0 fusion (after [`Self::dfly_stage_pass`],
    /// CUDA-graph capturable).
    pub(super) fn dfly_begin_device(&mut self, stream: &Stream, rows: usize, requests: usize) -> Result<()> {
        self.check(stream)?;
        let embedding = self.weights.view(super::GLOBAL_LAYER, "embed_tokens.weight")?;
        if embedding.bytes() != VOCAB * HIDDEN * 2 {
            return Err(error("actual embedding checkpoint extent changed"));
        }
        let carried = self.norm.carried_bf16(stream, rows)?;
        hy4f_kernels::hy4f::r4_group_rows::embedding_gather(
            stream,
            &embedding,
            &mut view(&carried, rows * HIDDEN * 2),
            &self.scratch.token_ids,
            rows,
            VOCAB,
            HIDDEN * 2,
        )
        .map_err(error)?;
        let dfly = self.dfly.as_mut().ok_or_else(|| error("the drafter is not installed"))?;
        let row = HIDDEN * 2;
        let block_pitch = dfly.block * row;
        unsafe { d2d_2d_async(stream, dfly.e0.ptr().cast_mut(), row, carried.ptr(), block_pitch, row, requests) }
            .map_err(error)?;
        hy4f_kernels::hy4f::r4_group_rows::embedding_gather(
            stream,
            &dfly.target_hidden,
            &mut view(&dfly.hidden, requests * row),
            &dfly.sources,
            requests,
            dfly.max_outputs,
            row,
        )
        .map_err(error)?;
        let normed = view(&dfly.normed, requests * row);
        for (input, weight, offset) in [(&dfly.e0, dfly.weights.enorm(), 0), (&dfly.hidden, dfly.weights.hnorm(), row)] {
            self.norm.rms_norm_bf16_with(stream, &view(input, requests * row), weight, &normed, requests)?;
            unsafe { d2d_2d_async(stream, dfly.concat.ptr_at(offset).cast_mut(), 2 * row, normed.ptr(), row, row, requests) }
                .map_err(error)?;
        }
        let fused = view(&dfly.fused, requests * row);
        self.dense.project_generic_bf16_to(
            stream,
            dfly::DFLY_SHARED_KEY,
            Role::Fusion,
            &view(&dfly.concat, requests * 2 * row),
            requests,
            &fused,
        )?;
        let mut out = view(&dfly.corrected, requests * row);
        hy4f_kernels::hy4f::dfly_glue::gated_add_bf16(
            stream,
            &view(&dfly.e0, requests * row),
            dfly.weights.fusion_gate(),
            &fused,
            &mut out,
            requests,
            HIDDEN,
        )
        .map_err(error)?;
        unsafe { d2d_2d_async(stream, carried.ptr().cast_mut(), block_pitch, out.ptr(), row, row, requests) }
            .map_err(error)?;
        dfly.pass = Some(DflyPass { rows, requests, next: 0, awaiting_attention: false, final_normed: false });
        Ok(())
    }

    /// Pure device-side DFly2 chained heads (after [`Self::dfly_stage_pass`] and
    /// [`Self::dfly_final_norm`], CUDA-graph capturable).
    pub(super) fn dfly_heads_device(
        &mut self,
        stream: &Stream,
        greedy: &mut hy4f_kernels::hy4f::r5_greedy::RowsWorkspace,
        stages: &[DeviceBuf],
    ) -> Result<()> {
        self.check(stream)?;
        let dfly = self.dfly.as_ref().ok_or_else(|| error("the drafter is not installed"))?;
        let pass = dfly.pass.ok_or_else(|| error("no open draft pass"))?;
        let (n, requests, block) = (pass.rows, pass.requests, dfly.block);
        if !pass.final_normed || stages.len() + 1 != block {
            return Err(error("draft heads refused: no final norm or stages"));
        }
        let dfly = self.dfly.as_mut().ok_or_else(|| error("the drafter is not installed"))?;
        let hidden_all = self.norm.contribution_bf16(stream, n)?;
        let embedding = self.weights.view(super::GLOBAL_LAYER, "embed_tokens.weight")?;
        let head = self.weights.view(super::GLOBAL_LAYER, "lm_head.weight")?;
        let row = HIDDEN * 2;
        let hidden = view(&dfly.hidden, requests * row);
        let normed = view(&dfly.normed, requests * row);
        let previous = view(&dfly.e0, requests * row);
        let concat = view(&dfly.concat, requests * 2 * row);
        let delta = view(&dfly.delta, requests * row);
        let mut corrected = view(&dfly.corrected, requests * row);
        let mut inputs = view(&dfly.head_input, requests * HIDDEN * 4);
        let mut logits = view(&dfly.logits, requests * VOCAB * 4);
        for (j, stage) in (1..block).zip(stages) {
            if j > 1 {
                hy4f_kernels::hy4f::r4_group_rows::mtp_patch_ids(
                    stream,
                    &mut dfly.ids,
                    greedy.results(),
                    &dfly.dest,
                    requests,
                    requests,
                    VOCAB,
                )
                .map_err(error)?;
            }
            unsafe {
                d2d_2d_async(stream, hidden.ptr().cast_mut(), row, hidden_all.ptr_at(j * row), block * row, row, requests)
            }
            .map_err(error)?;
            hy4f_kernels::hy4f::r4_group_rows::embedding_gather(
                stream,
                &embedding,
                &mut view(&previous, previous.bytes()),
                &dfly.ids,
                requests,
                VOCAB,
                row,
            )
            .map_err(error)?;
            for (input, weight, offset) in
                [(&hidden, dfly.weights.hidden_norm(), 0), (&previous, dfly.weights.embed_norm(), row)]
            {
                self.norm.rms_norm_bf16_with(stream, input, weight, &normed, requests)?;
                unsafe { d2d_2d_async(stream, concat.ptr_at(offset).cast_mut(), 2 * row, normed.ptr(), row, row, requests) }
                    .map_err(error)?;
            }
            self.dense.dfly_correction_mlp(stream, &concat, requests, &delta)?;
            hy4f_kernels::hy4f::r4_group_rows::moe_merge_bf16(stream, &delta, &hidden, &mut corrected, requests * HIDDEN, 1.0)
                .map_err(error)?;
            r5_widen_on_decode_stream(stream, &corrected, &mut inputs, requests * HIDDEN).map_err(error)?;
            self.head.run_rows(stream, &head, &inputs, &mut logits, requests)?;
            greedy.launch_and_queue(stream, &logits, requests as u32, stage).map_err(error)?;
        }
        dfly.pass = None;
        Ok(())
    }

    /// Host-side state advance after replaying a captured DFly2 draft graph.
    pub(super) fn dfly_finish_graph_replay(&mut self) {
        if let Some(dfly) = self.dfly.as_mut() {
            dfly.pass = None;
        }
    }

    /// Open a draft pass over `ids` (K + 1 rows per request, in plan order: the bonus token,
    /// then mask tokens) whose request `r` reads target head row `sources[r]`. The embedding
    /// rows become the residual stream; block row 0 of each request takes the slot-0 fusion,
    /// `e0 + gate * eh_proj(cat(enorm(e0), hnorm(h_target)))`.
    pub(super) fn dfly_begin(&mut self, stream: &Stream, ids: &[u32], sources: &[u32]) -> Result<()> {
        self.check(stream)?;
        let requests = sources.len();
        let rows = ids.len();
        {
            let dfly = self.dfly.as_ref().ok_or_else(|| error("the drafter is not installed"))?;
            if self.active
                || dfly.pass.is_some()
                || requests == 0
                || requests > dfly.max_requests
                || rows != requests * dfly.block
                || rows > self.max_rows
                || ids.iter().any(|&t| t as usize >= VOCAB)
                || sources.iter().any(|&row| row as usize >= dfly.target_rows)
            {
                return Err(error("draft pass refused: an open step, rows, tokens or a source outside the target rows"));
            }
        }
        let embedding = self.weights.view(super::GLOBAL_LAYER, "embed_tokens.weight")?;
        if embedding.bytes() != VOCAB * HIDDEN * 2 {
            return Err(error("actual embedding checkpoint extent changed"));
        }
        // The block's embedding rows, straight into the residual stream (the carried buffer).
        let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        h2d_async(&mut self.scratch.token_ids, 0, &bytes, &self.scratch.token_stage, 0, stream).map_err(error)?;
        let carried = self.norm.carried_bf16(stream, rows)?;
        hy4f_kernels::hy4f::r4_group_rows::embedding_gather(
            stream,
            &embedding,
            &mut view(&carried, rows * HIDDEN * 2),
            &self.scratch.token_ids,
            rows,
            VOCAB,
            HIDDEN * 2,
        )
        .map_err(error)?;
        let dfly = self.dfly.as_mut().ok_or_else(|| error("the drafter is not installed"))?;
        let row = HIDDEN * 2;
        let block_pitch = dfly.block * row;
        // e0: block row 0 of each request; h: each request's target head row.
        unsafe { d2d_2d_async(stream, dfly.e0.ptr().cast_mut(), row, carried.ptr(), block_pitch, row, requests) }
            .map_err(error)?;
        let bytes: Vec<u8> = sources.iter().flat_map(|t| t.to_le_bytes()).collect();
        h2d_async(&mut dfly.sources, 0, &bytes, &dfly.stage, dfly.max_requests * 4, stream).map_err(error)?;
        hy4f_kernels::hy4f::r4_group_rows::embedding_gather(
            stream,
            &dfly.target_hidden,
            &mut view(&dfly.hidden, requests * row),
            &dfly.sources,
            requests,
            dfly.max_outputs,
            row,
        )
        .map_err(error)?;
        // cat(enorm(e0), hnorm(h)), embedding half first (the reference's order).
        let normed = view(&dfly.normed, requests * row);
        for (input, weight, offset) in [(&dfly.e0, dfly.weights.enorm(), 0), (&dfly.hidden, dfly.weights.hnorm(), row)] {
            self.norm.rms_norm_bf16_with(stream, &view(input, requests * row), weight, &normed, requests)?;
            unsafe { d2d_2d_async(stream, dfly.concat.ptr_at(offset).cast_mut(), 2 * row, normed.ptr(), row, row, requests) }
                .map_err(error)?;
        }
        let fused = view(&dfly.fused, requests * row);
        self.dense.project_generic_bf16_to(
            stream,
            dfly::DFLY_SHARED_KEY,
            Role::Fusion,
            &view(&dfly.concat, requests * 2 * row),
            requests,
            &fused,
        )?;
        // e0 + gate * fused (per-channel gate), then back into block row 0.
        let mut out = view(&dfly.corrected, requests * row);
        hy4f_kernels::hy4f::dfly_glue::gated_add_bf16(
            stream,
            &view(&dfly.e0, requests * row),
            dfly.weights.fusion_gate(),
            &fused,
            &mut out,
            requests,
            HIDDEN,
        )
        .map_err(error)?;
        unsafe { d2d_2d_async(stream, carried.ptr().cast_mut(), block_pitch, out.ptr(), row, row, requests) }
            .map_err(error)?;
        dfly.pass = Some(DflyPass { rows, requests, next: 0, awaiting_attention: false, final_normed: false });
        Ok(())
    }

    /// Draft layer `index`'s input norm (plain on the embedding for the first, fused with the
    /// residual add after it) and its attention projections: q_a ++ kv_a, the output gate's
    /// logits, the q_a / kv_a norms, q_b and the 576-wide KV split. No iHC, no indexer.
    pub(super) fn dfly_prepare<'a>(&'a mut self, stream: &Stream, index: usize) -> Result<DflyProjections<'a>> {
        self.check(stream)?;
        let pass = self.dfly.as_ref().and_then(|d| d.pass).ok_or_else(|| error("no open draft pass"))?;
        if pass.next != index || pass.awaiting_attention || index >= dfly::DFLY_LAYERS {
            return Err(error("unexpected draft layer"));
        }
        let key = dfly::DFLY_FIRST_KEY + index as u16;
        let n = pass.rows;
        let input = if index == 0 {
            self.norm.start_bf16(stream, key, n)?
        } else {
            // The previous layer's MLP output joins the residual, then input_layernorm (the
            // input argument is read for layer 0 only).
            self.norm.before_layer_bf16(stream, key, n, &self.scratch.embedding)?
        };
        let dfly_heads = crate::hy4f_contract::DSA_HEADS as usize;
        let dfly_gate_w = dfly_heads * crate::hy4f_contract::V_HEAD_DIM as usize;
        let packed = view(&self.scratch.packed, n * PACKED * 2);
        let gate = view(&self.scratch.gate, n * dfly_gate_w * 2);
        self.dense.project_capacity_pair_bf16_to(
            stream,
            key,
            n,
            &input,
            (Role::QkvA, &packed),
            (Role::AttentionGate, &gate),
            self.share_qkv_gate_quant,
        )?;
        let mut qa = view(&self.scratch.qa, n * QA_WIDTH * 2);
        let latent = view(&self.scratch.latent, n * 512 * 2);
        self.norm.qkv(stream, key, n, &packed, &mut qa, &mut view(&latent, latent.bytes()), true)?;
        let query = view(&self.scratch.query, n * dfly_heads * 256 * 2);
        self.dense.project_capacity_bf16_to(stream, key, Role::QueryB, n, &qa, &query)?;
        let kv = view(&self.scratch.kv, n * 576 * 2);
        unsafe { d2d_2d_async(stream, kv.ptr().cast_mut().cast(), 576 * 2, packed.ptr_at(QA_WIDTH * 2).cast(), PACKED * 2, 576 * 2, n) }
            .map_err(error)?;
        if let Some(pass) = self.dfly.as_mut().and_then(|d| d.pass.as_mut()) {
            pass.awaiting_attention = true;
        }
        Ok(DflyProjections { query, kv, latent, _owner: PhantomData })
    }

    /// Draft layer `index` after its attention (`attention`: the restored values, `[rows, 64,
    /// 256]` BF16): the output gate (sigmoid-mul in place), o_proj, the residual add with the
    /// post-attention norm, and the dense MLP (gate, up, SiLU * up, down; no clamp).
    pub(super) fn dfly_finish_layer(&mut self, stream: &Stream, index: usize, attention: &DeviceBuf) -> Result<()> {
        self.check(stream)?;
        let pass = self.dfly.as_ref().and_then(|d| d.pass).ok_or_else(|| error("no open draft pass"))?;
        let n = pass.rows;
        let dfly_heads = crate::hy4f_contract::DSA_HEADS as usize;
        let dfly_gate_w = dfly_heads * crate::hy4f_contract::V_HEAD_DIM as usize;
        if pass.next != index || !pass.awaiting_attention || attention.bytes() != n * dfly_gate_w * 2 {
            return Err(error("unexpected draft layer contribution or restored attention extent"));
        }
        let key = dfly::DFLY_FIRST_KEY + index as u16;
        let gate = view(&self.scratch.gate, n * dfly_gate_w * 2);
        unsafe {
            hy4f_kernels::hy4f::ihc3072::launch_sigmoid_mul_bf16(
                attention.ptr().cast_mut(),
                attention.ptr(),
                gate.ptr(),
                n * dfly_gate_w,
                stream,
            )
            .map_err(error)?;
        }
        let contribution = self.norm.contribution_bf16(stream, n)?;
        self.dense.project_attention_contribution(stream, key, n as u32, attention, &contribution, true)?;
        // Hy4f DFly2 sandwich norm: post_proj_norm after o_proj before residual add!
        let post_proj_norm_ptr = self
            .dfly
            .as_ref()
            .ok_or_else(|| error("the drafter is not installed"))?
            .weights
            .post_proj_norm(index)
            .ok_or_else(|| error("missing DFly2 post_proj_norm"))?
            .ptr();
        unsafe {
            hy4f_kernels::hy4f::ihc3072::launch_rmsnorm3072_bf16(
                contribution.ptr(),
                post_proj_norm_ptr,
                contribution.ptr().cast_mut(),
                n as i32,
                self.eps,
                stream,
            )
            .map_err(error)?;
        }
        let mlp = self.norm.after_attention_bf16(stream, key, n)?;
        let mut output = self.norm.contribution_bf16(stream, n)?;
        // In place: only the gate/up GEMMs read the input.
        self.dense.project_bf16_mlp_to_bf16(stream, key, n as u32, &mlp, &mut output, true)?;
        if let Some(pass) = self.dfly.as_mut().and_then(|d| d.pass.as_mut()) {
            pass.next += 1;
            pass.awaiting_attention = false;
        }
        Ok(())
    }

    /// After the last draft layer: the draft's final norm, `H = final_norm(x + residual)` into
    /// the contribution buffer (the rows the heads read).
    pub(super) fn dfly_final_norm(&mut self, stream: &Stream) -> Result<()> {
        self.check(stream)?;
        let dfly = self.dfly.as_mut().ok_or_else(|| error("the drafter is not installed"))?;
        let pass = dfly.pass.as_mut().ok_or_else(|| error("no open draft pass"))?;
        if pass.next != dfly::DFLY_LAYERS || pass.awaiting_attention || pass.final_normed {
            return Err(error("the draft's final norm follows its last layer, once"));
        }
        self.norm.final_norm_with(stream, pass.rows, dfly.weights.final_norm())?;
        pass.final_normed = true;
        Ok(())
    }

    /// The draft pass's end, after its final norm: for draft slot j = 1..=K, over
    /// every request at once:
    /// `h' = h_j + correction(cat(hidden_norm(h_j), embed_norm(embed(prev))))`, the target LM
    /// head on `h'` and its greedy key into `stages[j - 1]`. `prev` is the bonus token for the
    /// first slot, then the slot before's greedy token, patched on the device from its key
    /// (no host round trip). `bonus` is per request, plan order.
    pub(super) fn dfly_heads(
        &mut self,
        stream: &Stream,
        bonus: &[u32],
        greedy: &mut hy4f_kernels::hy4f::r5_greedy::RowsWorkspace,
        stages: &[DeviceBuf],
    ) -> Result<()> {
        self.check(stream)?;
        let dfly = self.dfly.as_ref().ok_or_else(|| error("the drafter is not installed"))?;
        let pass = dfly.pass.ok_or_else(|| error("no open draft pass"))?;
        let (n, requests, block) = (pass.rows, pass.requests, dfly.block);
        if !pass.final_normed
            || bonus.len() != requests
            || bonus.iter().any(|&t| t as usize >= VOCAB)
            || stages.len() + 1 != block
        {
            return Err(error("draft heads refused: no final norm, bonus tokens or stages"));
        }
        let dfly = self.dfly.as_mut().ok_or_else(|| error("the drafter is not installed"))?;
        let hidden_all = self.norm.contribution_bf16(stream, n)?;
        let embedding = self.weights.view(super::GLOBAL_LAYER, "embed_tokens.weight")?;
        let head = self.weights.view(super::GLOBAL_LAYER, "lm_head.weight")?;
        let row = HIDDEN * 2;
        let bytes: Vec<u8> = bonus.iter().flat_map(|t| t.to_le_bytes()).collect();
        h2d_async(&mut dfly.ids, 0, &bytes, &dfly.stage, 0, stream).map_err(error)?;
        let identity: Vec<u8> = (0..requests as i32).flat_map(i32::to_le_bytes).collect();
        h2d_async(&mut dfly.dest, 0, &identity, &dfly.stage, 2 * dfly.max_requests * 4, stream).map_err(error)?;
        let hidden = view(&dfly.hidden, requests * row);
        let normed = view(&dfly.normed, requests * row);
        let previous = view(&dfly.e0, requests * row);
        let concat = view(&dfly.concat, requests * 2 * row);
        let delta = view(&dfly.delta, requests * row);
        let mut corrected = view(&dfly.corrected, requests * row);
        let mut inputs = view(&dfly.head_input, requests * HIDDEN * 4);
        let mut logits = view(&dfly.logits, requests * VOCAB * 4);
        for (j, stage) in (1..block).zip(stages) {
            if j > 1 {
                // prev = the previous slot's draft, from its greedy keys.
                hy4f_kernels::hy4f::r4_group_rows::mtp_patch_ids(
                    stream,
                    &mut dfly.ids,
                    greedy.results(),
                    &dfly.dest,
                    requests,
                    requests,
                    VOCAB,
                )
                .map_err(error)?;
            }
            // h_j: block row j of every request.
            unsafe {
                d2d_2d_async(stream, hidden.ptr().cast_mut(), row, hidden_all.ptr_at(j * row), block * row, row, requests)
            }
            .map_err(error)?;
            hy4f_kernels::hy4f::r4_group_rows::embedding_gather(
                stream,
                &embedding,
                &mut view(&previous, previous.bytes()),
                &dfly.ids,
                requests,
                VOCAB,
                row,
            )
            .map_err(error)?;
            for (input, weight, offset) in
                [(&hidden, dfly.weights.hidden_norm(), 0), (&previous, dfly.weights.embed_norm(), row)]
            {
                self.norm.rms_norm_bf16_with(stream, input, weight, &normed, requests)?;
                unsafe { d2d_2d_async(stream, concat.ptr_at(offset).cast_mut(), 2 * row, normed.ptr(), row, row, requests) }
                    .map_err(error)?;
            }
            self.dense.dfly_correction_mlp(stream, &concat, requests, &delta)?;
            // h' = h_j + delta, rounded to BF16 (fma with scale 1 is the plain add).
            hy4f_kernels::hy4f::r4_group_rows::moe_merge_bf16(stream, &delta, &hidden, &mut corrected, requests * HIDDEN, 1.0)
                .map_err(error)?;
            r5_widen_on_decode_stream(stream, &corrected, &mut inputs, requests * HIDDEN).map_err(error)?;
            self.head.run_rows(stream, &head, &inputs, &mut logits, requests)?;
            greedy.launch_and_queue(stream, &logits, requests as u32, stage).map_err(error)?;
        }
        dfly.pass = None;
        Ok(())
    }

    /// Close an unfinished draft pass (an error path): the next pass starts clean.
    pub(super) fn dfly_abort(&mut self) {
        if let Some(dfly) = self.dfly.as_mut() {
            dfly.pass = None;
        }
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

    /// Criterion P on the engine's own padded head: the built padding passes, and each wrong
    /// padding the oracle names (a nonzero row 4..7, base[4..], scale[1..]) is refused.
    #[test]
    fn the_head_padding_is_zero_and_a_wrong_padding_is_refused() {
        let head_fn: Vec<f32> = (0..HC * HC_DIM).map(|i| (i % 7) as f32 - 3.0).collect();
        let (fn8, base8, scale) = pad_head(&head_fn, &[0.5, -0.5, 0.25, 0.0], &[0.125]).unwrap();
        assert!(head_padding_ok(&fn8, &base8, &scale));
        assert_eq!((&fn8[..HC * HC_DIM], &base8[..HC], scale[0]), (&head_fn[..], &[0.5, -0.5, 0.25, 0.0][..], 0.125));
        let mut bad = fn8.clone();
        bad[HC * HC_DIM + 5] = 1e-30;
        assert!(!head_padding_ok(&bad, &base8, &scale));
        let mut bad = base8.clone();
        bad[HC] = -0.0;
        assert!(!head_padding_ok(&fn8, &bad, &scale), "a negative zero is not the zero padding");
        let mut bad = scale.clone();
        bad[1] = 0.5;
        assert!(!head_padding_ok(&fn8, &base8, &bad));
        assert!(!head_padding_ok(&fn8[..HC * HC_DIM], &base8, &scale), "unpadded");
        assert!(pad_head(&head_fn[1..], &[0.0; 4], &[1.0]).is_err());
    }

    /// Compact row `i` from the runs (the copies `gather_head_rows` issues), for the checks below.
    fn gathered(last_rows: &[usize]) -> Vec<usize> {
        let mut rows = vec![usize::MAX; last_rows.len()];
        for (compact, step, count) in head_row_runs(last_rows) {
            for offset in 0..count {
                assert_eq!(rows[compact + offset], usize::MAX, "compact row {} written twice", compact + offset);
                rows[compact + offset] = step + offset;
            }
        }
        rows
    }

    /// The head runs on the output rows only. The identity prefix needs no
    /// gather; any other order gathers step row `last_rows[i]` into compact row `i`, in runs of
    /// consecutive step rows that cover every compact row once; with the MTP layer every row runs.
    #[test]
    fn the_head_rows_map_compact_row_i_to_step_row_last_rows_i() {
        for prefix in [&[0][..], &[0, 1], &[0, 1, 2, 3, 4, 5, 6, 7]] {
            assert_eq!(head_rows(prefix, false), HeadRows::Prefix, "{prefix:?}");
            assert_eq!(head_row_runs(prefix), vec![(0, 0, prefix.len())]);
        }
        for every_row in [&[0][..], &[3, 1], &[0, 1]] {
            assert_eq!(head_rows(every_row, true), HeadRows::All, "{every_row:?}");
        }
        // A mixed step: a prompt chunk's last row (4095), then sixteen decode rows after it; a
        // decode row alone; the bonus and draft rows of requests listed out of plan order.
        let mixed: Vec<usize> = std::iter::once(4095).chain(4096..4112).collect();
        assert_eq!(head_rows(&mixed, false), HeadRows::Gather);
        assert_eq!(head_row_runs(&mixed), vec![(0, 4095, 17)]);
        type Run = (usize, usize, usize);
        let cases: [(&[usize], Vec<Run>); 5] = [
            (&[5], vec![(0, 5, 1)]),
            (&[1, 0], vec![(0, 1, 1), (1, 0, 1)]),
            (&[2, 3, 0, 1], vec![(0, 2, 2), (2, 0, 2)]),
            (&[0, 1, 3], vec![(0, 0, 2), (2, 3, 1)]),
            (&[9, 4, 5, 6, 1, 2, 30], vec![(0, 9, 1), (1, 4, 3), (4, 1, 2), (6, 30, 1)]),
        ];
        for (last_rows, runs) in cases {
            assert_eq!(head_rows(last_rows, false), HeadRows::Gather, "{last_rows:?}");
            assert_eq!(head_row_runs(last_rows), runs, "{last_rows:?}");
        }
        for last_rows in [&mixed[..], &[0, 1, 3], &[9, 4, 5, 6, 1, 2, 30], &[31, 30, 29, 0]] {
            assert_eq!(gathered(last_rows), last_rows, "compact row i is step row last_rows[i]");
            let copied: usize = head_row_runs(last_rows).iter().map(|&(_, _, rows)| rows).sum();
            assert_eq!(copied, last_rows.len(), "every compact row copied exactly once");
        }
        // The gather's extents: compact rows end at last_rows.len() (at most max_outputs, the
        // head scratch's rows); step rows end at the largest output row plus one (below the step's
        // rows, which `finish` checks).
        let last_rows = [7, 2, 3, 12];
        for (compact, step, rows) in head_row_runs(&last_rows) {
            assert!(compact + rows <= last_rows.len());
            assert!(step + rows <= 13);
        }
    }

    /// The stage-a kernels are specialized for 16-byte aligned pointers: every pre set's hc_fn,
    /// hc_base and hc_scale view starts 16-byte aligned (hc_scale in its 16-byte slot).
    #[test]
    fn every_ihc_set_view_is_16_byte_aligned() {
        for set in 0..2 * crate::hy4f_contract::LAYERS as usize {
            assert_eq!(set * 2 * HC * HC_DIM * 4 % 16, 0);
            assert_eq!(set * 2 * HC * 4 % 16, 0);
            assert_eq!(set * IHC_SCALE_SLOT * 4 % 16, 0);
        }
        assert_eq!(IHC_PART_FLOATS, 216, "stage 1 writes [rows, 24, 9] F32");
    }

    #[test]
    fn active_bundle_requires_exact_files_and_takes_any_install_root() {
        let name = format!(
            "hy4f-capacity-bundle-{}-{}",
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
        manifest["ep_cache"] = serde_json::json!("/srv/llm/inferground-kernels/hy4f/deepep");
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
