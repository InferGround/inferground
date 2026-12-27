//! Actor-owned cuBLAS BF16 head matching the resolved SGLang DP head precision.
use super::{host_error, kernel, r5_widen_on_decode_stream, sync_kernel_writes};
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use glm53f_kernels::glm53f::elementwise;
use glm53f_kernels::host::{current_device_index, DeviceBuf, Stream};
use serde_json::Value;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

const HIDDEN: usize = crate::flash_contract::HIDDEN;
const VOCAB: usize = crate::flash_contract::VOCAB;
const WORKSPACE: usize = 32 * 1024 * 1024;
/// Output rows one batched head call accepts: one per request, or its bonus row and its
/// drafts per MTP verify request (up to three drafts). Each cuBLAS call still takes at most
/// `ROWS_PER_CALL` rows.
pub(super) const MAX_ROWS: usize = 256;
/// Rows per cuBLAS call: the qualified library accepts at most eight.
const ROWS_PER_CALL: usize = 8;

type Raw = *mut c_void;
type Open = unsafe extern "C" fn(i32, Raw, Raw, usize, *mut Raw) -> i32;
type Matmul = unsafe extern "C" fn(Raw, *const c_void, *const c_void, Raw, i32) -> i32;
type Bf16GemmNt =
    unsafe extern "C" fn(Raw, *const c_void, *const c_void, Raw, i32, i32, i32, i32) -> i32;
type Close = unsafe extern "C" fn(Raw) -> i32;
type DgBf16Gemm = unsafe extern "C" fn(
    Raw,
    Raw,
    Raw,
    i32,
    *const c_void,
    *const c_void,
    Raw,
    i64,
    i64,
    i64,
) -> i32;
type DgDeterministic = unsafe extern "C" fn(Raw, Raw) -> i32;

struct DeepGemmBf16 {
    _module: Module,
    gemm_sym: Raw,
    get_num_sms: Raw,
    gemm_f32: DgBf16Gemm,
    gemm_bf16: DgBf16Gemm,
}

pub(crate) struct Runtime {
    _module: Module,
    _owner_stream: Arc<Mutex<Stream>>,
    _workspace: DeviceBuf,
    stream: usize,
    actor: ThreadId,
    rank: i32,
    handle: Raw,
    input: DeviceBuf,
    output: DeviceBuf,
    matmul: Matmul,
    bf16_gemm_nt: Option<Bf16GemmNt>,
    deepgemm: Option<DeepGemmBf16>,
    close: Close,
}

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r5-native-head: {message}"))
}

impl Runtime {
    pub(super) fn open(directory: &Path, owner: Arc<Mutex<Stream>>) -> Result<Self> {
        let rank = current_device_index();
        let stream = owner.lock().map_err(error)?.as_raw() as usize;
        if !(0..8).contains(&rank) || stream == 0 {
            return Err(error("the head requires the explicit native DP8 stream"));
        }
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).map_err(error)?)
                .map_err(error)?;
        if manifest["kind"] != "GLM53F_BF16_CUBLAS_HEAD" || manifest["workspace_bytes"] != WORKSPACE
        {
            return Err(error("unqualified head manifest"));
        }
        let row = &manifest["modules"]["libhead.so"];
        let field = |key| {
            row[key]
                .as_u64()
                .ok_or_else(|| error(format!("missing {key}")))
        };
        let module = Module::open(
            directory,
            Identity {
                file: "libhead.so",
                bytes: usize::try_from(field("bytes")?).map_err(error)?,
                fnv1a64: field("fnv1a64")?,
            },
        )?;
        let open =
            unsafe { std::mem::transmute::<Raw, Open>(module.symbol(b"r5_cublas_head_open\0")?) };
        let matmul =
            unsafe { std::mem::transmute::<Raw, Matmul>(module.symbol(b"r5_cublas_head_mm\0")?) };
        let bf16_gemm_nt = module
            .symbol(b"r5_cublas_bf16_gemm_nt\0")
            .ok()
            .map(|sym| unsafe { std::mem::transmute::<Raw, Bf16GemmNt>(sym) });
        let close =
            unsafe { std::mem::transmute::<Raw, Close>(module.symbol(b"r5_cublas_head_close\0")?) };
        let mut workspace = DeviceBuf::alloc(WORKSPACE).map_err(host_error)?;
        let input = DeviceBuf::alloc(MAX_ROWS * HIDDEN * 2).map_err(host_error)?;
        let output = DeviceBuf::alloc(MAX_ROWS * VOCAB * 2).map_err(host_error)?;
        let mut handle = std::ptr::null_mut();
        let status = unsafe {
            open(
                rank,
                stream as Raw,
                workspace.ptr_mut().cast(),
                WORKSPACE,
                &mut handle,
            )
        };
        if status != 0 || handle.is_null() {
            return Err(error(format!("cuBLAS initialization returned {status}")));
        }
        Ok(Self {
            _module: module,
            _owner_stream: owner,
            _workspace: workspace,
            stream,
            actor: thread::current().id(),
            rank,
            handle,
            input,
            output,
            matmul,
            bf16_gemm_nt,
            deepgemm: None,
            close,
        })
    }

    /// Enable deterministic DeepGEMM SM100 BF16 GEMMs (`libglm53f_bf16.so`) for batch-invariant
    /// KDA, mHC, and Compressed Indexer projections (must be called after DeepGEMM runtime init).
    pub(super) fn enable_deepgemm_bf16(&mut self, directory: &Path) -> Result<()> {
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).map_err(error)?)
                .map_err(error)?;
        let Some(row) = manifest["modules"].get("libglm53f_bf16.so") else {
            return Err(error("head manifest missing libglm53f_bf16.so"));
        };
        let field = |key| {
            row[key]
                .as_u64()
                .ok_or_else(|| error(format!("missing libglm53f_bf16.so {key}")))
        };
        let module = Module::open(
            directory,
            Identity {
                file: "libglm53f_bf16.so",
                bytes: usize::try_from(field("bytes")?).map_err(error)?,
                fnv1a64: field("fnv1a64")?,
            },
        )?;
        let gemm_f32 = unsafe {
            std::mem::transmute::<Raw, DgBf16Gemm>(
                module.symbol(b"glm53f_bf16_gemm_nt_on_stream\0")?,
            )
        };
        let gemm_bf16 = unsafe {
            std::mem::transmute::<Raw, DgBf16Gemm>(
                module.symbol(b"glm53f_bf16_gemm_nt_bf16_on_stream\0")?,
            )
        };
        let set_det = unsafe {
            std::mem::transmute::<Raw, DgDeterministic>(
                module.symbol(b"glm53f_bf16_deterministic\0")?,
            )
        };
        let gemm_sym = Module::process_symbol(b"__tvm_ffi_bf16_gemm_nt\0")?;
        let get_num_sms = Module::process_symbol(b"__tvm_ffi_get_num_sms\0")?;
        let use_det = Module::process_symbol(b"__tvm_ffi_use_deterministic_algorithms\0")?;
        let get_det = Module::process_symbol(b"__tvm_ffi_get_deterministic_algorithms\0")?;
        let status = unsafe { set_det(use_det, get_det) };
        if status != 0 {
            return Err(error(format!(
                "glm53f_bf16_deterministic returned {status}"
            )));
        }
        self.deepgemm = Some(DeepGemmBf16 {
            _module: module,
            gemm_sym,
            get_num_sms,
            gemm_f32,
            gemm_bf16,
        });
        Ok(())
    }

    /// Whether deterministic DeepGEMM BF16 GEMMs are active (e.g. under `batch_invariant=true`).
    pub(crate) fn is_deepgemm_enabled(&self) -> bool {
        self.deepgemm.is_some()
    }

    /// Generic BF16 GEMM (`D[m, n] = A[m, k] @ B[n, k]^T`) with FP32 accumulate.
    /// Uses deterministic DeepGEMM SM100 kernels when enabled (batch-invariant across M),
    /// falling back to cuBLAS `r5_cublas_bf16_gemm_nt` for any unlisted shape.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bf16_gemm_nt(
        &self,
        stream: &Stream,
        weight: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        out_is_fp32: bool,
    ) -> Result<()> {
        if !self.owns(stream) || m == 0 || n == 0 || k == 0 {
            return Err(error("foreign stream or invalid generic BF16 GEMM geometry"));
        }
        if let Some(dg) = &self.deepgemm {
            let status = unsafe {
                if out_is_fp32 {
                    (dg.gemm_f32)(
                        dg.gemm_sym,
                        dg.get_num_sms,
                        stream.as_raw(),
                        self.rank,
                        input,
                        weight,
                        output,
                        m as i64,
                        n as i64,
                        k as i64,
                    )
                } else {
                    (dg.gemm_bf16)(
                        dg.gemm_sym,
                        dg.get_num_sms,
                        stream.as_raw(),
                        self.rank,
                        input,
                        weight,
                        output,
                        m as i64,
                        n as i64,
                        k as i64,
                    )
                }
            };
            if status == 0 {
                return Ok(());
            }
            if status != -1001 {
                return Err(error(format!(
                    "DeepGEMM deterministic BF16 GEMM ({m}x{n}x{k} f32={out_is_fp32}) returned {status}"
                )));
            }
        }
        let gemm = self
            .bf16_gemm_nt
            .ok_or_else(|| error("libhead.so missing r5_cublas_bf16_gemm_nt"))?;
        let status = unsafe {
            gemm(
                self.handle,
                weight,
                input,
                output,
                m as i32,
                n as i32,
                k as i32,
                i32::from(out_is_fp32),
            )
        };
        if status != 0 {
            return Err(error(format!("cuBLAS generic BF16 GEMM ({m}x{n}x{k}) returned {status}")));
        }
        Ok(())
    }

    fn owns(&self, stream: &Stream) -> bool {
        self.actor == thread::current().id()
            && self.rank == current_device_index()
            && self.stream == stream.as_raw() as usize
    }

    /// Project `rows` contiguous BF16 hidden rows directly to `rows` contiguous F32 logits
    /// rows without an intermediate F32 widen -> BF16 narrow round-trip.
    pub(super) fn run_rows_bf16(
        &self,
        stream: &Stream,
        weight: &DeviceBuf,
        inputs_bf16: &DeviceBuf,
        logits: &mut DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        if !self.owns(stream)
            || rows == 0
            || rows > MAX_ROWS
            || weight.bytes() != VOCAB * HIDDEN * 2
            || inputs_bf16.bytes() != rows * HIDDEN * 2
            || logits.bytes() != rows * VOCAB * 4
        {
            return Err(error("foreign head stream or batched BF16 projection geometry"));
        }
        if self.deepgemm.is_some() || self.bf16_gemm_nt.is_some() {
            return self.bf16_gemm_nt(
                stream,
                weight.ptr().cast(),
                inputs_bf16.ptr().cast(),
                logits.ptr_mut().cast(),
                rows,
                VOCAB,
                HIDDEN,
                true,
            );
        }
        for first in (0..rows).step_by(ROWS_PER_CALL) {
            let count = ROWS_PER_CALL.min(rows - first);
            let status = unsafe {
                (self.matmul)(
                    self.handle,
                    weight.ptr().cast(),
                    inputs_bf16.ptr_at(first * HIDDEN * 2).cast(),
                    self.output.ptr_at(first * VOCAB * 2).cast_mut().cast(),
                    count as i32,
                )
            };
            if status != 0 {
                return Err(error(format!("cuBLAS head projection returned {status}")));
            }
        }
        let output = DeviceBuf::from_dev_ptr(self.output.ptr().cast_mut(), rows * VOCAB * 2);
        r5_widen_on_decode_stream(stream, &output, logits, rows * VOCAB).map_err(host_error)
    }

    /// Project `rows` contiguous F32 hidden rows to `rows` contiguous F32 logits rows:
    /// one narrow, one cuBLAS GEMM per eight rows (the weight is read once per call
    /// instead of once per row) and one widen, all on the owner stream.
    pub(super) fn run_rows(
        &self,
        stream: &Stream,
        weight: &DeviceBuf,
        inputs: &DeviceBuf,
        logits: &mut DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        if !self.owns(stream)
            || rows == 0
            || rows > MAX_ROWS
            || weight.bytes() != VOCAB * HIDDEN * 2
            || inputs.bytes() != rows * HIDDEN * 4
            || logits.bytes() != rows * VOCAB * 4
        {
            return Err(error("foreign head stream or batched BF16 projection geometry"));
        }
        let mut operand = DeviceBuf::from_dev_ptr(self.input.ptr().cast_mut(), rows * HIDDEN * 2);
        elementwise::narrow_f32_bf16_device(stream, inputs, &mut operand, rows * HIDDEN)
            .map_err(kernel)?;
        if self.deepgemm.is_some() || self.bf16_gemm_nt.is_some() {
            return self.bf16_gemm_nt(
                stream,
                weight.ptr().cast(),
                operand.ptr().cast(),
                logits.ptr_mut().cast(),
                rows,
                VOCAB,
                HIDDEN,
                true,
            );
        }
        for first in (0..rows).step_by(ROWS_PER_CALL) {
            let count = ROWS_PER_CALL.min(rows - first);
            let status = unsafe {
                (self.matmul)(
                    self.handle,
                    weight.ptr().cast(),
                    self.input.ptr_at(first * HIDDEN * 2).cast(),
                    self.output.ptr_at(first * VOCAB * 2).cast_mut().cast(),
                    count as i32,
                )
            };
            if status != 0 {
                return Err(error(format!("cuBLAS head projection returned {status}")));
            }
        }
        let output = DeviceBuf::from_dev_ptr(self.output.ptr().cast_mut(), rows * VOCAB * 2);
        r5_widen_on_decode_stream(stream, &output, logits, rows * VOCAB).map_err(host_error)
    }

    pub(super) fn run(
        &self,
        stream: &Stream,
        weight: &DeviceBuf,
        input: &DeviceBuf,
        logits: &mut DeviceBuf,
    ) -> Result<()> {
        if !self.owns(stream)
            || weight.bytes() != VOCAB * HIDDEN * 2
            || input.bytes() != HIDDEN * 4
            || logits.bytes() != VOCAB * 4
        {
            return Err(error("foreign head stream or BF16 projection geometry"));
        }
        let mut operand = DeviceBuf::from_dev_ptr(self.input.ptr().cast_mut(), HIDDEN * 2);
        elementwise::narrow_f32_bf16_device(stream, input, &mut operand, HIDDEN).map_err(kernel)?;
        if self.deepgemm.is_some() || self.bf16_gemm_nt.is_some() {
            return self.bf16_gemm_nt(
                stream,
                weight.ptr().cast(),
                operand.ptr().cast(),
                logits.ptr_mut().cast(),
                1,
                VOCAB,
                HIDDEN,
                true,
            );
        }
        let status = unsafe {
            (self.matmul)(
                self.handle,
                weight.ptr().cast(),
                operand.ptr().cast(),
                self.output.ptr().cast_mut().cast(),
                1,
            )
        };
        if status != 0 {
            return Err(error(format!("cuBLAS head projection returned {status}")));
        }
        r5_widen_on_decode_stream(stream, &self.output, logits, VOCAB).map_err(host_error)
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let stream = Stream::from_raw(self.stream as Raw);
        if !self.owns(&stream)
            || sync_kernel_writes(&stream, "native cuBLAS head storage").is_err()
            || unsafe { (self.close)(self.handle) } != 0
        {
            eprintln!("r5-native-head: completion is unknown; aborting with owners live");
            std::process::abort();
        }
    }
}
