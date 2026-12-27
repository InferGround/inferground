//! SGLang GLM-5.3 router kernels bound to the native rank stream.
use super::{fnv1a64_bytes, host_error, kernel, sync_kernel_writes};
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
const EXPERTS: usize = crate::flash_contract::ROUTED_EXPERTS;
const TOP_K: usize = crate::flash_contract::TOP_K;
const WORKSPACE: usize = 32 * 1024 * 1024;
const MAX_ROWS: usize = 64;
const TINY_LIMIT: usize = 16;
const SCALE: f32 = 2.5;
type Raw = *mut c_void;
type LoadTiny = unsafe extern "C" fn(i32) -> i32;
type Tiny = unsafe extern "C" fn(Raw, Raw, Raw, Raw, i32, i32) -> i32;
type WideOpen = unsafe extern "C" fn(i32, Raw, Raw, usize, *mut Raw) -> i32;
type Wide = unsafe extern "C" fn(Raw, Raw, Raw, Raw, i32) -> i32;
type WideClose = unsafe extern "C" fn(Raw) -> i32;
type TopkOpen = unsafe extern "C" fn(i32, *const [*const c_void; 8], *mut Raw) -> i32;
type Topk = unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, Raw, Raw, i32, i32, f32) -> i32;
type TopkClose = unsafe extern "C" fn(Raw);
type Merge = unsafe extern "C" fn(Raw, Raw, Raw, usize, f32) -> i32;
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

struct DeepGemmRouter {
    _module: Module,
    gemm_sym: Raw,
    get_num_sms: Raw,
    gemm_f32: DgBf16Gemm,
}

pub(super) struct Runtime {
    _modules: [Module; 3],
    _owner_stream: Arc<Mutex<Stream>>,
    _workspace: DeviceBuf,
    stream: usize,
    owner: ThreadId,
    rank: i32,
    max_rows: usize,
    input: DeviceBuf,
    logits: DeviceBuf,
    wide_handle: Raw,
    topk_handle: Raw,
    tiny: Tiny,
    wide: Wide,
    wide_close: WideClose,
    topk: Topk,
    topk_close: TopkClose,
    merge: Merge,
    deepgemm: Option<DeepGemmRouter>,
}

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r5-native-router: {message}"))
}

fn status(operation: &str, value: i32) -> Result<()> {
    if value != 0 {
        return Err(error(format!("{operation} returned {value}")));
    }
    Ok(())
}

fn raw(buf: &DeviceBuf) -> Raw {
    buf.ptr().cast_mut().cast()
}

fn integer(row: &Value, key: &str) -> Result<u64> {
    row[key]
        .as_u64()
        .ok_or_else(|| error(format!("missing {key}")))
}

fn module(directory: &Path, manifest: &Value, file: &'static str) -> Result<Module> {
    let row = &manifest["runtime_modules"][file];
    Module::open(
        directory,
        Identity {
            file,
            bytes: usize::try_from(integer(row, "bytes")?).map_err(error)?,
            fnv1a64: integer(row, "fnv1a64")?,
        },
    )
}

fn images(directory: &Path, manifest: &Value) -> Result<[Vec<u8>; 8]> {
    let objects = manifest["topk_objects"]
        .as_array()
        .filter(|v| v.len() == 8)
        .ok_or_else(|| error("eight router top-k images are required"))?;
    let mut images = Vec::with_capacity(8);
    for (index, row) in objects.iter().enumerate() {
        let name = row["path"]
            .as_str()
            .ok_or_else(|| error("missing router image"))?;
        if Path::new(name).file_name().and_then(|s| s.to_str()) != Some(name)
            || row["one_row"].as_bool() != Some(index & 4 != 0)
            || row["padded"].as_bool() != Some(index & 2 != 0)
            || row["scaled"].as_bool() != Some(index & 1 != 0)
        {
            return Err(error("invalid router image variant"));
        }
        let path = directory.join(name);
        let info = std::fs::symlink_metadata(&path).map_err(error)?;
        if !info.file_type().is_file()
            || info.len() != integer(row, "bytes")?
            || info.len() > 1 << 20
        {
            return Err(error("invalid router image extent"));
        }
        let data = std::fs::read(path).map_err(error)?;
        if data.len() as u64 != info.len() || fnv1a64_bytes(&data) != integer(row, "fnv1a64")? {
            return Err(error("router image fingerprint mismatch"));
        }
        images.push(data);
    }
    images.try_into().map_err(|_| error("missing router image"))
}

impl Runtime {
    pub(super) fn open(directory: &Path, owner: Arc<Mutex<Stream>>) -> Result<Self> {
        Self::open_capacity(directory, owner, MAX_ROWS)
    }
    pub(super) fn open_capacity(
        directory: &Path,
        owner: Arc<Mutex<Stream>>,
        max_rows: usize,
    ) -> Result<Self> {
        if !(1..=crate::serving_batch::MAX_STEP_ROWS).contains(&max_rows) {
            return Err(error("invalid explicit router row budget"));
        }

        let rank = current_device_index();
        let stream = owner.lock().map_err(error)?.as_raw() as usize;
        if !(0..8).contains(&rank) || stream == 0 {
            return Err(error("an explicit native DP8 stream is required"));
        }
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).map_err(error)?)
                .map_err(error)?;
        if manifest["kind"] != "GLM53F_SGLANG_ROUTER_AOT"
            || manifest["hidden"] != HIDDEN
            || manifest["experts"] != EXPERTS
            || manifest["topk"] != TOP_K
            || manifest["small_m_limit"] != TINY_LIMIT
        {
            return Err(error("unqualified router manifest"));
        }
        let tiny_lib = module(directory, &manifest, "libr5_tiny_router.so")?;
        let wide_lib = module(directory, &manifest, "libr5_wide_router.so")?;
        let topk_lib = module(directory, &manifest, "libr5_router_topk.so")?;
        if max_rows > 64 {
            let capacity = unsafe {
                std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(
                    tiny_lib.symbol(b"r5_router_capacity_rows\0")?,
                )
            };
            if unsafe { capacity() } < max_rows as i32 {
                return Err(error(
                    "native module capacity is smaller than the explicit row budget",
                ));
            }
        }
        if max_rows > 64 {
            let capacity = unsafe {
                std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(
                    wide_lib.symbol(b"r5_cublas_capacity_rows\0")?,
                )
            };
            if unsafe { capacity() } < max_rows as i32 {
                return Err(error(
                    "native module capacity is smaller than the explicit row budget",
                ));
            }
        }

        if max_rows > 64 {
            let capacity = unsafe {
                std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(
                    topk_lib.symbol(b"r5_topk_capacity_rows\0")?,
                )
            };
            if unsafe { capacity() } < max_rows as i32 {
                return Err(error(
                    "native top-k capacity is smaller than the explicit row budget",
                ));
            }
        }

        macro_rules! symbol {
            ($module:expr, $name:literal, $type:ty) => {
                unsafe { std::mem::transmute::<Raw, $type>($module.symbol($name)?) }
            };
        }
        let preload = symbol!(tiny_lib, b"r5_tiny_router_preload\0", LoadTiny);
        let tiny = symbol!(tiny_lib, b"r5_tiny_router_run\0", Tiny);
        let merge = symbol!(tiny_lib, b"r5_router_merge\0", Merge);
        let wide_open = symbol!(wide_lib, b"r5_cublas_head_open\0", WideOpen);
        let wide = symbol!(wide_lib, b"r5_cublas_router_mm\0", Wide);
        let wide_close = symbol!(wide_lib, b"r5_cublas_head_close\0", WideClose);
        let topk_open = symbol!(topk_lib, b"r5_router_topk_open\0", TopkOpen);
        let topk = symbol!(topk_lib, b"r5_router_topk_run\0", Topk);
        let topk_close = symbol!(topk_lib, b"r5_router_topk_close\0", TopkClose);
        let input = DeviceBuf::alloc(max_rows * HIDDEN * 2).map_err(host_error)?;
        let logits = DeviceBuf::alloc(max_rows * EXPERTS * 4).map_err(host_error)?;
        let workspace = DeviceBuf::alloc(WORKSPACE).map_err(host_error)?;
        status("tiny preload", unsafe { preload(rank) })?;
        let mut wide_handle = std::ptr::null_mut();
        status("cuBLAS open", unsafe {
            wide_open(
                rank,
                stream as Raw,
                raw(&workspace),
                WORKSPACE,
                &mut wide_handle,
            )
        })?;
        let mut topk_handle = std::ptr::null_mut();
        if manifest
            .get("topk_objects")
            .and_then(|v| v.as_array())
            .is_some_and(|a| !a.is_empty())
        {
            let images = images(directory, &manifest)?;
            let pointers = std::array::from_fn(|index| images[index].as_ptr().cast());
            if let Err(failure) = status("top-k open", unsafe {
                topk_open(rank, &pointers, &mut topk_handle)
            }) {
                if unsafe { wide_close(wide_handle) } != 0 {
                    std::process::abort();
                }
                return Err(failure);
            }
        }
        Ok(Self {
            max_rows,
            _modules: [tiny_lib, wide_lib, topk_lib],
            _owner_stream: owner,
            _workspace: workspace,
            stream,
            owner: thread::current().id(),
            rank,
            input,
            logits,
            wide_handle,
            topk_handle,
            tiny,
            wide,
            wide_close,
            topk,
            topk_close,
            merge,
            deepgemm: None,
        })
    }

    /// Enable deterministic DeepGEMM SM100 BF16 GEMM (`{288, 4096}`, FP32 out) for batch-invariant
    /// MoE router logits across all row counts `1..=max_rows`.
    pub(super) fn enable_deepgemm_bf16(&mut self, head_dir: &Path) -> Result<()> {
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(head_dir.join("manifest.json")).map_err(error)?)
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
            head_dir,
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
        let gemm_sym = Module::process_symbol(b"__tvm_ffi_bf16_gemm_nt\0")?;
        let get_num_sms = Module::process_symbol(b"__tvm_ffi_get_num_sms\0")?;
        self.deepgemm = Some(DeepGemmRouter {
            _module: module,
            gemm_sym,
            get_num_sms,
            gemm_f32,
        });
        Ok(())
    }

    fn owns(&self, stream: &Stream) -> bool {
        self.owner == thread::current().id()
            && self.rank == current_device_index()
            && self.stream == stream.as_raw() as usize
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn route(
        &self,
        stream: &Stream,
        input: &DeviceBuf,
        weight: &DeviceBuf,
        bias: &DeviceBuf,
        weights: &mut DeviceBuf,
        ids: &mut DeviceBuf,
        rows: usize,
        input_bf16: bool,
    ) -> Result<()> {
        if !self.owns(stream)
            || !(1..=self.max_rows).contains(&rows)
            || weight.bytes() != EXPERTS * HIDDEN * 2
            || bias.bytes() != EXPERTS * 4
            || input.bytes() != rows * HIDDEN * (if input_bf16 { 2 } else { 4 })
            || weights.bytes() != rows * TOP_K * 4
            || ids.bytes() != rows * TOP_K * 4
        {
            return Err(error("foreign stream or invalid GLM-5.3 router geometry"));
        }
        let operand = if input_bf16 {
            DeviceBuf::from_dev_ptr(input.ptr().cast_mut(), rows * HIDDEN * 2)
        } else {
            let mut converted =
                DeviceBuf::from_dev_ptr(self.input.ptr().cast_mut(), rows * HIDDEN * 2);
            elementwise::narrow_f32_bf16_device(stream, input, &mut converted, rows * HIDDEN)
                .map_err(kernel)?;
            converted
        };
        let launch = if let Some(dg) = &self.deepgemm {
            unsafe {
                (dg.gemm_f32)(
                    dg.gemm_sym,
                    dg.get_num_sms,
                    stream.as_raw(),
                    self.rank,
                    operand.ptr().cast(),
                    weight.ptr().cast(),
                    self.logits.ptr().cast_mut().cast(),
                    rows as i64,
                    EXPERTS as i64,
                    HIDDEN as i64,
                )
            }
        } else if rows <= TINY_LIMIT {
            unsafe {
                (self.tiny)(
                    stream.as_raw(),
                    raw(weight),
                    raw(&operand),
                    raw(&self.logits),
                    rows as i32,
                    HIDDEN as i32,
                )
            }
        } else {
            unsafe {
                (self.wide)(
                    self.wide_handle,
                    raw(weight),
                    raw(&operand),
                    raw(&self.logits),
                    rows as i32,
                )
            }
        };
        status("router projection", launch)?;
        // GLM-5.3-Flash uses n_group=1 top-8 sigmoid routing with bias & norm_topk_prob=true.
        glm53f_kernels::glm53f::flash_ops::router_288_top8(
            stream,
            &self.logits,
            bias,
            ids,
            weights,
            rows,
            1.0,
        )
        .map_err(error)
    }

    /// The route of DeepGEMM's Mega MoE: `padded_rows` rows of int32 ids and FP32 weights
    /// already multiplied by the routed scaling factor, of which the first `rows` route the
    /// BF16 rows of `input` and the rest have id -1 and weight 0. `live` is a device int32
    /// equal to `rows` (16-byte aligned): the padded top-k variant reads the row count from
    /// it, so a captured graph serves one `rows` per `live` address. With no live rows (an idle
    /// rank) only the top-k runs, over stale logits that it masks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn route_padded_scaled(
        &self,
        stream: &Stream,
        input: &DeviceBuf,
        weight: &DeviceBuf,
        bias: &DeviceBuf,
        weights: &mut DeviceBuf,
        ids: &mut DeviceBuf,
        rows: usize,
        padded_rows: usize,
        live: &DeviceBuf,
    ) -> Result<()> {
        if !self.owns(stream)
            || rows > padded_rows
            || padded_rows < 2
            || padded_rows > self.max_rows
            || self.logits.bytes() < padded_rows * EXPERTS * 4
            || weight.bytes() != EXPERTS * HIDDEN * 2
            || bias.bytes() != EXPERTS * 4
            || input.bytes() != rows * HIDDEN * 2
            || weights.bytes() != padded_rows * TOP_K * 4
            || ids.bytes() != padded_rows * TOP_K * 4
            || live.bytes() < 4
        {
            return Err(error("foreign stream or invalid padded GLM-5.3 router geometry"));
        }
        if rows > 0 {
            let launch = if let Some(dg) = &self.deepgemm {
                unsafe {
                    (dg.gemm_f32)(
                        dg.gemm_sym,
                        dg.get_num_sms,
                        stream.as_raw(),
                        self.rank,
                        input.ptr().cast(),
                        weight.ptr().cast(),
                        self.logits.ptr().cast_mut().cast(),
                        rows as i64,
                        EXPERTS as i64,
                        HIDDEN as i64,
                    )
                }
            } else if rows <= TINY_LIMIT {
                unsafe {
                    (self.tiny)(
                        stream.as_raw(),
                        raw(weight),
                        raw(input),
                        raw(&self.logits),
                        rows as i32,
                        HIDDEN as i32,
                    )
                }
            } else {
                unsafe { (self.wide)(self.wide_handle, raw(weight), raw(input), raw(&self.logits), rows as i32) }
            };
            status("router projection", launch)?;
        }
        glm53f_kernels::glm53f::flash_ops::router_288_top8_padded(
            stream,
            &self.logits,
            bias,
            live,
            ids,
            weights,
            padded_rows,
            SCALE,
        )
        .map_err(error)
    }

    pub(super) fn merge(
        &self,
        stream: &Stream,
        routed: &mut DeviceBuf,
        shared: &DeviceBuf,
        values: usize,
    ) -> Result<()> {
        if !self.owns(stream)
            || values == 0
            || values > self.max_rows * HIDDEN
            || routed.bytes() != values * 4
            || shared.bytes() != values * 4
        {
            return Err(error("foreign stream or invalid BF16 routed contribution"));
        }
        status("BF16 routed and shared merge", unsafe {
            (self.merge)(stream.as_raw(), raw(routed), raw(shared), values, SCALE)
        })
    }

    /// The same merge on BF16 operands into a BF16 output. Bitwise equal to
    /// widening both operands (exact), [`Self::merge`] (FMA, then BF16 rounding) and
    /// narrowing the result (exact).
    pub(super) fn merge_bf16(
        &self,
        stream: &Stream,
        routed: &DeviceBuf,
        shared: &DeviceBuf,
        output: &mut DeviceBuf,
        values: usize,
    ) -> Result<()> {
        if !self.owns(stream)
            || values == 0
            || values > self.max_rows * HIDDEN
            || routed.bytes() != values * 2
            || shared.bytes() != values * 2
            || output.bytes() != values * 2
        {
            return Err(error("foreign stream or invalid BF16 merge operands"));
        }
        // Digest builds only: the BF16-merge bitwise negative control merges with a wrong scale.
        #[cfg(feature = "digest")]
        let scale = match std::env::var("GLM53F_DEBUG_MERGE_SCALE").ok().and_then(|v| v.parse().ok()) {
            Some(wrong) => wrong,
            None => SCALE,
        };
        #[cfg(not(feature = "digest"))]
        let scale = SCALE;
        glm53f_kernels::glm53f::r4_group_rows::moe_merge_bf16(stream, routed, shared, output, values, scale)
            .map_err(error)
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let stream = Stream::from_raw(self.stream as Raw);
        if !self.owns(&stream)
            || sync_kernel_writes(&stream, "native router storage").is_err()
            || unsafe { (self.wide_close)(self.wide_handle) } != 0
        {
            eprintln!("r5-native-router: completion is unknown; aborting with owners live");
            std::process::abort();
        }
        if !self.topk_handle.is_null() {
            unsafe { (self.topk_close)(self.topk_handle) };
        }
    }
}
