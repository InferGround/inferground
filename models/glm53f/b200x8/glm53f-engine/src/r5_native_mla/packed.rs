//! Original AOT sparse MLA over the actual main cache and DSA plan views.
//! This is an eager latent-output consumer, not an entire model or V projection.
use super::*;
use crate::forward_device::sync_kernel_writes;
use crate::rank_arena::ArenaDevice;
use crate::serving_batch::{PackedBatch, decode_context};
use crate::serving_dsa::Selection;
use crate::serving_mla::{MainCacheFormat, View};
use glm53f_kernels::host::h2d_async;
use glm53f_kernels::CaptureGuard;
use std::marker::PhantomData;
use std::rc::Rc;
const MANIFEST_SHA: &str = "eea4ab2c02dad16008503f6a9e2c16d421e6d1ff9ddd32038edcd1f9aa1f5224";
const FP8_MANIFEST_SHA: &str = "60df716d62dfab3f56be14a91ecfd507977825d934b450f9012e3afc48c096a6";
/// The static-scheduling FP8 SDK: its libfmha.so schedules a sparse-MLA launch of more single-CTA
/// tiles than SMs statically (one tile per CTA, `scripts/glm53f/capacity-build-fmha.py
/// --static-sparse`), so such a launch has no persistent second tile and need not be split.
/// Its manifest says so (`static_sparse_scheduler`); the cubin set is unchanged.
const FP8_STATIC_SPARSE_MANIFEST_SHA: &str = "9fb0b5aaa2166c7e4335255cab70392b57d7350f04ec03de1ee8eea2358a8d35";
/// The same SDK as installed from the release assets: its manifest has lost the provenance
/// record (`derived_from`, host paths), so it is pinned by [`sdk_identity`] instead (modules,
/// cubins and the scheduler flag of FP8_STATIC_SPARSE_MANIFEST_SHA).
const FP8_STATIC_SPARSE_IDENTITY: &str = "16f9e9d37c4e103236436ea7e0f93252a6991a8b0f5c3a7bed91f04113ba2a93";
/// The same SDK with libfmha.so rebuilt with relative source paths (the same host code and
/// SASS, function by function; every cubin unchanged).
const FP8_STATIC_SPARSE_REBUILT_IDENTITY: &str = "ed2f4ff84caa2c6606cea836f09df442aa84416b6d290e45ae444f12dfcf41f5";
/// GLM-5.3-Flash FlashInfer 0.7.4 static-sparse FP8 SDK with libfmha.so compiled on the build
/// host (glm53f-serve/tools/build-fmha.py, BUILT_ON_HOST): the release asset carries libadapter.so,
/// libframe.so and manifest.json whose libfmha.so row names the measured device digest
/// (scripts/build/device-sections.py digest) over the 47 FlashInfer 0.7.4 FP8 cubins.
const FP8_STATIC_SPARSE_BUILT_IDENTITY: &str = "568d59d964e4f5cceb2edb0163592389326d9e3e384449d951c37343caf74423";

/// SHA-256 of what an SDK manifest makes the runtime load, one line per entry: every module
/// (`module <name> <bytes> <sha256>`) and cubin (`cubin <file> <key> <bytes> <sha256>`), each
/// sorted by name, then `static_sparse_scheduler <bool>`. Provenance keys do not take part.
fn sdk_identity(cfg: &Value) -> Option<String> {
    let mut text = String::new();
    let modules = cfg["modules"].as_object()?;
    let mut names: Vec<&String> = modules.keys().collect();
    names.sort();
    for name in names {
        let row = &modules[name];
        if row.get("built").is_some() {
            // Built on the host (BUILT_ON_HOST): named by its device code, not its bytes.
            let digest = built_device_digest(row)?;
            text += &format!("module {name} built {digest}\n");
        } else {
            text += &format!("module {name} {} {}\n", row["bytes"].as_u64()?, row["sha256"].as_str()?);
        }
    }
    let mut cubins: Vec<&Value> = cfg["cubins"].as_array()?.iter().collect();
    cubins.sort_by(|a, b| a["file"].as_str().cmp(&b["file"].as_str()));
    for row in cubins {
        text += &format!(
            "cubin {} {} {} {}\n",
            row["file"].as_str()?,
            row["key"].as_str()?,
            row["bytes"].as_u64()?,
            row["sha256"].as_str()?
        );
    }
    text += &format!("static_sparse_scheduler {}\n", cfg["static_sparse_scheduler"].as_bool().unwrap_or(false));
    Some(crate::mtp_head::sha256_hex(text.as_bytes()))
}

/// The `built` value of a manifest module row compiled on the build host rather than shipped
/// (glm53f-serve/tools/build-fmha.py): the row names the module's device digest, and the
/// build writes the module's own bytes, sha256 and fnv1a64 to `<module>.json` next to it.
/// Another host compiler gives other host bytes, so only the device code is pinned.
const BUILT_ON_HOST: &str = "host";

/// The pinned device digest of a built-on-host row (64 lowercase hex), or None.
fn built_device_digest(row: &Value) -> Option<&str> {
    let digest = row["device_digest"].as_str()?;
    (row["built"].as_str() == Some(BUILT_ON_HOST)
        && digest.len() == 64
        && digest.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
    .then_some(digest)
}

/// The row a module is checked against: the manifest's own row, or for a module built on the
/// host the build's record `<file>.json`, which must name the manifest's device digest.
fn module_row(directory: &Path, file: &str, row: &Value) -> Result<Value> {
    if row.get("built").is_none() {
        return Ok(row.clone());
    }
    let digest = built_device_digest(row).ok_or_else(|| error(format!("packed module {file}: bad built row")))?;
    let path = directory.join(format!("{file}.json"));
    let raw = std::fs::read(&path).map_err(|e| {
        error(format!("packed module {file} is built on the host and has no record {} ({e}): run the build", path.display()))
    })?;
    if raw.len() > 1 << 16 {
        return Err(error(format!("packed module record {} exceeds 64 KiB", path.display())));
    }
    let record: Value = serde_json::from_slice(&raw).map_err(error)?;
    if record["module"].as_str() != Some(file) || record["device_digest"].as_str() != Some(digest) {
        return Err(error(format!(
            "packed module {file}: the build's device code ({}) is not the validated one ({digest})",
            record["device_digest"].as_str().unwrap_or("none")
        )));
    }
    Ok(serde_json::json!({"bytes": record["bytes"], "sha256": record["sha256"], "fnv1a64": record["fnv1a64"]}))
}
/// The dynamic symbols libfmha.so exports (glm53f-serve/tools/build-fmha.py checks the same).
const HOST_EXPORTS: [&[u8]; 4] = [
    b"__tvm_ffi_trtllm_paged_attention_decode\0",
    b"__tvm_ffi_trtllm_ragged_attention\0",
    b"FlashInferSetCubinCallback\0",
    b"FlashInferSetCurrentCubin\0",
];
/// Every name of HOST_EXPORTS resolved by `lookup`; the first missing one is named.
fn check_exports(module: &str, lookup: impl Fn(&'static [u8]) -> Result<()>) -> Result<()> {
    for name in HOST_EXPORTS {
        lookup(name).map_err(|e| {
            let shown = String::from_utf8_lossy(&name[..name.len() - 1]);
            error(format!("packed module {module} lacks the exported symbol {shown} ({e})"))
        })?;
    }
    Ok(())
}
const MAX_ROWS: usize = crate::serving_batch::MAX_STEP_ROWS;

/// The dense (non-causal) BF16 attention of the vision tower, [`Decoder::attend_dense`]: FlashInfer's
/// context kernels for separate Q, K and V of 128-wide heads. They are not in the SDK manifest, which
/// lists the decode kernels only; they come from the pinned FlashInfer cubin wheel, by the names and
/// SHA-256 of the metadata libfmha.so is compiled against. Its launcher asks for the persistent one.
pub(crate) const DENSE_HEAD_DIM: usize = 128;
/// (cubin key, bytes, SHA-256).
const DENSE_CUBINS: [(&str, u64, &str); 2] = [
    (
        "f50085594b9adcf9cbde7b8ea108c8587fa99b4c/fmha/trtllm-gen//fmhaSm100aKernel_QkvBfloat16OBfloat16H128SeparateQkvDenseVarSeqQ256Kv128PersistentContext.cubin",
        107440,
        "aa48dff943cb1ab81a71aecfa9d6ce933fa3447679ebf1adf865c3eb246ecde9",
    ),
    (
        "f50085594b9adcf9cbde7b8ea108c8587fa99b4c/fmha/trtllm-gen//fmhaSm100aKernel_QkvBfloat16OBfloat16H128SeparateQkvDenseVarSeqQ256Kv128StaticContext.cubin",
        96240,
        "57ee975efb573b0316a048aa30d677ab2ff6bf41b026aff447be3d8953fdb7d0",
    ),
];
/// The images of DENSE_CUBINS; None when the wheel is not there (a bare SDK directory), which only
/// refuses the vision tower.
fn dense_images(directory: &Path) -> Result<Option<Vec<CubinImage>>> {
    let mut out = Vec::with_capacity(DENSE_CUBINS.len());
    for (key, bytes, sha) in DENSE_CUBINS {
        let path = wheel_cubin(directory, key)?;
        let data = match std::fs::read(&path) {
            Ok(data) => data,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(error(format!("{}: {e}", path.display()))),
        };
        if data.len() as u64 != bytes || crate::mtp_head::sha256_hex(&data) != sha {
            return Err(error(format!("{} is not the pinned dense attention cubin", path.display())));
        }
        out.push((CString::new(key).map_err(error)?, CString::new(sha).map_err(error)?, data));
    }
    Ok(Some(out))
}

/// `TVMFFIAny` (tvm/ffi/c_api.h): one argument of a TVM FFI safe call.
#[repr(C)]
#[derive(Clone, Copy)]
struct FfiAny {
    type_index: i32,
    zero_padding: u32,
    value: u64,
}
const _: () = assert!(std::mem::size_of::<FfiAny>() == 16);
impl FfiAny {
    const NONE: Self = Self { type_index: 0, zero_padding: 0, value: 0 };
    fn int(value: i64) -> Self {
        Self { type_index: 1, zero_padding: 0, value: value as u64 }
    }
    fn bool(value: bool) -> Self {
        Self { type_index: 2, zero_padding: 0, value: u64::from(value) }
    }
    fn float(value: f64) -> Self {
        Self { type_index: 3, zero_padding: 0, value: value.to_bits() }
    }
    fn tensor(value: &Tensor) -> Self {
        Self { type_index: 7, zero_padding: 0, value: std::ptr::from_ref(value) as u64 }
    }
}

/// One sequence of dense attention: BF16 `[tokens, heads, DENSE_HEAD_DIM]`, contiguous.
pub(crate) struct Dense<'a> {
    pub(crate) query: &'a DeviceBuf,
    pub(crate) key: &'a DeviceBuf,
    pub(crate) value: &'a DeviceBuf,
    pub(crate) out: &'a mut DeviceBuf,
    /// Three i32 on the device: 0, tokens, tokens (the cumulative lengths, then the length).
    pub(crate) lengths: &'a DeviceBuf,
    pub(crate) tokens: usize,
    pub(crate) heads: usize,
    /// Multiplies q.k before the softmax.
    pub(crate) scale: f64,
}

/// Rows per sparse decode launch: at most one CTA per SM.
///
/// The selected FP8 64-head trtllm-gen sparse decode (single-CTA, persistent KeepsAb)
/// runs one CTA per row. When a launch has more rows than SMs, a CTA processes a second
/// tile in its persistent loop, and rows with a short KV then sometimes come out wrong
/// and differ from launch to launch (FlashInfer issue 6389; measured on GLM-5.3 extend
/// steps). Balanced parts of more than SM/2
/// rows keep the same single-CTA kernel, so results stay bitwise equal to one launch.
/// The one exception is SM + 1 rows: the halves are SM/2 and SM/2 + 1 rows, and the
/// smaller one may select the multi-CTA kernel, which is deterministic but rounds
/// differently. Determinism wins over equality with the single launch here. A `digest` build may override the cap with
/// `GLM53F_DEBUG_DECODE_SPLIT_ROWS`.
fn split_rows(sm: usize) -> usize {
    #[cfg(feature = "digest")]
    if let Some(rows) = std::env::var("GLM53F_DEBUG_DECODE_SPLIT_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        return rows;
    }
    sm
}
/// Balanced `(first row, rows)` parts of at most `limit` rows each.
fn launch_parts(rows: usize, limit: usize) -> Vec<(usize, usize)> {
    let parts = rows.div_ceil(limit.clamp(1, rows.max(1)));
    (0..parts)
        .map(|part| {
            let first = rows * part / parts;
            (first, rows * (part + 1) / parts - first)
        })
        .collect()
}
pub(crate) fn counter_bytes(rows: usize, sm: usize) -> Result<usize> {
    if !(1..=MAX_ROWS).contains(&rows) || !(1..=256).contains(&sm) {
        return Err(error("packed counter geometry refused"));
    }
    Ok((rows * HEADS).max(sm).next_multiple_of(8) * 4)
}
fn geometry(rows: usize, tokens: u32, max_length: u32) -> Result<()> {
    if !(1..=MAX_ROWS).contains(&rows)
        || tokens == 0
        || !tokens.is_multiple_of(128)
        || tokens > crate::serve_launch::MAX_RESIDENT_TOKENS
        || max_length == 0
        || max_length > tokens
        || max_length > 1_048_576
    {
        return Err(error("packed sparse attention shape refused"));
    }
    Ok(())
}
struct DecoderOps {
    call: Adapter,
    entry: SafeCall,
    set_stream: SetStream,
    misses: Misses,
    /// `trtllm_ragged_attention`; None without the cubins of DENSE_CUBINS.
    dense: Option<SafeCall>,
}
pub(crate) struct Decoder {
    module: Module,
    ops: DecoderOps,
    _stream: Arc<Mutex<Stream>>,
    pointer: usize,
    actor: ThreadId,
    rank: i32,
    sm: i64,
    max_rows: usize,
    scale: f64,
    format: MainCacheFormat,
    /// The SDK schedules oversubscribed sparse launches statically.
    static_sparse: bool,
    workspace: DeviceBuf,
    counter: DeviceBuf,
    output: DeviceBuf,
    /// Debug-only (`digest` feature): a second output of the same launch, for the
    /// same-input reproducibility check of the sparse decode.
    #[cfg(feature = "digest")]
    check: DeviceBuf,
    poisoned: bool,
    _actor_local: PhantomData<Rc<()>>,
}
impl Decoder {
    /// Load only the frozen AOT decoder and its images, with no legacy KV bank.
    ///
    /// # Safety
    /// The Arc must retain the actual owning Stream without replacing its value
    /// until this decoder is dropped. Do not hold its mutex during construction.
    pub(crate) unsafe fn open(
        directory: &Path,
        stream: Arc<Mutex<Stream>>,
        rank: i32,
        max_rows: usize,
        scale: f64,
    ) -> Result<Self> {
        unsafe {
            Self::open_profile(
                directory,
                stream,
                rank,
                max_rows,
                scale,
                MainCacheFormat::Bf16,
            )
        }
    }
    /// Load the separately pinned raw FP8 image set; output remains BF16.
    ///
    /// # Safety
    /// The original actor, actual stream and process-lifetime registry contract applies.
    pub(crate) unsafe fn open_fp8(
        directory: &Path,
        stream: Arc<Mutex<Stream>>,
        rank: i32,
        max_rows: usize,
        scale: f64,
    ) -> Result<Self> {
        unsafe {
            Self::open_profile(
                directory,
                stream,
                rank,
                max_rows,
                scale,
                MainCacheFormat::Fp8E4m3,
            )
        }
    }
    unsafe fn open_profile(
        directory: &Path,
        stream: Arc<Mutex<Stream>>,
        rank: i32,
        max_rows: usize,
        scale: f64,
        format: MainCacheFormat,
    ) -> Result<Self> {
        if glm53f_kernels::is_stub_build() {
            return Err(error("packed MLA requires a CUDA build"));
        }
        if !(0..8).contains(&rank)
            || current_device_index() != rank
            || !(1..=MAX_ROWS).contains(&max_rows)
            || !scale.is_finite()
            || scale <= 0.0
            || CaptureGuard::active()
        {
            return Err(error("packed cold rank, row capacity or scale refused"));
        }
        let raw_manifest = std::fs::read(directory.join("manifest.json")).map_err(error)?;
        let digest = crate::mtp_head::sha256_hex(&raw_manifest);
        let cfg: Value = serde_json::from_slice(&raw_manifest).map_err(error)?;
        let installed = || {
            let identity = sdk_identity(&cfg);
            identity.as_deref() == Some(FP8_STATIC_SPARSE_IDENTITY)
                || identity.as_deref() == Some(FP8_STATIC_SPARSE_REBUILT_IDENTITY)
                || identity.as_deref() == Some(FP8_STATIC_SPARSE_BUILT_IDENTITY)
                || (cfg["profile"].as_str() == Some("glm53f-fp8-raw576") && identity.is_some())
        };
        let static_sparse = match format {
            MainCacheFormat::Bf16 if digest == MANIFEST_SHA => false,
            MainCacheFormat::Fp8E4m3 if digest == FP8_MANIFEST_SHA => false,
            MainCacheFormat::Fp8E4m3 if digest == FP8_STATIC_SPARSE_MANIFEST_SHA => true,
            MainCacheFormat::Fp8E4m3 if installed() => {
                cfg["static_sparse_scheduler"].as_bool().unwrap_or(false)
            }
            _ => return Err(error("packed AOT manifest differs from the selected SDK")),
        };
        if cfg["static_sparse_scheduler"].as_bool().unwrap_or(false) != static_sparse {
            return Err(error("packed SDK scheduler flag differs from its pinned identity"));
        }
        let open = |file| {
            let row = &module_row(directory, file, &cfg["modules"][file])?;
            let bytes = checked_bytes(&directory.join(file), row)?;
            if row["sha256"].as_str() != Some(crate::mtp_head::sha256_hex(&bytes).as_str()) {
                return Err(error(format!("packed module SHA changed: {file}")));
            }
            Module::open(
                directory,
                Identity {
                    file,
                    bytes: bytes.len(),
                    fnv1a64: field_u64(row, "fnv1a64")?,
                },
            )
        };
        let guard = stream.lock().map_err(error)?;
        if guard.as_raw().is_null() || guard.is_capturing().map_err(error)? {
            return Err(error("packed cold stream must be eager"));
        }
        type StreamDevice = unsafe extern "C" fn(Raw, *mut i32) -> i32;
        let stream_device = unsafe {
            std::mem::transmute::<Raw, StreamDevice>(Module::process_symbol(
                b"cudaStreamGetDevice\0",
            )?)
        };
        let mut actual = -1;
        stage(
            unsafe { stream_device(guard.as_raw(), &mut actual) },
            "packed actual stream device",
        )?;
        if actual != rank {
            return Err(error("packed actual stream device differs from rank"));
        }
        let host = open("libfmha.so")?;
        // Every entry point the module must export, checked before any is used: a module
        // built on the host is pinned by its device code, so a broken host side shows here.
        check_exports("libfmha.so", |name| host.symbol(name).map(|_| ()))?;
        let retained_host = open("libfmha.so")?;
        let adapter = open("libadapter.so")?;
        let frame = open("libframe.so")?;
        let sm_query = symbol!(frame, "r5_mla_sm_count", SmCount);
        let mut sm = 0;
        stage(unsafe { sm_query(rank, &mut sm) }, "packed SM count")?;
        let counter_extent = counter_bytes(max_rows, usize::try_from(sm).map_err(error)?)?;
        let images = images(directory, &cfg)?;
        let image_rows = cfg["cubins"]
            .as_array()
            .ok_or_else(|| error("packed cubin manifest absent"))?;
        let image_count = match format {
            MainCacheFormat::Bf16 => 51,
            MainCacheFormat::Fp8E4m3 => 47,
        };
        if images.len() != image_count || image_rows.len() != images.len() {
            return Err(error(
                "packed SDK requires its exact profile-specific image set",
            ));
        }
        for ((_, sha, data), row) in images.iter().zip(image_rows) {
            if row["sha256"].as_str() != Some(crate::mtp_head::sha256_hex(data).as_str())
                || sha.to_bytes() != row["sha256"].as_str().unwrap_or("").as_bytes()
            {
                return Err(error("packed cubin SHA changed"));
            }
        }
        let dense = dense_images(directory)?;
        let entry = symbol!(host, "__tvm_ffi_trtllm_ragged_attention", SafeCall);
        let dense_entry = dense.is_some().then_some(entry);
        let images: Vec<CubinImage> = images.into_iter().chain(dense.into_iter().flatten()).collect();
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
        let register = symbol!(adapter, "r5_fmha_register_cubins", Register);
        let callback = host.symbol(b"FlashInferSetCubinCallback\0")?;
        let current = host.symbol(b"FlashInferSetCurrentCubin\0")?;
        let ops = DecoderOps {
            call: match format {
                MainCacheFormat::Bf16 => symbol!(adapter, "r5_flashinfer_sparse_mla", Adapter),
                MainCacheFormat::Fp8E4m3 => {
                    symbol!(adapter, "glm53f_capacity_sparse_mla_fp8", Adapter)
                }
            },
            entry: symbol!(host, "__tvm_ffi_trtllm_paged_attention_decode", SafeCall),
            set_stream: unsafe {
                std::mem::transmute::<Raw, SetStream>(Module::process_symbol(
                    b"TVMFFIEnvSetStream\0",
                )?)
            },
            misses: symbol!(adapter, "r5_fmha_cubin_misses", Misses),
            dense: dense_entry,
        };
        let mut counter = alloc(counter_extent)?;
        let pinned = DeviceBuf::alloc_pinned(counter_extent).map_err(error)?;
        let uploaded = h2d_async(
            &mut counter,
            0,
            &vec![0; counter_extent],
            &pinned,
            0,
            &guard,
        )
        .map_err(error);
        if sync_kernel_writes(&guard, "packed counter cold upload").is_err() {
            eprintln!("packed-mla: unknown cold upload completion; aborting with owners live");
            std::process::abort();
        }
        uploaded?;
        let decoder = Self {
            module: host,
            ops,
            _stream: stream.clone(),
            pointer: guard.as_raw() as usize,
            actor: thread::current().id(),
            rank,
            sm: i64::from(sm),
            max_rows,
            scale,
            format,
            static_sparse,
            workspace: alloc(384 << 20)?,
            counter,
            output: alloc(max_rows * HEADS * LATENT * 2)?,
            #[cfg(feature = "digest")]
            check: alloc(max_rows * HEADS * LATENT * 2)?,
            poisoned: false,
            _actor_local: PhantomData,
        };
        if ADMITTED.swap(true, Ordering::AcqRel) {
            return Err(error(
                "the native FlashInfer owner is already installed in this process",
            ));
        }
        let status = unsafe { register(callback, current, cubins.as_ptr(), cubins.len()) };
        // The upstream callback retains C pointers independently of the decoder.
        // Keep its code, metadata and image bytes alive even on registration error.
        std::mem::forget((retained_host, adapter, frame, cubins, images));
        stage(status, "packed exact cubin registration")?;
        drop(guard);
        Ok(decoder)
    }
    fn check(&self, stream: &Stream) -> Result<()> {
        self.module.check_owner()?;
        if self.poisoned
            || current_device_index() != self.rank
            || thread::current().id() != self.actor
            || self.pointer != stream.as_raw() as usize
            || CaptureGuard::refuses(stream).map_err(error)?
        {
            return Err(error("packed decoder is poisoned, foreign or captured"));
        }
        Ok(())
    }
    fn drain(&self, stream: &Stream) {
        if sync_kernel_writes(stream, "packed MLA last reader").is_err() {
            eprintln!("packed-mla: unknown last reader completion; aborting with all owners live");
            std::process::abort();
        }
    }
    /// Consume exactly the same plan and layer that produced both read-only views.
    ///
    /// # Safety
    /// Every view and its complete backing allocation must obey its owner contract.
    /// The decode is launched without programmatic dependent launch, so plain stream
    /// order runs it after its producers; it is not waited for. Submit output readers
    /// on the same stream before releasing the returned borrow.
    pub(crate) unsafe fn attend<'s, D: ArenaDevice>(
        &'s mut self,
        stream: &Stream,
        plan: &PackedBatch<'_, D>,
        main: &View<'_>,
        selected: &Selection<'_>,
    ) -> Result<Output<'s>> {
        self.check(stream)?;
        if main.format() != self.format {
            return Err(error("SDK and main cache dtype profiles differ"));
        }
        let identity = std::ptr::from_ref(plan) as usize;
        let rows = &plan.rows()[plan.rank_rows()[self.rank as usize].clone()];
        if main.batch_identity() != identity
            || selected.batch_identity() != identity
            || main.layer() != selected.layer()
            || main.rows() != rows.len()
            || selected.rows() != rows.len()
            || main.cache_tokens() != selected.cache_tokens()
        {
            return Err(error(
                "main and DSA views differ in actual plan, layer, rows or local pool",
            ));
        }
        let maximum = rows
            .iter()
            .map(|row| row.causal_len)
            .max()
            .ok_or_else(|| error("idle rank has no attention rows"))?;
        // Fixed bound for a bounded decode step; the kernel clamps its window to
        // top-k 2048, so the bound changes nothing once the real context reaches 2048.
        let maximum = decode_context(plan.mode(), maximum);
        let (cache, query) = unsafe { main.buffers(stream)? };
        let (_, physical, lengths) = unsafe { selected.buffers(stream)? };
        // Debug-only: the identical launch first writes the check output, so the two
        // results of one input state can be compared after the step.
        #[cfg(feature = "digest")]
        unsafe {
            #[cfg(feature = "digest-poison")]
            crate::forward_device::capacity_digest::poison(stream)?;
            let check = raw(&self.check);
            self.launch(
                stream,
                query,
                cache,
                physical,
                lengths,
                rows.len(),
                main.cache_tokens(),
                maximum,
                check,
            )?;
        }
        let output = raw(&self.output);
        unsafe {
            self.launch(
                stream,
                query,
                cache,
                physical,
                lengths,
                rows.len(),
                main.cache_tokens(),
                maximum,
                output,
            )?;
        }
        Ok(Output {
            owner: self,
            rows: rows.len(),
        })
    }
    /// Whether [`Self::attend_dense`] can run: the cubin wheel was next to the SDK.
    pub(crate) fn has_dense(&self) -> bool {
        self.ops.dense.is_some()
    }
    /// One dense non-causal attention over one sequence, by FlashInfer's `trtllm_ragged_attention`
    /// (the launcher and kernels vLLM and SGLang use), in stream order after its producers.
    ///
    /// # Safety
    /// The buffers must stay allocated until the stream has run past this call.
    pub(crate) unsafe fn attend_dense(&mut self, stream: &Stream, p: Dense<'_>) -> Result<()> {
        self.check(stream)?;
        let entry = self
            .ops
            .dense
            .ok_or_else(|| error("the vision tower's attention needs the FlashInfer cubin wheel next to the SDK"))?;
        let bytes = p.tokens * p.heads * DENSE_HEAD_DIM * 2;
        if p.tokens == 0
            || p.heads == 0
            || i32::try_from(p.tokens).is_err()
            || !(p.scale.is_finite() && p.scale > 0.0)
            || p.lengths.bytes() < 12
            || p.lengths.device() != self.rank
            || [p.query, p.key, p.value, &*p.out]
                .iter()
                .any(|b| b.device() != self.rank || b.bytes() < bytes)
        {
            return Err(error("dense attention geometry, extent or device refused"));
        }
        // All shape arrays have named storage alive through the external call.
        let (tokens, heads, dim) = (p.tokens as i64, p.heads as i64, DENSE_HEAD_DIM as i64);
        let shape = [tokens, heads, dim];
        let stride = [heads * dim, dim, 1];
        let [out, query, key, value] =
            [&*p.out, p.query, p.key, p.value].map(|b| Tensor::new(raw(b), self.rank, 4, 16, &shape, &stride));
        let workspace_shape = [self.workspace.bytes() as i64];
        let workspace = Tensor::new(raw(&self.workspace), self.rank, 1, 8, &workspace_shape, &[1]);
        let cumulative = Tensor::new(raw(p.lengths), self.rank, 0, 32, &[2], &[1]);
        let last = p.lengths.ptr_at(8).cast_mut().cast();
        let length = Tensor::new(last, self.rank, 0, 32, &[1], &[1]);
        let (int, none) = (FfiAny::int, FfiAny::NONE);
        // trtllm_ragged_attention of FlashInfer 0.7.4, argument by argument.
        let args: [FfiAny; 32] = [
            FfiAny::tensor(&out),
            FfiAny::tensor(&query),
            FfiAny::tensor(&key),
            FfiAny::tensor(&value),
            FfiAny::tensor(&workspace),
            FfiAny::tensor(&length),
            int(tokens),           // max_q_len
            int(tokens),           // max_kv_len
            FfiAny::float(p.scale), // bmm1_scale
            FfiAny::float(1.0),    // bmm2_scale
            FfiAny::float(1.0),    // o_sf_scale
            int(1),                // batch_size
            int(-1),               // window_left
            FfiAny::tensor(&cumulative),
            FfiAny::tensor(&cumulative),
            int(self.sm),
            FfiAny::bool(false), // enable_pdl
            FfiAny::bool(false), // is_causal
            int(workspace_shape[0]),
            none, // attention_sinks
            none, // skip_softmax_threshold_scale_factor
            none, // lse
            none, // use_fp16_softmax
            none, // uses_spcompress
            none, // sage_attn_sfs_q
            none, // sage_attn_sfs_k
            none, // sage_attn_sfs_p
            none, // sage_attn_sfs_v
            int(0),
            int(0),
            int(0),
            int(0),
        ];
        let mut result = FfiAny::NONE;
        let mut previous: Raw = std::ptr::null_mut();
        if unsafe { (self.ops.set_stream)(2, self.rank, stream.as_raw(), &mut previous) } != 0 {
            return Err(error("dense attention: binding the stream failed"));
        }
        let status = unsafe {
            entry(
                std::ptr::null_mut(),
                args.as_ptr().cast_mut().cast(),
                args.len() as i32,
                std::ptr::from_mut(&mut result).cast(),
            )
        };
        let restored = unsafe { (self.ops.set_stream)(2, self.rank, previous, std::ptr::null_mut()) };
        let misses = unsafe { (self.ops.misses)() };
        if status != 0 || restored != 0 || misses != 0 {
            self.poisoned = true;
            return Err(error(format!(
                "dense attention returned {status}, stream restore {restored}, cubin misses={misses}"
            )));
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch(
        &mut self,
        stream: &Stream,
        query: &DeviceBuf,
        cache: &DeviceBuf,
        physical: &DeviceBuf,
        lengths: &DeviceBuf,
        rows: usize,
        tokens: u32,
        maximum: u32,
        output: Raw,
    ) -> Result<()> {
        self.check(stream)?;
        geometry(rows, tokens, maximum)?;
        if rows > self.max_rows {
            return Err(error("packed query exceeds cold workspace capacity"));
        }
        let element = match self.format {
            MainCacheFormat::Bf16 => 2,
            MainCacheFormat::Fp8E4m3 => 1,
        };
        for (b, need) in [
            (query, rows * HEADS * ROW * element),
            (cache, tokens as usize * ROW * element),
            (physical, rows * INDEX_WIDTH * 4),
            (lengths, rows * 4),
        ] {
            if b.device() != self.rank || b.bytes() < need {
                return Err(error("packed consumer input extent or device refused"));
            }
        }
        // Balanced sub-launches of at most one row per SM each (see `split_rows`).
        let sm = usize::try_from(self.sm).map_err(error)?;
        // A statically scheduled SDK takes every row in one launch.
        let limit = if self.static_sparse { self.max_rows } else { split_rows(sm) };
        for (first, count) in launch_parts(rows, limit) {
            let offset = |base: Raw, bytes_per_row: usize| -> Raw {
                unsafe { base.cast::<u8>().add(first * bytes_per_row).cast() }
            };
            // All shape arrays have named storage alive through the external call.
            let out_shape = [count as i64, 1, 64, 512];
            let out_stride = [32768, 32768, 512, 1];
            let q_shape = [count as i64, 64, 576];
            let q_stride = [36864, 576, 1];
            let kv_shape = [i64::from(tokens) / 64, 1, 64, 576];
            let kv_stride = [36864, 36864, 576, 1];
            let workspace_shape = [self.workspace.bytes() as i64];
            let counter_shape = [self.counter.bytes() as i64];
            let table_shape = [count as i64, 1, INDEX_WIDTH as i64];
            let table_stride = [INDEX_WIDTH as i64, INDEX_WIDTH as i64, 1];
            let length_shape = [count as i64];
            let stride = [1];
            let output = Tensor::new(
                offset(output, HEADS * LATENT * 2),
                self.rank,
                4,
                16,
                &out_shape,
                &out_stride,
            );
            let (code, bits) = match self.format {
                MainCacheFormat::Bf16 => (4, 16),
                MainCacheFormat::Fp8E4m3 => (10, 8),
            };
            let query = Tensor::new(
                offset(raw(query), HEADS * ROW * element),
                self.rank,
                code,
                bits,
                &q_shape,
                &q_stride,
            );
            let kv = Tensor::new(raw(cache), self.rank, code, bits, &kv_shape, &kv_stride);
            let workspace = Tensor::new(
                raw(&self.workspace),
                self.rank,
                1,
                8,
                &workspace_shape,
                &stride,
            );
            let counter = Tensor::new(raw(&self.counter), self.rank, 1, 8, &counter_shape, &stride);
            let table = Tensor::new(
                offset(raw(physical), INDEX_WIDTH * 4),
                self.rank,
                0,
                32,
                &table_shape,
                &table_stride,
            );
            let lengths = Tensor::new(offset(raw(lengths), 4), self.rank, 0, 32, &length_shape, &stride);
            let args = Decode {
                out: &output,
                query: &query,
                kv: &kv,
                workspace: &workspace,
                counter: &counter,
                tables: &table,
                lengths: &lengths,
                max_kv_len: i64::from(maximum),
                sm_count: self.sm.min(i64::try_from(count).unwrap_or(i64::MAX)).max(1),
                scale: self.scale,
                // Without programmatic dependent launch the decode starts only after its
                // producers finished, in plain stream order, so no host wait is needed before
                // it. With the former drain in place PDL could never overlap anything, so the
                // kernels run exactly as before.
                enable_pdl: 0,
            };
            let status = unsafe {
                (self.ops.call)(self.ops.entry, self.ops.set_stream, stream.as_raw(), &args)
            };
            let misses = unsafe { (self.ops.misses)() };
            if status != 0 || misses != 0 {
                self.poisoned = true;
                return Err(error(format!(
                    "packed SDK returned {status}, cubin misses={misses}"
                )));
            }
        }
        Ok(())
    }
}
impl Drop for Decoder {
    fn drop(&mut self) {
        if current_device_index() != self.rank || thread::current().id() != self.actor {
            eprintln!("packed-mla: foreign final owner; aborting with all owners live");
            std::process::abort();
        }
        self.drain(&Stream::from_raw(self.pointer as Raw));
    }
}
pub(crate) struct Output<'a> {
    owner: &'a Decoder,
    rows: usize,
}
impl Output<'_> {
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }
    /// # Safety
    /// Submit all readers on this stream before releasing the output borrow.
    /// Only `rows * 64 * 512` BF16 values are valid, not the cold allocation tail.
    pub(crate) unsafe fn buffer(&self, stream: &Stream) -> Result<&DeviceBuf> {
        self.owner.check(stream)?;
        Ok(&self.owner.output)
    }
    /// Debug-only: the second result of the same sparse decode input.
    ///
    /// # Safety
    /// As for `buffer`.
    #[cfg(feature = "digest")]
    pub(crate) unsafe fn check_buffer(&self, stream: &Stream) -> Result<&DeviceBuf> {
        self.owner.check(stream)?;
        Ok(&self.owner.check)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_missing_wheel_only_refuses_the_dense_attention_and_a_wrong_cubin_is_an_error() {
        let kernels = std::env::temp_dir().join(format!("glm53f-dense-cubins-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&kernels);
        let sdk = kernels.join("glm53f/sdk");
        std::fs::create_dir_all(&sdk).unwrap();
        assert!(dense_images(&sdk).unwrap().is_none());
        for (key, _, _) in DENSE_CUBINS {
            let path = wheel_cubin(&sdk, key).unwrap();
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"another").unwrap();
        }
        assert!(dense_images(&sdk).err().unwrap().to_string().contains("not the pinned dense attention cubin"));
        std::fs::remove_dir_all(&kernels).unwrap();
    }
    #[test]
    fn ffi_arguments_carry_tvm_type_codes() {
        let code = |a: FfiAny| (a.type_index, a.zero_padding, a.value);
        assert_eq!(code(FfiAny::NONE), (0, 0, 0));
        assert_eq!(code(FfiAny::int(-1)), (1, 0, u64::MAX));
        assert_eq!(code(FfiAny::bool(true)), (2, 0, 1));
        assert_eq!(code(FfiAny::float(0.125)), (3, 0, 0.125f64.to_bits()));
        let (shape, stride) = ([1], [1]);
        let t = Tensor::new(std::ptr::null_mut(), 0, 0, 32, &shape, &stride);
        assert_eq!(code(FfiAny::tensor(&t)), (7, 0, std::ptr::from_ref(&t) as u64));
    }
    #[test]
    fn an_installed_sdk_takes_the_cubins_it_lacks_from_the_wheel() {
        let kernels = std::env::temp_dir().join(format!("glm53f-sdk-cubins-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&kernels);
        let sdk = kernels.join("glm53f/sdk");
        let wheel = kernels.join("glm53f/flashinfer-cubin/flashinfer_cubin/cubins");
        std::fs::create_dir_all(sdk.join("cubins")).unwrap();
        std::fs::create_dir_all(wheel.join("a1/fmha/trtllm-gen")).unwrap();
        std::fs::write(sdk.join("cubins/own.cubin"), b"own").unwrap();
        std::fs::write(wheel.join("a1/fmha/trtllm-gen/k.cubin"), b"wheel").unwrap();
        let row = |file: &str, key: &str, data: &[u8]| {
            serde_json::json!({"file": file, "key": key, "bytes": data.len(),
                               "fnv1a64": crate::forward_device::fnv1a64_bytes(data), "sha256": "ab".repeat(32)})
        };
        // The SDK's own copy wins; a cubin it lacks comes from the wheel by key, whose
        // empty component (`//`, as FlashInfer writes the keys) is skipped.
        let cfg = serde_json::json!({"cubins": [row("cubins/own.cubin", "a1/fmha/trtllm-gen//own.cubin", b"own"),
                                                row("cubins/k.cubin", "a1/fmha/trtllm-gen//k.cubin", b"wheel")]});
        let got = images(&sdk, &cfg).unwrap();
        assert_eq!(got.iter().map(|(_, _, data)| data.as_slice()).collect::<Vec<_>>(), [&b"own"[..], &b"wheel"[..]]);
        // The wheel's bytes are checked like the SDK's.
        let cfg = serde_json::json!({"cubins": [row("cubins/k.cubin", "a1/fmha/trtllm-gen//k.cubin", b"other")]});
        assert!(images(&sdk, &cfg).is_err());
        for key in ["a1/../a1/fmha/trtllm-gen/k.cubin", "/a1/fmha/trtllm-gen/k.cubin/..", "", "//", "a1/missing.cubin"] {
            let cfg = serde_json::json!({"cubins": [row("cubins/k.cubin", key, b"wheel")]});
            assert!(images(&sdk, &cfg).is_err(), "{key}");
        }
        std::fs::remove_dir_all(&kernels).unwrap();
    }
    #[test]
    fn the_sdk_identity_ignores_provenance_and_follows_every_loaded_file() {
        let cfg = serde_json::json!({
            "modules": {"libfmha.so": {"bytes": 3, "sha256": "aa"}, "libadapter.so": {"bytes": 2, "sha256": "bb"}},
            "cubins": [{"file": "cubins/2.cubin", "key": "k2", "bytes": 5, "sha256": "dd"},
                       {"file": "cubins/1.cubin", "key": "k1", "bytes": 4, "sha256": "cc"}],
            "static_sparse_scheduler": true,
            "derived_from": {"directory": "/somewhere"},
        });
        let text = "module libadapter.so 2 bb\nmodule libfmha.so 3 aa\n\
                    cubin cubins/1.cubin k1 4 cc\ncubin cubins/2.cubin k2 5 dd\nstatic_sparse_scheduler true\n";
        let base = sdk_identity(&cfg).unwrap();
        assert_eq!(base, crate::mtp_head::sha256_hex(text.as_bytes()));
        let mut v = cfg.clone();
        v.as_object_mut().unwrap().remove("derived_from");
        assert_eq!(sdk_identity(&v).unwrap(), base);
        for edit in [
            "/modules/libfmha.so/sha256", "/cubins/0/key", "/cubins/1/sha256",
        ] {
            let mut v = cfg.clone();
            *v.pointer_mut(edit).unwrap() = serde_json::json!("ee");
            assert_ne!(sdk_identity(&v).unwrap(), base, "{edit}");
        }
        let mut v = cfg.clone();
        v["static_sparse_scheduler"] = serde_json::json!(false);
        assert_ne!(sdk_identity(&v).unwrap(), base);
        assert!(sdk_identity(&serde_json::json!({"modules": {}})).is_none());
    }

    #[test]
    fn a_module_built_on_the_host_is_named_by_its_device_code_and_checked_by_its_record() {
        let digest = "a".repeat(64);
        let built = serde_json::json!({"built": "host", "device_digest": digest});
        let cfg = serde_json::json!({
            "modules": {"libfmha.so": built, "libadapter.so": {"bytes": 2, "sha256": "bb"}},
            "cubins": [{"file": "cubins/1.cubin", "key": "k1", "bytes": 4, "sha256": "cc"}],
            "static_sparse_scheduler": true,
        });
        let text = format!(
            "module libadapter.so 2 bb\nmodule libfmha.so built {digest}\n\
             cubin cubins/1.cubin k1 4 cc\nstatic_sparse_scheduler true\n"
        );
        assert_eq!(sdk_identity(&cfg).unwrap(), crate::mtp_head::sha256_hex(text.as_bytes()));
        // Another validated device digest is another identity; a malformed one is none.
        let mut other = cfg.clone();
        other["modules"]["libfmha.so"]["device_digest"] = serde_json::json!("b".repeat(64));
        assert_ne!(sdk_identity(&other), sdk_identity(&cfg));
        for bad in [serde_json::json!("A".repeat(64)), serde_json::json!("a".repeat(63)), serde_json::json!(null)] {
            let mut v = cfg.clone();
            v["modules"]["libfmha.so"]["device_digest"] = bad;
            assert!(sdk_identity(&v).is_none());
        }
        let mut v = cfg.clone();
        v["modules"]["libfmha.so"]["built"] = serde_json::json!("release");
        assert!(sdk_identity(&v).is_none());

        let dir = std::env::temp_dir().join(format!("glm53f-sdk-built-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shipped = serde_json::json!({"bytes": 2, "sha256": "bb", "fnv1a64": 7});
        assert_eq!(module_row(&dir, "libadapter.so", &shipped).unwrap(), shipped);
        // No record yet: the build has not run.
        let err = module_row(&dir, "libfmha.so", &built).unwrap_err().to_string();
        assert!(err.contains("run the build"), "{err}");
        let record = |device: &str| {
            serde_json::json!({"module": "libfmha.so", "bytes": 3, "sha256": "dd", "fnv1a64": 9,
                               "device_digest": device, "cxx": "13.2.0"})
        };
        std::fs::write(dir.join("libfmha.so.json"), record(&digest).to_string()).unwrap();
        assert_eq!(
            module_row(&dir, "libfmha.so", &built).unwrap(),
            serde_json::json!({"bytes": 3, "sha256": "dd", "fnv1a64": 9})
        );
        // A build whose device code is not the validated one is refused.
        std::fs::write(dir.join("libfmha.so.json"), record(&"b".repeat(64)).to_string()).unwrap();
        let err = module_row(&dir, "libfmha.so", &built).unwrap_err().to_string();
        assert!(err.contains("not the validated one"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn every_export_is_resolved_and_a_missing_one_is_named() {
        assert!(check_exports("libfmha.so", |_| Ok(())).is_ok());
        let missing = b"__tvm_ffi_trtllm_ragged_attention\0";
        let err = check_exports("libfmha.so", |name| {
            if name == missing { Err(error("undefined symbol")) } else { Ok(()) }
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("libfmha.so lacks the exported symbol __tvm_ffi_trtllm_ragged_attention"), "{err}");
        assert!(HOST_EXPORTS.iter().all(|n| n.last() == Some(&0)));
    }

    #[test]
    fn decode_launches_never_exceed_one_row_per_sm_and_keep_the_single_cta_kernel() {
        for rows in 1..=8192usize {
            let parts = launch_parts(rows, 148);
            assert_eq!(parts.iter().map(|p| p.1).sum::<usize>(), rows);
            assert_eq!(parts[0].0, 0);
            for pair in parts.windows(2) {
                assert_eq!(pair[0].0 + pair[0].1, pair[1].0);
            }
            assert!(parts.iter().all(|&(_, n)| n <= 148));
            if rows <= 148 {
                assert_eq!(parts, vec![(0, rows)]);
            } else if rows == 149 {
                // The documented exception: SM/2 and SM/2 + 1 rows.
                assert_eq!(parts, vec![(0, 74), (74, 75)]);
            } else {
                // More than SM/2 rows per part: the selector keeps one CTA per row.
                assert!(parts.iter().all(|&(_, n)| n > 74), "{rows}");
            }
        }
        assert_eq!(launch_parts(1024, 148).len(), 7);
    }
    #[test]
    fn counter_tracks_actual_query_rows_without_clamping_context() {
        assert_eq!(counter_bytes(1, 148).unwrap(), 608);
        assert_eq!(counter_bytes(2, 148).unwrap(), 608);
        assert_eq!(counter_bytes(3, 148).unwrap(), 768);
        assert_eq!(counter_bytes(16, 148).unwrap(), 4096);
        assert_eq!(counter_bytes(1024, 148).unwrap(), 262144);
        for (rows, sm) in [(0, 148), (MAX_ROWS + 1, 148), (1, 0), (1, 257)] {
            assert!(counter_bytes(rows, sm).is_err());
        }
        geometry(1024, 1_048_576, 1_048_576).unwrap();
        geometry(3, 8192, 2050).unwrap();
        for (rows, tokens, max) in [(0, 8192, 1), (1, 127, 1), (1, 8192, 8193), (1, 8192, 0)] {
            assert!(geometry(rows, tokens, max).is_err());
        }
        assert_eq!(std::mem::size_of::<Tensor>(), 48);
        assert_eq!(std::mem::size_of::<Decode>(), 88);
    }
    #[test]
    fn stub_refuses_before_loading_the_sdk_or_allocating() {
        if !glm53f_kernels::is_stub_build() {
            return;
        }
        let stream = Arc::new(Mutex::new(Stream::from_raw(
            std::ptr::dangling_mut::<c_void>(),
        )));
        for format in [MainCacheFormat::Bf16, MainCacheFormat::Fp8E4m3] {
            let result = unsafe {
                match format {
                    MainCacheFormat::Bf16 => {
                        Decoder::open(Path::new("/missing/sdk"), stream.clone(), 0, 1024, 0.0625)
                    }
                    MainCacheFormat::Fp8E4m3 => Decoder::open_fp8(
                        Path::new("/missing/sdk"),
                        stream.clone(),
                        0,
                        1024,
                        0.0625,
                    ),
                }
            };
            assert!(result
                .err()
                .unwrap()
                .to_string()
                .contains("requires a CUDA build"));
        }
    }
}
