//! Original AOT sparse MLA over the actual main cache and DSA plan views.
//! This is an eager latent-output consumer, not an entire model or V projection.
use super::*;
use crate::forward_device::sync_kernel_writes;
use crate::rank_arena::ArenaDevice;
use crate::serving_batch::{PackedBatch, decode_context};
use crate::serving_dsa::Selection;
use crate::serving_mla::{MainCacheFormat, View};
use hy4f_kernels::host::h2d_async;
use hy4f_kernels::CaptureGuard;
use std::marker::PhantomData;
use std::rc::Rc;
const MANIFEST_SHA: &str = "eea4ab2c02dad16008503f6a9e2c16d421e6d1ff9ddd32038edcd1f9aa1f5224";
/// Hy4f's FP8 SDK (made by an internal derivation script): libfmha.so built from FlashInfer 0.7.4's
/// sources with FlashInfer's own commands and no R10-e patch (by an internal build script, so every
/// launch is split to at most one row per SM), the sink-taking FP8 adapter, libframe.so, and the
/// 47 FP8 576/512 token-sparse cubins of FlashInfer 0.7.4. Pinned by [`sdk_identity`] (what the
/// manifest makes the runtime load; provenance and the directory name do not take part).
const HY4F_SDK_IDENTITY: &str = "b499564172c4e7142d02817465f9509f6423b481784427426a3b423a8cb085da";
/// The same SDK with libfmha.so compiled on the build host (hy4f-serve/tools/build-fmha.py,
/// [`BUILT_ON_HOST`]): the release asset no longer carries the module; its manifest row names the
/// device digest of the measured module (scripts/build/device-sections.py digest,
/// 2cb590c97d3a4fe1...; the module of HY4F_SDK_IDENTITY has the same digest), every other module and
/// every cubin unchanged (the identity derive-sdk.py prints for that manifest). The build applies
/// the static-scheduler patch ([`STATIC_PATCH`]), host code only: the device digest, so the
/// identity, is the same, and the module's record names the patch.
const HY4F_SDK_BUILT_IDENTITY: Option<&str> = Some("4b9f9e5688b7f98da6f31973db52a70d0b25451e18ed41043326a79665a0411e");

/// Whether an SDK manifest's [`sdk_identity`] is one of Hy4f's pinned FP8 SDKs.
fn is_hy4_sdk(identity: Option<&str>) -> bool {
    identity.is_some() && (identity == Some(HY4F_SDK_IDENTITY) || identity == HY4F_SDK_BUILT_IDENTITY)
}

/// SHA-256 of what an SDK manifest makes the runtime load, one line per entry: every module
/// (`module <name> <bytes> <sha256>`, or `module <name> built <device digest>` for a module built
/// on the host) and cubin (`cubin <file> <key> <bytes> <sha256>`), each sorted by name, then
/// `static_sparse_scheduler <bool>` and `attention_sinks <bool>` (whether the adapter takes the
/// sinks). Provenance keys do not take part.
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
    text += &format!("attention_sinks {}\n", cfg["attention_sinks"].as_bool().unwrap_or(false));
    Some(crate::mtp_head::sha256_hex(text.as_bytes()))
}

/// The patch of FlashInfer's FMHA launcher a host-built libfmha.so may carry (build-fmha.py
/// --static-sparse, named in its record's `patches`): a sparse-MLA launch with more single-CTA
/// tiles than SMs takes the static tile scheduler, one tile per CTA, instead of the persistent one,
/// whose second tile per CTA races (FlashInfer issue 6389). A launch of at most one tile per SM is
/// unchanged, so the split launches of [`split_rows`] run exactly as on an unpatched module; only
/// [`Decoder::set_static_sparse`]'s single launch reaches the patched branch.
const STATIC_PATCH: &str = "static-sparse-scheduler";

/// The `built` value of a manifest module row compiled on the build host rather than shipped
/// (hy4f-serve/tools/build-fmha.py): the row names the module's device digest, and the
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
    let mut checked = serde_json::json!({"bytes": record["bytes"], "sha256": record["sha256"], "fnv1a64": record["fnv1a64"]});
    if let Some(patches) = record.get("patches") {
        // Only a patched build names its patches (build-fmha.py).
        checked["patches"] = patches.clone();
    }
    Ok(checked)
}
/// Whether a module row from [`module_row`] names [`STATIC_PATCH`] (a shipped module never does).
fn static_patched(row: &Value) -> bool {
    row["patches"].as_array().is_some_and(|p| p.iter().any(|v| v.as_str() == Some(STATIC_PATCH)))
}
/// Rows per sparse decode launch: every row in one launch with the static scheduler on
/// ([`Decoder::set_static_sparse`]), else at most one row per SM ([`split_rows`]).
fn launch_limit(static_sparse: bool, max_rows: usize, sm: usize) -> usize {
    if static_sparse { max_rows } else { split_rows(sm) }
}
/// The dynamic symbols libfmha.so exports (hy4f-serve/tools/build-fmha.py checks the same).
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
/// `HY4F_DEBUG_DECODE_SPLIT_ROWS`.
fn split_rows(sm: usize) -> usize {
    #[cfg(feature = "digest")]
    if let Some(rows) = std::env::var("HY4F_DEBUG_DECODE_SPLIT_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        return rows;
    }
    sm
}
/// The SM count handed to FlashInfer's sparse MLA decode launcher for one launch of `rows`
/// sequences (one query row each).
///
/// FlashInfer splits a sequence's KV over
/// `min(tuned, max(1, sm_count / base_ctas))` CTAs (`fmhaKernels.cuh`,
/// `computeCtaAndClusterConfig`), where `base_ctas`, the CTAs before any split, is at least the
/// number of sequences. Batch-invariant (`batch_invariant` on): pass at most `rows`, so the split is 1 for
/// every launch whatever the batch, and a sequence's attention is reduced by one CTA in one
/// order. With more rows than SMs the split is already 1 and the device count is kept. One row:
/// FlashInfer's batch-1 min-latency mode may still split V (a known deviation: its interface cannot
/// pin one row's split). Off: the device's SM count, the derivation baseline's argument.
pub(crate) fn launch_sm_count(device_sms: i64, rows: usize, batch_invariant: bool) -> i64 {
    if !batch_invariant {
        return device_sms;
    }
    device_sms.min(i64::try_from(rows).unwrap_or(i64::MAX)).max(1)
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
/// A sparse index table width the FP8 adapter takes: SWA's 512, DSA's 2,048, or DFly2's 2,176
/// (a multiple of 4, at most 4,096).
fn index_width_ok(width: usize) -> Result<()> {
    if !(512..=4096).contains(&width) || !width.is_multiple_of(4) {
        return Err(error("sparse index width refused"));
    }
    Ok(())
}
/// Sink values [`Decoder::set_sinks`] takes: the trunk's `LAYERS` rows, or `ROWS_WITH_DFLY` with
/// DFly2's five draft rows after them, each of `HEADS` values.
fn sink_rows_ok(values: usize) -> bool {
    values == crate::attention_sinks::LAYERS * HEADS || values == crate::attention_sinks::ROWS_WITH_DFLY * HEADS
}
fn batch_invariant_context_bound(maximum: u32, pool_tokens: u32) -> u32 {
    if maximum <= crate::serving_batch::DECODE_CONTEXT_BOUND {
        crate::serving_batch::DECODE_CONTEXT_BOUND.min(pool_tokens)
    } else {
        maximum.next_power_of_two().min(pool_tokens)
    }
}

fn geometry(rows: usize, tokens: u32, max_length: u32) -> Result<()> {
    if !(1..=MAX_ROWS).contains(&rows)
        || tokens == 0
        || !tokens.is_multiple_of(64)
        || tokens > crate::serving_mla::MAX_POOL_TOKENS
        || max_length == 0
        || max_length > tokens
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
    /// Every row in one launch ([`Self::set_static_sparse`]); off at open, the split launches.
    static_sparse: bool,
    /// libfmha.so carries [`STATIC_PATCH`] (its record names it): the single launch may be turned on.
    static_capable: bool,
    /// [`launch_sm_count`]'s switch; off at open (the baseline), set by the serving runtime.
    batch_invariant: bool,
    /// Every layer's attention sinks, float32 `[LAYERS][HEADS]` (P3 S1); none at open, set by
    /// the serving runtime before any launch. `attend` refuses without them.
    sinks: Option<DeviceBuf>,
    /// Rows `sinks` holds: `attention_sinks::LAYERS`, or `ROWS_WITH_DFLY` with DFly2's draft rows.
    sink_rows: usize,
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
    /// Batch-invariant launches (see [`launch_sm_count`]). Call before the first launch or
    /// graph capture: the argument is part of a captured graph.
    pub(crate) fn set_batch_invariant(&mut self, on: bool) {
        self.batch_invariant = on;
    }
    /// Every row of a decode in one launch (`Options::static_sparse_decode`, on when served): a
    /// launch with more rows than SMs takes the static scheduler of a libfmha.so built with
    /// [`STATIC_PATCH`], one tile per CTA, instead of [`split_rows`]' balanced parts. Refused on an
    /// unpatched module, whose persistent scheduler would run a second tile per CTA. Off: the split
    /// launches, each of at most one row per SM, which the patch leaves as they are. Call before the
    /// first launch or graph capture: the launches are part of a captured graph.
    pub(crate) fn set_static_sparse(&mut self, on: bool) -> Result<()> {
        if on && !self.static_capable {
            return Err(error(format!(
                "the single-launch sparse decode needs libfmha.so built with the {STATIC_PATCH} patch \
                 (its record names it): rebuild the sdk group's module"
            )));
        }
        self.static_sparse = on;
        Ok(())
    }
    /// Hand the decoder every layer's attention sinks (`attention_sinks::load`: layer-major
    /// `[LAYERS][HEADS]` float32, as stored in the checkpoint) on its own stream, before any
    /// launch or graph capture. Each launch passes its layer's `HEADS` values as the kernel's
    /// attention sinks.
    ///
    /// With DFly2 on, `values` holds `ROWS_WITH_DFLY` rows (`attention_sinks::load_with_dfly`): the
    /// trunk's 78, then draft layer i's at row 78 + i ([`Self::sink_row`]).
    pub(crate) fn set_sinks(&mut self, stream: &Stream, values: &[f32]) -> Result<()> {
        self.check(stream)?;
        let rows = values.len() / HEADS;
        if !sink_rows_ok(values.len()) || values.iter().any(|v| !v.is_finite()) {
            return Err(error(
                "attention sinks must be LAYERS (or ROWS_WITH_DFLY with DFly2) x HEADS finite float32 values",
            ));
        }
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut buffer = alloc(bytes.len())?;
        let pinned = DeviceBuf::alloc_pinned(bytes.len()).map_err(error)?;
        let uploaded = h2d_async(&mut buffer, 0, &bytes, &pinned, 0, stream).map_err(error);
        if sync_kernel_writes(stream, "packed attention sinks upload").is_err() {
            eprintln!("packed-mla: unknown sinks upload completion; aborting with owners live");
            std::process::abort();
        }
        uploaded?;
        self.sinks = Some(buffer);
        self.sink_rows = rows;
        Ok(())
    }
    /// The device address of sink row `row`: `HEADS` float32 values, the trunk's layer `row` below
    /// 78, DFly2's draft layer i at row 78 + i (when [`Self::set_sinks`] took them).
    pub(crate) fn sink_row(&self, row: u16) -> Result<Raw> {
        match &self.sinks {
            Some(sinks) if usize::from(row) < self.sink_rows => {
                Ok(unsafe { raw(sinks).cast::<u8>().add(usize::from(row) * HEADS * 4).cast() })
            }
            Some(_) => Err(error(format!("sink row {row} is beyond the {} rows set", self.sink_rows))),
            None => Err(error("the decoder has no attention sinks: the serving runtime sets them first")),
        }
    }
    /// Rows of sinks [`Self::set_sinks`] took (0 before).
    #[allow(dead_code)] // The DFly2 draft forward's.
    pub(crate) fn sink_rows(&self) -> usize {
        self.sink_rows
    }
    unsafe fn open_profile(
        directory: &Path,
        stream: Arc<Mutex<Stream>>,
        rank: i32,
        max_rows: usize,
        scale: f64,
        format: MainCacheFormat,
    ) -> Result<Self> {
        if hy4f_kernels::is_stub_build() {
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
        // The manifest's own scheduler flag: false in every pinned SDK (Hy4f's static scheduler is
        // a patch of the host-built module, named by its record, and turned on by the runtime).
        let sdk_static = match format {
            MainCacheFormat::Bf16 if digest == MANIFEST_SHA => false,
            // Hy4f serves only through its own SDK: the GLM SDKs' adapters take no sinks.
            MainCacheFormat::Fp8E4m3 if is_hy4_sdk(sdk_identity(&cfg).as_deref()) => false,
            _ => return Err(error("packed AOT manifest differs from the selected SDK")),
        };
        if format == MainCacheFormat::Fp8E4m3 && cfg["attention_sinks"].as_bool() != Some(true) {
            return Err(error("the FP8 SDK's adapter must take the attention sinks"));
        }
        if cfg["static_sparse_scheduler"].as_bool().unwrap_or(false) != sdk_static {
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
        let static_capable = format == MainCacheFormat::Fp8E4m3
            && static_patched(&module_row(directory, "libfmha.so", &cfg["modules"]["libfmha.so"])?);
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
                    symbol!(adapter, "hy4f_capacity_sparse_mla_fp8", Adapter)
                }
            },
            entry: symbol!(host, "__tvm_ffi_trtllm_paged_attention_decode", SafeCall),
            set_stream: unsafe {
                std::mem::transmute::<Raw, SetStream>(Module::process_symbol(
                    b"TVMFFIEnvSetStream\0",
                )?)
            },
            misses: symbol!(adapter, "r5_fmha_cubin_misses", Misses),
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
            static_sparse: false,
            static_capable,
            batch_invariant: false,
            sinks: None,
            sink_rows: 0,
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
        let maximum = if self.batch_invariant {
            batch_invariant_context_bound(maximum, main.cache_tokens())
        } else {
            decode_context(plan.mode(), maximum)
        };
        // Hy4f attention takes its sinks, and only the FP8 adapter passes them.
        if self.format != MainCacheFormat::Fp8E4m3 {
            return Err(error("Hy4f attention needs the FP8 adapter, the one that passes the sinks"));
        }
        let layer = usize::from(main.layer());
        let heads = crate::hy4f_contract::layer_heads(layer);
        let sinks = match &self.sinks {
            Some(sinks) if layer < crate::attention_sinks::LAYERS => unsafe {
                raw(sinks).cast::<u8>().add(layer * HEADS * 4).cast()
            },
            Some(_) => return Err(error("attention layer beyond the sinks")),
            None => return Err(error("the decoder has no attention sinks: the serving runtime sets them first")),
        };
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
                heads,
                main.cache_tokens(),
                maximum,
                sinks,
                check,
                INDEX_WIDTH,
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
                heads,
                main.cache_tokens(),
                maximum,
                sinks,
                output,
                INDEX_WIDTH,
            )?;
        }
        Ok(Output {
            owner: self,
            rows: rows.len(),
        })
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
        heads: usize,
        tokens: u32,
        maximum: u32,
        sinks: Raw,
        output: Raw,
        width: usize,
    ) -> Result<()> {
        self.check(stream)?;
        geometry(rows, tokens, maximum)?;
        index_width_ok(width)?;
        if rows > self.max_rows || (heads != 32 && heads != 64) {
            return Err(error("packed query exceeds cold workspace capacity or unsupported head count"));
        }
        let element = match self.format {
            MainCacheFormat::Bf16 => 2,
            MainCacheFormat::Fp8E4m3 => 1,
        };
        for (b, need) in [
            (query, rows * heads * ROW * element),
            (cache, tokens as usize * ROW * element),
            (physical, rows * width * 4),
            (lengths, rows * 4),
        ] {
            if b.device() != self.rank || b.bytes() < need {
                return Err(error("packed consumer input extent or device refused"));
            }
        }
        // Balanced sub-launches of at most one row per SM each (see `split_rows`).
        let sm = usize::try_from(self.sm).map_err(error)?;
        // With the static scheduler on, every row in one launch.
        let limit = launch_limit(self.static_sparse, self.max_rows, sm);
        let h = heads as i64;
        for (first, count) in launch_parts(rows, limit) {
            let offset = |base: Raw, bytes_per_row: usize| -> Raw {
                unsafe { base.cast::<u8>().add(first * bytes_per_row).cast() }
            };
            // All shape arrays have named storage alive through the external call.
            let out_shape = [count as i64, 1, h, 512];
            let out_stride = [h * 512, h * 512, 512, 1];
            let q_shape = [count as i64, h, 576];
            let q_stride = [h * 576, 576, 1];
            let kv_shape = [i64::from(tokens) / 64, 1, 64, 576];
            let kv_stride = [36864, 36864, 576, 1];
            let workspace_shape = [self.workspace.bytes() as i64];
            let counter_shape = [self.counter.bytes() as i64];
            let table_shape = [count as i64, 1, width as i64];
            let table_stride = [width as i64, width as i64, 1];
            let length_shape = [count as i64];
            let stride = [1];
            let sink_shape = [h];
            let output = Tensor::new(
                offset(output, heads * LATENT * 2),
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
                offset(raw(query), heads * ROW * element),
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
                offset(raw(physical), width * 4),
                self.rank,
                0,
                32,
                &table_shape,
                &table_stride,
            );
            let lengths = Tensor::new(offset(raw(lengths), 4), self.rank, 0, 32, &length_shape, &stride);
            // DLPack float (code 2), 32 bits: this layer's sinks, the same for every sub-launch.
            let sink_view = Tensor::new(sinks, self.rank, 2, 32, &sink_shape, &stride);
            let args = Decode {
                out: &output,
                query: &query,
                kv: &kv,
                workspace: &workspace,
                counter: &counter,
                tables: &table,
                lengths: &lengths,
                max_kv_len: i64::from(maximum),
                sm_count: launch_sm_count(self.sm, count, self.batch_invariant),
                scale: self.scale,
                // Without programmatic dependent launch the decode starts only after its
                // producers finished, in plain stream order, so no host wait is needed before
                // it. With the former drain in place PDL could never overlap anything, so the
                // kernels run exactly as before.
                enable_pdl: 0,
                sinks: &sink_view,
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
    /// A sparse MLA decode over index rows the caller assembled (a DFly draft pass): row `i`
    /// of `indices` (`width` physical slots, -1 padded) and its valid-entry count
    /// `lengths[i]`, the attention sinks of `sink_row` (a draft layer's own row, not the cache
    /// layer's). The table width is the kernel's sparse top-k (`fp8_sparse_mla.c`: the
    /// table's last extent, a multiple of 4), and the kernel reads each row's first
    /// `lengths[i]` entries, so the valid ones are packed to the front.
    ///
    /// # Safety
    /// As [`Self::attend`]; `indices` and `lengths` stay alive and unchanged until the stream
    /// has run the launch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn attend_indices<'s, D: ArenaDevice>(
        &'s mut self,
        stream: &Stream,
        plan: &PackedBatch<'_, D>,
        main: &View<'_>,
        indices: &DeviceBuf,
        lengths: &DeviceBuf,
        width: usize,
        sink_row: u16,
    ) -> Result<Output<'s>> {
        self.check(stream)?;
        if main.format() != self.format || self.format != MainCacheFormat::Fp8E4m3 {
            return Err(error("Hy4f attention needs the FP8 adapter, the one that passes the sinks"));
        }
        let identity = std::ptr::from_ref(plan) as usize;
        let rows = &plan.rows()[plan.rank_rows()[self.rank as usize].clone()];
        if main.batch_identity() != identity || main.rows() != rows.len() {
            return Err(error("the main view differs from the draft plan's rows"));
        }
        index_width_ok(width)?;
        if indices.bytes() < rows.len() * width * 4 || lengths.bytes() < rows.len() * 4 {
            return Err(error("draft index rows or lengths are shorter than the plan"));
        }
        let maximum = rows
            .iter()
            .map(|row| row.causal_len)
            .max()
            .ok_or_else(|| error("a draft pass has no attention rows"))?;
        let maximum = if self.batch_invariant {
            batch_invariant_context_bound(maximum, main.cache_tokens())
        } else {
            decode_context(plan.mode(), maximum)
        };
        let heads = if usize::from(sink_row) >= crate::attention_sinks::LAYERS
            || crate::hy4f_contract::is_dsa_layer(usize::from(sink_row))
        {
            crate::hy4f_contract::DSA_HEADS as usize
        } else {
            crate::hy4f_contract::SWA_HEADS as usize
        };
        let sinks = self.sink_row(sink_row)?;
        let (cache, query) = unsafe { main.buffers(stream)? };
        let output = raw(&self.output);
        unsafe {
            self.launch(
                stream,
                query,
                cache,
                indices,
                lengths,
                rows.len(),
                heads,
                main.cache_tokens(),
                maximum,
                sinks,
                output,
                width,
            )?;
        }
        Ok(Output { owner: self, rows: rows.len() })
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
    fn draft_index_widths_are_the_dsa_width_or_wider_multiples_of_four() {
        for width in [512, 2048, 2052, 2112, 2176, 4096] {
            index_width_ok(width).unwrap();
        }
        for width in [0, 508, 2050, 2178, 4100] {
            assert!(index_width_ok(width).is_err(), "{width}");
        }
    }
    #[test]
    fn off_the_launch_argument_is_the_baseline_device_count() {
        for sm in [1i64, 132, 148] {
            for rows in [0usize, 1, 2, 64, 147, 148, 149, 1024, 4096] {
                assert_eq!(launch_sm_count(sm, rows, false), sm, "sm {sm} rows {rows}");
            }
        }
    }
    #[test]
    fn on_every_sub_launch_of_a_split_batch_passes_its_own_rows() {
        let sm = 148usize;
        for rows in [1usize, 2, 7, 64, 147, 148, 149, 296, 1000, 1024, 4096] {
            let parts = launch_parts(rows, split_rows(sm));
            assert_eq!(parts.iter().map(|p| p.1).sum::<usize>(), rows);
            for (_, count) in parts {
                assert!(count <= sm);
                // At most one row per SM: the argument is the launch's own row count, so
                // sm_count / base_ctas <= 1 and FlashInfer keeps each sequence on one CTA.
                assert_eq!(launch_sm_count(sm as i64, count, true), count as i64, "rows {rows}");
            }
        }
    }
    #[test]
    fn on_more_rows_than_sms_keep_the_device_count_and_one_row_passes_one() {
        // A statically scheduled SDK takes every row in one launch: the split is already 1.
        for rows in [148usize, 149, 1024, 4096] {
            assert_eq!(launch_sm_count(148, rows, true), 148);
        }
        // Batch 1 (the eager single-row decode): one CTA per sequence; FlashInfer's batch-1
        // min-latency mode may still split V, the known deviation above.
        assert_eq!(launch_sm_count(148, 1, true), 1);
        // No row is no launch; the argument never drops below one.
        assert_eq!(launch_sm_count(148, 0, true), 1);
    }
    #[test]
    fn off_every_launch_has_at_most_one_row_per_sm_so_the_patch_never_applies() {
        // The patched launcher takes the static scheduler only when a launch's single-CTA tiles
        // outnumber the SM count it is handed: off, no part does, batch-invariant or not.
        let sm = 148usize;
        for rows in [1usize, 2, 74, 147, 148, 149, 150, 296, 297, 1000, 2240, 4096] {
            let parts = launch_parts(rows, launch_limit(false, MAX_ROWS, sm));
            assert_eq!(parts.iter().map(|p| p.1).sum::<usize>(), rows);
            for (_, count) in parts {
                for invariant in [false, true] {
                    assert!(count as i64 <= launch_sm_count(sm as i64, count, invariant), "rows {rows}");
                }
            }
        }
        // On: one launch of every row, whose oversubscription the patch schedules statically.
        for rows in [1usize, 148, 149, 2240, 4096] {
            assert_eq!(launch_parts(rows, launch_limit(true, MAX_ROWS, sm)), vec![(0, rows)]);
        }
    }
    #[test]
    fn only_a_record_naming_the_static_patch_admits_the_single_launch() {
        let row = |patches: Value| serde_json::json!({"bytes": 1, "sha256": "aa", "fnv1a64": 1, "patches": patches});
        assert!(static_patched(&row(serde_json::json!([STATIC_PATCH]))));
        assert!(static_patched(&row(serde_json::json!(["other", STATIC_PATCH]))));
        for patches in [serde_json::json!(null), serde_json::json!([]), serde_json::json!(["other"]),
                        serde_json::json!(STATIC_PATCH), serde_json::json!([{"name": STATIC_PATCH}])] {
            assert!(!static_patched(&row(patches.clone())), "{patches}");
        }
        // A shipped module's row (no record) names no patch.
        assert!(!static_patched(&serde_json::json!({"bytes": 1, "sha256": "aa"})));
    }
    #[test]
    fn a_built_module_row_carries_its_records_patches() {
        let dir = std::env::temp_dir().join(format!("hy4f-fmha-record-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let digest = "c".repeat(64);
        let row = serde_json::json!({"built": "host", "device_digest": digest});
        let mut record = serde_json::json!({"module": "libfmha.so", "device_digest": digest, "bytes": 3,
                                            "sha256": "dd", "fnv1a64": 7});
        std::fs::write(dir.join("libfmha.so.json"), record.to_string()).unwrap();
        assert!(!static_patched(&module_row(&dir, "libfmha.so", &row).unwrap()), "the default record");
        record["patches"] = serde_json::json!([STATIC_PATCH]);
        std::fs::write(dir.join("libfmha.so.json"), record.to_string()).unwrap();
        let got = module_row(&dir, "libfmha.so", &row).unwrap();
        assert!(static_patched(&got));
        assert_eq!((got["bytes"].as_u64(), got["fnv1a64"].as_u64()), (Some(3), Some(7)));
        std::fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    fn an_installed_sdk_takes_the_cubins_it_lacks_from_the_wheel() {
        let kernels = std::env::temp_dir().join(format!("hy4f-sdk-cubins-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&kernels);
        let sdk = kernels.join("hy4f/sdk");
        let wheel = kernels.join("hy4f/flashinfer-cubin/flashinfer_cubin/cubins");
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
    /// The derived SDK directory is the one pinned. Runs when
    /// HY4F_SDK_DIR names it.
    #[test]
    fn the_pinned_identity_is_the_derived_hy4_sdks() {
        let Some(dir) = std::env::var_os("HY4F_SDK_DIR") else {
            eprintln!("HY4F_SDK_DIR unset: the derived-SDK check is skipped");
            return;
        };
        let cfg: Value = serde_json::from_slice(&std::fs::read(Path::new(&dir).join("manifest.json")).unwrap()).unwrap();
        assert!(is_hy4_sdk(sdk_identity(&cfg).as_deref()), "{:?}", sdk_identity(&cfg));
        assert_eq!(cfg["attention_sinks"], serde_json::json!(true));
        assert_eq!(cfg["static_sparse_scheduler"], serde_json::json!(false));
        assert_eq!(cfg["cubins"].as_array().unwrap().len(), 47);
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
                    cubin cubins/1.cubin k1 4 cc\ncubin cubins/2.cubin k2 5 dd\nstatic_sparse_scheduler true\n\
                    attention_sinks false\n";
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
        // An adapter that takes the sinks is another SDK (P3 S1).
        let mut v = cfg.clone();
        v["attention_sinks"] = serde_json::json!(true);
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
            "static_sparse_scheduler": false,
            "attention_sinks": true,
        });
        let text = format!(
            "module libadapter.so 2 bb\nmodule libfmha.so built {digest}\n\
             cubin cubins/1.cubin k1 4 cc\nstatic_sparse_scheduler false\nattention_sinks true\n"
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
        // Neither placeholder nor any other identity is a Hy4f SDK.
        assert!(!is_hy4_sdk(None));
        assert!(!is_hy4_sdk(sdk_identity(&cfg).as_deref()));
        assert!(is_hy4_sdk(Some(HY4F_SDK_IDENTITY)));

        let dir = std::env::temp_dir().join(format!("hy4f-sdk-built-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shipped = serde_json::json!({"bytes": 2, "sha256": "bb", "fnv1a64": 7});
        assert_eq!(module_row(&dir, "libadapter.so", &shipped).unwrap(), shipped);
        // No record yet: the build has not run.
        let err = module_row(&dir, "libfmha.so", &built).unwrap_err().to_string();
        assert!(err.contains("run the build"), "{err}");
        let record = |device: &str, bytes: u64, sha: &str| {
            serde_json::json!({"module": "libfmha.so", "bytes": bytes, "sha256": sha, "fnv1a64": 9,
                               "device_digest": device, "cxx": "13.2.0"})
        };
        // The same device code with other host code (another compiler's bytes) passes: the row
        // the module file is then checked against is the record's.
        for (bytes, sha) in [(3, "dd"), (5, "ee")] {
            std::fs::write(dir.join("libfmha.so.json"), record(&digest, bytes, sha).to_string()).unwrap();
            assert_eq!(
                module_row(&dir, "libfmha.so", &built).unwrap(),
                serde_json::json!({"bytes": bytes, "sha256": sha, "fnv1a64": 9})
            );
        }
        // A build whose device code is not the validated one is refused, naming both digests.
        std::fs::write(dir.join("libfmha.so.json"), record(&"b".repeat(64), 3, "dd").to_string()).unwrap();
        let err = module_row(&dir, "libfmha.so", &built).unwrap_err().to_string();
        assert!(err.contains("not the validated one") && err.contains(&"b".repeat(64)), "{err}");
        // A record of another module is refused the same way.
        let mut other = record(&digest, 3, "dd");
        other["module"] = serde_json::json!("libframe.so");
        std::fs::write(dir.join("libfmha.so.json"), other.to_string()).unwrap();
        assert!(module_row(&dir, "libfmha.so", &built).is_err());
        // The module file itself is then checked against the record (bytes, fnv1a64): a file
        // replaced after the build is refused.
        let module = dir.join("libfmha.so");
        std::fs::write(&module, b"abc").unwrap();
        let row = serde_json::json!({"bytes": 3, "fnv1a64": crate::forward_device::fnv1a64_bytes(b"abc")});
        assert!(checked_bytes(&module, &row).is_ok());
        std::fs::write(&module, b"abd").unwrap();
        assert!(checked_bytes(&module, &row).is_err());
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

    /// A stand-in library compiled with the host C compiler and opened with dlopen: one with all
    /// four exports passes, one without an export is refused with its name. Skipped (with a
    /// message) where no C compiler is installed.
    #[test]
    fn a_stand_in_library_without_one_export_is_refused_by_dlsym_with_its_name() {
        let compiler = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
        if std::process::Command::new(&compiler).arg("--version").output().is_err() {
            eprintln!("no C compiler ({compiler}): the dlsym stand-in check is skipped");
            return;
        }
        let dir = std::env::temp_dir().join(format!("hy4f-fmha-exports-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let names: Vec<String> = HOST_EXPORTS
            .iter()
            .map(|n| String::from_utf8_lossy(&n[..n.len() - 1]).into_owned())
            .collect();
        for (file, drop) in [("libfmha-all.so", None), ("libfmha-lacking.so", Some(2usize))] {
            let source = dir.join(format!("{file}.c"));
            let text: String = names
                .iter()
                .enumerate()
                .filter(|(i, _)| Some(*i) != drop)
                .map(|(_, n)| format!("void {n}(void) {{}}\n"))
                .collect();
            std::fs::write(&source, text).unwrap();
            let built = std::process::Command::new(&compiler)
                .args(["-shared", "-fPIC"])
                .arg(&source)
                .arg("-o")
                .arg(dir.join(file))
                .output()
                .unwrap();
            assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
            let raw = std::fs::read(dir.join(file)).unwrap();
            let module = Module::open(
                &dir,
                Identity { file, bytes: raw.len(), fnv1a64: crate::forward_device::fnv1a64_bytes(&raw) },
            )
            .unwrap();
            let checked = check_exports("libfmha.so", |name| module.symbol(name).map(|_| ()));
            match drop {
                None => assert!(checked.is_ok(), "{:?}", checked.err().map(|e| e.to_string())),
                Some(i) => {
                    let err = checked.unwrap_err().to_string();
                    assert!(err.contains(&format!("lacks the exported symbol {}", names[i])), "{err}");
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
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
        // The FP8 adapter's struct (native/capacity/fp8_sparse_mla.c, asserted there too): the
        // BF16 adapter's 88 bytes, then the sinks pointer (P3 S1).
        assert_eq!(std::mem::size_of::<Decode>(), 96);
        assert_eq!(std::mem::offset_of!(Decode, sinks), 88);
    }
    #[test]
    fn stub_refuses_before_loading_the_sdk_or_allocating() {
        if !hy4f_kernels::is_stub_build() {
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

#[cfg(test)]
mod sink_row_tests {
    #[test]
    fn the_sink_table_takes_the_trunk_alone_or_with_dfly_rows() {
        use crate::attention_sinks::{HEADS, LAYERS, ROWS_WITH_DFLY};
        assert_eq!((LAYERS, ROWS_WITH_DFLY, HEADS), (42, 47, 64));
        assert!(super::sink_rows_ok(42 * 64) && super::sink_rows_ok(47 * 64));
        for values in [0, 64, 41 * 64, 43 * 64, 46 * 64, 48 * 64, 42 * 64 + 1] {
            assert!(!super::sink_rows_ok(values), "{values}");
        }
    }
}
