//! Exact pinned SGLang cold-cache bytes with an actor-local eager GPU owner, and the per-step
//! RoPE table of a step with image rows.
//!
//! A step whose rows all have three equal rope components (every text step, every decode,
//! verify and draft step) reads the full table at each row's scalar position, with the bytes and
//! the calls of before mRoPE. A step with an image pad row (an extend chunk of a prompt with an
//! image) reads a table of its own instead: row `i` is the full table's row gathered per
//! frequency pair for step row `i` ([`crate::mrope::step_table`]), its positions are
//! `arange(rows)` and its `context` is `rows`. The gather reads the verified host copy of the
//! cache, the very bytes uploaded as the full table, so a text row of such a step reads the same
//! values from either table. One owner serves the DSA and the MLA runtime (one `Rc`), so a
//! step's table is gathered and uploaded once and both runtimes' consumers read it.
use crate::forward_device::sync_kernel_writes;
use crate::mtp_head::sha256_hex;
use crate::r4_qualified_library::Module;
use crate::serving_batch::{CollectiveMode, TokenRow, MAX_STEP_ROWS};
use crate::{Error, Result};
use hy4f_kernels::host::{current_device_index, h2d_async, DeviceBuf, Event, Stream};
use hy4f_kernels::CaptureGuard;
use serde_json::Value;
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::io::Read;
use std::marker::PhantomData;
use std::path::{Component, Path};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

pub const POSITIONS: u32 = 1_048_576;
pub const COLUMNS: usize = 64;
pub const CACHE_BYTES: usize = POSITIONS as usize * COLUMNS * 4;
const _: () = assert!(COLUMNS == crate::mrope::COLUMNS && POSITIONS == crate::hy4f_contract::MAX_POSITIONS);
// The cache file and the kernels hold little-endian F32; the host copy is read in place.
const _: () = assert!(cfg!(target_endian = "little"));
/// Rows of one step's own table: the packed step bound.
pub const STEP_ROWS: usize = MAX_STEP_ROWS;
/// Bytes of one step's table, F32 `[STEP_ROWS, 64]` (1 MiB): the device buffer and its pinned
/// stage have this size each.
pub const STEP_TABLE_BYTES: usize = STEP_ROWS * COLUMNS * 4;
/// Device bytes one owner allocates: the full table and the step table.
pub const DEVICE_BYTES: usize = CACHE_BYTES + STEP_TABLE_BYTES;
/// Pinned host bytes one owner keeps after `open`: the step table's stage (the cold upload's
/// `CACHE_BYTES` stage is released inside `open`, as before).
pub const PINNED_BYTES: usize = STEP_TABLE_BYTES;
/// Pageable host bytes one owner keeps: the verified cache, the source rows of every gather.
pub const HOST_BYTES: usize = CACHE_BYTES;
/// The Hy4f cache: SGLang's RotaryEmbedding (theta 1e7, rotary 64, 1M positions) materialised on
/// a B200 by an internal materialization script, which also writes the cache's manifest.
pub const CACHE_SHA256: &str = "1faa5ed9aa94b18b23a39fafed3489e844d1d1ff328a8daab6f576113825ad2f";
const CONFIG_SHA256: &str = crate::hy4f_contract::CONFIG_SHA;
/// sha256 of SGLang's `python/sglang/srt/layers/rotary_embedding/base.py` the cache was made with.
const SOURCE_SHA256: &str = "ac334b753201394b6a3277d99fe78e85ea17772c6e69034e6adac28fc63bf2a1";

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("serving-rope: {message}"))
}

/// One profile item: pushed as `"name expected X, got Y"` when it differs.
fn differ(bad: &mut Vec<String>, name: &str, want: &Value, got: &Value) {
    if want != got {
        bad.push(format!("{name} expected {want}, got {got}"));
    }
}

/// A theta item: the config writes it as an integer, the contract holds an f64.
fn differ_theta(bad: &mut Vec<String>, name: &str, got: &Value) {
    if got.as_f64() != Some(crate::hy4f_contract::ROPE_THETA) {
        bad.push(format!("{name} expected {}, got {got}", crate::hy4f_contract::ROPE_THETA));
    }
}

/// Generate `[POSITIONS, 64]` F32 `[cos32 | sin32]` table for `theta` in exact FP64 -> FP32.
pub fn generate_table_f32(theta: f64) -> Box<[f32]> {
    let mut inv_freq = [0.0_f64; COLUMNS / 2];
    for (i, slot) in inv_freq.iter_mut().enumerate() {
        *slot = 1.0 / theta.powf((2 * i) as f64 / COLUMNS as f64);
    }
    let mut out = vec![0.0_f32; POSITIONS as usize * COLUMNS].into_boxed_slice();
    for pos in 0..POSITIONS as usize {
        let p = pos as f64;
        let row = &mut out[pos * COLUMNS..(pos + 1) * COLUMNS];
        for i in 0..(COLUMNS / 2) {
            let angle = (p * inv_freq[i]) as f32;
            row[i] = angle.cos();
            row[COLUMNS / 2 + i] = angle.sin();
        }
    }
    out
}

/// The checkpoint's rope profile and the cache manifest, each differing item named with its
/// expected and its actual value. The config is the text model's (`text_config` when nested).
fn profile(config: &Value, manifest: &Value) -> Result<()> {
    let config = config.get("text_config").unwrap_or(config);
    let mut bad = Vec::new();
    differ(&mut bad, "max_position_embeddings", &Value::from(POSITIONS), &config["max_position_embeddings"]);
    differ(&mut bad, "qk_rope_head_dim", &Value::from(COLUMNS), &config["qk_rope_head_dim"]);
    let rp = &config["rope_parameters"];
    let dsa_rp = rp.get("deepseek_sparse_attention").unwrap_or(rp);
    differ_theta(&mut bad, "rope_parameters.deepseek_sparse_attention.rope_theta", &dsa_rp["rope_theta"]);
    differ(&mut bad, "rope_parameters.deepseek_sparse_attention.rope_type", &Value::from("default"), &dsa_rp["rope_type"]);
    if let Some(swa_rp) = rp.get("sliding_attention") {
        if swa_rp["rope_theta"].as_f64() != Some(crate::hy4f_contract::SWA_ROPE_THETA) {
            bad.push(format!(
                "rope_parameters.sliding_attention.rope_theta expected {}, got {}",
                crate::hy4f_contract::SWA_ROPE_THETA,
                swa_rp["rope_theta"]
            ));
        }
    }
    differ(&mut bad, "rope_scaling", &Value::Null, &config["rope_scaling"]);
    if !bad.is_empty() {
        return Err(error(format!(
            "checkpoint differs from the qualified full-cache profile: {}",
            bad.join("; ")
        )));
    }
    differ(&mut bad, "name", &Value::from("rope-cache.bin"), &manifest["name"]);
    differ(&mut bad, "bytes", &Value::from(CACHE_BYTES as u64), &manifest["bytes"]);
    differ(&mut bad, "config_sha256", &Value::from(CONFIG_SHA256), &manifest["config_sha256"]);
    differ_theta(&mut bad, "rope_theta", &manifest["rope_theta"]);
    if !bad.is_empty() {
        return Err(error(format!(
            "cache manifest differs from the qualified producer: {}",
            bad.join("; ")
        )));
    }
    Ok(())
}

/// The cache file, opened after its identity checks: a regular file (not a symlink) of exactly
/// `bytes` bytes.
fn open_verified(path: &Path, bytes: usize) -> Result<std::fs::File> {
    let metadata = std::fs::symlink_metadata(path).map_err(error)?;
    if !metadata.file_type().is_file() || metadata.len() != bytes as u64 {
        return Err(error(
            "cache must be a regular file with its exact qualified extent",
        ));
    }
    let file = std::fs::File::open(path).map_err(error)?;
    if file.metadata().map_err(error)?.len() != bytes as u64 {
        return Err(error("opened cache extent changed"));
    }
    Ok(file)
}

/// Exactly `out.len()` bytes and nothing after them, whose SHA-256 is `expected`.
fn read_exact_verified(mut reader: impl Read, out: &mut [u8], expected: &str) -> Result<()> {
    let refused = || error("actual cache bytes differ from the qualified SHA-256");
    reader.read_exact(out).map_err(|_| refused())?;
    let mut probe = [0_u8; 1];
    if reader.read(&mut probe).map_err(error)? != 0 || sha256_hex(out) != expected {
        return Err(refused());
    }
    Ok(())
}

#[cfg(test)]
fn read_verified(path: &Path, bytes: usize, expected: &str) -> Result<Vec<u8>> {
    let file = open_verified(path, bytes)?;
    let mut raw = vec![0_u8; bytes];
    read_exact_verified(file, &mut raw, expected)?;
    Ok(raw)
}

/// The bytes of F32 words, in memory order (little-endian, as the file and the device hold them).
fn as_bytes(words: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and u8 has alignment 1; the view borrows `words`.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}

fn as_bytes_mut(words: &mut [f32]) -> &mut [u8] {
    // SAFETY: as `as_bytes`; every byte pattern is a valid f32.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}

/// The verified cache as `words` F32 values, read in place into the allocation the owner keeps,
/// so its bytes are the file's bytes: the same bytes the cold upload copies to the device.
///
/// Why a host copy, and not rows regenerated on the host: the cache is SGLang's table
/// computed on a B200, whose `cos`/`sin` differ from the CPU's in the last bits of 13,469,506 of
/// its 67,108,864 words (the P2 rope job, `reports/hy4f-p2/ref-kernels-b200/rope/result.json:16`),
/// so a regenerated row would not be the uploaded row. Nor rows read back from the device:
/// that needs a device-to-host wait inside every image step.
fn read_rows_verified(reader: impl Read, words: usize, expected: &str) -> Result<Box<[f32]>> {
    let mut rows = vec![0.0_f32; words].into_boxed_slice();
    read_exact_verified(reader, as_bytes_mut(&mut rows), expected)?;
    Ok(rows)
}

/// Row `position` (`[cos32 | sin32]`) of a `[_, 64]` F32 table.
fn table_row(table: &[f32], position: u32) -> Option<&[f32]> {
    let start = (position as usize).checked_mul(COLUMNS)?;
    table.get(start..start.checked_add(COLUMNS)?)
}

/// The table a step's RoPE consumers read, and so the `context` (its rows) they are given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeSource {
    /// The full table, read at each row's scalar rope position.
    Full,
    /// The step's own table, row `i` for step row `i` (positions `arange(rows)`), as staged
    /// under `generation`.
    Step { rows: u32, generation: u64 },
}
impl RopeSource {
    /// The kernels' `model_context`: the rows of the table they read (1 ..= 1,048,576).
    pub fn context(self) -> u32 {
        match self {
            Self::Full => POSITIONS,
            Self::Step { rows, .. } => rows,
        }
    }
}

/// One step's RoPE inputs: the position array the runtime stages (little-endian `i64` per row,
/// into its own positions buffer) and the table its consumers read.
#[derive(Debug)]
pub struct StepRope {
    pub positions: Vec<u8>,
    pub source: RopeSource,
}

fn scalar(rope: [u32; 3]) -> bool {
    rope[0] == rope[1] && rope[0] == rope[2]
}

/// The positions of a step whose rows all have three equal components: each row's scalar
/// position ([`crate::mrope::step_positions`], the bytes staged before mRoPE), read from the full
/// table. `None` when a row's components differ (an image pad row), which needs the step's own
/// table ([`gather_step`]). Such a row is refused in a decode-mode step: graph steps are
/// decode-mode steps (their replays restage under `stage_only`), and every row of a decode,
/// verify or draft request is scalar (its position plus the request's delta), so a graph never
/// holds a per-step table.
pub fn scalar_positions(rows: &[TokenRow], mode: CollectiveMode) -> Result<Option<Vec<u8>>> {
    if rows.iter().all(|r| scalar(r.rope)) {
        return crate::mrope::step_positions(rows.iter().map(|r| r.rope)).map(Some);
    }
    if mode == CollectiveMode::Decode {
        return Err(error("a decode-mode step has a row with distinct t/h/w rope positions"));
    }
    if rows.len() > STEP_ROWS {
        return Err(error("step exceeds the per-step RoPE table rows"));
    }
    Ok(None)
}

/// `arange(rows)` as little-endian `i64`: the positions into a step's own table.
fn arange_positions(rows: usize) -> Vec<u8> {
    (0..rows as i64).flat_map(i64::to_le_bytes).collect()
}

/// The step's own table: positions `arange(rows)` and row `i` gathered for step row `i` from the
/// full table's rows `base` ([`crate::mrope::step_table`]); a row with equal components gets the
/// full table's row bit for bit.
pub fn gather_step<'t>(
    rows: &[TokenRow],
    base: impl Fn(u32) -> Option<&'t [f32]>,
) -> Result<(Vec<u8>, Vec<f32>)> {
    if rows.is_empty() || rows.len() > STEP_ROWS {
        return Err(error("a per-step RoPE table has 1 ..= 4096 rows"));
    }
    let ropes: Vec<[u32; 3]> = rows.iter().map(|r| r.rope).collect();
    crate::mrope::step_table(&ropes, base).map_err(error)
}

/// The step table's device buffer, its pinned stage and the fence of that stage, shared by the
/// runtimes through the owner's `Rc`.
struct StepTable {
    table: DeviceBuf,
    stage: DeviceBuf,
    /// Recorded after the upload that reads `stage`.
    staged: Event,
    staged_pending: Cell<bool>,
    /// The rope rows whose table `table` holds (in stream order) under `generation`; 0 = none.
    rows: RefCell<Vec<[u32; 3]>>,
    generation: Cell<u64>,
    poisoned: Cell<bool>,
}

pub struct FullCache {
    /// DSA & DFly2 RoPE table (`theta = 1e7`).
    table: DeviceBuf,
    /// SWA RoPE table (`theta = 1e4`).
    swa_table: DeviceBuf,
    /// Verified host copy for DSA & DFly2 (`[POSITIONS, 64]` F32).
    host: Box<[f32]>,
    /// Verified host copy for SWA (`[POSITIONS, 64]` F32).
    swa_host: Box<[f32]>,
    step: StepTable,
    swa_step: StepTable,
    _stream: Arc<Mutex<Stream>>,
    stream_pointer: usize,
    actor: ThreadId,
    device: i32,
    _not_send_or_sync: PhantomData<Rc<()>>,
}

impl FullCache {
    /// Load and fence the exact cache outside capture on the eventual consumer stream.
    ///
    /// # Safety
    /// Successful construction requires the actual owning Stream in the Arc;
    /// a from_raw alias is insufficient. The Stream value must not be replaced until
    /// this owner is dropped. Do not hold its mutex while calling open. All
    /// readers must use that stream and retain this
    /// owner until their final read is submitted. Captured readers are not yet
    /// qualified. A non-owning DeviceBuf view must not outlive this allocation.
    pub unsafe fn open(
        directory: &Path,
        checkpoint_config: &Path,
        stream: Arc<Mutex<Stream>>,
        rank: u8,
    ) -> Result<Self> {
        if hy4f_kernels::is_stub_build() {
            return Err(error("a CUDA build is required for the full cache owner"));
        }
        if rank >= 8 || current_device_index() != i32::from(rank) || CaptureGuard::active() {
            return Err(error(
                "cold owner requires its actual DP8 device outside capture",
            ));
        }
        let guard = stream.lock().map_err(error)?;
        if guard.as_raw().is_null() || guard.is_capturing().map_err(error)? {
            return Err(error("cold upload requires the actual eager stream"));
        }
        type StreamDevice = unsafe extern "C" fn(*mut c_void, *mut i32) -> i32;
        let stream_device = unsafe {
            std::mem::transmute::<*mut c_void, StreamDevice>(Module::process_symbol(
                b"cudaStreamGetDevice\0",
            )?)
        };
        let mut actual_device = -1;
        let status = unsafe { stream_device(guard.as_raw(), &mut actual_device) };
        if status != 0 || actual_device != i32::from(rank) {
            return Err(error(format!(
                "actual stream device differs from rank: device={actual_device} status={status}"
            )));
        }
        let pointer = guard.as_raw() as usize;
        if !directory.is_absolute()
            || directory
                .components()
                .any(|part| matches!(part, Component::ParentDir))
            || std::fs::symlink_metadata(directory)
                .map_err(error)?
                .file_type()
                .is_symlink()
        {
            return Err(error(
                "cache directory must be absolute and cannot be a symlink",
            ));
        }
        let config_raw = std::fs::read(checkpoint_config).map_err(error)?;
        let config_sha = sha256_hex(&config_raw);
        if config_sha != CONFIG_SHA256 {
            return Err(error(format!(
                "checkpoint config.json sha256 expected {CONFIG_SHA256}, got {config_sha}"
            )));
        }
        let config: Value = serde_json::from_slice(&config_raw).map_err(error)?;
        let manifest_path = directory.join("manifest.json");
        let (host, swa_host) = if manifest_path.is_file() {
            let manifest: Value =
                serde_json::from_slice(&std::fs::read(&manifest_path).map_err(error)?)
                    .map_err(error)?;
            profile(&config, &manifest)?;
            let expected_sha = manifest["sha256"].as_str().unwrap_or(CACHE_SHA256);
            let path = directory.join("rope-cache.bin");
            let dsa = read_rows_verified(open_verified(&path, CACHE_BYTES)?, CACHE_BYTES / 4, expected_sha)?;
            let swa_path = directory.join("rope-cache-swa.bin");
            let swa = if swa_path.is_file() {
                if let Some(swa_sha) = manifest["swa_sha256"].as_str() {
                    read_rows_verified(open_verified(&swa_path, CACHE_BYTES)?, CACHE_BYTES / 4, swa_sha)?
                } else {
                    generate_table_f32(crate::hy4f_contract::SWA_ROPE_THETA)
                }
            } else {
                generate_table_f32(crate::hy4f_contract::SWA_ROPE_THETA)
            };
            (dsa, swa)
        } else {
            (
                generate_table_f32(crate::hy4f_contract::ROPE_THETA),
                generate_table_f32(crate::hy4f_contract::SWA_ROPE_THETA),
            )
        };
        let mut table = DeviceBuf::alloc(CACHE_BYTES).map_err(error)?;
        let mut swa_table = DeviceBuf::alloc(CACHE_BYTES).map_err(error)?;
        let stage = DeviceBuf::alloc_pinned(CACHE_BYTES).map_err(error)?;
        let result = h2d_async(&mut table, 0, as_bytes(&host), &stage, 0, &guard);
        if sync_kernel_writes(&guard, "full RoPE cold upload (DSA 1e7)").is_err() {
            eprintln!("serving-rope: unknown cold completion; aborting with owners live");
            std::process::abort();
        }
        result.map_err(error)?;
        let swa_result = h2d_async(&mut swa_table, 0, as_bytes(&swa_host), &stage, 0, &guard);
        if sync_kernel_writes(&guard, "full RoPE cold upload (SWA 1e4)").is_err() {
            eprintln!("serving-rope: unknown cold completion; aborting with owners live");
            std::process::abort();
        }
        swa_result.map_err(error)?;
        drop(stage);
        let new_step = || -> Result<StepTable> {
            Ok(StepTable {
                table: DeviceBuf::alloc(STEP_TABLE_BYTES).map_err(error)?,
                stage: DeviceBuf::alloc_pinned(STEP_TABLE_BYTES).map_err(error)?,
                staged: Event::new_disable_timing().map_err(error)?,
                staged_pending: Cell::new(false),
                rows: RefCell::new(Vec::new()),
                generation: Cell::new(0),
                poisoned: Cell::new(false),
            })
        };
        let step = new_step()?;
        let swa_step = new_step()?;
        drop(guard);
        Ok(Self {
            table,
            swa_table,
            host,
            swa_host,
            step,
            swa_step,
            _stream: stream,
            stream_pointer: pointer,
            actor: thread::current().id(),
            device: current_device_index(),
            _not_send_or_sync: PhantomData,
        })
    }

    fn check_owner(&self, stream: &Stream) -> Result<()> {
        if self.actor != thread::current().id()
            || self.device != current_device_index()
            || self.stream_pointer != stream.as_raw() as usize
        {
            return Err(error(
                "actor, device or actual stream differs from the cold owner",
            ));
        }
        if CaptureGuard::refuses(stream).map_err(error)? {
            return Err(error("captured full-cache readers are not yet qualified"));
        }
        Ok(())
    }

    /// Borrow the full `[position, cos32 + sin32]` F32 table without recomputation.
    ///
    /// # Safety
    /// Consumers must obey `open`'s stream and backing-allocation lifetime
    /// contract. The table is immutable and cannot be used by a retained graph.
    pub unsafe fn device_table(&self, stream: &Stream) -> Result<&DeviceBuf> {
        self.check_owner(stream)?;
        Ok(&self.table)
    }

    pub fn positions(&self) -> u32 {
        POSITIONS
    }

    pub fn bytes(&self) -> usize {
        self.table.bytes()
    }

    /// Row `position` of the full table, from the verified host copy of its bytes.
    pub fn host_row(&self, position: u32) -> Option<&[f32]> {
        table_row(&self.host, position)
    }

    /// The RoPE inputs of one step's rows, for every RoPE consumer of the step.
    ///
    /// Rows that all have three equal components get their scalar positions into the full
    /// table: host work only, the bytes of before ([`scalar_positions`]). Otherwise the step's
    /// own table is gathered from the host copy and uploaded through this owner's pinned stage,
    /// once: a second call with the same rows (the other runtime's `begin` of the same step)
    /// finds the table staged and returns the same source. The stage is rewritten only after
    /// the upload that last read it has run (its event), as the runtimes' own stages.
    ///
    /// # Safety
    /// As [`Self::device_table`]; additionally every consumer of the returned source must be
    /// submitted on `stream` before another step's rows are staged here
    /// ([`Self::kernel_table`] refuses a replaced table).
    pub unsafe fn stage_step(&self, stream: &Stream, rows: &[TokenRow], mode: CollectiveMode) -> Result<StepRope> {
        if let Some(positions) = scalar_positions(rows, mode)? {
            return Ok(StepRope { positions, source: RopeSource::Full });
        }
        self.check_owner(stream)?;
        if CaptureGuard::active() || CaptureGuard::registered() {
            return Err(error("a per-step RoPE table is staged only in an eager step"));
        }
        let step = &self.step;
        if step.poisoned.get() {
            return Err(error("an earlier per-step RoPE upload failed"));
        }
        let count = rows.len() as u32;
        let generation = step.generation.get();
        if generation != 0 && step.rows.borrow().iter().eq(rows.iter().map(|r| &r.rope)) {
            let source = RopeSource::Step { rows: count, generation };
            return Ok(StepRope { positions: arange_positions(rows.len()), source });
        }
        let (positions, table) = gather_step(rows, |p| self.host_row(p))?;
        let (_, swa_table_rows) = gather_step(rows, |p| table_row(&self.swa_host, p))?;
        let generation = generation
            .checked_add(1)
            .ok_or_else(|| error("per-step RoPE generation exhausted"))?;
        let upload_step = |st: &StepTable, data: &[f32]| -> Result<()> {
            if st.staged_pending.get() {
                if st.staged.sync().is_err() {
                    eprintln!("serving-rope: unknown staged step-table upload completion; aborting with owners live");
                    std::process::abort();
                }
                st.staged_pending.set(false);
            }
            let mut target = DeviceBuf::from_dev_ptr(st.table.ptr().cast_mut(), st.table.bytes());
            st.rows.borrow_mut().clear();
            let result = h2d_async(&mut target, 0, as_bytes(data), &st.stage, 0, stream)
                .and_then(|()| st.staged.record(stream));
            if let Err(e) = result {
                st.poisoned.set(true);
                if sync_kernel_writes(stream, "per-step RoPE upload").is_err() {
                    eprintln!("serving-rope: unknown step-table upload completion; aborting with owners live");
                    std::process::abort();
                }
                return Err(error(e));
            }
            st.staged_pending.set(true);
            st.generation.set(generation);
            st.rows.borrow_mut().extend(rows.iter().map(|r| r.rope));
            Ok(())
        };
        upload_step(step, &table)?;
        upload_step(&self.swa_step, &swa_table_rows)?;
        Ok(StepRope { positions, source: RopeSource::Step { rows: count, generation } })
    }

    /// Layer-aware RoPE table selector: DSA & DFly2 layers use `theta = 1e7`; SWA layers use `theta = 1e4`.
    ///
    /// # Safety
    /// As [`Self::kernel_table`].
    pub unsafe fn kernel_table_for_layer(&self, stream: &Stream, source: RopeSource, layer: u16) -> Result<(&DeviceBuf, u32)> {
        if crate::hy4f_contract::is_swa_layer(usize::from(layer)) {
            self.check_owner(stream)?;
            match source {
                RopeSource::Full => Ok((&self.swa_table, POSITIONS)),
                RopeSource::Step { rows, generation } => {
                    let st = &self.swa_step;
                    if st.poisoned.get()
                        || generation == 0
                        || st.generation.get() != generation
                        || rows == 0
                        || st.rows.borrow().len() != rows as usize
                    {
                        return Err(error("the step's SWA RoPE table was never staged or was replaced"));
                    }
                    Ok((&st.table, rows))
                }
            }
        } else {
            unsafe { self.kernel_table(stream, source) }
        }
    }

    /// The table a step's RoPE consumers read and their `context`: the full table and
    /// 1,048,576 rows ([`Self::device_table`]), or the step's own table and its rows, refused
    /// once another step's table replaced it.
    ///
    /// # Safety
    /// As [`Self::device_table`].
    pub unsafe fn kernel_table(&self, stream: &Stream, source: RopeSource) -> Result<(&DeviceBuf, u32)> {
        self.check_owner(stream)?;
        match source {
            RopeSource::Full => Ok((&self.table, POSITIONS)),
            RopeSource::Step { rows, generation } => {
                let step = &self.step;
                if step.poisoned.get()
                    || generation == 0
                    || step.generation.get() != generation
                    || rows == 0
                    || step.rows.borrow().len() != rows as usize
                {
                    return Err(error("the step's RoPE table was never staged or was replaced"));
                }
                Ok((&step.table, rows))
            }
        }
    }
}

impl Drop for FullCache {
    fn drop(&mut self) {
        // The actual stream owner remains retained; open's unsafe contract forbids
        // replacing it. Do not recursively lock a caller-held stream mutex here.
        let stream = Stream::from_raw(self.stream_pointer as *mut c_void);
        if self.check_owner(&stream).is_err()
            || sync_kernel_writes(&stream, "full RoPE final reader").is_err()
        {
            eprintln!("serving-rope: unknown final reader completion; aborting with owners live");
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> Value {
        serde_json::json!({"max_position_embeddings":1048576,"qk_rope_head_dim":64,
            "rope_parameters":{"mrope_interleaved":true,"mrope_section":[12,10,10],
                               "rope_theta":10000000,"rope_type":"default"}})
    }
    fn manifest() -> Value {
        serde_json::json!({"name":"rope-cache.bin","bytes":CACHE_BYTES,"sha256":CACHE_SHA256,
            "rope_theta":10000000,"rotary_source_sha256":SOURCE_SHA256,"config_sha256":CONFIG_SHA256})
    }
    #[test]
    fn metadata_accepts_only_the_actual_full_cache_profile() {
        profile(&config(), &manifest()).unwrap();
        // The text model's config nested under `text_config`, as in the checkpoint.
        profile(&serde_json::json!({"text_config": config()}), &manifest()).unwrap();
        // The manifest the P2 rope job produced (rope-materialize.py), copied unchanged into the test
        // fixtures, is accepted as it is.
        let produced: Value = serde_json::from_str(include_str!("../tests/fixtures/rope-cache-manifest.json"))
        .unwrap();
        profile(&config(), &produced).unwrap();
        for key in ["config_sha256", "name"] {
            let mut bad = manifest();
            bad[key] = Value::String("changed".into());
            assert!(profile(&config(), &bad).is_err());
        }
        let mut short = manifest();
        short["bytes"] = Value::from(CACHE_BYTES - 4);
        assert!(profile(&config(), &short).is_err());
    }
    #[test]
    fn metadata_refuses_short_context_other_theta_and_scaled_rope() {
        for context in [128, 32768, 1048575, 1048577] {
            let mut bad = config();
            bad["max_position_embeddings"] = Value::from(context);
            assert!(profile(&bad, &manifest()).is_err());
        }
        // The source line's theta (8e6) is refused by name.
        let mut bad = config();
        bad["rope_parameters"]["rope_theta"] = Value::from(8000000);
        let err = profile(&bad, &manifest()).unwrap_err().to_string();
        assert!(err.contains("rope_theta expected 10000000, got 8000000"), "{err}");
        let mut bad = manifest();
        bad["rope_theta"] = Value::from(8000000);
        let err = profile(&config(), &bad).unwrap_err().to_string();
        assert!(err.contains("rope_theta expected 10000000, got 8000000"), "{err}");
        let mut bad = config();
        bad["rope_scaling"] = serde_json::json!({"factor":2});
        assert!(profile(&bad, &manifest()).is_err());
    }
    #[test]
    fn actual_file_identity_refuses_corruption_short_data_and_symlinks() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory =
            std::env::temp_dir().join(format!("hy4f-full-rope-{}-{unique}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("fixture.bin");
        let bytes = b"exact cache identity fixture";
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(
            read_verified(&path, bytes.len(), &sha256_hex(bytes)).unwrap(),
            bytes.to_vec()
        );
        assert!(read_verified(&path, bytes.len() - 1, &sha256_hex(bytes)).is_err());
        assert!(read_verified(&path, bytes.len(), &sha256_hex(b"other data")).is_err());
        #[cfg(unix)]
        {
            let link = directory.join("link.bin");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            assert!(read_verified(&link, bytes.len(), &sha256_hex(bytes)).is_err());
        }
        assert_eq!(directory.parent(), Some(std::env::temp_dir().as_path()));
        std::fs::remove_dir_all(directory).unwrap();
    }

    mod step {
        //! The host side of the per-step table (pure functions; no device, no file).
        use super::super::*;
        use crate::dp_attn::ReqOwnership;
        use crate::kv::{KvConfig, KvDtype};
        use crate::mrope::{axis, ImageGrid, MropePositions, IMAGE_END, IMAGE_PAD, IMAGE_START, PAIRS};
        use crate::ownership::BlockSet;
        use crate::rank_arena::{ArenaDevice, RankArena, RankGeometry};
        use crate::serving_batch::{
            BatchLimits, PackedBatch, RequestPhase, RopeInput, SequenceInput, SparseSelection, RANKS,
        };

        #[derive(Debug)]
        struct HostDevice;
        impl ArenaDevice for HostDevice {
            fn attach_request_at(&mut self, _: u32, _: &[u32]) -> hy4f_kernels::Fp8Result<()> {
                Ok(())
            }
        }
        fn limits() -> BatchLimits {
            let raw = serde_json::json!({
                "num_hidden_layers":1,"num_nextn_predict_layers":1,
                "rope_parameters":{"rope_theta":10000000,"rope_type":"default"},
                "qk_rope_head_dim":64,"qk_nope_head_dim":192,"v_head_dim":256,
                "kv_lora_rank":512,"q_lora_rank":2048,"indexer_rope_interleave":true,
                "index_head_dim":128,"index_n_heads":32,"index_topk":2048,
                "indexer_types":["full"],"vocab_size":154880,"max_position_embeddings":1048576
            });
            let config = crate::config::Hy4fConfig::from_json(&serde_json::to_vec(&raw).unwrap()).unwrap();
            BatchLimits::from_config(&config, 16, 1024).unwrap()
        }
        fn arenas() -> [RankArena<HostDevice>; RANKS] {
            let cfg = KvConfig { layers: 1, full_layers: vec![0], block_tokens: 128, max_tokens: 1024, dtype: KvDtype::Bf16 };
            std::array::from_fn(|rank| {
                let geometry = RankGeometry::derive(rank as u8, 8, 64, cfg.blocks_per_request(), 128).unwrap();
                RankArena::new(rank as u8, geometry.local_geometry(&cfg).unwrap(), HostDevice).unwrap()
            })
        }
        fn attach(arena: &mut RankArena<HostDevice>, own: &mut ReqOwnership, req: u32, blocks: u32) -> BlockSet {
            own.admit(req, u64::from(req)).unwrap();
            arena.alloc(req, blocks, own).unwrap();
            let slot = arena.bridge().slot_of(req).unwrap();
            arena.pool().owned(slot).unwrap().clone()
        }
        fn input<'a>(
            req: u32,
            handle: &'a BlockSet,
            prefix: u32,
            ids: &'a [u32],
            phase: RequestPhase,
            rope: RopeInput<'a>,
        ) -> SequenceInput<'a> {
            SequenceInput {
                request_id: req,
                rank: 0,
                handle,
                prefix_len: prefix,
                token_ids: ids,
                phase,
                draft_offset: 0,
                rope,
            }
        }
        /// The bytes the runtimes staged before mRoPE: each row's sequence position as i64.
        fn legacy(rows: &[TokenRow]) -> Vec<u8> {
            rows.iter().flat_map(|r| i64::from(r.position).to_le_bytes()).collect()
        }
        fn arange(n: usize) -> Vec<u8> {
            (0..n as i64).flat_map(i64::to_le_bytes).collect()
        }
        /// A stand-in for the full table's first `rows` rows, regenerated with the host's
        /// algorithm in the cache's `[cos32 | sin32]` layout (the real cache is the B200's table;
        /// the gather only copies words, so any table shows it).
        fn regenerated(rows: u32) -> Vec<f32> {
            let positions: Vec<u32> = (0..rows).collect();
            let (cos, sin) = hy4f_kernels::hy4f::rope::RopeTable::model().unwrap().cos_sin(&positions).unwrap();
            (0..rows as usize)
                .flat_map(|p| {
                    let (c, s) = (&cos[p * 64..(p + 1) * 64], &sin[p * 64..(p + 1) * 64]);
                    (0..PAIRS).map(move |i| c[2 * i]).chain((0..PAIRS).map(move |i| s[2 * i]))
                })
                .collect()
        }
        /// A table whose every word is a distinct NaN payload: a gather that converted a value
        /// or took a word from another row or column would show.
        fn payloads(rows: u32) -> Vec<f32> {
            (0..rows * COLUMNS as u32).map(|v| f32::from_bits(0x7f80_0001 + v)).collect()
        }
        /// Row `i` of `table` is, word for word, column `j` of the base row of step row `i`'s
        /// component `axis(j % 32)`, and a row with equal components is its base row.
        fn assert_gathered(rows: &[TokenRow], table: &[f32], base: &[f32]) {
            assert_eq!(table.len(), rows.len() * COLUMNS);
            for (i, row) in rows.iter().enumerate() {
                for j in 0..COLUMNS {
                    let want = table_row(base, row.rope[axis(j % PAIRS)]).unwrap()[j];
                    assert_eq!(table[i * COLUMNS + j].to_bits(), want.to_bits(), "row {i} column {j}");
                }
                if scalar(row.rope) {
                    let full = table_row(base, row.rope[0]).unwrap();
                    assert!(table[i * COLUMNS..(i + 1) * COLUMNS].iter().zip(full).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
        /// `[3 text, start, 3 x 6 pads, end, 4 text]`: pads at sequence indices 4 ..= 21.
        fn image_prompt() -> (Vec<u32>, MropePositions) {
            let mut prompt = vec![7, 7, 7, IMAGE_START];
            prompt.extend(std::iter::repeat_n(IMAGE_PAD, 3 * 6));
            prompt.extend([IMAGE_END, 9, 9, 9, 9]);
            let mrope = MropePositions::prompt(&prompt, &[ImageGrid { rows: 3, cols: 6 }]).unwrap();
            (prompt, mrope)
        }

        /// Every step without an image pad row stages exactly the bytes of before (each row's
        /// sequence position, `mrope::step_positions`) into the full table at 1,048,576 rows,
        /// and never reads a host row: text extend chunks, a decode row, a decode-mode step, and
        /// an extend step of two text requests.
        #[test]
        fn text_steps_stage_the_scalar_bytes_of_before() {
            let mut arenas = arenas();
            let mut own = ReqOwnership::new(8).unwrap();
            let a = attach(&mut arenas[0], &mut own, 0, 2);
            let b = attach(&mut arenas[0], &mut own, 8, 2);
            let ids: Vec<u32> = (0..40).map(|i| 3 + i).collect();
            let text = RopeInput::Text;
            let cases: [&[SequenceInput]; 5] = [
                &[input(0, &a, 0, &ids, RequestPhase::Extend, text)],
                &[input(0, &a, 129, &ids[..7], RequestPhase::Extend, text)],
                &[input(0, &a, 100, &ids[..1], RequestPhase::Decode, text)],
                &[input(0, &a, 100, &ids[..1], RequestPhase::Decode, text), input(8, &b, 63, &ids[..2], RequestPhase::Verify, text)],
                &[input(0, &a, 200, &ids[..9], RequestPhase::Extend, text), input(8, &b, 31, &ids[..1], RequestPhase::Decode, text)],
            ];
            // `scalar_positions` takes no table: such a step reads no host row and uploads nothing.
            for inputs in cases {
                let plan = PackedBatch::build(&own, arenas.each_ref(), limits(), inputs).unwrap();
                let rows = &plan.rows()[plan.rank_rows()[0].clone()];
                let positions = scalar_positions(rows, plan.mode()).unwrap().expect("scalar step");
                assert_eq!(positions, legacy(rows));
                assert_eq!(positions, crate::mrope::step_positions(rows.iter().map(|r| r.rope)).unwrap());
                assert_eq!(positions.len(), rows.len() * 8);
            }
            // The source of such a step is the full table with the context of before.
            assert_eq!(RopeSource::Full.context(), POSITIONS);
            assert_eq!(RopeSource::Full.context(), 1_048_576);
            assert_eq!(scalar_positions(&[], CollectiveMode::Decode).unwrap(), Some(Vec::new()));
        }

        /// The prefill step of a prompt with an image, batched with another request's text
        /// extend rows: a table of its own whose every row is the gather of the full table's rows
        /// (word for word), read at `arange(rows)` with `context = rows`; the text rows read
        /// their full-table rows unchanged. A decode-mode step never takes this path.
        #[test]
        fn an_image_prefill_step_reads_its_gathered_table_at_arange() {
            let mut arenas = arenas();
            let mut own = ReqOwnership::new(8).unwrap();
            let image = attach(&mut arenas[0], &mut own, 0, 2);
            let other = attach(&mut arenas[0], &mut own, 8, 2);
            let (prompt, mrope) = image_prompt();
            let ids = [5, 6, 7];
            let inputs = [
                input(0, &image, 0, &prompt, RequestPhase::Extend, RopeInput::Mrope(&mrope)),
                input(8, &other, 40, &ids, RequestPhase::Extend, RopeInput::Text),
            ];
            let plan = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
            let rows = &plan.rows()[plan.rank_rows()[0].clone()];
            assert_eq!(rows.len(), prompt.len() + ids.len());
            assert!(rows.iter().any(|r| !scalar(r.rope)));
            assert_eq!(scalar_positions(rows, plan.mode()).unwrap(), None);
            for base in [regenerated(64), payloads(64)] {
                let (positions, table) = gather_step(rows, |p| table_row(&base, p)).unwrap();
                assert_eq!(positions, arange(rows.len()));
                assert_eq!(positions, arange_positions(rows.len()));
                assert_gathered(rows, &table, &base);
                // The last pad (row 2, newline column 5) is [4, 6, 9]: its h and w columns
                // come from rows 6 and 9, its t columns (pairs 0, 3, ..., 30, 31) from row 4.
                let pad = rows.iter().position(|r| r.rope == [4, 6, 9]).unwrap();
                let got = &table[pad * COLUMNS..(pad + 1) * COLUMNS];
                for (j, word) in got.iter().enumerate() {
                    let source = [4, 6, 9][axis(j % PAIRS)];
                    assert_eq!(word.to_bits(), table_row(&base, source).unwrap()[j].to_bits());
                }
                assert!(got.iter().zip(table_row(&base, 4).unwrap()).any(|(a, b)| a.to_bits() != b.to_bits()));
                // The other request's rows are its sequence positions' rows.
                for (i, row) in rows.iter().enumerate().filter(|(_, r)| r.request_id == 8) {
                    assert_eq!(row.rope, [row.position; 3]);
                    let full = table_row(&base, row.position).unwrap();
                    assert!(table[i * COLUMNS..(i + 1) * COLUMNS].iter().zip(full).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
                // The upload and the kernels' extent checks: rows * 256 bytes in the 1 MiB table.
                assert_eq!(as_bytes(&table).len(), rows.len() * COLUMNS * 4);
                assert!(as_bytes(&table).len() <= STEP_TABLE_BYTES);
            }
            let source = RopeSource::Step { rows: rows.len() as u32, generation: 1 };
            assert_eq!(source.context(), rows.len() as u32);
            // The same rows in a decode-mode step (graph steps are decode-mode) are refused.
            assert!(scalar_positions(rows, CollectiveMode::Decode).is_err());
        }

        /// Two chunks whose boundary cuts the image span: each chunk is a step of its own with
        /// positions `arange(chunk rows)` from 0, its rows the gather of its own rows, and the two
        /// tables together are the whole prompt's table. A chunk before the image is a text step.
        #[test]
        fn a_chunk_that_cuts_the_image_span_gathers_its_own_rows() {
            let mut arenas = arenas();
            let mut own = ReqOwnership::new(8).unwrap();
            let handle = attach(&mut arenas[0], &mut own, 0, 2);
            let (prompt, mrope) = image_prompt();
            let base = regenerated(64);
            type Gathered = Option<(Vec<u8>, Vec<f32>)>;
            let step = |prefix: u32, ids: &[u32]| -> (Vec<TokenRow>, Gathered) {
                let one = [input(0, &handle, prefix, ids, RequestPhase::Extend, RopeInput::Mrope(&mrope))];
                let plan = PackedBatch::build(&own, arenas.each_ref(), limits(), &one).unwrap();
                let rows = plan.rows().to_vec();
                let gathered = match scalar_positions(&rows, plan.mode()).unwrap() {
                    Some(positions) => {
                        assert_eq!(positions, crate::mrope::step_positions(rows.iter().map(|r| r.rope)).unwrap());
                        None
                    }
                    None => Some(gather_step(&rows, |p| table_row(&base, p)).unwrap()),
                };
                (rows, gathered)
            };
            let (whole_rows, whole) = step(0, &prompt);
            let (_, whole_table) = whole.unwrap();
            // The cut after six of the eighteen pads.
            let (first_rows, first) = step(0, &prompt[..10]);
            let (second_rows, second) = step(10, &prompt[10..]);
            let ((p1, t1), (p2, t2)) = (first.unwrap(), second.unwrap());
            assert_eq!((p1, p2), (arange(10), arange(prompt.len() - 10)));
            assert_gathered(&first_rows, &t1, &base);
            assert_gathered(&second_rows, &t2, &base);
            let joined: Vec<u32> = t1.iter().chain(&t2).map(|v| v.to_bits()).collect();
            assert_eq!(joined, whole_table.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            assert_eq!([first_rows, second_rows].concat(), whole_rows);
            // The text before the image start is a text step: the bytes of before.
            let (text_rows, text) = step(0, &prompt[..3]);
            assert!(text.is_none());
            assert_eq!(scalar_positions(&text_rows, CollectiveMode::Extend).unwrap().unwrap(), legacy(&text_rows));
            // A chunk of only pads of one merged row and the next: still the gather.
            let (pad_rows, pads) = step(4, &prompt[4..16]);
            assert_gathered(&pad_rows, &pads.unwrap().1, &base);
        }

        /// Decode and verify steps after the image: scalar rows at `position + delta`, staged as
        /// scalar bytes into the full table (not the sequence position's bytes).
        #[test]
        fn a_decode_step_after_the_image_stages_scalar_delta_bytes() {
            let mut arenas = arenas();
            let mut own = ReqOwnership::new(8).unwrap();
            let handle = attach(&mut arenas[0], &mut own, 0, 2);
            let (prompt, mrope) = image_prompt();
            let len = prompt.len() as u32;
            let delta = mrope.delta();
            assert_eq!(delta, 6 - 18);
            for (ids, phase) in [(&[11][..], RequestPhase::Decode), (&[11, 12][..], RequestPhase::Verify)] {
                let one = [input(0, &handle, len, ids, phase, RopeInput::Mrope(&mrope))];
                let plan = PackedBatch::build(&own, arenas.each_ref(), limits(), &one).unwrap();
                assert_eq!(plan.mode(), CollectiveMode::Decode);
                let rows = plan.rows();
                let positions = scalar_positions(rows, plan.mode()).unwrap().expect("scalar step");
                let want: Vec<u8> = (0..ids.len() as i64)
                    .flat_map(|k| (i64::from(len) + k + delta).to_le_bytes())
                    .collect();
                assert_eq!(positions, want);
                assert_ne!(positions, legacy(rows));
                assert_eq!(positions, crate::mrope::step_positions(rows.iter().map(|r| r.rope)).unwrap());
            }
        }

        /// A step of more rows than the table holds, a decode-mode step with an image pad row, an
        /// empty table and a row outside the table are refused before any upload; a full
        /// `STEP_ROWS` step fills exactly the 1 MiB table.
        #[test]
        fn step_tables_are_bounded_by_the_step_rows() {
            let row = |i: u32, rope: [u32; 3]| TokenRow {
                request_id: 0,
                rank: 0,
                slot: 0,
                epoch: 0,
                token_id: 0,
                position: i,
                rope,
                causal_len: i + 1,
                local_token_location: i,
                arena_token_location: i,
                selection: SparseSelection::AllSelected,
            };
            let base = payloads(8);
            let mut rows: Vec<TokenRow> = (0..STEP_ROWS as u32).map(|i| row(i, [i % 8; 3])).collect();
            rows[1].rope = [1, 2, 3];
            assert_eq!(scalar_positions(&rows, CollectiveMode::Extend).unwrap(), None);
            let (positions, table) = gather_step(&rows, |p| table_row(&base, p)).unwrap();
            assert_eq!((positions.len(), as_bytes(&table).len()), (STEP_ROWS * 8, STEP_TABLE_BYTES));
            assert_gathered(&rows, &table, &base);
            assert!(scalar_positions(&rows, CollectiveMode::Decode).is_err());
            rows.push(row(STEP_ROWS as u32, [0; 3]));
            assert!(scalar_positions(&rows, CollectiveMode::Extend).is_err());
            assert!(gather_step(&rows, |p| table_row(&base, p)).is_err());
            assert!(gather_step(&[], |p| table_row(&base, p)).is_err());
            assert!(gather_step(&[row(0, [0, 8, 0])], |p| table_row(&base, p)).is_err(), "row 8 is outside the table");
            assert_eq!((STEP_TABLE_BYTES, DEVICE_BYTES, PINNED_BYTES, HOST_BYTES), (1 << 20, (256 << 20) + (1 << 20), 1 << 20, 256 << 20));
        }

        /// The host rows are the cache file's bytes, the bytes the cold upload copies: read in
        /// place, word for word (NaN payloads, signed zero, subnormals and infinities included),
        /// with the file's extent and SHA-256 checked as before.
        #[test]
        fn host_rows_are_the_uploaded_bytes_bit_for_bit() {
            let mut words: Vec<u32> = regenerated(3).iter().map(|v| v.to_bits()).collect();
            words.extend([0x8000_0000, 0x0000_0001, 0x7f80_0000, 0xff80_0000, 0x7f80_0001, 0xffc0_1234]);
            words.extend((0..2 * COLUMNS as u32 - 6).map(|v| 0x7fc0_0000 | v));
            let rows = words.len() / COLUMNS;
            assert_eq!(rows, 5);
            let file: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let sha = sha256_hex(&file);
            let host = read_rows_verified(std::io::Cursor::new(&file), words.len(), &sha).unwrap();
            // The upload source is the file's bytes.
            assert_eq!(as_bytes(&host), &file[..]);
            for p in 0..rows as u32 {
                let got = table_row(&host, p).unwrap();
                for (j, word) in got.iter().enumerate() {
                    let at = (p as usize * COLUMNS + j) * 4;
                    assert_eq!(word.to_bits(), u32::from_le_bytes(file[at..at + 4].try_into().unwrap()));
                }
            }
            assert!(table_row(&host, rows as u32).is_none());
            assert!(table_row(&host, u32::MAX).is_none());
            // A gather from the host rows is a gather from the file's words.
            let decoded: Vec<f32> = words.iter().map(|&w| f32::from_bits(w)).collect();
            let ropes = [[0, 1, 2], [4, 4, 4], [3, 0, 4]];
            let (_, from_host) = crate::mrope::step_table(&ropes, |p| table_row(&host, p)).unwrap();
            let (_, from_file) = crate::mrope::step_table(&ropes, |p| table_row(&decoded, p)).unwrap();
            assert!(from_host.iter().zip(&from_file).all(|(a, b)| a.to_bits() == b.to_bits()));
            // Short, long and other bytes are refused.
            let reader = |bytes: &[u8]| read_rows_verified(std::io::Cursor::new(bytes.to_vec()), words.len(), &sha);
            assert!(reader(&file[..file.len() - 1]).is_err());
            assert!(reader(&[file.as_slice(), &[0_u8][..]].concat()).is_err());
            let mut other = file.clone();
            other[17] ^= 1;
            assert!(reader(&other).is_err());
        }
    }

    #[test]
    fn stub_refuses_before_file_or_device_allocation() {
        if !hy4f_kernels::is_stub_build() {
            return;
        }
        let stream = Arc::new(Mutex::new(Stream::from_raw(
            std::ptr::dangling_mut::<c_void>(),
        )));
        // No stream replacement or GPU reader can occur in this stub refusal.
        let result = unsafe {
            FullCache::open(
                Path::new("/missing/cache"),
                Path::new("/missing/config"),
                stream,
                0,
            )
        };
        assert!(result
            .err()
            .unwrap()
            .to_string()
            .contains("CUDA build is required"));
    }
}
