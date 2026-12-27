//! GLM-5.3-Flash device runtimes for 4-stream mHC-4096, 34-layer KDA linear attention,
//! and 12-layer Compressed Indexer (`kpool=4`) BF16/FP32 projections.
//!
//! Owned by `capacity_nn::Layers` on each DP rank's compute stream.
use super::retained_weights::Weights as RetainedWeights;
use crate::flash_contract::{
    FULL_LAYERS, HC_DIM, HC_EPS, HC_MIX_DIM, HC_SINKHORN_ITERS, HIDDEN, INDEX_HEAD_DIM,
    INDEX_HEADS, KDA_GATE_LOWER_BOUND, KDA_HEAD_DIM, KDA_HEADS, KDA_LAYERS, KDA_LOW_RANK_DIM,
    KDA_O_NORM_EPS, KDA_PROJ_DIM, LAYERS, RMS_NORM_EPS, TOTAL_DSA_LAYERS,
};
use crate::forward_device::{r5_native_head, sync_kernel_writes};
use crate::kda_state::{
    CONV_BYTES_PER_LAYER, CopyQueue, KdaLazyRepair, KdaStatePool, SSM_BYTES_PER_LAYER, TOTAL_BYTES_PER_SLOT,
    WaitingCopy,
};
use crate::{Error, Result};
use glm53f_kernels::glm53f::flash_ops;
use glm53f_kernels::host::{DeviceBuf, Event, Stream, d2d_async, d2h_async, h2d_async};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;
use std::time::SystemTime;

/// Fused Q+K+V+beta+f_a+g_a projection rows: `3 * 8192 + 64 + 128 + 128 = 24,896`
/// (precompiled in DeepGEMM BF16 AOT shapes; eliminates 68 GEMM launches/step).
pub(super) const KDA_QKVB_ROWS: usize = 3 * KDA_PROJ_DIM + KDA_HEADS; // 24640
pub(super) const KDA_QKVBFG_ROWS: usize = KDA_QKVB_ROWS + 2 * KDA_LOW_RANK_DIM; // 24896
/// Default KDA state slots per DP rank (64 slots ~ 8.8 GiB/GPU: 32 active reqs + MTP rollback headroom).
pub(super) const DEFAULT_KDA_SLOTS: usize = 64;

fn error(msg: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-flash: {msg}"))
}

fn alloc(bytes: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(bytes).map_err(error)
}

fn view_at(buf: &DeviceBuf, offset: usize, bytes: usize) -> DeviceBuf {
    assert!(offset + bytes <= buf.bytes());
    DeviceBuf::from_dev_ptr(buf.ptr_at(offset).cast_mut(), bytes)
}

#[inline]
fn i32_as_le_bytes(slice: &[i32]) -> &[u8] {
    #[cfg(target_endian = "little")]
    {
        unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
    }
    #[cfg(not(target_endian = "little"))]
    {
        compile_error!("capacity_flash zero-copy staging requires little-endian host")
    }
}

/// Convert a host BF16 byte slice to host F32 little-endian bytes (used once at cold startup
/// for tiny tensors: `conv1d.weight`, `o_norm.weight`, `index_kpool_compress_ape`).
fn bf16_bytes_to_f32_bytes(src: &[u8]) -> Vec<u8> {
    assert_eq!(src.len() % 2, 0);
    let mut out = Vec::with_capacity(src.len() * 2);
    for pair in src.chunks_exact(2) {
        let bits = u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

/// 4-stream mHC-4096 ping-pong stream buffers and mixing scratch for all 45 trunk layers.
pub(super) struct MhcRuntime {
    pub(super) streams_a: DeviceBuf,
    pub(super) streams_b: DeviceBuf,
    pub(super) dot_mix: DeviceBuf,
    pub(super) post_mix: DeviceBuf,
    pub(super) comb_mix: DeviceBuf,
    #[allow(dead_code)]
    pub(super) collapsed: DeviceBuf,
    pub(super) active_b: bool,
    pub(super) extend: bool,
    #[allow(dead_code)]
    pub(super) max_rows: usize,
}

impl MhcRuntime {
    pub(super) fn open(max_rows: usize) -> Result<Self> {
        Ok(Self {
            streams_a: alloc(max_rows * HC_DIM * 2)?,
            streams_b: alloc(max_rows * HC_DIM * 2)?,
            dot_mix: alloc(
                (max_rows * (HC_MIX_DIM + 1) * 8 * 4)
                    .max(128 * (HC_MIX_DIM + 1) * 32 * 4)
                    .max(16 * (HC_MIX_DIM + 1) * 64 * 4),
            )?,
            post_mix: alloc(max_rows * 4 * 4)?,
            comb_mix: alloc(max_rows * 16 * 4)?,
            collapsed: alloc(max_rows * HIDDEN * 2)?,
            active_b: false,
            extend: false,
            max_rows,
        })
    }

    pub(super) fn set_extend(&mut self, extend: bool) {
        self.extend = extend;
    }

    pub(super) fn current_streams(&self, rows: usize) -> DeviceBuf {
        let buf = if self.active_b { &self.streams_b } else { &self.streams_a };
        view_at(buf, 0, rows * HC_DIM * 2)
    }

    /// Expand `[rows, 4096]` BF16 token embeddings into 4 identical streams `[rows, 4, 4096]` BF16.
    pub(super) fn expand(&mut self, stream: &Stream, embed_bf16: &DeviceBuf, rows: usize) -> Result<()> {
        self.active_b = false;
        if rows == 0 {
            return Ok(());
        }
        let mut dst = view_at(&self.streams_a, 0, rows * HC_DIM * 2);
        flash_ops::hc_expand_4(stream, embed_bf16, &mut dst, rows, HIDDEN).map_err(error)
    }

    /// mHC pre-sublayer collapse: computes `dot_mix`, 20-iter Sinkhorn-Knopp, and collapsed `[rows, 4096]` BF16.
    #[allow(dead_code)]
    pub(super) fn pre(
        &mut self,
        stream: &Stream,
        head: &r5_native_head::Runtime,
        weights: &RetainedWeights,
        layer: u16,
        is_ffn: bool,
        rows: usize,
    ) -> Result<DeviceBuf> {
        let (fn_name, scale_name, base_name) = if is_ffn {
            ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base")
        } else {
            ("hc_attn_fn", "hc_attn_scale", "hc_attn_base")
        };
        let hc_fn = weights.view(layer, fn_name)?;
        let hc_scale = weights.view(layer, scale_name)?;
        let hc_base = weights.view(layer, base_name)?;
        let cur = self.current_streams(rows);
        let mut post = view_at(&self.post_mix, 0, rows * 4 * 4);
        let mut comb = view_at(&self.comb_mix, 0, rows * 16 * 4);
        let mut collapsed = view_at(&self.collapsed, 0, rows * HIDDEN * 2);
        if !self.extend && rows <= 128 {
            flash_ops::mhc_pre_fused_4096(
                stream,
                &hc_fn,
                &cur,
                &hc_scale,
                &hc_base,
                &mut post,
                &mut comb,
                &mut collapsed,
                rows,
                RMS_NORM_EPS,
                HC_EPS,
                HC_SINKHORN_ITERS,
            )
            .map_err(error)?;
            return Ok(collapsed);
        }
        head.bf16_gemm_nt(
            stream,
            hc_fn.ptr().cast(),
            cur.ptr().cast(),
            self.dot_mix.ptr().cast_mut().cast(),
            rows,
            HC_MIX_DIM,
            HC_DIM,
            true,
        )?;
        let dot = view_at(&self.dot_mix, 0, rows * HC_MIX_DIM * 4);
        flash_ops::mhc_pre_4096(
            stream,
            &dot,
            &cur,
            &hc_scale,
            &hc_base,
            &mut post,
            &mut comb,
            &mut collapsed,
            rows,
            HIDDEN,
            RMS_NORM_EPS,
            HC_EPS,
            HC_SINKHORN_ITERS,
        )
        .map_err(error)?;
        Ok(collapsed)
    }

    /// Fused mHC pre-sublayer collapse + RMSNorm.
    /// For `rows <= 128` without deterministic DeepGEMM (`batch_invariant=false`), fuses the
    /// `dot_mix` projection, 20-iter Sinkhorn-Knopp, collapse, and RMSNorm (avoiding cuBLAS
    /// small-M GEMM overhead). Otherwise uses `head.bf16_gemm_nt` + `mhc_pre_rmsnorm_4096`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pre_rmsnorm(
        &mut self,
        stream: &Stream,
        head: &r5_native_head::Runtime,
        weights: &RetainedWeights,
        layer: u16,
        is_ffn: bool,
        norm_w: &DeviceBuf,
        normed_out: &mut DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        let (fn_name, scale_name, base_name) = if is_ffn {
            ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base")
        } else {
            ("hc_attn_fn", "hc_attn_scale", "hc_attn_base")
        };
        let hc_fn = weights.view(layer, fn_name)?;
        let hc_scale = weights.view(layer, scale_name)?;
        let hc_base = weights.view(layer, base_name)?;
        let cur = self.current_streams(rows);
        let mut post = view_at(&self.post_mix, 0, rows * 4 * 4);
        let mut comb = view_at(&self.comb_mix, 0, rows * 16 * 4);
        if !head.is_deepgemm_enabled() {
            return flash_ops::mhc_pre_rmsnorm_fused_4096(
                stream,
                &hc_fn,
                &cur,
                &mut self.dot_mix,
                &hc_scale,
                &hc_base,
                norm_w,
                &mut post,
                &mut comb,
                normed_out,
                rows,
                RMS_NORM_EPS,
                HC_EPS,
                HC_SINKHORN_ITERS,
            )
            .map_err(error);
        }
        head.bf16_gemm_nt(
            stream,
            hc_fn.ptr().cast(),
            cur.ptr().cast(),
            self.dot_mix.ptr().cast_mut().cast(),
            rows,
            HC_MIX_DIM,
            HC_DIM,
            true,
        )?;
        let dot = view_at(&self.dot_mix, 0, rows * HC_MIX_DIM * 4);
        flash_ops::mhc_pre_rmsnorm_4096(
            stream,
            &dot,
            &cur,
            &hc_scale,
            &hc_base,
            norm_w,
            &mut post,
            &mut comb,
            normed_out,
            rows,
            RMS_NORM_EPS,
            HC_EPS,
            HC_SINKHORN_ITERS,
        )
        .map_err(error)
    }

    /// Fused mHC post-sublayer residual mix + NEXT sublayer mHC pre + RMSNorm.
    /// Eliminates 2 kernel launches and 2 full `[rows, 4, 4096]` HBM reads per sublayer
    /// transition (89 of 90 transitions/step) for `rows <= 128 && !head.is_deepgemm_enabled()`.
    /// Safe when `normed_out` aliases `block_out` (each CTA owns a disjoint token row).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn post_and_next_pre_rmsnorm(
        &mut self,
        stream: &Stream,
        head: &r5_native_head::Runtime,
        weights: &RetainedWeights,
        block_out: &DeviceBuf,
        next_layer: u16,
        next_is_ffn: bool,
        next_norm_w: &DeviceBuf,
        normed_out: &mut DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if !head.is_deepgemm_enabled() {
            let (fn_name, scale_name, base_name) = if next_is_ffn {
                ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base")
            } else {
                ("hc_attn_fn", "hc_attn_scale", "hc_attn_base")
            };
            let next_hc_fn = weights.view(next_layer, fn_name)?;
            let next_hc_scale = weights.view(next_layer, scale_name)?;
            let next_hc_base = weights.view(next_layer, base_name)?;
            let (in_buf, out_buf) = if self.active_b {
                (&self.streams_b, &self.streams_a)
            } else {
                (&self.streams_a, &self.streams_b)
            };
            let cur = view_at(in_buf, 0, rows * HC_DIM * 2);
            let mut next = view_at(out_buf, 0, rows * HC_DIM * 2);
            let cur_post = view_at(&self.post_mix, 0, rows * 4 * 4);
            let cur_comb = view_at(&self.comb_mix, 0, rows * 16 * 4);
            let mut next_post = view_at(&self.post_mix, 0, rows * 4 * 4);
            let mut next_comb = view_at(&self.comb_mix, 0, rows * 16 * 4);
            flash_ops::mhc_post_pre_rmsnorm_fused_4096(
                stream,
                block_out,
                &cur,
                &cur_post,
                &cur_comb,
                &mut next,
                &next_hc_fn,
                &mut self.dot_mix,
                &next_hc_scale,
                &next_hc_base,
                next_norm_w,
                &mut next_post,
                &mut next_comb,
                normed_out,
                rows,
                RMS_NORM_EPS,
                HC_EPS,
                HC_SINKHORN_ITERS,
            )
            .map_err(error)?;
            self.active_b = !self.active_b;
            return Ok(());
        }
        self.post(stream, block_out, rows)?;
        self.pre_rmsnorm(stream, head, weights, next_layer, next_is_ffn, next_norm_w, normed_out, rows)
    }

    /// mHC post-sublayer residual mix: `out_streams = comb.T @ in_streams + post * block_out`.
    pub(super) fn post(&mut self, stream: &Stream, block_out: &DeviceBuf, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (in_buf, out_buf) = if self.active_b {
            (&self.streams_b, &self.streams_a)
        } else {
            (&self.streams_a, &self.streams_b)
        };
        let cur = view_at(in_buf, 0, rows * HC_DIM * 2);
        let mut next = view_at(out_buf, 0, rows * HC_DIM * 2);
        let post = view_at(&self.post_mix, 0, rows * 4 * 4);
        let comb = view_at(&self.comb_mix, 0, rows * 16 * 4);
        flash_ops::mhc_post_4096(stream, block_out, &cur, &post, &comb, &mut next, rows, HIDDEN)
            .map_err(error)?;
        self.active_b = !self.active_b;
        Ok(())
    }

    /// Unweighted mean across all 4 streams (`0.25 * sum`) after Layer 44 FFN mHC post.
    pub(super) fn mean_to(&self, stream: &Stream, out_h: &mut DeviceBuf, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let cur = self.current_streams(rows);
        flash_ops::hc_mean_4(stream, &cur, out_h, rows, HIDDEN).map_err(error)
    }
}

/// Cold-packed weights for one KDA layer (out of 34).
struct KdaLayerPack {
    /// Fused BF16 `[24896, 4096]` = concat(q_proj, k_proj, v_proj, b_proj, f_a_proj, g_a_proj).
    in_proj_qkvbfg: DeviceBuf,
    /// F32 `[24576, 4]` = concat(q_conv1d, k_conv1d, v_conv1d) widened to F32.
    conv_w_f32: DeviceBuf,
    /// F32 `[128]` = o_norm.weight widened to F32.
    o_norm_w_f32: DeviceBuf,
}

/// Disk persistence budget and free-space floor for `<disk_dir>/kda/*.kda` files shared
/// across all eight DP ranks.
#[derive(Clone, Debug)]
pub(crate) struct KdaDiskPolicy {
    pub(crate) dir: PathBuf,
    pub(crate) max_bytes: u64,
    pub(crate) min_free_bytes: u64,
}

#[repr(C)]
struct StatVfsLinux {
    f_bsize: u64,
    f_frsize: u64,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_favail: u64,
    f_fsid: u64,
    f_flag: u64,
    f_namemax: u64,
    f_type: u32,
    __f_spare: [i32; 5],
}

unsafe extern "C" {
    fn statvfs(path: *const std::ffi::c_char, buf: *mut StatVfsLinux) -> i32;
    fn flock(fd: i32, operation: i32) -> i32;
}

const LOCK_EX: i32 = 2;
const LOCK_NB: i32 = 4;
const LOCK_UN: i32 = 8;

static DISK_WRITE_ERROR_LOGGED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Available filesystem bytes for unprivileged users on the mount containing `dir`.
pub(crate) fn available_disk_bytes(dir: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let cpath = CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut st = std::mem::MaybeUninit::<StatVfsLinux>::zeroed();
    let rc = unsafe { statvfs(cpath.as_ptr(), st.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    let st = unsafe { st.assume_init() };
    let unit = if st.f_frsize > 0 { st.f_frsize } else { st.f_bsize };
    Some(st.f_bavail.saturating_mul(unit))
}

struct DiskLockGuard(Option<std::fs::File>);

impl DiskLockGuard {
    fn acquire(dir: &Path) -> Self {
        use std::os::unix::io::AsRawFd;
        let lock_path = dir.join(".kda.lock");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(lock_path)
            .ok();
        if let Some(ref f) = file {
            let _ = unsafe { flock(f.as_raw_fd(), LOCK_EX) };
        }
        Self(file)
    }
}

impl Drop for DiskLockGuard {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        if let Some(ref f) = self.0 {
            let _ = unsafe { flock(f.as_raw_fd(), LOCK_UN) };
        }
    }
}

/// Update a `.kda` snapshot's modification time on disk hit so cross-process LRU eviction
/// keeps recently reused snapshots alive across all eight ranks.
pub(crate) fn touch_kda_file(path: &Path) {
    if let Ok(f) = std::fs::OpenOptions::new().write(true).open(path) {
        let _ = f.set_modified(SystemTime::now());
    }
}

fn scan_kda_files(dir: &Path) -> (Vec<(PathBuf, u64, SystemTime)>, u64) {
    let mut files = Vec::new();
    let mut total = 0u64;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (files, total);
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        if !s.ends_with(".kda") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let len = meta.len();
        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        total = total.saturating_add(len);
        files.push((entry.path(), len, mtime));
    }
    files.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
    (files, total)
}

/// Remove stale `.kda.tmp.*` temporary files left behind by crashed or SIGKILLed workers.
/// Acquires a non-blocking exclusive `flock` before unlinking so live writers on sibling ranks
/// are never disturbed.
fn sweep_stale_kda_tmp_files(dir: &Path) {
    use std::os::unix::io::AsRawFd;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        if !s.contains(".kda.tmp.") {
            continue;
        }
        let path = entry.path();
        let Ok(file) = std::fs::OpenOptions::new().read(true).write(true).open(&path) else {
            continue;
        };
        if unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) } == 0 {
            let _ = std::fs::remove_file(&path);
            let _ = unsafe { flock(file.as_raw_fd(), LOCK_UN) };
        }
    }
}

/// Trim existing `.kda` files under `policy.dir` (oldest mtime first) so total bytes stay
/// within `policy.max_bytes` and filesystem free space stays above `policy.min_free_bytes`,
/// and sweep any unlocked `.kda.tmp.*` leftovers from previously killed workers.
pub(crate) fn enforce_kda_disk_cap(policy: &KdaDiskPolicy) {
    let _guard = DiskLockGuard::acquire(&policy.dir);
    sweep_stale_kda_tmp_files(&policy.dir);
    let (files, mut total) = scan_kda_files(&policy.dir);
    let mut avail = available_disk_bytes(&policy.dir);
    for (path, len, _) in files {
        let over_cap = total > policy.max_bytes;
        let under_free = policy.min_free_bytes > 0 && avail.is_some_and(|a| a < policy.min_free_bytes);
        if !over_cap && !under_free {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
            if let Some(a) = avail.as_mut() {
                *a = a.saturating_add(len);
            }
        }
    }
}

/// Bytes the ranks have reserved for snapshots they are writing now, and how many of them are
/// not on the disk yet.
fn kda_bytes_in_flight(dir: &Path) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    entries
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(|s| s.contains(".kda.tmp.")))
        .filter_map(|e| e.metadata().ok())
        .fold((0, 0), |(reserved, unwritten), m| {
            (reserved + m.len(), unwritten + m.len().saturating_sub(m.blocks() * 512))
        })
}

/// Persist one KDA snapshot under `policy.dir` enforcing both `policy.max_bytes` (shared
/// across all ranks via `.kda.lock` + mtime LRU eviction) and `policy.min_free_bytes`.
/// The lock covers the accounting and the reservation of the file's size only, so the ranks
/// write their snapshots side by side.
/// Returns `true` when the file is present on disk after the call, `false` when skipped.
pub(crate) fn write_kda_disk_bounded(
    policy: &KdaDiskPolicy,
    prefix_len: usize,
    hash: &str,
    rank: u8,
    bytes: &[u8],
) -> bool {
    let needed = bytes.len() as u64;
    if needed == 0 || policy.max_bytes < needed {
        return false;
    }
    let guard = DiskLockGuard::acquire(&policy.dir);
    let final_path = policy.dir.join(format!("{prefix_len}_{hash}.kda"));
    if final_path.exists() {
        touch_kda_file(&final_path);
        return true;
    }
    let (files, mut total) = scan_kda_files(&policy.dir);
    let (reserved, unwritten) = kda_bytes_in_flight(&policy.dir);
    total = total.saturating_add(reserved);
    let mut avail = available_disk_bytes(&policy.dir).map(|a| a.saturating_sub(unwritten));
    let free_floor = policy.min_free_bytes.saturating_add(needed);
    for (path, len, _) in files {
        let over_cap = total.saturating_add(needed) > policy.max_bytes;
        let under_free = policy.min_free_bytes > 0 && avail.is_some_and(|a| a < free_floor);
        if !over_cap && !under_free {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
            if let Some(a) = avail.as_mut() {
                *a = a.saturating_add(len);
            }
        }
    }
    if total.saturating_add(needed) > policy.max_bytes {
        return false;
    }
    if policy.min_free_bytes > 0 && avail.is_some_and(|a| a < free_floor) {
        return false;
    }
    let tmp_path = policy.dir.join(format!("{prefix_len}_{hash}.kda.tmp.{rank}.{}", std::process::id()));
    let write_res: std::io::Result<()> = (|| {
        use std::io::Write;
        use std::os::unix::io::AsRawFd;
        let mut tmp_file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        // Hold an exclusive lock on the temporary file while writing so startup sweeps never
        // unlink an active writer's file while any SIGKILLed writer's lock drops automatically.
        let _ = unsafe { flock(tmp_file.as_raw_fd(), LOCK_EX | LOCK_NB) };
        tmp_file.set_len(needed)?;
        drop(guard);
        tmp_file.write_all(bytes)?;
        // The rename under the lock again: a rank that counts sees the file under one name.
        let _guard = DiskLockGuard::acquire(&policy.dir);
        std::fs::rename(&tmp_path, &final_path)?;
        Ok(())
    })();
    match write_res {
        Ok(()) => true,
        Err(err) => {
            let _ = std::fs::remove_file(&tmp_path);
            if !DISK_WRITE_ERROR_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "KDA_DISK_WRITE_FAILED rank={} path={} err={}",
                    rank,
                    final_path.display(),
                    err
                );
            }
            false
        }
    }
}

/// Completed asynchronous Host L2 KDA snapshot download. `bytes` is `None` when a fallible
/// host allocation could not be satisfied (the caller unmarks pending without crashing).
pub(crate) struct CompletedKdaDownload {
    pub(crate) prefix_len: usize,
    pub(crate) hash: String,
    pub(crate) bytes: Option<Arc<Vec<u8>>>,
}

struct CopyJob {
    stage_idx: usize,
    stage_ptr: usize,
    prefix_len: usize,
    hash: String,
    disk_policy: Option<KdaDiskPolicy>,
    rank: u8,
}

/// Which host copies of KDA snapshots a drain waits for.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CopyDrain<'a> {
    /// The ones already started; the waiting ones are given up.
    Started,
    /// Those, and the waiting copy of this prefix hash.
    Of(&'a str),
    /// Every copy, waiting ones included.
    All,
}

enum DiskWriteMsg {
    Write { policy: KdaDiskPolicy, prefix_len: usize, hash: String, rank: u8, bytes: QueuedBytes },
    Barrier(Sender<()>),
}

/// A queued snapshot's bytes. Past `DiskWriter::HELD` the queue only points at them: they are
/// written if the host tier still has them when their turn comes, so that a backlog takes no
/// memory beyond the host tier's.
enum QueuedBytes {
    Held(Arc<Vec<u8>>),
    IfKept(std::sync::Weak<Vec<u8>>),
}

/// The thread that writes snapshots to the disk tier. Nothing queued is dropped but for what the
/// host tier let go of first, or what is left when a drain at shutdown runs out of time.
struct DiskWriter {
    tx: Option<Sender<DiskWriteMsg>>,
    held: Arc<std::sync::atomic::AtomicUsize>,
    quit: Arc<std::sync::atomic::AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl DiskWriter {
    const HELD: usize = 4;

    fn open() -> Result<Self> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let (tx, rx) = mpsc::channel::<DiskWriteMsg>();
        let held = Arc::new(AtomicUsize::new(0));
        let quit = Arc::new(AtomicBool::new(false));
        let (held_here, quit_here) = (Arc::clone(&held), Arc::clone(&quit));
        let worker = std::thread::Builder::new()
            .name("glm53f-kda-disk-write".into())
            .spawn(move || {
                let mut unwritten = 0usize;
                let mut of_rank = 0;
                while let Ok(msg) = rx.recv() {
                    match msg {
                        DiskWriteMsg::Write { policy, prefix_len, hash, rank, bytes } => {
                            of_rank = rank;
                            let (bytes, was_held) = match bytes {
                                QueuedBytes::Held(bytes) => (Some(bytes), true),
                                QueuedBytes::IfKept(bytes) => (bytes.upgrade(), false),
                            };
                            match bytes {
                                Some(bytes) if !quit_here.load(Ordering::Relaxed) => {
                                    write_kda_disk_bounded(&policy, prefix_len, &hash, rank, &bytes);
                                }
                                _ => unwritten += 1,
                            }
                            if was_held {
                                held_here.fetch_sub(1, Ordering::Relaxed);
                            }
                        }
                        DiskWriteMsg::Barrier(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
                if unwritten > 0 {
                    eprintln!("KDA_DISK_UNWRITTEN rank={of_rank} snapshots={unwritten}");
                }
            })
            .map_err(error)?;
        Ok(Self { tx: Some(tx), held, quit, worker: Some(worker) })
    }

    /// Queue a snapshot. Called from one thread (the copy worker's), never blocks.
    fn write(&self, policy: KdaDiskPolicy, prefix_len: usize, hash: String, rank: u8, bytes: &Arc<Vec<u8>>) {
        use std::sync::atomic::Ordering;
        let bytes = if self.held.load(Ordering::Relaxed) < Self::HELD {
            self.held.fetch_add(1, Ordering::Relaxed);
            QueuedBytes::Held(Arc::clone(bytes))
        } else {
            QueuedBytes::IfKept(Arc::downgrade(bytes))
        };
        if let Some(tx) = &self.tx {
            let _ = tx.send(DiskWriteMsg::Write { policy, prefix_len, hash, rank, bytes });
        }
    }

    /// Wait until everything queued is written, at most `wait`; `false` when time ran out.
    fn drain(&self, wait: std::time::Duration) -> bool {
        let Some(tx) = &self.tx else { return true };
        let (ack_tx, ack_rx) = mpsc::channel();
        tx.send(DiskWriteMsg::Barrier(ack_tx)).is_err() || ack_rx.recv_timeout(wait).is_ok()
    }
}

impl Drop for DiskWriter {
    fn drop(&mut self) {
        self.quit.store(true, std::sync::atomic::Ordering::Relaxed);
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// What a flush and a stopping server wait for the disk at most. A stopping server has 30 s by
/// default for all it does.
const DISK_DRAIN_WAIT: std::time::Duration = std::time::Duration::from_secs(20);

struct CopyDone {
    stage_idx: usize,
    completed: CompletedKdaDownload,
}

enum D2hStageState {
    Free,
    DmaInFlight {
        gpu_slot: i32,
        prefix_len: usize,
        hash: String,
        disk_policy: Option<KdaDiskPolicy>,
        rank: u8,
    },
    HostCopyInFlight,
}

/// Asynchronous 2-slot pinned ring + background host copy thread + decoupled bounded disk
/// writer thread for KDA Host L2 / Disk L3 mirroring. Moves 147.6 MiB D2H DMA, host memcpy,
/// and bounded disk persistence completely off the main step thread so retiring requests never
/// stall cross-rank `StepSync`.
struct AsyncKdaDownloader {
    copy_stream: Stream,
    compute_ev: Event,
    dma_events: [Event; 2],
    state: [D2hStageState; 2],
    tx: Option<Sender<CopyJob>>,
    disk: Arc<DiskWriter>,
    recycle_tx: mpsc::SyncSender<Vec<u8>>,
    rx: Receiver<CopyDone>,
    worker: Option<JoinHandle<()>>,
    // Declared last so worker threads join before pinned buffers are freed.
    stages: [DeviceBuf; 2],
}

impl AsyncKdaDownloader {
    fn open() -> Result<Self> {
        let copy_stream = Stream::new_nonblocking().map_err(error)?;
        let compute_ev = Event::new_disable_timing().map_err(error)?;
        let ev0 = Event::new_disable_timing().map_err(error)?;
        let ev1 = Event::new_disable_timing().map_err(error)?;
        let stage0 = DeviceBuf::alloc_pinned(TOTAL_BYTES_PER_SLOT).map_err(error)?;
        let stage1 = DeviceBuf::alloc_pinned(TOTAL_BYTES_PER_SLOT).map_err(error)?;
        let s0_len = stage0
            .host_bytes()
            .ok_or_else(|| error("pinned KDA D2H stage 0 has no host mapping"))?
            .len();
        let s1_len = stage1
            .host_bytes()
            .ok_or_else(|| error("pinned KDA D2H stage 1 has no host mapping"))?
            .len();
        if s0_len < TOTAL_BYTES_PER_SLOT || s1_len < TOTAL_BYTES_PER_SLOT {
            return Err(error("pinned KDA D2H stage buffer is smaller than TOTAL_BYTES_PER_SLOT"));
        }
        let (tx, job_rx) = mpsc::channel::<CopyJob>();
        let disk = Arc::new(DiskWriter::open()?);
        let disk_here = Arc::clone(&disk);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<Vec<u8>>(2);
        let (done_tx, rx) = mpsc::channel::<CopyDone>();
        let worker = std::thread::Builder::new()
            .name("glm53f-kda-l2-copy".into())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    let mut buf: Vec<u8> = match recycle_rx.try_recv() {
                        Ok(mut reused) if reused.capacity() >= TOTAL_BYTES_PER_SLOT => {
                            reused.clear();
                            reused
                        }
                        _ => {
                            let mut fresh = Vec::new();
                            if fresh.try_reserve_exact(TOTAL_BYTES_PER_SLOT).is_err() {
                                eprintln!(
                                    "glm53f: skipping KDA host snapshot {} ({} B): host allocation failed",
                                    job.hash, TOTAL_BYTES_PER_SLOT
                                );
                                let _ = done_tx.send(CopyDone {
                                    stage_idx: job.stage_idx,
                                    completed: CompletedKdaDownload {
                                        prefix_len: job.prefix_len,
                                        hash: job.hash,
                                        bytes: None,
                                    },
                                });
                                continue;
                            }
                            fresh
                        }
                    };
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            job.stage_ptr as *const u8,
                            buf.as_mut_ptr(),
                            TOTAL_BYTES_PER_SLOT,
                        );
                        buf.set_len(TOTAL_BYTES_PER_SLOT);
                    }
                    let shared = Arc::new(buf);
                    if let Some(policy) = job.disk_policy {
                        disk_here.write(policy, job.prefix_len, job.hash.clone(), job.rank, &shared);
                    }
                    let _ = done_tx.send(CopyDone {
                        stage_idx: job.stage_idx,
                        completed: CompletedKdaDownload {
                            prefix_len: job.prefix_len,
                            hash: job.hash,
                            bytes: Some(shared),
                        },
                    });
                }
            })
            .map_err(error)?;
        Ok(Self {
            copy_stream,
            compute_ev,
            dma_events: [ev0, ev1],
            state: [D2hStageState::Free, D2hStageState::Free],
            tx: Some(tx),
            disk,
            recycle_tx,
            rx,
            worker: Some(worker),
            stages: [stage0, stage1],
        })
    }

    fn recycle_buffer(&self, buf: Vec<u8>) {
        if buf.capacity() >= TOTAL_BYTES_PER_SLOT {
            let _ = self.recycle_tx.try_send(buf);
        }
    }

    fn poll(&mut self, pool: &mut KdaStatePool, out: &mut Vec<CompletedKdaDownload>) -> Result<()> {
        while let Ok(done) = self.rx.try_recv() {
            self.state[done.stage_idx] = D2hStageState::Free;
            out.push(done.completed);
        }
        for idx in 0..2 {
            if matches!(self.state[idx], D2hStageState::DmaInFlight { .. }) {
                if self.dma_events[idx].query().map_err(error)? {
                    let prev = std::mem::replace(&mut self.state[idx], D2hStageState::HostCopyInFlight);
                    if let D2hStageState::DmaInFlight { gpu_slot, prefix_len, hash, disk_policy, rank } = prev {
                        pool.unpin_d2h_slot(gpu_slot);
                        if let Some(tx) = &self.tx {
                            let host_slice = self.stages[idx]
                                .host_bytes()
                                .ok_or_else(|| error("pinned KDA D2H stage missing host mapping"))?;
                            let _ = tx.send(CopyJob {
                                stage_idx: idx,
                                stage_ptr: host_slice.as_ptr() as usize,
                                prefix_len,
                                hash,
                                disk_policy,
                                rank,
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Non-blocking stage acquisition: returns `Ok(Some(idx))` if a pinned stage is immediately
    /// free, or `Ok(None)` when both stages are busy so the rank main loop never stalls on D2H
    /// or disk I/O during lockstep `StepSync`.
    fn try_acquire_free_slot(&mut self, pool: &mut KdaStatePool, out: &mut Vec<CompletedKdaDownload>) -> Result<Option<usize>> {
        self.poll(pool, out)?;
        for idx in 0..2 {
            if matches!(self.state[idx], D2hStageState::Free) {
                return Ok(Some(idx));
            }
        }
        Ok(None)
    }

    fn drain(&mut self, pool: &mut KdaStatePool, out: &mut Vec<CompletedKdaDownload>) -> Result<()> {
        for idx in 0..2 {
            if matches!(self.state[idx], D2hStageState::DmaInFlight { .. }) {
                self.dma_events[idx].sync().map_err(error)?;
            }
        }
        self.poll(pool, out)?;
        while self.state.iter().any(|s| !matches!(s, D2hStageState::Free)) {
            let done = self.rx.recv().map_err(|_| error("kda async downloader channel closed"))?;
            self.state[done.stage_idx] = D2hStageState::Free;
            out.push(done.completed);
        }
        Ok(())
    }

    fn drain_disk(&self) {
        self.disk.drain(DISK_DRAIN_WAIT);
    }
}

impl Drop for AsyncKdaDownloader {
    fn drop(&mut self) {
        for idx in 0..2 {
            if matches!(self.state[idx], D2hStageState::DmaInFlight { .. }) {
                let _ = self.dma_events[idx].sync();
            }
        }
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Device-side pointer table matching `struct KdaLayerPtrs` in `glm53f_kda.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct KdaLayerPtrsDevice {
    qkv_raw: u64,
    g_raw: u64,
    conv_w: u64,
    a_log: u64,
    dt_bias: u64,
    conv_state: u64,
    ssm_state: u64,
}

const MAX_LAZY_VERIFY_ROWS: usize = crate::serving_batch::MAX_DECODE_ROWS; // 128
const MAX_LAZY_REPAIRS: usize = 32;

/// Per-rank 34-layer KDA linear-attention runtime, packed weights, and recurrent state pools.
pub(super) struct KdaRuntime {
    layers: Vec<KdaLayerPack>,
    pub(super) pool: KdaStatePool,
    /// Flat per-layer conv state pool: `[KDA_LAYERS][total_slots, 3, 24576]` BF16.
    conv_pools: Vec<DeviceBuf>,
    /// Flat per-layer SSM state pool: `[KDA_LAYERS][total_slots, 64, 128, 128]` F32.
    ssm_pools: Vec<DeviceBuf>,
    // Per-layer fixed verify buffers for zero-copy lazy 1-write MTP rollback (`<= 128` rows).
    verify_qkvbfg: Vec<DeviceBuf>,
    verify_g_raw: Vec<DeviceBuf>,
    layer_ptrs_dev: DeviceBuf,
    rep_init_slots: DeviceBuf,
    rep_bos: DeviceBuf,
    rep_steps: DeviceBuf,
    rep_dst_slots: DeviceBuf,
    rep_snap_steps: DeviceBuf,
    rep_snap_slots: DeviceBuf,
    rep_stage: DeviceBuf,
    // Step scratch buffers.
    qkvbfg: DeviceBuf,
    f_a: DeviceBuf,
    g_a: DeviceBuf,
    g_raw: DeviceBuf,
    o_gate: DeviceBuf,
    kda_out: DeviceBuf,
    attn_out: DeviceBuf,
    // Step metadata on device + pinned stage.
    init_slots: DeviceBuf,
    out_slots: DeviceBuf,
    cu_seqlens: DeviceBuf,
    seq_chunk_start: DeviceBuf,
    seq_chunk_count: DeviceBuf,
    chunk_seq: DeviceBuf,
    chunk_start: DeviceBuf,
    chunk_len: DeviceBuf,
    meta_stage: DeviceBuf,
    // Lazily allocated pinned staging buffer (140.78 MiB) for KDA L2/L3 H2D uploads.
    kda_stage: Option<DeviceBuf>,
    // Lazily allocated async D2H downloader (2 pinned slots + copy stream + background thread).
    async_d2h: Option<AsyncKdaDownloader>,
    /// Snapshots of retired requests waiting for a free copy stage (disk policy and rank).
    waiting_copies: CopyQueue<(Option<KdaDiskPolicy>, u8)>,
    // Chunked WY / Split-V F32 scratch buffers (shared across all 34 KDA layers).
    wy_q: DeviceBuf,
    wy_k: DeviceBuf,
    wy_v: DeviceBuf,
    wy_g: DeviceBuf,
    wy_beta: DeviceBuf,
    wy_w: DeviceBuf,
    wy_u: DeviceBuf,
    wy_vnew: DeviceBuf,
    wy_o: DeviceBuf,
    has_short_seqs: bool,
    has_long_seqs: bool,
    max_short_len: usize,
    lazy_verify: bool,
    total_chunks: usize,
    force_serial: bool,
}

impl KdaRuntime {
    pub(super) fn open(
        stream: &Stream,
        weights: &RetainedWeights,
        max_rows: usize,
        total_slots: usize,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(KDA_LAYERS);
        let mut stage_conv = DeviceBuf::alloc_pinned(3 * KDA_PROJ_DIM * 4 * 4).map_err(error)?;
        let mut stage_norm = DeviceBuf::alloc_pinned(KDA_HEAD_DIM * 4).map_err(error)?;
        for layer in 0..LAYERS as u16 {
            if !crate::flash_contract::is_kda_layer(usize::from(layer)) {
                continue;
            }
            // Pack contiguous [q_proj; k_proj; v_proj; b_proj; f_a_proj; g_a_proj] -> [24896, 4096] BF16 on device.
            let in_proj_qkvbfg = alloc(KDA_QKVBFG_ROWS * HIDDEN * 2)?;
            let mut off = 0usize;
            for suffix in [
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.b_proj.weight",
                "self_attn.f_a_proj.weight",
                "self_attn.g_a_proj.weight",
            ] {
                let src = weights.view(layer, suffix)?;
                unsafe {
                    d2d_async(
                        stream,
                        in_proj_qkvbfg.ptr_at(off).cast_mut().cast(),
                        src.ptr().cast(),
                        src.bytes(),
                    )
                }
                .map_err(error)?;
                off += src.bytes();
            }
            if off != KDA_QKVBFG_ROWS * HIDDEN * 2 {
                return Err(error("KDA qkvbfg fused weight byte mismatch"));
            }
            // Promote [q_conv1d, k_conv1d, v_conv1d] BF16 -> F32 [24576, 4] and o_norm BF16 -> F32 [128].
            let mut conv_host_bf16 = vec![0u8; 3 * KDA_PROJ_DIM * 4 * 2];
            let chunk_bytes = KDA_PROJ_DIM * 4 * 2;
            for (idx, suffix) in [
                "self_attn.q_conv1d.weight",
                "self_attn.k_conv1d.weight",
                "self_attn.v_conv1d.weight",
            ]
            .iter()
            .enumerate()
            {
                let src = weights.view(layer, suffix)?;
                src.read(0, &mut conv_host_bf16[idx * chunk_bytes..(idx + 1) * chunk_bytes])
                    .map_err(error)?;
            }
            let conv_f32_bytes = bf16_bytes_to_f32_bytes(&conv_host_bf16);
            let mut conv_w_f32 = alloc(conv_f32_bytes.len())?;
            h2d_async(&mut conv_w_f32, 0, &conv_f32_bytes, &mut stage_conv, 0, stream)
                .map_err(error)?;

            let mut norm_host_bf16 = vec![0u8; KDA_HEAD_DIM * 2];
            weights
                .view(layer, "self_attn.o_norm.weight")?
                .read(0, &mut norm_host_bf16)
                .map_err(error)?;
            let norm_f32_bytes = bf16_bytes_to_f32_bytes(&norm_host_bf16);
            let mut o_norm_w_f32 = alloc(norm_f32_bytes.len())?;
            h2d_async(&mut o_norm_w_f32, 0, &norm_f32_bytes, &mut stage_norm, 0, stream)
                .map_err(error)?;
            sync_kernel_writes(stream, "flash cold weight promotion")?;

            layers.push(KdaLayerPack { in_proj_qkvbfg, conv_w_f32, o_norm_w_f32 });
        }
        if layers.len() != KDA_LAYERS {
            return Err(error("incomplete 34-layer KDA weight pack"));
        }

        let mut conv_pools = Vec::with_capacity(KDA_LAYERS);
        let mut ssm_pools = Vec::with_capacity(KDA_LAYERS);
        let zero_conv = vec![0u8; CONV_BYTES_PER_LAYER];
        let zero_ssm = vec![0u8; SSM_BYTES_PER_LAYER];
        for _ in 0..KDA_LAYERS {
            let mut c = alloc(total_slots * CONV_BYTES_PER_LAYER)?;
            let mut s = alloc(total_slots * SSM_BYTES_PER_LAYER)?;
            for slot in 0..total_slots {
                c.write(slot * CONV_BYTES_PER_LAYER, &zero_conv).map_err(error)?;
                s.write(slot * SSM_BYTES_PER_LAYER, &zero_ssm).map_err(error)?;
            }
            conv_pools.push(c);
            ssm_pools.push(s);
        }

        let mut verify_qkvbfg = Vec::with_capacity(KDA_LAYERS);
        let mut verify_g_raw = Vec::with_capacity(KDA_LAYERS);
        let mut layer_ptrs_host = Vec::with_capacity(KDA_LAYERS);
        let mut kda_slot = 0usize;
        for layer in 0..LAYERS as u16 {
            if !crate::flash_contract::is_kda_layer(usize::from(layer)) {
                continue;
            }
            let vq = alloc(MAX_LAZY_VERIFY_ROWS * KDA_QKVBFG_ROWS * 2)?;
            let vg = alloc(MAX_LAZY_VERIFY_ROWS * KDA_PROJ_DIM * 2)?;
            let a_log = weights.view(layer, "self_attn.A_log")?;
            let dt_bias = weights.view(layer, "self_attn.dt_bias")?;
            layer_ptrs_host.push(KdaLayerPtrsDevice {
                qkv_raw: vq.ptr() as u64,
                g_raw: vg.ptr() as u64,
                conv_w: layers[kda_slot].conv_w_f32.ptr() as u64,
                a_log: a_log.ptr() as u64,
                dt_bias: dt_bias.ptr() as u64,
                conv_state: conv_pools[kda_slot].ptr() as u64,
                ssm_state: ssm_pools[kda_slot].ptr() as u64,
            });
            verify_qkvbfg.push(vq);
            verify_g_raw.push(vg);
            kda_slot += 1;
        }
        let ptrs_bytes = unsafe {
            std::slice::from_raw_parts(
                layer_ptrs_host.as_ptr().cast::<u8>(),
                layer_ptrs_host.len() * std::mem::size_of::<KdaLayerPtrsDevice>(),
            )
        };
        let mut layer_ptrs_dev = alloc(ptrs_bytes.len())?;
        layer_ptrs_dev.write(0, ptrs_bytes).map_err(error)?;

        let meta_bytes = (max_rows + 1) * 4 * 8 + 512;
        let wy_vec_bytes = max_rows * KDA_PROJ_DIM * 4;
        let force_serial = std::env::var_os("GLM53F_KDA_SERIAL").is_some_and(|v| v == "1");
        Ok(Self {
            layers,
            pool: KdaStatePool::new(total_slots),
            conv_pools,
            ssm_pools,
            verify_qkvbfg,
            verify_g_raw,
            layer_ptrs_dev,
            rep_init_slots: alloc(MAX_LAZY_REPAIRS * 4)?,
            rep_bos: alloc(MAX_LAZY_REPAIRS * 4)?,
            rep_steps: alloc(MAX_LAZY_REPAIRS * 4)?,
            rep_dst_slots: alloc(MAX_LAZY_REPAIRS * 4)?,
            rep_snap_steps: alloc(MAX_LAZY_REPAIRS * 4)?,
            rep_snap_slots: alloc(MAX_LAZY_REPAIRS * 4)?,
            rep_stage: DeviceBuf::alloc_pinned(MAX_LAZY_REPAIRS * 6 * 4 + 256).map_err(error)?,
            qkvbfg: alloc(max_rows * KDA_QKVBFG_ROWS * 2)?,
            f_a: alloc(max_rows * KDA_LOW_RANK_DIM * 2)?,
            g_a: alloc(max_rows * KDA_LOW_RANK_DIM * 2)?,
            g_raw: alloc(max_rows * KDA_PROJ_DIM * 2)?,
            o_gate: alloc(max_rows * KDA_PROJ_DIM * 2)?,
            kda_out: alloc(max_rows * KDA_PROJ_DIM * 2)?,
            attn_out: alloc(max_rows * HIDDEN * 2)?,
            init_slots: alloc(max_rows * 4)?,
            out_slots: alloc(max_rows * 4)?,
            cu_seqlens: alloc((max_rows + 1) * 4)?,
            seq_chunk_start: alloc(max_rows * 4)?,
            seq_chunk_count: alloc(max_rows * 4)?,
            chunk_seq: alloc(max_rows * 4)?,
            chunk_start: alloc(max_rows * 4)?,
            chunk_len: alloc(max_rows * 4)?,
            meta_stage: DeviceBuf::alloc_pinned(meta_bytes.max(16384)).map_err(error)?,
            kda_stage: None,
            async_d2h: None,
            waiting_copies: CopyQueue::default(),
            wy_q: alloc(wy_vec_bytes)?,
            wy_k: alloc(wy_vec_bytes)?,
            wy_v: alloc(wy_vec_bytes)?,
            wy_g: alloc(wy_vec_bytes)?,
            wy_beta: alloc(max_rows * crate::flash_contract::KDA_HEADS * 4)?,
            wy_w: alloc(wy_vec_bytes)?,
            wy_u: alloc(wy_vec_bytes)?,
            wy_vnew: alloc(wy_vec_bytes)?,
            wy_o: alloc(wy_vec_bytes)?,
            has_short_seqs: false,
            has_long_seqs: false,
            max_short_len: 0,
            lazy_verify: false,
            total_chunks: 0,
            force_serial,
        })
    }

    pub(super) fn force_serial(&self) -> bool {
        self.force_serial
    }

    /// Upload step-level KDA sequence metadata (`init_slots`, `out_slots`, `cu_seqlens`,
    /// and Chunked WY chunk descriptors for all sequences with `seq_len >= 16`) once per step.
    pub(super) fn stage_step_meta(
        &mut self,
        stream: &Stream,
        init_slots: &[i32],
        out_slots: &[i32],
        cu_seqlens: &[i32],
        save_every_step: bool,
        lazy_verify: bool,
    ) -> Result<()> {
        debug_assert!(
            !crate::kda_state::step_slots_alias(init_slots, out_slots),
            "a KDA step writes a slot it reads: {init_slots:?} -> {out_slots:?}"
        );
        self.lazy_verify = lazy_verify && !self.force_serial;
        if init_slots.is_empty() {
            self.has_short_seqs = false;
            self.has_long_seqs = false;
            self.max_short_len = 0;
            self.total_chunks = 0;
            return Ok(());
        }
        let b_init = i32_as_le_bytes(init_slots);
        let b_out = i32_as_le_bytes(out_slots);
        let b_cu = i32_as_le_bytes(cu_seqlens);
        let off1 = (b_init.len() + 15) & !15;
        let off2 = off1 + ((b_out.len() + 15) & !15);
        h2d_async(&mut self.init_slots, 0, b_init, &self.meta_stage, 0, stream).map_err(error)?;
        h2d_async(&mut self.out_slots, 0, b_out, &self.meta_stage, off1, stream).map_err(error)?;
        h2d_async(&mut self.cu_seqlens, 0, b_cu, &self.meta_stage, off2, stream).map_err(error)?;

        const LONG_THRESHOLD: usize = 16;
        let mut has_short = false;
        let mut has_long = false;
        let mut max_short_len = 0usize;
        for w in cu_seqlens.windows(2) {
            let l = (w[1] - w[0]).max(0) as usize;
            if l == 0 {
                continue;
            }
            if l >= LONG_THRESHOLD {
                has_long = true;
            } else {
                has_short = true;
                max_short_len = max_short_len.max(l);
            }
        }
        self.has_short_seqs = has_short;
        self.has_long_seqs = has_long;
        self.max_short_len = max_short_len;
        if has_long {
            const CHUNK: i32 = 64;
            let batch = init_slots.len();
            let mut s_cstart = Vec::with_capacity(batch);
            let mut s_ccount = Vec::with_capacity(batch);
            let mut c_seq = Vec::new();
            let mut c_start = Vec::new();
            let mut c_len = Vec::new();
            for (b, w) in cu_seqlens.windows(2).enumerate() {
                let mut pos = w[0];
                let eos = w[1];
                let seq_len = (eos - pos).max(0) as usize;
                let first_c = c_seq.len() as i32;
                if seq_len >= LONG_THRESHOLD {
                    let check_slots = save_every_step && out_slots.len() >= eos as usize;
                    while pos < eos {
                        let max_end = (pos + CHUNK).min(eos);
                        let mut end = max_end;
                        if check_slots {
                            for p in pos..max_end {
                                if out_slots[p as usize] >= 0 {
                                    end = p + 1;
                                    break;
                                }
                            }
                        }
                        let l = end - pos;
                        c_seq.push(b as i32);
                        c_start.push(pos);
                        c_len.push(l);
                        pos = end;
                    }
                }
                s_cstart.push(first_c);
                s_ccount.push(c_seq.len() as i32 - first_c);
            }
            self.total_chunks = c_seq.len();
            if self.total_chunks > 0 {
                let b_scs = i32_as_le_bytes(&s_cstart);
                let b_scc = i32_as_le_bytes(&s_ccount);
                let b_cs = i32_as_le_bytes(&c_seq);
                let b_st = i32_as_le_bytes(&c_start);
                let b_ln = i32_as_le_bytes(&c_len);
                let off3 = off2 + ((b_cu.len() + 15) & !15);
                let off4 = off3 + ((b_scs.len() + 15) & !15);
                let off5 = off4 + ((b_scc.len() + 15) & !15);
                let off6 = off5 + ((b_cs.len() + 15) & !15);
                let off7 = off6 + ((b_st.len() + 15) & !15);
                h2d_async(&mut self.seq_chunk_start, 0, b_scs, &self.meta_stage, off3, stream).map_err(error)?;
                h2d_async(&mut self.seq_chunk_count, 0, b_scc, &self.meta_stage, off4, stream).map_err(error)?;
                h2d_async(&mut self.chunk_seq, 0, b_cs, &self.meta_stage, off5, stream).map_err(error)?;
                h2d_async(&mut self.chunk_start, 0, b_st, &self.meta_stage, off6, stream).map_err(error)?;
                h2d_async(&mut self.chunk_len, 0, b_ln, &self.meta_stage, off7, stream).map_err(error)?;
            }
        } else {
            self.total_chunks = 0;
        }
        Ok(())
    }

    /// Execute one KDA attention sublayer on `norm_input [rows, 4096]` BF16 -> `attn_out [rows, 4096]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_attention(
        &mut self,
        stream: &Stream,
        head: &r5_native_head::Runtime,
        weights: &RetainedWeights,
        layer: u16,
        norm_input: &DeviceBuf,
        rows: usize,
        batch: usize,
        save_every_step: bool,
        mut breakdown: Option<&mut crate::debug_moe_layer_events::StepBreakdown>,
    ) -> Result<DeviceBuf> {
        let slot = crate::flash_contract::kda_layer_slot(usize::from(layer))
            .ok_or_else(|| error(format!("layer {layer} is not a KDA layer")))?;
        let pack = &self.layers[slot];

        let use_lazy = self.lazy_verify && rows <= MAX_LAZY_VERIFY_ROWS && !self.has_long_seqs;
        let qkv_buf = if use_lazy { &self.verify_qkvbfg[slot] } else { &self.qkvbfg };
        let g_buf = if use_lazy { &self.verify_g_raw[slot] } else { &self.g_raw };

        // 1. Fused q/k/v/b/f_a/g_a projection: [rows, 4096] -> [rows, 24896] BF16 (1 GEMM instead of 3).
        head.bf16_gemm_nt(
            stream,
            pack.in_proj_qkvbfg.ptr().cast(),
            norm_input.ptr().cast(),
            qkv_buf.ptr().cast_mut().cast(),
            rows,
            KDA_QKVBFG_ROWS,
            HIDDEN,
            false,
        )?;
        // 2. Low-rank forget & output gates: f_b [8192, 128] -> g_raw, g_b [8192, 128] -> o_gate.
        let w_fb = weights.view(layer, "self_attn.f_b_proj.weight")?;
        let w_gb = weights.view(layer, "self_attn.g_b_proj.weight")?;
        if rows <= 128 && !head.is_deepgemm_enabled() {
            let mut g_dst = view_at(g_buf, 0, rows * KDA_PROJ_DIM * 2);
            let mut o_dst = view_at(&self.o_gate, 0, rows * KDA_PROJ_DIM * 2);
            flash_ops::kda_fb_gb_fused(
                stream,
                qkv_buf,
                KDA_QKVBFG_ROWS as i32,
                KDA_QKVB_ROWS as i32,
                (KDA_QKVB_ROWS + KDA_LOW_RANK_DIM) as i32,
                &w_fb,
                &w_gb,
                &mut g_dst,
                &mut o_dst,
                rows,
            )
            .map_err(error)?;
        } else {
            flash_ops::kda_split_fa_ga(
                stream,
                qkv_buf,
                KDA_QKVBFG_ROWS as i32,
                KDA_QKVB_ROWS as i32,
                (KDA_QKVB_ROWS + KDA_LOW_RANK_DIM) as i32,
                &mut self.f_a,
                &mut self.g_a,
                rows,
            )
            .map_err(error)?;
            head.bf16_gemm_nt(
                stream,
                w_fb.ptr().cast(),
                self.f_a.ptr().cast(),
                g_buf.ptr().cast_mut().cast(),
                rows,
                KDA_PROJ_DIM,
                KDA_LOW_RANK_DIM,
                false,
            )?;
            head.bf16_gemm_nt(
                stream,
                w_gb.ptr().cast(),
                self.g_a.ptr().cast(),
                self.o_gate.ptr().cast_mut().cast(),
                rows,
                KDA_PROJ_DIM,
                KDA_LOW_RANK_DIM,
                false,
            )?;
        }
        if let Some(bd) = breakdown.as_deref_mut() {
            bd.mark(crate::debug_moe_layer_events::StepBreakdown::KDA_IN_PROJ, stream)?;
        }
        // 3. KDA kernel: long sequences (seq_len >= 16) ALWAYS run SM100 Tensor-Core Chunked WY
        //    (including mixed steps with MTP-3 and prefix-cache page boundaries), while short
        //    sequences (seq_len < 16) run zero-stack-frame Split-V / Fused-V1 decode/verify.
        let a_log = weights.view(layer, "self_attn.A_log")?;
        let dt_bias = weights.view(layer, "self_attn.dt_bias")?;
        let mut kda_out = view_at(&self.kda_out, 0, rows * KDA_PROJ_DIM * 2);
        let eff_save_every = save_every_step && !use_lazy;
        if self.force_serial {
            flash_ops::kda_fused_forward(
                stream,
                qkv_buf,
                KDA_QKVBFG_ROWS as i32,
                g_buf,
                qkv_buf,
                KDA_QKVBFG_ROWS as i32,
                (3 * KDA_PROJ_DIM) as i32,
                &self.o_gate,
                &pack.conv_w_f32,
                &a_log,
                &dt_bias,
                &pack.o_norm_w_f32,
                &mut self.conv_pools[slot],
                &mut self.ssm_pools[slot],
                &self.init_slots,
                &self.out_slots,
                &self.cu_seqlens,
                &mut kda_out,
                batch,
                KDA_GATE_LOWER_BOUND,
                KDA_O_NORM_EPS,
                eff_save_every,
            )
            .map_err(error)?;
        } else if self.has_long_seqs && self.total_chunks > 0 {
            if self.has_short_seqs {
                flash_ops::kda_splitv_decode(
                    stream,
                    qkv_buf,
                    KDA_QKVBFG_ROWS as i32,
                    g_buf,
                    qkv_buf,
                    KDA_QKVBFG_ROWS as i32,
                    (3 * KDA_PROJ_DIM) as i32,
                    &self.o_gate,
                    &pack.conv_w_f32,
                    &a_log,
                    &dt_bias,
                    &pack.o_norm_w_f32,
                    &mut self.conv_pools[slot],
                    &mut self.ssm_pools[slot],
                    &self.init_slots,
                    &self.out_slots,
                    &self.cu_seqlens,
                    &mut self.wy_o,
                    &mut kda_out,
                    batch,
                    rows,
                    KDA_GATE_LOWER_BOUND,
                    KDA_O_NORM_EPS,
                    eff_save_every,
                    if self.max_short_len <= 4 { 4 } else { 15 },
                )
                .map_err(error)?;
            }
            flash_ops::kda_chunked_wy_prefill_bt64(
                stream,
                qkv_buf,
                KDA_QKVBFG_ROWS as i32,
                g_buf,
                qkv_buf,
                KDA_QKVBFG_ROWS as i32,
                (3 * KDA_PROJ_DIM) as i32,
                &self.o_gate,
                &pack.conv_w_f32,
                &a_log,
                &dt_bias,
                &pack.o_norm_w_f32,
                &mut self.conv_pools[slot],
                &mut self.ssm_pools[slot],
                &self.init_slots,
                &self.out_slots,
                &self.cu_seqlens,
                &self.seq_chunk_start,
                &self.seq_chunk_count,
                &self.chunk_seq,
                &self.chunk_start,
                &self.chunk_len,
                &mut self.wy_q,
                &mut self.wy_k,
                &mut self.wy_v,
                &mut self.wy_g,
                &mut self.wy_beta,
                &mut self.wy_w,
                &mut self.wy_u,
                &mut self.wy_vnew,
                &mut self.wy_o,
                &mut kda_out,
                batch,
                self.total_chunks,
                rows,
                KDA_GATE_LOWER_BOUND,
                KDA_O_NORM_EPS,
                eff_save_every,
            )
            .map_err(error)?;
        } else {
            flash_ops::kda_splitv_decode(
                stream,
                qkv_buf,
                KDA_QKVBFG_ROWS as i32,
                g_buf,
                qkv_buf,
                KDA_QKVBFG_ROWS as i32,
                (3 * KDA_PROJ_DIM) as i32,
                &self.o_gate,
                &pack.conv_w_f32,
                &a_log,
                &dt_bias,
                &pack.o_norm_w_f32,
                &mut self.conv_pools[slot],
                &mut self.ssm_pools[slot],
                &self.init_slots,
                &self.out_slots,
                &self.cu_seqlens,
                &mut self.wy_o,
                &mut kda_out,
                batch,
                rows,
                KDA_GATE_LOWER_BOUND,
                KDA_O_NORM_EPS,
                eff_save_every,
                if self.max_short_len <= 4 { 4 } else { 0 },
            )
            .map_err(error)?;
        }
        if let Some(bd) = breakdown.as_deref_mut() {
            bd.mark(crate::debug_moe_layer_events::StepBreakdown::KDA_CORE, stream)?;
        }
        // 5. Output projection: o_proj [4096, 8192] BF16 -> attn_out [rows, 4096] BF16.
        let w_o = weights.view(layer, "self_attn.o_proj.weight")?;
        head.bf16_gemm_nt(
            stream,
            w_o.ptr().cast(),
            self.kda_out.ptr().cast(),
            self.attn_out.ptr().cast_mut().cast(),
            rows,
            HIDDEN,
            KDA_PROJ_DIM,
            false,
        )?;
        if let Some(bd) = breakdown.as_deref_mut() {
            bd.mark(crate::debug_moe_layer_events::StepBreakdown::KDA_O_PROJ, stream)?;
        }
        Ok(view_at(&self.attn_out, 0, rows * HIDDEN * 2))
    }

    /// Execute 1-launch exact FP32 replay across all 34 KDA layers for any lazy-verify sequence
    /// whose accepted prefix was shorter than `verify_tokens` or crossed an intermediate 128-token
    /// prefix boundary. Runs asynchronously on `stream` (drained before the next step begins).
    pub(super) fn replay_lazy_verify(&mut self, stream: &Stream, repairs: &[KdaLazyRepair]) -> Result<()> {
        if repairs.is_empty() {
            return Ok(());
        }
        if repairs.len() > MAX_LAZY_REPAIRS {
            return Err(error("lazy KDA repair batch exceeds MAX_LAZY_REPAIRS"));
        }
        let n = repairs.len();
        let pack_i32 = |f: fn(&KdaLazyRepair) -> i32| -> Vec<u8> {
            repairs.iter().flat_map(|r| f(r).to_le_bytes()).collect()
        };
        let b_init = pack_i32(|r| r.init_slot);
        let b_bos = pack_i32(|r| r.bos);
        let b_steps = pack_i32(|r| r.steps);
        let b_dst = pack_i32(|r| r.dst_slot);
        let b_sstep = pack_i32(|r| r.snap_step);
        let b_sslot = pack_i32(|r| r.snap_slot);
        let stride = (n * 4 + 15) & !15;
        h2d_async(&mut self.rep_init_slots, 0, &b_init, &self.rep_stage, 0, stream).map_err(error)?;
        h2d_async(&mut self.rep_bos, 0, &b_bos, &self.rep_stage, stride, stream).map_err(error)?;
        h2d_async(&mut self.rep_steps, 0, &b_steps, &self.rep_stage, 2 * stride, stream).map_err(error)?;
        h2d_async(&mut self.rep_dst_slots, 0, &b_dst, &self.rep_stage, 3 * stride, stream).map_err(error)?;
        h2d_async(&mut self.rep_snap_steps, 0, &b_sstep, &self.rep_stage, 4 * stride, stream).map_err(error)?;
        h2d_async(&mut self.rep_snap_slots, 0, &b_sslot, &self.rep_stage, 5 * stride, stream).map_err(error)?;
        flash_ops::kda_replay_all_layers(
            stream,
            &self.layer_ptrs_dev,
            &self.rep_init_slots,
            &self.rep_bos,
            &self.rep_steps,
            &self.rep_dst_slots,
            &self.rep_snap_steps,
            &self.rep_snap_slots,
            n,
            KDA_QKVBFG_ROWS as i32,
            (3 * KDA_PROJ_DIM) as i32,
            KDA_GATE_LOWER_BOUND,
        )
        .map_err(error)
    }

    /// Queue the host (and disk) copy of `block_id`'s 34-layer KDA snapshot and start as many
    /// waiting copies as stages are free, without blocking `StepSync`. `anchor` marks an
    /// interior boundary of a long prompt, copied after the ends of prompts. `false`: the block
    /// has no snapshot or the queue is full.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_download_snapshot(
        &mut self,
        stream: &Stream,
        block_id: u32,
        prefix_len: usize,
        hash: String,
        disk_policy: Option<KdaDiskPolicy>,
        anchor: bool,
        rank: u8,
        completed: &mut Vec<CompletedKdaDownload>,
    ) -> Result<bool> {
        let Some(slot) = self.pool.snapshot_for_block(block_id) else {
            return Ok(false);
        };
        let copy = WaitingCopy { slot, prefix_len, hash, policy: (disk_policy, rank) };
        if !self.waiting_copies.push(&mut self.pool, copy, anchor) {
            return Ok(false);
        }
        self.start_waiting_copies(stream, completed)?;
        Ok(true)
    }

    /// Start waiting copies while a stage is free. A copy reads its slot after everything
    /// `stream` holds now, and the slot stays pinned until its DMA is done.
    fn start_waiting_copies(&mut self, stream: &Stream, completed: &mut Vec<CompletedKdaDownload>) -> Result<()> {
        if self.waiting_copies.is_empty() {
            return Ok(());
        }
        if self.async_d2h.is_none() {
            self.async_d2h = Some(AsyncKdaDownloader::open()?);
        }
        let dl = self.async_d2h.as_mut().expect("opened above");
        while !self.waiting_copies.is_empty() {
            let Some(idx) = dl.try_acquire_free_slot(&mut self.pool, completed)? else {
                break;
            };
            let Some(WaitingCopy { slot, prefix_len, hash, policy: (disk_policy, rank) }) = self.waiting_copies.next()
            else {
                break;
            };
            dl.compute_ev.record(stream).map_err(error)?;
            dl.copy_stream.wait(&dl.compute_ev).map_err(error)?;
            let stage = &dl.stages[idx];
            let slot_u = slot as usize;
            let mut off = 0usize;
            for i in 0..KDA_LAYERS {
                d2h_async(
                    stage,
                    off,
                    &self.conv_pools[i],
                    slot_u * CONV_BYTES_PER_LAYER,
                    CONV_BYTES_PER_LAYER,
                    &dl.copy_stream,
                )
                .map_err(error)?;
                off += CONV_BYTES_PER_LAYER;
                d2h_async(
                    stage,
                    off,
                    &self.ssm_pools[i],
                    slot_u * SSM_BYTES_PER_LAYER,
                    SSM_BYTES_PER_LAYER,
                    &dl.copy_stream,
                )
                .map_err(error)?;
                off += SSM_BYTES_PER_LAYER;
            }
            dl.dma_events[idx].record(&dl.copy_stream).map_err(error)?;
            dl.state[idx] = D2hStageState::DmaInFlight { gpu_slot: slot, prefix_len, hash, disk_policy, rank };
        }
        Ok(())
    }

    pub(super) fn poll_downloads(&mut self, stream: &Stream, completed: &mut Vec<CompletedKdaDownload>) -> Result<()> {
        if let Some(dl) = self.async_d2h.as_mut() {
            dl.poll(&mut self.pool, completed)?;
        }
        self.start_waiting_copies(stream, completed)
    }

    /// Wait for the copies `which` names.
    pub(super) fn drain_downloads(
        &mut self,
        stream: &Stream,
        which: CopyDrain<'_>,
        completed: &mut Vec<CompletedKdaDownload>,
    ) -> Result<()> {
        self.drain_started(completed)?;
        match which {
            CopyDrain::Started => self.waiting_copies.clear(&mut self.pool),
            CopyDrain::Of(hash) => {
                if self.waiting_copies.promote(hash) {
                    self.start_waiting_copies(stream, completed)?;
                    self.drain_started(completed)?;
                }
            }
            CopyDrain::All => {
                while !self.waiting_copies.is_empty() {
                    self.start_waiting_copies(stream, completed)?;
                    self.drain_started(completed)?;
                }
            }
        }
        Ok(())
    }

    fn drain_started(&mut self, completed: &mut Vec<CompletedKdaDownload>) -> Result<()> {
        match self.async_d2h.as_mut() {
            Some(dl) => dl.drain(&mut self.pool, completed),
            None => Ok(()),
        }
    }

    pub(super) fn drain_disk_writes(&self) {
        if let Some(dl) = self.async_d2h.as_ref() {
            dl.drain_disk();
        }
    }

    pub(super) fn recycle_download_buffer(&self, buf: Vec<u8>) {
        if let Some(dl) = self.async_d2h.as_ref() {
            dl.recycle_buffer(buf);
        }
    }

    /// Download all 34 layers of a GPU prefix-cache KDA snapshot (`conv_state` + `ssm_state`)
    /// into a flat host byte buffer (`TOTAL_BYTES_PER_SLOT`) using batched async pinned DMA.
    #[allow(dead_code)]
    pub(super) fn download_snapshot(&mut self, stream: &Stream, block_id: u32) -> Result<Option<Vec<u8>>> {
        let Some(slot) = self.pool.snapshot_for_block(block_id) else {
            return Ok(None);
        };
        let stage = match self.kda_stage.as_ref() {
            Some(s) => s,
            None => {
                let s = DeviceBuf::alloc_pinned(TOTAL_BYTES_PER_SLOT).map_err(error)?;
                self.kda_stage.insert(s)
            }
        };
        let slot = slot as usize;
        let mut off = 0usize;
        for i in 0..KDA_LAYERS {
            d2h_async(stage, off, &self.conv_pools[i], slot * CONV_BYTES_PER_LAYER, CONV_BYTES_PER_LAYER, stream)
                .map_err(error)?;
            off += CONV_BYTES_PER_LAYER;
            d2h_async(stage, off, &self.ssm_pools[i], slot * SSM_BYTES_PER_LAYER, SSM_BYTES_PER_LAYER, stream)
                .map_err(error)?;
            off += SSM_BYTES_PER_LAYER;
        }
        sync_kernel_writes(stream, "kda snapshot download")?;
        let host_slice = stage
            .host_bytes()
            .ok_or_else(|| error("pinned KDA snapshot stage missing host mapping"))?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(TOTAL_BYTES_PER_SLOT)
            .map_err(|_| error("host allocation failed during KDA snapshot download"))?;
        unsafe {
            std::ptr::copy_nonoverlapping(host_slice.as_ptr(), buf.as_mut_ptr(), TOTAL_BYTES_PER_SLOT);
            buf.set_len(TOTAL_BYTES_PER_SLOT);
        }
        Ok(Some(buf))
    }

    /// Upload a host/disk KDA snapshot into a freshly reserved GPU prefix-cache slot for `block_id`
    /// using batched async pinned DMA. Returns `Ok(false)` if the GPU snapshot pool is saturated.
    pub(super) fn upload_snapshot(&mut self, stream: &Stream, block_id: u32, bytes: &[u8]) -> Result<bool> {
        if bytes.len() != crate::kda_state::TOTAL_BYTES_PER_SLOT {
            return Err(error(format!(
                "kda snapshot byte length {} != expected {}",
                bytes.len(),
                crate::kda_state::TOTAL_BYTES_PER_SLOT
            )));
        }
        let Some(slot) = self.pool.record_prefix_snapshot(block_id) else {
            return Ok(false);
        };
        if self.kda_stage.is_none() {
            self.kda_stage = Some(
                DeviceBuf::alloc_pinned(crate::kda_state::TOTAL_BYTES_PER_SLOT).map_err(error)?,
            );
        }
        let stage = self.kda_stage.as_ref().expect("allocated above");
        let slot = slot as usize;
        let mut off = 0usize;
        for i in 0..KDA_LAYERS {
            h2d_async(
                &mut self.conv_pools[i],
                slot * CONV_BYTES_PER_LAYER,
                &bytes[off..off + CONV_BYTES_PER_LAYER],
                stage,
                off,
                stream,
            )
            .map_err(error)?;
            off += CONV_BYTES_PER_LAYER;
            h2d_async(
                &mut self.ssm_pools[i],
                slot * SSM_BYTES_PER_LAYER,
                &bytes[off..off + SSM_BYTES_PER_LAYER],
                stage,
                off,
                stream,
            )
            .map_err(error)?;
            off += SSM_BYTES_PER_LAYER;
        }
        // Wait once so `kda_stage` can be safely reused by subsequent uploads/downloads.
        sync_kernel_writes(stream, "kda snapshot upload")?;
        Ok(true)
    }
}

/// Pre-promoted F32 `index_kpool_compress_ape [4, 128]` and scratch buffers for the 12 DSA layers'
/// BF16/FP32 Compressed Indexer projections (`wq_b`, `wk`, `weights_proj`, `compress_gate`).
pub(super) struct KpoolProjRuntime {
    /// F32 `[4, 128]` `index_kpool_compress_ape` per DSA slot (`0..11` trunk, `11` MTP).
    pub(super) ape_f32: Vec<DeviceBuf>,
    pub(super) q_bf16: DeviceBuf,
    pub(super) k_raw_bf16: DeviceBuf,
    pub(super) k_norm_bf16: DeviceBuf,
    pub(super) w_fp32: DeviceBuf,
    pub(super) gate_bf16: DeviceBuf,
}

impl KpoolProjRuntime {
    pub(super) fn open(
        stream: &Stream,
        weights: &RetainedWeights,
        max_rows: usize,
        mtp: bool,
    ) -> Result<Self> {
        let count = if mtp { TOTAL_DSA_LAYERS } else { FULL_LAYERS.len() };
        let mut ape_f32 = Vec::with_capacity(count);
        let mut stage = DeviceBuf::alloc_pinned(4 * INDEX_HEAD_DIM * 4).map_err(error)?;
        let mut dsa_layers: Vec<u16> = FULL_LAYERS.to_vec();
        if mtp {
            dsa_layers.push(crate::flash_contract::MTP_LAYER as u16);
        }
        for layer in dsa_layers {
            let mut host_bf16 = vec![0u8; 4 * INDEX_HEAD_DIM * 2];
            weights
                .view(layer, "self_attn.indexer.index_kpool_compress_ape")?
                .read(0, &mut host_bf16)
                .map_err(error)?;
            let f32_bytes = bf16_bytes_to_f32_bytes(&host_bf16);
            let mut dev = alloc(f32_bytes.len())?;
            h2d_async(&mut dev, 0, &f32_bytes, &mut stage, 0, stream).map_err(error)?;
            sync_kernel_writes(stream, "flash cold weight promotion")?;
            ape_f32.push(dev);
        }
        Ok(Self {
            ape_f32,
            q_bf16: alloc(max_rows * INDEX_HEADS * INDEX_HEAD_DIM * 2)?,
            k_raw_bf16: alloc(max_rows * INDEX_HEAD_DIM * 2)?,
            k_norm_bf16: alloc(max_rows * INDEX_HEAD_DIM * 2)?,
            w_fp32: alloc(max_rows * INDEX_HEADS * 4)?,
            gate_bf16: alloc(max_rows * INDEX_HEAD_DIM * 2)?,
        })
    }
}

#[cfg(test)]
mod kda_disk_tests {
    use super::*;
    use std::os::unix::io::AsRawFd;

    #[test]
    fn startup_sweep_removes_orphaned_tmp_files_but_keeps_locked_live_writer() {
        let tmp = std::env::temp_dir().join(format!(
            "glm53f-kda-tmp-sweep-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        // Simulate 3 orphaned temporary files left behind by SIGKILLed workers (no flock held).
        let payload = vec![0xABu8; 4096];
        for i in 0..3 {
            let orphan = tmp.join(format!("128_orphan{i}.kda.tmp.{i}.9999{i}"));
            std::fs::write(&orphan, &payload).unwrap();
        }
        // Simulate 1 actively writing sibling holding an exclusive flock on its temp file.
        let live_path = tmp.join("128_live.kda.tmp.7.12345");
        let live_file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&live_path)
            .unwrap();
        assert_eq!(unsafe { flock(live_file.as_raw_fd(), LOCK_EX | LOCK_NB) }, 0);
        std::fs::write(&live_path, &payload).unwrap();

        let policy = KdaDiskPolicy { dir: tmp.clone(), max_bytes: 16384, min_free_bytes: 0 };
        enforce_kda_disk_cap(&policy);

        for i in 0..3 {
            assert!(
                !tmp.join(format!("128_orphan{i}.kda.tmp.{i}.9999{i}")).exists(),
                "unlocked orphan temp file {i} must be swept on startup"
            );
        }
        assert!(live_path.exists(), "actively locked temp file must not be removed during sweep");

        // Once the live writer drops its lock (crash), a subsequent sweep cleans it up too.
        drop(live_file);
        enforce_kda_disk_cap(&policy);
        assert!(!live_path.exists(), "temp file must be swept once writer lock is released");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// A burst of finished requests queues far more snapshots than the disk takes meanwhile: all
    /// that the host tier still has are written, and the queue keeps no others in memory.
    #[test]
    fn a_backlog_of_disk_writes_loses_only_what_the_host_tier_dropped() {
        let dir = std::env::temp_dir().join(format!("glm53f-kda-disk-backlog-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let policy = KdaDiskPolicy { dir: dir.clone(), max_bytes: 1 << 20, min_free_bytes: 0 };
        let writer = DiskWriter::open().unwrap();
        // Another rank holds the directory: nothing is written while the burst comes in.
        let busy = DiskLockGuard::acquire(&dir);
        let kept: Vec<_> = (0..64u8).map(|i| Arc::new(vec![i; 4096])).collect();
        for (i, bytes) in kept.iter().enumerate() {
            writer.write(policy.clone(), 128, format!("kept{i}"), 0, bytes);
        }
        let dropped = Arc::new(vec![0xEEu8; 4096]);
        writer.write(policy.clone(), 128, "dropped".into(), 0, &dropped);
        assert_eq!(Arc::strong_count(&dropped), 1, "a backlog holds no snapshot in memory");
        drop(dropped);
        assert!(!writer.drain(std::time::Duration::from_millis(50)), "a drain gives up in time");
        drop(busy);
        assert!(writer.drain(std::time::Duration::from_secs(30)));
        for (i, bytes) in kept.iter().enumerate() {
            assert_eq!(&std::fs::read(dir.join(format!("128_kept{i}.kda"))).unwrap(), &**bytes, "{i}");
        }
        assert!(!dir.join("128_dropped.kda").exists());
        assert_eq!(kda_bytes_in_flight(&dir), (0, 0));
        drop(writer);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The ranks write side by side and still keep to the limit, files being written included.
    #[test]
    fn ranks_writing_at_once_keep_to_the_disk_limit() {
        let dir = std::env::temp_dir().join(format!("glm53f-kda-disk-ranks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let policy = KdaDiskPolicy { dir: dir.clone(), max_bytes: 10 * 65536, min_free_bytes: 0 };
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let ranks: Vec<_> = (0..8u8)
                .map(|rank| {
                    let policy = &policy;
                    scope.spawn(move || {
                        for i in 0..20 {
                            write_kda_disk_bounded(policy, 128, &format!("{rank}-{i}"), rank, &[rank; 65536]);
                        }
                    })
                })
                .collect();
            let (policy, done) = (&policy, &done);
            scope.spawn(move || {
                while !done.load(std::sync::atomic::Ordering::Relaxed) {
                    let _guard = DiskLockGuard::acquire(&policy.dir);
                    let (reserved, _) = kda_bytes_in_flight(&policy.dir);
                    let (_, total) = scan_kda_files(&policy.dir);
                    assert!(reserved + total <= policy.max_bytes, "{reserved} + {total}");
                }
            });
            for rank in ranks {
                rank.join().unwrap();
            }
            done.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        let (files, total) = scan_kda_files(&dir);
        assert!(total <= policy.max_bytes && files.len() >= 3, "{} files", files.len());
        // A snapshot another rank is writing takes its room before its bytes are there.
        let sibling = std::fs::File::create(dir.join("256_x.kda.tmp.1.1")).unwrap();
        sibling.set_len(9 * 65536).unwrap();
        assert!(write_kda_disk_bounded(&policy, 128, "last", 0, &[1; 65536]));
        assert_eq!(scan_kda_files(&dir).0.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
