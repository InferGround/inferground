//! Device-side Engram execution for Hy4f (`layers 1, 11, 21, 31` 0-based).
//!
//! Supports two runtime residency backends controlled by `HY4F_ENGRAM_MODE`:
//! - `nvlink` (default on 8xB200): 8-GPU NVLink P2P head-sharded VRAM residency (~14.75 GiB/GPU
//!   across 4 layers; rank `r` owns contiguous heads `2r` and `2r+1`). Uses a single fused CUDA
//!   kernel (`hy4f_engram_p2p_hash_gather_norm`) for on-GPU XOR hashing, direct NVLink 5 peer
//!   gather, and per-head FP32 RMSNorm — zero CPU gather, zero disk faults, and 100% CUDA-graph
//!   capturable.
//! - `host` (`HY4F_ENGRAM_MODE=host`): 0 GiB VRAM file-backed `mmap(MAP_SHARED)` tables pre-faulted
//!   in parallel across all 8 ranks at startup with 4-layer async PCIe Gen5 H2D relay.

use std::ffi::c_void;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use hy4f_kernels::engram::{
    enable_peer_access_all, ipc_close_handle, ipc_get_handle, ipc_open_handle,
    launch_engram_add_bias_5x3072, launch_engram_gate_update, launch_engram_lookup_norm,
    launch_engram_p2p_hash_gather_norm, ENGRAM_EMBED_DIM, ENGRAM_EPS_BF16, ENGRAM_EPS_FP32,
    ENGRAM_HIDDEN,
};
use hy4f_kernels::engram_hash::{EngramHasher, RequestLookback, ENGRAM_WEIGHT_LAYER_INDICES};
use hy4f_kernels::host::{h2d_async, DeviceBuf, Event, Stream};

use crate::engram_resident::{
    load_small_weights, next_relay_prefetch_slot, EngramHostTable, EngramLayerSmallWeights,
    DEFAULT_EPS_VAL, NUM_ENGRAM_LAYERS, TOKEN_GATHER_BYTES,
};
use crate::forward_device::r5_native_bf16::Bf16Gemm;
use crate::{Error, Result};

const ENGRAM_LOOKUP_DIM: usize = ENGRAM_EMBED_DIM;
const ENGRAM_KV_OUT: usize = 5 * ENGRAM_HIDDEN;
const WORLD_SIZE: usize = 8;

fn err(msg: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-engram: {msg}"))
}

fn upload_u16(values: &[u16]) -> Result<DeviceBuf> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut buf = DeviceBuf::alloc(bytes.len()).map_err(err)?;
    buf.write(0, &bytes).map_err(err)?;
    Ok(buf)
}

fn upload_i32(values: &[i32]) -> Result<DeviceBuf> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut buf = DeviceBuf::alloc(bytes.len()).map_err(err)?;
    buf.write(0, &bytes).map_err(err)?;
    Ok(buf)
}

fn cookie_hex(cookie: &[u8]) -> String {
    let mut s = String::with_capacity(16);
    for &b in cookie.iter().take(8) {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Device-resident small weights for one Engram layer (~44 MiB per layer, 176 MiB total).
struct DeviceLayerWeights {
    lookup_norms: DeviceBuf,
    fused_kv_weight: DeviceBuf,
    fused_kv_bias: DeviceBuf,
    norm_key: DeviceBuf,
    norm_query: DeviceBuf,
    unified_pre_gamma: DeviceBuf,
    unified_per_hc_scales: DeviceBuf,
}

impl DeviceLayerWeights {
    fn upload(w: &EngramLayerSmallWeights) -> Result<Self> {
        Ok(Self {
            lookup_norms: upload_u16(&w.lookup_per_head_norms)?,
            fused_kv_weight: upload_u16(&w.fused_kv_weight)?,
            fused_kv_bias: upload_u16(&w.fused_kv_bias)?,
            norm_key: upload_u16(&w.norm_key)?,
            norm_query: upload_u16(&w.norm_query)?,
            unified_pre_gamma: upload_u16(&w.unified_pre_gamma)?,
            unified_per_hc_scales: upload_u16(&w.unified_per_hc_scales)?,
        })
    }
}

/// 8-GPU NVLink P2P head-sharded Engram backend (~14.75 GiB VRAM per GPU).
struct NvlinkP2pBackend {
    rank: usize,
    lookup_table_dev: DeviceBuf,
    /// Local 2-head shards (heads `2*rank` and `2*rank+1`) for each of the 4 Engram layers.
    _local_shards: Vec<DeviceBuf>,
    /// Direct NVLink peer pointers `[slot][peer_rank]` for all 8 GPUs.
    peer_ptrs: [[*const c_void; WORLD_SIZE]; NUM_ENGRAM_LAYERS],
    /// Pinned host & device buffers for `[max_rows, 3]` `i32` (`cur, prev1, prev2`).
    pinned_tok_lb: DeviceBuf,
    dev_tok_lb: DeviceBuf,
    /// Device skip mask `[max_rows]` written by `engram_p2p_hash_gather_norm` and read by `gate_update`.
    dev_skip: DeviceBuf,
    /// Host packing scratch for `[max_rows, 3]` `i32` bytes.
    host_tok_lb_buf: Vec<u8>,
}

// SAFETY: device pointers are only dereferenced by CUDA kernels on this rank's stream.
unsafe impl Send for NvlinkP2pBackend {}

impl Drop for NvlinkP2pBackend {
    fn drop(&mut self) {
        for slot in 0..NUM_ENGRAM_LAYERS {
            for peer in 0..WORLD_SIZE {
                if peer != self.rank {
                    let p = self.peer_ptrs[slot][peer] as *mut c_void;
                    if !p.is_null() {
                        let _ = unsafe { ipc_close_handle(p) };
                    }
                }
            }
        }
    }
}

impl NvlinkP2pBackend {
    fn open(
        checkpoint: &Path,
        rank: usize,
        cookie: &[u8],
        hasher: &EngramHasher,
        lookup_table: &[i32],
        max_rows: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        enable_peer_access_all(rank as i32, WORLD_SIZE as i32).map_err(err)?;
        let lookup_table_dev = upload_i32(lookup_table)?;

        let mut local_shards = Vec::with_capacity(NUM_ENGRAM_LAYERS);
        let mut my_handles = [[0u8; 64]; NUM_ENGRAM_LAYERS];
        let mut total_bytes = 0usize;
        let mut io_buf = vec![0u8; 64 << 20];
        for slot in 0..NUM_ENGRAM_LAYERS {
            let (file, file_offset, byte_len) =
                EngramHostTable::open_rank_head_shard(checkpoint, slot, rank, hasher)?;
            let mut dev = DeviceBuf::alloc(byte_len).map_err(err)?;
            let mut copied = 0usize;
            while copied < byte_len {
                let n = (byte_len - copied).min(io_buf.len());
                file.read_exact_at(&mut io_buf[..n], file_offset + copied as u64)
                    .map_err(|e| err(format!("pread slot {slot} at {}: {e}", file_offset + copied as u64)))?;
                dev.write(copied, &io_buf[..n]).map_err(err)?;
                copied += n;
            }
            my_handles[slot] = unsafe { ipc_get_handle(dev.ptr().cast_mut()) }.map_err(err)?;
            total_bytes += byte_len;
            local_shards.push(dev);
        }

        // Cross-process IPC handle rendezvous via /dev/shm keyed by this launch's unique cookie.
        let tag = cookie_hex(cookie);
        let ipc_path = |r: usize, ext: &str| PathBuf::from(format!("/dev/shm/hy4f-engram-ipc-{tag}-r{r}.{ext}"));
        let my_bin = ipc_path(rank, "bin");
        let my_tmp = ipc_path(rank, "tmp");
        let mut payload = Vec::with_capacity(NUM_ENGRAM_LAYERS * 64);
        for h in &my_handles {
            payload.extend_from_slice(h);
        }
        std::fs::write(&my_tmp, &payload).map_err(|e| err(format!("write {}: {e}", my_tmp.display())))?;
        std::fs::rename(&my_tmp, &my_bin).map_err(|e| err(format!("rename {}: {e}", my_bin.display())))?;

        let deadline = Instant::now() + Duration::from_secs(120);
        let mut peer_ptrs = [[std::ptr::null::<c_void>(); WORLD_SIZE]; NUM_ENGRAM_LAYERS];
        for slot in 0..NUM_ENGRAM_LAYERS {
            peer_ptrs[slot][rank] = local_shards[slot].ptr();
        }
        for peer in 0..WORLD_SIZE {
            if peer == rank {
                continue;
            }
            let p_bin = ipc_path(peer, "bin");
            let bytes = loop {
                if let Ok(b) = std::fs::read(&p_bin) {
                    if b.len() == NUM_ENGRAM_LAYERS * 64 {
                        break b;
                    }
                }
                if Instant::now() >= deadline {
                    let _ = std::fs::remove_file(&my_bin);
                    return Err(err(format!("timed out waiting for peer {peer} IPC handle {}", p_bin.display())));
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            for slot in 0..NUM_ENGRAM_LAYERS {
                let mut h = [0u8; 64];
                h.copy_from_slice(&bytes[slot * 64..(slot + 1) * 64]);
                let ptr = unsafe { ipc_open_handle(&h) }.map_err(err)?;
                peer_ptrs[slot][peer] = ptr as *const c_void;
            }
        }

        // Barrier before unlinking our IPC handle file so every peer has opened it.
        let my_done = ipc_path(rank, "done");
        let _ = std::fs::write(&my_done, b"1");
        for peer in 0..WORLD_SIZE {
            let p_done = ipc_path(peer, "done");
            while !p_done.exists() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        let _ = std::fs::remove_file(&my_bin);
        let _ = std::fs::remove_file(&my_done);

        let tok_lb_bytes = max_rows * 3 * 4;
        let skip_bytes = max_rows.next_multiple_of(16);
        let pinned_tok_lb = DeviceBuf::alloc_pinned(tok_lb_bytes).map_err(err)?;
        let dev_tok_lb = DeviceBuf::alloc(tok_lb_bytes).map_err(err)?;
        let dev_skip = DeviceBuf::alloc(skip_bytes).map_err(err)?;

        eprintln!(
            "HY4F_ENGRAM_READY rank={rank} mode=nvlink_p2p shard_gib={:.3} load_ms={:.1}",
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(Self {
            rank,
            lookup_table_dev,
            _local_shards: local_shards,
            peer_ptrs,
            pinned_tok_lb,
            dev_tok_lb,
            dev_skip,
            host_tok_lb_buf: vec![0u8; tok_lb_bytes],
        })
    }

    fn begin_step(
        &mut self,
        stream: &Stream,
        tokens: &[i32],
        lookbacks: &[RequestLookback],
    ) -> Result<()> {
        let t = tokens.len();
        if t == 0 {
            return Ok(());
        }
        let bytes = t * 12;
        for i in 0..t {
            let cur = tokens[i];
            let p1 = lookbacks[i].prev1.unwrap_or(-1);
            let p2 = lookbacks[i].prev2.unwrap_or(-1);
            let base = i * 12;
            self.host_tok_lb_buf[base..base + 4].copy_from_slice(&cur.to_le_bytes());
            self.host_tok_lb_buf[base + 4..base + 8].copy_from_slice(&p1.to_le_bytes());
            self.host_tok_lb_buf[base + 8..base + 12].copy_from_slice(&p2.to_le_bytes());
        }
        h2d_async(
            &mut self.dev_tok_lb,
            0,
            &self.host_tok_lb_buf[..bytes],
            &self.pinned_tok_lb,
            0,
            stream,
        )
        .map_err(err)
    }
}

/// Host-mmap 4-layer relay Engram backend (0 GiB VRAM for embedding tables).
struct HostMmapBackend {
    host_tables: Vec<EngramHostTable>,
    copy_stream: Stream,
    pinned_embeds: [DeviceBuf; 2],
    pinned_skip: [DeviceBuf; 2],
    dev_embeds: [DeviceBuf; 2],
    dev_skip: [DeviceBuf; 2],
    ready: [Event; 2],
    consumed: [Event; 2],
    in_use: [bool; 2],
    host_gather_buf: Vec<u8>,
    host_skip_buf: Vec<u8>,
    step_tokens: Vec<i32>,
    step_lookbacks: Vec<RequestLookback>,
    prefetched: [Option<usize>; 2],
}

impl HostMmapBackend {
    fn open(checkpoint: &Path, rank: usize, max_rows: usize) -> Result<Self> {
        let t0 = Instant::now();
        let mut host_tables = Vec::with_capacity(NUM_ENGRAM_LAYERS);
        for slot in 0..NUM_ENGRAM_LAYERS {
            let table = EngramHostTable::load_from_checkpoint(checkpoint, slot)?;
            table.prefault_rank_slice(rank, WORLD_SIZE);
            host_tables.push(table);
        }
        let copy_stream = Stream::new_nonblocking().map_err(err)?;
        let embed_bytes = max_rows * TOKEN_GATHER_BYTES;
        let skip_bytes = max_rows.next_multiple_of(16);
        eprintln!(
            "HY4F_ENGRAM_READY rank={rank} mode=host_mmap prefault_ms={:.1}",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(Self {
            host_tables,
            copy_stream,
            pinned_embeds: [
                DeviceBuf::alloc_pinned(embed_bytes).map_err(err)?,
                DeviceBuf::alloc_pinned(embed_bytes).map_err(err)?,
            ],
            pinned_skip: [
                DeviceBuf::alloc_pinned(skip_bytes).map_err(err)?,
                DeviceBuf::alloc_pinned(skip_bytes).map_err(err)?,
            ],
            dev_embeds: [
                DeviceBuf::alloc(embed_bytes).map_err(err)?,
                DeviceBuf::alloc(embed_bytes).map_err(err)?,
            ],
            dev_skip: [
                DeviceBuf::alloc(skip_bytes).map_err(err)?,
                DeviceBuf::alloc(skip_bytes).map_err(err)?,
            ],
            ready: [
                Event::new_disable_timing().map_err(err)?,
                Event::new_disable_timing().map_err(err)?,
            ],
            consumed: [
                Event::new_disable_timing().map_err(err)?,
                Event::new_disable_timing().map_err(err)?,
            ],
            in_use: [false, false],
            host_gather_buf: vec![0u8; embed_bytes],
            host_skip_buf: vec![0u8; skip_bytes],
            step_tokens: Vec::with_capacity(max_rows),
            step_lookbacks: Vec::with_capacity(max_rows),
            prefetched: [None, None],
        })
    }

    fn prefetch_slot(&mut self, hasher: &EngramHasher, slot: usize) -> Result<()> {
        let t = self.step_tokens.len();
        if t == 0 || slot >= NUM_ENGRAM_LAYERS {
            return Ok(());
        }
        let buf = slot & 1;
        if self.in_use[buf] {
            self.consumed[buf].sync().map_err(err)?;
            self.in_use[buf] = false;
        } else if self.prefetched[buf].is_some() {
            self.ready[buf].sync().map_err(err)?;
        }
        let embed_bytes = t * TOKEN_GATHER_BYTES;
        self.host_tables[slot].gather_tokens(
            slot,
            hasher,
            &self.step_tokens,
            &self.step_lookbacks,
            &mut self.host_gather_buf[..embed_bytes],
            &mut self.host_skip_buf[..t],
        )?;
        h2d_async(
            &mut self.dev_embeds[buf],
            0,
            &self.host_gather_buf[..embed_bytes],
            &self.pinned_embeds[buf],
            0,
            &self.copy_stream,
        )
        .map_err(err)?;
        h2d_async(
            &mut self.dev_skip[buf],
            0,
            &self.host_skip_buf[..t],
            &self.pinned_skip[buf],
            0,
            &self.copy_stream,
        )
        .map_err(err)?;
        self.ready[buf].record(&self.copy_stream).map_err(err)?;
        self.prefetched[buf] = Some(slot);
        Ok(())
    }
}

enum EngramBackend {
    NvlinkP2p(NvlinkP2pBackend),
    HostMmap(HostMmapBackend),
}

/// Rank-local Engram runtime owning either NVLink P2P shards or host-mmap tables, small device
/// weights, and intermediate activations.
pub(crate) struct EngramRuntime {
    hasher: EngramHasher,
    backend: EngramBackend,
    device_layers: Vec<DeviceLayerWeights>,
    /// Intermediate device buffers for `lookup_norm` (`[max_rows, 1536]` BF16) and
    /// fused K/V projection (`[max_rows, 5 * 3072]` BF16).
    normed_lookup: DeviceBuf,
    kv_proj_buf: DeviceBuf,
    step_rows: usize,
    max_rows: usize,
    eps_qk: f32,
}

impl EngramRuntime {
    /// Load Engram tables (8-GPU NVLink P2P by default, or Host-mmap when `HY4F_ENGRAM_MODE=host`)
    /// plus small device weights (~176 MiB VRAM) and intermediate staging for up to `max_rows`.
    pub(crate) fn open(checkpoint: &Path, rank: u8, cookie: &[u8], max_rows: usize) -> Result<Self> {
        let (lookup_table, small_layers) = load_small_weights(checkpoint)?;
        let hasher = EngramHasher::new(lookup_table.clone()).map_err(err)?;
        let mut device_layers = Vec::with_capacity(NUM_ENGRAM_LAYERS);
        for slot in 0..NUM_ENGRAM_LAYERS {
            device_layers.push(DeviceLayerWeights::upload(&small_layers[slot])?);
        }
        let use_host = matches!(std::env::var(crate::serve_launch::ENGRAM_MODE_ENV).as_deref(), Ok("host"));
        let backend = if use_host {
            EngramBackend::HostMmap(HostMmapBackend::open(checkpoint, usize::from(rank), max_rows)?)
        } else {
            EngramBackend::NvlinkP2p(NvlinkP2pBackend::open(
                checkpoint,
                usize::from(rank),
                cookie,
                &hasher,
                &lookup_table,
                max_rows,
            )?)
        };
        let normed_lookup = DeviceBuf::alloc(max_rows * ENGRAM_LOOKUP_DIM * 2).map_err(err)?;
        let kv_proj_buf = DeviceBuf::alloc(max_rows * ENGRAM_KV_OUT * 2).map_err(err)?;
        let eps_qk = match std::env::var("HY4F_ENGRAM_EPS_QK").as_deref() {
            Ok("bf16") => ENGRAM_EPS_BF16,
            _ => ENGRAM_EPS_FP32,
        };
        Ok(Self {
            hasher,
            backend,
            device_layers,
            normed_lookup,
            kv_proj_buf,
            step_rows: 0,
            max_rows,
            eps_qk,
        })
    }

    /// True when the runtime uses NVLink P2P shards (pure compute-stream kernels, CUDA-graph safe).
    #[allow(dead_code)]
    pub(crate) fn is_graph_safe(&self) -> bool {
        matches!(self.backend, EngramBackend::NvlinkP2p(_))
    }

    /// Begin a step: stage token IDs and 2-token lookbacks (12 B/tok H2D for NVLink P2P,
    /// or kick off slot 0 async relay prefetch for Host-mmap).
    pub(crate) fn begin_step(
        &mut self,
        stream: &Stream,
        tokens: &[i32],
        lookbacks: &[RequestLookback],
    ) -> Result<()> {
        if tokens.len() != lookbacks.len() || tokens.len() > self.max_rows {
            return Err(err("engram begin_step: token/lookback count mismatch or exceeds max_rows"));
        }
        self.step_rows = tokens.len();
        match &mut self.backend {
            EngramBackend::NvlinkP2p(p2p) => p2p.begin_step(stream, tokens, lookbacks),
            EngramBackend::HostMmap(host) => {
                host.step_tokens.clear();
                host.step_tokens.extend_from_slice(tokens);
                host.step_lookbacks.clear();
                host.step_lookbacks.extend_from_slice(lookbacks);
                host.prefetched = [None, None];
                if !tokens.is_empty() {
                    if let Some(first_slot) = next_relay_prefetch_slot(None) {
                        host.prefetch_slot(&self.hasher, first_slot)?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Apply Engram at entry of layer `layer` (`L ∈ {1, 11, 21, 31}`):
    /// 1. Lookup + per-head RMSNorm -> `normed_lookup` (`[T, 1536]`) and `skip_mask` (`[T]`)
    /// 2. Fused BF16 GEMM (`[T, 1536] x [5*3072, 1536]^T -> [T, 5*3072]`) + `add_bias_5x3072`
    /// 3. `gate_update` (in-place residual on 4-stream iHC `[T, 4, 3072]`)
    /// Whether this runtime uses the CUDA-graph-capturable NVLink P2P VRAM backend.
    pub(crate) fn is_nvlink_p2p(&self) -> bool {
        matches!(self.backend, EngramBackend::NvlinkP2p(_))
    }

    pub(crate) fn apply_layer(
        &mut self,
        compute_stream: &Stream,
        bf16: &Bf16Gemm,
        layer: u16,
        h_streams: &mut DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        let Some(slot) = ENGRAM_WEIGHT_LAYER_INDICES
            .iter()
            .position(|&l| l == usize::from(layer))
        else {
            return Ok(());
        };
        if rows == 0 {
            return Ok(());
        }
        if rows != self.step_rows || h_streams.bytes() < rows * 4 * ENGRAM_HIDDEN * 2 {
            return Err(err("engram apply_layer: row count or iHC stream buffer mismatch"));
        }
        let w = &self.device_layers[slot];
        let skip_ptr: *const u8 = match &mut self.backend {
            EngramBackend::NvlinkP2p(p2p) => {
                let spec = self.hasher.layer(slot);
                unsafe {
                    launch_engram_p2p_hash_gather_norm(
                        p2p.dev_tok_lb.ptr().cast::<i32>(),
                        p2p.lookup_table_dev.ptr().cast::<i32>(),
                        &p2p.peer_ptrs[slot],
                        &spec.multipliers,
                        &spec.primes,
                        w.lookup_norms.ptr(),
                        self.normed_lookup.ptr().cast_mut(),
                        p2p.dev_skip.ptr().cast_mut().cast::<u8>(),
                        rows as i32,
                        DEFAULT_EPS_VAL,
                        compute_stream,
                    )
                    .map_err(err)?;
                }
                p2p.dev_skip.ptr().cast::<u8>()
            }
            EngramBackend::HostMmap(host) => {
                let buf = slot & 1;
                if host.prefetched[buf] != Some(slot) {
                    host.prefetch_slot(&self.hasher, slot)?;
                }
                compute_stream.wait(&host.ready[buf]).map_err(err)?;
                unsafe {
                    launch_engram_lookup_norm(
                        host.dev_embeds[buf].ptr(),
                        w.lookup_norms.ptr(),
                        host.dev_skip[buf].ptr().cast::<u8>(),
                        self.normed_lookup.ptr().cast_mut(),
                        rows as i32,
                        DEFAULT_EPS_VAL,
                        compute_stream,
                    )
                    .map_err(err)?;
                }
                host.dev_skip[buf].ptr().cast::<u8>()
            }
        };

        bf16.gemm_bf16(
            compute_stream,
            self.normed_lookup.ptr(),
            w.fused_kv_weight.ptr(),
            self.kv_proj_buf.ptr().cast_mut(),
            rows,
            ENGRAM_KV_OUT,
            ENGRAM_LOOKUP_DIM,
        )?;
        unsafe {
            launch_engram_add_bias_5x3072(
                self.kv_proj_buf.ptr().cast_mut(),
                w.fused_kv_bias.ptr(),
                rows as i32,
                compute_stream,
            )
            .map_err(err)?;
            launch_engram_gate_update(
                h_streams.ptr().cast_mut(),
                self.kv_proj_buf.ptr(),
                w.norm_key.ptr(),
                w.norm_query.ptr(),
                w.unified_pre_gamma.ptr(),
                w.unified_per_hc_scales.ptr(),
                skip_ptr,
                rows as i32,
                self.eps_qk,
                DEFAULT_EPS_VAL,
                compute_stream,
            )
            .map_err(err)?;
        }

        if let EngramBackend::HostMmap(host) = &mut self.backend {
            let buf = slot & 1;
            host.consumed[buf].record(compute_stream).map_err(err)?;
            host.in_use[buf] = true;
            host.prefetched[buf] = None;
            if let Some(next_slot) = next_relay_prefetch_slot(Some(usize::from(layer))) {
                host.prefetch_slot(&self.hasher, next_slot)?;
            }
        }
        Ok(())
    }
}
