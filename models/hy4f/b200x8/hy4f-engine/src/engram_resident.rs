//! Hy4f Host-Pinned Engram residency (118.018 GiB across layers 1, 11, 21, 31) with
//! 2 MiB THP (`MADV_HUGEPAGE` / `MADV_COLLAPSE`), shared cross-rank backing, 4-layer relay
//! async prefetch staging, and DFly2 deferred-commit per-request 2-token history.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use hy4f_kernels::engram_hash::{
    EngramHasher, RequestLookback, ENGRAM_CONFIG_LAYER_IDS, ENGRAM_HEAD_DIM, ENGRAM_TABLE_ROWS,
    ENGRAM_TOTAL_HEADS, ENGRAM_WEIGHT_LAYER_INDICES,
};
use hy4f_kernels::fp8::bf16_to_f32;

use crate::weights::safetensors::{load_index, read_shard_header, read_tensor_bytes, Dtype};
use crate::{Error, Result};

/// Number of Engram layers in Hy4f (`[1, 11, 21, 31]` 0-based).
pub const NUM_ENGRAM_LAYERS: usize = 4;
/// Bytes per embedding row (`96 * 2 = 192` bytes BF16).
pub const ROW_BYTES: usize = ENGRAM_HEAD_DIM * 2;
/// Bytes per token gathered across all 16 heads (`16 * 96 * 2 = 3072` bytes BF16).
pub const TOKEN_GATHER_BYTES: usize = ENGRAM_TOTAL_HEADS * ROW_BYTES;
/// Default eps_qk (`f32::EPSILON = 1.1920929e-7`, matching vLLM `engram_ops.py`).
/// Using `finfo(bf16).eps = 2^-7` biases Q/K RMSNorm denominators across all 4 Engram layers.
pub const DEFAULT_EPS_QK: f32 = hy4f_kernels::engram::ENGRAM_EPS_FP32;
/// Default eps_val / eps_lookup (`f32::EPSILON = 1.1920929e-7`, matching SGLang & vLLM).
pub const DEFAULT_EPS_VAL: f32 = hy4f_kernels::engram::ENGRAM_EPS_FP32;

/// Small device-side weights of one Engram layer (excluding the huge 29.5 GiB embedding table).
#[derive(Debug, Clone)]
pub struct EngramLayerSmallWeights {
    pub layer_0based: usize,
    pub layer_1based: u32,
    /// `[16, 96]` BF16 lookup per-head RMSNorm weights.
    pub lookup_per_head_norms: Vec<u16>,
    /// Fused `[5 * 3072, 1536]` BF16 weights (`key_projs[0..3]` stacked above `value_proj`).
    pub fused_kv_weight: Vec<u16>,
    /// Fused `[5 * 3072]` BF16 biases (`key_projs[0..3].bias` stacked above `value_proj.bias`).
    pub fused_kv_bias: Vec<u16>,
    /// `[4, 3072]` BF16 `norm_key.{0..3}.weight`.
    pub norm_key: Vec<u16>,
    /// `[4, 3072]` BF16 `norm_query.{0..3}.weight`.
    pub norm_query: Vec<u16>,
    /// `[3072]` BF16 `unified_pre_gamma`.
    pub unified_pre_gamma: Vec<u16>,
    /// `[4, 3072]` BF16 `unified_per_hc_scales.{0..3}`.
    pub unified_per_hc_scales: Vec<u16>,
}

/// Host memory view of one Engram layer's `[rows, 96]` BF16 table backed by a read-only
/// file-backed `mmap(MAP_SHARED)` (zero-copy shared page cache across all 8 ranks, 118 GiB total)
/// or anonymous THP `mmap` (synthetic unit tests).
pub struct EngramHostTable {
    pub layer_0based: usize,
    pub rows: usize,
    /// Base pointer passed to `munmap`.
    map_ptr: *mut u8,
    /// Total length passed to `munmap`.
    map_bytes: usize,
    /// Pointer to start of tensor payload (`map_ptr + page_delta`).
    ptr: *const u8,
}

// SAFETY: the mapped host table is read-only after loading and never mutated during serving.
unsafe impl Send for EngramHostTable {}
unsafe impl Sync for EngramHostTable {}

impl EngramHostTable {
    /// Map one Engram layer's `[rows, 96]` BF16 table directly from its safetensors shard via
    /// `mmap(PROT_READ, MAP_SHARED)` so all 8 ranks share one kernel page-cache copy (118 GiB total
    /// instead of 8x duplication) with instant startup.
    pub fn load_from_checkpoint(checkpoint: &Path, layer_slot: usize) -> Result<Self> {
        use std::os::unix::io::AsRawFd;
        let layer = ENGRAM_WEIGHT_LAYER_INDICES[layer_slot];
        let expected_rows = ENGRAM_TABLE_ROWS[layer_slot];
        let index = load_index(&checkpoint.join("model.safetensors.index.json"))?;
        let key = format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight");
        let shard = index
            .weight_map
            .get(&key)
            .ok_or_else(|| Error::new(format!("engram: checkpoint index missing {key}")))?;
        let shard_path = checkpoint.join(shard);
        let header = read_shard_header(&shard_path)?;
        let info = header
            .tensors
            .get(&key)
            .ok_or_else(|| Error::new(format!("engram: {shard} missing {key}")))?;
        if info.dtype != Dtype::BF16 || info.shape != [expected_rows as u64, ENGRAM_HEAD_DIM as u64] {
            return Err(Error::new(format!(
                "engram: {key} is {:?} {:?}, expected BF16 [{expected_rows}, {ENGRAM_HEAD_DIM}]",
                info.dtype, info.shape
            )));
        }
        let bytes = expected_rows * ROW_BYTES;
        let file = File::open(&shard_path)
            .map_err(|e| Error::new(format!("engram: open {}: {e}", shard_path.display())))?;
        let data_offset = header.data_start + info.data_offsets.0;
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as u64;
        let map_offset = data_offset & !(page_size - 1);
        let delta = (data_offset - map_offset) as usize;
        let map_bytes = delta + bytes;
        // SAFETY: read-only shared mapping of immutable safetensors file.
        let map_ptr = unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                map_bytes,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                map_offset as libc::off_t,
            );
            if p == libc::MAP_FAILED {
                return Err(Error::new(format!(
                    "engram: mmap({}, offset={map_offset}, len={map_bytes}) failed",
                    shard_path.display()
                )));
            }
            let _ = libc::madvise(p, map_bytes, libc::MADV_RANDOM);
            p as *mut u8
        };
        let ptr = unsafe { map_ptr.add(delta) as *const u8 };
        Ok(Self { layer_0based: layer, rows: expected_rows, map_ptr, map_bytes, ptr })
    }

    /// Pre-fault rank `rank`'s `1 / world_size` slice of this mapped table into Linux page cache
    /// so serving never takes NVMe major page faults on the critical path.
    pub fn prefault_rank_slice(&self, rank: usize, world_size: usize) {
        if world_size == 0 || rank >= world_size || self.map_bytes == 0 {
            return;
        }
        let chunk = self.map_bytes / world_size;
        let start = rank * chunk;
        let end = if rank + 1 == world_size { self.map_bytes } else { start + chunk };
        let len = end.saturating_sub(start);
        if len == 0 {
            return;
        }
        unsafe {
            let base = self.map_ptr.add(start);
            let _ = libc::madvise(base as *mut libc::c_void, len, libc::MADV_WILLNEED);
            let mut acc: u8 = 0;
            let mut off = 0usize;
            while off < len {
                acc = acc.wrapping_add(std::ptr::read_volatile(base.add(off)));
                off += 4096;
            }
            std::hint::black_box(acc);
        }
    }

    /// Locate rank `rank`'s contiguous 2-head shard (`heads 2*rank` and `2*rank + 1`) inside
    /// Engram layer `layer_slot`'s safetensors shard, returning `(file, file_offset, byte_len)`.
    pub fn open_rank_head_shard(
        checkpoint: &Path,
        layer_slot: usize,
        rank: usize,
        hasher: &EngramHasher,
    ) -> Result<(File, u64, usize)> {
        if rank >= 8 {
            return Err(Error::new(format!("engram: invalid rank {rank} for 8-GPU head sharding")));
        }
        let layer = ENGRAM_WEIGHT_LAYER_INDICES[layer_slot];
        let expected_rows = ENGRAM_TABLE_ROWS[layer_slot];
        let index = load_index(&checkpoint.join("model.safetensors.index.json"))?;
        let key = format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight");
        let shard = index
            .weight_map
            .get(&key)
            .ok_or_else(|| Error::new(format!("engram: checkpoint index missing {key}")))?;
        let shard_path = checkpoint.join(shard);
        let header = read_shard_header(&shard_path)?;
        let info = header
            .tensors
            .get(&key)
            .ok_or_else(|| Error::new(format!("engram: {shard} missing {key}")))?;
        if info.dtype != Dtype::BF16 || info.shape != [expected_rows as u64, ENGRAM_HEAD_DIM as u64] {
            return Err(Error::new(format!(
                "engram: {key} is {:?} {:?}, expected BF16 [{expected_rows}, {ENGRAM_HEAD_DIM}]",
                info.dtype, info.shape
            )));
        }
        let spec = hasher.layer(layer_slot);
        let h0 = 2 * rank;
        let start_row = spec.offsets[h0] as u64;
        let shard_rows = (spec.primes[h0] + spec.primes[h0 + 1]) as usize;
        let file_offset = header.data_start + info.data_offsets.0 + start_row * ROW_BYTES as u64;
        let byte_len = shard_rows * ROW_BYTES;
        let file = File::open(&shard_path)
            .map_err(|e| Error::new(format!("engram: open {}: {e}", shard_path.display())))?;
        Ok((file, file_offset, byte_len))
    }

    /// Build a small synthetic host table in memory (unit tests / CPU smoke).
    pub fn from_vec_for_test(layer_0based: usize, data: &[u16]) -> Result<Self> {
        if !data.len().is_multiple_of(ENGRAM_HEAD_DIM) {
            return Err(Error::new("engram test table length not divisible by 96"));
        }
        let rows = data.len() / ENGRAM_HEAD_DIM;
        let bytes = data.len() * 2;
        let map_bytes = bytes.max(4096);
        let map_ptr = alloc_thp_buffer(map_bytes)?;
        let dst = unsafe { std::slice::from_raw_parts_mut(map_ptr, bytes) };
        for (i, &w) in data.iter().enumerate() {
            dst[2 * i..2 * i + 2].copy_from_slice(&w.to_le_bytes());
        }
        Ok(Self { layer_0based, rows, map_ptr, map_bytes, ptr: map_ptr as *const u8 })
    }

    /// Gather `[T, 16, 96]` BF16 rows from this host table into `dst_bf16` (bytes) and fill
    /// `dst_skip_mask[t]` (`1` if skipped, `0` otherwise) using exact Hy4f N-gram hashing.
    pub fn gather_tokens(
        &self,
        layer_slot: usize,
        hasher: &EngramHasher,
        token_ids: &[i32],
        lookbacks: &[RequestLookback],
        dst_bf16: &mut [u8],
        dst_skip_mask: &mut [u8],
    ) -> Result<()> {
        let t = token_ids.len();
        if lookbacks.len() != t || dst_bf16.len() < t * TOKEN_GATHER_BYTES || dst_skip_mask.len() < t {
            return Err(Error::new("engram gather: buffer length mismatch"));
        }
        let table_bytes = unsafe { std::slice::from_raw_parts(self.ptr, self.rows * ROW_BYTES) };
        for i in 0..t {
            let flat = hasher.hash_token(layer_slot, token_ids[i], lookbacks[i].prev1, lookbacks[i].prev2);
            let out_tok = &mut dst_bf16[i * TOKEN_GATHER_BYTES..(i + 1) * TOKEN_GATHER_BYTES];
            if flat[0] < 0 {
                dst_skip_mask[i] = 1;
                out_tok.fill(0);
            } else {
                dst_skip_mask[i] = 0;
                for (h, &row_idx) in flat.iter().enumerate() {
                    let row = row_idx as usize;
                    if row >= self.rows {
                        return Err(Error::new(format!(
                            "engram gather: flat index {row} >= rows {}",
                            self.rows
                        )));
                    }
                    let src_off = row * ROW_BYTES;
                    let dst_off = h * ROW_BYTES;
                    out_tok[dst_off..dst_off + ROW_BYTES]
                        .copy_from_slice(&table_bytes[src_off..src_off + ROW_BYTES]);
                }
            }
        }
        Ok(())
    }
}

impl Drop for EngramHostTable {
    fn drop(&mut self) {
        if !self.map_ptr.is_null() && self.map_bytes > 0 {
            // SAFETY: map_ptr came from libc::mmap with length map_bytes.
            unsafe {
                libc::munmap(self.map_ptr as *mut libc::c_void, self.map_bytes);
            }
        }
    }
}

/// 4-layer relay prefetch schedule:
/// - Before layer 0: prefetch Engram slot 0 (layer 1)
/// - After layer 1:  prefetch Engram slot 1 (layer 11)
/// - After layer 11: prefetch Engram slot 2 (layer 21)
/// - After layer 21: prefetch Engram slot 3 (layer 31)
#[inline]
pub fn next_relay_prefetch_slot(completed_layer: Option<usize>) -> Option<usize> {
    match completed_layer {
        None => Some(0),
        Some(1) => Some(1),
        Some(11) => Some(2),
        Some(21) => Some(3),
        _ => None,
    }
}

/// Load the shared `lookup_table` (`I32[120818]`) and small weights for all 4 Engram layers.
pub fn load_small_weights(checkpoint: &Path) -> Result<(Vec<i32>, Vec<EngramLayerSmallWeights>)> {
    let index = load_index(&checkpoint.join("model.safetensors.index.json"))?;
    let wm = &index.weight_map;
    let read_bf16 = |name: &str, expected_elems: usize| -> Result<Vec<u16>> {
        let shard = wm
            .get(name)
            .ok_or_else(|| Error::new(format!("engram: missing {name} in index")))?;
        let path = checkpoint.join(shard);
        let raw = read_tensor_bytes(&path, name)?;
        if raw.len() != expected_elems * 2 {
            return Err(Error::new(format!(
                "engram: {name} has {} bytes, expected {}",
                raw.len(),
                expected_elems * 2
            )));
        }
        let mut out = Vec::with_capacity(expected_elems);
        for c in raw.chunks_exact(2) {
            let bits = u16::from_le_bytes([c[0], c[1]]);
            if !bf16_to_f32(bits).is_finite() {
                return Err(Error::new(format!("engram: {name} contains non-finite value")));
            }
            out.push(bits);
        }
        Ok(out)
    };

    // Read lookup_table from layer 1 and verify identical across all 4 Engram layers.
    let mut lookup_table: Option<Vec<i32>> = None;
    let mut layers = Vec::with_capacity(NUM_ENGRAM_LAYERS);
    for slot in 0..NUM_ENGRAM_LAYERS {
        let l0 = ENGRAM_WEIGHT_LAYER_INDICES[slot];
        let l1 = ENGRAM_CONFIG_LAYER_IDS[slot];
        let lt_key = format!("model.layers.{l0}.engram_layer.lookup_table");
        let lt_shard = wm
            .get(&lt_key)
            .ok_or_else(|| Error::new(format!("engram: missing {lt_key}")))?;
        let lt_raw = read_tensor_bytes(&checkpoint.join(lt_shard), &lt_key)?;
        let lt_vec: Vec<i32> = lt_raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if let Some(ref prev) = lookup_table {
            if prev != &lt_vec {
                return Err(Error::new(format!("engram: {lt_key} differs from layer 1 lookup_table")));
            }
        } else {
            lookup_table = Some(lt_vec);
        }

        let mut head_norms = Vec::with_capacity(ENGRAM_TOTAL_HEADS * ENGRAM_HEAD_DIM);
        for h in 0..ENGRAM_TOTAL_HEADS {
            head_norms.extend(read_bf16(
                &format!("model.layers.{l0}.engram_layer.lookup_per_head_norms.{h}.weight"),
                ENGRAM_HEAD_DIM,
            )?);
        }
        let mut fused_kv_weight = Vec::with_capacity(5 * 3072 * 1536);
        let mut fused_kv_bias = Vec::with_capacity(5 * 3072);
        for c in 0..4 {
            fused_kv_weight.extend(read_bf16(
                &format!("model.layers.{l0}.engram_layer.key_projs.{c}.weight"),
                3072 * 1536,
            )?);
            fused_kv_bias.extend(read_bf16(
                &format!("model.layers.{l0}.engram_layer.key_projs.{c}.bias"),
                3072,
            )?);
        }
        fused_kv_weight.extend(read_bf16(
            &format!("model.layers.{l0}.engram_layer.value_proj.weight"),
            3072 * 1536,
        )?);
        fused_kv_bias.extend(read_bf16(
            &format!("model.layers.{l0}.engram_layer.value_proj.bias"),
            3072,
        )?);

        let mut norm_key = Vec::with_capacity(4 * 3072);
        let mut norm_query = Vec::with_capacity(4 * 3072);
        let mut per_hc_scales = Vec::with_capacity(4 * 3072);
        for c in 0..4 {
            norm_key.extend(read_bf16(&format!("model.layers.{l0}.engram_layer.norm_key.{c}.weight"), 3072)?);
            norm_query.extend(read_bf16(&format!("model.layers.{l0}.engram_layer.norm_query.{c}.weight"), 3072)?);
            per_hc_scales.extend(read_bf16(&format!("model.layers.{l0}.engram_layer.unified_per_hc_scales.{c}"), 3072)?);
        }
        let unified_pre_gamma = read_bf16(&format!("model.layers.{l0}.engram_layer.unified_pre_gamma"), 3072)?;

        layers.push(EngramLayerSmallWeights {
            layer_0based: l0,
            layer_1based: l1,
            lookup_per_head_norms: head_norms,
            fused_kv_weight,
            fused_kv_bias,
            norm_key,
            norm_query,
            unified_pre_gamma,
            unified_per_hc_scales: per_hc_scales,
        });
    }
    Ok((lookup_table.unwrap(), layers))
}

/// Per-rank committed Engram 2-token history map keyed by request ID.
#[derive(Debug, Default)]
pub struct EngramHistoryTable {
    by_req: BTreeMap<u64, RequestLookback>,
}

impl EngramHistoryTable {
    pub fn get(&self, req_id: u64) -> RequestLookback {
        self.by_req.get(&req_id).copied().unwrap_or_default()
    }

    pub fn remove(&mut self, req_id: u64) {
        self.by_req.remove(&req_id);
    }

    /// Commit one accepted decode token.
    pub fn commit_one(&mut self, req_id: u64, token: i32) {
        self.by_req.entry(req_id).or_default().push(token);
    }

    /// Commit a DFly2 verify block after rejection sampling chooses `accepted_count` (`1..=block.len()`).
    pub fn commit_verify(&mut self, req_id: u64, block_tokens: &[i32], accepted_count: usize) -> Result<()> {
        self.by_req
            .entry(req_id)
            .or_default()
            .commit_verify(block_tokens, accepted_count)
            .map_err(|e| Error::new(e.to_string()))
    }
}

fn alloc_thp_buffer(bytes: usize) -> Result<*mut u8> {
    // SAFETY: standard anonymous private mmap with THP madvise hints.
    unsafe {
        let ptr = libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        if ptr == libc::MAP_FAILED {
            return Err(Error::new(format!("engram: mmap({bytes}) failed")));
        }
        let _ = libc::madvise(ptr, bytes, libc::MADV_HUGEPAGE);
        // MADV_COLLAPSE = 25 on Linux >= 6.1; best-effort (ignores EINVAL on older kernels).
        const MADV_COLLAPSE: libc::c_int = 25;
        let _ = libc::madvise(ptr, bytes, MADV_COLLAPSE);
        Ok(ptr as *mut u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relay_prefetch_schedule_matches_engram_boundaries() {
        assert_eq!(next_relay_prefetch_slot(None), Some(0));
        assert_eq!(next_relay_prefetch_slot(Some(0)), None);
        assert_eq!(next_relay_prefetch_slot(Some(1)), Some(1));
        assert_eq!(next_relay_prefetch_slot(Some(11)), Some(2));
        assert_eq!(next_relay_prefetch_slot(Some(21)), Some(3));
        assert_eq!(next_relay_prefetch_slot(Some(31)), None);
    }
}
