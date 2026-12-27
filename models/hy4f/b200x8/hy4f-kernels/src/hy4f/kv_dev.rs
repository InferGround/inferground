//! Device KV path: geometry, the host twin of the kernel's address arithmetic, and the
//! CUDA entry points.
//!
//! The kernels in `cuda/hy4f_kv.cu` write and read three regions of a flat byte arena:
//!
//! ```text
//! block at index p, payload block_bytes long
//!   [ MLA region: block_tokens * layers * per_token_mla ]
//!   [ indexer region: block_tokens * full_layers * row_bytes ]
//! ```
//!
//! One MLA slot is the upstream `fp8_ds_mla` packed row -- `pass || scale || rot`:
//! 512 B e4m3 NoPE + 16 B (4 x f32) block scales + 128 B (64 x bf16) RoPE = **656 B** in
//! FP8; BF16 keeps the three segments unquantized (1024 + 0 + 128 = 1152 B). The
//! first device layout was 576 B (512 + 64) -- it quantized the RoPE slice and left no room
//! for the scales, so the row could not be dequantized at all.
//!
//! [`KvGeometry::mla_offset`] and [`KvGeometry::indexer_offset`] are the host twin of that
//! arithmetic, so the same numbers can be checked in the sandbox without a device, and the
//! lane compares device bytes against the host twin's. The geometry is plain
//! numbers on purpose: the engine owns the *policy* (what a block is, which layers are
//! full) and passes the resulting sizes down, exactly like the other kernel waves.
//!
//! Address arithmetic stays **row-granular** (`mla_offset` returns the start of the packed
//! 656 B row, exactly as before) and the three segments are exposed as explicit offsets by
//! [`KvGeometry::mla_segment_offsets`] / [`KvGeometry::mla_scale_offset`]. Rationale: the
//! arena arithmetic that was verified first is unchanged, while the scale slot cannot be silently
//! dropped at a call site -- hiding it inside one opaque row copy is how the defect arose.

use super::{Fp8Error, Fp8Result};
use crate::host::{DeviceBuf, Stream};

/// The padding sentinel of the device draft step: a KV **slot** value that is not a real
/// block address (`u32::MAX` is outside every block of every geometry).
///
/// It has two structural jobs, both "a rejected draft token must never write KV": the
/// engine's write-path entry refuses a slot that equals it by name, and
/// [`KvDevice::upload_table`] uses it to fill the unused tail of a short block-table row,
/// so a kernel that addressed past the request's own table resolves a block that fails
/// the entry's `phys >= blocks_count` check instead of a stale live block.
pub const PADDING_SLOT_ID: u32 = u32::MAX;

/// Byte geometry of the KV arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvGeometry {
    /// Number of physical blocks in the arena.
    pub blocks: u32,
    /// Stride of the per-request block table (its maximum number of blocks).
    pub table_stride: u32,
    /// Full payload length of one block.
    pub block_bytes: u64,
    /// Length of the MLA region inside a block (the indexer region follows it).
    pub mla_region_bytes: u64,
    /// `pass + scale + rot` bytes of one packed MLA row (656 in FP8, 1152 in BF16).
    pub per_token_mla: u32,
    /// `k_pass` bytes (512 in FP8, 1024 in BF16).
    pub pass_bytes: u32,
    /// Block-scale bytes of the NoPE segment (16 in FP8, 0 in BF16).
    pub scale_bytes: u32,
    /// `k_rot` bytes (128 in both dtypes: the RoPE slice is bf16, never quantized).
    pub rot_bytes: u32,
    /// Bytes of one indexer K row (132 in FP8, 260 in BF16).
    pub row_bytes: u32,
    /// Number of trunk layers.
    pub layers: u32,
    /// Tokens per block.
    pub block_tokens: u32,
    /// Number of full layers (rows per token in the indexer region).
    pub full_layers: u32,
}

impl KvGeometry {
    /// Reject geometries whose regions do not fit their block, or whose arithmetic would
    /// overflow. The caller (the engine) has already validated the model-level config.
    pub fn validate(&self) -> Fp8Result<()> {
        if self.blocks == 0
            || self.table_stride == 0
            || self.block_tokens == 0
            || self.layers == 0
            || self.full_layers == 0
        {
            return Err(Fp8Error::InvalidArgument("kv: zero-sized geometry"));
        }
        if self.per_token_mla != self.pass_bytes + self.scale_bytes + self.rot_bytes {
            return Err(Fp8Error::InvalidArgument(
                "kv: per_token_mla must equal pass_bytes + scale_bytes + rot_bytes",
            ));
        }
        // The legacy FP8 arrangement (512 B NoPE with no scale slot) is rejected on its own
        // so a caller that migrates the width but forgets the scale cannot go green.
        if self.pass_bytes == 512 && self.scale_bytes == 0 {
            return Err(Fp8Error::InvalidArgument(
                "kv: an FP8 MLA row must carry the 4 x f32 NoPE block scales (upstream \
                 packs 512 + 16 + 128 = 656 B), not 512 B with no scale slot",
            ));
        }
        if self.row_bytes == 0 {
            return Err(Fp8Error::InvalidArgument("kv: indexer row must be non-empty"));
        }
        // The device block table is `table_stride` requests of `table_stride` u32 entries
        // (see `table_bytes`); reject a stride whose byte size cannot be represented.
        if (self.table_stride as u64)
            .checked_mul(self.table_stride as u64)
            .and_then(|v| v.checked_mul(4))
            .is_none()
        {
            return Err(Fp8Error::InvalidArgument(
                "kv: table_stride overflows the device block table size",
            ));
        }
        let mla = self.block_tokens as u64 * self.layers as u64 * self.per_token_mla as u64;
        if mla != self.mla_region_bytes {
            return Err(Fp8Error::InvalidArgument(
                "kv: mla_region_bytes does not match block_tokens * layers * per_token_mla",
            ));
        }
        let idx = self.block_tokens as u64 * self.full_layers as u64 * self.row_bytes as u64;
        if mla + idx != self.block_bytes {
            return Err(Fp8Error::InvalidArgument(
                "kv: block_bytes does not match the MLA plus indexer regions",
            ));
        }
        Ok(())
    }

    /// Byte offsets of the three packed segments inside one MLA row: `(pass, scale, rot)`.
    ///
    /// Derived, never hardcoded, so FP8 (`16` scale bytes) and BF16 (`0`) share one path.
    pub const fn mla_segment_offsets(&self) -> (u32, u32, u32) {
        (0, self.pass_bytes, self.pass_bytes + self.scale_bytes)
    }

    /// Byte offset of `(layer, pos)` inside the MLA region of block `physical`.
    pub fn mla_offset(&self, physical: u32, layer: u32, pos: u32) -> Fp8Result<u64> {
        if physical >= self.blocks {
            return Err(Fp8Error::InvalidArgument("kv: physical block out of range"));
        }
        if layer >= self.layers {
            return Err(Fp8Error::InvalidArgument("kv: layer out of range"));
        }
        if pos >= self.block_tokens {
            return Err(Fp8Error::InvalidArgument("kv: position outside the block"));
        }
        Ok(physical as u64 * self.block_bytes
            + (pos as u64 * self.layers as u64 + layer as u64) * self.per_token_mla as u64)
    }

    /// Byte offset of the NoPE **scale** segment of `(layer, pos)` -- the slot the legacy
    /// 576 B layout did not have.
    pub fn mla_scale_offset(&self, physical: u32, layer: u32, pos: u32) -> Fp8Result<u64> {
        let (_, scale, _) = self.mla_segment_offsets();
        Ok(self.mla_offset(physical, layer, pos)? + scale as u64)
    }

    /// Byte offset of `(full_index, pos)` inside the indexer region of block `physical`.
    pub fn indexer_offset(&self, physical: u32, full_index: u32, pos: u32) -> Fp8Result<u64> {
        if physical >= self.blocks {
            return Err(Fp8Error::InvalidArgument("kv: physical block out of range"));
        }
        if full_index >= self.full_layers {
            return Err(Fp8Error::InvalidArgument("kv: full layer index out of range"));
        }
        if pos >= self.block_tokens {
            return Err(Fp8Error::InvalidArgument("kv: position outside the block"));
        }
        Ok(physical as u64 * self.block_bytes
            + self.mla_region_bytes
            + (pos as u64 * self.full_layers as u64 + full_index as u64) * self.row_bytes as u64)
    }

    /// Bytes of the device per-request block table.
    ///
    /// Every CUDA entry addresses `table[req * table_stride + logical]` and rejects
    /// `req >= table_stride`, so the device table holds `table_stride` requests of
    /// `table_stride` u32 entries each -- the square of the stride. Sizing it
    /// `table_stride * 4` covers request 0 only and overflows on request 1; that is the
    /// table sizing defect `KvDevice::new` used to have.
    pub const fn table_bytes(&self) -> u64 {
        let stride = self.table_stride as u64;
        stride * stride * 4
    }

    /// Byte window `(offset, len)` of request `req`'s row inside the device table. The
    /// device `upload_table` writes exactly this window, so the window is the pure-Rust
    /// statement of what the table allocation must hold.
    pub fn table_row_window(&self, req: u32) -> Fp8Result<(usize, usize)> {
        if req >= self.table_stride {
            return Err(Fp8Error::InvalidArgument("kv: request out of table range"));
        }
        let row = self.table_stride as usize * 4;
        Ok((req as usize * row, row))
    }

    /// Guard for the device table allocation: `alloc_bytes` must hold the row window of
    /// every request `upload_table` may write. `KvDevice::new` runs it before allocating
    /// and a sandbox test runs it on both the stride-sized allocation (green) and
    /// the old one-row size (red), so a regression of this class is caught without a GPU.
    pub fn check_table_allocation(&self, alloc_bytes: usize) -> Fp8Result<()> {
        for req in 0..self.table_stride {
            let (off, len) = self.table_row_window(req)?;
            if off + len > alloc_bytes {
                return Err(Fp8Error::InvalidArgument(
                    "kv: device block table cannot hold every request's row",
                ));
            }
        }
        Ok(())
    }

    /// A device block-table row for `table`: its live entries followed by
    /// [`PADDING_SLOT_ID`] up to `table_stride`.
    ///
    /// The pool hands out the blocks a request holds **so far**, so a table is usually
    /// shorter than the stride. The tail is padded with the sentinel (outside every
    /// block) rather than left holding stale bytes: relaxing the length alone would let a
    /// kernel addressing past the request's own table resolve a previous request's live
    /// block silently. Pure host arithmetic, so the sandbox judges this decision without
    /// a device. An empty row, a row longer than the stride, or a live entry out of range
    /// is a named refusal.
    pub fn padded_table_row(&self, table: &[u32]) -> Fp8Result<Vec<u32>> {
        if table.is_empty() {
            return Err(Fp8Error::InvalidArgument(
                "kv: a request needs at least one block",
            ));
        }
        if table.len() > self.table_stride as usize {
            return Err(Fp8Error::InvalidArgument(
                "kv: block table is longer than table_stride",
            ));
        }
        for &p in table {
            if p >= self.blocks {
                return Err(Fp8Error::InvalidArgument("kv: block table entry out of range"));
            }
        }
        let mut row: Vec<u32> = Vec::with_capacity(self.table_stride as usize);
        row.extend_from_slice(table);
        row.resize(self.table_stride as usize, PADDING_SLOT_ID);
        Ok(row)
    }

    /// Resolve `(req, pos)` through a host copy of the block table and return both offsets:
    /// the address check a lane can run before trusting the device.
    pub fn resolve(&self, table: &[u32], req: u32, pos: u32) -> Fp8Result<KvAddress> {
        let physical = self.physical_block(table, req, pos)?;
        // `pos` is a global token position; the offsets are block-local, exactly as the
        // kernels compute them (`within = pos % block_tokens`).
        let within = pos % self.block_tokens;
        Ok(KvAddress {
            physical,
            mla_base: self.mla_offset(physical, 0, within)?,
            indexer_base: self.indexer_offset(physical, 0, within)?,
        })
    }

    /// One entry of the block table: logical block `pos / block_tokens` of `req`.
    pub fn physical_block(&self, table: &[u32], req: u32, pos: u32) -> Fp8Result<u32> {
        if req >= self.table_stride {
            return Err(Fp8Error::InvalidArgument("kv: request out of table range"));
        }
        let logical = (pos / self.block_tokens) as usize;
        let physical = *table
            .get(req as usize * self.table_stride as usize + logical)
            .ok_or(Fp8Error::InvalidArgument("kv: block table shorter than the request needs"))?;
        if physical >= self.blocks {
            return Err(Fp8Error::InvalidArgument("kv: block table entry is not a live block"));
        }
        Ok(physical)
    }
}

/// Bookkeeping shared by the host twin (`hy4f-engine`'s `KvHost`) and the device arena:
/// which physical blocks each request owns, and the logical -> physical resolution used by
/// both the kernels' address arithmetic and the host tiering calls. Keeping this in one
/// place is what stops the device path and the host twin from drifting apart -- the lane's
/// The device lane compares their bytes, so their *bookkeeping* has to be the same code.
///
/// # Row reuse (a behaviour change)
///
/// `tables[row]` is the block table of request id `row`, and the **request id is a table
/// row**, not a monotonic counter. [`KvTables::attach`] and [`KvTables::attach_owned`]
/// register a request in the **smallest row [`KvTables::detach`] has cleared**, or in a
/// fresh row while the table holds fewer than `table_stride` of them. That is deliberate:
/// the device block table only holds `table_stride` request rows
/// ([`KvGeometry::table_row_window`] refuses `req >= table_stride`), so a push-only block
/// table would hand out a request id the device cannot address as soon as one request is
/// detached and another arrives. The behaviour change is that the id is no longer "the
/// number of requests ever attached"; callers must accept the returned (possibly reused)
/// row id. Cross-request overlap is **not** checked here -- this layer has no request
/// identity and no reference counts -- it is the pool's job (`BlockPool::attach_owned`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvTables {
    blocks: u32,
    table_stride: u32,
    block_tokens: u32,
    tables: Vec<Vec<u32>>,
}

impl KvTables {
    pub fn new(blocks: u32, table_stride: u32, block_tokens: u32) -> Fp8Result<Self> {
        if blocks == 0 || table_stride == 0 || block_tokens == 0 {
            return Err(Fp8Error::InvalidArgument("kv: zero-sized table geometry"));
        }
        Ok(Self {
            blocks,
            table_stride,
            block_tokens,
            tables: Vec::new(),
        })
    }

    /// The two guards this layer owns: every entry is a live block, and one physical
    /// block is not mapped twice **inside the one request**. It has no request identity
    /// and no reference counts, so it cannot and does not judge cross-request overlap
    /// (that is `BlockPool::attach_owned`).
    fn check_request_table(&self, table: &[u32]) -> Fp8Result<()> {
        if table.is_empty() {
            return Err(Fp8Error::InvalidArgument("kv: a request needs at least one block"));
        }
        if table.len() > self.table_stride as usize {
            return Err(Fp8Error::InvalidArgument(
                "kv: block table is longer than table_stride",
            ));
        }
        let mut seen = vec![false; self.blocks as usize];
        for &p in table {
            if p >= self.blocks {
                return Err(Fp8Error::InvalidArgument("kv: block table entry is not a live block"));
            }
            if seen[p as usize] {
                return Err(Fp8Error::InvalidArgument(
                    "kv: a request may not map one physical block twice",
                ));
            }
            seen[p as usize] = true;
        }
        Ok(())
    }

    /// The row a new request is registered in: the smallest row `detach` cleared, else a
    /// fresh row while fewer than `table_stride` rows exist. With every row taken this is
    /// a named refusal -- the device table cannot address a further request row
    /// (`KvGeometry::table_row_window` refuses `req >= table_stride`), so handing one out
    /// would only move the failure to the arena.
    fn row_for_new_request(&mut self) -> Fp8Result<u32> {
        if let Some(row) = self.tables.iter().position(|t| t.is_empty()) {
            return Ok(row as u32);
        }
        if self.tables.len() >= self.table_stride as usize {
            return Err(Fp8Error::InvalidArgument(
                "kv: no request row left in the block table",
            ));
        }
        self.tables.push(Vec::new());
        Ok((self.tables.len() - 1) as u32)
    }

    /// Attach a request whose logical blocks map to `table`, in order. Returns its id,
    /// which is the **smallest empty row** (row reuse: see the type-level note; this is
    /// the row-reuse behaviour change).
    ///
    /// This is the pool-less entry point: its guards stay the two it can judge (live
    /// entries, no physical block twice in one request). It does **not** learn the
    /// cross-request check -- [`KvTables::attach_owned`] is the pool's entry.
    pub fn attach(&mut self, table: &[u32]) -> Fp8Result<u32> {
        self.check_request_table(table)?;
        let row = self.row_for_new_request()?;
        self.tables[row as usize] = table.to_vec();
        Ok(row)
    }

    /// Attach a request **at the pool's slot**: `slot` is the request slot the pool
    /// (`BlockPool`) chose for this request, and the pool has already refused a
    /// cross-request overlap on `owned[slot].blocks`. The row is therefore the pool's
    /// slot -- the pool, not this layer, decides which freed slot/row is reused, so a
    /// slot can never silently address another request's row. The generation (`epoch`)
    /// stays in the pool; this layer holds none.
    ///
    /// Only this layer's own two guards run here ([`KvTables::check_request_table`]),
    /// and the row must be free: `detach(slot)` is what clears it.
    pub fn attach_owned(&mut self, slot: u32, blocks: &[u32]) -> Fp8Result<u32> {
        if slot >= self.table_stride {
            return Err(Fp8Error::InvalidArgument("kv: request out of table range"));
        }
        if self.tables.get(slot as usize).is_some_and(|t| !t.is_empty()) {
            return Err(Fp8Error::InvalidArgument(
                "kv: the request row is not free (detach before attach_owned)",
            ));
        }
        self.check_request_table(blocks)?;
        while self.tables.len() <= slot as usize {
            self.tables.push(Vec::new());
        }
        self.tables[slot as usize] = blocks.to_vec();
        Ok(slot)
    }

    /// Drop a request and hand back its blocks. The row becomes empty and is the first
    /// candidate the next `attach`/`attach_owned` reuses (row reuse).
    pub fn detach(&mut self, req: u32) -> Fp8Result<Vec<u32>> {
        let table = self
            .tables
            .get(req as usize)
            .ok_or(Fp8Error::InvalidArgument("kv: request is not attached"))?
            .clone();
        self.tables[req as usize].clear();
        Ok(table)
    }

    /// The physical block holding `pos` of `req`.
    pub fn physical(&self, req: u32, pos: u32) -> Fp8Result<u32> {
        let table = self
            .tables
            .get(req as usize)
            .ok_or(Fp8Error::InvalidArgument("kv: request is not attached"))?;
        Self::resolve_row(table, self.blocks, self.block_tokens, pos)
    }

    /// Resolve `pos` through a **copy** of one request's table row, with the same guards
    /// [`KvTables::physical`] applies (`blocks` is the geometry's physical block count).
    ///
    /// This is the resolution the device draft step uses: its target table is a copy (the
    /// device block table is exactly that), and the copy must resolve through the one
    /// logical -> physical rule rather than a second one written beside it.
    pub fn resolve_row(rows: &[u32], blocks: u32, block_tokens: u32, pos: u32) -> Fp8Result<u32> {
        if block_tokens == 0 {
            return Err(Fp8Error::InvalidArgument("kv: block_tokens must be non-zero"));
        }
        let logical = (pos / block_tokens) as usize;
        let physical = *rows
            .get(logical)
            .ok_or(Fp8Error::InvalidArgument("kv: block table cannot cover this position"))?;
        if physical >= blocks {
            return Err(Fp8Error::InvalidArgument("kv: block table entry is not a live block"));
        }
        Ok(physical)
    }

    /// Physical block count of this table's geometry.
    pub fn blocks(&self) -> u32 {
        self.blocks
    }

    /// Tokens per physical block.
    pub fn block_tokens(&self) -> u32 {
        self.block_tokens
    }

    /// Resolve a list of **logical** blocks to physical ones for a spill, with the same
    /// duplicate guard the host twin uses.
    pub fn spill_list(&self, req: u32, logical: &[u32]) -> Fp8Result<Vec<u32>> {
        let table = self
            .tables
            .get(req as usize)
            .ok_or(Fp8Error::InvalidArgument("kv: request is not attached"))?;
        let mut out = Vec::with_capacity(logical.len());
        let mut seen: Vec<u32> = Vec::with_capacity(logical.len());
        for &l in logical {
            // guard on the logical *value*, not its position in the list
            if seen.contains(&l) {
                return Err(Fp8Error::InvalidArgument("kv: duplicate logical block in spill list"));
            }
            seen.push(l);
            let physical = *table
                .get(l as usize)
                .ok_or(Fp8Error::InvalidArgument("kv: logical block is not mapped"))?;
            out.push(physical);
        }
        Ok(out)
    }

    pub fn attached(&self) -> usize {
        self.tables.iter().filter(|t| !t.is_empty()).count()
    }

    pub fn table(&self, req: u32) -> Option<&[u32]> {
        self.tables.get(req as usize).map(|t| t.as_slice())
    }
}

/// Resolved location of one token in the arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAddress {
    pub physical: u32,
    /// Offset of the MLA region for this token (its layer 0).
    pub mla_base: u64,
    /// Offset of the indexer region for this token (its full layer 0).
    pub indexer_base: u64,
}

// ---------------------------------------------------------------------------
// Device entry points
// ---------------------------------------------------------------------------

#[cfg(not(hy4f_no_cuda))]
mod device {
    use super::*;
    use crate::error::check;

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn hy4f_kv_write_mla(
            stream: *mut core::ffi::c_void,
            blocks: *mut u8,
            table: *const u32,
            table_stride: u32,
            blocks_count: u32,
            block_bytes: u64,
            mla_region_bytes: u64,
            per_token_mla: u32,
            pass_bytes: u32,
            scale_bytes: u32,
            rot_bytes: u32,
            layers: u32,
            block_tokens: u32,
            req: u32,
            layer: u32,
            pos: u32,
            k_pass: *const u8,
            k_scale: *const u8,
            k_rot: *const u8,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        fn hy4f_kv_read_mla(
            stream: *mut core::ffi::c_void,
            blocks: *const u8,
            table: *const u32,
            table_stride: u32,
            blocks_count: u32,
            block_bytes: u64,
            mla_region_bytes: u64,
            per_token_mla: u32,
            pass_bytes: u32,
            scale_bytes: u32,
            rot_bytes: u32,
            layers: u32,
            block_tokens: u32,
            req: u32,
            layer: u32,
            pos: u32,
            k_pass: *mut u8,
            k_scale: *mut u8,
            k_rot: *mut u8,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        fn hy4f_kv_write_indexer(
            stream: *mut core::ffi::c_void,
            blocks: *mut u8,
            table: *const u32,
            table_stride: u32,
            blocks_count: u32,
            block_bytes: u64,
            mla_region_bytes: u64,
            row_bytes: u32,
            full_layers: u32,
            block_tokens: u32,
            req: u32,
            full_index: u32,
            pos: u32,
            row: *const u8,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        fn hy4f_kv_read_indexer(
            stream: *mut core::ffi::c_void,
            blocks: *const u8,
            table: *const u32,
            table_stride: u32,
            blocks_count: u32,
            block_bytes: u64,
            mla_region_bytes: u64,
            row_bytes: u32,
            full_layers: u32,
            block_tokens: u32,
            req: u32,
            full_index: u32,
            pos: u32,
            row: *mut u8,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        fn hy4f_kv_write_mla_params(
            stream: *mut core::ffi::c_void,
            blocks: *mut u8,
            table: *const u32,
            table_stride: u32,
            blocks_count: u32,
            block_bytes: u64,
            mla_region_bytes: u64,
            per_token_mla: u32,
            pass_bytes: u32,
            scale_bytes: u32,
            rot_bytes: u32,
            layers: u32,
            block_tokens: u32,
            params: *const u32,
            layer: u32,
            k_pass: *const u8,
            k_scale: *const u8,
            k_rot: *const u8,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        fn hy4f_kv_read_mla_params(
            stream: *mut core::ffi::c_void,
            blocks: *const u8,
            table: *const u32,
            table_stride: u32,
            blocks_count: u32,
            block_bytes: u64,
            mla_region_bytes: u64,
            per_token_mla: u32,
            pass_bytes: u32,
            scale_bytes: u32,
            rot_bytes: u32,
            layers: u32,
            block_tokens: u32,
            params: *const u32,
            layer: u32,
            k_pass: *mut u8,
            k_scale: *mut u8,
            k_rot: *mut u8,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        fn hy4f_kv_write_indexer_params(
            stream: *mut core::ffi::c_void,
            blocks: *mut u8,
            table: *const u32,
            table_stride: u32,
            blocks_count: u32,
            block_bytes: u64,
            mla_region_bytes: u64,
            row_bytes: u32,
            full_layers: u32,
            block_tokens: u32,
            params: *const u32,
            full_index: u32,
            row: *const u8,
        ) -> i32;
    }

    /// Device KV arena: one contiguous byte buffer plus the per-request block table.
    ///
    /// The arena is **not** zeroed on allocation (that would be a 6 MB write per block for
    /// no reason); the lane writes a known pattern before comparing, exactly as the host
    /// twin's tests do.
    pub struct KvDevice {
        geom: KvGeometry,
        blocks: DeviceBuf,
        table: DeviceBuf,
        tables: KvTables,
    }

    impl KvDevice {
        pub fn new(geom: KvGeometry) -> Fp8Result<Self> {
            geom.validate()?;
            let arena = geom.blocks as u64 * geom.block_bytes;
            let blocks = DeviceBuf::alloc(arena as usize)?;
            // The table holds one `table_stride`-entry row per request (the CUDA entry's
            // `table[req * table_stride + logical]`), so it is the square of the stride.
            let table_bytes = geom.table_bytes() as usize;
            geom.check_table_allocation(table_bytes)?;
            let table = DeviceBuf::alloc(table_bytes)?;
            Ok(Self {
                geom,
                blocks,
                table,
                tables: KvTables::new(geom.blocks, geom.table_stride, geom.block_tokens)?,
            })
        }

        pub fn geometry(&self) -> &KvGeometry {
            &self.geom
        }
        /// # Safety
        /// Keep this actual KvDevice and its tables alive and unchanged until all
        /// native graphs retire. The engine must retain its original ownership
        /// gate before capture and every replay; these are physical aliases only.
        pub unsafe fn layer_graph_backing(&self)->Fp8Result<(&DeviceBuf,&DeviceBuf)> {
            if crate::host::CaptureGuard::active() || self.blocks.device()!=crate::host::current_device_index()
                || self.table.device()!=self.blocks.device() || !self.blocks.owns_device_storage()
                || !self.table.owns_device_storage() || self.blocks.is_pinned() || self.table.is_pinned() {
                return Err(Fp8Error::InvalidArgument("layer graph requires actual eager KV allocation parents"));
            }
            Ok((&self.blocks,&self.table))
        }


        /// Attach a request, validating the table through [`KvTables`] and uploading it.
        pub fn attach_request(&mut self, table: &[u32]) -> Fp8Result<u32> {
            let req = self.tables.attach(table)?;
            self.upload_table(req, table)?;
            Ok(req)
        }

        /// Attach a request **at a named row**: the additive per-rank bridge entry.
        ///
        /// [`KvTables::attach`] is push-only (it returns the smallest empty row), but the
        /// DP-attention bridge registers a request under its **global request id**, which
        /// is also the device table row. Naming the row needs no kernel
        /// or signature change: the row id is a host-side table offset, and the CUDA
        /// entries only reject `req >= table_stride`.
        ///
        /// The composition is exactly the two calls the gap names:
        /// [`KvTables::attach_owned`] (which names the row, refuses a busy row by name,
        /// and grows `tables` far enough to reach it) followed by
        /// [`KvDevice::upload_table`] (which writes the explicit row window of
        /// [`KvGeometry::table_row_window`] and pads the unused tail with
        /// [`PADDING_SLOT_ID`]). Later resolution is unchanged:
        /// [`KvTables::physical`] already keys on the row.
        ///
        /// Every refusal is the existing named one, reused rather than reinvented:
        /// `row >= table_stride` is `kv: request out of table range` (from
        /// `attach_owned`'s row guard, or `upload_table`'s), a busy row is
        /// `kv: the request row is not free (detach before attach_owned)`, and the table
        /// guards stay `check_request_table`'s. A stride that meets
        /// `blocks_per_request()` but violates the joint condition
        /// `table_stride >= max(blocks_per_request(), max_global_req + 1)`
        /// (`tests/p5d5_placement.rs`, G-P5D5-0b) is refused here by name at the point the
        /// global row is addressed, never silently aliased onto another request's row.
        pub fn attach_request_at(&mut self, row: u32, table: &[u32]) -> Fp8Result<()> {
            self.tables.attach_owned(row, table)?;
            self.upload_table(row, table)
        }

        /// Upload one request's block table.
        ///
        /// A pool hands out the blocks a request holds **so far**, so the table is
        /// usually shorter than `table_stride`; this entry therefore accepts `1..=
        /// table_stride` entries and fills the unused tail of the device row with
        /// [`PADDING_SLOT_ID`] ([`KvGeometry::padded_table_row`]). That choice is
        /// deliberate and load-bearing: relaxing the length alone would leave the tail
        /// holding the *previous* request's live blocks, which a kernel addressing past
        /// the request's own table would resolve silently. The sentinel is outside every
        /// block, so such an access fails the kernel's `phys >= blocks_count` check
        /// instead.
        pub fn upload_table(&mut self, req: u32, table: &[u32]) -> Fp8Result<()> {
            if req >= self.geom.table_stride {
                return Err(Fp8Error::InvalidArgument("kv: request out of table range"));
            }
            let row = self.geom.padded_table_row(table)?;
            let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            // Typed counterpart of `DeviceBuf::write`'s range assert: a table allocation
            // sized for a single row must fail here, not corrupt the arena beside it.
            let (off, len) = self.geom.table_row_window(req)?;
            if off + len > self.table.bytes() {
                return Err(Fp8Error::InvalidArgument(
                    "kv: device block table cannot hold every request's row",
                ));
            }
            self.table.write(off, &bytes).map_err(Fp8Error::from)
        }

        /// Detach a request and return its physical blocks.
        pub fn detach_request(&mut self, req: u32) -> Fp8Result<Vec<u32>> {
            self.tables.detach(req)
        }

        /// Host tiering: copy whole logical blocks out of the arena. Only the byte
        /// movement is provided here; *when* to spill belongs to the tiering policy.
        pub fn spill_blocks(&self, req: u32, logical: &[u32]) -> Fp8Result<Vec<Vec<u8>>> {
            let physical = self.tables.spill_list(req, logical)?;
            physical.into_iter().map(|p| self.read_block(p)).collect()
        }

        /// Restore blocks produced by [`KvDevice::spill_blocks`], in the same logical order.
        pub fn fill_blocks(
            &mut self,
            req: u32,
            logical: &[u32],
            payloads: &[Vec<u8>],
        ) -> Fp8Result<()> {
            if logical.len() != payloads.len() {
                return Err(Fp8Error::InvalidArgument("kv: fill expects one payload per block"));
            }
            let want = self.geom.block_bytes as usize;
            let physical = self.tables.spill_list(req, logical)?;
            for (p, payload) in physical.iter().zip(payloads) {
                if payload.len() != want {
                    return Err(Fp8Error::InvalidArgument(
                        "kv: fill payload does not match block_bytes",
                    ));
                }
                self.blocks
                    .write(*p as usize * want, payload)
                    .map_err(Fp8Error::from)?;
            }
            Ok(())
        }

        /// Write one token's packed MLA row (`k_pass`, then `k_scale`, then `k_rot`).
        ///
        /// The argument count is the packed row's shape: the three segments are separate
        /// buffers because the FP8 KV rule makes `k_scale` an addressable first-class
        /// segment (a caller that forgets it must fail loudly, which an opaque 656-byte row
        /// would hide). Grouping them into a struct would only move the same three fields
        /// one level down, so this follows the device-entry convention already used by
        /// `grouped_gemm` and `moe` rather than reshaping the API that the host FP8 path calls.
        #[allow(clippy::too_many_arguments)]
        pub fn write_mla(
            &mut self,
            stream: &Stream,
            req: u32,
            layer: u32,
            pos: u32,
            k_pass: &DeviceBuf,
            k_scale: &DeviceBuf,
            k_rot: &DeviceBuf,
        ) -> Fp8Result<()> {
            self.geom.validate()?;
            if k_pass.bytes() < self.geom.pass_bytes as usize
                || k_scale.bytes() < self.geom.scale_bytes as usize
                || k_rot.bytes() < self.geom.rot_bytes as usize
            {
                return Err(Fp8Error::InvalidArgument("kv: mla source buffers too small"));
            }
            let ret = unsafe {
                hy4f_kv_write_mla(
                    stream.as_raw(),
                    self.blocks.ptr_mut() as *mut u8,
                    self.table.ptr() as *const u32,
                    self.geom.table_stride,
                    self.geom.blocks,
                    self.geom.block_bytes,
                    self.geom.mla_region_bytes,
                    self.geom.per_token_mla,
                    self.geom.pass_bytes,
                    self.geom.scale_bytes,
                    self.geom.rot_bytes,
                    self.geom.layers,
                    self.geom.block_tokens,
                    req,
                    layer,
                    pos,
                    k_pass.ptr() as *const u8,
                    k_scale.ptr() as *const u8,
                    k_rot.ptr() as *const u8,
                )
            };
            check(ret, "hy4f_kv_write_mla").map_err(Fp8Error::from)
        }

        /// Read one token's packed MLA row back.
        #[allow(clippy::too_many_arguments)]
        pub fn read_mla(
            &self,
            stream: &Stream,
            req: u32,
            layer: u32,
            pos: u32,
            k_pass: &mut DeviceBuf,
            k_scale: &mut DeviceBuf,
            k_rot: &mut DeviceBuf,
        ) -> Fp8Result<()> {
            if k_pass.bytes() < self.geom.pass_bytes as usize
                || k_scale.bytes() < self.geom.scale_bytes as usize
                || k_rot.bytes() < self.geom.rot_bytes as usize
            {
                return Err(Fp8Error::InvalidArgument("kv: mla destination buffers too small"));
            }
            let ret = unsafe {
                hy4f_kv_read_mla(
                    stream.as_raw(),
                    self.blocks.ptr() as *const u8,
                    self.table.ptr() as *const u32,
                    self.geom.table_stride,
                    self.geom.blocks,
                    self.geom.block_bytes,
                    self.geom.mla_region_bytes,
                    self.geom.per_token_mla,
                    self.geom.pass_bytes,
                    self.geom.scale_bytes,
                    self.geom.rot_bytes,
                    self.geom.layers,
                    self.geom.block_tokens,
                    req,
                    layer,
                    pos,
                    k_pass.ptr_mut() as *mut u8,
                    k_scale.ptr_mut() as *mut u8,
                    k_rot.ptr_mut() as *mut u8,
                )
            };
            check(ret, "hy4f_kv_read_mla").map_err(Fp8Error::from)
        }

        /// Write one indexer K row (full layers only, indexed by the full-layer position).
        #[allow(clippy::too_many_arguments)]
        pub fn write_indexer_k(
            &mut self,
            stream: &Stream,
            req: u32,
            full_index: u32,
            pos: u32,
            row: &DeviceBuf,
        ) -> Fp8Result<()> {
            if full_index >= self.geom.full_layers {
                return Err(Fp8Error::InvalidArgument("kv: full layer index out of range"));
            }
            if row.bytes() < self.geom.row_bytes as usize {
                return Err(Fp8Error::InvalidArgument("kv: indexer row buffer too small"));
            }
            let ret = unsafe {
                hy4f_kv_write_indexer(
                    stream.as_raw(),
                    self.blocks.ptr_mut() as *mut u8,
                    self.table.ptr() as *const u32,
                    self.geom.table_stride,
                    self.geom.blocks,
                    self.geom.block_bytes,
                    self.geom.mla_region_bytes,
                    self.geom.row_bytes,
                    self.geom.full_layers,
                    self.geom.block_tokens,
                    req,
                    full_index,
                    pos,
                    row.ptr() as *const u8,
                )
            };
            check(ret, "hy4f_kv_write_indexer").map_err(Fp8Error::from)
        }

        /// Read one indexer K row back.
        #[allow(clippy::too_many_arguments)]
        pub fn read_indexer_k(
            &self,
            stream: &Stream,
            req: u32,
            full_index: u32,
            pos: u32,
            row: &mut DeviceBuf,
        ) -> Fp8Result<()> {
            if full_index >= self.geom.full_layers {
                return Err(Fp8Error::InvalidArgument("kv: full layer index out of range"));
            }
            if row.bytes() < self.geom.row_bytes as usize {
                return Err(Fp8Error::InvalidArgument("kv: indexer row buffer too small"));
            }
            let ret = unsafe {
                hy4f_kv_read_indexer(
                    stream.as_raw(),
                    self.blocks.ptr() as *const u8,
                    self.table.ptr() as *const u32,
                    self.geom.table_stride,
                    self.geom.blocks,
                    self.geom.block_bytes,
                    self.geom.mla_region_bytes,
                    self.geom.row_bytes,
                    self.geom.full_layers,
                    self.geom.block_tokens,
                    req,
                    full_index,
                    pos,
                    row.ptr_mut() as *mut u8,
                )
            };
            check(ret, "hy4f_kv_read_indexer").map_err(Fp8Error::from)
        }

        /// Write one token's packed MLA row with `request` and `position` read from the
        /// 16-byte decode parameter slot (E4). The captured graph bakes launch arguments,
        /// so the address-varying pair must travel as device data; this is the variant the
        /// engine's captured step uses.
        #[allow(clippy::too_many_arguments)]
        pub fn write_mla_params(
            &mut self,
            stream: &Stream,
            params: &DeviceBuf,
            layer: u32,
            k_pass: &DeviceBuf,
            k_scale: &DeviceBuf,
            k_rot: &DeviceBuf,
        ) -> Fp8Result<()> {
            self.geom.validate()?;
            if params.bytes() < crate::hy4f::decode::DECODE_PARAM_BYTES {
                return Err(Fp8Error::InvalidArgument("kv: parameter slot shorter than 16 bytes"));
            }
            if k_pass.bytes() < self.geom.pass_bytes as usize
                || k_scale.bytes() < self.geom.scale_bytes as usize
                || k_rot.bytes() < self.geom.rot_bytes as usize
            {
                return Err(Fp8Error::InvalidArgument("kv: mla source buffers too small"));
            }
            let ret = unsafe {
                hy4f_kv_write_mla_params(
                    stream.as_raw(),
                    self.blocks.ptr_mut() as *mut u8,
                    self.table.ptr() as *const u32,
                    self.geom.table_stride,
                    self.geom.blocks,
                    self.geom.block_bytes,
                    self.geom.mla_region_bytes,
                    self.geom.per_token_mla,
                    self.geom.pass_bytes,
                    self.geom.scale_bytes,
                    self.geom.rot_bytes,
                    self.geom.layers,
                    self.geom.block_tokens,
                    params.ptr() as *const u32,
                    layer,
                    k_pass.ptr() as *const u8,
                    k_scale.ptr() as *const u8,
                    k_rot.ptr() as *const u8,
                )
            };
            check(ret, "hy4f_kv_write_mla_params").map_err(Fp8Error::from)
        }

        /// Read one token's packed MLA row with `request`/`position` from the parameter
        /// slot (the read half of [`KvDevice::write_mla_params`]).
        #[allow(clippy::too_many_arguments)]
        pub fn read_mla_params(
            &self,
            stream: &Stream,
            params: &DeviceBuf,
            layer: u32,
            k_pass: &mut DeviceBuf,
            k_scale: &mut DeviceBuf,
            k_rot: &mut DeviceBuf,
        ) -> Fp8Result<()> {
            if params.bytes() < crate::hy4f::decode::DECODE_PARAM_BYTES {
                return Err(Fp8Error::InvalidArgument("kv: parameter slot shorter than 16 bytes"));
            }
            if k_pass.bytes() < self.geom.pass_bytes as usize
                || k_scale.bytes() < self.geom.scale_bytes as usize
                || k_rot.bytes() < self.geom.rot_bytes as usize
            {
                return Err(Fp8Error::InvalidArgument("kv: mla destination buffers too small"));
            }
            let ret = unsafe {
                hy4f_kv_read_mla_params(
                    stream.as_raw(),
                    self.blocks.ptr() as *const u8,
                    self.table.ptr() as *const u32,
                    self.geom.table_stride,
                    self.geom.blocks,
                    self.geom.block_bytes,
                    self.geom.mla_region_bytes,
                    self.geom.per_token_mla,
                    self.geom.pass_bytes,
                    self.geom.scale_bytes,
                    self.geom.rot_bytes,
                    self.geom.layers,
                    self.geom.block_tokens,
                    params.ptr() as *const u32,
                    layer,
                    k_pass.ptr_mut() as *mut u8,
                    k_scale.ptr_mut() as *mut u8,
                    k_rot.ptr_mut() as *mut u8,
                )
            };
            check(ret, "hy4f_kv_read_mla_params").map_err(Fp8Error::from)
        }

        /// Write one indexer K row with `request`/`position` from the parameter slot (E4).
        #[allow(clippy::too_many_arguments)]
        pub fn write_indexer_k_params(
            &mut self,
            stream: &Stream,
            params: &DeviceBuf,
            full_index: u32,
            row: &DeviceBuf,
        ) -> Fp8Result<()> {
            if full_index >= self.geom.full_layers {
                return Err(Fp8Error::InvalidArgument("kv: full layer index out of range"));
            }
            if params.bytes() < crate::hy4f::decode::DECODE_PARAM_BYTES {
                return Err(Fp8Error::InvalidArgument("kv: parameter slot shorter than 16 bytes"));
            }
            if row.bytes() < self.geom.row_bytes as usize {
                return Err(Fp8Error::InvalidArgument("kv: indexer row buffer too small"));
            }
            let ret = unsafe {
                hy4f_kv_write_indexer_params(
                    stream.as_raw(),
                    self.blocks.ptr_mut() as *mut u8,
                    self.table.ptr() as *const u32,
                    self.geom.table_stride,
                    self.geom.blocks,
                    self.geom.block_bytes,
                    self.geom.mla_region_bytes,
                    self.geom.row_bytes,
                    self.geom.full_layers,
                    self.geom.block_tokens,
                    params.ptr() as *const u32,
                    full_index,
                    row.ptr() as *const u8,
                )
            };
            check(ret, "hy4f_kv_write_indexer_params").map_err(Fp8Error::from)
        }


        /// Read all visible indexer rows into a fixed 128-row BF16-derived history frame.
        ///
        /// # Safety
        /// A graph caller must retain the real cache and every buffer until graph retirement.
        pub unsafe fn read_indexer_history_bf16(
            &self, stream: &Stream, params: &DeviceBuf, full_index: u32, current: &DeviceBuf,
            output: &mut DeviceBuf, invalid: &mut DeviceBuf,
        ) -> Fp8Result<()> {
            let owner = crate::host::current_device_index();
            if self.geom.block_tokens != 128 || self.geom.row_bytes != 260
                || full_index >= self.geom.full_layers || self.geom.table_stride == 0
                || params.bytes() != 16 || current.bytes() != 128 * 4
                || output.bytes() != 128 * 128 * 4 || invalid.bytes() != 4
                || [&self.blocks, &self.table, params, current, output, invalid]
                    .iter().any(|buffer| buffer.device() != owner)
            {
                return Err(Fp8Error::InvalidArgument("invalid native indexer history frame"));
            }
            unsafe extern "C" {
                fn hy4f_kv_indexer_history_bf16(
                    stream: *mut core::ffi::c_void, blocks: *const u8, table: *const u32,
                    blocks_count: u32, block_bytes: u64, mla_region_bytes: u64,
                    full_layers: u32, full_index: u32, params: *const u32,
                    current: *const f32, output: *mut f32, invalid: *mut u32,
                ) -> i32;
            }
            let rc = unsafe {
                hy4f_kv_indexer_history_bf16(
                    stream.as_raw(), self.blocks.ptr().cast(), self.table.ptr().cast(),
                    self.geom.blocks, self.geom.block_bytes, self.geom.mla_region_bytes,
                    self.geom.full_layers, full_index, params.ptr().cast(), current.ptr().cast(),
                    output.ptr_mut().cast(), invalid.ptr_mut().cast(),
                )
            };
            check(rc, "hy4f_kv_indexer_history_bf16").map_err(Fp8Error::from)
        }

        /// Copy one whole physical block back for a byte-for-byte comparison.
        pub fn read_block(&self, physical: u32) -> Fp8Result<Vec<u8>> {
            if physical >= self.geom.blocks {
                return Err(Fp8Error::InvalidArgument("kv: physical block out of range"));
            }
            let len = self.geom.block_bytes as usize;
            let mut out = vec![0u8; len];
            self.blocks.read(physical as usize * len, &mut out)?;
            Ok(out)
        }
    }
}

#[cfg(hy4f_no_cuda)]
mod device_stub {
    use super::*;

    /// Declarations-only build: the device KV arena cannot be allocated and says so.
    pub struct KvDevice {
        geom: KvGeometry,
    }

    impl KvDevice {
        pub fn new(geom: KvGeometry) -> Fp8Result<Self> {
            geom.validate()?;
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        pub fn geometry(&self) -> &KvGeometry {
            &self.geom
        }
        /// # Safety
        /// As the CUDA twin's: keep this KvDevice and its tables alive and unchanged until every native graph
        /// retires. No physical backing exists in a stub, which always refuses.
        pub unsafe fn layer_graph_backing(&self)->Fp8Result<(&DeviceBuf,&DeviceBuf)> {
            Err(Fp8Error::Unsupported("layer graph KV backing requires a CUDA build"))
        }


        #[allow(clippy::too_many_arguments)]
        pub fn attach_request(&mut self, _table: &[u32]) -> Fp8Result<u32> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        /// See the CUDA twin. The declarations-only build refuses before any host
        /// bookkeeping, exactly like `attach_request`.
        pub fn attach_request_at(&mut self, _row: u32, _table: &[u32]) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn upload_table(&mut self, _req: u32, _table: &[u32]) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        pub fn detach_request(&mut self, _req: u32) -> Fp8Result<Vec<u32>> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        pub fn spill_blocks(&self, _req: u32, _logical: &[u32]) -> Fp8Result<Vec<Vec<u8>>> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        pub fn fill_blocks(
            &mut self,
            _req: u32,
            _logical: &[u32],
            _payloads: &[Vec<u8>],
        ) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn write_mla(
            &mut self,
            _stream: &Stream,
            _req: u32,
            _layer: u32,
            _pos: u32,
            _k_pass: &DeviceBuf,
            _k_scale: &DeviceBuf,
            _k_rot: &DeviceBuf,
        ) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn read_mla(
            &self,
            _stream: &Stream,
            _req: u32,
            _layer: u32,
            _pos: u32,
            _k_pass: &mut DeviceBuf,
            _k_scale: &mut DeviceBuf,
            _k_rot: &mut DeviceBuf,
        ) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn write_indexer_k(
            &mut self,
            _stream: &Stream,
            _req: u32,
            _full_index: u32,
            _pos: u32,
            _row: &DeviceBuf,
        ) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn read_indexer_k(
            &self,
            _stream: &Stream,
            _req: u32,
            _full_index: u32,
            _pos: u32,
            _row: &mut DeviceBuf,
        ) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        pub fn read_block(&self, _physical: u32) -> Fp8Result<Vec<u8>> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        /// See the CUDA twin.
        #[allow(clippy::too_many_arguments)]
        pub fn write_mla_params(
            &mut self,
            _stream: &Stream,
            _params: &DeviceBuf,
            _layer: u32,
            _k_pass: &DeviceBuf,
            _k_scale: &DeviceBuf,
            _k_rot: &DeviceBuf,
        ) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        /// See the CUDA twin.
        #[allow(clippy::too_many_arguments)]
        pub fn read_mla_params(
            &self,
            _stream: &Stream,
            _params: &DeviceBuf,
            _layer: u32,
            _k_pass: &mut DeviceBuf,
            _k_scale: &mut DeviceBuf,
            _k_rot: &mut DeviceBuf,
        ) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }

        /// See the CUDA twin.
        #[allow(clippy::too_many_arguments)]
        pub fn write_indexer_k_params(
            &mut self,
            _stream: &Stream,
            _params: &DeviceBuf,
            _full_index: u32,
            _row: &DeviceBuf,
        ) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device KV requires a CUDA build"))
        }
        /// # Safety
        /// See the CUDA entry's buffer lifetime contract.
        pub unsafe fn read_indexer_history_bf16(
            &self, _stream: &Stream, _params: &DeviceBuf, _full_index: u32, _current: &DeviceBuf,
            _output: &mut DeviceBuf, _invalid: &mut DeviceBuf,
        ) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device indexer history requires CUDA"))
        }

    }
}

#[cfg(not(hy4f_no_cuda))]
pub use device::KvDevice;
#[cfg(hy4f_no_cuda)]
pub use device_stub::KvDevice;
