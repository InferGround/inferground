//! KV management: layout, capacity, paging and the host twin of the cache.
//!
//! Contract:
//!
//! * the MLA cache stores the **compressed latents** per token per layer in the upstream
//!   `fp8_ds_mla` packed row: `k_pass[512]` e4m3 NoPE + `scale[16]` (4 x f32, one per
//!   128-wide block) + `k_rot[128]` (64 x bf16, "not quantized for accuracy") --
//!   **656 B in FP8**; BF16 keeps the same three segments unquantized:
//!   1024 + 0 + 128 = 1152 B (`tf:408-409` writes them, `tf:362-379`/`:413` expands
//!   them). The earlier 576 B layout quantized the RoPE slice and had no scale slot at
//!   all;
//! * the indexer keeps its **own** K cache, one row per token per **full** layer
//!   (`tf:236-237` keys it by layer index): 132 B in FP8 (128 e4m3 + one f32 UE8M0
//!   scale), 260 B in BF16 -- 21 buffers, never merged;
//! * memory is handed out in **128-token blocks** and a request owns a block table
//!   (logical -> physical), which is what makes the host tiering interface in
//!   [`KvHost::spill_blocks`] / [`KvHost::fill_blocks`] meaningful.
//!
//! Each block payload is self-contained so that a block can be spilled and restored on its
//! own:
//!
//! ```text
//! block = [ MLA region                            ][ indexer region                       ]
//!           block_tokens * layers * mla_bytes        block_tokens * full_layers * row_bytes
//! ```
//!
//! where one MLA row is the packed `pass || scale || rot` row above (656 B in FP8,
//! 1152 B in BF16) and `row_bytes` is one indexer K row (132 B / 260 B).
//!
//! Everything here is the host twin: the device entry points land in a later step and
//! must reproduce these byte layouts exactly.

use hy4f_kernels::kv_dev::{KvGeometry, KvTables};

use crate::Error;

/// The cache dtype. The default is FP8 (as vLLM and SGLang serve it).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KvDtype {
    /// e4m3 NoPE latents with f32 per-128 block scales; the RoPE slice stays bf16.
    Fp8E4M3,
    /// bf16 latents/keys.
    Bf16,
}

impl KvDtype {
    /// Bytes per token per layer of the packed MLA row (`pass || scale || rot`).
    pub const fn mla_bytes(self) -> u32 {
        match self {
            KvDtype::Fp8E4M3 => 656,
            KvDtype::Bf16 => 1152,
        }
    }

    /// Bytes of `k_pass`, the 512-wide NoPE latent.
    pub const fn k_pass_bytes(self) -> u32 {
        match self {
            KvDtype::Fp8E4M3 => 512,
            KvDtype::Bf16 => 1024,
        }
    }

    /// Bytes of the NoPE block scales: 4 x f32, one per 128-wide block, in FP8 only.
    pub const fn mla_scale_bytes(self) -> u32 {
        match self {
            KvDtype::Fp8E4M3 => 16,
            KvDtype::Bf16 => 0,
        }
    }

    /// Bytes of `k_rot`, the 64-wide RoPE slice -- bf16 in both dtypes (never quantized).
    pub const fn k_rot_bytes(self) -> u32 {
        match self {
            KvDtype::Fp8E4M3 => 128,
            KvDtype::Bf16 => 128,
        }
    }

    /// Bytes of one indexer K row: 128 keys plus the f32 block scale.
    pub const fn indexer_row_bytes(self) -> u32 {
        match self {
            KvDtype::Fp8E4M3 => 132,
            KvDtype::Bf16 => 260,
        }
    }
}

/// Per-token byte budget, broken down the way the plan and Phase 0 quote it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KvBytes {
    /// MLA latents over all layers.
    pub mla: u64,
    /// Indexer K rows over the full layers only.
    pub indexer: u64,
    /// `mla + indexer`.
    pub total: u64,
}

/// Cache geometry. `full_layers` must be the config's `indexer_types` full set.
#[derive(Clone, Debug)]
pub struct KvConfig {
    pub layers: u32,
    pub full_layers: Vec<u16>,
    pub block_tokens: u32,
    pub max_tokens: u32,
    pub dtype: KvDtype,
}

impl KvConfig {
    /// Validate the geometry. Every rejection is a loud, typed error.
    pub fn validate(&self) -> Result<(), Error> {
        if self.layers == 0 {
            return Err(Error::new("kv: layers must be non-zero"));
        }
        if self.full_layers.is_empty() {
            return Err(Error::new("kv: at least one full layer is required"));
        }
        let mut seen = vec![false; self.layers as usize];
        for &l in &self.full_layers {
            if l as u32 >= self.layers {
                return Err(Error::new(format!(
                    "kv: full layer {l} is out of range for {} layers",
                    self.layers
                )));
            }
            if seen[l as usize] {
                return Err(Error::new(format!("kv: full layer {l} listed twice")));
            }
            seen[l as usize] = true;
        }
        if self.block_tokens == 0 {
            return Err(Error::new("kv: block_tokens must be non-zero"));
        }
        if self.max_tokens < self.block_tokens {
            return Err(Error::new("kv: max_tokens must cover at least one block"));
        }
        if !self.block_tokens.is_multiple_of(128) {
            return Err(Error::new("kv: block_tokens must be a multiple of 128"));
        }
        Ok(())
    }

    /// Blocks needed to serve `max_tokens` for one request.
    pub fn blocks_per_request(&self) -> u32 {
        self.max_tokens.div_ceil(self.block_tokens)
    }

    /// Indexer-K positions the arena must address: the trunk's full-layer set plus
    /// `reserved` dedicated positions appended after it.
    ///
    /// The MTP head's layer-78 indexer-K slot is not a trunk position: it is
    /// `full_layers.len()`, the first position after the trunk's set, so the arena must
    /// address one more row than the trunk set carries. `reserved` is that count
    /// (`1` for the single head slot, `0` for every trunk-only arena).
    pub fn indexer_positions(&self, reserved: u32) -> u32 {
        self.full_layers.len() as u32 + reserved
    }

    /// Size of one block payload in bytes.
    pub fn block_bytes(&self) -> u64 {
        self.block_bytes_reserving(0)
    }

    /// Size of one block payload with `reserved` extra indexer-K positions.
    ///
    /// The MLA region is unchanged; the indexer region grows by `reserved` rows per
    /// token, because the head's dedicated slot must have physical room or the write
    /// would fall outside the block.
    pub fn block_bytes_reserving(&self, reserved: u32) -> u64 {
        let mla = self.block_tokens as u64 * self.layers as u64 * self.dtype.mla_bytes() as u64;
        let idx = self.block_tokens as u64
            * self.indexer_positions(reserved) as u64
            * self.dtype.indexer_row_bytes() as u64;
        mla + idx
    }

    /// Per-token bytes, the number the plan quotes (FP8 53940 B, BF16 95316 B).
    pub fn per_token_bytes(&self) -> KvBytes {
        let mla = self.layers as u64 * self.dtype.mla_bytes() as u64;
        let indexer = self.full_layers.len() as u64 * self.dtype.indexer_row_bytes() as u64;
        KvBytes {
            mla,
            indexer,
            total: mla + indexer,
        }
    }

    /// Capacity of `blocks` physical blocks: how many tokens one request can address and
    /// how many bytes that costs.
    pub fn capacity(&self, blocks: u32) -> Result<KvCapacity, Error> {
        self.validate()?;
        let need = self.blocks_per_request();
        if blocks < need {
            return Err(Error::new(format!(
                "kv: {blocks} blocks cannot cover max_tokens={} (needs {need})",
                self.max_tokens
            )));
        }
        Ok(KvCapacity {
            blocks,
            tokens: blocks * self.block_tokens,
            bytes: blocks as u64 * self.block_bytes(),
        })
    }

    /// Length of the MLA region inside one block (public for the device entry).
    pub fn mla_region_bytes(&self) -> u64 {
        self.block_tokens as u64 * self.layers as u64 * self.dtype.mla_bytes() as u64
    }

    /// Byte geometry for the device arena: `physical_blocks` block payloads and
    /// a per-request table of `table_stride` entries. The kernel entry consumes only these
    /// numbers, so the model-level policy stays here.
    pub fn geometry(&self, physical_blocks: u32, table_stride: u32) -> Result<KvGeometry, Error> {
        self.geometry_reserving(physical_blocks, table_stride, 0)
    }

    /// Byte geometry for the device arena with `reserved` extra indexer-K positions
    /// appended after the trunk's full-layer set.
    ///
    /// This is the entrance the layer-78 MTP head's arena uses: the head's slot is
    /// `full_layers.len()`, so the geometry must address `full_layers.len() + reserved`
    /// rows while the stored trunk set (and therefore every trunk cache address) stays
    /// untouched. A `reserved == 0` call is byte-identical to [`Self::geometry`].
    pub fn geometry_reserving(
        &self,
        physical_blocks: u32,
        table_stride: u32,
        reserved: u32,
    ) -> Result<KvGeometry, Error> {
        self.validate()?;
        if physical_blocks == 0 {
            return Err(Error::new("kv: the device arena needs at least one block"));
        }
        if table_stride < self.blocks_per_request() {
            return Err(Error::new(format!(
                "kv: a block table of {table_stride} entries cannot cover max_tokens={}",
                self.max_tokens
            )));
        }
        let geom = KvGeometry {
            blocks: physical_blocks,
            table_stride,
            block_bytes: self.block_bytes_reserving(reserved),
            mla_region_bytes: self.mla_region_bytes(),
            per_token_mla: self.dtype.mla_bytes(),
            pass_bytes: self.dtype.k_pass_bytes(),
            scale_bytes: self.dtype.mla_scale_bytes(),
            rot_bytes: self.dtype.k_rot_bytes(),
            row_bytes: self.dtype.indexer_row_bytes(),
            layers: self.layers,
            block_tokens: self.block_tokens,
            full_layers: self.indexer_positions(reserved),
        };
        geom.validate()
            .map_err(|e| Error::new(format!("kv: geometry refused: {e}")))?;
        Ok(geom)
    }
}

/// What a given number of blocks can hold.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KvCapacity {
    pub blocks: u32,
    pub tokens: u32,
    pub bytes: u64,
}

/// Host twin of the KV cache: physical block payloads plus one block table per request.
#[derive(Clone, Debug)]
pub struct KvHost {
    cfg: KvConfig,
    blocks: Vec<Vec<u8>>,
    /// Logical -> physical bookkeeping, shared with the device arena (`KvTables`) so the
    /// two paths cannot drift apart.
    tables: KvTables,
}

impl KvHost {
    /// Allocate `blocks` physical blocks. The block table of each request is attached with
    /// [`KvHost::attach_request`].
    pub fn new(cfg: KvConfig) -> Result<Self, Error> {
        cfg.validate()?;
        Self::with_blocks(cfg, 0)
    }

    /// Allocate a fixed number of physical blocks.
    pub fn with_blocks(cfg: KvConfig, blocks: u32) -> Result<Self, Error> {
        cfg.validate()?;
        let payload = cfg.block_bytes() as usize;
        let tables = KvTables::new(
            blocks.max(1),
            cfg.blocks_per_request().max(1),
            cfg.block_tokens,
        )
        .map_err(|e| Error::new(format!("kv: {e}")))?;
        Ok(KvHost {
            cfg,
            blocks: (0..blocks).map(|_| vec![0u8; payload]).collect(),
            tables,
        })
    }

    pub fn config(&self) -> &KvConfig {
        &self.cfg
    }

    pub fn physical_blocks(&self) -> u32 {
        self.blocks.len() as u32
    }

    /// The logical -> physical block table this arena resolves through. It is the same
    /// [`KvTables`] the device arena uses, so a reader (for example the device draft
    /// step's slot accounting) resolves positions through the one path and cannot drift
    /// from the bytes.
    pub fn tables(&self) -> &KvTables {
        &self.tables
    }

    /// Attach a request whose logical blocks map to the given physical blocks, in order.
    /// Returns the request id. The guards (live blocks, no physical block twice, at most
    /// one table per request) live in [`KvTables`], shared with the device path.
    ///
    /// Behaviour change for the MTP device step: the id is the **smallest empty table row**, not
    /// a monotonic counter, so a row a [`KvHost::detach_request`] cleared is handed to the
    /// next request. Callers must use the returned id; the device block table only holds
    /// `blocks_per_request()` rows, which is why the row has to be recycled.
    pub fn attach_request(&mut self, table: Vec<u32>) -> Result<u32, Error> {
        if self.blocks.is_empty() {
            return Err(Error::new("kv: no physical block is allocated"));
        }
        self.tables
            .attach(&table)
            .map_err(|e| Error::new(format!("kv: {e}")))
    }

    /// Register a request **at the pool's slot/row**: `slot` is the request slot the pool
    /// (`BlockPool`) picked, after its `owned[slot].blocks` cross-request check. The
    /// block-table layer re-runs only its own two guards (live entries, no physical block
    /// twice in one request); the generation stays in the pool.
    pub fn attach_owned(&mut self, slot: u32, blocks: &[u32]) -> Result<u32, Error> {
        if self.blocks.is_empty() {
            return Err(Error::new("kv: no physical block is allocated"));
        }
        self.tables
            .attach_owned(slot, blocks)
            .map_err(|e| Error::new(format!("kv: {e}")))
    }

    /// Drop a request and return its blocks to the free pool (they are only unbounded, not
    /// freed: `with_blocks` owns the pool). The row becomes the next reuse candidate.
    pub fn detach_request(&mut self, req: u32) -> Result<Vec<u32>, Error> {
        self.tables
            .detach(req)
            .map_err(|e| Error::new(format!("kv: {e}")))
    }

    fn physical_offset(&self, req: u32, pos: u32) -> Result<(usize, usize), Error> {
        if pos >= self.cfg.max_tokens {
            return Err(Error::new(format!(
                "kv: position {pos} exceeds max_tokens={}",
                self.cfg.max_tokens
            )));
        }
        let physical = self
            .tables
            .physical(req, pos)
            .map_err(|e| Error::new(format!("kv: {e}")))? as usize;
        Ok((physical, (pos % self.cfg.block_tokens) as usize))
    }

    /// Byte range of one layer's MLA latents inside a block.
    fn mla_range(&self, layer: u32, within: usize) -> Result<(usize, usize), Error> {
        if layer >= self.cfg.layers {
            return Err(Error::new(format!("kv: layer {layer} out of range")));
        }
        let per_token = self.cfg.dtype.mla_bytes() as usize;
        let start = (within * self.cfg.layers as usize + layer as usize) * per_token;
        Ok((start, start + per_token))
    }

    /// Position of `layer` inside the config's full-layer list.
    fn full_index(&self, layer: u16) -> Result<usize, Error> {
        self.cfg
            .full_layers
            .iter()
            .position(|&l| l == layer)
            .ok_or_else(|| Error::new(format!("kv: layer {layer} has no indexer cache")))
    }

    /// Byte range of one indexer K row inside a block.
    fn indexer_range(&self, layer: u16, within: usize) -> Result<(usize, usize), Error> {
        let fi = self.full_index(layer)?;
        let row = self.cfg.dtype.indexer_row_bytes() as usize;
        let base = self.cfg.mla_region_bytes() as usize;
        let start = base + (within * self.cfg.full_layers.len() + fi) * row;
        Ok((start, start + row))
    }

    /// Write one token's packed MLA row: `k_pass` then `k_scale` then `k_rot`.
    ///
    /// `k_scale` is the NoPE block scales (`mla_scale_bytes()`: 16 B in FP8, empty in
    /// BF16). It is a separate argument on purpose: an earlier layout had no slot for it
    /// at all, so a caller could not have supplied one even by mistake (before FP8 KV landed).
    pub fn write_mla(
        &mut self,
        req: u32,
        layer: u32,
        pos: u32,
        k_pass: &[u8],
        k_scale: &[u8],
        k_rot: &[u8],
    ) -> Result<(), Error> {
        let (pass_b, scale_b, rot_b) = (
            self.cfg.dtype.k_pass_bytes() as usize,
            self.cfg.dtype.mla_scale_bytes() as usize,
            self.cfg.dtype.k_rot_bytes() as usize,
        );
        if k_pass.len() != pass_b || k_scale.len() != scale_b || k_rot.len() != rot_b {
            return Err(Error::new(format!(
                "kv: mla write expects {pass_b}+{scale_b}+{rot_b} bytes, got {}+{}+{}",
                k_pass.len(),
                k_scale.len(),
                k_rot.len()
            )));
        }
        let (physical, within) = self.physical_offset(req, pos)?;
        let (start, _) = self.mla_range(layer, within)?;
        let block = &mut self.blocks[physical];
        block[start..start + pass_b].copy_from_slice(k_pass);
        block[start + pass_b..start + pass_b + scale_b].copy_from_slice(k_scale);
        block[start + pass_b + scale_b..start + pass_b + scale_b + rot_b].copy_from_slice(k_rot);
        Ok(())
    }

    /// Read one token's packed MLA row back into `pass || scale || rot`.
    pub fn read_mla(
        &self,
        req: u32,
        layer: u32,
        pos: u32,
        k_pass: &mut [u8],
        k_scale: &mut [u8],
        k_rot: &mut [u8],
    ) -> Result<(), Error> {
        let (pass_b, scale_b, rot_b) = (
            self.cfg.dtype.k_pass_bytes() as usize,
            self.cfg.dtype.mla_scale_bytes() as usize,
            self.cfg.dtype.k_rot_bytes() as usize,
        );
        if k_pass.len() != pass_b || k_scale.len() != scale_b || k_rot.len() != rot_b {
            return Err(Error::new("kv: mla read buffer has the wrong size"));
        }
        let (physical, within) = self.physical_offset(req, pos)?;
        let (start, _) = self.mla_range(layer, within)?;
        let block = &self.blocks[physical];
        k_pass.copy_from_slice(&block[start..start + pass_b]);
        k_scale.copy_from_slice(&block[start + pass_b..start + pass_b + scale_b]);
        k_rot.copy_from_slice(&block[start + pass_b + scale_b..start + pass_b + scale_b + rot_b]);
        Ok(())
    }

    /// Write one indexer K row (full layers only).
    pub fn write_indexer_k(
        &mut self,
        req: u32,
        layer: u16,
        pos: u32,
        row: &[u8],
    ) -> Result<(), Error> {
        let want = self.cfg.dtype.indexer_row_bytes() as usize;
        if row.len() != want {
            return Err(Error::new(format!(
                "kv: indexer row expects {want} bytes, got {}",
                row.len()
            )));
        }
        let (physical, within) = self.physical_offset(req, pos)?;
        let (start, end) = self.indexer_range(layer, within)?;
        self.blocks[physical][start..end].copy_from_slice(row);
        Ok(())
    }

    /// Read one indexer K row (full layers only).
    pub fn read_indexer_k(
        &self,
        req: u32,
        layer: u16,
        pos: u32,
        row: &mut [u8],
    ) -> Result<(), Error> {
        let want = self.cfg.dtype.indexer_row_bytes() as usize;
        if row.len() != want {
            return Err(Error::new("kv: indexer row buffer has the wrong size"));
        }
        let (physical, within) = self.physical_offset(req, pos)?;
        let (start, end) = self.indexer_range(layer, within)?;
        row.copy_from_slice(&self.blocks[physical][start..end]);
        Ok(())
    }

    /// Host-tiering interface: copy whole logical blocks out. The policy that
    /// decides *when* to spill belongs to the tiering layer; this call only guarantees
    /// that the bytes come back unchanged.
    pub fn spill_blocks(&mut self, req: u32, logical: &[u32]) -> Result<Vec<Vec<u8>>, Error> {
        let physical = self
            .tables
            .spill_list(req, logical)
            .map_err(|e| Error::new(format!("kv: {e}")))?;
        Ok(physical
            .into_iter()
            .map(|p| self.blocks[p as usize].clone())
            .collect())
    }

    /// Restore blocks produced by [`KvHost::spill_blocks`], in the same logical order.
    pub fn fill_blocks(
        &mut self,
        req: u32,
        logical: &[u32],
        payloads: &[Vec<u8>],
    ) -> Result<(), Error> {
        if logical.len() != payloads.len() {
            return Err(Error::new("kv: fill expects one payload per logical block"));
        }
        let want = self.cfg.block_bytes() as usize;
        let physical = self
            .tables
            .spill_list(req, logical)
            .map_err(|e| Error::new(format!("kv: {e}")))?;
        for (p, payload) in physical.iter().zip(payloads) {
            if payload.len() != want {
                return Err(Error::new(format!(
                    "kv: payload does not match block_bytes ({want})"
                )));
            }
            self.blocks[*p as usize].copy_from_slice(payload);
        }
        Ok(())
    }

    /// Raw block bytes, for equality checks in tests and lanes.
    pub fn block_bytes(&self, physical: u32) -> Result<&[u8], Error> {
        self.blocks
            .get(physical as usize)
            .map(|b| b.as_slice())
            .ok_or_else(|| Error::new(format!("kv: physical block {physical} is not allocated")))
    }
}
