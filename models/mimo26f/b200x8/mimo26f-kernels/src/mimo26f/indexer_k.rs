//! The indexer K cache row layout.
//!
//! One row is **132 bytes**: 128 e4m3 values followed by a 4-byte little-endian
//! f32 that holds an **exponent-only (UE8M0)** scale. Width comes from vLLM
//! (`models/deepseek_v32/attention.py:96-97`:
//! `head_dim + head_dim // quant_block_size * 4`, `dtype=torch.uint8`, with
//! `scale_fmt="ue8m0"` and `quant_block_size=128` at `:90-91`).
//!
//! The quantisation itself is not re-implemented here: a row is one 128-element
//! block, i.e. exactly the FP8 activation quantiser with `cols = 128` and
//! `Fp8ScaleFmt::Ue8m0`. That keeps a single
//! implementation of the scale rule and inherits its bit-exactness evidence.
//!
//! Only the 21 `full` layers carry an indexer K cache; shared layers reuse the
//! previous full layer's top-k and store no K. The layer set is read straight from
//! `config.indexer_types` -- never derived from `index_topk_freq/offset`, which the
//! Phase 1 analysis showed degenerates to "all 78 layers are full".

use super::act_quant::act_quant_dynamic_host;
use super::dequant::e4m3_to_f32;
use super::fp8_layout::FP8_E4M3_MAX;
use super::{Fp8Error, Fp8Result, Fp8ScaleFmt};

/// `index_head_dim`: the number of elements in one indexer K row.
pub const INDEXER_K_DIM: u32 = 128;
/// Payload bytes (one e4m3 per element).
pub const INDEXER_K_PAYLOAD_BYTES: usize = INDEXER_K_DIM as usize;
/// Scale bytes: one f32 per 128-element block.
pub const INDEXER_K_SCALE_BYTES: usize = 4;
/// Full row width, the number the cache is sized with.
pub const INDEXER_K_ROW_BYTES: usize = INDEXER_K_PAYLOAD_BYTES + INDEXER_K_SCALE_BYTES;

/// Offsets inside a row.
pub const INDEXER_K_PAYLOAD_OFFSET: usize = 0;
pub const INDEXER_K_SCALE_OFFSET: usize = INDEXER_K_PAYLOAD_BYTES;

/// The full-layer set of the official checkpoint (21 layers), for validation.
pub const FULL_LAYER_COUNT: usize = 21;

/// Encode one `k_norm` output row into a cache row.
///
/// `k` must be exactly [`INDEXER_K_DIM`] finite f32 values and `row` at least
/// [`INDEXER_K_ROW_BYTES`] long; the returned scale is also written into the row.
pub fn encode_row(k: &[f32], row: &mut [u8]) -> Fp8Result<f32> {
    if k.len() != INDEXER_K_DIM as usize {
        return Err(Fp8Error::InvalidArgument(
            "indexer K row must be exactly index_head_dim = 128 values",
        ));
    }
    if row.len() < INDEXER_K_ROW_BYTES {
        return Err(Fp8Error::InvalidArgument(
            "indexer K row buffer shorter than 132 bytes",
        ));
    }
    // The activation quantiser takes bf16 input; narrow exactly once, then quantise. The
    // bf16 step is the engine's activation dtype, so this is the same path the
    // activation quantiser is already judged on.
    let bf16: Vec<u16> = k
        .iter()
        .map(|&v| super::dequant::f32_to_bf16_rne(v))
        .collect();
    let mut payload = vec![0u8; INDEXER_K_DIM as usize];
    let mut scale = [0.0f32; 1];
    act_quant_dynamic_host(
        &bf16,
        &mut payload,
        &mut scale,
        1,
        INDEXER_K_DIM,
        Fp8ScaleFmt::Ue8m0,
    )?;
    // Writer half of the zero-scale contract (see `writer_scale_is_consistent`).
    writer_scale_is_consistent(&payload, scale[0])?;
    row[INDEXER_K_PAYLOAD_OFFSET..INDEXER_K_PAYLOAD_OFFSET + INDEXER_K_PAYLOAD_BYTES]
        .copy_from_slice(&payload);
    row[INDEXER_K_SCALE_OFFSET..INDEXER_K_SCALE_OFFSET + INDEXER_K_SCALE_BYTES]
        .copy_from_slice(&scale[0].to_le_bytes());
    Ok(scale[0])
}

/// The writer half of the zero-scale contract, the partner of [`row_scale`].
///
/// A *reader-only* rejection of `scale == 0.0` would refuse legitimate writes: a
/// dynamic quantiser may emit a zero scale for an all-zero block. The two halves
/// therefore have to change together, which is the design decision on the zero-scale risk:
///
///   * [`row_scale`] refuses a zero scale (a zero scale decodes a whole row to
///     zero, which is never a valid UE8M0 row), and
///   * the writer refuses a *non-zero* payload carrying a zero scale.
///
/// The predicate masks the sign bit, so the negative-zero code of either format
/// (`0x80` in e4m3, `0x8000` in bf16) counts as a zero payload.
pub fn writer_scale_is_consistent(payload: &[u8], scale: f32) -> Fp8Result<()> {
    let payload_nonzero = payload.iter().any(|&b| b & 0x7F != 0);
    if payload_nonzero && scale == 0.0 {
        return Err(Fp8Error::InvalidArgument(
            "indexer K writer emitted a zero scale for a non-zero payload",
        ));
    }
    Ok(())
}

/// The scale stored in a row, with the UE8M0 property asserted.
///
/// A zero scale is refused: it is not a legal UE8M0 exponent and it makes
/// [`decode_row`] return an all-zero row, which is indistinguishable from a row
/// that was never written. The writer guarantees the complementary direction via
/// [`writer_scale_is_consistent`].
pub fn row_scale(row: &[u8]) -> Fp8Result<f32> {
    if row.len() < INDEXER_K_ROW_BYTES {
        return Err(Fp8Error::InvalidArgument(
            "indexer K row buffer shorter than 132 bytes",
        ));
    }
    let mut bytes = [0u8; 4];
    bytes.copy_from_slice(&row[INDEXER_K_SCALE_OFFSET..INDEXER_K_SCALE_OFFSET + 4]);
    let scale = f32::from_le_bytes(bytes);
    if !scale.is_finite() || scale < 0.0 {
        return Err(Fp8Error::InvalidArgument("indexer K scale is not a finite magnitude"));
    }
    if scale == 0.0 {
        return Err(Fp8Error::InvalidArgument(
            "indexer K scale must be a non-zero power of two (UE8M0); a zero scale decodes the row to zero",
        ));
    }
    if scale.to_bits() & 0x007F_FFFF != 0 {
        return Err(Fp8Error::InvalidArgument(
            "indexer K scale must be a power of two (UE8M0)",
        ));
    }
    Ok(scale)
}

/// Decode a row back to f32 (`e4m3 * scale`), i.e. the values an indexer kernel
/// would score against.
pub fn decode_row(row: &[u8], out: &mut [f32]) -> Fp8Result<()> {
    let scale = row_scale(row)?;
    if out.len() < INDEXER_K_DIM as usize {
        return Err(Fp8Error::InvalidArgument("decode destination shorter than 128"));
    }
    for (i, slot) in out.iter_mut().enumerate().take(INDEXER_K_DIM as usize) {
        *slot = e4m3_to_f32(row[INDEXER_K_PAYLOAD_OFFSET + i]) * scale;
    }
    Ok(())
}

/// Byte offset of the row for `token` inside one layer's cache.
pub fn row_offset(token: u64) -> u64 {
    token * INDEXER_K_ROW_BYTES as u64
}

/// Refuse a layer set that is not exactly the official `full` layers.
///
/// The expected set is passed in (it comes from `config.indexer_types`) and
/// compared as a multiset-free membership check: every given layer must be in the
/// expected set, and every expected layer must be given.
pub fn validate_layers(layers: &[u16], expected_full: &[u16]) -> Fp8Result<()> {
    if expected_full.len() != FULL_LAYER_COUNT {
        return Err(Fp8Error::InvalidArgument(
            "expected full-layer set must have exactly 21 layers",
        ));
    }
    for layer in layers {
        if !expected_full.contains(layer) {
            return Err(Fp8Error::Unsupported(
                "an indexer K cache was requested for a shared (non-full) layer",
            ));
        }
    }
    for layer in expected_full {
        if !layers.contains(layer) {
            return Err(Fp8Error::InvalidArgument(
                "the indexer K cache set is missing a full layer",
            ));
        }
    }
    Ok(())
}

/// Upper bound of one element's dequantized magnitude, for callers that size
/// scratch space (the same 448 the format guarantees).
pub const INDEXER_K_MAX_MAGNITUDE: f32 = FP8_E4M3_MAX;

// ---------------------------------------------------------------------------
// BF16 arena rows
// ---------------------------------------------------------------------------
//
// The row above is the **FP8** encoding (vLLM's indexer K cache is FP8 by
// design). A BF16 KV arena (the first pass) sizes its indexer rows as
// `index_head_dim` bf16 values plus the same 4-byte scale slot -- 260 B, which is
// the number the KV capacity ledger uses. The BF16 payload is *not* quantized, so
// the slot holds exactly 1.0 and the decoder asserts it: keeping the slot is what
// gives the two arenas one row arithmetic, and asserting its value is what stops a
// reader from silently applying a scale to unquantized data.

/// Payload bytes of a BF16 row: `index_head_dim` bf16 values.
pub const INDEXER_K_BF16_PAYLOAD_BYTES: usize = INDEXER_K_DIM as usize * 2;
/// Full width of a BF16 row: payload plus the f32 scale slot.
pub const INDEXER_K_BF16_ROW_BYTES: usize =
    INDEXER_K_BF16_PAYLOAD_BYTES + INDEXER_K_SCALE_BYTES;
/// The only scale a BF16 row carries (its payload is exact).
pub const INDEXER_K_BF16_SCALE: f32 = 1.0;

/// Encode one row into a BF16-arena cache row (128 bf16 + `1.0f32`).
pub fn encode_row_bf16(k: &[f32], row: &mut [u8]) -> Fp8Result<f32> {
    if k.len() != INDEXER_K_DIM as usize {
        return Err(Fp8Error::InvalidArgument(
            "indexer K row must be exactly index_head_dim = 128 values",
        ));
    }
    if row.len() < INDEXER_K_BF16_ROW_BYTES {
        return Err(Fp8Error::InvalidArgument(
            "BF16 indexer K row buffer shorter than 260 bytes",
        ));
    }
    for (i, v) in k.iter().enumerate() {
        if !v.is_finite() {
            return Err(Fp8Error::InvalidArgument(
                "non-finite indexer K value cannot be cached",
            ));
        }
        row[i * 2..i * 2 + 2].copy_from_slice(&super::dequant::f32_to_bf16_rne(*v).to_le_bytes());
    }
    row[INDEXER_K_BF16_PAYLOAD_BYTES..INDEXER_K_BF16_ROW_BYTES]
        .copy_from_slice(&INDEXER_K_BF16_SCALE.to_le_bytes());
    Ok(INDEXER_K_BF16_SCALE)
}

/// Decode a BF16-arena row back to f32, refusing a scale the writer would not have used.
pub fn decode_row_bf16(row: &[u8], out: &mut [f32]) -> Fp8Result<()> {
    if row.len() < INDEXER_K_BF16_ROW_BYTES {
        return Err(Fp8Error::InvalidArgument(
            "BF16 indexer K row buffer shorter than 260 bytes",
        ));
    }
    if out.len() < INDEXER_K_DIM as usize {
        return Err(Fp8Error::InvalidArgument("decode destination shorter than 128"));
    }
    let mut bytes = [0u8; 4];
    bytes.copy_from_slice(
        &row[INDEXER_K_BF16_PAYLOAD_BYTES..INDEXER_K_BF16_PAYLOAD_BYTES + 4],
    );
    let scale = f32::from_le_bytes(bytes);
    if scale != INDEXER_K_BF16_SCALE {
        return Err(Fp8Error::InvalidArgument(
            "a BF16 indexer K row must carry the unit scale (its payload is not quantized)",
        ));
    }
    for (i, slot) in out.iter_mut().enumerate().take(INDEXER_K_DIM as usize) {
        *slot = super::dequant::bf16_to_f32(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Device rows: encode, single-row decode, block-table gather
// ---------------------------------------------------------------------------
//
// The read side needs a device path too: the host step loops
// `for p in 0..t`, reads one row back to the host and decodes it
// (forward.rs:850-862), i.e. up to 21 * t host round trips -- capture-illegal for
// exactly the same reason as the encode, only with a larger multiplier. The
// gather resolves every position through the block table on device in one launch.

/// Which wire format an indexer K row uses.
///
/// A kernel-crate enum on purpose: `KvDtype` lives in mimo26f-engine, and this
/// crate is a leaf with no dependencies and must not import it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IndexerKRow {
    /// 128 e4m3 + a 4-byte f32 holding a UE8M0 (power-of-two) scale: 132 bytes.
    Fp8E4m3Ue8m0,
    /// 128 bf16 + a 4-byte f32 scale pinned to 1.0: 260 bytes.
    Bf16UnitScale,
}

impl IndexerKRow {
    pub const fn row_bytes(self) -> usize {
        match self {
            IndexerKRow::Fp8E4m3Ue8m0 => INDEXER_K_ROW_BYTES,
            IndexerKRow::Bf16UnitScale => INDEXER_K_BF16_ROW_BYTES,
        }
    }

    pub const fn payload_bytes(self) -> usize {
        match self {
            IndexerKRow::Fp8E4m3Ue8m0 => INDEXER_K_PAYLOAD_BYTES,
            IndexerKRow::Bf16UnitScale => INDEXER_K_BF16_PAYLOAD_BYTES,
        }
    }

    pub const fn scale_offset(self) -> usize {
        match self {
            IndexerKRow::Fp8E4m3Ue8m0 => INDEXER_K_SCALE_OFFSET,
            IndexerKRow::Bf16UnitScale => INDEXER_K_BF16_PAYLOAD_BYTES,
        }
    }

    pub const fn scale_bytes(self) -> usize {
        INDEXER_K_SCALE_BYTES
    }

    /// Device code the CUDA kernels switch on (0 = FP8, 1 = BF16).
    pub const fn device_code(self) -> u32 {
        match self {
            IndexerKRow::Fp8E4m3Ue8m0 => 0,
            IndexerKRow::Bf16UnitScale => 1,
        }
    }
}

/// Host twin of the block-table gather below: read `rows` positions of one full
/// layer, resolve each through the block table and decode it into `[rows, 128]`.
///
/// This is the loop `forward.rs:850-862` runs per position, with the same address
/// arithmetic `KvGeometry` already proves out. The gather itself does no
/// arithmetic beyond the exact e4m3/bf16 decode, so the device comparison is
/// EXACT.
#[allow(clippy::too_many_arguments)]
pub fn gather_rows_host(
    arena: &[u8],
    table: &[u32],
    geom: &super::kv_dev::KvGeometry,
    req: u32,
    full_index: u32,
    rows: u32,
    kind: IndexerKRow,
    out: &mut [f32],
) -> Fp8Result<()> {
    geom.validate()?;
    if rows == 0 {
        return Err(Fp8Error::InvalidArgument("indexer K gather needs at least one row"));
    }
    if full_index >= geom.full_layers {
        return Err(Fp8Error::InvalidArgument("indexer K full layer index out of range"));
    }
    if arena.len() < geom.blocks as usize * geom.block_bytes as usize {
        return Err(Fp8Error::InvalidArgument("indexer K gather arena shorter than the geometry"));
    }
    // The two independent width lines must agree, or a reader
    // and a writer would silently disagree about where the scale slot is.
    if kind.row_bytes() as u32 != geom.row_bytes {
        return Err(Fp8Error::InvalidArgument(
            "indexer K row width mismatch: the row format and the arena geometry disagree",
        ));
    }
    if out.len() < rows as usize * INDEXER_K_DIM as usize {
        return Err(Fp8Error::InvalidArgument("indexer K gather output shorter than [rows, 128]"));
    }
    let need = kind.row_bytes();
    for p in 0..rows {
        let physical = geom.physical_block(table, req, p)?;
        let within = p % geom.block_tokens;
        let off = geom.indexer_offset(physical, full_index, within)? as usize;
        let row = &arena[off..off + need];
        let dst = &mut out[p as usize * INDEXER_K_DIM as usize..(p as usize + 1) * INDEXER_K_DIM as usize];
        match kind {
            IndexerKRow::Fp8E4m3Ue8m0 => decode_row(row, dst)?,
            IndexerKRow::Bf16UnitScale => decode_row_bf16(row, dst)?,
        }
    }
    Ok(())
}

#[cfg(not(mimo26f_no_cuda))]
mod device {
    use super::*;
    use crate::error::check;
    use crate::host::{DeviceBuf, Stream};

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn mimo26f_act_quant_dynamic(
            stream: *mut core::ffi::c_void,
            x: *const u16,
            q: *mut u8,
            s: *mut f32,
            rows: u32,
            cols: u32,
            ue8m0: u32,
        ) -> i32;

        fn mimo26f_indexer_decode(
            stream: *mut core::ffi::c_void,
            row: *const u8,
            out: *mut f32,
            kind: u32,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        fn mimo26f_indexer_gather(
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
            rows: u32,
            kind: u32,
            out: *mut f32,
        ) -> i32;
    }

    /// Device twin of [`super::encode_row`] / [`super::encode_row_bf16`].
    ///
    /// FP8 goes through the activation quantiser (`act_quant::act_quant_dynamic`,
    /// `Ue8m0`, `cols = 128`) so the scale rule keeps exactly one implementation;
    /// BF16 narrows and fills the unit scale with kernels.
    ///
    /// `bf16_scratch` is **caller-owned and pre-allocated** (>= 128 u16 = 256 B).
    /// The FP8 branch has to stage the bf16 row somewhere and `DeviceBuf::alloc` is
    /// illegal inside a capture window (I-G3); making the caller pass it is the only
    /// capture-legal shape.
    pub fn encode_row_device(
        stream: &Stream,
        k: &DeviceBuf,
        row: &mut DeviceBuf,
        bf16_scratch: &mut DeviceBuf,
        kind: IndexerKRow,
    ) -> Fp8Result<()> {
        if k.bytes() < INDEXER_K_DIM as usize * 4 {
            return Err(Fp8Error::InvalidArgument("indexer K row source shorter than 128 f32"));
        }
        if row.bytes() < kind.row_bytes() {
            return Err(Fp8Error::InvalidArgument("indexer K row buffer shorter than the format"));
        }
        match kind {
            IndexerKRow::Fp8E4m3Ue8m0 => {
                if bf16_scratch.bytes() < INDEXER_K_DIM as usize * 2 {
                    return Err(Fp8Error::InvalidArgument(
                        "indexer K encode needs a 256-byte bf16 scratch",
                    ));
                }
                super::super::elementwise::narrow_f32_bf16_device(
                    stream,
                    k,
                    bf16_scratch,
                    INDEXER_K_DIM as usize,
                )?;
                // Non-owning views over the caller's row buffer; Drop must not free.
                let mut q = DeviceBuf::from_dev_ptr(row.ptr_mut_at(0), INDEXER_K_DIM as usize);
                let mut s = DeviceBuf::from_dev_ptr(row.ptr_mut_at(kind.scale_offset()), 4);
                let ret = unsafe {
                    mimo26f_act_quant_dynamic(
                        stream.as_raw(),
                        bf16_scratch.ptr() as *const u16,
                        q.ptr_mut() as *mut u8,
                        s.ptr_mut() as *mut f32,
                        1,
                        INDEXER_K_DIM,
                        1,
                    )
                };
                check(ret, "mimo26f_act_quant_dynamic").map_err(Fp8Error::from)
            }
            IndexerKRow::Bf16UnitScale => {
                let mut payload =
                    DeviceBuf::from_dev_ptr(row.ptr_mut_at(0), INDEXER_K_BF16_PAYLOAD_BYTES);
                super::super::elementwise::narrow_f32_bf16_device(
                    stream,
                    k,
                    &mut payload,
                    INDEXER_K_DIM as usize,
                )?;
                let mut scale = DeviceBuf::from_dev_ptr(row.ptr_mut_at(kind.scale_offset()), 4);
                super::super::elementwise::fill_f32_device(
                    stream,
                    &mut scale,
                    INDEXER_K_BF16_SCALE,
                    1,
                )
            }
        }
    }

    /// Device twin of [`super::decode_row`] / [`super::decode_row_bf16`].
    pub fn decode_row_device(
        stream: &Stream,
        row: &DeviceBuf,
        out: &mut DeviceBuf,
        kind: IndexerKRow,
    ) -> Fp8Result<()> {
        if row.bytes() < kind.row_bytes() {
            return Err(Fp8Error::InvalidArgument("indexer K row buffer shorter than the format"));
        }
        if out.bytes() < INDEXER_K_DIM as usize * 4 {
            return Err(Fp8Error::InvalidArgument("indexer K decode destination shorter than 128 f32"));
        }
        let ret = unsafe {
            mimo26f_indexer_decode(
                stream.as_raw(),
                row.ptr() as *const u8,
                out.ptr_mut() as *mut f32,
                kind.device_code(),
            )
        };
        check(ret, "mimo26f_indexer_decode").map_err(Fp8Error::from)
    }

    /// Device twin of [`super::gather_rows_host`]: one launch resolves all `rows`
    /// positions through the block table and decodes them.
    ///
    /// The BF16 kind's unit-scale assertion is a host-side contract the kernel
    /// cannot make (a kernel cannot return an error); the writer is responsible
    /// for it, which is why the two halves are paired.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows_device(
        stream: &Stream,
        arena: &DeviceBuf,
        table: &DeviceBuf,
        out: &mut DeviceBuf,
        geom: &super::super::kv_dev::KvGeometry,
        req: u32,
        full_index: u32,
        rows: u32,
        kind: IndexerKRow,
    ) -> Fp8Result<()> {
        geom.validate()?;
        if rows == 0 {
            return Err(Fp8Error::InvalidArgument("indexer K gather needs at least one row"));
        }
        if full_index >= geom.full_layers {
            return Err(Fp8Error::InvalidArgument("indexer K full layer index out of range"));
        }
        if req >= geom.table_stride {
            return Err(Fp8Error::InvalidArgument("kv: request out of table range"));
        }
        // The two independent width lines must agree, or a
        // reader and a writer would silently disagree about where the scale slot is.
        if kind.row_bytes() as u32 != geom.row_bytes {
            return Err(Fp8Error::InvalidArgument(
                "indexer K row width mismatch: the row format and the arena geometry disagree",
            ));
        }
        if arena.bytes() < geom.blocks as usize * geom.block_bytes as usize {
            return Err(Fp8Error::InvalidArgument("indexer K gather arena shorter than the geometry"));
        }
        if table.bytes() < geom.table_stride as usize * 4 {
            return Err(Fp8Error::InvalidArgument("indexer K gather table shorter than table_stride"));
        }
        if out.bytes() < rows as usize * INDEXER_K_DIM as usize * 4 {
            return Err(Fp8Error::InvalidArgument("indexer K gather output shorter than [rows, 128]"));
        }
        let ret = unsafe {
            mimo26f_indexer_gather(
                stream.as_raw(),
                arena.ptr() as *const u8,
                table.ptr() as *const u32,
                geom.table_stride,
                geom.blocks,
                geom.block_bytes,
                geom.mla_region_bytes,
                geom.row_bytes,
                geom.full_layers,
                geom.block_tokens,
                req,
                full_index,
                rows,
                kind.device_code(),
                out.ptr_mut() as *mut f32,
            )
        };
        check(ret, "mimo26f_indexer_gather").map_err(Fp8Error::from)
    }
}

#[cfg(mimo26f_no_cuda)]
mod device_stub {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    /// Declarations-only build: no device, so this fails loudly.
    pub fn encode_row_device(
        _stream: &Stream,
        _k: &DeviceBuf,
        _row: &mut DeviceBuf,
        _bf16_scratch: &mut DeviceBuf,
        _kind: IndexerKRow,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device indexer K row encoding requires a CUDA build (this is declarations-only)",
        ))
    }

    /// See the CUDA twin.
    pub fn decode_row_device(
        _stream: &Stream,
        _row: &DeviceBuf,
        _out: &mut DeviceBuf,
        _kind: IndexerKRow,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device indexer K row decoding requires a CUDA build (this is declarations-only)",
        ))
    }

    /// See the CUDA twin.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows_device(
        _stream: &Stream,
        _arena: &DeviceBuf,
        _table: &DeviceBuf,
        _out: &mut DeviceBuf,
        _geom: &super::super::kv_dev::KvGeometry,
        _req: u32,
        _full_index: u32,
        _rows: u32,
        _kind: IndexerKRow,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device indexer K row gather requires a CUDA build (this is declarations-only)",
        ))
    }
}

#[cfg(not(mimo26f_no_cuda))]
pub use device::{decode_row_device, encode_row_device, gather_rows_device};
#[cfg(mimo26f_no_cuda)]
pub use device_stub::{decode_row_device, encode_row_device, gather_rows_device};
