//! R1 (SGLang 0.5.23 mechanism alignment) shared pieces of the S2 / S3 gates.
//!
//! Host side (always built): the transformer checkpoint in SGLang's in-memory layout, the S0 refpack
//! byte-offset indexes written by `scripts/mxh3/s2/index_refpack.py` / `scripts/mxh3/s3/index_loop.py`,
//! and the bitwise comparison helpers.
//! Device side (`sgl-gate` + `nccl-a2a`): [`device::Blocks`], the 50-block DiT stack of one denoising
//! step run the way SGLang runs it (gated bitwise in S1 per kernel and in S2 per block).
//! English-only code.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::safetensors_sharded::{size_to, Shard};

pub const H: usize = 5376; // hidden
pub const DI: usize = 7168; // 56 heads x 128
pub const QKV: usize = 3 * DI; // 21504
pub const FFN: usize = 14336;
pub const HEADS: usize = 56;
pub const HEAD_DIM: usize = 128;
pub const ADALN_IN: usize = 2688;
pub const ADALN_OUT: usize = 18 * H; // 96768 = 3 modalities x 6 chunks x H
pub const MOD_ROW: usize = 6 * H; // 32256: one modality row of the AdaLN table

/// The per-block weights in SGLang's in-memory layout.
pub const WEIGHTS: [&str; 10] = [
    "adaln_proj.linear.weight",
    "adaln_proj.linear.bias",
    "norm1.weight",
    "attn.qkv_proj.weight",
    "attn.q_norm.weight",
    "attn.k_norm.weight",
    "attn.out_proj.weight",
    "norm2.weight",
    "mlp.fc1.weight",
    "mlp.fc2.weight",
];

/// Checkpoint rows of qkv_proj are per head [q(128) | k(128) | v(128)]; SGLang stores
/// [Q all heads | K | V] (`_reorder_grouped_qkv_to_qkv`, num_query_groups=56, heads_per_group=1).
pub fn reorder_qkv(src: &[u8], cols: usize) -> Vec<u8> {
    let mut dst = Vec::new();
    reorder_qkv_into(src, cols, &mut dst);
    dst
}

/// [`reorder_qkv`] into a reused buffer (every byte of `dst` is written).
pub fn reorder_qkv_into(src: &[u8], cols: usize, dst: &mut Vec<u8>) {
    let row = cols * 2;
    size_to(dst, src.len());
    for h in 0..HEADS {
        for part in 0..3 {
            let s = (h * 3 * HEAD_DIM + part * HEAD_DIM) * row;
            let d = (part * DI + h * HEAD_DIM) * row;
            dst[d..d + HEAD_DIM * row].copy_from_slice(&src[s..s + HEAD_DIM * row]);
        }
    }
}

/// name -> shard over every *.safetensors in `dir` (this checkpoint has no index file).
pub struct Checkpoint {
    shards: Vec<Shard>,
    by_name: BTreeMap<String, usize>,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Checkpoint, String> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        let mut shards = Vec::new();
        let mut by_name = BTreeMap::new();
        for p in paths {
            let shard = Shard::open(&p)?;
            for name in shard.names() {
                by_name.insert(name.to_string(), shards.len());
            }
            shards.push(shard);
        }
        Ok(Checkpoint { shards, by_name })
    }

    /// G8b: the stored bytes of the tensors whose names pass `keep`, each rounded up to `align` (a slab's
    /// capacity for uploading them as stored), and how many there are.
    pub fn stored_bytes(&self, keep: impl Fn(&str) -> bool, align: usize) -> (usize, usize) {
        let (mut n, mut total) = (0, 0);
        for (name, &at) in &self.by_name {
            if keep(name) {
                let t = self.shards[at].tensor(name).unwrap();
                n += 1;
                total += (t.end - t.begin).max(1).div_ceil(align) * align;
            }
        }
        (n, total)
    }

    /// A tensor's bytes as stored, after checking its dtype name ("BF16", "F32") and element count.
    pub fn tensor(&self, name: &str, dtype: &str, numel: usize) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        self.tensor_into(name, dtype, numel, &mut bytes)?;
        Ok(bytes)
    }

    /// [`Checkpoint::tensor`] into a buffer reused across tensors (R1 load path: no fresh allocation and
    /// first-touch of new pages per tensor).
    pub fn tensor_into(&self, name: &str, dtype: &str, numel: usize, dst: &mut Vec<u8>) -> Result<(), String> {
        let at = *self.by_name.get(name).ok_or(format!("checkpoint has no {name}"))?;
        let t = self.shards[at].tensor(name).unwrap();
        if t.dtype.name() != dtype {
            return Err(format!("{name}: dtype {} (want {dtype})", t.dtype.name()));
        }
        let elem = if dtype == "F32" { 4 } else { 2 };
        if t.end - t.begin != numel * elem {
            return Err(format!("{name}: {} bytes, want {} elements of {dtype}", t.end - t.begin, numel));
        }
        self.shards[at].read_into(name, dst)
    }

    /// The shard holding `name`, after checking its dtype name and shape (R1 S4c: tensor-parallel slices).
    pub fn shard_of(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<&Shard, String> {
        let at = *self.by_name.get(name).ok_or(format!("checkpoint has no {name}"))?;
        let t = self.shards[at].tensor(name).unwrap();
        if t.dtype.name() != dtype || t.shape != shape {
            return Err(format!("{name}: {} {:?} (want {dtype} {shape:?})", t.dtype.name(), t.shape));
        }
        Ok(&self.shards[at])
    }

    /// One block weight, in SGLang's layout (bf16 bytes).
    pub fn block_weight(&self, block: usize, short: &str) -> Result<Vec<u8>, String> {
        let (mut bytes, mut scratch) = (Vec::new(), Vec::new());
        self.block_weight_into(block, short, &mut bytes, &mut scratch)?;
        Ok(bytes)
    }

    /// [`Checkpoint::block_weight`] into `dst`, both buffers reused across tensors (`scratch` holds the
    /// stored qkv rows before the reorder).
    pub fn block_weight_into(&self, block: usize, short: &str, dst: &mut Vec<u8>, scratch: &mut Vec<u8>)
        -> Result<(), String> {
        let name = format!("blocks.{block}.{short}");
        let at = *self.by_name.get(&name).ok_or(format!("checkpoint has no {name}"))?;
        let t = self.shards[at].tensor(&name).unwrap();
        if t.dtype.name() != "BF16" {
            return Err(format!("{name}: dtype {} (want BF16)", t.dtype.name()));
        }
        if short == "attn.qkv_proj.weight" {
            self.shards[at].read_into(&name, scratch)?;
            reorder_qkv_into(scratch, H, dst);
            Ok(())
        } else {
            self.shards[at].read_into(&name, dst)
        }
    }
}

/// One refpack tensor: bytes [offset, offset+nbytes) of an SGLang .pt file.
pub struct Entry {
    pub path: PathBuf,
    pub offset: u64,
    pub nbytes: usize,
}

pub type Index = BTreeMap<String, Entry>;
pub type Meta = BTreeMap<String, Vec<String>>;

/// `<dir>/<stem>.idx` (name path offset nbytes dtype shape stride) and `<dir>/<stem>.meta` (key values...).
pub fn read_index_file(dir: &Path, stem: &str) -> Result<(Index, Meta), String> {
    let text = std::fs::read_to_string(dir.join(format!("{stem}.idx"))).map_err(|e| format!("{stem}.idx: {e}"))?;
    let mut idx = BTreeMap::new();
    for line in text.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split(' ').collect();
        if f.len() != 7 {
            return Err(format!("bad index line: {line}"));
        }
        idx.insert(f[0].to_string(), Entry {
            path: PathBuf::from(f[1]),
            offset: f[2].parse().map_err(|e| format!("{line}: {e}"))?,
            nbytes: f[3].parse().map_err(|e| format!("{line}: {e}"))?,
        });
    }
    let text = std::fs::read_to_string(dir.join(format!("{stem}.meta"))).map_err(|e| format!("{stem}.meta: {e}"))?;
    let mut meta = BTreeMap::new();
    for line in text.lines().filter(|l| !l.is_empty()) {
        let mut it = line.split(' ');
        let key = it.next().unwrap().to_string();
        meta.insert(key, it.map(str::to_string).collect());
    }
    Ok((idx, meta))
}

/// The S2 per-rank index (`rank<R>.idx` / `.meta`) with integer meta values.
pub fn read_index(dir: &Path, rank: usize) -> Result<(Index, BTreeMap<String, Vec<i64>>), String> {
    let (idx, meta) = read_index_file(dir, &format!("rank{rank}"))?;
    let mut ints = BTreeMap::new();
    for (k, v) in meta {
        let vals = v.iter().map(|s| s.parse::<i64>().map_err(|e| format!("meta {k}: {e}"))).collect::<Result<Vec<_>, _>>()?;
        ints.insert(k, vals);
    }
    Ok((idx, ints))
}

pub fn read_entry(idx: &Index, name: &str) -> Result<Vec<u8>, String> {
    let e = idx.get(name).ok_or(format!("refpack index has no {name}"))?;
    let mut f = File::open(&e.path).map_err(|err| format!("{}: {err}", e.path.display()))?;
    f.seek(SeekFrom::Start(e.offset)).map_err(|err| format!("{}: {err}", e.path.display()))?;
    let mut buf = vec![0u8; e.nbytes];
    f.read_exact(&mut buf).map_err(|err| format!("{} ({name}): {err}", e.path.display()))?;
    Ok(buf)
}

pub fn bf16_to_f32(b: [u8; 2]) -> f32 {
    f32::from_bits((u16::from_le_bytes(b) as u32) << 16)
}

/// "IDENTICAL" or "DIFF <elements> max|d|=<v>" for two bf16 images.
pub fn verdict(got: &[u8], want: &[u8]) -> (bool, String) {
    if got.len() != want.len() {
        return (false, format!("SIZE {} vs {}", got.len(), want.len()));
    }
    let (mut elems, mut max) = (0usize, 0f32);
    let (mut dd, mut ww) = (0f64, 0f64);
    for (a, b) in got.chunks_exact(2).zip(want.chunks_exact(2)) {
        let y = bf16_to_f32([b[0], b[1]]) as f64;
        ww += y * y;
        if a != b {
            elems += 1;
            let d = (bf16_to_f32([a[0], a[1]]) - bf16_to_f32([b[0], b[1]])).abs();
            max = if d.is_nan() { f32::INFINITY } else { max.max(d) };
            dd += (d as f64) * (d as f64);
        }
    }
    // rel_rms = ||got - want|| / ||want|| (R2 FP8 step 2 reads it; a NaN difference makes it inf).
    let rel = if ww > 0.0 { (dd / ww).sqrt() } else { f64::INFINITY };
    if elems == 0 { (true, "IDENTICAL".into()) } else { (false, format!("DIFF {elems} bf16 max|d|={max:e} rel_rms={rel:.3e}")) }
}

/// The fp32 form of [`verdict`] (also used for int64 index images: any byte difference counts).
pub fn verdict_f32(got: &[u8], want: &[u8]) -> (bool, String) {
    if got.len() != want.len() {
        return (false, format!("SIZE {} vs {}", got.len(), want.len()));
    }
    let (mut elems, mut max) = (0usize, 0f32);
    for (a, b) in got.chunks_exact(4).zip(want.chunks_exact(4)) {
        if a != b {
            elems += 1;
            let x = f32::from_le_bytes([a[0], a[1], a[2], a[3]]);
            let y = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let d = (x - y).abs();
            max = if d.is_nan() { f32::INFINITY } else { max.max(d) };
        }
    }
    if elems == 0 { (true, "IDENTICAL".into()) } else { (false, format!("DIFF {elems} f32 max|d|={max:e}")) }
}

/// R3-1: which backend runs one DiT attention segment, as SGLang 0.5.23's DynamicCudnnSDPAImpl decides
/// (sdpa.py:330-400), and whether the layer is pinned to FA4 afterwards.
/// torch's cuDNN SDPA raises "No available kernel" for a 1-row segment and for no other length mxh3 can see
/// (cudnn_probe.py, job 20261206-142415-9976: DiT main 37711..38222, pad 1..63, refiner 1..512); SGLang then
/// runs FlashAttentionImpl (FA4) for that segment and for every later call of that layer. SGLang keeps the pin
/// for the server's life; mxh3 keeps it for the request (`Blocks::clear_fallback` at every loop start), which
/// is what a fresh SGLang server gives for that request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentPath {
    Cudnn,
    Fa4,
}

pub fn segment_path(pinned: bool, len: usize) -> (SegmentPath, bool) {
    if pinned {
        (SegmentPath::Fa4, true)
    } else if len == 1 {
        (SegmentPath::Fa4, true)
    } else {
        (SegmentPath::Cudnn, false)
    }
}

/// R3-1 varlen: a packed geometry the blocks can run: seq split evenly over the ranks, 0 < used <= seq <= seq_cap.
pub fn check_geometry(world: usize, seq: usize, used: usize, seq_cap: usize) -> Result<(), String> {
    if world == 0 || seq % world != 0 || used == 0 || used > seq || seq > seq_cap || HEADS % world != 0 {
        return Err(format!("bad geometry seq={seq} used={used} seq_cap={seq_cap} world={world}"));
    }
    Ok(())
}

#[cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]
pub mod device {
    use super::*;
    use mxh3_kernels::a2a::{Exchange, P2p};
    use mxh3_kernels::ops::{DeviceBuf, Ops, Slab};
    use mxh3_kernels::sgl::{aten, rt, DevPtr, Mx, Sgl};
    use crate::sgl_a2a_plan as a2p;
    use crate::sgl_mx::device::{self as mxd, MxA, MxW};
    use crate::sgl_fa8::device::Fa8Attn;

    /// R2 FP8 step 1 (IG_MXH3_MXFP8): the quantized form of one block's five linears and the activation
    /// scratch shared by all blocks.
    struct MxBlocks {
        mx: Mx,
        w: Vec<[MxW; 5]>, // per block: adaln, qkv, out_proj, fc1, fc2
        a_adaln: MxA,     // [max_m, ADALN_IN]
        a_h: MxA,         // [rows, H]: qkv / fc1 inputs (indexed_scale_shift_mxfp8_)
        a_merged: MxA,    // [rows, DI]: out_proj input
        a_act: MxA,       // [rows, FFN]: fc2 input (silu_mul_mxfp8)
    }

    /// WEIGHTS indices of the quantized linears and their [n, k].
    const MX_SLOTS: [(usize, usize, usize); 5] =
        [(0, ADALN_OUT, ADALN_IN), (3, QKV, H), (6, H, DI), (8, 2 * FFN, H), (9, H, FFN)];

    /// Pointer `bytes` into `buf`.
    pub fn off(buf: &DeviceBuf, bytes: usize) -> DevPtr {
        unsafe { (buf.as_ptr() as *mut u8).add(bytes) as DevPtr }
    }

    pub fn ptr(buf: &DeviceBuf) -> DevPtr {
        buf.as_ptr() as DevPtr
    }

    /// G8b: where [`upload`] puts what it allocates, for the loads run inside [`with_sink`] on this thread.
    pub enum Sink<'a> {
        /// carve every upload out of this slab (a DiT's weights, so it can be evicted and restored as one)
        Slab(&'a mut Slab),
        /// content-addressed sharing: an upload whose bytes (length and SHA-256) are already in the table is
        /// served by a non-owning alias of the earlier buffer, any other is a fresh allocation entered in the
        /// table (two encoder instances of one server sharing their weights)
        Dedup(&'a mut DedupTable),
    }

    /// G8b: the buffers [`Sink::Dedup`] has seen (aliases; the owners stay with whoever uploaded them first).
    #[derive(Default)]
    pub struct DedupTable {
        seen: std::collections::HashMap<(usize, String), DeviceBuf>,
        pub hits: usize,
        pub hit_bytes: usize,
        pub misses: usize,
        pub miss_bytes: usize,
    }

    thread_local! {
        static SINK: std::cell::Cell<Option<*mut Sink<'static>>> = const { std::cell::Cell::new(None) };
    }

    /// G8b: runs `f` with [`upload`] routed to `sink` on this thread (not reentrant).
    pub fn with_sink<R>(sink: &mut Sink<'_>, f: impl FnOnce() -> R) -> R {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                SINK.with(|c| c.set(None));
            }
        }
        SINK.with(|c| {
            assert!(c.get().is_none(), "upload sinks do not nest");
            // SAFETY: the pointer lives only while `f` runs (Reset clears it, also on unwind), and `sink`
            // outlives that; the lifetime is erased only to store it in the thread-local
            c.set(Some(sink as *mut Sink<'_> as *mut Sink<'static>));
        });
        let _reset = Reset;
        f()
    }

    /// G8b: runs `f` with [`upload`]'s sink (if any) suspended on this thread: a load inside [`with_sink`] that
    /// also uploads per-request inputs keeps those out of the sink.
    pub fn without_sink<R>(f: impl FnOnce() -> R) -> R {
        struct Restore(Option<*mut Sink<'static>>);
        impl Drop for Restore {
            fn drop(&mut self) {
                SINK.with(|c| c.set(self.0));
            }
        }
        let _restore = Restore(SINK.with(|c| c.take()));
        f()
    }

    /// Allocate and upload `bytes`.
    pub fn upload(ops: &Ops, bytes: &[u8]) -> Result<DeviceBuf, String> {
        if let Some(p) = SINK.with(|c| c.get()) {
            // SAFETY: set by `with_sink` for the duration of its closure, on this thread only
            let sink = unsafe { &mut *p };
            match sink {
                Sink::Slab(slab) => {
                    let buf = slab.carve(bytes.len().max(1))?;
                    if !bytes.is_empty() {
                        ops.upload(&buf, bytes)?;
                    }
                    return Ok(buf);
                }
                Sink::Dedup(t) => {
                    let key = (bytes.len(), crate::sgl_ref2va_host::sha256_chunked_hex(bytes));
                    if let Some(b) = t.seen.get(&key) {
                        t.hits += 1;
                        t.hit_bytes += bytes.len();
                        return Ok(b.alias());
                    }
                    let buf = ops.alloc(bytes.len().max(1))?;
                    if !bytes.is_empty() {
                        ops.upload(&buf, bytes)?;
                    }
                    t.misses += 1;
                    t.miss_bytes += bytes.len();
                    t.seen.insert(key, buf.alias());
                    return Ok(buf);
                }
            }
        }
        let buf = ops.alloc(bytes.len().max(1))?;
        if !bytes.is_empty() {
            ops.upload(&buf, bytes)?;
        }
        Ok(buf)
    }

    /// Per-step inputs of the block stack (device pointers owned by the caller).
    #[derive(Clone, Copy)]
    pub struct StepInputs {
        pub hidden: DevPtr,   // [rows, H] bf16, updated in place
        pub adaln_in: DevPtr, // [m, ADALN_IN] bf16
        pub m: usize,
        pub idx: DevPtr,       // combined indices [rows] int64
        pub cos_sin: DevPtr,   // [rows, 96] bf16
        pub positions: DevPtr, // [rows] int64
    }

    /// R4 T0-h (diagnostics only, `s2_block_gate --ablate`): the kernel classes `Blocks::block` skips when set in
    /// `Blocks::skip`. 0, the default that every serving path keeps, skips nothing. A skipped launch leaves its
    /// output buffer as it was, so a masked step is only timed, never checked; every rank must hold the same mask
    /// (the collectives stay matched). bf16 path only.
    pub const SKIP_A2A: u32 = 1;
    /// qknorm_rope, pack, head merge, silu_and_mul, the two gated residuals, the two rmsnorm + modulate
    pub const SKIP_SMALL: u32 = 2;
    /// the AdaLN GEMM
    pub const SKIP_ADALN: u32 = 4;
    /// SDPA (cuDNN, FA4 fallback, FP8)
    pub const SKIP_ATTN: u32 = 8;
    /// qkv / out_proj / fc1 / fc2
    pub const SKIP_GEMM: u32 = 16;

    /// R4 (`IG_MXH3_A2A_GROUPS`, `crate::sgl_a2a_plan`): the head groups of the attention exchange, the stream
    /// their transfers run on and the schedule's events, created once.
    struct A2aGroups {
        groups: Vec<usize>,
        overlap: bool,
        comm: Option<rt::Stream>,
        packed: rt::Event,
        ins: Vec<rt::Event>,
        attn: Vec<rt::Event>,
        out: rt::Event,
    }

    /// R4 (diagnostics): timed events around the attention exchange's operations, per profiled step.
    #[derive(Default)]
    struct Prof {
        on: bool,
        pool: Vec<rt::Event>,
        used: usize,
        /// (label, start event, end event)
        marks: Vec<(String, usize, usize)>,
    }

    /// The 50 DiT blocks of one rank plus their scratch buffers.
    pub struct Blocks {
        pub world: usize,
        pub rows: usize, // own rows (4720)
        pub seq: usize,  // packed sequence (37760)
        pub used: usize, // cu_seqlens[1]
        /// R3-1 varlen: the largest packed sequence the scratch buffers hold (= seq unless opened with a
        /// capacity); `set_geometry` switches to any seq <= seq_cap.
        pub seq_cap: usize,
        weights: Vec<Vec<DeviceBuf>>, // per block, WEIGHTS order
        pub adaln_out: DeviceBuf,     // [max_m, ADALN_OUT] bf16
        h: DeviceBuf,
        qkv: DeviceBuf,
        packed: DeviceBuf,
        recv: DeviceBuf,
        attn: DeviceBuf,
        merge_recv: DeviceBuf,
        merged: DeviceBuf,
        proj: DeviceBuf,
        fc1: DeviceBuf,
        pub plans: BTreeMap<usize, String>,
        mx: Option<MxBlocks>,
        /// IG_MXH3_FP8_ATTN: cuDNN FP8 SDPA on the main segment (crate::sgl_fa8).
        fa8: Option<Fa8Attn>,
        /// R3-1: SGLang's FA4 for the cuDNN-failure fallback (`segment_path`), and per block whether this
        /// request has pinned it.
        fa4: Option<mxh3_kernels::sgl::fa4::NonCausal>,
        pinned: Vec<bool>,
        /// R4 T0-h: the ablation mask (`SKIP_*`); 0 outside the diagnostic gate
        pub skip: u32,
        /// R4: the grouped attention exchange (None: one all-to-all each way, as SGLang)
        a2a: Option<A2aGroups>,
        /// R4: the cuDNN plans of the grouped SDPA calls, by (heads per call, segment length)
        pub plans_grouped: BTreeMap<(usize, usize), String>,
        /// R4: calls that ran the ungrouped exchange although groups are set (FA4 fallback: a 1-row segment or a
        /// pinned layer)
        pub a2a_fallbacks: u64,
        prof: Prof,
    }

    impl Blocks {
        pub fn load(ops: &Ops, ck: &Checkpoint, nblocks: usize, world: usize, seq: usize, used: usize, max_m: usize)
            -> Result<Blocks, String> {
            Blocks::load_mx(ops, ck, nblocks, world, seq, used, max_m, None)
        }

        /// `load` with SGLang's mxfp8 linears when `mx` is given (IG_MXH3_MXFP8): the five GEMM weights of
        /// each block are quantized on the device as they are uploaded and their bf16 copies dropped.
        #[allow(clippy::too_many_arguments)]
        pub fn load_mx(ops: &Ops, ck: &Checkpoint, nblocks: usize, world: usize, seq: usize, used: usize,
                       max_m: usize, mx: Option<Mx>) -> Result<Blocks, String> {
            Blocks::load_mx_cap(ops, ck, nblocks, world, seq, used, seq, max_m, mx)
        }

        /// R3-1 varlen: `load_mx` with the scratch buffers sized for packed sequences up to `seq_cap`
        /// (SGLang allocates per request; mxh3 allocates the largest once and runs each request at its own
        /// rows / seq / used, set by [`Blocks::set_geometry`]).
        #[allow(clippy::too_many_arguments)]
        pub fn load_mx_cap(ops: &Ops, ck: &Checkpoint, nblocks: usize, world: usize, seq: usize, used: usize,
                           seq_cap: usize, max_m: usize, mx: Option<Mx>) -> Result<Blocks, String> {
            check_geometry(world, seq, used, seq_cap)?;
            let rows = seq / world;
            let rows_cap = seq_cap / world;
            let lh = HEADS / world;
            let mut weights = Vec::with_capacity(nblocks);
            let mut mxw = Vec::new();
            // Two host staging buffers reused for all 500 tensors (no fresh allocation per tensor).
            let (mut buf, mut scratch) = (Vec::new(), Vec::new());
            for b in 0..nblocks {
                let mut w = Vec::with_capacity(WEIGHTS.len());
                let mut q: Vec<MxW> = Vec::new();
                for (i, short) in WEIGHTS.iter().enumerate() {
                    ck.block_weight_into(b, short, &mut buf, &mut scratch)?;
                    match (&mx, MX_SLOTS.iter().find(|x| x.0 == i)) {
                        (Some(m), Some(&(_, n, k))) => {
                            q.push(MxW::from_host(ops, m, &buf, n, k)?);
                            w.push(ops.alloc(1)?); // the bf16 weight is not kept
                        }
                        _ => w.push(upload(ops, &buf)?),
                    }
                }
                weights.push(w);
                if mx.is_some() {
                    let arr: [MxW; 5] = q.try_into().map_err(|_| "mx: five quantized linears per block".to_string())?;
                    mxw.push(arr);
                }
            }
            let mx = match mx {
                Some(m) => Some(MxBlocks {
                    w: mxw,
                    a_adaln: MxA::new(ops, max_m, ADALN_IN)?,
                    a_h: MxA::new(ops, rows_cap, H)?,
                    a_merged: MxA::new(ops, rows_cap, DI)?,
                    a_act: MxA::new(ops, rows_cap, FFN)?,
                    mx: m,
                }),
                None => None,
            };
            let nb = weights.len();
            Ok(Blocks {
                mx,
                fa8: None,
                fa4: None,
                pinned: vec![false; nb],
                skip: 0,
                a2a: None,
                plans_grouped: BTreeMap::new(),
                a2a_fallbacks: 0,
                prof: Prof::default(),
                world, rows, seq, used, seq_cap, weights,
                adaln_out: ops.alloc(max_m * ADALN_OUT * 2)?,
                h: ops.alloc(rows_cap * H * 2)?,
                qkv: ops.alloc(rows_cap * QKV * 2)?,
                packed: ops.alloc(world * rows_cap * lh * 3 * HEAD_DIM * 2)?,
                recv: ops.alloc(world * rows_cap * lh * 3 * HEAD_DIM * 2)?,
                attn: ops.alloc(seq_cap * lh * HEAD_DIM * 2)?,
                merge_recv: ops.alloc(world * rows_cap * lh * HEAD_DIM * 2)?,
                merged: ops.alloc(rows_cap * DI * 2)?,
                proj: ops.alloc(rows_cap * H * 2)?,
                fc1: ops.alloc(rows_cap * 2 * FFN * 2)?,
                plans: BTreeMap::new(),
            })
        }

        pub fn len(&self) -> usize {
            self.weights.len()
        }

        /// G8b: a DiT's block weights alone (bf16, WEIGHTS order), as [`Blocks::load_mx_cap`] uploads them without
        /// mxfp8: a combined server's second DiT, swapped in with [`Blocks::swap_weights`].
        pub fn load_weights(ops: &Ops, ck: &Checkpoint, nblocks: usize) -> Result<Vec<Vec<DeviceBuf>>, String> {
            let (mut buf, mut scratch) = (Vec::new(), Vec::new());
            let mut weights = Vec::with_capacity(nblocks);
            for b in 0..nblocks {
                let mut w = Vec::with_capacity(WEIGHTS.len());
                for short in WEIGHTS.iter() {
                    ck.block_weight_into(b, short, &mut buf, &mut scratch)?;
                    w.push(upload(ops, &buf)?);
                }
                weights.push(w);
            }
            Ok(weights)
        }

        /// G8b: exchanges the block weights with `other` (the same block count; bf16 only: refused with mxfp8 or
        /// FP8 attention, whose quantized copies belong to the weights they were made from).
        pub fn swap_weights(&mut self, other: &mut Vec<Vec<DeviceBuf>>) -> Result<(), String> {
            if self.mx.is_some() || self.fa8.is_some() {
                return Err("blocks: weight swapping is for bf16 blocks (IG_MXH3_MXFP8 / IG_MXH3_FP8_ATTN off)".into());
            }
            if other.len() != self.weights.len() || other.iter().any(|w| w.len() != WEIGHTS.len()) {
                return Err(format!("blocks: {} blocks to swap in, {} loaded", other.len(), self.weights.len()));
            }
            std::mem::swap(&mut self.weights, other);
            Ok(())
        }

        /// G8b: reallocates the working buffers for another packed-sequence capacity (their contents are dead
        /// between requests; the next request sets its geometry with [`Blocks::set_geometry`]).
        pub fn resize(&mut self, ops: &Ops, seq_cap: usize) -> Result<(), String> {
            if self.mx.is_some() || self.fa8.is_some() {
                return Err("blocks: resizing is for bf16 blocks (IG_MXH3_MXFP8 / IG_MXH3_FP8_ATTN off)".into());
            }
            if seq_cap % self.world != 0 || seq_cap == 0 {
                return Err(format!("blocks: capacity {seq_cap} is not a positive multiple of {}", self.world));
            }
            let (world, lh) = (self.world, HEADS / self.world);
            let rows_cap = seq_cap / world;
            // free first, so the old and new buffers never coexist
            for b in [&mut self.h, &mut self.qkv, &mut self.packed, &mut self.recv, &mut self.attn,
                      &mut self.merge_recv, &mut self.merged, &mut self.proj, &mut self.fc1] {
                *b = ops.alloc(1)?;
            }
            self.h = ops.alloc(rows_cap * H * 2)?;
            self.qkv = ops.alloc(rows_cap * QKV * 2)?;
            self.packed = ops.alloc(world * rows_cap * lh * 3 * HEAD_DIM * 2)?;
            self.recv = ops.alloc(world * rows_cap * lh * 3 * HEAD_DIM * 2)?;
            self.attn = ops.alloc(seq_cap * lh * HEAD_DIM * 2)?;
            self.merge_recv = ops.alloc(world * rows_cap * lh * HEAD_DIM * 2)?;
            self.merged = ops.alloc(rows_cap * DI * 2)?;
            self.proj = ops.alloc(rows_cap * H * 2)?;
            self.fc1 = ops.alloc(rows_cap * 2 * FFN * 2)?;
            self.seq_cap = seq_cap;
            if self.seq > seq_cap {
                // no request fits the old geometry any more: the next set_geometry replaces it
                (self.seq, self.used, self.rows) = (seq_cap, seq_cap, rows_cap);
            }
            Ok(())
        }

        pub fn is_empty(&self) -> bool {
            self.weights.is_empty()
        }

        /// R3-1 varlen: run the following blocks at another packed geometry (a new request's seq / used);
        /// the buffers were sized for `seq_cap` at load.
        pub fn set_geometry(&mut self, seq: usize, used: usize) -> Result<(), String> {
            check_geometry(self.world, seq, used, self.seq_cap)?;
            self.seq = seq;
            self.used = used;
            self.rows = seq / self.world;
            Ok(())
        }

        /// R3-1: load SGLang's non-causal FA4 objects for the attention fallback (`segment_path`).
        pub fn open_fallback(&mut self, device: i32) -> Result<(), String> {
            self.fa4 = Some(mxh3_kernels::sgl::fa4::NonCausal::open(device)?);
            Ok(())
        }

        /// R4: run the attention exchange in head groups (`groups`: sizes in head order summing to the local
        /// heads; None: one all-to-all each way, as SGLang), the transfers on a second stream overlapping the SDPA
        /// of other groups; `overlap` false (diagnostics) keeps them on the compute stream. bf16 blocks only.
        pub fn set_a2a(&mut self, groups: Option<Vec<usize>>, overlap: bool) -> Result<(), String> {
            let Some(groups) = groups else {
                self.a2a = None;
                return Ok(());
            };
            let lh = HEADS / self.world;
            if self.mx.is_some() || self.fa8.is_some() {
                return Err(format!("{}: bf16 blocks only (IG_MXH3_MXFP8 / IG_MXH3_FP8_ATTN off)",
                                   a2p::ENV_A2A_GROUPS));
            }
            if groups.is_empty() || groups.contains(&0) || groups.iter().sum::<usize>() != lh {
                return Err(format!("{}: groups {groups:?} must be positive and sum to {lh}", a2p::ENV_A2A_GROUPS));
            }
            let n = groups.len();
            let events = |k: usize| (0..k).map(|_| rt::Event::new()).collect::<Result<Vec<_>, String>>();
            self.a2a = Some(A2aGroups {
                comm: if overlap { Some(rt::Stream::new()?) } else { None },
                packed: rt::Event::new()?,
                ins: events(n)?,
                attn: events(n)?,
                out: rt::Event::new()?,
                groups,
                overlap,
            });
            Ok(())
        }

        /// R4: [`Blocks::set_a2a`] from `IG_MXH3_A2A_GROUPS` (overlapped); returns the groups set.
        pub fn set_a2a_from_env(&mut self) -> Result<Option<Vec<usize>>, String> {
            let groups = a2p::groups_from_env(HEADS / self.world)?;
            self.set_a2a(groups.clone(), true)?;
            Ok(groups)
        }

        /// R4 (diagnostics): time the attention exchange's operations of the blocks run until
        /// [`Blocks::profile_end`] (timed events around each SDPA call, collective and compute-stream wait).
        pub fn profile_begin(&mut self) {
            self.prof.on = true;
            self.prof.used = 0;
            self.prof.marks.clear();
        }

        /// R4 (diagnostics): after the caller's host synchronization, per label: (calls, total ms).
        pub fn profile_end(&mut self) -> Result<BTreeMap<String, (usize, f64)>, String> {
            self.prof.on = false;
            let mut out: BTreeMap<String, (usize, f64)> = BTreeMap::new();
            for (label, a, b) in &self.prof.marks {
                let ms = self.prof.pool[*b].elapsed_since(&self.prof.pool[*a])? as f64;
                let e = out.entry(label.clone()).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += ms;
            }
            self.prof.marks.clear();
            Ok(out)
        }

        /// R4 (diagnostics): records the next timed event on `stream` when profiling; its index.
        fn prof_mark(&mut self, stream: DevPtr) -> Result<Option<usize>, String> {
            if !self.prof.on {
                return Ok(None);
            }
            if self.prof.used == self.prof.pool.len() {
                self.prof.pool.push(rt::Event::new_timed()?);
            }
            self.prof.pool[self.prof.used].record_on(stream)?;
            self.prof.used += 1;
            Ok(Some(self.prof.used - 1))
        }

        fn prof_close(&mut self, label: Option<String>, start: Option<usize>, stream: DevPtr) -> Result<(), String> {
            if let (Some(label), Some(a)) = (label, start) {
                if let Some(b) = self.prof_mark(stream)? {
                    self.prof.marks.push((label, a, b));
                }
            }
            Ok(())
        }

        fn a2a_buf(&self, b: a2p::Buf) -> &DeviceBuf {
            match b {
                a2p::Buf::Packed => &self.packed,
                a2p::Buf::Recv => &self.recv,
                a2p::Buf::Attn => &self.attn,
                a2p::Buf::MergeRecv => &self.merge_recv,
            }
        }

        fn a2a_event(&self, ev: a2p::Ev) -> Result<&rt::Event, String> {
            let a = self.a2a.as_ref().ok_or("a2a schedule without groups")?;
            Ok(match ev {
                a2p::Ev::Packed => &a.packed,
                a2p::Ev::In(g) => &a.ins[g],
                a2p::Ev::Attn(g) => &a.attn[g],
                a2p::Ev::Out => &a.out,
            })
        }

        /// R3-1: a new request starts with no layer pinned to FA4.
        pub fn clear_fallback(&mut self) {
            self.pinned.iter_mut().for_each(|p| *p = false);
        }

        /// Turn on the FP8 attention of `crate::sgl_fa8` when `IG_MXH3_FP8_ATTN` is 1 or 2; returns whether it is on.
        pub fn enable_fa8_if_enabled(&mut self, ops: &Ops, device: i32) -> Result<bool, String> {
            let lh = HEADS / self.world;
            // the main segment is at most `used` rows at the opened geometry, at most seq_cap with a capacity
            let used_cap = if self.seq_cap == self.seq { self.used } else { self.seq_cap };
            self.fa8 = Fa8Attn::open_if_enabled(ops, device, used_cap * lh * 3 * HEAD_DIM)?;
            Ok(self.fa8.is_some())
        }

        /// One DiT block on this rank, enqueued on `s` (no host synchronization).
        ///   AdaLN GEMM (+bias) -> norm1+modulate -> qkv GEMM -> qk-norm+RoPE (in place) -> pack ->
        ///   NCCL all-to-all -> cuDNN SDPA main segment + pad segment -> NCCL all-to-all -> head merge ->
        ///   out_proj GEMM -> gated residual (in place) -> norm2+modulate -> fc1 GEMM -> SiLU*mul (in place)
        ///   -> fc2 GEMM (lda 28672) -> gated residual (in place).
        /// SGLang's varlen wrapper writes each SDPA segment into a fresh tensor and `copy_`s it into the
        /// output rows; here cuDNN writes the segment straight into those rows (same bytes).
        pub fn block(&mut self, sgl: &Sgl, ex: &Exchange, s: DevPtr, b: usize, inp: StepInputs) -> Result<(), String> {
            if self.mx.is_some() {
                if self.skip != 0 {
                    return Err("the ablation mask is for the bf16 block only".into());
                }
                return self.block_mx(sgl, ex, s, b, inp);
            }
            let rows = self.rows as i64;
            let p = ptr;
            // R4 T0-h: run(class) is false for a class the diagnostic mask skips (always true when serving)
            let skip = self.skip;
            let run = |class: u32| skip & class == 0;
            // Pointers taken up front: attention_core borrows self mutably in the middle of the block.
            let w: Vec<DevPtr> = self.weights[b].iter().map(p).collect();
            let ch: [DevPtr; 6] = std::array::from_fn(|k| off(&self.adaln_out, k * H * 2));
            let chunk = |k: usize| ch[k];
            // AdaLN: [m, 96768] = adaln_in @ W^T + b; viewed as [3m, 32256] and chunked in 6.
            if run(SKIP_ADALN) {
                sgl.linear_bias(s, p(&self.adaln_out), inp.adaln_in, w[0], w[1], inp.m as i64,
                    ADALN_OUT as i64, ADALN_IN as i64, ADALN_IN as i64)?;
            }
            let modrow = MOD_ROW as i64;
            if run(SKIP_SMALL) {
                sgl.rmsnorm_indexed_scale_shift(s, p(&self.h), inp.hidden, w[2], chunk(1), chunk(0), inp.idx, rows,
                    H as i64, modrow)?;
            }
            if run(SKIP_GEMM) {
                sgl.linear(s, p(&self.qkv), p(&self.h), w[3], rows, QKV as i64, H as i64, H as i64)?;
            }
            self.attention_core(sgl, ex, s, b, w[4], w[5], inp)?;
            if run(SKIP_GEMM) {
                sgl.linear(s, p(&self.proj), p(&self.merged), w[6], rows, H as i64, DI as i64, DI as i64)?;
            }
            let hs = H as i64;
            if run(SKIP_SMALL) {
                sgl.indexed_gate_bf16(s, inp.hidden, inp.hidden, chunk(2), p(&self.proj), inp.idx, rows, hs,
                    [hs, hs, modrow, hs])?;
                sgl.rmsnorm_indexed_scale_shift(s, p(&self.h), inp.hidden, w[7], chunk(4), chunk(3), inp.idx, rows,
                    hs, modrow)?;
            }
            if run(SKIP_GEMM) {
                sgl.linear(s, p(&self.fc1), p(&self.h), w[8], rows, (2 * FFN) as i64, hs, hs)?;
            }
            if run(SKIP_SMALL) {
                sgl.silu_and_mul_inplace(s, p(&self.fc1), rows, FFN as i64)?;
            }
            if run(SKIP_GEMM) {
                sgl.linear(s, p(&self.proj), p(&self.fc1), w[9], rows, hs, FFN as i64, (2 * FFN) as i64)?;
            }
            if run(SKIP_SMALL) {
                sgl.indexed_gate_bf16(s, inp.hidden, inp.hidden, chunk(5), p(&self.proj), inp.idx, rows, hs,
                    [hs, hs, modrow, hs])?;
            }
            Ok(())
        }

        /// R4 T0-h (diagnostics only): block `b`'s four big GEMMs (qkv, out_proj, fc1, fc2) alone at `rows` rows
        /// (<= the row capacity), on whatever the scratch buffers hold. With `rows` = 2x the U8 rows this is the
        /// work a U4 rank does per block, for the energy per FLOP at the two row counts.
        pub fn gemms_only(&mut self, sgl: &Sgl, s: DevPtr, b: usize, rows: usize) -> Result<(), String> {
            if self.mx.is_some() || rows > self.seq_cap / self.world {
                return Err(format!("gemms_only: bf16 only, rows {rows} within the capacity {}",
                                   self.seq_cap / self.world));
            }
            let (r, hs, p) = (rows as i64, H as i64, ptr);
            let w = &self.weights[b];
            sgl.linear(s, p(&self.qkv), p(&self.h), p(&w[3]), r, QKV as i64, hs, hs)?;
            sgl.linear(s, p(&self.proj), p(&self.merged), p(&w[6]), r, hs, DI as i64, DI as i64)?;
            sgl.linear(s, p(&self.fc1), p(&self.h), p(&w[8]), r, (2 * FFN) as i64, hs, hs)?;
            sgl.linear(s, p(&self.proj), p(&self.fc1), p(&w[9]), r, hs, FFN as i64, (2 * FFN) as i64)
        }

        /// R4 T0-h (diagnostics only): copies the first `rows` rows of the GEMM inputs (h, merged, fc1) over the
        /// rows after them, up to the row capacity, so a `gemms_only` call at more rows reads real activations.
        pub fn replicate_gemm_inputs(&self, s: DevPtr, rows: usize) -> Result<(), String> {
            let cap = self.seq_cap / self.world;
            let mut at = rows;
            while at < cap {
                let n = rows.min(cap - at) as i64;
                for (buf, width) in [(&self.h, H), (&self.merged, DI), (&self.fc1, 2 * FFN)] {
                    aten::copy_rows(s, 2, off(buf, at * width * 2), width as i64, None, ptr(buf), width as i64,
                                    None, n, width as i64)?;
                }
                at += rows;
            }
            Ok(())
        }

        /// q/k-norm + RoPE on self.qkv, then the exchange of `crate::sgl_a2a_plan::plan` (pack, all-to-all, cuDNN
        /// SDPA segments, all-to-all, head merge into self.merged; R4: or the same in head groups): the attention
        /// core shared by both paths (unchanged by mxfp8).
        #[allow(clippy::too_many_arguments)]
        fn attention_core(&mut self, sgl: &Sgl, ex: &Exchange, s: DevPtr, b: usize, w4: DevPtr, w5: DevPtr,
                          inp: StepInputs) -> Result<(), String> {
            let (rows, seq, used, world) = (self.rows as i64, self.seq, self.used, self.world);
            let lh = HEADS / world;
            let p = ptr;
            let bf = |buf: &DeviceBuf, elems: usize| off(buf, elems * 2);
            let (q, k, v) = (bf(&self.qkv, 0), bf(&self.qkv, DI), bf(&self.qkv, 2 * DI));
            // R4 T0-h: the diagnostic mask (0 when serving)
            let skip = self.skip;
            let run = |class: u32| skip & class == 0;
            if run(SKIP_SMALL) {
                sgl.qknorm_rope(s, q, k, w4, w5, inp.cos_sin, inp.positions, rows, HEADS as i64,
                    HEADS as i64, [QKV as i64, QKV as i64, HEAD_DIM as i64], 1e-5)?;
            }
            let geom = a2p::Geom { world, rows: self.rows, seq, used, local_heads: lh, head_dim: HEAD_DIM };
            // R4: the grouped exchange runs on cuDNN only; a call that takes SGLang's FA4 fallback (a pinned layer,
            // a 1-row segment) runs the ungrouped exchange, which pins as before
            let cudnn = |len: usize| len == 0 || segment_path(false, len).0 == SegmentPath::Cudnn;
            let grouped = self.a2a.is_some() && !self.pinned[b] && cudnn(used) && cudnn(seq - used);
            if self.a2a.is_some() && !grouped {
                self.a2a_fallbacks += 1;
            }
            let plan = match (&self.a2a, grouped) {
                (Some(a), true) => a2p::plan(&geom, Some(&a.groups), a.overlap),
                _ => a2p::plan(&geom, None, true),
            };
            let comm = self.a2a.as_ref().and_then(|a| a.comm.as_ref()).map(|c| c.ptr());
            let stream_of = |on: a2p::Strm| match on {
                a2p::Strm::Compute => s,
                a2p::Strm::Comm => comm.unwrap_or(s),
            };
            for op in &plan {
                match op {
                    a2p::Op::Pack { world: pw } => {
                        if run(SKIP_SMALL) {
                            sgl.pack_qkv(s, p(&self.packed), q, k, v, rows, HEADS as i64, HEAD_DIM as i64, *pw as i64,
                                [QKV as i64, HEAD_DIM as i64, QKV as i64, HEAD_DIM as i64, QKV as i64, HEAD_DIM as i64])?;
                        }
                    }
                    a2p::Op::AllToAll { send, recv, count } => {
                        if run(SKIP_A2A) {
                            let t = self.prof_mark(s)?;
                            ex.all_to_all_equal_bf16_async(p(self.a2a_buf(*send)), p(self.a2a_buf(*recv)), *count, s)?;
                            if t.is_some() {
                                let label = format!("a2a_{}", if *send == a2p::Buf::Packed { "in" } else { "out" });
                                self.prof_close(Some(label), t, s)?;
                            }
                        }
                    }
                    a2p::Op::Sdpa(sd) => {
                        if run(SKIP_ATTN) {
                            let t = self.prof_mark(s)?;
                            self.sdpa_call(sgl, s, b, sd, grouped)?;
                            if t.is_some() {
                                let seg = if sd.start == 0 { "main" } else { "pad" };
                                self.prof_close(Some(format!("sdpa_h{}_{seg}", sd.heads)), t, s)?;
                            }
                        }
                    }
                    a2p::Op::Merge { world: mw, local_heads: mlh } => {
                        if run(SKIP_SMALL) {
                            sgl.usp_merge_heads(s, p(&self.merged), p(&self.merge_recv), *mw as i64, rows, 1,
                                *mlh as i64, HEAD_DIM as i64)?;
                        }
                    }
                    a2p::Op::Record { ev, on } => self.a2a_event(*ev)?.record_on(stream_of(*on))?,
                    a2p::Op::Wait { on, ev } => {
                        let t = if *on == a2p::Strm::Compute { self.prof_mark(s)? } else { None };
                        rt::stream_wait(stream_of(*on), self.a2a_event(*ev)?)?;
                        if t.is_some() {
                            self.prof_close(Some("wait_compute".into()), t, s)?;
                        }
                    }
                    a2p::Op::Group { phase, on, xfers, .. } => {
                        if run(SKIP_A2A) {
                            let st = stream_of(*on);
                            let p2p: Vec<P2p> = xfers.iter().map(|x| P2p {
                                recv: x.recv, peer: x.peer, ptr: bf(self.a2a_buf(x.buf), x.off), count: x.count,
                            }).collect();
                            let t = self.prof_mark(st)?;
                            ex.p2p_group_bf16(&p2p, st)?;
                            if t.is_some() {
                                let label = format!("group_{}", if *phase == a2p::Phase::In { "in" } else { "out" });
                                self.prof_close(Some(label), t, st)?;
                            }
                        }
                    }
                }
            }
            Ok(())
        }

        /// One SDPA call of the exchange plan. Ungrouped: SGLang's path choice as always (FA4 fallback and pin,
        /// FP8 main segment, else cuDNN bf16); grouped: cuDNN bf16 (the caller checked that no call falls back).
        fn sdpa_call(&mut self, sgl: &Sgl, s: DevPtr, b: usize, sd: &a2p::Sdpa, grouped: bool) -> Result<(), String> {
            let bf = |buf: &DeviceBuf, elems: usize| off(buf, elems * 2);
            let (start, len, lh) = (sd.start, sd.len, sd.heads);
            let scale = (HEAD_DIM as f64).powf(-0.5) as f32;
            let (qp, kp, vp) = (bf(&self.recv, sd.q), bf(&self.recv, sd.q + HEAD_DIM), bf(&self.recv, sd.q + 2 * HEAD_DIM));
            let op = bf(&self.attn, sd.o);
            if grouped {
                let plan = sgl.sdpa_bf16(s, qp, kp, vp, op, sd.dims, sd.qs, sd.os, scale)?;
                self.plans_grouped.entry((lh, len)).or_insert(plan);
                return Ok(());
            }
            // R3-1: SGLang's segment order (main, then pad) decides when a layer gets pinned: the failing
            // pad segment runs on FA4 after its call's main segment ran on cuDNN.
            let (path, pin) = segment_path(self.pinned[b], len);
            self.pinned[b] = pin;
            if path == SegmentPath::Fa4 {
                if self.fa8.is_some() {
                    return Err(format!("FA4 fallback (segment of {len} rows) under IG_MXH3_FP8_ATTN is not modeled"));
                }
                let fa4 = self.fa4.as_ref().ok_or("FA4 fallback needed but not opened (open_fallback)")?;
                let label = fa4.forward(s, qp, kp, vp, op, len as i64, lh as i64, HEAD_DIM as i64,
                    // [b, s, h, d] element strides: the segment views of the token-major exchange buffer
                    // (SGLang passes them unchanged) and FA4's contiguous output, written straight into the
                    // output rows (SGLang copies it there: same bytes)
                    [sd.qs[0], sd.qs[2], sd.qs[1], sd.qs[3]],
                    [sd.os[0], sd.os[2], sd.os[1], sd.os[3]],
                    (HEAD_DIM as f64).powf(-0.5))?;
                self.plans.entry(len).or_insert(format!("fa4:{label}"));
                return Ok(());
            }
            let plan = match (&self.fa8, start) {
                // IG_MXH3_FP8_ATTN: the main segment on cuDNN FP8 SDPA (crate::sgl_fa8); the pad segment
                // stays bf16.
                (Some(f), 0) => {
                    let ([q8, k8, v8], qs8) = f.quant_segment(s, qp, len, lh, HEAD_DIM)?;
                    let plan = mxh3_kernels::sgl::sdpa_fp8(s, q8, k8, v8, op, sd.dims, qs8, sd.os, scale,
                        f.scale_ptrs())?;
                    format!("fp8{}:{plan}", if f.mode == crate::sgl_fa8::Mode::PerTensor { "x3" } else { "" })
                }
                _ => sgl.sdpa_bf16(s, qp, kp, vp, op, sd.dims, sd.qs, sd.os, scale)?,
            };
            self.plans.entry(len).or_insert(plan);
            Ok(())
        }

        /// The block under SGLang's `--quantization mxfp8` (MiniMaxH3DiTBlock.forward, mxfp8 branches):
        ///   AdaLN: quant(adaln_in) -> scaled_mm (+bias)
        ///   h = norm1(x) (nn.RMSNorm -> ATen rms_norm) -> indexed_scale_shift_mxfp8_(keep_bf16=True) -> qkv
        ///   scaled_mm -> attention core -> quant(merged) -> out_proj scaled_mm -> gated residual
        ///   h = norm2(x) -> indexed_scale_shift_mxfp8_(keep_bf16=False) -> fc1 scaled_mm -> silu_mul_mxfp8 ->
        ///   fc2 scaled_mm -> gated residual
        fn block_mx(&mut self, sgl: &Sgl, ex: &Exchange, s: DevPtr, b: usize, inp: StepInputs) -> Result<(), String> {
            let rows = self.rows;
            let (r, hs, modrow) = (rows as i64, H as i64, MOD_ROW as i64);
            let p = ptr;
            let ch: [DevPtr; 6] = std::array::from_fn(|k| off(&self.adaln_out, k * H * 2));
            let chunk = |k: usize| ch[k];
            let (w2, w4, w5, w7, bias) = {
                let w = &self.weights[b];
                (p(&w[2]), p(&w[4]), p(&w[5]), p(&w[7]), p(&w[1]))
            };
            {
                let m = self.mx.as_ref().ok_or("mx")?;
                let w = &m.w[b];
                mxd::linear(&m.mx, s, p(&self.adaln_out), inp.adaln_in, &m.a_adaln, &w[0], bias, inp.m)?;
                aten::rms_norm_bf16(s, p(&self.h), inp.hidden, w2, r, hs, 1e-5)?;
                // shift_msa = chunk 0, scale_msa = chunk 1 (rows of the [3m, 6H] view, stride MOD_ROW)
                m.mx.scale_shift(s, p(&self.h), m.a_h.q(), m.a_h.s(), chunk(0), chunk(1), inp.idx, r, hs,
                    [hs, modrow, modrow, 1], true)?;
                mxd::gemm(&m.mx, s, p(&self.qkv), &m.a_h, &w[1], mxd::NULL, rows)?;
            }
            self.attention_core(sgl, ex, s, b, w4, w5, inp)?;
            let m = self.mx.as_ref().ok_or("mx")?;
            let w = &m.w[b];
            mxd::linear(&m.mx, s, p(&self.proj), p(&self.merged), &m.a_merged, &w[2], mxd::NULL, rows)?;
            sgl.indexed_gate_bf16(s, inp.hidden, inp.hidden, chunk(2), p(&self.proj), inp.idx, r, hs,
                [hs, hs, modrow, hs])?;
            aten::rms_norm_bf16(s, p(&self.h), inp.hidden, w7, r, hs, 1e-5)?;
            m.mx.scale_shift(s, p(&self.h), m.a_h.q(), m.a_h.s(), chunk(3), chunk(4), inp.idx, r, hs,
                [hs, modrow, modrow, 1], false)?;
            mxd::gemm(&m.mx, s, p(&self.fc1), &m.a_h, &w[3], mxd::NULL, rows)?;
            m.mx.silu_mul(s, p(&self.fc1), m.a_act.q(), m.a_act.s(), r, FFN as i64, (2 * FFN) as i64)?;
            mxd::gemm(&m.mx, s, p(&self.proj), &m.a_act, &w[4], mxd::NULL, rows)?;
            sgl.indexed_gate_bf16(s, inp.hidden, inp.hidden, chunk(5), p(&self.proj), inp.idx, r, hs,
                [hs, hs, modrow, hs])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_path_follows_sglangs_pin() {
        // fresh request, L = 49 mod 64: step 0 main on cuDNN, the 1-row pad segment fails over to FA4 and pins
        let (p, pin) = segment_path(false, 37759);
        assert_eq!((p, pin), (SegmentPath::Cudnn, false));
        let (p, pin) = segment_path(pin, 1);
        assert_eq!((p, pin), (SegmentPath::Fa4, true));
        // every later call of that layer: both segments on FA4
        assert_eq!(segment_path(pin, 37759), (SegmentPath::Fa4, true));
        assert_eq!(segment_path(pin, 1), (SegmentPath::Fa4, true));
        // no other length fails (probe): unpinned layers stay on cuDNN
        for len in [2usize, 49, 63, 37711, 38222] {
            assert_eq!(segment_path(false, len), (SegmentPath::Cudnn, false), "len {len}");
        }
    }

    #[test]
    fn varlen_geometry_checks() {
        check_geometry(8, 37760, 37712, 37760).unwrap();
        check_geometry(8, 37760, 37760, 38272).unwrap(); // used == seq: the pad segment is empty
        check_geometry(8, 38272, 38222, 38272).unwrap();
        assert!(check_geometry(8, 38336, 38300, 38272).is_err(), "over the capacity");
        assert!(check_geometry(8, 37764, 37712, 38272).is_err(), "seq not split evenly");
        assert!(check_geometry(8, 37760, 0, 38272).is_err(), "empty");
        assert!(check_geometry(8, 37760, 37761, 38272).is_err(), "used > seq");
        assert!(check_geometry(0, 37760, 37712, 38272).is_err(), "no ranks");
    }

    #[test]
    fn qkv_reorder_moves_head_rows_into_sections() {
        // 56 heads x [q,k,v] x 128 rows, 1 column: tag each row with (head, part).
        let cols = 1;
        let mut src = vec![0u8; QKV * cols * 2];
        for h in 0..HEADS {
            for part in 0..3 {
                for r in 0..HEAD_DIM {
                    let row = h * 384 + part * 128 + r;
                    let tag = ((part as u16) << 12) | ((h as u16) << 6) | (r as u16 & 63);
                    src[row * 2..row * 2 + 2].copy_from_slice(&tag.to_le_bytes());
                }
            }
        }
        let dst = reorder_qkv(&src, cols);
        let tag_at = |row: usize| u16::from_le_bytes([dst[row * 2], dst[row * 2 + 1]]);
        assert_eq!(tag_at(0), 0); // Q head 0 row 0
        assert_eq!(tag_at(DI + 5 * 128 + 3), (1 << 12) | (5 << 6) | 3); // K head 5 row 3
        assert_eq!(tag_at(2 * DI + 55 * 128 + 63), (2 << 12) | (55 << 6) | 63); // V head 55 row 63
    }

    #[test]
    fn verdicts_count_differing_elements() {
        let a = 1.0f32.to_le_bytes();
        let b = 1.5f32.to_le_bytes();
        assert_eq!(verdict_f32(&a, &a).0, true);
        let (same, note) = verdict_f32(&a, &b);
        assert!(!same && note.starts_with("DIFF 1 f32"), "{note}");
    }
}
