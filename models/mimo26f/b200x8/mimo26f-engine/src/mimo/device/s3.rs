//! The first decode steps of one request on one rank of the competitor's serving layout, run from a CUDA
//! graph of batch size 1 captured once per rank and replayed for every step of every request.
//!
//! What SGLang 0.5.23 runs for a decode step of one request with DP 8 attention (`decode_cuda_graph_runner.py`,
//! `cuda_graph_buffer_registry.py`, `layers/dp_attention.py`, `flashattention_backend.py`):
//! - every rank replays the graph of batch size 1; the serving rank feeds the request's token, the other
//!   seven a padded row (position 0, KV slot 0, the page-table row zeroed, `seq_lens` 1);
//! - per layer, every rank: fused add + RMSNorm, the qkv FP8 linear at M 1, RoPE, `v * 0.707`, the KV store
//!   into the layer's pool, `q.contiguous()`, FA4 (full attention: 37 KV splits and the combine; sliding
//!   window: the q_stage-1 object with the sink), o_proj through the CuTe DSL TGV GEMM (M 1), the
//!   post-attention fused add + RMSNorm; then the MoE part over the 8 gathered rows (one per rank, the
//!   custom all-reduce `1shot_push`, the gate cuBLAS GEMM, the router, MXFP8, the fused MoE tactic
//!   `[8, 50]`, the EP combine of one row per root); layer 0's dense MLP at M 1;
//! - the final fused add + RMSNorm and the LM head at M 1.
//!
//! Every input the graph reads lives in a static buffer written before each replay ([`S3Rank::feed`]);
//! every dump site is a device-to-device copy into a static dump buffer recorded in the graph, downloaded
//! after the replay ([`S3Rank::collect`]).
//!
//! The decode KV positions follow the prefill's layout: position `p` sits in slot `128 + p` of the layer's
//! pool (page 0 holds the reserved slot 0), so the request's page-table row is `1..=ceil((p + 1) / 128)`.

use serde_json::{json, Value};

use super::backend::{fa4_combine_args, fa4_fwd_args, kv_store_args, rope_args, DeviceAct, Fa4Call, Launch, PAGE};
use super::fa4::{plan_full_attention, plan_sliding_window, Fa4Plan};
use super::s2::{Arms, MoeTrace, S2Rank, WORLD};
use super::{BlasOut, BlasPath, Comm, DevPtr, Device, Entry};
use crate::mimo::layer0::{AttnShape, Layer0Ops, Norm, HIDDEN, Q_HEADS, QK_DIM, VOCAB, V_DIM};
use crate::mimo::num::bf16_to_f32;
use crate::{Error, Result};

/// The token the idle ranks feed in the gated replay.
pub const PAD_TOKEN: i64 = 0;
/// The token the idle ranks feed in the control replay (any id other than [`PAD_TOKEN`]).
pub const CONTROL_PAD_TOKEN: i64 = 151_643;
/// The reference server's context length (`max_context_len`).
pub const REFERENCE_CONTEXT_LEN: usize = 1 << 20;
/// Width of the decode page-table row: the backend's `[bs, ceil(max_context_len / page)]` tables.
pub const DECODE_PAGE_TABLE_WIDTH: usize = REFERENCE_CONTEXT_LEN.div_ceil(PAGE);

fn err(m: impl Into<String>) -> Error {
    Error::new(format!("s3: {}", m.into()))
}

/// What a recorded tensor holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecKind {
    Bf16,
    F32,
    I32,
    U8,
}

impl RecKind {
    pub fn size(self) -> usize {
        match self {
            RecKind::Bf16 => 2,
            RecKind::F32 | RecKind::I32 => 4,
            RecKind::U8 => 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            RecKind::Bf16 => "bfloat16",
            RecKind::F32 => "float32",
            RecKind::I32 => "int32",
            RecKind::U8 => "uint8",
        }
    }
}

/// One tensor a decode step copies into the dump buffer: an oracle site (`attn_in.3` / `x`), the logits, or a
/// trace of the MoE part (`trace.<layer>` / `gate`, ...).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rec {
    pub site: String,
    pub slot: String,
    pub kind: RecKind,
    pub rows: usize,
    pub cols: usize,
    pub offset: usize,
}

impl Rec {
    pub fn bytes(&self) -> usize {
        self.rows * self.cols * self.kind.size()
    }

    /// True for the sites of the dump contract (written to the tree); false for the MoE traces.
    pub fn is_oracle_site(&self) -> bool {
        !self.site.starts_with("trace.")
    }
}

/// The layout of the dump buffer: fixed by the first decode body, checked by every later one (a graph
/// replays the copies of its capture, so the layout must not move).
pub(super) struct Recorder {
    pub(super) base: DevPtr,
    capacity: usize,
    pub(super) recs: Vec<Rec>,
    next: usize,
    pub(super) used: usize,
    pub(super) frozen: bool,
}

impl Recorder {
    /// An empty recorder over `capacity` bytes of device memory at `base`.
    pub(super) fn new(base: DevPtr, capacity: usize) -> Recorder {
        Recorder { base, capacity, recs: Vec::new(), next: 0, used: 0, frozen: false }
    }

    pub(super) fn start(&mut self) {
        self.next = 0;
    }

    pub(super) fn finish(&mut self) -> Result<()> {
        if self.frozen && self.next != self.recs.len() {
            return Err(err(format!("a decode body recorded {} tensors, the first one {}", self.next, self.recs.len())));
        }
        self.frozen = true;
        Ok(())
    }

    /// The offset of the next record, `(site, slot, kind, rows, cols)`.
    pub(super) fn place(&mut self, site: &str, slot: &str, kind: RecKind, rows: usize, cols: usize) -> Result<usize> {
        let i = self.next;
        self.next += 1;
        if let Some(r) = self.recs.get(i) {
            if (r.site.as_str(), r.slot.as_str(), r.kind, r.rows, r.cols) != (site, slot, kind, rows, cols) {
                return Err(err(format!("record {i} is {site}.{slot}, the first decode body recorded {}.{} there", r.site, r.slot)));
            }
            return Ok(r.offset);
        }
        if self.frozen {
            return Err(err(format!("record {i} ({site}.{slot}) is past the layout of the first decode body")));
        }
        let offset = self.used.div_ceil(256) * 256;
        let rec = Rec { site: site.into(), slot: slot.into(), kind, rows, cols, offset };
        if offset + rec.bytes() > self.capacity {
            return Err(err(format!("the dump buffer ({} bytes) is too small at {site}.{slot}", self.capacity)));
        }
        self.used = offset + rec.bytes();
        self.recs.push(rec);
        Ok(offset)
    }
}

/// The static inputs of the decode graph.
#[derive(Clone, Copy, Debug)]
struct DecodeBufs {
    /// bf16 `[1, 4096]`: the embedding row of the fed token.
    emb: DevPtr,
    /// int64 `[1]`.
    pos: DevPtr,
    /// int64 `[1]`: the KV slot of the full-attention and the sliding-window pools.
    ga_slot: DevPtr,
    swa_slot: DevPtr,
    /// int32 `[1]`: keys the step attends to (`seq_lens`).
    seqused: DevPtr,
    /// int32 `[2]`: `[0, 1]`.
    cu: DevPtr,
    /// int32 `[1, DECODE_PAGE_TABLE_WIDTH]`.
    ga_table: DevPtr,
    swa_table: DevPtr,
}

/// What one rank feeds a decode step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Feed {
    pub token: i64,
    pub position: i64,
    /// False on an idle rank (the padded row: KV slot 0, page-table row zeroed, one key).
    pub serving: bool,
}

impl Feed {
    pub fn serving(token: i64, position: i64) -> Feed {
        Feed { token, position, serving: true }
    }

    pub fn idle(pad: i64) -> Feed {
        Feed { token: pad, position: 0, serving: false }
    }
}

/// Decode settings of a rank.
#[derive(Clone, Debug)]
pub struct S3Config {
    /// The cuBLAS paths of the graph arm (gate at M 8, lm_head at M 1), as the reference run logged them
    /// under capture.
    pub arms_graph: Arms,
    /// The cuBLAS paths of the eager arm (the same ops, logged without capture).
    pub arms_eager: Arms,
}

/// The decode arms a run needs.
pub fn decode_arms_missing(arms: &Arms) -> Vec<String> {
    [("gate", WORLD), ("lm_head", 1)].into_iter().filter(|(op, m)| arms.get(op, *m).is_err()).map(|(op, m)| format!("{op}@{m}")).collect()
}

/// The tensors one decode body recorded, downloaded.
pub struct Collected {
    pub recs: Vec<Rec>,
    pub bytes: Vec<u8>,
}

impl Collected {
    pub fn get(&self, r: &Rec) -> &[u8] {
        &self.bytes[r.offset..r.offset + r.bytes()]
    }

    /// The oracle sites in forward order: `(site, slot, data)`; the logits widened from bf16 to fp32.
    pub fn oracle_sites(&self) -> Vec<(String, String, SiteData)> {
        self.recs
            .iter()
            .filter(|r| r.is_oracle_site())
            .map(|r| {
                let b = self.get(r);
                let d = if r.site == "logits" {
                    SiteData::F32(b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
                } else {
                    SiteData::Bf16(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(), r.rows, r.cols)
                };
                (r.site.clone(), r.slot.clone(), d)
            })
            .collect()
    }
}

/// One dumped decode tensor.
pub enum SiteData {
    Bf16(Vec<u16>, usize, usize),
    F32(Vec<f32>),
}

/// The op whose output a decode record holds (for the reports).
pub fn site_op(site: &str, slot: &str) -> String {
    let layer = |s: &str| s.rsplit('.').next().and_then(|x| x.parse::<usize>().ok());
    match (site, slot) {
        ("attn_in.0", "x") => "embedding row".into(),
        ("attn_in.1", "x") => "layer 0 dense MLP (down FP8 GEMM)".into(),
        ("attn_in.1", "residual") => "layer 0 post-attention fused add + RMSNorm".into(),
        ("mlp0", "in") => "layer 0 post-attention fused add + RMSNorm".into(),
        ("mlp0", "out") => "layer 0 dense MLP (down FP8 GEMM)".into(),
        ("final", "x") => "layer 47 MoE (EP combine)".into(),
        ("final", "residual") => "layer 47 post-attention fused add + RMSNorm".into(),
        ("final", "out") => "final fused add + RMSNorm".into(),
        ("logits", _) => "lm_head cuBLAS".into(),
        (s, "x") if s.starts_with("attn_in.") => format!("layer {} MoE (EP combine)", layer(s).unwrap_or(0).saturating_sub(1)),
        (s, "residual") if s.starts_with("attn_in.") => {
            format!("layer {} post-attention fused add + RMSNorm", layer(s).unwrap_or(0).saturating_sub(1))
        }
        (s, "x") if s.starts_with("ffn_in.") => format!("layer {} attention + o_proj (TGV)", layer(s).unwrap_or(0)),
        (s, "residual") if s.starts_with("ffn_in.") => {
            let l = layer(s).unwrap_or(0);
            if l == 0 {
                "layer 0 residual copy of the embedding".into()
            } else {
                format!("layer {l} input fused add + RMSNorm")
            }
        }
        (s, op) if s.starts_with("trace.") => format!("layer {} MoE {op}", layer(s).unwrap_or(0)),
        _ => format!("{site}.{slot}"),
    }
}

/// The ops of the MoE traces, in forward order: (slot, kind, columns per row).
pub const TRACE_OPS: [(&str, RecKind, usize); 7] = [
    ("gather", RecKind::Bf16, HIDDEN),
    ("gate", RecKind::F32, 256),
    ("router_ids", RecKind::I32, 8),
    ("router_weights", RecKind::F32, 8),
    ("mxfp8_q", RecKind::U8, HIDDEN),
    ("mxfp8_sf", RecKind::U8, HIDDEN / 32),
    ("fused_moe", RecKind::Bf16, HIDDEN),
];

/// The first record, in forward order, whose bytes differ between two collections of the same layout:
/// the traces compared on `row` only (the serving rank's row of the gathered tensors), the oracle sites
/// (one row, this rank's own) only when `oracle_sites` (on the serving rank).
pub fn first_difference(a: &Collected, b: &Collected, row: usize, oracle_sites: bool) -> Result<Option<Value>> {
    if a.recs != b.recs || a.bytes.len() != b.bytes.len() {
        return Err(err("the two collections have different layouts"));
    }
    for r in a.recs.iter().filter(|r| oracle_sites || !r.is_oracle_site()) {
        let (x, y) = (a.get(r), b.get(r));
        let (x, y) = if r.is_oracle_site() {
            (x, y)
        } else {
            if row >= r.rows {
                return Err(err("trace row out of range"));
            }
            let w = r.cols * r.kind.size();
            (&x[row * w..(row + 1) * w], &y[row * w..(row + 1) * w])
        };
        if x != y {
            let first = x.iter().zip(y).position(|(p, q)| p != q).unwrap_or(0);
            return Ok(Some(json!({"site": r.site, "slot": r.slot, "op": site_op(&r.site, &r.slot), "first_byte": first,
                                  "bytes_differing": x.iter().zip(y).filter(|(p, q)| p != q).count()})));
        }
    }
    Ok(None)
}

/// One rank of the S3 run: the S2 rank (weights, prefill) plus the decode graph.
pub struct S3Rank<'a, D: Device + Comm> {
    pub s2: S2Rank<'a, D>,
    pub cfg: S3Config,
    bufs: DecodeBufs,
    rec: Recorder,
    captured: bool,
    /// Bytes of the per-layer KV pools allocated.
    pub kv_bytes: usize,
    ga_plan: Fa4Plan,
    swa_plan: Fa4Plan,
}

/// Bytes of the dump buffer: the oracle sites, the logits, the traces of every MoE layer.
fn dump_capacity(last_layer: usize) -> usize {
    let site = HIDDEN * 2 + 256;
    let sites = 7 + 4 * last_layer + 3;
    let trace: usize = TRACE_OPS.iter().map(|(_, k, c)| WORLD * c * k.size() + 256).sum::<usize>() + site;
    sites * site + VOCAB * 2 + 256 + last_layer * trace
}

impl<'a, D: Device + Comm> S3Rank<'a, D> {
    /// Gives every layer its own KV pool and allocates the static decode buffers (before the weights, so
    /// the pools are allocated while the device is empty).
    pub fn new(mut s2: S2Rank<'a, D>, cfg: S3Config) -> Result<Self> {
        let kv_bytes = s2.own_kv_pools()?;
        let dev = &mut s2.l0.dev;
        let table = DECODE_PAGE_TABLE_WIDTH * 4;
        let bufs = DecodeBufs {
            emb: dev.alloc(HIDDEN * 2)?,
            pos: dev.alloc(8)?,
            ga_slot: dev.alloc(8)?,
            swa_slot: dev.alloc(8)?,
            seqused: dev.alloc(4)?,
            cu: dev.alloc(8)?,
            ga_table: dev.alloc(table)?,
            swa_table: dev.alloc(table)?,
        };
        dev.upload(bufs.cu, &[0i32, 1].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        let capacity = dump_capacity(s2.cfg.last_layer);
        let base = dev.alloc(capacity)?;
        let ga_plan = plan_full_attention(1, 1, s2.l0.cfg.pool_pages as i64);
        let swa_plan = plan_sliding_window(1, 1, s2.cfg.swa_pool_pages as i64).ok_or_else(|| err("no sliding-window decode plan"))?;
        Ok(Self {
            s2,
            cfg,
            bufs,
            rec: Recorder { base, capacity, recs: Vec::new(), next: 0, used: 0, frozen: false },
            captured: false,
            kv_bytes,
            ga_plan,
            swa_plan,
        })
    }

    /// True once the decode graph is captured.
    pub fn captured(&self) -> bool {
        self.captured
    }

    /// The FA4 plans of the decode calls: (full attention, sliding window).
    pub fn plans(&self) -> (Fa4Plan, Fa4Plan) {
        (self.ga_plan, self.swa_plan)
    }

    /// Writes the static inputs of the next decode step (outside the graph).
    pub fn feed(&mut self, f: &Feed) -> Result<()> {
        let ck = self.s2.l0.checkpoint();
        if f.token < 0 || f.token as usize >= VOCAB {
            return Err(err(format!("token id {} outside the vocabulary", f.token)));
        }
        let row = ck.rows("model.embed_tokens.weight", f.token as u64, 1)?;
        let (ga_pages, swa_pages) = (self.s2.l0.cfg.pool_pages, self.s2.cfg.swa_pool_pages);
        let p = f.position;
        let (slot, used, pages) = if f.serving {
            if p < 0 {
                return Err(err("a negative position"));
            }
            let p = p as usize;
            let pages = (p + 1).div_ceil(PAGE);
            if PAGE + p >= ga_pages.min(swa_pages) * PAGE || pages > DECODE_PAGE_TABLE_WIDTH {
                return Err(err(format!("position {p} does not fit the KV pools")));
            }
            if p >= self.s2.l0.cfg.rope_table.len() / 64 || p >= self.s2.swa_rope_rows {
                return Err(err(format!("position {p} is outside a RoPE table")));
            }
            ((PAGE + p) as i64, (p + 1) as i32, pages)
        } else {
            if p != 0 {
                return Err(err("an idle row sits at position 0"));
            }
            (0, 1, 0)
        };
        let mut table = vec![0i32; DECODE_PAGE_TABLE_WIDTH];
        for (i, t) in table.iter_mut().take(pages).enumerate() {
            *t = (i + 1) as i32;
        }
        let table: Vec<u8> = table.iter().flat_map(|x| x.to_le_bytes()).collect();
        let b = self.bufs;
        let dev = &mut self.s2.l0.dev;
        dev.upload(b.emb, &row)?;
        dev.upload(b.pos, &p.to_le_bytes())?;
        dev.upload(b.ga_slot, &slot.to_le_bytes())?;
        dev.upload(b.swa_slot, &slot.to_le_bytes())?;
        dev.upload(b.seqused, &used.to_le_bytes())?;
        dev.upload(b.ga_table, &table)?;
        dev.upload(b.swa_table, &table)?;
        Ok(())
    }

    /// Copies `rows` rows of `cols` elements at `ptr` (row pitch `cols`) into the dump buffer.
    fn record(&mut self, site: &str, slot: &str, kind: RecKind, ptr: DevPtr, rows: usize, cols: usize) -> Result<()> {
        let off = self.rec.place(site, slot, kind, rows, cols)?;
        let w = cols * kind.size();
        self.s2.l0.dev.copy_2d(self.rec.base + off as u64, w, ptr, w, w, rows)
    }

    fn record_act(&mut self, site: &str, slot: &str, x: &DeviceAct) -> Result<()> {
        self.record(site, slot, RecKind::Bf16, x.ptr, x.rows, x.cols)
    }

    fn record_trace(&mut self, l: usize, t: &MoeTrace) -> Result<()> {
        let site = format!("trace.{l}");
        let ptrs = [t.gathered, t.scores, t.ids, t.weights, t.q, t.sf, t.out];
        for ((slot, kind, cols), ptr) in TRACE_OPS.into_iter().zip(ptrs) {
            self.record(&site, slot, kind, ptr, t.m, cols)?;
        }
        Ok(())
    }

    /// The decode attention of layer `l` for the one row of this rank: RoPE (the layer's table), `v * 0.707`,
    /// the KV store into the layer's pool, `q.contiguous()`, FA4 (+ combine).
    fn attention(&mut self, l: usize, qkv: &DeviceAct, notes: &mut Vec<Value>) -> Result<DeviceAct> {
        let shape = AttnShape::of_layer(l);
        let swa = shape.window_keys.is_some();
        let kv_heads = shape.kv_heads;
        let pitch = shape.qkv_rows();
        if qkv.rows != 1 || qkv.cols != pitch {
            return Err(err("a decode qkv is [1, qkv columns]"));
        }
        let (k_cache, v_cache) = *self.s2.layer_kv.get(l).ok_or_else(|| err("the per-layer KV pools are missing"))?;
        let sink = if swa {
            Some(self.s2.layers[l - 1].sink.ok_or_else(|| err("a sliding-window layer without its sink"))?)
        } else {
            None
        };
        let b = self.bufs;
        let (rope, rope_rows, pool_pages, slot, table, plan, store) = if swa {
            (self.s2.swa_rope, self.s2.swa_rope_rows, self.s2.cfg.swa_pool_pages, b.swa_slot, b.swa_table, self.swa_plan, Entry::KvStoreSwa)
        } else {
            (self.s2.l0.rope, self.s2.l0.rope_rows, self.s2.l0.cfg.pool_pages, b.ga_slot, b.ga_table, self.ga_plan, Entry::KvStore)
        };
        let l0 = &mut self.s2.l0;
        l0.call("rope", Entry::Rope, rope_args(b.pos, qkv.ptr, 1, kv_heads, rope, rope_rows))?;
        let v_off = ((Q_HEADS * QK_DIM + kv_heads * QK_DIM) * 2) as u64;
        let v = l0.act(1, kv_heads * V_DIM)?;
        l0.launches.push(Launch { op: "v_scale", detail: "mimo26f_v_scale".into() });
        l0.dev.v_scale(qkv.ptr + v_off, pitch, v.ptr, 1, kv_heads * V_DIM)?;
        l0.call("kv_store", store, kv_store_args(qkv.ptr, 1, kv_heads, v.ptr, k_cache, v_cache, pool_pages * PAGE, slot))?;
        let q = l0.act(1, Q_HEADS * QK_DIM)?;
        l0.dev.copy_2d(q.ptr, Q_HEADS * QK_DIM * 2, qkv.ptr, pitch * 2, Q_HEADS * QK_DIM * 2, 1)?;
        l0.launches.push(Launch { op: "q_contiguous", detail: "copy".into() });
        let out = l0.act(1, Q_HEADS * V_DIM)?;
        let lse = l0.dev.alloc(Q_HEADS * 4)?;
        let splits = plan.splits as usize;
        let (o_part, lse_part) = if splits > 1 {
            (l0.dev.alloc(splits * Q_HEADS * V_DIM * 4)?, l0.dev.alloc(splits * Q_HEADS * 4)?)
        } else {
            (out.ptr, lse)
        };
        let call = Fa4Call {
            batch: 1,
            q: q.ptr,
            k_cache,
            v_cache,
            pool_pages,
            kv_heads,
            rows: 1,
            cu_seqlens_q: b.cu,
            seqused_k: b.seqused,
            page_table: table,
            page_table_width: DECODE_PAGE_TABLE_WIDTH,
            out: o_part,
            lse: lse_part,
            splits,
            window: swa.then_some(l0.cfg.swa_window()),
            sink,
        };
        l0.call("attention", Entry::Fa4Fwd(plan.fwd), fa4_fwd_args(&call))?;
        if let Some(c) = plan.combine {
            l0.call("attention_combine", Entry::Fa4Combine(c), fa4_combine_args(&call, out.ptr, lse))?;
        }
        if l == 0 || l == 1 {
            notes.push(json!({"layer": l, "fa4": plan.fwd.file(), "splits": plan.splits, "combine": plan.combine.map(|c| c.file()),
                              "q_stage": plan.q_stage, "tile_n": plan.tile_n, "page_table_width": DECODE_PAGE_TABLE_WIDTH}));
        }
        Ok(out)
    }

    /// One decode step of this rank's row through every layer, the final norm and the LM head, recording
    /// every dump site, with the cuBLAS paths of `arms`.
    fn body(&mut self, arms: &Arms, notes: &mut Vec<Value>) -> Result<()> {
        if self.s2.layers.len() != self.s2.cfg.last_layer || self.s2.lm_head == 0 {
            return Err(err("weights not loaded"));
        }
        let saved = std::mem::replace(&mut self.s2.cfg.arms, arms.clone());
        let r = self.body_with_arms(notes);
        self.s2.cfg.arms = saved;
        r
    }

    fn body_with_arms(&mut self, notes: &mut Vec<Value>) -> Result<()> {
        self.rec.start();
        let emb = DeviceAct { ptr: self.bufs.emb, rows: 1, cols: HIDDEN };
        self.record_act("attn_in.0", "x", &emb)?;
        // Layer 0, dense at TP 1 (the order of `forward_layer0`).
        let normed = self.s2.l0.rmsnorm(&emb, Norm::Input)?;
        let qkv = self.s2.l0.fp8_linear_on(&normed, self.s2.l0.qkv)?;
        let attn = self.attention(0, &qkv, notes)?;
        let o_w = self.s2.l0.o_proj;
        let x = self.s2.l0.oproj_on(&attn, o_w, BlasPath::GemmEx)?;
        let residual = self.s2.l0.copy(&emb)?;
        self.record_act("ffn_in.0", "x", &x)?;
        self.record_act("ffn_in.0", "residual", &residual)?;
        let post = self.s2.l0.post_ln;
        self.s2.l0.fused_add_rmsnorm_on(&x, &residual, post)?;
        self.record_act("mlp0", "in", &x)?;
        let (gate_up, down) = (self.s2.l0.gate_up, self.s2.l0.down);
        let gu = self.s2.l0.fp8_linear_on(&x, gate_up)?;
        let act = self.s2.l0.silu_and_mul(&gu)?;
        let out = self.s2.l0.fp8_linear_on(&act, down)?;
        self.record_act("mlp0", "out", &out)?;
        self.record_act("attn_in.1", "x", &out)?;
        self.record_act("attn_in.1", "residual", &residual)?;
        let (mut x, residual) = (out, residual);
        let me = self.s2.cfg.rank;
        let sizes = [1usize; WORLD];
        for l in 1..=self.s2.cfg.last_layer {
            if l >= 2 {
                self.record_act(&format!("attn_in.{l}"), "x", &x)?;
                self.record_act(&format!("attn_in.{l}"), "residual", &residual)?;
            }
            let lw = &self.s2.layers[l - 1];
            let (input_ln, post_ln, qkv_w, o_w) = (lw.input_ln, lw.post_ln, lw.qkv, lw.o_proj);
            self.s2.l0.fused_add_rmsnorm_on(&x, &residual, input_ln)?;
            let qkv = self.s2.l0.fp8_linear_on(&x, qkv_w)?;
            let attn = self.attention(l, &qkv, notes)?;
            let o = self.s2.l0.oproj_on(&attn, o_w, BlasPath::GemmEx)?;
            self.record_act(&format!("ffn_in.{l}"), "x", &o)?;
            self.record_act(&format!("ffn_in.{l}"), "residual", &residual)?;
            self.s2.l0.fused_add_rmsnorm_on(&o, &residual, post_ln)?;
            let (combined, trace) = self.s2.moe(l, Some(&o), &sizes, notes)?;
            self.record_trace(l, &trace)?;
            x = combined.ok_or_else(|| err(format!("rank {me} received no combined row")))?;
        }
        self.record_act("final", "x", &x)?;
        self.record_act("final", "residual", &residual)?;
        let final_ln = self.s2.final_ln;
        self.s2.l0.fused_add_rmsnorm_on(&x, &residual, final_ln)?;
        self.record_act("final", "out", &x)?;
        let head = self.s2.cfg.arms.get("lm_head", 1)?;
        let lm_head = self.s2.lm_head;
        let logits = self.s2.l0.blas_linear("lm_head", x.ptr, 1, HIDDEN, lm_head, VOCAB, head, BlasOut::Bf16)?;
        self.record("logits", "next", RecKind::Bf16, logits, 1, VOCAB)?;
        self.rec.finish()
    }

    fn drain(&mut self, notes: Vec<Value>, arm: &str) -> Value {
        let l0 = &mut self.s2.l0;
        let launches = l0.launches.len();
        let tgv = l0.launches.iter().filter(|x| x.detail.starts_with("tgv")).count();
        l0.launches.clear();
        let blas: Vec<Value> = l0
            .blas
            .drain(..)
            .filter(|x| x.algo_id != 0 || x.tile_id != 0)
            .map(|x| json!([x.algo_id, x.tile_id, x.splitk, x.stages_id, x.workspace_needed]))
            .collect();
        json!({"arm": arm, "launches": launches, "tgv_launches": tgv, "lt_reports": blas, "notes": notes})
    }

    /// The eager arm: the decode body launched directly (after [`S3Rank::feed`]).
    pub fn eager_step(&mut self) -> Result<Value> {
        let arms = self.cfg.arms_eager.clone();
        let mut notes = Vec::new();
        self.body(&arms, &mut notes)?;
        Ok(self.drain(notes, "eager"))
    }

    /// Captures the decode graph (once per rank, after an eager step has loaded every module the body
    /// launches).
    pub fn capture(&mut self) -> Result<Value> {
        if self.captured {
            return Err(err("the decode graph is captured already"));
        }
        if !self.rec.frozen {
            return Err(err("capture after an eager decode step (it loads every module and fixes the dump layout)"));
        }
        let arms = self.cfg.arms_graph.clone();
        let mut notes = Vec::new();
        self.s2.l0.dev.sync()?;
        self.s2.l0.dev.begin_capture()?;
        let r = self.body(&arms, &mut notes);
        let end = self.s2.l0.dev.end_capture();
        r?;
        end?;
        self.captured = true;
        Ok(self.drain(notes, "graph"))
    }

    /// Replays the decode graph (after [`S3Rank::feed`]).
    pub fn replay(&mut self) -> Result<()> {
        if !self.captured {
            return Err(err("no decode graph"));
        }
        self.s2.l0.dev.replay()
    }

    /// The device address of the logits record (bf16 `[1, VOCAB]`, the LM head's output of the last decode
    /// body run or replayed).
    pub fn logits_ptr(&self) -> Result<DevPtr> {
        let r = self.rec.recs.iter().find(|r| r.site == "logits").ok_or_else(|| err("no decode body has run"))?;
        Ok(self.rec.base + r.offset as u64)
    }

    /// Waits for the step and downloads every record.
    pub fn collect(&mut self) -> Result<Collected> {
        self.s2.l0.dev.sync()?;
        let mut bytes = vec![0u8; self.rec.used];
        self.s2.l0.dev.download(self.rec.base, &mut bytes)?;
        Ok(Collected { recs: self.rec.recs.clone(), bytes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_decode_page_table_is_the_backend_width() {
        assert_eq!(DECODE_PAGE_TABLE_WIDTH, 8192);
        assert!(CONTROL_PAD_TOKEN != PAD_TOKEN && (CONTROL_PAD_TOKEN as usize) < VOCAB);
    }

    #[test]
    fn the_recorder_fixes_its_layout() {
        let mut r = Recorder { base: 0x1000, capacity: 1 << 20, recs: Vec::new(), next: 0, used: 0, frozen: false };
        r.start();
        assert_eq!(r.place("a", "x", RecKind::Bf16, 1, 4096).unwrap(), 0);
        assert_eq!(r.place("b", "x", RecKind::F32, 8, 256).unwrap(), 8192);
        r.finish().unwrap();
        r.start();
        assert_eq!(r.place("a", "x", RecKind::Bf16, 1, 4096).unwrap(), 0);
        assert!(r.place("c", "x", RecKind::F32, 8, 256).is_err());
        r.start();
        r.place("a", "x", RecKind::Bf16, 1, 4096).unwrap();
        assert!(r.finish().is_err(), "a body that records fewer tensors");
        let mut small = Recorder { base: 0, capacity: 100, recs: Vec::new(), next: 0, used: 0, frozen: false };
        assert!(small.place("a", "x", RecKind::Bf16, 1, 4096).is_err());
    }

    #[test]
    fn the_dump_buffer_holds_a_full_body() {
        // 196 [1, 4096] sites (199 oracle tensors less the logits and the two host-written inputs), the
        // traces of 47 MoE layers, the logits.
        let mut r = Recorder { base: 0, capacity: dump_capacity(47), recs: Vec::new(), next: 0, used: 0, frozen: false };
        r.start();
        for i in 0..196 {
            r.place(&format!("s{i}"), "x", RecKind::Bf16, 1, HIDDEN).unwrap();
        }
        for l in 1..=47 {
            for (slot, kind, cols) in TRACE_OPS {
                r.place(&format!("trace.{l}"), slot, kind, WORLD, cols).unwrap();
            }
        }
        r.place("logits", "next", RecKind::Bf16, 1, VOCAB).unwrap();
        r.finish().unwrap();
    }

    #[test]
    fn the_first_difference_names_the_op() {
        let recs = vec![
            Rec { site: "attn_in.2".into(), slot: "x".into(), kind: RecKind::Bf16, rows: 1, cols: 2, offset: 0 },
            Rec { site: "trace.1".into(), slot: "gate".into(), kind: RecKind::F32, rows: 2, cols: 1, offset: 4 },
        ];
        let a = Collected { recs: recs.clone(), bytes: vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2] };
        let mut b = Collected { recs: recs.clone(), bytes: a.bytes.clone() };
        assert!(first_difference(&a, &b, 1, true).unwrap().is_none());
        b.bytes[5] = 9;
        assert!(first_difference(&a, &b, 1, true).unwrap().is_none(), "row 0 of the trace is another rank's");
        let d = first_difference(&a, &b, 0, true).unwrap().unwrap();
        assert_eq!(d["op"], json!("layer 1 MoE gate"));
        b.bytes[1] = 7;
        assert_eq!(first_difference(&a, &b, 0, true).unwrap().unwrap()["op"], json!("layer 1 MoE (EP combine)"));
        assert_eq!(first_difference(&a, &b, 0, false).unwrap().unwrap()["op"], json!("layer 1 MoE gate"), "an idle rank skips its own row");
    }

    #[test]
    fn site_ops_follow_the_forward() {
        assert_eq!(site_op("ffn_in.5", "x"), "layer 5 attention + o_proj (TGV)");
        assert_eq!(site_op("ffn_in.0", "residual"), "layer 0 residual copy of the embedding");
        assert_eq!(site_op("attn_in.12", "residual"), "layer 11 post-attention fused add + RMSNorm");
        assert_eq!(site_op("trace.3", "fused_moe"), "layer 3 MoE fused_moe");
    }

    #[test]
    fn decode_arms_need_gate_at_eight_and_the_head() {
        let a = Arms::parse(&json!({"gate": {"8": "lt"}})).unwrap();
        assert_eq!(decode_arms_missing(&a), vec!["lm_head@1".to_string()]);
    }
}
