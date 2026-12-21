//! The target model's verify forward of the MTP chain (SGLang's TARGET_VERIFY with 3 draft steps, top-k 1, 4
//! draft tokens): every request feeds `DRAFT_TOKENS` rows, the bonus token and the three draft tokens at its
//! next positions; per layer one fused `bf16_rope_scale_store` call (RoPE on q and k, `v * 0.707`, k and v
//! written to the layer's pool, q written contiguous) replaces the separate RoPE, value scale, KV store and
//! query copy, then FA4 reads the request's keys with q length 4 (causal); the LM head runs over every row and
//! the final norm's output is the hidden state the draft heads take next.
//!
//! The forward runs in a CUDA graph per request count (the static inputs hold `VERIFY_REQUESTS` requests,
//! `VERIFY_ROWS` rows), every rank on the same count: its own requests first, padded requests after (their
//! rows on the pad token at position 0, their KV to the reserved slot 0, `DRAFT_TOKENS + 1` keys as the
//! competitor's padded `seq_lens` of 1 plus the draft tokens), so every rank gathers `DRAFT_TOKENS` rows per
//! request for the MoE layers.
//!
//! The serving worker captures the graphs without dumps (they record the logits and the hidden rows the
//! draft heads take) for every request count of the decode graphs' batch sizes before it serves
//! ([`S5Rank::capture_verify_keys`]); a verify step replays the graph of the smallest such count not below the
//! largest rank's requests ([`S5Rank::verify_graph_step`]), or, when another rank extends, runs the same body
//! eagerly with each rank's own rows ([`S5Rank::eager_verify_step`]).
//!
//! The harness step ([`S5Rank::verify_step`]) runs, as the decode harness does: the eager arm (the body
//! launched directly, recorded, report only), the capture at first use, a control replay with the padded rows
//! on the other pad token, and the gated replay; the KV rows the gated replay wrote are read back from every
//! layer's pool.

use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{json, Value};

use super::{dump_capacity, err, first_difference_rows, graph_key, host_meta_paged, Placement, Row, S5Rank, Unplaced, CONTROL_PAD_TOKEN, GRAPH_KEYS, PAD_TOKEN, PAGE};
use crate::mimo::device::backend::DeviceAct;
use crate::mimo::device::s2::{Arms, WORLD};
use crate::mimo::device::s3::{Collected, RecKind, Recorder, DECODE_PAGE_TABLE_WIDTH};
use crate::mimo::device::{Comm, DevPtr, Device};
use crate::mimo::layer0::{AttnShape, Layer0Ops, HIDDEN, QK_DIM, VOCAB, V_DIM};
use crate::Result;

/// Rows of one request in a verify step: the bonus token and the draft tokens.
pub const DRAFT_TOKENS: usize = 4;
/// The most requests of one rank in a verify step (`--max-running-requests 256` over 8 DP ranks).
pub const VERIFY_REQUESTS: usize = 32;
/// The verify graphs' static rows.
pub const VERIFY_ROWS: usize = VERIFY_REQUESTS * DRAFT_TOKENS;
/// The device's graph keys of the verify graphs, apart from the decode graphs' (their batch sizes).
const VERIFY_KEY_BASE: usize = 1 << 16;
/// Capture arena bytes asked per row of the largest verify graph: the decode graphs' captures (all 48 layers)
/// took about 16 MiB per row of a rank, and the arena is never reused inside one capture; half as much again
/// for headroom.
pub const CAPTURE_BYTES_PER_ROW: usize = 24 << 20;

/// One request of a verify step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyReq {
    /// The bonus token and the draft tokens, in row order.
    pub tokens: [i64; DRAFT_TOKENS],
    /// The first row's position: the request's committed length.
    pub position: usize,
    /// The request's first full-attention page (its pages are consecutive) when the pools are not placed apart.
    pub base_page: usize,
    /// The request (whose pages [`Placement`] gives when the pools are placed apart).
    pub req: usize,
}

/// The static inputs of the verify graphs.
#[derive(Clone, Copy, Debug)]
struct VerifyBufs {
    /// bf16 `[VERIFY_ROWS, 4096]`: the embedding rows.
    emb: DevPtr,
    /// int64 `[VERIFY_ROWS]`: positions and the KV slots of the full-attention and the sliding-window pools.
    pos: DevPtr,
    slots: DevPtr,
    swa_slots: DevPtr,
    /// int32 `[VERIFY_REQUESTS]`: the keys each request attends to (`seq_lens + DRAFT_TOKENS`).
    seqused: DevPtr,
    /// int32 `[VERIFY_REQUESTS + 1]`: `0, 4, 8, ...` (`cu_seqlens_q`).
    cu: DevPtr,
    /// int32 `[VERIFY_REQUESTS, DECODE_PAGE_TABLE_WIDTH]`.
    table: DevPtr,
    swa_table: DevPtr,
}

/// A verify graph of one request count.
struct VerifyGraph {
    rec: Recorder,
    captured: bool,
    replays: usize,
    capture: Value,
}

/// The verify path of a rank: its static inputs, its graphs by (requests, dumps), the slots of the rows last fed.
pub(in crate::mimo::device) struct VerifyState {
    bufs: VerifyBufs,
    graphs: BTreeMap<(usize, bool), VerifyGraph>,
    /// The (full-attention, sliding-window) KV slot of every row of the last feed.
    fed_slots: Vec<(i64, i64)>,
    /// One logits buffer every graph without dumps records into (they never run at the same time).
    plain_logits: Option<DevPtr>,
}

/// What one harness verify step gave.
pub struct VerifyOut {
    /// The eager arm's, the control replay's and the gated replay's records (same layout).
    pub eager: Collected,
    pub control: Collected,
    pub gated: Collected,
    /// The first record of this rank's real rows (and every rank's rows of the MoE traces) where the control
    /// replay differs from the gated one: the padded rows changed a real row.
    pub idle_row_dependence: Option<Value>,
    /// The first record where the eager arm differs from the gated replay (reported only).
    pub eager_vs_graph: Option<Value>,
    /// The capture's launches, seconds and when (null when the graph was captured before this step).
    pub capture: Value,
}

/// The KV rows one layer's verify call wrote: bf16 `[rows, kv_heads * 192]` and `[rows, kv_heads * 128]`.
pub struct KvRows {
    pub layer: usize,
    pub k: Vec<u8>,
    pub v: Vec<u8>,
    pub k_cols: usize,
    pub v_cols: usize,
}

fn device_key(requests: usize, dump: bool) -> usize {
    VERIFY_KEY_BASE + 2 * requests + dump as usize
}

/// The request counts of the serving worker's verify graphs: the decode graphs' batch sizes up to the one
/// that holds `max_requests`.
pub fn verify_keys(max_requests: usize) -> Result<Vec<usize>> {
    let top = graph_key(max_requests.clamp(1, VERIFY_REQUESTS))?;
    Ok(GRAPH_KEYS.into_iter().filter(|&k| k <= top).collect())
}

impl<'a, D: Device + Comm> S5Rank<'a, D> {
    /// Allocates the verify graphs' static inputs (once) and asks for a capture arena large enough for a
    /// verify graph of `max_requests` requests (before any capture).
    pub fn verify_setup(&mut self, max_requests: usize) -> Result<()> {
        if self.verify.is_some() {
            return Ok(());
        }
        if max_requests == 0 || max_requests > VERIFY_REQUESTS {
            return Err(err(format!("verify graphs of up to {max_requests} requests (1..{VERIFY_REQUESTS})")));
        }
        let dev = &mut self.s2.l0.dev;
        dev.reserve_capture_arena(max_requests * DRAFT_TOKENS * CAPTURE_BYTES_PER_ROW)?;
        let bufs = VerifyBufs {
            emb: dev.alloc(VERIFY_ROWS * HIDDEN * 2)?,
            pos: dev.alloc(VERIFY_ROWS * 8)?,
            slots: dev.alloc(VERIFY_ROWS * 8)?,
            swa_slots: dev.alloc(VERIFY_ROWS * 8)?,
            seqused: dev.alloc(VERIFY_REQUESTS * 4)?,
            cu: dev.alloc((VERIFY_REQUESTS + 1) * 4)?,
            table: dev.alloc(VERIFY_REQUESTS * DECODE_PAGE_TABLE_WIDTH * 4)?,
            swa_table: dev.alloc(VERIFY_REQUESTS * DECODE_PAGE_TABLE_WIDTH * 4)?,
        };
        let cu: Vec<u8> = (0..=VERIFY_REQUESTS).flat_map(|i| ((i * DRAFT_TOKENS) as i32).to_le_bytes()).collect();
        dev.upload(bufs.cu, &cu)?;
        self.verify = Some(Box::new(VerifyState { bufs, graphs: BTreeMap::new(), fed_slots: Vec::new(), plain_logits: None }));
        Ok(())
    }

    /// The verify's positions and sliding-window KV slots (int64 `[VERIFY_ROWS]`) and its sliding-window page
    /// table (int32 `[VERIFY_REQUESTS, DECODE_PAGE_TABLE_WIDTH]`), as the last feed wrote them: the draft heads'
    /// rows of a decode step (their pools are indexed by the sliding-window pages). Only with the pools apart.
    pub(super) fn verify_window_inputs(&self) -> Result<(DevPtr, DevPtr, DevPtr)> {
        let v = self.verify.as_deref().ok_or_else(|| err("the verify path is not set up"))?;
        if !self.cfg.swa_apart {
            return Err(err("the verify's sliding-window inputs need the pools placed apart"));
        }
        Ok((v.bufs.pos, v.bufs.swa_slots, v.bufs.swa_table))
    }

    fn verify_state(&mut self) -> Result<&mut VerifyState> {
        self.verify.as_deref_mut().ok_or_else(|| err("the verify path is not set up"))
    }

    /// The graph slot of `(requests, dump)`, made on first use: with dumps, a buffer for every oracle site and
    /// MoE trace of `requests * DRAFT_TOKENS` rows; without, the shared logits buffer.
    fn verify_slot(&mut self, requests: usize, dump: bool) -> Result<()> {
        if requests == 0 || requests > VERIFY_REQUESTS {
            return Err(err(format!("a verify step of {requests} requests (1..{VERIFY_REQUESTS})")));
        }
        if self.verify_state()?.graphs.contains_key(&(requests, dump)) {
            return Ok(());
        }
        let rows = requests * DRAFT_TOKENS;
        let last = self.s2.cfg.last_layer;
        let (base, capacity) = if dump {
            let capacity = dump_capacity(last, rows, true);
            (self.s2.l0.dev.alloc(capacity)?, capacity)
        } else {
            // The logits and the hidden rows (`[rows, VOCAB]`, `[rows, HIDDEN]`, bf16, each 256-aligned).
            let capacity = VERIFY_ROWS * (VOCAB + HIDDEN) * 2 + 512;
            let shared = match self.verify_state()?.plain_logits {
                Some(p) => p,
                None => {
                    let p = self.s2.l0.dev.alloc(capacity)?;
                    self.verify_state()?.plain_logits = Some(p);
                    p
                }
            };
            (shared, capacity)
        };
        let g = VerifyGraph { rec: Recorder::new(base, capacity), captured: false, replays: 0, capture: Value::Null };
        self.verify_state()?.graphs.insert((requests, dump), g);
        Ok(())
    }

    /// Writes the verify graphs' inputs for `requests` requests: `reqs` first, padded after on token `pad`.
    fn verify_feed(&mut self, reqs: &[VerifyReq], requests: usize, pad: i64, place: Option<&dyn Placement>) -> Result<()> {
        if reqs.len() > requests || requests > VERIFY_REQUESTS {
            return Err(err(format!("{} verify requests for a graph of {requests}", reqs.len())));
        }
        let apart = match (self.cfg.swa_apart, place) {
            (false, _) => None,
            (true, Some(p)) => Some(p),
            (true, None) => return Err(err("a verify step without the pages' placement")),
        };
        let w = DECODE_PAGE_TABLE_WIDTH;
        let (ga_pages, swa_pages) = (self.s2.l0.cfg.pool_pages, self.s2.cfg.swa_pool_pages);
        let (ga_rope, swa_rope) = (self.s2.l0.rope_rows, self.s2.swa_rope_rows);
        let rows = requests * DRAFT_TOKENS;
        let mut emb = Vec::with_capacity(rows * HIDDEN * 2);
        let (mut pos, mut slots, mut swa_slots) = (Vec::with_capacity(rows), Vec::with_capacity(rows), Vec::with_capacity(rows));
        let mut used = Vec::with_capacity(requests);
        let (mut table, mut swa_table) = (vec![0i32; requests * w], vec![0i32; requests * w]);
        for i in 0..requests {
            let Some(r) = reqs.get(i) else {
                for _ in 0..DRAFT_TOKENS {
                    self.s2.l0.embedding_row(pad, &mut emb)?;
                    pos.push(0i64);
                    slots.push(0i64);
                    swa_slots.push(0i64);
                }
                used.push((DRAFT_TOKENS + 1) as i32);
                continue;
            };
            let end = r.position + DRAFT_TOKENS;
            let pages = end.div_ceil(PAGE);
            let ga_limit = if apart.is_some() { ga_pages } else { ga_pages.min(swa_pages) };
            let placed = apart.map(|p| p.pages(r.req));
            let ga: Vec<usize> = match placed {
                Some((ga, _)) => ga.iter().take(pages).copied().collect(),
                None => (r.base_page..r.base_page + pages).collect(),
            };
            if ga.len() < pages || ga.iter().any(|&g| g == 0 || g >= ga_limit) || pages > w || end > ga_rope || end > swa_rope {
                return Err(err(format!("positions {}..{end} of request {} do not fit the pools or the RoPE tables", r.position, r.req)));
            }
            for (j, &t) in r.tokens.iter().enumerate() {
                if t < 0 || t as usize >= VOCAB {
                    return Err(err(format!("token id {t} outside the vocabulary")));
                }
                self.s2.l0.embedding_row(t, &mut emb)?;
                let p = r.position + j;
                pos.push(p as i64);
                slots.push((ga[p / PAGE] * PAGE + p % PAGE) as i64);
                match placed {
                    Some((_, swa)) => {
                        let page = swa.get(p / PAGE).copied().unwrap_or(0);
                        if page == 0 || page >= swa_pages {
                            return Err(err(format!("position {p} of request {} has no sliding-window page", r.req)));
                        }
                        swa_slots.push((page * PAGE + p % PAGE) as i64);
                    }
                    None => swa_slots.push(*slots.last().expect("pushed")),
                }
            }
            used.push(end as i32);
            for (t, &g) in table[i * w..].iter_mut().zip(&ga) {
                *t = g as i32;
            }
            if let Some((_, swa)) = placed {
                for (t, &s) in swa_table[i * w..].iter_mut().zip(swa.iter().take(pages)) {
                    *t = s as i32;
                }
            }
        }
        let fed: Vec<(i64, i64)> = slots.iter().copied().zip(swa_slots.iter().copied()).collect();
        let bytes64 = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let bytes32 = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let b = self.verify_state()?.bufs;
        let dev = &mut self.s2.l0.dev;
        dev.upload(b.emb, &emb)?;
        dev.upload(b.pos, &bytes64(&pos))?;
        dev.upload(b.slots, &bytes64(&slots))?;
        dev.upload(b.seqused, &bytes32(&used))?;
        dev.upload(b.table, &bytes32(&table))?;
        if apart.is_some() {
            dev.upload(b.swa_slots, &bytes64(&swa_slots))?;
            dev.upload(b.swa_table, &bytes32(&swa_table))?;
        }
        self.verify_state()?.fed_slots = fed;
        Ok(())
    }

    /// The verify body of `requests` requests on the static inputs with the cuBLAS paths of `arms`, recording
    /// into the slot's buffer (every oracle site and MoE trace with `dump`, else the logits alone).
    fn verify_body(&mut self, requests: usize, dump: bool, arms: &Arms) -> Result<()> {
        let b = self.verify_state()?.bufs;
        let swa = self.cfg.swa_apart.then_some((b.swa_slots, b.swa_table));
        let rows = requests * DRAFT_TOKENS;
        let a = super::AttnIn {
            batch: requests,
            max_q: DRAFT_TOKENS,
            pos: b.pos,
            slots: b.slots,
            cu: b.cu,
            seqused: b.seqused,
            table: b.table,
            width: DECODE_PAGE_TABLE_WIDTH,
            swa,
            fused: true,
        };
        let emb = DeviceAct { ptr: b.emb, rows, cols: HIDDEN };
        let mut g = self.verify_state()?.graphs.remove(&(requests, dump)).ok_or_else(|| err(format!("no verify graph slot for {requests}")))?;
        g.rec.start();
        let r = self.with_arms(arms, |me| {
            let mut rec = Some(&mut g.rec);
            let x = me.layers(Some((emb, a)), &[rows; WORLD], rec.as_deref_mut().filter(|_| dump))?.ok_or_else(|| err("the verify body has no rows"))?;
            let logits = me.lm_head(x.ptr, rows)?;
            me.record(&mut rec, "logits", "verify", RecKind::Bf16, logits, rows, VOCAB)?;
            if !dump {
                // The final norm's output, the draft heads' `h_target` (a graph with dumps has it as `final.out`).
                me.record(&mut rec, "hidden", "verify", RecKind::Bf16, x.ptr, rows, HIDDEN)?;
            }
            Ok(())
        });
        let r = r.and_then(|_| g.rec.finish());
        self.verify_state()?.graphs.insert((requests, dump), g);
        r
    }

    fn verify_collect(&mut self, requests: usize, dump: bool) -> Result<Collected> {
        self.s2.l0.dev.sync()?;
        let g = self.verify_state()?.graphs.get(&(requests, dump)).ok_or_else(|| err("no verify graph"))?;
        let (base, used, recs) = (g.rec.base, g.rec.used, g.rec.recs.clone());
        let mut bytes = vec![0u8; used];
        self.s2.l0.dev.download(base, &mut bytes)?;
        Ok(Collected { recs, bytes })
    }

    /// Captures the verify graph of `(requests, dump)` unless it is captured (the body launched eagerly with
    /// `warm` first, as the decode graphs' warm-up; its activations are released after the capture). Every
    /// rank captures the same graph in the same step.
    fn verify_capture(&mut self, requests: usize, dump: bool, warm: Option<&Arms>, at: &str) -> Result<Value> {
        self.verify_slot(requests, dump)?;
        if self.verify_state()?.graphs[&(requests, dump)].captured {
            return Ok(Value::Null);
        }
        let t0 = Instant::now();
        let m = self.s2.l0.dev.alloc_mark();
        if let Some(arms) = warm {
            self.verify_body(requests, dump, arms)?;
            self.drain("eager");
        }
        self.s2.l0.dev.sync()?;
        self.s2.l0.dev.select_graph(device_key(requests, dump))?;
        let graph = self.cfg.arms_graph.clone();
        self.s2.l0.dev.begin_capture()?;
        let r = self.verify_body(requests, dump, &graph);
        let end = self.s2.l0.dev.end_capture();
        r?;
        end?;
        let launches = self.s2.l0.launches.len();
        self.drain("graph");
        self.s2.l0.dev.release_to(m)?;
        self.s2.l0.dev.sync()?;
        let capture = json!({"graph_launches": launches, "at": at, "seconds": (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0});
        let g = self.verify_state()?.graphs.get_mut(&(requests, dump)).expect("slot");
        g.captured = true;
        g.capture = capture.clone();
        Ok(capture)
    }

    fn verify_replay(&mut self, requests: usize, dump: bool) -> Result<()> {
        self.s2.l0.dev.select_graph(device_key(requests, dump))?;
        self.s2.l0.dev.replay()?;
        if let Some(g) = self.verify_state()?.graphs.get_mut(&(requests, dump)) {
            g.replays += 1;
        }
        Ok(())
    }

    /// The verify graphs' report: per request count (`+dump` for a graph with dumps), whether it was captured,
    /// its replays and its capture (null before any verify set-up).
    pub fn graphs_report_verify(&self) -> Value {
        let Some(v) = self.verify.as_ref() else { return Value::Null };
        let per: serde_json::Map<String, Value> = v
            .graphs
            .iter()
            .map(|(&(r, d), g)| (format!("{r}{}", if d { "+dump" } else { "" }), json!({"captured": g.captured, "replays": g.replays, "capture": g.capture})))
            .collect();
        Value::Object(per)
    }

    /// Captures the verify graph without dumps of every count of [`verify_keys`]`(max_requests)` before serving
    /// (padded rows only; the warm-up body runs with the graph arms), every rank in the same order. Returns each
    /// capture by request count.
    pub fn capture_verify_keys(&mut self, max_requests: usize) -> Result<Value> {
        let mut out = serde_json::Map::new();
        for key in verify_keys(max_requests)? {
            self.verify_slot(key, false)?;
            self.verify_feed(&[], key, PAD_TOKEN, Some(&Unplaced))?;
            let graph = self.cfg.arms_graph.clone();
            let capture = self.verify_capture(key, false, Some(&graph), "start")?;
            out.insert(key.to_string(), capture);
        }
        Ok(Value::Object(out))
    }

    /// A serving verify step on the graph of `key` requests (every rank the same key): this rank's `reqs` first,
    /// the rest padded (none on a rank without requests). The logits and hidden rows of `reqs` are staged for
    /// the accept step and the draft extend.
    pub(in crate::mimo::device) fn verify_graph_step(&mut self, reqs: &[VerifyReq], key: usize, place: Option<&dyn Placement>) -> Result<()> {
        self.verify_slot(key, false)?;
        self.verify_feed(reqs, key, PAD_TOKEN, place)?;
        if !self.verify_state()?.graphs[&(key, false)].captured {
            let graph = self.cfg.arms_graph.clone();
            self.verify_capture(key, false, Some(&graph), "first use")?;
        }
        self.clock.lap("inputs");
        self.verify_replay(key, false)?;
        self.count(&format!("verify graph b{key}"));
        if reqs.is_empty() {
            return self.lap_gpu();
        }
        let g = &self.verify_state()?.graphs[&(key, false)];
        let at = |site: &str| g.rec.recs.iter().find(|r| r.site == site).map(|r| g.rec.base + r.offset as u64);
        let (logits, hidden) = match (at("logits"), at("hidden")) {
            (Some(l), Some(h)) => (l, h),
            _ => return Err(err(format!("the verify graph of {key} recorded no logits or hidden rows"))),
        };
        self.mtp_stage(Some(logits), hidden, reqs.len() * DRAFT_TOKENS)
    }

    /// An eager verify step, while another rank extends: this rank's `reqs` (none: [`S5Rank::idle_step`]) with
    /// every rank's own row count `sizes` in the MoE layers, the verify forward's fused KV store. The logits and
    /// hidden rows are staged as by [`S5Rank::verify_graph_step`].
    pub(in crate::mimo::device) fn eager_verify_step(&mut self, reqs: &[VerifyReq], sizes: &[usize; WORLD], place: &dyn Placement) -> Result<()> {
        let pieces: Vec<(usize, usize, usize)> = reqs.iter().map(|r| (r.req, r.position, DRAFT_TOKENS)).collect();
        let meta = host_meta_paged(&pieces, 0, place)?;
        let ids: Vec<i64> = reqs.iter().flat_map(|r| r.tokens).collect();
        let arms = self.cfg.arms_eager.clone();
        self.with_arms(&arms, |me| {
            let mut a = me.upload_meta(&meta)?;
            a.fused = true;
            me.clock.lap("inputs");
            let emb = me.s2.l0.embed(&ids)?;
            me.clock.lap("embed");
            let x = me.layers(Some((emb, a)), sizes, None)?.ok_or_else(|| err("a verifying rank without rows"))?;
            let logits = me.lm_head(x.ptr, ids.len())?;
            me.count(&format!("eager verify b{}", reqs.len()));
            me.mtp_stage(Some(logits), x.ptr, ids.len())
        })
    }

    /// One harness verify step of a graph of `requests` requests (every rank the same), this rank's `reqs`
    /// first; `raw` is every rank's real request count. Runs the eager arm (cuBLAS paths of the eager arms,
    /// recorded), the capture at first use, the control replay (padded rows on the other pad token) and the
    /// gated replay, all recording every site; the pools then hold the gated replay's KV rows.
    pub fn verify_step(&mut self, reqs: &[VerifyReq], requests: usize, raw: &[usize; WORLD], place: Option<&dyn Placement>) -> Result<VerifyOut> {
        self.verify_slot(requests, true)?;
        let m = self.s2.l0.dev.alloc_mark();
        self.verify_feed(reqs, requests, PAD_TOKEN, place)?;
        let eager_arms = self.cfg.arms_eager.clone();
        self.verify_body(requests, true, &eager_arms)?;
        self.drain("eager");
        let eager = self.verify_collect(requests, true)?;
        self.s2.l0.dev.release_to(m)?;
        let capture = self.verify_capture(requests, true, None, "first use")?;
        self.verify_feed(reqs, requests, CONTROL_PAD_TOKEN, place)?;
        self.verify_replay(requests, true)?;
        let control = self.verify_collect(requests, true)?;
        self.verify_feed(reqs, requests, PAD_TOKEN, place)?;
        self.verify_replay(requests, true)?;
        let gated = self.verify_collect(requests, true)?;
        let real_rows = reqs.len() * DRAFT_TOKENS;
        let rows = requests * DRAFT_TOKENS;
        let trace_rows: Vec<(usize, usize)> = (0..WORLD).map(|r| (r * rows, r * rows + raw[r] * DRAFT_TOKENS)).collect();
        let idle_row_dependence = first_difference_rows(&gated, &control, real_rows, &trace_rows)?;
        let eager_vs_graph = first_difference_rows(&gated, &eager, real_rows, &trace_rows)?;
        *self.counts.entry(format!("verify b{requests}")).or_default() += 1;
        Ok(VerifyOut { eager, control, gated, idle_row_dependence, eager_vs_graph, capture })
    }

    /// The KV rows `rows` of the last feed as every layer's pool holds them (layer 0 to the last).
    pub fn verify_kv_rows(&mut self, rows: std::ops::Range<usize>) -> Result<Vec<KvRows>> {
        let fed = self.verify_state()?.fed_slots.clone();
        if rows.end > fed.len() || rows.start > rows.end {
            return Err(err(format!("KV rows {rows:?} of a feed of {} rows", fed.len())));
        }
        let mut out = Vec::new();
        for layer in 0..=self.s2.cfg.last_layer {
            let shape = AttnShape::of_layer(layer);
            let swa = shape.window_keys.is_some();
            let (k, v) = *self.s2.layer_kv.get(layer).ok_or_else(|| err("the per-layer KV pools are missing"))?;
            let (k_cols, v_cols) = (shape.kv_heads * QK_DIM, shape.kv_heads * V_DIM);
            let (mut kb, mut vb) = (vec![0u8; rows.len() * k_cols * 2], vec![0u8; rows.len() * v_cols * 2]);
            for (i, row) in rows.clone().enumerate() {
                let slot = (if swa && self.cfg.swa_apart { fed[row].1 } else { fed[row].0 }) as u64;
                let (kw, vw) = (k_cols * 2, v_cols * 2);
                self.s2.l0.dev.download(k + slot * kw as u64, &mut kb[i * kw..(i + 1) * kw])?;
                self.s2.l0.dev.download(v + slot * vw as u64, &mut vb[i * vw..(i + 1) * vw])?;
            }
            out.push(KvRows { layer, k: kb, v: vb, k_cols, v_cols });
        }
        Ok(out)
    }

    /// The wall time of the verify graph of `reqs.len()` requests (no dumps): fed `reqs` on this rank (every
    /// rank the same count), captured (warm-up with the graph arms), `warm` untimed replays, then `reps`
    /// replays each followed by a device sync. Returns the capture and the milliseconds of each timed replay.
    pub fn time_verify(&mut self, reqs: &[VerifyReq], warm: usize, reps: usize) -> Result<Value> {
        let requests = reqs.len();
        self.verify_slot(requests, false)?;
        self.verify_feed(reqs, requests, PAD_TOKEN, None)?;
        let arms = self.cfg.arms_graph.clone();
        let capture = self.verify_capture(requests, false, Some(&arms), "timing")?;
        self.verify_feed(reqs, requests, PAD_TOKEN, None)?;
        for _ in 0..warm {
            self.verify_replay(requests, false)?;
        }
        self.s2.l0.dev.sync()?;
        let mut ms = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t = Instant::now();
            self.verify_replay(requests, false)?;
            self.s2.l0.dev.sync()?;
            ms.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(json!({"requests": requests, "rows": requests * DRAFT_TOKENS, "capture": capture, "ms": ms, "summary": timing_summary(&ms)}))
    }

    /// The wall time of the decode graph of `key` with `requests` real rows (every rank the same): request i
    /// decodes token `tokens[i % tokens.len()]` at `position` on pages from `1 + i * stride`; captured at first
    /// use, `warm` untimed replays, then `reps` replays each followed by a device sync; milliseconds per replay.
    #[allow(clippy::too_many_arguments)]
    pub fn time_decode(&mut self, requests: usize, key: usize, tokens: &[i64], position: usize, stride: usize, warm: usize, reps: usize) -> Result<Value> {
        if tokens.is_empty() || requests > key {
            return Err(err(format!("{requests} decode rows for graph key {key}")));
        }
        let rows: Vec<Row> = (0..requests)
            .map(|i| Row { token: tokens[i % tokens.len()], position, base_page: 1 + i * stride, real: true, req: i })
            .collect();
        let t0 = Instant::now();
        self.ensure_captured(&rows, key, None, "timing")?;
        let capture_s = t0.elapsed().as_secs_f64();
        self.feed(&rows, key, PAD_TOKEN, None)?;
        self.s2.l0.dev.select_graph(key)?;
        for _ in 0..warm {
            self.s2.l0.dev.replay()?;
        }
        self.s2.l0.dev.sync()?;
        let mut ms = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t = Instant::now();
            self.s2.l0.dev.replay()?;
            self.s2.l0.dev.sync()?;
            ms.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(json!({"key": key, "rows": requests, "capture_s": (capture_s * 1000.0).round() / 1000.0, "ms": ms, "summary": timing_summary(&ms)}))
    }

    /// The verify graphs' report: per (requests, dumps) captured, replays and the capture.
    pub fn verify_report(&self) -> Value {
        let Some(st) = self.verify.as_deref() else { return Value::Null };
        let per: serde_json::Map<String, Value> = st
            .graphs
            .iter()
            .map(|((n, d), g)| (format!("b{n}{}", if *d { "-dump" } else { "" }), json!({"captured": g.captured, "replays": g.replays, "capture": g.capture})))
            .collect();
        Value::Object(per)
    }
}

/// Median, minimum, maximum and the 10th / 90th percentiles of `ms` (null when empty).
pub fn timing_summary(ms: &[f64]) -> Value {
    if ms.is_empty() {
        return Value::Null;
    }
    let mut s = ms.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| s[((s.len() - 1) as f64 * q).round() as usize];
    let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
    json!({"n": s.len(), "median_ms": r3(at(0.5)), "min_ms": r3(s[0]), "max_ms": r3(s[s.len() - 1]), "p10_ms": r3(at(0.1)), "p90_ms": r3(at(0.9))})
}

// ---------------------------------------------------------------------------------------------- the inputs

/// One verify step of a request in the verify inputs (`p5c-oracle-inputs.py`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyStepIn {
    /// `v1`, `v2`, ...
    pub name: String,
    /// The bonus token and the draft tokens the competitor fed, at `position`, `position + 1`, ...
    pub fed: [i64; DRAFT_TOKENS],
    pub position: usize,
    /// The competitor's graph batch size (requests per rank).
    pub graph_bs: usize,
}

/// One request of the verify inputs: its prompt (prefilled alone on its serving rank) and its verify steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyRequestIn {
    pub rid: String,
    pub rank: usize,
    pub ids: Vec<i64>,
    pub steps: Vec<VerifyStepIn>,
}

/// The verify inputs: the competitor's KV pools (pages) and the requests in dump order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyInputs {
    pub ga_pages: usize,
    pub swa_pages: usize,
    pub requests: Vec<VerifyRequestIn>,
    pub sha256: String,
}

impl VerifyInputs {
    /// Parses and checks the inputs: verdict CONSISTENT; per request the prompt at positions 0..n-1, the first
    /// step at position n, each later step after the previous one (by at least one row, at most
    /// `DRAFT_TOKENS`); every rank gathered `DRAFT_TOKENS` rows per request of the graph.
    pub fn parse(v: &Value, sha256: &str) -> Result<VerifyInputs> {
        let e = |m: String| err(format!("verify inputs: {m}"));
        if v.get("kind").and_then(Value::as_str) != Some("MIMO26F_P5C_INPUTS") {
            return Err(e("kind is not MIMO26F_P5C_INPUTS".into()));
        }
        if v.get("verdict").and_then(Value::as_str) != Some("CONSISTENT") {
            return Err(e("verdict is not CONSISTENT".into()));
        }
        if v.get("draft_tokens").and_then(Value::as_u64) != Some(DRAFT_TOKENS as u64) || v.get("world").and_then(Value::as_u64) != Some(WORLD as u64) {
            return Err(e(format!("draft_tokens or world is not {DRAFT_TOKENS} / {WORLD}")));
        }
        let pages = |k: &str| v.pointer(&format!("/pools/{k}")).and_then(Value::as_u64).map(|x| x as usize).filter(|&x| x >= 2);
        let (ga_pages, swa_pages) = (pages("ga_pages").ok_or_else(|| e("no pools.ga_pages".into()))?, pages("swa_pages").ok_or_else(|| e("no pools.swa_pages".into()))?);
        let order = v.get("order").and_then(Value::as_array).ok_or_else(|| e("no order".into()))?;
        let rids = v.get("rids").and_then(Value::as_object).ok_or_else(|| e("no rids table".into()))?;
        if order.len() != rids.len() {
            return Err(e(format!("order lists {} rids, the table holds {}", order.len(), rids.len())));
        }
        let ints = |x: &Value, what: &str| -> Result<Vec<i64>> {
            x.as_array().ok_or_else(|| e(format!("{what} is not a list")))?.iter().map(|i| i.as_i64().ok_or_else(|| e(format!("{what} holds a non-integer")))).collect()
        };
        let mut requests = Vec::new();
        for rid in order {
            let rid = rid.as_str().ok_or_else(|| e("order holds a non-string".into()))?;
            let r = rids.get(rid).ok_or_else(|| e(format!("{rid} is in order, not in rids")))?;
            let rank = r.get("serving_rank").and_then(Value::as_u64).filter(|&x| (x as usize) < WORLD).ok_or_else(|| e(format!("{rid}: no serving_rank")))? as usize;
            let ids = ints(r.get("prompt_ids").unwrap_or(&Value::Null), &format!("{rid} prompt_ids"))?;
            let pos = ints(r.get("positions").unwrap_or(&Value::Null), &format!("{rid} positions"))?;
            if ids.is_empty() || pos.len() != ids.len() || pos.iter().enumerate().any(|(i, &p)| p != i as i64) {
                return Err(e(format!("{rid}: prompt positions are not 0..n-1")));
            }
            let st = r.get("steps").and_then(Value::as_object).ok_or_else(|| e(format!("{rid}: no steps")))?;
            let mut steps = Vec::new();
            let mut prev: Option<usize> = None;
            for i in 1..=st.len() {
                let name = format!("v{i}");
                let s = st.get(&name).ok_or_else(|| e(format!("{rid}: steps are not v1..v{}", st.len())))?;
                let fed = ints(s.get("fed").unwrap_or(&Value::Null), &format!("{rid} {name} fed"))?;
                let fp = ints(s.get("positions").unwrap_or(&Value::Null), &format!("{rid} {name} positions"))?;
                let graph_bs = s.get("graph_bs").and_then(Value::as_u64).filter(|&b| b >= 1 && b as usize <= VERIFY_REQUESTS).ok_or_else(|| e(format!("{rid} {name}: no graph_bs in 1..{VERIFY_REQUESTS}")))? as usize;
                let sizes = ints(s.get("sizes").unwrap_or(&Value::Null), &format!("{rid} {name} sizes"))?;
                if fed.len() != DRAFT_TOKENS || fp.len() != DRAFT_TOKENS || fp[0] < 0 || fp.iter().enumerate().any(|(j, &p)| p != fp[0] + j as i64) {
                    return Err(e(format!("{rid} {name}: not {DRAFT_TOKENS} fed tokens at consecutive positions")));
                }
                if sizes.len() != WORLD || sizes.iter().any(|&n| n != (graph_bs * DRAFT_TOKENS) as i64) {
                    return Err(e(format!("{rid} {name}: gathered rows {sizes:?}, not {} on every rank", graph_bs * DRAFT_TOKENS)));
                }
                if fed.iter().any(|&t| t < 0 || t as usize >= VOCAB) {
                    return Err(e(format!("{rid} {name}: a fed token outside the vocabulary")));
                }
                let position = fp[0] as usize;
                let ok = match prev {
                    None => position == ids.len(),
                    Some(p) => position > p && position <= p + DRAFT_TOKENS,
                };
                if !ok {
                    return Err(e(format!("{rid} {name}: first position {position} does not follow the previous step ({prev:?}, prompt {})", ids.len())));
                }
                prev = Some(position);
                steps.push(VerifyStepIn { name, fed: [fed[0], fed[1], fed[2], fed[3]], position, graph_bs });
            }
            requests.push(VerifyRequestIn { rid: rid.to_string(), rank, ids, steps });
        }
        if requests.is_empty() {
            return Err(e("no request".into()));
        }
        Ok(VerifyInputs { ga_pages, swa_pages, requests, sha256: sha256.to_string() })
    }

    /// The last position any forward of the inputs writes.
    pub fn max_position(&self) -> usize {
        self.requests
            .iter()
            .map(|r| r.steps.iter().map(|s| s.position + DRAFT_TOKENS - 1).max().unwrap_or(0).max(r.ids.len() - 1))
            .max()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn inputs_json() -> Value {
        json!({"kind": "MIMO26F_P5C_INPUTS", "verdict": "CONSISTENT", "draft_tokens": 4, "world": 8,
               "pools": {"ga_pages": 64, "swa_pages": 48}, "order": ["p5c-a", "p5c-b"],
               "rids": {
                 "p5c-a": {"serving_rank": 5, "prompt_ids": [1, 2, 3], "positions": [0, 1, 2],
                           "steps": {"v1": {"fed": [7, 8, 9, 10], "positions": [3, 4, 5, 6], "graph_bs": 1, "sizes": [4, 4, 4, 4, 4, 4, 4, 4]},
                                     "v2": {"fed": [11, 12, 13, 14], "positions": [5, 6, 7, 8], "graph_bs": 1, "sizes": [4, 4, 4, 4, 4, 4, 4, 4]}}},
                 "p5c-b": {"serving_rank": 2, "prompt_ids": [4, 5], "positions": [0, 1],
                           "steps": {"v1": {"fed": [1, 2, 3, 4], "positions": [2, 3, 4, 5], "graph_bs": 1, "sizes": [4, 4, 4, 4, 4, 4, 4, 4]}}}}})
    }

    #[test]
    fn the_inputs_parse_in_dump_order() {
        let v = VerifyInputs::parse(&inputs_json(), "ab").unwrap();
        assert_eq!((v.ga_pages, v.swa_pages, v.requests.len()), (64, 48, 2));
        assert_eq!(v.requests[0].rid, "p5c-a");
        assert_eq!(v.requests[0].steps[1], VerifyStepIn { name: "v2".into(), fed: [11, 12, 13, 14], position: 5, graph_bs: 1 });
        assert_eq!(v.max_position(), 8);
    }

    #[test]
    fn inconsistent_inputs_are_refused() {
        let bad = |f: &dyn Fn(&mut Value)| {
            let mut v = inputs_json();
            f(&mut v);
            VerifyInputs::parse(&v, "").unwrap_err().to_string()
        };
        assert!(bad(&|v| v["verdict"] = json!("MISMATCH")).contains("CONSISTENT"));
        assert!(bad(&|v| v["rids"]["p5c-a"]["steps"]["v1"]["positions"] = json!([4, 5, 6, 7])).contains("does not follow"));
        assert!(bad(&|v| v["rids"]["p5c-a"]["steps"]["v2"]["positions"] = json!([3, 4, 5, 6])).contains("does not follow"));
        assert!(bad(&|v| v["rids"]["p5c-a"]["steps"]["v2"]["positions"] = json!([8, 9, 10, 11])).contains("does not follow"));
        assert!(bad(&|v| v["rids"]["p5c-a"]["steps"]["v1"]["positions"] = json!([3, 4, 6, 7])).contains("consecutive"));
        assert!(bad(&|v| v["rids"]["p5c-a"]["steps"]["v1"]["sizes"] = json!([4, 0, 0, 0, 0, 0, 0, 0])).contains("gathered rows"));
        assert!(bad(&|v| v["rids"]["p5c-b"]["steps"] = json!({"v2": v["rids"]["p5c-a"]["steps"]["v1"].clone()})).contains("v1..v1"));
        assert!(bad(&|v| v["order"] = json!(["p5c-a"])).contains("order lists"));
        assert!(bad(&|v| v["pools"]["ga_pages"] = json!(1)).contains("ga_pages"));
    }

    #[test]
    fn the_timing_summary_takes_order_statistics() {
        let s = timing_summary(&[5.0, 1.0, 3.0, 2.0, 4.0]);
        assert_eq!((s["median_ms"].as_f64(), s["min_ms"].as_f64(), s["max_ms"].as_f64()), (Some(3.0), Some(1.0), Some(5.0)));
        assert!(timing_summary(&[]).is_null());
    }
}
