//! The draft heads' extend after a graph verify as one CUDA graph, as SGLang 0.5.23 runs it
//! (`OneGraphMultiLayerEagleMultiStepDraftExtendCudaGraphRunner`, `multi_layer_eagle_draft_extend_cuda_graph_runner.py`,
//! with `_draft_extend_for_decode` of `multi_layer_eagle_worker_v2.py`): the three heads' steps in one graph, each
//! embedding the device input ids, running its layer and the LM head over every row (under DP attention the
//! logits processor keeps every row: `prune_draft_extend_logits` is off with the gathered buffer), widening the
//! logits and taking each request's draft at its selected row (`next_token_logits[select_index]`, `softmax`,
//! `fast_topk` with top-k 1), with the competitor's Triton `rotate_input_ids` between two steps.
//!
//! - The graph's static inputs are written by one launch of the competitor's Triton draft-extend prepare
//!   (`fill_draft_extend_prepare_buffers`) from the accept step's device outputs: its `predict` as the ids, its
//!   accepted-draft counts as `num_correct_drafts` (then `select_index = 4 i + num_correct_drafts`), the verify's
//!   positions, sliding-window slots and hidden rows. A decode step thus chains the verify graph, the accept
//!   kernels, the prepare and the draft graph, and synchronizes once at its end ([`S5Rank::mtp_decode_graph`]).
//! - The graph of `bs` requests (a decode graph key, the step's verify key) holds `4 bs` rows: the rank's own
//!   requests first; the padded requests after take the prepare's sentinels (ids, positions and slots 0,
//!   `seq_lens` 1, their stale correct-draft counts, whose drafts are discarded).
//! - The heads' pools are indexed by the sliding-window pool's pages, so the page table is the verify's
//!   sliding-window table (the competitor's backend builds it from `req_to_token` before each replay).
//! - The torch ops of a capture allocate from the device's private torch capture pool.
//! - The draft extend after a prompt piece and after an eager verify stays eager, as there.

use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{json, Value};

use super::{err, graph_key, Placement, S5Rank, DRAFT_TOKENS, VERIFY_REQUESTS, VERIFY_ROWS};
use crate::mimo::device::accept::{accept_stage, AcceptReq, Accepted};
use crate::mimo::device::backend::Launch;
use crate::mimo::device::mtp::MTP_HEADS;
use crate::mimo::device::s2::WORLD;
use crate::mimo::device::s3::DECODE_PAGE_TABLE_WIDTH;
use crate::mimo::device::{Comm, DevPtr, Device, FillLaunch, RotateLaunch};
use crate::mimo::layer0::{HIDDEN, VOCAB};
use crate::Result;

use super::verify::VerifyReq;

/// The device's graph keys of the draft graphs, apart from the decode and the verify graphs'.
const DRAFT_KEY_BASE: usize = 1 << 17;
/// Bytes between the two per-request sources of the prepare in [`DraftBufs::src`] (16-byte aligned, as the
/// prepare's cubins take every pointer).
const SRC_SPLIT: usize = VERIFY_REQUESTS * 8;

/// The static buffers of the draft graphs (the competitor's `MultiLayerEagleDraftExtendCudaGraphRunner` buffers).
#[derive(Clone, Copy, Debug)]
struct DraftBufs {
    /// int64 `[VERIFY_ROWS]`: input ids (rotated in place between heads), positions, KV slots.
    ids: DevPtr,
    pos: DevPtr,
    slots: DevPtr,
    /// int32 `[VERIFY_REQUESTS]`: the keys each request attends to.
    seq_lens: DevPtr,
    /// int64, int32, int32, int64, each `[VERIFY_REQUESTS]`: request pool indices, correct-draft counts (zeroed:
    /// a padded request's stale count selects a row of its own), accepted-token counts, selected rows.
    req_pool: DevPtr,
    correct: DevPtr,
    accepted: DevPtr,
    select: DevPtr,
    /// bf16 `[VERIFY_ROWS, 4096]`: the verify's hidden rows (zeroed: a padded row reads a finite value).
    hidden: DevPtr,
    /// int32 `[WORLD]` each: the gathered-buffer counts.
    global: DevPtr,
    global_logprob: DevPtr,
    /// int32 `[VERIFY_REQUESTS + 1]`: `0, 4, 8, ...` (`cu_seqlens_q`); int32 `[VERIFY_REQUESTS]`: `4 i` and 4
    /// (`extend_start_loc`, `extend_seq_lens`).
    cu: DevPtr,
    start_loc: DevPtr,
    ext_lens: DevPtr,
    /// int64 `[MTP_HEADS, VERIFY_REQUESTS]`: each head's draft per request.
    drafts: DevPtr,
    /// int64 `[2, VERIFY_REQUESTS]`: the prepare's per-request sources, `seq_lens` then the request indices.
    src: DevPtr,
    /// bf16 `[VOCAB, 4096]`: the embedding table.
    embedding: DevPtr,
}

/// A draft graph of one request count.
struct DraftGraph {
    replays: usize,
    capture: Value,
}

/// The draft graphs of a rank.
pub(in crate::mimo::device) struct DraftGraphs {
    bufs: DraftBufs,
    graphs: BTreeMap<usize, DraftGraph>,
    /// The check mode: every graph step runs the eager draft extend again over the same rows and counts the
    /// drafts that differ (requests compared, drafts differing, the first difference).
    check: Option<(u64, u64, Value)>,
}

fn bytes64(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes32(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl<'a, D: Device + Comm> S5Rank<'a, D> {
    /// Sets up the draft graphs after [`S5Rank::mtp_setup`]: their static buffers and the embedding table on the
    /// device. Needs the pools placed apart and a device with the graph's launches. With `check`, every graph
    /// step also runs the eager draft extend over the same rows and counts the drafts that differ (a debug mode:
    /// the eager pass writes the heads' KV again).
    pub fn draft_graph_setup(&mut self, check: bool) -> Result<()> {
        if self.mtp.as_ref().is_some_and(|m| m.graph.is_some()) {
            return Ok(());
        }
        if self.mtp.is_none() {
            return Err(err("the draft graph is set up after the MTP path"));
        }
        if !self.cfg.swa_apart {
            return Err(err("the draft graph takes the verify's sliding-window placement (pools apart)"));
        }
        if !self.s2.l0.dev.draft_graph_kernels() {
            return Err(err(format!("{}: no draft graph launches (the kit's MTP Triton cubins and the sampler shim)", self.s2.l0.dev.name())));
        }
        let embedding = self.s2.l0.embedding_table()?;
        let dev = &mut self.s2.l0.dev;
        let (rows, reqs) = (VERIFY_ROWS, VERIFY_REQUESTS);
        let b = DraftBufs {
            ids: dev.alloc(rows * 8)?,
            pos: dev.alloc(rows * 8)?,
            slots: dev.alloc(rows * 8)?,
            seq_lens: dev.alloc(reqs * 4)?,
            req_pool: dev.alloc(reqs * 8)?,
            correct: dev.alloc(reqs * 4)?,
            accepted: dev.alloc(reqs * 4)?,
            select: dev.alloc(reqs * 8)?,
            hidden: dev.alloc(rows * HIDDEN * 2)?,
            global: dev.alloc(WORLD * 4)?,
            global_logprob: dev.alloc(WORLD * 4)?,
            cu: dev.alloc((reqs + 1) * 4)?,
            start_loc: dev.alloc(reqs * 4)?,
            ext_lens: dev.alloc(reqs * 4)?,
            drafts: dev.alloc(MTP_HEADS * reqs * 8)?,
            src: dev.alloc(2 * SRC_SPLIT)?,
            embedding,
        };
        dev.upload(b.cu, &bytes32(&(0..=reqs).map(|i| (i * DRAFT_TOKENS) as i32).collect::<Vec<_>>()))?;
        dev.upload(b.start_loc, &bytes32(&(0..reqs).map(|i| (i * DRAFT_TOKENS) as i32).collect::<Vec<_>>()))?;
        dev.upload(b.ext_lens, &bytes32(&[DRAFT_TOKENS as i32; VERIFY_REQUESTS]))?;
        dev.upload(b.correct, &bytes32(&[0; VERIFY_REQUESTS]))?;
        dev.upload(b.hidden, &vec![0u8; rows * HIDDEN * 2])?;
        dev.upload(b.drafts, &bytes64(&[0; MTP_HEADS * VERIFY_REQUESTS]))?;
        dev.sync()?;
        let m = self.mtp.as_deref_mut().expect("checked");
        m.graph = Some(Box::new(DraftGraphs { bufs: b, graphs: BTreeMap::new(), check: check.then(|| (0, 0, Value::Null)) }));
        Ok(())
    }

    /// Whether decode steps run the draft graph.
    pub fn draft_graph_on(&self) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.graph.is_some())
    }

    fn draft_bufs(&self) -> Result<DraftBufs> {
        self.mtp.as_ref().and_then(|m| m.graph.as_ref()).map(|g| g.bufs).ok_or_else(|| err("the draft graph is not set up"))
    }

    /// Writes every request of the static inputs padded, as the prepare writes a padded request (ids, positions,
    /// slots 0, `seq_lens` 1, the selected row `4 i` of a zero count): a capture's warm-up then writes the heads'
    /// KV at the reserved slot 0 only.
    fn draft_pad_feed(&mut self) -> Result<()> {
        let b = self.draft_bufs()?;
        let dev = &mut self.s2.l0.dev;
        let zeros = bytes64(&[0; VERIFY_ROWS]);
        dev.upload(b.ids, &zeros)?;
        dev.upload(b.pos, &zeros)?;
        dev.upload(b.slots, &zeros)?;
        dev.upload(b.seq_lens, &bytes32(&[1; VERIFY_REQUESTS]))?;
        dev.upload(b.correct, &bytes32(&[0; VERIFY_REQUESTS]))?;
        dev.upload(b.select, &bytes64(&(0..VERIFY_REQUESTS).map(|i| (i * DRAFT_TOKENS) as i64).collect::<Vec<_>>()))
    }

    /// The draft graph's body for `bs` requests on the static inputs: per head, the rotation of the ids after
    /// the first, then the head's step writing its drafts.
    fn draft_body(&mut self, bs: usize) -> Result<()> {
        let b = self.draft_bufs()?;
        let (_, _, table) = self.verify_window_inputs()?;
        let a = super::AttnIn {
            batch: bs,
            max_q: DRAFT_TOKENS,
            pos: b.pos,
            slots: b.slots,
            cu: b.cu,
            seqused: b.seq_lens,
            table,
            width: DECODE_PAGE_TABLE_WIDTH,
            swa: None,
            fused: false,
        };
        let m = self.mtp.as_deref().ok_or_else(|| err("the MTP path is not set up"))?;
        let env = m.tables.env(&m.arms);
        for k in 0..MTP_HEADS {
            if k > 0 {
                let r = RotateLaunch {
                    input_ids: b.ids,
                    extend_start_loc: b.start_loc,
                    extend_seq_lens: b.ext_lens,
                    topk_index: b.drafts + ((k - 1) * VERIFY_REQUESTS * 8) as u64,
                    select_index: b.select,
                    bs,
                };
                self.s2.l0.dev.mtp_rotate(&r)?;
                self.s2.l0.launches.push(Launch { op: "rotate_input_ids", detail: "triton".into() });
            }
            let index = b.drafts + (k * VERIFY_REQUESTS * 8) as u64;
            m.heads.forward_graph(&mut self.s2.l0, k, b.ids, b.hidden, &a, &env, b.embedding, b.select, index)?;
        }
        Ok(())
    }

    /// Captures the draft graph of `bs` requests unless it is captured: the static inputs padded, the body
    /// launched eagerly (the warm-up), the inputs padded again (the warm-up rotated the ids), then the capture
    /// with torch's allocations in the torch capture pool.
    fn draft_capture(&mut self, bs: usize, at: &str) -> Result<Value> {
        if bs == 0 || bs > VERIFY_REQUESTS || graph_key(bs)? != bs {
            return Err(err(format!("a draft graph of {bs} requests (a decode graph key)")));
        }
        if self.mtp.as_ref().and_then(|m| m.graph.as_ref()).is_some_and(|g| g.graphs.contains_key(&bs)) {
            return Ok(Value::Null);
        }
        let t0 = Instant::now();
        let mark = self.s2.l0.dev.alloc_mark();
        self.draft_pad_feed()?;
        self.draft_body(bs)?;
        self.drain("eager");
        self.s2.l0.dev.sync()?;
        self.draft_pad_feed()?;
        self.s2.l0.dev.select_graph(DRAFT_KEY_BASE + bs)?;
        self.s2.l0.dev.begin_capture()?;
        let r = match self.s2.l0.dev.torch_capture_pool(true) {
            Ok(()) => {
                let r = self.draft_body(bs);
                let closed = self.s2.l0.dev.torch_capture_pool(false);
                r.and(closed)
            }
            Err(e) => Err(e),
        };
        let end = self.s2.l0.dev.end_capture();
        r?;
        end?;
        let launches = self.s2.l0.launches.len();
        self.drain("graph");
        self.s2.l0.dev.release_to(mark)?;
        self.s2.l0.dev.sync()?;
        let capture = json!({"graph_launches": launches, "at": at, "seconds": (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0});
        let g = self.mtp.as_deref_mut().and_then(|m| m.graph.as_deref_mut()).ok_or_else(|| err("the draft graph is not set up"))?;
        g.graphs.insert(bs, DraftGraph { replays: 0, capture: capture.clone() });
        Ok(capture)
    }

    /// Captures the draft graph of every count of [`super::verify_keys`]`(max_requests)` before serving (after the
    /// verify graphs). Returns each capture by request count.
    pub fn capture_draft_keys(&mut self, max_requests: usize) -> Result<Value> {
        let mut out = serde_json::Map::new();
        for key in super::verify_keys(max_requests)? {
            out.insert(key.to_string(), self.draft_capture(key, "start")?);
        }
        Ok(Value::Object(out))
    }

    /// The draft graphs' report: per request count, its replays and its capture, and the check mode's counts
    /// (null without the draft graph).
    pub fn graphs_report_draft(&self) -> Value {
        let Some(g) = self.mtp.as_ref().and_then(|m| m.graph.as_ref()) else { return Value::Null };
        let mut v: serde_json::Map<String, Value> =
            g.graphs.iter().map(|(k, x)| (k.to_string(), json!({"replays": x.replays, "capture": x.capture}))).collect();
        if let Some((compared, differ, first)) = &g.check {
            v.insert("check".into(), json!({"requests": compared, "differ": differ, "first": first}));
        }
        Value::Object(v)
    }

    /// A serving decode step with MTP on the graphs of `key` requests (every rank the same key): this rank's
    /// `verify` requests (at least one) and their accept steps `reqs` (same order). The accept step's and the
    /// prepare's inputs are uploaded first; then the verify graph, the accept kernels, the prepare and the draft
    /// graph run with no host synchronization; the step synchronizes once and reads back each request's
    /// accepted run and its three drafts.
    pub(in crate::mimo::device) fn mtp_decode_graph(&mut self, verify: &[VerifyReq], reqs: &[AcceptReq], key: usize, place: &dyn Placement) -> Result<(Vec<Accepted>, Vec<[i64; MTP_HEADS]>)> {
        let n = verify.len();
        if n == 0 || n != reqs.len() || n > key {
            return Err(err(format!("a draft graph step of {n} verify requests, {} accept steps, graph key {key}", reqs.len())));
        }
        self.draft_capture(key, "first use")?;
        let b = self.draft_bufs()?;
        let stage = accept_stage(&mut self.s2.l0.dev, VOCAB, reqs)?;
        // The prepare's per-request sources: the keys after the verify's rows (`seq_lens + 4`), the requests.
        let mut src = vec![0i64; 2 * VERIFY_REQUESTS];
        for (i, v) in verify.iter().enumerate() {
            src[i] = (v.position + DRAFT_TOKENS) as i64;
            src[VERIFY_REQUESTS + i] = v.req as i64;
        }
        self.s2.l0.dev.upload(b.src, &bytes64(&src))?;
        self.clock.lap("accept inputs");
        self.verify_graph_step(verify, key, Some(place))?;
        let m = self.mtp.as_deref_mut().ok_or_else(|| err("the MTP path is not set up"))?;
        let (hidden, staged) = m.hidden.take().ok_or_else(|| err("a draft graph step without the verify's hidden rows"))?;
        if staged != n * DRAFT_TOKENS {
            return Err(err(format!("{staged} verify rows staged for {n} requests")));
        }
        let logits = m.logits_f32;
        let check = self.mtp.as_deref_mut().and_then(|m| m.edit_check.as_mut());
        stage.launch(&mut self.s2.l0.dev, logits, None, check)?;
        let (pos, swa_slots, _) = self.verify_window_inputs()?;
        let fill = FillLaunch {
            input_ids: b.ids,
            positions: b.pos,
            out_cache_loc: b.slots,
            src_input_ids: stage.predict,
            src_positions: pos,
            src_out_cache_loc: swa_slots,
            seq_lens: b.seq_lens,
            req_pool_indices: b.req_pool,
            num_correct_drafts: b.correct,
            num_accept_tokens: b.accepted,
            select_index: b.select,
            src_seq_lens: b.src,
            src_req_pool_indices: b.src + SRC_SPLIT as u64,
            src_num_correct_drafts: stage.count,
            // The competitor passes the accept lengths, read only by its state-space models' commit (MiMo has
            // none); the graph never reads them.
            src_num_accept_tokens: stage.count,
            hidden_states: b.hidden,
            src_hidden_states: hidden,
            global_num_tokens: b.global,
            global_num_tokens_for_logprob: b.global_logprob,
            num_tokens: n * DRAFT_TOKENS,
            max_num_token: VERIFY_ROWS,
            raw_bs: n,
            bs: key,
            max_bs: VERIFY_REQUESTS,
            num_tokens_per_bs: DRAFT_TOKENS,
            num_front_tokens: 0,
            seq_len_fill_value: 1,
            hidden: HIDDEN,
            num_global: WORLD,
        };
        self.s2.l0.dev.mtp_fill(&fill)?;
        self.s2.l0.dev.select_graph(DRAFT_KEY_BASE + key)?;
        self.s2.l0.dev.replay()?;
        self.clock.lap("launch");
        let accepted = stage.collect(&mut self.s2.l0.dev)?;
        let mut bytes = vec![0u8; MTP_HEADS * VERIFY_REQUESTS * 8];
        self.s2.l0.dev.download(b.drafts, &mut bytes)?;
        self.clock.lap("gpu");
        let all: Vec<i64> = bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes"))).collect();
        let mut drafts = vec![[0i64; MTP_HEADS]; n];
        for (i, d) in drafts.iter_mut().enumerate() {
            for (k, t) in d.iter_mut().enumerate() {
                *t = all[k * VERIFY_REQUESTS + i];
                if *t < 0 || *t as usize >= VOCAB {
                    return Err(err(format!("head {k} drafted token {t} for request {i}")));
                }
            }
        }
        let m = self.mtp.as_deref_mut().expect("checked");
        m.extends += 1;
        m.rows += (n * DRAFT_TOKENS) as u64;
        if let Some(g) = m.graph.as_deref_mut().and_then(|g| g.graphs.get_mut(&key)) {
            g.replays += 1;
        }
        let check = m.graph.as_ref().is_some_and(|g| g.check.is_some());
        if check {
            // The eager draft extend below takes the verify's hidden rows again.
            m.hidden = Some((hidden, staged));
        }
        self.count(&format!("draft graph b{key}"));
        if check {
            // The eager draft extend over the same rows: the accept step's predict, the selected rows.
            let ids: Vec<i64> = accepted.iter().flat_map(|a| a.predict.map(i64::from)).collect();
            let select: Vec<usize> = accepted.iter().enumerate().map(|(i, a)| i * DRAFT_TOKENS + a.correct).collect();
            let spans: Vec<(usize, usize, usize)> = verify.iter().map(|v| (v.req, v.position, DRAFT_TOKENS)).collect();
            let eager = self.draft_extend(&spans, ids, &select, place)?;
            let g = self.mtp.as_deref_mut().and_then(|m| m.graph.as_deref_mut()).expect("checked");
            let c = g.check.as_mut().expect("checked");
            c.0 += n as u64;
            for (i, (a, b)) in drafts.iter().zip(&eager).enumerate() {
                let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
                if differ > 0 && c.2.is_null() {
                    c.2 = json!({"key": key, "request": i, "graph": a, "eager": b});
                }
                c.1 += differ as u64;
            }
        }
        Ok((accepted, drafts))
    }
}
