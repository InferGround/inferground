//! The serving worker's MTP path on one rank, as SGLang 0.5.23's multi-layer EAGLE worker runs it
//! (`srt/speculative/multi_layer_eagle_worker_v2.py`, 3 steps, top-k 1, 4 draft tokens): the target's verify
//! ([`super::verify`]), the accept step ([`crate::mimo::device::accept`]) and the draft heads' extend
//! ([`crate::mimo::device::mtp`]) after every extend and verify step.
//!
//! - A step that runs the target stages its logits (widened to fp32, the accept kernels' input) and the
//!   hidden rows after the final norm (`spec_info.hidden_states`), valid until the step's memory is
//!   released.
//! - The draft extend after a prompt piece (`_draft_extend_for_prefill`) feeds head 0 the piece's ids moved one
//!   row left with the token sampled at the piece's last row last (`rotate_input_ids` with `next_token_ids`; an
//!   unfinished prompt's piece takes its sampled token too, as there), the target's hidden rows of the piece
//!   and the piece's positions, and takes each head's logits at the piece's last row.
//! - The draft extend after a verify (`_draft_extend_for_decode`, `prepare_for_draft_extend`) feeds the 4
//!   rows of each request at the verified positions: the accept step's `predict` as ids, the verify's hidden
//!   rows, and takes the logits at the request's last accepted row (`select_index = 4 i + accept_len - 1`).
//! - Between heads each request's ids move one row left (its last row keeps its id) and the head's draft
//!   token is written at the selected row; the heads are not chained (each takes the target's hidden rows).
//!   A head's draft is `argmax(softmax(logits))` (`fast_topk(probs, 1)`).
//! - The heads' KV pools are indexed by the sliding-window pool's pages (the competitor's draft pools go
//!   through `full_to_swa_index_mapping`), so a request's draft keys sit at its sliding-window slots.

use serde_json::{json, Value};

use super::{err, host_meta, paged, Placement, S5Rank, VERIFY_ROWS};
use crate::mimo::device::accept::{accept_checked, AcceptReq, Accepted, EditCheck};
use crate::mimo::device::mtp::{HeadTables, MtpHeads, MTP_HEADS};
use crate::mimo::device::s2::Arms;
use crate::mimo::device::{Comm, DevPtr, Device};
use crate::mimo::layer0::VOCAB;
use crate::Result;

/// The MTP state of a rank.
pub(in crate::mimo::device) struct MtpServe {
    pub(super) heads: MtpHeads,
    pub(super) tables: HeadTables,
    /// The cuBLAS paths of the heads' eh_proj, o_proj (above 16 rows) and LM head.
    pub(super) arms: Arms,
    /// fp32 `[VERIFY_ROWS, VOCAB]`: the staged verify logits (SGLang's verify takes `logits_output.next_token_logits`,
    /// fp32).
    pub(super) logits_f32: DevPtr,
    /// The staged target hidden rows (bf16 `[rows, 4096]`) and their count.
    pub(super) hidden: Option<(DevPtr, usize)>,
    /// Draft extends run and the rows they fed (eager or in the draft graph).
    pub(super) extends: u64,
    pub(super) rows: u64,
    /// The draft-extend graph after a graph verify ([`S5Rank::draft_graph_setup`]), None: the eager draft extend.
    pub(super) graph: Option<Box<super::draft_graph::DraftGraphs>>,
    /// The verify edit check's counts ([`S5Rank::verify_edit_check_setup`]), None: off.
    pub(super) edit_check: Option<EditCheck>,
}

impl<'a, D: Device + Comm> S5Rank<'a, D> {
    /// Sets up the MTP path after the target's weights: the three draft heads (their pools as many pages as the
    /// sliding-window pool, whose page numbers index them), the verify graphs' inputs for up to `max_requests`
    /// requests and the accept step's logits buffer.
    pub fn mtp_setup(&mut self, heads: MtpHeads, arms: Arms, max_requests: usize) -> Result<()> {
        if heads.heads() != MTP_HEADS {
            return Err(err(format!("{} of the {MTP_HEADS} draft heads are loaded", heads.heads())));
        }
        if heads.pool_pages() != self.s2.cfg.swa_pool_pages {
            return Err(err("the draft heads' pools must have the sliding-window pool's pages"));
        }
        if self.s2.lm_head == 0 {
            return Err(err("the MTP path is set up after the target's LM head"));
        }
        self.verify_setup(max_requests)?;
        let tables = HeadTables { swa_rope: self.s2.swa_rope, swa_rope_rows: self.s2.swa_rope_rows, lm_head: self.s2.lm_head };
        let logits_f32 = self.s2.l0.dev.alloc(VERIFY_ROWS * VOCAB * 4)?;
        self.mtp = Some(Box::new(MtpServe { heads, tables, arms, logits_f32, hidden: None, extends: 0, rows: 0, graph: None, edit_check: None }));
        Ok(())
    }

    /// Turns on the verify edit check after [`S5Rank::mtp_setup`]: every accept step compares its logit edits and
    /// logprobs with the host reference ([`EditCheck`]; a debug mode, it synchronizes the steps).
    pub fn verify_edit_check_setup(&mut self) -> Result<()> {
        let m = self.mtp.as_deref_mut().ok_or_else(|| err("the verify edit check is set up after the MTP path"))?;
        m.edit_check.get_or_insert_with(EditCheck::default);
        Ok(())
    }

    pub fn mtp_on(&self) -> bool {
        self.mtp.is_some()
    }

    /// Stages a target step's bf16 logits (`rows` rows, widened into the fp32 buffer; verify steps only) and
    /// its hidden rows. Without the MTP path, nothing.
    pub(super) fn mtp_stage(&mut self, logits: Option<DevPtr>, hidden: DevPtr, rows: usize) -> Result<()> {
        let Some(m) = self.mtp.as_mut() else { return Ok(()) };
        m.hidden = Some((hidden, rows));
        if let Some(l) = logits {
            if rows > VERIFY_ROWS {
                return Err(err(format!("{rows} verify rows staged (at most {VERIFY_ROWS})")));
            }
            let dst = m.logits_f32;
            self.s2.l0.dev.widen_bf16(l, dst, rows * VOCAB)?;
        }
        Ok(())
    }

    /// The accept step of this rank's verify requests (`reqs`, in the verify's row order) on the staged logits.
    pub(in crate::mimo::device) fn mtp_accept(&mut self, reqs: &[AcceptReq]) -> Result<Vec<Accepted>> {
        let m = self.mtp.as_ref().ok_or_else(|| err("the MTP path is not set up"))?;
        match m.hidden {
            Some((_, rows)) if rows == reqs.len() * super::DRAFT_TOKENS => {}
            _ => return Err(err("an accept step without its verify rows staged")),
        }
        let logits = m.logits_f32;
        let check = self.mtp.as_deref_mut().and_then(|m| m.edit_check.as_mut());
        let out = accept_checked(&mut self.s2.l0.dev, logits, VOCAB, reqs, None, check)?;
        self.clock.lap("accept");
        Ok(out)
    }

    /// The draft heads' extend over the staged rows of the step that just ran: `pieces` (request, first
    /// position, rows) in the step's row order, placed by `place` (its sliding-window pages index the heads'
    /// pools); `ids` head 0's input ids; `select` per piece the row (of the step's rows) whose logits give the
    /// draft. Returns each piece's three draft tokens.
    pub(in crate::mimo::device) fn draft_extend(&mut self, pieces: &[(usize, usize, usize)], mut ids: Vec<i64>, select: &[usize], place: &dyn Placement) -> Result<Vec<[i64; MTP_HEADS]>> {
        let m = self.mtp.as_deref_mut().ok_or_else(|| err("the MTP path is not set up"))?;
        // The staged rows live in the step's memory: a draft extend takes them.
        let (hidden, staged) = m.hidden.take().ok_or_else(|| err("a draft extend without the target's hidden rows"))?;
        let rows: usize = pieces.iter().map(|p| p.2).sum();
        if pieces.is_empty() || rows != ids.len() || rows != staged || select.len() != pieces.len() {
            return Err(err(format!("a draft extend of {rows} rows, {} ids, {staged} hidden rows, {} selected rows", ids.len(), select.len())));
        }
        if ids.iter().any(|&t| t < 0 || t as usize >= VOCAB) {
            return Err(err("a draft extend input id outside the vocabulary"));
        }
        let mut meta = host_meta(&pieces.iter().map(|&(_, s, n)| (0, s, n)).collect::<Vec<_>>(), 0)?;
        (meta.slots, meta.table) = paged(pieces, meta.width, |r| place.pages(r).1, "sliding-window")?;
        let starts: Vec<usize> = meta.cu.iter().map(|&c| c as usize).collect();
        let mut drafts = vec![[0i64; MTP_HEADS]; pieces.len()];
        for k in 0..MTP_HEADS {
            let env = m.tables.env(&m.arms);
            let out = m.heads.forward_picked(&mut self.s2.l0, k, &ids, hidden, &meta, &env, Some(select), None)?;
            let mut bytes = vec![0u8; pieces.len() * 8];
            self.s2.l0.dev.download(out.index, &mut bytes)?;
            for (i, c) in bytes.chunks_exact(8).enumerate() {
                let t = i64::from_le_bytes(c.try_into().expect("8 bytes"));
                if t < 0 || t as usize >= VOCAB {
                    return Err(err(format!("head {k} drafted token {t}")));
                }
                drafts[i][k] = t;
                // rotate_input_ids: the piece's ids one row left, its last row kept, the draft at the selected row.
                ids.copy_within(starts[i] + 1..starts[i + 1], starts[i]);
                ids[select[i]] = t;
            }
        }
        m.extends += 1;
        m.rows += rows as u64;
        self.count(&format!("draft extend b{}", pieces.len()));
        self.clock.lap("draft");
        Ok(drafts)
    }

    /// The MTP path's counts for the worker's report (null without it).
    pub fn mtp_json(&self) -> Value {
        self.mtp.as_ref().map_or(Value::Null, |m| {
            json!({"draft_extends": m.extends, "draft_rows": m.rows, "pool_pages": m.heads.pool_pages(), "draft_graphs": self.graphs_report_draft(),
                   "verify_edit_check": m.edit_check.as_ref().map(EditCheck::json)})
        })
    }
}
