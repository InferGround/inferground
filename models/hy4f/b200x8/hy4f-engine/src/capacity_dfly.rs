//! DFly2 speculative drafter: the draft pass's attention side and host bookkeeping.
//!
//! After every target step the drafter proposes K tokens per output request (the launch's
//! `capacity::Options::mtp_drafts`, 1 to `DFLY_DRAFTS`): a block of K + 1 rows at the anchor (the
//! position the next verify's first row takes: the bonus token, then mask tokens), five draft
//! layers over it (plain residual, gated MLA,
//! dense MLP; each draft layer appends its KV rows into the target cache of its KV layer
//! and attends over the target's top-k slots of that layer, snapshotted at the request's last
//! accepted row, plus the block's causal slots), the draft final norm, then per draft slot
//! the hidden correction and the target LM head, chained on the device. Rank-local: no MoE,
//! no collectives. Reference: vLLM `models/hy_v4/nvidia/{dfly,dfly_inputs,dfly_target_reuse}.py`.
//!
//! This file holds what the attention side owns: the top-k snapshots taken during the target
//! step, the draft index rows (assembled on the device by `hy4f_kernels::hy4f::dfly_glue`), the
//! draft greedy reductions, and the pure host layout functions the CPU tests check. The NN
//! side (embedding, fusion, layers, correction and heads) is `capacity_nn.rs`'s.
use crate::{Error, Result};
use hy4f_kernels::hy4f::dfly_glue::{self, IndexMeta, MAX_BLOCK, SNAPSHOT_WIDTH};
use hy4f_kernels::hy4f::r5_greedy::RowsWorkspace as GreedyRows;
use hy4f_kernels::host::{DeviceBuf, Stream, h2d_async};

/// The draft model's weights, checkpoint and constants (`capacity_dfly_weights.rs`).
pub(crate) use super::super::capacity_dfly_weights as w1;
pub(crate) use w1::{
    DFLY_BLOCK_ROWS, DFLY_DRAFTS, DFLY_FIRST_KEY, DFLY_INDEX_WIDTH, DFLY_KV_LAYERS, DFLY_LAYERS, DFLY_MASK_TOKEN,
    DFLY_SHARED_KEY,
};

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-dfly: {value}"))
}

/// Rows of one request's largest draft block (K = `DFLY_DRAFTS`): the bonus token and one mask
/// token per draft. A launch's block is K + 1 rows ([`block_rows`]), at most this.
pub(crate) const BLOCK: usize = DFLY_BLOCK_ROWS;
const _: () = assert!(BLOCK <= MAX_BLOCK && BLOCK <= 1 + crate::serving_batch::MAX_MTP_DRAFTS);
const _: () = assert!(DFLY_KV_LAYERS.len() == DFLY_LAYERS);

/// How a draft index row is laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexMode {
    /// `DFLY_INDEX_WIDTH` columns (vLLM's 2,176): the whole snapshot, then the block.
    Wide,
    /// The DSA's 2,048 columns: the block takes the last K + 1 history columns when the
    /// snapshot is full. The trtllm-gen FP8 sparse cubins have run this width in every target
    /// step; the wide one is not yet measured on them.
    #[cfg_attr(not(test), allow(dead_code))]
    Fallback,
}
/// The draft index layout this build uses (switch to `Fallback` if the wide table is refused
/// or wrong on the device).
pub(crate) const INDEX_MODE: IndexMode = IndexMode::Wide;

/// The index row width of `mode`.
pub(crate) const fn index_width(mode: IndexMode) -> usize {
    match mode {
        IndexMode::Wide => DFLY_INDEX_WIDTH,
        IndexMode::Fallback => SNAPSHOT_WIDTH,
    }
}
const _: () = assert!(DFLY_INDEX_WIDTH >= SNAPSHOT_WIDTH + BLOCK && DFLY_INDEX_WIDTH.is_multiple_of(4));

/// The rows of a draft block with `drafts` (K) drafts: K + 1, or `None` for a K outside 1 to
/// `DFLY_DRAFTS`.
pub(crate) fn block_rows(drafts: usize) -> Option<usize> {
    (1..=DFLY_DRAFTS).contains(&drafts).then_some(drafts + 1)
}

/// The input tokens of a request's draft block of `block` rows: the bonus token, then the mask
/// tokens.
pub(crate) fn block_tokens(bonus: u32, block: usize) -> Vec<u32> {
    let mut tokens = vec![DFLY_MASK_TOKEN; block];
    tokens[0] = bonus;
    tokens
}

/// Whether a request's draft block of `block` rows fits its reservation: every one of its rows
/// is planned below `reserved` (the scheduler reserves room for them; a request at its very end
/// may not have it, and then gets no draft pass).
pub(crate) fn block_fits(anchor: u32, reserved: u32, block: usize) -> bool {
    anchor.checked_add(block as u32).is_some_and(|end| end <= reserved)
}

/// Snapshot entries a draft row of a `block`-row block keeps: the valid prefix of the target's
/// top-k row at the source row (position `anchor - 1`, so `min(anchor, 2048)` valid slots, the
/// target's own sparse attention length there), capped so the block still fits the row width.
pub(crate) fn history(anchor: u32, width: usize, block: usize) -> usize {
    (anchor as usize).min(SNAPSHOT_WIDTH).min(width - block)
}

/// A draft pass's index rows on the host: per draft row its metadata, its block slots and its
/// valid length.
pub(crate) type IndexRows = (Vec<IndexMeta>, Vec<[i32; MAX_BLOCK]>, Vec<i32>);

/// One request's draft block as the plan placed it: its snapshot (target head) row, its
/// anchor and the physical slots of its positions (K + 1 of them).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BlockLayout {
    pub(crate) source: u32,
    pub(crate) anchor: u32,
    pub(crate) slots: Vec<i32>,
}

/// The index metadata, block slots and valid lengths of every draft row, block by block
/// (row `q` of a block is draft slot `q`): `history` snapshot entries, then the slots of the
/// block's positions `anchor ..= anchor + q` (causal: a slot sees itself and the ones before).
/// Every block has the same rows, 2 to `BLOCK`.
pub(crate) fn index_layout(
    blocks: &[BlockLayout],
    width: usize,
) -> Result<IndexRows> {
    if width < SNAPSHOT_WIDTH || !width.is_multiple_of(4) {
        return Err(error("draft index width refused"));
    }
    let block = blocks.first().map_or(BLOCK, |b| b.slots.len());
    if !(2..=BLOCK).contains(&block) || blocks.iter().any(|b| b.slots.len() != block) {
        return Err(error("draft blocks must all have the same rows, two to the largest block"));
    }
    let mut meta = Vec::with_capacity(blocks.len() * block);
    let mut slots = Vec::with_capacity(blocks.len() * block);
    let mut lengths = Vec::with_capacity(blocks.len() * block);
    for layout in blocks {
        if layout.slots.iter().any(|&slot| slot < 0) {
            return Err(error("a draft block slot is not a physical slot"));
        }
        let hist = history(layout.anchor, width, block);
        let mut row_slots = [-1; MAX_BLOCK];
        row_slots[..block].copy_from_slice(&layout.slots);
        for q in 0..block {
            meta.push(IndexMeta { src: layout.source as i32, hist: hist as i32, block: q as i32 + 1, unused: 0 });
            slots.push(row_slots);
            lengths.push((hist + q + 1) as i32);
        }
    }
    Ok((meta, slots, lengths))
}

/// The draft reduction's workspace allowance: the segmented arg-max's temporary storage for
/// `max_requests` vocabulary rows (stated by the reduction library at open, well below this)
/// and its keys.
const GREEDY_ALLOWANCE: u64 = 4 << 20;

/// Device bytes the drafter allocates after the startup free-memory read, at `output_rows`
/// head rows a step, `requests` requests a draft pass and `block` rows a draft block
/// (`Options::output_rows`, `Options::step_requests`, K + 1): the NN side's workspace
/// (`DflyNn::device_bytes`), the attention side's (`Attention::device_bytes`) and the draft
/// reduction's allowance. The startup bound counts it with DFly on, at the largest K (every
/// smaller K takes less). Not in it: the step buffers sized by `output_rows`, which grow with
/// DFly's K + 1 rows a request (the trunk head's scratch and greedy rows, and the sampler's
/// planes at the first sampled request).
pub(crate) fn workspace_bytes(output_rows: usize, requests: usize, block: usize) -> u64 {
    (super::super::capacity_nn::DflyNn::device_bytes(output_rows, requests)
        + Attention::device_bytes(output_rows, requests, block)) as u64
        + GREEDY_ALLOWANCE
}

/// The requests of `sources` (output order: request, bonus token, head row) that take a draft
/// pass: not in `excluded` (failed in the step, or finished by it: no next step verifies their
/// drafts), and with their block of `block` rows inside their reservation (`extents[i]`: the
/// request's committed prefix, its anchor, and its reserved extent).
pub(crate) fn drafted_sources(
    sources: &[(u32, u32, u32)],
    excluded: &[u32],
    extents: &[(u32, u32)],
    block: usize,
) -> Vec<(u32, u32, u32)> {
    sources
        .iter()
        .zip(extents)
        .filter(|(source, &(anchor, reserved))| !excluded.contains(&source.0) && block_fits(anchor, reserved, block))
        .map(|(&source, _)| source)
        .collect()
}

/// Every source's `drafts` (K) drafts as (request, token), in source order: the draft pass's
/// (`drafted`, by request) or, for a request without a pass, its bonus token repeated (a
/// failed or finished request's are dropped by the service; one out of room ends).
pub(crate) fn draft_outputs(
    sources: &[(u32, u32, u32)],
    mut drafted: std::collections::BTreeMap<u32, Vec<u32>>,
    drafts: usize,
) -> Vec<(u32, u32)> {
    sources
        .iter()
        .flat_map(|&(request_id, bonus, _)| {
            let tokens = drafted.remove(&request_id).unwrap_or_else(|| vec![bonus; drafts]);
            tokens.into_iter().map(move |token| (request_id, token))
        })
        .collect()
}

/// A draft plan's blocks on `rank`, in plan order (by slot): for each, the index of its source
/// in `sources`, its layout (snapshot row, anchor, the physical slots of its positions) and its
/// input tokens (all blocks' rows, in plan order). Every block is whole, `block` rows of the
/// `DraftBlock` phase, and every source has exactly one.
#[allow(clippy::type_complexity)]
pub(crate) fn draft_blocks<D: crate::rank_arena::ArenaDevice>(
    plan: &crate::serving_batch::PackedBatch<'_, D>,
    rank: usize,
    sources: &[(u32, u32, u32)],
    block: usize,
) -> Result<(Vec<usize>, Vec<BlockLayout>, Vec<u32>)> {
    let local = plan.rank_rows()[rank].clone();
    let sequences = &plan.sequences()[plan.rank_sequences()[rank].clone()];
    if !(2..=BLOCK).contains(&block) || sequences.len() != sources.len() || local.len() != sources.len() * block {
        return Err(error("the draft plan differs from the draft sources"));
    }
    let mut order = Vec::with_capacity(sources.len());
    let mut blocks = Vec::with_capacity(sources.len());
    let mut ids = Vec::with_capacity(local.len());
    for (index, sequence) in sequences.iter().enumerate() {
        let at = sources
            .iter()
            .position(|s| s.0 == sequence.request_id)
            .filter(|at| !order.contains(at))
            .ok_or_else(|| error("a draft block has no source of its own"))?;
        let rows = &plan.rows()[sequence.rows.clone()];
        if sequence.phase != crate::serving_batch::RequestPhase::DraftBlock
            || sequence.rows.start != local.start + index * block
            || rows.len() != block
        {
            return Err(error("draft blocks must be whole and in plan order"));
        }
        let slots = rows
            .iter()
            .map(|row| i32::try_from(row.local_token_location).map_err(error))
            .collect::<Result<Vec<i32>>>()?;
        blocks.push(BlockLayout { source: sources[at].2, anchor: rows[0].position, slots });
        ids.extend(rows.iter().map(|r| r.token_id));
        order.push(at);
    }
    Ok((order, blocks, ids))
}

/// The device state of the attention side: the top-k snapshots of the target step, the draft
/// index rows and the draft greedy reductions.
pub(crate) struct Attention {
    /// `[DFLY_LAYERS][max_outputs][2048]` i32: the physical top-k slots of the head rows at
    /// each KV layer.
    snapshot: DeviceBuf,
    /// `[max_outputs]` u32: the local plan rows of the head rows (gather indices).
    snapshot_rows: DeviceBuf,
    /// Head rows captured in the last target step.
    captured: usize,
    max_outputs: usize,
    max_requests: usize,
    /// Rows of every draft block, K + 1.
    block: usize,
    /// `[DFLY_LAYERS][max_requests * block][width]` i32 and `[max_requests * block]` i32.
    index: DeviceBuf,
    lengths: DeviceBuf,
    meta: DeviceBuf,
    slots: DeviceBuf,
    /// Pinned: snapshot rows, metadata, slots, lengths.
    stage: DeviceBuf,
    greedy: GreedyRows,
    /// One pinned key stage per draft slot (K).
    stages: Vec<DeviceBuf>,
}

/// Byte offsets of the regions of [`Attention::stage`].
fn stage_layout(max_outputs: usize, max_rows: usize) -> [usize; 5] {
    let rows = max_outputs * 4;
    let meta = rows + max_rows * std::mem::size_of::<IndexMeta>();
    let slots = meta + max_rows * MAX_BLOCK * 4;
    let lengths = slots + max_rows * 4;
    [0, rows, meta, slots, lengths]
}

impl Attention {
    /// Device bytes [`Self::open`] allocates, the greedy reduction's workspace aside (its size
    /// is the reduction library's, stated at open). Pinned host stages are not counted.
    pub(crate) fn device_bytes(max_outputs: usize, max_requests: usize, block: usize) -> usize {
        let rows = max_requests * block;
        DFLY_LAYERS * max_outputs * SNAPSHOT_WIDTH * 4
            + max_outputs * 4
            + DFLY_LAYERS * rows * index_width(INDEX_MODE) * 4
            + rows * 4
            + rows * std::mem::size_of::<IndexMeta>()
            + rows * MAX_BLOCK * 4
    }

    /// The attention side for at most `max_outputs` head rows a step and `max_requests` draft
    /// blocks of `block` rows (K + 1, 2 to `BLOCK`) a pass.
    pub(crate) fn open(max_outputs: usize, max_requests: usize, block: usize) -> Result<Self> {
        if max_outputs == 0 || max_requests == 0 || !(2..=BLOCK).contains(&block) || max_requests * block > max_outputs {
            return Err(error("draft attention geometry refused"));
        }
        let rows = max_requests * block;
        let alloc = |bytes: usize| DeviceBuf::alloc(bytes).map_err(error);
        let pinned = |bytes: usize| DeviceBuf::alloc_pinned(bytes).map_err(error);
        let stage_end = stage_layout(max_outputs, rows)[4];
        Ok(Self {
            snapshot: alloc(DFLY_LAYERS * max_outputs * SNAPSHOT_WIDTH * 4)?,
            snapshot_rows: alloc(max_outputs * 4)?,
            captured: 0,
            max_outputs,
            max_requests,
            block,
            index: alloc(DFLY_LAYERS * rows * index_width(INDEX_MODE) * 4)?,
            lengths: alloc(rows * 4)?,
            meta: alloc(rows * std::mem::size_of::<IndexMeta>())?,
            slots: alloc(rows * MAX_BLOCK * 4)?,
            stage: pinned(stage_end)?,
            greedy: GreedyRows::new(crate::hy4f_contract::VOCAB as u32, max_requests as u32).map_err(error)?,
            stages: (1..block).map(|_| pinned(max_requests * 8)).collect::<Result<_>>()?,
        })
    }

    /// Before a target step's layers: the local plan rows of its head rows, in head order
    /// (none on a rank without outputs).
    pub(crate) fn stage_rows(&mut self, stream: &Stream, head_rows: &[usize]) -> Result<()> {
        if head_rows.len() > self.max_outputs || head_rows.iter().any(|&row| u32::try_from(row).is_err()) {
            return Err(error("more head rows than the snapshot holds"));
        }
        self.captured = head_rows.len();
        if head_rows.is_empty() {
            return Ok(());
        }
        let bytes: Vec<u8> = head_rows.iter().flat_map(|&row| (row as u32).to_le_bytes()).collect();
        h2d_async(&mut self.snapshot_rows, 0, &bytes, &self.stage, 0, stream).map_err(error)
    }

    /// In a target step, right after the selection of `layer`: if it is a KV layer of the
    /// draft, copy the head rows' physical top-k rows (`physical`, `[local_rows][2048]`, the
    /// DSA's workspace, which the next full layer overwrites) into that layer's snapshot.
    pub(crate) fn snapshot_layer(
        &mut self,
        stream: &Stream,
        layer: u16,
        physical: &DeviceBuf,
        local_rows: usize,
    ) -> Result<()> {
        let Some(slot) = DFLY_KV_LAYERS.iter().position(|&l| l == layer) else {
            return Ok(());
        };
        if self.captured == 0 || local_rows == 0 {
            return Ok(());
        }
        let row_bytes = SNAPSHOT_WIDTH * 4;
        let mut target = DeviceBuf::from_dev_ptr(
            self.snapshot.ptr_at(slot * self.max_outputs * row_bytes).cast_mut(),
            self.captured * row_bytes,
        );
        hy4f_kernels::hy4f::r4_group_rows::embedding_gather(
            stream,
            physical,
            &mut target,
            &self.snapshot_rows,
            self.captured,
            local_rows,
            row_bytes,
        )
        .map_err(error)
    }

    /// Stage the draft index metadata, slots and lengths to the device (H2D only, outside graph capture).
    pub(crate) fn stage_assemble(
        &mut self,
        stream: &Stream,
        meta: &[IndexMeta],
        slots: &[[i32; MAX_BLOCK]],
        lengths: &[i32],
        width: usize,
    ) -> Result<()> {
        let rows = meta.len();
        if rows == 0
            || rows > self.max_requests * self.block
            || slots.len() != rows
            || lengths.len() != rows
            || width != index_width(INDEX_MODE)
            || meta.iter().any(|m| !dfly_glue::meta_valid(m, self.captured, width))
        {
            return Err(error("draft index rows refused: rows, width or a source outside the snapshot"));
        }
        let layout = stage_layout(self.max_outputs, self.max_requests * self.block);
        let meta_bytes: Vec<u8> =
            meta.iter().flat_map(|m| [m.src, m.hist, m.block, m.unused]).flat_map(i32::to_le_bytes).collect();
        let slot_bytes: Vec<u8> = slots.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let length_bytes: Vec<u8> = lengths.iter().flat_map(|v| v.to_le_bytes()).collect();
        h2d_async(&mut self.meta, 0, &meta_bytes, &self.stage, layout[1], stream).map_err(error)?;
        h2d_async(&mut self.slots, 0, &slot_bytes, &self.stage, layout[2], stream).map_err(error)?;
        h2d_async(&mut self.lengths, 0, &length_bytes, &self.stage, layout[3], stream).map_err(error)?;
        Ok(())
    }

    /// Run the GPU assembly kernel after [`Self::stage_assemble`] (pure device work, CUDA-graph capturable).
    pub(crate) fn run_assemble(&mut self, stream: &Stream, rows: usize, width: usize) -> Result<()> {
        let mut out = DeviceBuf::from_dev_ptr(self.index.ptr().cast_mut(), DFLY_LAYERS * rows * width * 4);
        dfly_glue::index_rows(
            stream,
            &self.snapshot,
            self.max_outputs,
            DFLY_LAYERS,
            &self.meta,
            &self.slots,
            &mut out,
            rows,
            width,
        )
        .map_err(error)
    }

    /// A draft pass's index rows: upload the metadata, slots and lengths of `meta.len()`
    /// draft rows and assemble every draft layer's index rows on the device.
    pub(crate) fn assemble(
        &mut self,
        stream: &Stream,
        meta: &[IndexMeta],
        slots: &[[i32; MAX_BLOCK]],
        lengths: &[i32],
        width: usize,
    ) -> Result<()> {
        self.stage_assemble(stream, meta, slots, lengths, width)?;
        self.run_assemble(stream, meta.len(), width)
    }

    /// Draft layer `layer`'s index rows (`rows` rows of `width`) and the rows' valid lengths.
    pub(crate) fn rows(&self, layer: usize, rows: usize, width: usize) -> (DeviceBuf, DeviceBuf) {
        (
            DeviceBuf::from_dev_ptr(self.index.ptr_at(layer * rows * width * 4).cast_mut(), rows * width * 4),
            DeviceBuf::from_dev_ptr(self.lengths.ptr().cast_mut(), rows * 4),
        )
    }

    /// Rows of every draft block, K + 1.
    pub(crate) fn block(&self) -> usize {
        self.block
    }

    /// The draft greedy reduction and its per-slot key stages (K).
    pub(crate) fn greedy(&mut self) -> (&mut GreedyRows, &[DeviceBuf]) {
        (&mut self.greedy, &self.stages)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_block_is_the_bonus_then_mask_tokens_and_fits_its_reservation() {
        assert_eq!(BLOCK, 6);
        assert_eq!(block_tokens(42, BLOCK), [42, 120_009, 120_009, 120_009, 120_009, 120_009]);
        assert_eq!(block_tokens(42, 4), [42, 120_009, 120_009, 120_009]);
        assert!((DFLY_MASK_TOKEN as usize) < crate::hy4f_contract::VOCAB);
        assert!(block_fits(100, 106, 6) && !block_fits(101, 106, 6) && !block_fits(u32::MAX - 2, u32::MAX, 6));
        assert!(block_fits(102, 106, 4) && !block_fits(103, 106, 4));
        // K from 1 to five: K + 1 rows; nothing else.
        assert_eq!((1..=DFLY_DRAFTS).map(|k| block_rows(k).unwrap()).collect::<Vec<_>>(), [2, 3, 4, 5, 6]);
        assert_eq!((block_rows(0), block_rows(6)), (None, None));
        assert_eq!(index_width(IndexMode::Wide), 2176);
        assert_eq!(index_width(IndexMode::Fallback), 2048);
        assert_eq!((DFLY_FIRST_KEY, DFLY_SHARED_KEY), (42, 47));
    }

    #[test]
    fn history_keeps_the_valid_snapshot_prefix_and_leaves_room_for_the_block() {
        for block in 2..=BLOCK {
            // Short context: every earlier position (the target's own row reads exactly these).
            assert_eq!(history(0, 2176, block), 0);
            assert_eq!(history(1, 2176, block), 1);
            assert_eq!(history(2048, 2176, block), 2048);
            // Long context: the 2,048 selected slots, whatever the block (the wide row has room).
            assert_eq!(history(1_000_000, 2176, block), 2048);
        }
        // Fallback width: the block takes the last six columns once the snapshot is full.
        assert_eq!(history(2042, 2048, 6), 2042);
        assert_eq!(history(2043, 2048, 6), 2042);
        assert_eq!(history(1_000_000, 2048, 6), 2042);
        // A K = 3 block takes four.
        assert_eq!(history(1_000_000, 2048, 4), 2044);
    }

    /// Every draft row's index row: the snapshot prefix, then the slots of its block positions
    /// up to itself (causal), then -1; its length is the valid count. Checked end to end through
    /// the glue kernel's CPU reference, for every block size (K = 1 to 5).
    #[test]
    fn draft_rows_attend_to_the_history_then_their_causal_block() {
        let snapshot_rows = 3;
        let snapshot: Vec<i32> =
            (0..DFLY_LAYERS * snapshot_rows * SNAPSHOT_WIDTH).map(|i| 5_000_000 + i as i32).collect();
        let full = [
            // A long request (full snapshot) whose block crosses a page: slots of positions
            // 4094..4100 on pages 31 (block 9) and 32 (block 2).
            BlockLayout { source: 2, anchor: 4094, slots: vec![9 * 128 + 126, 9 * 128 + 127, 2 * 128, 2 * 128 + 1, 2 * 128 + 2, 2 * 128 + 3] },
            // A request right after a 3-token prompt: three history entries.
            BlockLayout { source: 0, anchor: 3, slots: vec![3, 4, 5, 6, 7, 8] },
        ];
        for block in 2..=BLOCK {
            let blocks: Vec<BlockLayout> =
                full.iter().map(|b| BlockLayout { slots: b.slots[..block].to_vec(), ..b.clone() }).collect();
            for mode in [IndexMode::Wide, IndexMode::Fallback] {
                let width = index_width(mode);
                let (meta, slots, lengths) = index_layout(&blocks, width).unwrap();
                assert_eq!((meta.len(), slots.len(), lengths.len()), (2 * block, 2 * block, 2 * block));
                let rows = dfly_glue::index_rows_reference(&snapshot, snapshot_rows, DFLY_LAYERS, &meta, &slots, width);
                for layer in 0..DFLY_LAYERS {
                    for (b, layout) in blocks.iter().enumerate() {
                        let hist = history(layout.anchor, width, block);
                        let snap = |c: usize| snapshot[(layer * snapshot_rows + layout.source as usize) * SNAPSHOT_WIDTH + c];
                        for q in 0..block {
                            let draft_row = b * block + q;
                            let row = &rows[(layer * 2 * block + draft_row) * width..][..width];
                            assert_eq!(lengths[draft_row] as usize, hist + q + 1);
                            assert!((0..hist).all(|c| row[c] == snap(c)), "mode {mode:?} block {b} q {q}");
                            assert_eq!(&row[hist..hist + q + 1], &layout.slots[..q + 1]);
                            assert!(row[hist + q + 1..].iter().all(|&v| v == -1));
                        }
                    }
                }
                // The wide row keeps the whole snapshot; the fallback drops its last `block` columns.
                let kept = if mode == IndexMode::Wide { 2048 } else { 2048 - block };
                assert_eq!(lengths[block - 1] as usize, kept + block);
                assert_eq!(lengths[2 * block - 1] as usize, 3 + block);
            }
        }
        // A slot that is not physical, a width the adapter cannot take, blocks of different rows,
        // a one-row block or one past the largest are refused.
        let bad = [BlockLayout { source: 0, anchor: 3, slots: vec![3, 4, -1, 6, 7, 8] }];
        assert!(index_layout(&bad, 2176).is_err());
        assert!(index_layout(&full, 2046).is_err());
        assert!(index_layout(&full, 2178).is_err());
        let mixed = [full[0].clone(), BlockLayout { slots: vec![3, 4, 5, 6], ..full[1].clone() }];
        assert!(index_layout(&mixed, 2176).is_err());
        assert!(index_layout(&[BlockLayout { slots: vec![3], ..full[1].clone() }], 2176).is_err());
        assert!(index_layout(&[BlockLayout { slots: (3..10).collect(), ..full[1].clone() }], 2176).is_err());
    }

    /// Which requests take a draft pass, and what every output request gets back: an excluded
    /// request (failed, or finished by the step) and one whose block leaves its reservation get
    /// their bonus token as placeholders; the others get their pass's drafts; all in output
    /// order, K each.
    #[test]
    fn every_output_request_gets_k_drafts_in_output_order() {
        let sources = [(7, 100, 0), (3, 101, 4), (9, 102, 5), (4, 103, 1), (5, 104, 2)];
        // Request 9 failed, request 5 finished.
        let excluded = [9, 5];
        // Request 4's block (anchor 95, 6 rows) passes its reserved extent of 100.
        let extents = [(10, 256), (200, 206), (50, 256), (95, 100), (60, 256)];
        let active = drafted_sources(&sources, &excluded, &extents, 6);
        assert_eq!(active, vec![(7, 100, 0), (3, 101, 4)]);
        // A K = 3 block (4 rows) of request 4 fits.
        assert_eq!(drafted_sources(&sources, &excluded, &extents, 4), vec![(7, 100, 0), (3, 101, 4), (4, 103, 1)]);
        for k in [5, 3] {
            let drafted = [(3, (31..31 + k).collect()), (7, (71..71 + k).collect())].into_iter().collect();
            let out = draft_outputs(&sources, drafted, k as usize);
            let k = k as usize;
            assert_eq!(out.len(), sources.len() * k);
            let of = |i: usize| out[i * k..(i + 1) * k].to_vec();
            assert_eq!(of(0), (71..71 + k as u32).map(|t| (7, t)).collect::<Vec<_>>());
            assert_eq!(of(1), (31..31 + k as u32).map(|t| (3, t)).collect::<Vec<_>>());
            assert_eq!(of(2), vec![(9, 102); k]);
            assert_eq!(of(3), vec![(4, 103); k]);
            assert_eq!(of(4), vec![(5, 104); k]);
        }
    }

    /// A draft plan's blocks in plan order (by slot), each mapped back to its source, with its
    /// anchor and the physical slots of its positions; a plan that is not whole draft blocks of
    /// the sources is refused.
    #[test]
    fn draft_blocks_map_plan_order_back_to_the_sources() {
        use super::super::capacity_requests::{Chunk, Requests};
        use crate::serving_batch::{BatchLimits, CollectiveMode, RequestPhase};
        let raw = serde_json::json!({
            "num_hidden_layers":1,"num_nextn_predict_layers":1,
            "rope_parameters":{"rope_theta":8000000,"rope_type":"default"},
            "qk_rope_head_dim":64,"qk_nope_head_dim":192,"v_head_dim":256,
            "kv_lora_rank":512,"q_lora_rank":2048,"indexer_rope_interleave":true,
            "index_head_dim":128,"index_n_heads":32,"index_topk":2048,
            "indexer_types":["full"],"vocab_size":154880,"max_position_embeddings":1048576
        });
        let config = crate::config::Hy4fConfig::from_json(&serde_json::to_vec(&raw).unwrap()).unwrap();
        let limits = BatchLimits::from_config(&config, 16, 64).unwrap();
        let mut requests = Requests::new(0, 1024, limits).unwrap();
        requests.admit(0, 0, 256).unwrap();
        requests.admit(8, 8, 256).unwrap();
        // Sources in output order: request 8 first (head row 3), then request 0 (head row 1).
        let sources = [(8, 77, 3), (0, 66, 1)];
        for block in [BLOCK, 4, 2] {
            let tokens: Vec<Vec<u32>> = sources.iter().map(|s| block_tokens(s.1, block)).collect();
            let chunks: Vec<Chunk<'_>> = sources
                .iter()
                .zip(&tokens)
                .map(|(s, tokens)| Chunk { request_id: s.0, tokens, phase: RequestPhase::DraftBlock })
                .collect();
            let plan = requests.plan_drafts(&chunks, CollectiveMode::Decode, 0).unwrap();
            let (order, blocks, ids) = draft_blocks(&plan, 0, &sources, block).unwrap();
            // Plan order is by slot: request 0 (slot 0) first.
            assert_eq!(order, vec![1, 0]);
            assert_eq!(ids, [block_tokens(66, block), block_tokens(77, block)].concat());
            for (layout, &at) in blocks.iter().zip(&order) {
                let table = requests.table(sources[at].0).unwrap();
                assert_eq!((layout.source, layout.anchor), (sources[at].2, 0));
                let expected: Vec<i32> = (0..block as u32).map(|p| (table[0] * 128 + p) as i32).collect();
                assert_eq!(layout.slots, expected);
            }
            // Sources the plan does not match exactly, or another block size, are refused.
            assert!(draft_blocks(&plan, 0, &sources[..1], block).is_err());
            assert!(draft_blocks(&plan, 0, &[(8, 77, 3), (5, 66, 1)], block).is_err());
            assert!(draft_blocks(&plan, 0, &[(8, 77, 3), (8, 66, 1)], block).is_err());
            assert!(draft_blocks(&plan, 0, &sources, block + 1).is_err());
        }
        let short = [7, 120_009];
        let partial = [Chunk { request_id: 0, tokens: &short, phase: RequestPhase::DraftBlock }];
        let plan = requests.plan_drafts(&partial, CollectiveMode::Decode, 0).unwrap();
        assert!(draft_blocks(&plan, 0, &[(0, 7, 0)], BLOCK).is_err());
        assert!(draft_blocks(&plan, 0, &[(0, 7, 0)], 1).is_err());
    }

    /// The device bytes the attention side allocates at the served geometry (32 requests, 192
    /// head rows): about 15.5 MiB.
    #[test]
    fn the_attention_workspace_size_at_the_served_geometry() {
        let bytes = Attention::device_bytes(32 * BLOCK, 32, BLOCK);
        assert_eq!(bytes, 5 * 192 * 2048 * 4 + 192 * 4 + 5 * 192 * 2176 * 4 + 192 * 4 + 192 * 16 + 192 * 32);
        assert_eq!(bytes, 16_230_912);
        // With the NN side's (21,758,336 B: the target hidden of 192 head rows, the per-request
        // rows and the draft logits of 32 rows) and the reduction allowance: about 40 MiB.
        assert_eq!(super::super::super::capacity_nn::DflyNn::device_bytes(192, 32), 18_612_608);
        assert_eq!(workspace_bytes(192, 32, BLOCK), 18_612_608 + 16_230_912 + (4 << 20));
        // The startup bound's reserve covers this workspace and the sampler's planes for DFly2's
        // 160 more output rows (four [rows, VOCAB] F32), with 4 MiB for its per-row buffers.
        let sampler_growth = (160 * 4 * crate::hy4f_contract::VOCAB * 4) as u64;
        assert_eq!(sampler_growth, 309_329_920);
        let need = workspace_bytes(192, 32, BLOCK) + sampler_growth + (4 << 20);
        assert_eq!(need, 352_562_048);
        // Plus 16 MiB for the rounding of the small DFly2 allocations.
        assert!(w1::DFLY_WORKSPACE_RESERVE >= (need.div_ceil(1 << 20) << 20) + (16 << 20));
        // A smaller K takes less of every part: the reserve, sized at K = 5, covers each.
        for k in 1..DFLY_DRAFTS {
            let block = block_rows(k).unwrap();
            let outputs = 32 * block;
            let growth = ((outputs - 32) * 4 * crate::hy4f_contract::VOCAB * 4) as u64;
            assert!(workspace_bytes(outputs, 32, block) + growth < workspace_bytes(192, 32, BLOCK) + sampler_growth, "K = {k}");
        }
        let layout = stage_layout(192, 192);
        assert_eq!(layout, [0, 768, 768 + 3072, 768 + 3072 + 6144, 768 + 3072 + 6144 + 768]);
    }
}
