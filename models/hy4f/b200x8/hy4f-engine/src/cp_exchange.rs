//! The per-layer KV exchange of a pooled step (context-parallel prefill, [`crate::cp_plan`]): which
//! rank sends which rows of which prompt to which rank, and where each lands. Pure: no device work.
//!
//! In every layer, after the rows' KV is written and before attention reads it:
//!
//! - prefix: a prompt's owner sends the prompt's earlier tokens (`0..prefix`, from its own cache
//!   slots) to every other rank computing rows of it, which receives them into its scratch region;
//! - segment: a rank computing rows of another rank's prompt sends its slice's rows to every such
//!   rank later in the prompt's position order (into their scratch regions) and to the owner (into
//!   the owner's own cache slots, through a staging buffer).
//!
//! The owner's slice is last in position order ([`crate::cp_plan::Pooled`]), so no rank needs it.
//! Every rank derives the same transfer list in the same order; both ends of a pair post their
//! operations in that order, which is how NCCL pairs several transfers between the same two ranks.
use crate::cp_plan::{Pooled, PromptDesc, CP_RANKS};

/// What a transfer carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The prompt's tokens before the step, from its owner.
    Prefix,
    /// A non-owner rank's slice of the step.
    Segment,
}

/// Rows `start..start + rows` of prompt `prompt` (an index into the step's prompt descriptors), sent
/// from `src` to `dst` in every layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transfer {
    pub src: usize,
    pub dst: usize,
    pub kind: Kind,
    pub prompt: usize,
    pub start: u32,
    pub rows: u32,
}

impl Transfer {
    /// Whether the receiver is the prompt's owner (rows go to its own cache slots), else a rank
    /// computing rows of it (rows go to its scratch region).
    pub fn to_owner(&self, prompts: &[PromptDesc]) -> bool {
        usize::from(prompts[self.prompt].owner) == self.dst
    }
}

/// The step's transfers, the same on every rank: the prompts in the order of their first slice in
/// `pooled.slices`; for each, the prefix to each non-owner rank computing rows of it (in position
/// order), then each such rank's segment to the later ones and to the owner. Nothing for a prompt
/// only its owner computes.
pub fn transfers(pooled: &Pooled, prompts: &[PromptDesc]) -> Vec<Transfer> {
    let mut order: Vec<usize> = Vec::new();
    for s in &pooled.slices {
        if !order.contains(&s.prompt) {
            order.push(s.prompt);
        }
    }
    let mut out = Vec::new();
    for prompt in order {
        let owner = usize::from(prompts[prompt].owner);
        let helpers: Vec<_> = pooled.of_prompt(prompt).into_iter().filter(|s| s.rank != owner).collect();
        let prefix = prompts[prompt].prefix;
        if prefix > 0 {
            for h in &helpers {
                out.push(Transfer { src: owner, dst: h.rank, kind: Kind::Prefix, prompt, start: 0, rows: prefix });
            }
        }
        for (k, h) in helpers.iter().enumerate() {
            for later in &helpers[k + 1..] {
                out.push(Transfer { src: h.rank, dst: later.rank, kind: Kind::Segment, prompt, start: h.start, rows: h.rows });
            }
            out.push(Transfer { src: h.rank, dst: owner, kind: Kind::Segment, prompt, start: h.start, rows: h.rows });
        }
    }
    out
}

/// One rank's buffer needs for the exchange, in tokens (the same in every layer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankBuffers {
    /// Rows the owner packs from its scattered cache slots before sending a prefix: one pack per
    /// prompt, whatever the number of receivers.
    pub pack: u32,
    /// Rows the owner receives into staging before storing them into its cache slots.
    pub stage: u32,
    /// Indexer pages packed (the pages each packed prefix spans).
    pub pack_pages: u32,
    /// Indexer pages received into staging (every received transfer's pages).
    pub stage_pages: u32,
}

/// Each rank's buffer needs for `transfers` (what [`rank_plan`] lays out).
pub fn buffers(transfers: &[Transfer], prompts: &[PromptDesc]) -> [RankBuffers; CP_RANKS] {
    let mut out = [RankBuffers::default(); CP_RANKS];
    let mut packed: Vec<usize> = Vec::new();
    for t in transfers {
        let (p0, p1) = page_span(t);
        if t.kind == Kind::Prefix && !packed.contains(&t.prompt) {
            packed.push(t.prompt);
            out[t.src].pack += t.rows;
            out[t.src].pack_pages += p1 - p0;
        }
        if t.to_owner(prompts) {
            out[t.dst].stage += t.rows;
        }
        out[t.dst].stage_pages += p1 - p0;
    }
    out
}

/// The exchange buffers each rank holds while the switch is on, in rows and indexer pages: the
/// owner's prefix pack and its staging for received rows. A step needing more on any rank does not
/// pool ([`crate::cp_plan::plan`]). The staging rows cover seven ranks' full budgets at the release
/// chunk (7 x 2,240); the pack rows a prompt's largest prefix.
pub const PACK_ROWS: u32 = 16_384;
pub const PACK_PAGES: u32 = 320;
pub const STAGE_ROWS: u32 = 16_384;
pub const STAGE_PAGES: u32 = 384;

/// Whether every rank's needs fit its exchange buffers.
pub fn fits(needs: &[RankBuffers]) -> bool {
    needs.iter().all(|b| b.pack <= PACK_ROWS && b.pack_pages <= PACK_PAGES && b.stage <= STAGE_ROWS && b.stage_pages <= STAGE_PAGES)
}

/// Device bytes of one rank's exchange buffers, each part starting on 256 bytes: main pack and
/// staging rows, indexer pack and staging pages, and the int64 slot lists of the gather and the
/// store.
pub fn buffer_bytes() -> u64 {
    buffer_parts().iter().map(|&(_, n)| n).sum()
}

/// (offset, bytes) of the parts [`buffer_bytes`] counts, in that order.
pub fn buffer_parts() -> [(u64, u64); 6] {
    let sizes = [
        u64::from(PACK_ROWS) * ROW_BYTES,
        u64::from(STAGE_ROWS) * ROW_BYTES,
        u64::from(PACK_PAGES) * PAGE_BYTES,
        u64::from(STAGE_PAGES) * PAGE_BYTES,
        u64::from(PACK_ROWS) * 8,
        u64::from(STAGE_ROWS) * 8,
    ];
    let mut out = [(0, 0); 6];
    let mut at = 0;
    for (k, n) in sizes.into_iter().enumerate() {
        let n = n.next_multiple_of(256);
        out[k] = (at, n);
        at += n;
    }
    out
}

/// Whether the transfers deliver what every rank needs: each non-owner rank computing a slice holds
/// every earlier position of its prompt (from the prefix and the earlier slices), and the owner holds
/// every row computed off it; no position arrives twice.
pub fn covers(pooled: &Pooled, prompts: &[PromptDesc], transfers: &[Transfer]) -> bool {
    for (i, p) in prompts.iter().enumerate() {
        let owner = usize::from(p.owner);
        let slices = pooled.of_prompt(i);
        let mut need: Vec<(usize, u32, u32)> = Vec::new();
        for s in slices.iter().filter(|s| s.rank != owner) {
            need.push((s.rank, 0, s.start));
            need.push((owner, s.start, s.start + s.rows));
        }
        for &(rank, from, to) in &need {
            let mut got: Vec<(u32, u32)> = transfers
                .iter()
                .filter(|t| t.prompt == i && t.dst == rank && t.start < to && t.start + t.rows > from)
                .map(|t| (t.start, t.start + t.rows))
                .collect();
            got.sort_unstable();
            let mut pos = from;
            for (a, b) in got {
                if a != pos {
                    return false;
                }
                pos = b;
            }
            if pos < to {
                return false;
            }
        }
    }
    true
}

/// Bytes of one token's main cache row (FP8: 512 latent and 64 RoPE bytes).
pub const ROW_BYTES: u64 = 576;
/// Tokens of one Compressed IndexPool page (32 groups x 4 tokens = 128 tokens) and its bytes
/// (32 FP8 keys of 128 bytes, then their 32 f32 scales = 4,224 bytes).
pub const PAGE_TOKENS: u32 = 128;
pub const COMPRESS_RATIO: u32 = 4;
pub const PAGE_BYTES: u64 = 4224;
const KEY_BYTES: u64 = 128;
const SCALE_BYTES: u64 = 4;
const SCALES_AT: u64 = 4096;

/// Where one rank holds each step prompt's KV.
#[derive(Clone, Copy, Debug)]
pub struct Layout<'a> {
    pub rank: usize,
    /// Slots of the arena: the scratch region starts here.
    pub pool_tokens: u32,
    /// By prompt: the rank's own prompts' blocks of 128 tokens (`None` for other ranks' prompts).
    pub blocks: &'a [Option<&'a [u32]>],
    /// By prompt: the region of a prompt this rank computes rows of for another rank
    /// ([`crate::cp_plan::Pooled::regions`]).
    pub regions: &'a [Option<u32>],
}

impl Layout<'_> {
    /// The main cache slot of `prompt`'s position `position`.
    pub fn slot(&self, prompt: usize, position: u32) -> u32 {
        match (self.blocks[prompt], self.regions[prompt]) {
            (Some(blocks), _) => blocks[(position / 128) as usize] * 128 + position % 128,
            (None, Some(region)) => self.pool_tokens + region + position,
            (None, None) => unreachable!("a prompt this rank neither owns nor computes"),
        }
    }
    /// The indexer page of `prompt`'s logical page `page` (1 page per 128-token arena block).
    pub fn page(&self, prompt: usize, page: u32) -> u32 {
        match (self.blocks[prompt], self.regions[prompt]) {
            (Some(blocks), _) => blocks[page as usize],
            (None, Some(region)) => (self.pool_tokens + region) / PAGE_TOKENS + page,
            (None, None) => unreachable!("a prompt this rank neither owns nor computes"),
        }
    }
    /// Whether the prompt's pages are consecutive on this rank (a scratch region's are).
    fn contiguous(&self, prompt: usize) -> bool {
        self.blocks[prompt].is_none()
    }
}

/// A buffer of the exchange on one rank, per cache: the cache itself, the pack buffer an owner's
/// prefix is gathered into, and the staging buffer received rows land in before they are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Buf {
    Cache,
    Pack,
    Stage,
}

/// One send or receive of a layer: `bytes` at `offset` of `buf`, to or from `peer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Msg {
    pub peer: usize,
    pub buf: Buf,
    pub offset: u64,
    pub bytes: u64,
}

/// One byte copy on a rank's device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub src: Buf,
    pub src_offset: u64,
    pub dst: Buf,
    pub dst_offset: u64,
    pub bytes: u64,
}

/// One rank's part of every layer's exchange. In a layer: gather the main rows (`gather`, pack row
/// `i` from cache slot `gather[i]`) and pack the indexer pages (`k_pack`); then one group of the
/// sends and receives (main, then indexer; each in transfer order, which pairs them with the
/// peer's); then store the staged main rows (`store`, stage row `i` to cache slot `store[i]`) and
/// unpack the staged indexer pages (`k_unpack`). The indexer part only in full layers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RankPlan {
    pub gather: Vec<u32>,
    pub store: Vec<u32>,
    pub sends: Vec<Msg>,
    pub recvs: Vec<Msg>,
    pub k_pack: Vec<Piece>,
    pub k_sends: Vec<Msg>,
    pub k_recvs: Vec<Msg>,
    pub k_unpack: Vec<Piece>,
    /// Bytes of the indexer pack and staging buffers.
    pub k_pack_bytes: u64,
    pub k_stage_bytes: u64,
}

impl RankPlan {
    /// Whether this rank takes part in the exchange at all.
    pub fn is_empty(&self) -> bool {
        self.sends.is_empty() && self.recvs.is_empty()
    }
}

/// Appends a copy, merged into the last one when both sides continue it.
fn push_piece(pieces: &mut Vec<Piece>, p: Piece) {
    if let Some(last) = pieces.last_mut() {
        if last.src == p.src
            && last.dst == p.dst
            && last.src_offset + last.bytes == p.src_offset
            && last.dst_offset + last.bytes == p.dst_offset
        {
            last.bytes += p.bytes;
            return;
        }
    }
    pieces.push(p);
}

/// The pages a transfer of positions `start..start + rows` spans.
fn page_span(t: &Transfer) -> (u32, u32) {
    (t.start / PAGE_TOKENS, (t.start + t.rows).div_ceil(PAGE_TOKENS))
}

/// `rank`'s part of the layers' exchange of `transfers` (see [`RankPlan`]). Main rows go whole:
/// a non-owner sends its slice straight from its scratch region and receives straight into it;
/// an owner gathers its prefix into the pack buffer and receives segments into staging. Indexer
/// pages go as the whole pages a transfer spans (from the scratch region, or the owner's packed
/// pages), land in staging, and only the keys of the token groups that lie whole in the transfer are
/// copied out: a page at a slice boundary also holds groups of the slice before or after, which
/// another transfer brings, and a group the boundary splits has no finished key on the sender, while
/// the receiver may have stored its own (the planner splits none, [`crate::cp_plan::CP_GROUP`]).
pub fn rank_plan(transfers: &[Transfer], layout: &Layout<'_>) -> RankPlan {
    let rank = layout.rank;
    let mut plan = RankPlan::default();
    // Each owned prompt's prefix is packed once: (prompt, main pack row, indexer pack byte).
    let mut packed: Vec<(usize, u64, u64)> = Vec::new();
    let mut stage_rows = 0u64;
    for t in transfers {
        let (p0, p1) = page_span(t);
        let pages = u64::from(p1 - p0);
        if t.src == rank {
            let (main, k) = match t.kind {
                Kind::Prefix => {
                    let at = match packed.iter().find(|x| x.0 == t.prompt) {
                        Some(&(_, row, byte)) => (row, byte),
                        None => {
                            let row = plan.gather.len() as u64;
                            let byte = plan.k_pack_bytes;
                            plan.gather.extend((t.start..t.start + t.rows).map(|p| layout.slot(t.prompt, p)));
                            for page in p0..p1 {
                                push_piece(
                                    &mut plan.k_pack,
                                    Piece {
                                        src: Buf::Cache,
                                        src_offset: u64::from(layout.page(t.prompt, page)) * PAGE_BYTES,
                                        dst: Buf::Pack,
                                        dst_offset: byte + u64::from(page - p0) * PAGE_BYTES,
                                        bytes: PAGE_BYTES,
                                    },
                                );
                            }
                            plan.k_pack_bytes += pages * PAGE_BYTES;
                            packed.push((t.prompt, row, byte));
                            (row, byte)
                        }
                    };
                    (
                        Msg { peer: t.dst, buf: Buf::Pack, offset: at.0 * ROW_BYTES, bytes: u64::from(t.rows) * ROW_BYTES },
                        Msg { peer: t.dst, buf: Buf::Pack, offset: at.1, bytes: pages * PAGE_BYTES },
                    )
                }
                Kind::Segment => {
                    debug_assert!(layout.contiguous(t.prompt), "only a non-owner sends a segment");
                    (
                        Msg {
                            peer: t.dst,
                            buf: Buf::Cache,
                            offset: u64::from(layout.slot(t.prompt, t.start)) * ROW_BYTES,
                            bytes: u64::from(t.rows) * ROW_BYTES,
                        },
                        Msg {
                            peer: t.dst,
                            buf: Buf::Cache,
                            offset: u64::from(layout.page(t.prompt, p0)) * PAGE_BYTES,
                            bytes: pages * PAGE_BYTES,
                        },
                    )
                }
            };
            plan.sends.push(main);
            plan.k_sends.push(k);
        }
        if t.dst == rank {
            let main = if layout.contiguous(t.prompt) {
                Msg {
                    peer: t.src,
                    buf: Buf::Cache,
                    offset: u64::from(layout.slot(t.prompt, t.start)) * ROW_BYTES,
                    bytes: u64::from(t.rows) * ROW_BYTES,
                }
            } else {
                let at = stage_rows;
                stage_rows += u64::from(t.rows);
                plan.store.extend((t.start..t.start + t.rows).map(|p| layout.slot(t.prompt, p)));
                Msg { peer: t.src, buf: Buf::Stage, offset: at * ROW_BYTES, bytes: u64::from(t.rows) * ROW_BYTES }
            };
            plan.recvs.push(main);
            let at = plan.k_stage_bytes;
            plan.k_stage_bytes += pages * PAGE_BYTES;
            plan.k_recvs.push(Msg { peer: t.src, buf: Buf::Stage, offset: at, bytes: pages * PAGE_BYTES });
            let end = t.start + t.rows;
            for page in p0..p1 {
                let (lo, hi) = (t.start.max(page * PAGE_TOKENS), end.min((page + 1) * PAGE_TOKENS));
                let src = at + u64::from(page - p0) * PAGE_BYTES;
                let dst = u64::from(layout.page(t.prompt, page)) * PAGE_BYTES;
                if hi - lo == PAGE_TOKENS {
                    push_piece(
                        &mut plan.k_unpack,
                        Piece { src: Buf::Stage, src_offset: src, dst: Buf::Cache, dst_offset: dst, bytes: PAGE_BYTES },
                    );
                    continue;
                }
                let first = u64::from((lo - page * PAGE_TOKENS).div_ceil(COMPRESS_RATIO));
                let last = u64::from((hi - page * PAGE_TOKENS) / COMPRESS_RATIO);
                let n = last.saturating_sub(first);
                if n == 0 {
                    continue;
                }
                plan.k_unpack.push(Piece {
                    src: Buf::Stage,
                    src_offset: src + first * KEY_BYTES,
                    dst: Buf::Cache,
                    dst_offset: dst + first * KEY_BYTES,
                    bytes: n * KEY_BYTES,
                });
                plan.k_unpack.push(Piece {
                    src: Buf::Stage,
                    src_offset: src + SCALES_AT + first * SCALE_BYTES,
                    dst: Buf::Cache,
                    dst_offset: dst + SCALES_AT + first * SCALE_BYTES,
                    bytes: n * SCALE_BYTES,
                });
            }
        }
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cp_plan::{plan, pooled, Input, RankDesc, StepModel};

    fn prompt(owner: u8, slot: u16, order: u64, prefix: u32, total: u32) -> PromptDesc {
        PromptDesc { owner, slot, order, prefix, total, poolable: true }
    }

    fn input<'a>(ranks: &'a [RankDesc], prompts: &'a [PromptDesc]) -> Input<'a> {
        Input { chunk_rows: 2240, machine_rows: 17_920, idle_decode_rows: 192, drafts: true, ranks, prompts }
    }

    #[test]
    fn one_prompt_over_all_ranks_sends_each_segment_forward_and_home() {
        let ranks = [RankDesc::default(); CP_RANKS];
        let prompts = [prompt(3, 7, 1, 0, 8192)];
        let p = pooled(&input(&ranks, &prompts));
        let t = transfers(&p, &prompts);
        // Seven non-owner slices in rank order: each goes to every later one and to the owner.
        assert_eq!(t.len(), 7 + 6 + 5 + 4 + 3 + 2 + 1);
        assert!(t.iter().all(|t| t.kind == Kind::Segment && t.rows == 1024));
        assert_eq!(t.iter().filter(|t| t.dst == 3).count(), 7);
        assert_eq!(t.iter().filter(|t| t.src == 3).count(), 0, "the owner's slice goes nowhere");
        assert_eq!(t[..7].iter().map(|t| t.dst).collect::<Vec<_>>(), vec![1, 2, 4, 5, 6, 7, 3]);
        assert!(covers(&p, &prompts, &t));
        let b = buffers(&t, &prompts);
        assert_eq!((b[3].stage, b[3].pack, b[3].stage_pages), (7 * 1024, 0, 7 * 8));
        // The others receive into their scratch regions: no main staging, but the indexer pages
        // of the earlier slices (8 each, 128 tokens per compressed page) go through staging.
        assert!(b.iter().enumerate().all(|(r, b)| r == 3 || (b.pack, b.stage, b.pack_pages) == (0, 0, 0)));
        assert_eq!(b.iter().map(|b| b.stage_pages).sum::<u32>(), 28 * 8);
    }

    #[test]
    fn a_prefix_goes_from_the_owner_to_every_other_member_once_packed() {
        let ranks = [RankDesc::default(); CP_RANKS];
        let prompts = [prompt(5, 2, 1, 1000, 9192)];
        let p = pooled(&input(&ranks, &prompts));
        let t = transfers(&p, &prompts);
        let prefix: Vec<_> = t.iter().filter(|t| t.kind == Kind::Prefix).collect();
        assert_eq!(prefix.len(), 7);
        assert!(prefix.iter().all(|t| t.src == 5 && t.dst != 5 && (t.start, t.rows) == (0, 1000)));
        // The prefixes come first, then the segments.
        assert!(t[..7].iter().all(|t| t.kind == Kind::Prefix));
        assert!(covers(&p, &prompts, &t));
        assert_eq!(buffers(&t, &prompts)[5].pack, 1000);
    }

    #[test]
    fn a_prompt_its_owner_computes_alone_moves_nothing_and_a_gap_is_caught() {
        let ranks = [RankDesc::default(); CP_RANKS];
        // Two short prompts: each its owner's alone.
        let prompts = [prompt(1, 0, 1, 0, 100), prompt(2, 0, 2, 50, 150)];
        let p = pooled(&input(&ranks, &prompts));
        assert!(transfers(&p, &prompts).is_empty());
        // A long one: dropping any transfer leaves a gap.
        let prompts = [prompt(0, 0, 1, 256, 6400)];
        let p = pooled(&input(&ranks, &prompts));
        let t = transfers(&p, &prompts);
        assert!(covers(&p, &prompts, &t));
        for k in 0..t.len() {
            let mut fewer = t.clone();
            fewer.remove(k);
            assert!(!covers(&p, &prompts, &fewer), "dropping transfer {k} went unnoticed");
        }
    }

    #[test]
    fn many_prompts_on_a_busy_machine_are_covered() {
        // Owners 0..7 with decodes; prompts of mixed prefixes, as a C256 step holds them.
        let ranks: Vec<RankDesc> = (0..CP_RANKS).map(|r| RankDesc { decode_rows: 64 * r as u32, decodes: 8 * r as u32 }).collect();
        let prompts: Vec<PromptDesc> = (0..24)
            .map(|k| prompt((k % 3) as u8, k as u16, k as u64, [0, 2240, 4480][k % 3], 8192))
            .collect();
        let p = pooled(&input(&ranks, &prompts));
        let t = transfers(&p, &prompts);
        assert!(!t.is_empty() && covers(&p, &prompts, &t));
        // Each prompt's prefix is packed once on its owner.
        let b = buffers(&t, &prompts);
        let packed: u32 = (0..prompts.len())
            .filter(|&i| t.iter().any(|t| t.prompt == i && t.kind == Kind::Prefix))
            .map(|i| prompts[i].prefix)
            .sum();
        assert_eq!(b.iter().map(|b| b.pack).sum::<u32>(), packed);
    }

    /// Eight ranks' memory, byte for byte: every rank starts with what it holds before the layer's
    /// exchange (an owner its prefix and its own slice in its pages, a non-owner its slice in its
    /// scratch region, filler everywhere else); after the gathers, the paired messages and the
    /// stores, every rank must hold exactly what it needs and nothing else may have changed. A rank
    /// holds an indexer key only for a group of tokens it computed or received whole. Returns the
    /// groups of the prompts' tokens so far that their owners end without a key for.
    fn simulate(prompts: &[PromptDesc], p: &Pooled) -> usize {
        const POOL: u32 = 16_384;
        let t = transfers(p, prompts);
        let regions = p.regions(prompts);
        let scratch: [u32; CP_RANKS] = p.scratch(prompts);
        let slots = (POOL + scratch.iter().max().copied().unwrap_or(0)) as usize;
        let pages = slots / PAGE_TOKENS as usize;
        // Owners' blocks: each owned prompt gets blocks counting down from the pool's end.
        let mut blocks: Vec<Vec<u32>> = Vec::new();
        let mut next = [POOL / 128; CP_RANKS];
        for q in prompts {
            let n = q.total.div_ceil(128);
            let o = usize::from(q.owner);
            blocks.push((0..n).map(|k| next[o] - 1 - 2 * k).collect());
            next[o] -= 2 * n;
        }
        let value = |prompt: usize, pos: u32, k: u64| -> u8 { ((prompt as u64 * 7919 + u64::from(pos) * 31 + k * 13) % 251) as u8 + 1 };
        let layouts: Vec<(Vec<Option<&[u32]>>, Vec<Option<u32>>)> = (0..CP_RANKS)
            .map(|r| {
                let b = prompts.iter().enumerate().map(|(i, q)| (usize::from(q.owner) == r).then(|| blocks[i].as_slice())).collect();
                let g = (0..prompts.len())
                    .map(|i| p.slices.iter().zip(&regions).find(|(s, _)| s.prompt == i && s.rank == r).and_then(|(_, g)| *g))
                    .collect();
                (b, g)
            })
            .collect();
        let layout = |r: usize| Layout { rank: r, pool_tokens: POOL, blocks: &layouts[r].0, regions: &layouts[r].1 };
        // Where a rank holds the key of `prompt`'s group `group`: its key bytes and its scale.
        let key_at = |l: &Layout<'_>, prompt: usize, group: u32| -> (usize, usize) {
            let groups = PAGE_TOKENS / COMPRESS_RATIO;
            let page = l.page(prompt, group / groups) as usize * PAGE_BYTES as usize;
            let within = (group % groups) as usize;
            (page + within * KEY_BYTES as usize, page + SCALES_AT as usize + within * SCALE_BYTES as usize)
        };
        // Write positions `from..to` of `prompt` into a rank's caches at its own place, and the keys of
        // the groups that lie whole in them.
        let put = |main: &mut [u8], keys: &mut [u8], l: &Layout<'_>, prompt: usize, from: u32, to: u32| {
            for pos in from..to {
                let at = l.slot(prompt, pos) as usize * ROW_BYTES as usize;
                for k in 0..ROW_BYTES as usize {
                    main[at + k] = value(prompt, pos, k as u64);
                }
            }
            for group in from.div_ceil(COMPRESS_RATIO)..to / COMPRESS_RATIO {
                let (key, scale) = key_at(l, prompt, group);
                for k in 0..KEY_BYTES as usize {
                    keys[key + k] = value(prompt, group, 1000 + k as u64);
                }
                for k in 0..SCALE_BYTES as usize {
                    keys[scale + k] = value(prompt, group, 2000 + k as u64);
                }
            }
        };
        let mut main: Vec<Vec<u8>> = vec![vec![0xEE; slots * ROW_BYTES as usize]; CP_RANKS];
        let mut keys: Vec<Vec<u8>> = vec![vec![0xEE; pages * PAGE_BYTES as usize]; CP_RANKS];
        let mut want_main = main.clone();
        let mut want_keys = keys.clone();
        for (i, q) in prompts.iter().enumerate() {
            let o = usize::from(q.owner);
            let l = layout(o);
            put(&mut main[o], &mut keys[o], &l, i, 0, q.prefix);
            put(&mut want_main[o], &mut want_keys[o], &l, i, 0, q.prefix);
            let slices = p.of_prompt(i);
            for (n, s) in slices.iter().enumerate() {
                let (l, end) = (layout(s.rank), s.start + s.rows);
                put(&mut main[s.rank], &mut keys[s.rank], &l, i, s.start, end);
                put(&mut want_main[s.rank], &mut want_keys[s.rank], &l, i, s.start, end);
                if s.rank != o {
                    // The owner ends with every computed row, a non-owner with every earlier position.
                    put(&mut want_main[o], &mut want_keys[o], &layout(o), i, s.start, end);
                    put(&mut want_main[s.rank], &mut want_keys[s.rank], &l, i, 0, q.prefix);
                    for e in &slices[..n] {
                        put(&mut want_main[s.rank], &mut want_keys[s.rank], &l, i, e.start, e.start + e.rows);
                    }
                }
            }
        }
        let plans: Vec<RankPlan> = (0..CP_RANKS).map(|r| rank_plan(&t, &layout(r))).collect();
        // The accounting the planner checks is what the plans lay out.
        let needs = buffers(&t, prompts);
        for (pl, b) in plans.iter().zip(&needs) {
            assert_eq!(
                (pl.gather.len() as u64, pl.store.len() as u64, pl.k_pack_bytes, pl.k_stage_bytes),
                (u64::from(b.pack), u64::from(b.stage), u64::from(b.pack_pages) * PAGE_BYTES, u64::from(b.stage_pages) * PAGE_BYTES)
            );
        }
        assert!(fits(&needs));
        // Gathers and packs, from the caches before any message.
        let mut pack: Vec<Vec<u8>> = plans.iter().enumerate().map(|(r, pl)| {
            pl.gather.iter().flat_map(|&slot| main[r][slot as usize * 576..slot as usize * 576 + 576].to_vec()).collect()
        }).collect();
        let mut kpack: Vec<Vec<u8>> = plans.iter().map(|pl| vec![0u8; pl.k_pack_bytes as usize]).collect();
        for (r, pl) in plans.iter().enumerate() {
            for c in &pl.k_pack {
                assert_eq!((c.src, c.dst), (Buf::Cache, Buf::Pack));
                kpack[r][c.dst_offset as usize..(c.dst_offset + c.bytes) as usize]
                    .copy_from_slice(&keys[r][c.src_offset as usize..(c.src_offset + c.bytes) as usize]);
            }
        }
        // Messages: per ordered pair, the k-th send meets the k-th receive.
        let mut stage: Vec<Vec<u8>> = plans.iter().map(|pl| vec![0u8; pl.store.len() * 576]).collect();
        let mut kstage: Vec<Vec<u8>> = plans.iter().map(|pl| vec![0u8; pl.k_stage_bytes as usize]).collect();
        for (src, dst) in (0..CP_RANKS).flat_map(|a| (0..CP_RANKS).map(move |b| (a, b))) {
            let sends: Vec<_> = plans[src].sends.iter().filter(|m| m.peer == dst).copied().collect();
            let recvs: Vec<_> = plans[dst].recvs.iter().filter(|m| m.peer == src).copied().collect();
            assert_eq!(sends.len(), recvs.len());
            for (a, b) in sends.iter().zip(&recvs) {
                assert_eq!(a.bytes, b.bytes);
                let bytes = match a.buf { Buf::Cache => main[src][a.offset as usize..(a.offset + a.bytes) as usize].to_vec(), Buf::Pack => pack[src][a.offset as usize..(a.offset + a.bytes) as usize].to_vec(), Buf::Stage => unreachable!() };
                match b.buf { Buf::Cache => main[dst][b.offset as usize..(b.offset + b.bytes) as usize].copy_from_slice(&bytes), Buf::Stage => stage[dst][b.offset as usize..(b.offset + b.bytes) as usize].copy_from_slice(&bytes), Buf::Pack => unreachable!() }
            }
            let sends: Vec<_> = plans[src].k_sends.iter().filter(|m| m.peer == dst).copied().collect();
            let recvs: Vec<_> = plans[dst].k_recvs.iter().filter(|m| m.peer == src).copied().collect();
            assert_eq!(sends.len(), recvs.len());
            for (a, b) in sends.iter().zip(&recvs) {
                assert_eq!((a.bytes, b.buf), (b.bytes, Buf::Stage));
                let bytes = match a.buf { Buf::Cache => keys[src][a.offset as usize..(a.offset + a.bytes) as usize].to_vec(), Buf::Pack => kpack[src][a.offset as usize..(a.offset + a.bytes) as usize].to_vec(), Buf::Stage => unreachable!() };
                kstage[dst][b.offset as usize..(b.offset + b.bytes) as usize].copy_from_slice(&bytes);
            }
        }
        // Stores and unpacks.
        for (r, pl) in plans.iter().enumerate() {
            for (i, &slot) in pl.store.iter().enumerate() {
                main[r][slot as usize * 576..slot as usize * 576 + 576].copy_from_slice(&stage[r][i * 576..i * 576 + 576]);
            }
            for c in &pl.k_unpack {
                assert_eq!((c.src, c.dst), (Buf::Stage, Buf::Cache));
                keys[r][c.dst_offset as usize..(c.dst_offset + c.bytes) as usize]
                    .copy_from_slice(&kstage[r][c.src_offset as usize..(c.src_offset + c.bytes) as usize]);
            }
            pack[r].clear();
        }
        for r in 0..CP_RANKS {
            assert!(main[r] == want_main[r], "rank {r}: main cache differs");
            assert!(keys[r] == want_keys[r], "rank {r}: indexer cache differs");
        }
        let without_key = |(i, q): (usize, &PromptDesc)| {
            let o = usize::from(q.owner);
            let end = p.of_prompt(i).last().map_or(q.prefix, |s| s.start + s.rows);
            let l = layout(o);
            (0..end / COMPRESS_RATIO).filter(|&g| keys[o][key_at(&l, i, g).0..][..KEY_BYTES as usize].iter().all(|&b| b == 0xEE)).count()
        };
        prompts.iter().enumerate().map(without_key).sum()
    }

    #[test]
    fn the_exchange_buffers_fit_the_pool_tokens_they_take() {
        let parts = buffer_parts();
        assert!(parts.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0 && w[1].0 % 256 == 0));
        let bytes = buffer_bytes();
        assert_eq!(bytes, parts[5].0 + parts[5].1);
        // With the status word and the allocator's rounding of the one allocation (2 MiB).
        let room = crate::cp_plan::CP_EXCHANGE_TOKENS as u64 * crate::serve_launch::KV_BYTES_PER_TOKEN;
        assert!(bytes.next_multiple_of(2 << 20) + (2 << 20) <= room, "{bytes} B against {room} B");
        // The staging rows hold seven ranks' release budgets.
        assert!(STAGE_ROWS as usize >= 7 * 2240);
    }

    #[test]
    fn eight_ranks_hold_exactly_what_they_need_after_the_exchange() {
        let idle = [RankDesc::default(); CP_RANKS];
        // One prompt over all ranks, with an unaligned prefix (every slice boundary is mid-page).
        let one = [prompt(3, 0, 1, 100, 6000)];
        assert_eq!(simulate(&one, &pooled(&input(&idle, &one))), 0);
        // Several owners and prefixes, decodes on some ranks, a prompt that does not complete. The last
        // prompt's prefix ends inside a group of an indexer key.
        let busy: Vec<RankDesc> = (0..CP_RANKS).map(|r| RankDesc { decode_rows: 32 * (r as u32 % 3), decodes: r as u32 % 3 }).collect();
        let several = [prompt(0, 0, 1, 0, 3000), prompt(5, 1, 2, 1000, 7000), prompt(2, 2, 3, 2240, 4500), prompt(7, 3, 4, 37, 900)];
        assert!(simulate(&several, &pooled(&input(&busy, &several))) > 0);
        // A long queue: some prompts left for the next step.
        let many: Vec<PromptDesc> = (0..12).map(|k| prompt((k % 4) as u8, k as u16, k as u64, (k as u32 * 77) % 300, 2600)).collect();
        simulate(&many, &pooled(&input(&idle, &many)));
    }

    /// The step's plan (not the raw take list) leaves every owner with every key of its prompts so far,
    /// whatever the prompts' lengths: also when a prompt's last rows move home to its owner.
    #[test]
    fn a_planned_step_leaves_no_group_without_its_key() {
        let idle = [RankDesc::default(); CP_RANKS];
        let model = StepModel::default();
        for odd in 0..COMPRESS_RATIO {
            // Rank 0 takes all of rank 5's short prompt; its last rows move home.
            let tail = [prompt(5, 1, 1, 0, 300 + odd), prompt(2, 0, 2, 0, 6000 + odd)];
            let p = plan(&input(&idle, &tail), &model).pooled.expect("two prompts on a quiet machine pool");
            assert_eq!((p.moved, p.of_prompt(0).len()), (1, 2));
            assert_eq!(simulate(&tail, &p), 0, "lengths {} and {}", tail[0].total, tail[1].total);
            // An owner that computes rows itself, after another rank's odd remainder.
            let one = [prompt(3, 0, 1, 2208, 6000 + odd)];
            let p = plan(&input(&idle, &one), &model).pooled.expect("one prompt on a quiet machine pools");
            assert_eq!(simulate(&one, &p), 0, "length {}", one[0].total);
        }
    }
}
