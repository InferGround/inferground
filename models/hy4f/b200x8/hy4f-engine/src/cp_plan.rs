//! Pooled prompt planning (context-parallel prefill): in an extend step any rank may compute rows of
//! any rank's prompt, so the step's prompt rows spread over all ranks instead of waiting on the ranks
//! that hold prompts. Off by default; this module is the pure plan only.
//!
//! Every rank calls [`plan`] with the same descriptors (published at the step exchange) and gets the
//! same plan. The plan follows the replay that sized the mechanism:
//!
//! - the prompts that may pool ([`PromptDesc::poolable`]: text only, at most [`CP_MAX_PROMPT`]
//!   tokens) queue in admission order;
//! - a prompt with at most [`CP_TAIL_ROWS`] rows left (a tail an earlier step deferred, or a short
//!   prompt) is its owner's alone: the owner takes it first, within its budget;
//! - then the ranks in turn, rank 0 first, take rows from the front of the queue, each up to its
//!   budget less its decode rows and at most an eighth of the queued rows;
//! - a take that does not finish its prompt is a whole number of [`CP_ALIGN`] rows;
//! - a rank holds at most [`CP_MAX_SEQUENCES`] sequences, its decodes and its slices (more than
//!   [`MAX_SEQUENCES_PER_STEP`]: the step runs its sparse-attention calls in groups of that many);
//! - a prompt that completes in the step has its last rows on its owner (the first token's sampling
//!   and the draft model's head state and top-k snapshot stay there): when the owner computes none
//!   of it, the last computing rank's last [`CP_TAIL_ROWS`] rows move to the owner; an owner without
//!   room first gives up rows of its takes of prompts that do not complete (its last take first, in
//!   whole blocks; those rows leave the step); still without room, the tail leaves the step, and the
//!   owner takes it first in the next;
//! - each prompt's positions run over its non-owner slices in rank order, the owner's slice last;
//! - no boundary between two ranks' rows falls inside a group of [`CP_GROUP`] positions
//!   ([`keep_groups_whole`]): one compressed indexer key covers a group, and its rank needs all its rows.
//!
//! The step takes the pooled plan when its estimated prefill rate (prompt rows per estimated step
//! time, [`StepModel`]) beats the per-rank plan's, every rank's exchange buffers hold its part of the
//! exchange ([`crate::cp_exchange::fits`]) and every rank's scratch KV region holds what the
//! plan needs ([`Pooled::scratch`]); otherwise every rank plans its own rows exactly as without the
//! switch. Any prompt that may not pool keeps the whole step per rank.
use crate::serve_scheduler::{extend_rows_within, Census, EP_RANKS, MAX_SEQUENCES_PER_STEP};

/// Ranks of a pooled step: every expert-parallel rank.
pub const CP_RANKS: usize = EP_RANKS;
/// Rows of a take that does not finish its prompt are a multiple of this (one KV page block).
pub const CP_ALIGN: usize = 128;
/// Rows a completing prompt's owner computes at least when it computes none of the prompt otherwise.
pub const CP_TAIL_ROWS: usize = 128;
/// The longest prompt that pools: what one rank's scratch KV region holds.
pub const CP_MAX_PROMPT: usize = 16_384;
/// Tokens of one rank's scratch KV region (see [`Pooled::scratch`]).
pub const CP_SCRATCH_TOKENS: usize = 16_384;
/// KV pool tokens whose bytes the exchange buffers take instead (`crate::cp_exchange::buffer_bytes`,
/// at most this many tokens' KV bytes): with the scratch region, what the pool gives up when pooling
/// is on.
pub const CP_EXCHANGE_TOKENS: usize = 1280;
/// Positions one compressed indexer key covers. A key is pooled from the rows of its whole group, and
/// the exchange carries finished keys only (the rows of an unfinished group stay on the rank that
/// computed them), so rows of one group must not be split between ranks.
pub const CP_GROUP: u32 = crate::cp_exchange::COMPRESS_RATIO;
/// Sequences a rank holds at most in a pooled step: its own requests and up to eight foreign slices.
pub const CP_MAX_SEQUENCES: usize = MAX_SEQUENCES_PER_STEP + CP_RANKS;

/// Whether a KV allocation of `cache_tokens` token slots is the arena's `blocks` blocks of 128
/// tokens followed by a scratch region of `scratch` slots (none when pooling is off: the
/// allocation is then exactly the arena's).
pub fn cache_extent_matches(blocks: u32, scratch: u32, cache_tokens: u32) -> bool {
    blocks.checked_mul(128).and_then(|t| t.checked_add(scratch)) == Some(cache_tokens)
}

/// Whether the last `scratch` slots of an allocation of `cache_tokens` can be a scratch region:
/// whole 128-token blocks, at least one block left for the arena.
pub fn scratch_fits(scratch: u32, cache_tokens: u32) -> bool {
    scratch.is_multiple_of(128) && scratch < cache_tokens && cache_tokens.is_multiple_of(128)
}

/// One rank's part of the step that does not depend on the plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankDesc {
    /// Rows of the rank's decoding requests riding the extend step (each one plus its verified drafts).
    pub decode_rows: u32,
    /// Those requests: sequences of the step.
    pub decodes: u32,
}

/// A ready prompt with rows left to prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptDesc {
    /// The rank whose KV cache holds the prompt.
    pub owner: u8,
    /// The prompt's request slot on its owner.
    pub slot: u16,
    /// Machine-wide admission order (smaller first); ties go by owner, then slot.
    pub order: u64,
    /// Tokens prefilled before this step.
    pub prefix: u32,
    pub total: u32,
    /// Text only and at most [`CP_MAX_PROMPT`] tokens.
    pub poolable: bool,
}

impl PromptDesc {
    fn rest(&self) -> u32 {
        self.total.saturating_sub(self.prefix)
    }
}

/// What every rank knows of the step when it plans.
#[derive(Clone, Copy, Debug)]
pub struct Input<'a> {
    /// A rank's row budget (`[scheduler] chunk_rows`).
    pub chunk_rows: usize,
    /// The rows of all ranks together (`RankScheduler::step_rows`).
    pub machine_rows: usize,
    /// The rows a rank without prompts is charged for in the per-rank budget
    /// (`RankScheduler::decode_rows`).
    pub idle_decode_rows: usize,
    /// The step runs the draft pass.
    pub drafts: bool,
    /// One per rank, rank order.
    pub ranks: &'a [RankDesc],
    pub prompts: &'a [PromptDesc],
}

/// Rows of one prompt computed on one rank at positions `start..start + rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slice {
    /// Index into [`Input::prompts`].
    pub prompt: usize,
    pub rank: usize,
    pub start: u32,
    pub rows: u32,
}

/// The pooled plan of a step.
#[derive(Clone, Debug, PartialEq)]
pub struct Pooled {
    /// By rank; on a rank, its takes in queue order, then the tails it received.
    pub slices: Vec<Slice>,
    /// Each rank's rows: decodes and slices.
    pub rows: [u32; CP_RANKS],
    /// Completing prompts whose last rows moved to their owner.
    pub moved: u32,
    /// Completing prompts whose last rows left the step for lack of room on their owner.
    pub deferred: u32,
    /// Rows owners gave up to make room for tails.
    pub shed: u32,
}

impl Pooled {
    pub fn prompt_rows(&self) -> u64 {
        self.slices.iter().map(|s| u64::from(s.rows)).sum()
    }

    /// The slices of one prompt in position order.
    pub fn of_prompt(&self, prompt: usize) -> Vec<Slice> {
        let mut out: Vec<Slice> = self.slices.iter().copied().filter(|s| s.prompt == prompt).collect();
        out.sort_by_key(|s| s.start);
        out
    }

    /// Where each slice's prompt lies in its rank's scratch KV region (by index into
    /// [`Self::slices`]): for a slice of another rank's prompt, the region's slot of the prompt's
    /// position 0 (the region receives the prompt's earlier tokens and the slices before its own, and
    /// holds its own rows, so it spans the slice's end position); `None` for an owner's own slice.
    /// On a rank the prompts follow its slice order, each taking a whole number of [`CP_ALIGN`]
    /// slots, so every prompt starts on a page and its pages are consecutive.
    pub fn regions(&self, prompts: &[PromptDesc]) -> Vec<Option<u32>> {
        let mut next = [0u32; CP_RANKS];
        self.slices
            .iter()
            .map(|s| {
                (usize::from(prompts[s.prompt].owner) != s.rank).then(|| {
                    let base = next[s.rank];
                    next[s.rank] += (s.start + s.rows).next_multiple_of(CP_ALIGN as u32);
                    base
                })
            })
            .collect()
    }

    /// Tokens each rank's scratch KV region needs: its prompts' regions ([`Self::regions`]) end to
    /// end. The step pools only when every rank's need is at most [`CP_SCRATCH_TOKENS`].
    pub fn scratch(&self, prompts: &[PromptDesc]) -> [u32; CP_RANKS] {
        let mut need = [0u32; CP_RANKS];
        for s in &self.slices {
            if usize::from(prompts[s.prompt].owner) != s.rank {
                need[s.rank] += (s.start + s.rows).next_multiple_of(CP_ALIGN as u32);
            }
        }
        need
    }
}

/// The plan [`plan`] chose and the estimates it chose by.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    /// `None`: every rank plans its own rows (`RankScheduler::plan_in`).
    pub pooled: Option<Pooled>,
    pub local_rows: u64,
    pub local_ms: f64,
    pub pooled_rows: u64,
    pub pooled_ms: f64,
    /// The exchange term of `pooled_ms` ([`StepModel::exchange_ms`]).
    pub exchange_ms: f64,
}

/// Wall time of an extend step by its rows, plus the pooled step's exchange and position terms. The
/// terms come from release-form step events and from the pooled exchange measured on the replay's
/// pooled steps (one group of point-to-point transfers per layer: a fixed cost, plus a little per
/// prompt group of the rank in the most groups); only their ratio between the two plans matters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepModel {
    pub fixed_ms: f64,
    pub own_row_ms: f64,
    pub machine_row_ms: f64,
    pub floor_ms: f64,
    pub offset_ms: f64,
    pub draft_ms: f64,
    pub layers: f64,
    pub exchange_fixed_ms: f64,
    pub exchange_group_ms: f64,
    pub position_ms_per_k: f64,
    pub position_ref_k: f64,
}

impl Default for StepModel {
    fn default() -> Self {
        Self {
            fixed_ms: 33.8,
            own_row_ms: 0.0744 - 8.8 / 1000.0,
            machine_row_ms: 0.00467,
            floor_ms: 47.6,
            offset_ms: -4.0,
            draft_ms: 5.0,
            layers: 78.0,
            exchange_fixed_ms: 0.2182,
            exchange_group_ms: 0.00872,
            position_ms_per_k: 0.67,
            position_ref_k: 4.096,
        }
    }
}

impl StepModel {
    fn extend_ms(&self, rows: &[u32], drafts: bool) -> f64 {
        let max = f64::from(rows.iter().copied().max().unwrap_or(0));
        let sum = rows.iter().map(|&r| f64::from(r)).sum::<f64>();
        let t = (self.fixed_ms + self.own_row_ms * max + self.machine_row_ms * sum).max(self.floor_ms) + self.offset_ms;
        t + if drafts { self.draft_ms } else { 0.0 }
    }

    /// The pooled step: the extend time, the exchange (when any prompt's group, its computing ranks
    /// and its owner, has two ranks or more: per layer a fixed cost plus a cost per group of the
    /// rank that is in the most groups) and the position effect (rows deeper in a prompt attend over
    /// more prefix).
    pub fn pooled_ms(&self, input: &Input<'_>, pooled: &Pooled) -> f64 {
        let t = self.extend_ms(&pooled.rows, input.drafts);
        let exchange = self.exchange_ms(input, pooled);
        let mut deepest: Option<f64> = None;
        for rank in 0..CP_RANKS {
            let (mut n, mut weighted) = (0.0f64, 0.0f64);
            for s in pooled.slices.iter().filter(|s| s.rank == rank) {
                let rows = f64::from(s.rows);
                n += rows;
                weighted += rows * (f64::from(s.start) + rows / 2.0);
            }
            if n > 0.0 {
                let mean = weighted / n / 1000.0;
                deepest = Some(deepest.map_or(mean, |d: f64| d.max(mean)));
            }
        }
        let position = deepest.map_or(0.0, |d| self.position_ms_per_k * (d - self.position_ref_k).max(0.0));
        t + (exchange + position)
    }

    /// The pooled step's exchange term of [`Self::pooled_ms`].
    pub fn exchange_ms(&self, input: &Input<'_>, pooled: &Pooled) -> f64 {
        let mut per_rank = [0usize; CP_RANKS];
        let mut any = false;
        let mut groups: Vec<usize> = Vec::new();
        for s in &pooled.slices {
            if !groups.contains(&s.prompt) {
                groups.push(s.prompt);
            }
        }
        for index in groups {
            let prompt = &input.prompts[index];
            let slices = pooled.of_prompt(index);
            let mut members = [false; CP_RANKS];
            members[usize::from(prompt.owner)] = true;
            for s in &slices {
                members[s.rank] = true;
            }
            if members.iter().filter(|&&m| m).count() < 2 {
                continue;
            }
            any = true;
            for (rank, &member) in members.iter().enumerate() {
                if member {
                    per_rank[rank] += 1;
                }
            }
        }
        let most = per_rank.iter().copied().max().unwrap_or(0) as f64;
        if any { self.layers * (self.exchange_fixed_ms + self.exchange_group_ms * most) } else { 0.0 }
    }
}

fn queue(prompts: &[PromptDesc]) -> Vec<usize> {
    let mut q: Vec<usize> = (0..prompts.len()).filter(|&i| prompts[i].rest() > 0).collect();
    q.sort_by_key(|&i| (prompts[i].order, prompts[i].owner, prompts[i].slot));
    q
}

/// Each rank's rows and the step's prompt rows under the per-rank plan, as `RankScheduler::plan_in`
/// counts them with the prefill-first policy: a rank with prompts packs its own prompts in admission
/// order into its budget after its decodes.
pub fn local_rows(input: &Input<'_>) -> ([u32; CP_RANKS], u64) {
    let census = Census {
        ranks: CP_RANKS,
        extend_ranks: (0..CP_RANKS).filter(|&r| input.prompts.iter().any(|p| usize::from(p.owner) == r && p.rest() > 0)).count(),
        partial: false,
    };
    let budget = extend_rows_within(input.chunk_rows, input.idle_decode_rows, census, input.machine_rows);
    let q = queue(input.prompts);
    let mut rows = [0u32; CP_RANKS];
    let mut prompt_rows = 0u64;
    for (rank, desc) in input.ranks.iter().enumerate().take(CP_RANKS) {
        rows[rank] = desc.decode_rows;
        let mut remaining = budget.saturating_sub(desc.decode_rows as usize);
        let seqs = MAX_SEQUENCES_PER_STEP.saturating_sub(desc.decodes as usize);
        for &i in q.iter().filter(|&&i| usize::from(input.prompts[i].owner) == rank).take(seqs) {
            if remaining == 0 {
                break;
            }
            let count = remaining.min(input.prompts[i].rest() as usize);
            rows[rank] += count as u32;
            prompt_rows += count as u64;
            remaining -= count;
        }
    }
    (rows, prompt_rows)
}

/// The pooled plan of the step (see the module documentation).
pub fn pooled(input: &Input<'_>) -> Pooled {
    let prompts = input.prompts;
    let q = queue(prompts);
    let budget = input.chunk_rows.min(input.machine_rows / CP_RANKS);
    let queued: u64 = q.iter().map(|&i| u64::from(prompts[i].rest())).sum();
    let share = queued.div_ceil(CP_RANKS as u64) as usize;
    let short = |i: usize| prompts[i].rest() as usize <= CP_TAIL_ROWS;
    let mut taken = vec![0u32; prompts.len()];
    let mut rows = [0u32; CP_RANKS];
    let mut seqs = [0usize; CP_RANKS];
    // (prompt, rank, rows): by rank; on a rank, its own short prompts, then its takes in queue order.
    let mut takes: Vec<(usize, usize, u32)> = Vec::new();
    for rank in 0..CP_RANKS {
        let desc = input.ranks.get(rank).copied().unwrap_or_default();
        rows[rank] = desc.decode_rows;
        seqs[rank] = desc.decodes as usize;
        let mut left = budget.saturating_sub(desc.decode_rows as usize).min(share);
        let mut room = budget.saturating_sub(desc.decode_rows as usize);
        for &i in q.iter().filter(|&&i| usize::from(prompts[i].owner) == rank && short(i)) {
            let rest = prompts[i].rest() as usize;
            if rest <= room && seqs[rank] < CP_MAX_SEQUENCES {
                takes.push((i, rank, rest as u32));
                taken[i] = rest as u32;
                rows[rank] += rest as u32;
                seqs[rank] += 1;
                room -= rest;
                left = left.saturating_sub(rest);
            }
        }
        for &i in &q {
            if short(i) && usize::from(prompts[i].owner) != rank {
                continue;
            }
            if left == 0 || seqs[rank] >= CP_MAX_SEQUENCES {
                break;
            }
            let rest = (prompts[i].rest() - taken[i]) as usize;
            if rest == 0 {
                continue;
            }
            let mut take = left.min(rest);
            if take < rest {
                take -= take % CP_ALIGN;
                if take == 0 {
                    continue;
                }
            }
            takes.push((i, rank, take as u32));
            taken[i] += take as u32;
            rows[rank] += take as u32;
            seqs[rank] += 1;
            left -= take;
        }
    }
    // A completing prompt's last rows on its owner, in the order the prompts were first taken.
    let (mut moved, mut deferred, mut shed) = (0, 0, 0);
    let mut seen = Vec::new();
    for &(i, _, _) in &takes {
        if !seen.contains(&i) {
            seen.push(i);
        }
    }
    for i in seen {
        let owner = usize::from(prompts[i].owner);
        if taken[i] < prompts[i].rest() || takes.iter().any(|&(p, r, n)| p == i && r == owner && n > 0) {
            continue;
        }
        let Some(last) = takes.iter().rposition(|&(p, _, n)| p == i && n > 0) else { continue };
        let give = takes[last].2.min(CP_TAIL_ROWS as u32);
        takes[last].2 -= give;
        rows[takes[last].1] -= give;
        if takes[last].2 == 0 {
            seqs[takes[last].1] -= 1;
        }
        let spare = |rows: &[u32; CP_RANKS]| budget as i64 - i64::from(rows[owner]);
        if spare(&rows) < i64::from(give) {
            // The owner gives up rows of its takes of prompts that do not complete, last take first.
            let mut need = i64::from(give) - spare(&rows);
            for t in (0..takes.len()).rev() {
                let (p, r, n) = takes[t];
                if r != owner || n == 0 || taken[p] >= prompts[p].rest() {
                    continue;
                }
                let blocks = (need as u32).div_ceil(CP_ALIGN as u32) * CP_ALIGN as u32;
                let cut = n.min(blocks);
                takes[t].2 -= cut;
                taken[p] -= cut;
                rows[owner] -= cut;
                shed += cut;
                if takes[t].2 == 0 {
                    seqs[owner] -= 1;
                }
                need -= i64::from(cut);
                if need <= 0 {
                    break;
                }
            }
        }
        if spare(&rows) < i64::from(give) || seqs[owner] >= CP_MAX_SEQUENCES {
            taken[i] -= give;
            deferred += 1;
            continue;
        }
        takes.push((i, owner, give));
        rows[owner] += give;
        seqs[owner] += 1;
        moved += 1;
    }
    takes.retain(|&(_, _, n)| n > 0);
    // Stable: on each rank, its takes as made, then the tails it received.
    takes.sort_by_key(|&(_, r, _)| r);
    // Positions: per prompt, non-owner slices in rank order, the owner's last.
    let mut starts = vec![0u32; takes.len()];
    for &i in &q {
        let owner = usize::from(prompts[i].owner);
        let mut mine: Vec<usize> = (0..takes.len()).filter(|&t| takes[t].0 == i).collect();
        mine.sort_by_key(|&t| (takes[t].1 == owner, takes[t].1));
        let mut pos = prompts[i].prefix;
        for t in mine {
            starts[t] = pos;
            pos += takes[t].2;
        }
    }
    let slices = takes
        .iter()
        .zip(&starts)
        .map(|(&(prompt, rank, n), &start)| Slice { prompt, rank, start, rows: n })
        .collect();
    Pooled { slices, rows, moved, deferred, shed }
}

/// Whether no boundary between two ranks' rows falls inside a group of [`CP_GROUP`] positions: for
/// every prompt another rank computes rows of, each slice starts on a group, and so does whatever
/// follows a last slice off the owner.
fn groups_whole(pooled: &Pooled, prompts: &[PromptDesc]) -> bool {
    prompts.iter().enumerate().all(|(i, prompt)| {
        let owner = usize::from(prompt.owner);
        let slices = pooled.of_prompt(i);
        slices.iter().all(|s| s.rank == owner)
            || (slices.iter().all(|s| s.start.is_multiple_of(CP_GROUP))
                && slices.last().is_some_and(|s| s.rank == owner || (s.start + s.rows).is_multiple_of(CP_GROUP)))
    })
}

/// Moves the boundaries of `pooled` that fall inside a group of [`CP_GROUP`] positions, each by less
/// than a group and within the ranks' row `budget`; whether none is left ([`groups_whole`]). One is
/// left when a prompt other ranks compute starts inside a group, or neither side of a boundary has room.
/// Takes that do not finish their prompt are whole blocks, so only the end of a prompt's last slice off
/// its owner can need a move: up into the owner's rows (or the rows left for the next step), else down.
fn keep_groups_whole(pooled: &mut Pooled, prompts: &[PromptDesc], budget: u32) -> bool {
    for (i, prompt) in prompts.iter().enumerate() {
        let owner = usize::from(prompt.owner);
        let of = |p: &Pooled, own: bool| {
            (0..p.slices.len()).filter(|&k| p.slices[k].prompt == i && (p.slices[k].rank == owner) == own).max_by_key(|&k| p.slices[k].start)
        };
        let Some(last) = of(pooled, false) else { continue };
        let own = of(pooled, true);
        let (rank, end) = (pooled.slices[last].rank, pooled.slices[last].start + pooled.slices[last].rows);
        let over = end % CP_GROUP;
        if over == 0 {
            continue;
        }
        let up = CP_GROUP - over;
        let after = own.map_or(prompt.total - end, |k| pooled.slices[k].rows);
        if after > up && pooled.rows[rank] + up <= budget {
            pooled.slices[last].rows += up;
            pooled.rows[rank] += up;
            if let Some(k) = own {
                pooled.slices[k].start += up;
                pooled.slices[k].rows -= up;
                pooled.rows[owner] -= up;
            }
        } else if let Some(k) = own.filter(|_| pooled.slices[last].rows > over && pooled.rows[owner] + over <= budget) {
            pooled.slices[last].rows -= over;
            pooled.rows[rank] -= over;
            pooled.slices[k].start -= over;
            pooled.slices[k].rows += over;
            pooled.rows[owner] += over;
        }
    }
    groups_whole(pooled, prompts)
}

/// The step's plan: the pooled plan when every ready prompt may pool and its estimated prefill rate
/// beats the per-rank plan's, no indexer group is split between ranks ([`keep_groups_whole`]) and every
/// rank's scratch region and exchange buffers hold what it needs, else none (every rank plans its own
/// rows).
pub fn plan(input: &Input<'_>, model: &StepModel) -> Decision {
    let (local, local_rows) = local_rows(input);
    let local_ms = model.extend_ms(&local, input.drafts);
    let mut decision = Decision { pooled: None, local_rows, local_ms, pooled_rows: 0, pooled_ms: 0.0, exchange_ms: 0.0 };
    let candidates = input.prompts.iter().filter(|p| p.rest() > 0);
    if input.ranks.len() != CP_RANKS || candidates.clone().next().is_none() || candidates.clone().any(|p| !p.poolable) {
        return decision;
    }
    let mut pooled = pooled(input);
    let whole = keep_groups_whole(&mut pooled, input.prompts, input.chunk_rows.min(input.machine_rows / CP_RANKS) as u32);
    decision.pooled_rows = pooled.prompt_rows();
    decision.pooled_ms = model.pooled_ms(input, &pooled);
    decision.exchange_ms = model.exchange_ms(input, &pooled);
    if !whole || pooled.scratch(input.prompts).iter().any(|&n| n as usize > CP_SCRATCH_TOKENS) {
        return decision;
    }
    if !crate::cp_exchange::fits(&crate::cp_exchange::buffers(&crate::cp_exchange::transfers(&pooled, input.prompts), input.prompts)) {
        return decision;
    }
    if decision.pooled_rows as f64 / decision.pooled_ms > local_rows as f64 / local_ms {
        decision.pooled = Some(pooled);
    }
    decision
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scratch_region_follows_the_arena_in_one_allocation() {
        // Off: the allocation is the arena's, as before.
        assert!(cache_extent_matches(64, 0, 8192));
        assert!(!cache_extent_matches(64, 0, 8192 + 128));
        // On: the arena's blocks, then the scratch slots.
        let scratch = CP_SCRATCH_TOKENS as u32;
        assert!(cache_extent_matches(64, scratch, 8192 + scratch));
        assert!(!cache_extent_matches(64, scratch, 8192));
        assert!(!cache_extent_matches(u32::MAX, scratch, 0));
        assert!(scratch_fits(scratch, 8192 + scratch));
        assert!(!scratch_fits(scratch, scratch));
        assert!(!scratch_fits(100, 8192));
    }

    const CHUNK: usize = 2240;
    const MACHINE: usize = 17_920;
    const IDLE: usize = 192;

    fn prompt(owner: u8, slot: u16, order: u64, prefix: u32, total: u32) -> PromptDesc {
        PromptDesc { owner, slot, order, prefix, total, poolable: true }
    }

    fn input<'a>(ranks: &'a [RankDesc], prompts: &'a [PromptDesc]) -> Input<'a> {
        Input { chunk_rows: CHUNK, machine_rows: MACHINE, idle_decode_rows: IDLE, drafts: true, ranks, prompts }
    }

    /// Every prompt's slices cover `prefix..prefix + computed` without gaps or overlap, the owner's
    /// slice (if any) last; non-final takes are aligned; no rank exceeds its budget or sequences.
    fn check(input: &Input<'_>, p: &Pooled) {
        let budget = CHUNK.min(MACHINE / CP_RANKS) as u32;
        for (i, prompt) in input.prompts.iter().enumerate() {
            let slices = p.of_prompt(i);
            let mut pos = prompt.prefix;
            for (k, s) in slices.iter().enumerate() {
                assert_eq!(s.start, pos, "prompt {i} slice {k} starts off its predecessor's end");
                assert!(s.rows > 0);
                if usize::from(prompt.owner) == s.rank {
                    assert_eq!(k, slices.len() - 1, "the owner's slice is not last");
                }
                pos += s.rows;
            }
            assert!(pos <= prompt.total);
            if pos == prompt.total && !slices.is_empty() {
                assert_eq!(slices.last().unwrap().rank, usize::from(prompt.owner), "a completing prompt ends off its owner");
            }
        }
        for rank in 0..CP_RANKS {
            let slice_rows: u32 = p.slices.iter().filter(|s| s.rank == rank).map(|s| s.rows).sum();
            assert_eq!(p.rows[rank], input.ranks[rank].decode_rows + slice_rows);
            assert!(p.rows[rank] <= budget.max(input.ranks[rank].decode_rows));
            let seqs = input.ranks[rank].decodes as usize + p.slices.iter().filter(|s| s.rank == rank).count();
            assert!(seqs <= CP_MAX_SEQUENCES);
        }
    }

    #[test]
    fn a_plan_whose_scratch_need_overflows_a_region_is_not_taken() {
        // 24 prompts of 8,192 tokens with 256 rows left, all rank 1's (per rank, rank 1 alone
        // prefills): an eighth of the queue is 768 rows, so rank 0 takes three whole prompts; each
        // completes off its owner, so its last 128 rows go to the owner (or wait) and rank 0's slice
        // ends at 8,064: 24,192 tokens of scratch, more than a region holds. The pooled rate wins,
        // but the step stays per rank.
        let ranks = [RankDesc::default(); CP_RANKS];
        let prompts: Vec<PromptDesc> =
            (0..24).map(|k| prompt(1, k as u16, k as u64, 7936, 8192)).collect();
        let i = input(&ranks, &prompts);
        let p = pooled(&i);
        check(&i, &p);
        assert_eq!(p.scratch(&prompts)[0], 3 * 8064);
        let regions = p.regions(&prompts);
        let rank0: Vec<u32> = p.slices.iter().zip(&regions).filter(|(s, _)| s.rank == 0).map(|(_, r)| r.unwrap()).collect();
        assert_eq!(rank0, vec![0, 8064, 2 * 8064]);
        assert!(p.slices.iter().zip(&regions).all(|(s, r)| r.is_none() == (s.rank == 1)));
        let d = plan(&i, &StepModel::default());
        assert!(d.pooled_rows as f64 / d.pooled_ms > d.local_rows as f64 / d.local_ms, "{d:?}");
        assert!(d.pooled.is_none());
        // Shorter prompts from the start fit the scratch regions and are taken (with long prefixes the
        // one owner would pack every prefix, more than its exchange buffers hold).
        let short: Vec<PromptDesc> =
            (0..24).map(|k| prompt(1, k as u16, k as u64, 0, 2048)).collect();
        let i = input(&ranks, &short);
        let d = plan(&i, &StepModel::default());
        let p = d.pooled.expect("the shorter prompts pool");
        assert!(p.scratch(&short).iter().all(|&n| n as usize <= CP_SCRATCH_TOKENS));
    }

    #[test]
    fn each_scratch_region_starts_on_a_block() {
        // Prefixes of 100 tokens: a slice's end is 100 past a block, and the next prompt's region
        // starts at the next block.
        let ranks = [RankDesc::default(); CP_RANKS];
        let prompts: Vec<PromptDesc> = (0..4).map(|k| prompt(7, k as u16, k as u64, 100, 4196)).collect();
        let i = input(&ranks, &prompts);
        let p = pooled(&i);
        check(&i, &p);
        let regions = p.regions(&prompts);
        for rank in 0..CP_RANKS {
            let mut next = 0;
            for (s, r) in p.slices.iter().zip(&regions).filter(|(s, _)| s.rank == rank) {
                let Some(base) = *r else { continue };
                assert_eq!((base, base % CP_ALIGN as u32), (next, 0));
                next = base + (s.start + s.rows).next_multiple_of(CP_ALIGN as u32);
            }
            assert_eq!(p.scratch(&prompts)[rank], next);
        }
        assert!(p.slices.iter().any(|s| s.rank != 7 && (s.start + s.rows) % CP_ALIGN as u32 != 0));
    }

    #[test]
    fn one_prompt_spreads_over_all_ranks_and_ends_on_its_owner() {
        let ranks = [RankDesc::default(); CP_RANKS];
        let prompts = [prompt(3, 7, 1, 0, 8192)];
        let i = input(&ranks, &prompts);
        let p = pooled(&i);
        check(&i, &p);
        // 8,192 rows over eight ranks: 1,024 each; rank 7's last 128 move to the owner, rank 3.
        assert_eq!(p.prompt_rows(), 8192);
        assert_eq!(p.moved, 0, "the owner computes part of the prompt already");
        assert!(p.slices.iter().all(|s| s.rows == 1024));
        let order: Vec<usize> = p.of_prompt(0).iter().map(|s| s.rank).collect();
        assert_eq!(order, vec![0, 1, 2, 4, 5, 6, 7, 3]);
    }

    #[test]
    fn the_last_rows_move_to_an_owner_that_computes_none() {
        // Rank 0 takes rank 5's short prompt whole (first in the queue); rank 5 has room for its tail.
        let ranks = [RankDesc::default(); CP_RANKS];
        let prompts = [prompt(5, 1, 1, 0, 300), prompt(2, 0, 2, 0, 8192)];
        let i = input(&ranks, &prompts);
        let p = pooled(&i);
        check(&i, &p);
        assert_eq!((p.moved, p.deferred), (1, 0));
        let s = p.of_prompt(0);
        assert_eq!(s.iter().map(|s| (s.rank, s.start, s.rows)).collect::<Vec<_>>(), vec![(0, 0, 172), (5, 172, 128)]);
    }

    #[test]
    fn without_room_on_the_owner_the_tail_waits() {
        let mut ranks = [RankDesc::default(); CP_RANKS];
        ranks[5] = RankDesc { decode_rows: 2200, decodes: 30 };
        let prompts = [prompt(5, 1, 1, 0, 300), prompt(2, 0, 2, 0, 8192)];
        let i = input(&ranks, &prompts);
        let p = pooled(&i);
        check(&i, &p);
        assert_eq!((p.moved, p.deferred), (0, 1));
        assert_eq!(p.of_prompt(0).iter().map(|s| (s.rank, s.start, s.rows)).collect::<Vec<_>>(), vec![(0, 0, 172)]);
    }

    #[test]
    fn a_short_queue_under_one_block_a_rank_pools_nothing() {
        // An eighth of 300 rows is under one aligned block, and no rank's take finishes the prompt.
        let ranks = [RankDesc::default(); CP_RANKS];
        let prompts = [prompt(0, 1, 1, 0, 300)];
        let p = pooled(&input(&ranks, &prompts));
        assert!(p.slices.is_empty());
        assert!(plan(&input(&ranks, &prompts), &StepModel::default()).pooled.is_none());
    }

    #[test]
    fn non_final_takes_are_aligned() {
        let ranks = [RankDesc { decode_rows: 37, decodes: 7 }; CP_RANKS];
        let prompts = [prompt(0, 0, 1, 0, 8192), prompt(5, 0, 2, 4000, 8192), prompt(2, 3, 3, 100, 1000)];
        let i = input(&ranks, &prompts);
        let p = pooled(&i);
        check(&i, &p);
        // Per prompt, only the take that finished it (or what a tail left of it) is off the block size.
        for (k, prompt) in prompts.iter().enumerate() {
            let off = p.of_prompt(k).iter().filter(|s| usize::from(prompt.owner) != s.rank && !(s.rows as usize).is_multiple_of(CP_ALIGN)).count();
            assert!(off <= 1, "prompt {k}: {:?}", p.of_prompt(k));
        }
    }

    #[test]
    fn the_plan_does_not_depend_on_descriptor_order() {
        let ranks = [RankDesc { decode_rows: 12, decodes: 2 }; CP_RANKS];
        let a = [prompt(1, 0, 5, 0, 8192), prompt(4, 2, 3, 2048, 8192), prompt(4, 1, 3, 0, 6000)];
        let b = [a[2], a[0], a[1]];
        let (pa, pb) = (pooled(&input(&ranks, &a)), pooled(&input(&ranks, &b)));
        let key = |p: &Pooled, prompts: &[PromptDesc]| {
            let mut v: Vec<_> = p.slices.iter().map(|s| (prompts[s.prompt].owner, prompts[s.prompt].slot, s.rank, s.start, s.rows)).collect();
            v.sort();
            v
        };
        assert_eq!(key(&pa, &a), key(&pb, &b));
    }

    #[test]
    fn a_rank_holds_at_most_the_sequence_limit() {
        let mut ranks = [RankDesc::default(); CP_RANKS];
        ranks[0] = RankDesc { decode_rows: 39, decodes: 39 };
        let prompts: Vec<PromptDesc> = (0..8).map(|k| prompt(1, k, u64::from(k), 0, 300)).collect();
        let i = input(&ranks, &prompts);
        let p = pooled(&i);
        check(&i, &p);
        assert!(p.slices.iter().filter(|s| s.rank == 0).count() <= CP_MAX_SEQUENCES - 39);
    }

    #[test]
    fn a_short_tail_is_its_owners_first() {
        let ranks = [RankDesc::default(); CP_RANKS];
        let prompts = [prompt(6, 4, 1, 8100, 8192), prompt(2, 0, 2, 0, 8192)];
        let i = input(&ranks, &prompts);
        let p = pooled(&i);
        check(&i, &p);
        assert_eq!(p.of_prompt(0).iter().map(|s| (s.rank, s.start, s.rows)).collect::<Vec<_>>(), vec![(6, 8100, 92)]);
    }

    #[test]
    fn an_owner_without_room_sheds_a_take_that_does_not_complete() {
        let mut ranks = [RankDesc::default(); CP_RANKS];
        ranks[5] = RankDesc { decode_rows: 200, decodes: 30 };
        let prompts = [prompt(5, 1, 1, 0, 300), prompt(2, 0, 2, 0, 16_000)];
        let i = input(&ranks, &prompts);
        let p = pooled(&i);
        check(&i, &p);
        assert_eq!((p.moved, p.deferred, p.shed), (1, 0, 128));
        assert_eq!(p.of_prompt(0).last().map(|s| (s.rank, s.rows)), Some((5, 128)));
        let on5: Vec<_> = p.slices.iter().filter(|s| s.rank == 5).map(|s| (s.prompt, s.rows)).collect();
        assert_eq!(on5, vec![(1, 1792), (0, 128)]);
    }

    #[test]
    fn balanced_ranks_keep_the_per_rank_plan_and_an_idle_machine_pools() {
        let model = StepModel::default();
        let ranks = [RankDesc::default(); CP_RANKS];
        let all: Vec<PromptDesc> = (0..8).map(|r| prompt(r, 0, u64::from(r), 0, 8192)).collect();
        let d = plan(&input(&ranks, &all), &model);
        assert!(d.pooled.is_none(), "{d:?}");
        let one = [prompt(2, 0, 1, 0, 8192)];
        let d = plan(&input(&ranks, &one), &model);
        assert!(d.pooled.is_some(), "{d:?}");
        assert!(d.pooled_rows as f64 / d.pooled_ms > d.local_rows as f64 / d.local_ms);
    }

    #[test]
    fn a_prompt_that_may_not_pool_keeps_the_step_per_rank() {
        let model = StepModel::default();
        let ranks = [RankDesc::default(); CP_RANKS];
        let mut one = [prompt(2, 0, 1, 0, 8192), prompt(5, 0, 2, 0, 20_000)];
        one[1].poolable = false;
        assert!(plan(&input(&ranks, &one), &model).pooled.is_none());
    }

    #[test]
    fn a_step_whose_exchange_overflows_a_rank_s_buffers_does_not_pool() {
        use crate::cp_exchange::{buffers, transfers, PACK_ROWS};
        let model = StepModel::default();
        let ranks = [RankDesc::default(); CP_RANKS];
        // One owner with three long prefixes and short rests: it packs all three, more than its pack
        // buffer holds, while every scratch region fits.
        let three: Vec<PromptDesc> = (0..3).map(|k| prompt(0, k, u64::from(k), 6000, 6400)).collect();
        let i = input(&ranks, &three);
        let p = pooled(&i);
        assert!(p.scratch(&three).iter().all(|&n| n as usize <= CP_SCRATCH_TOKENS));
        assert!(buffers(&transfers(&p, &three), &three)[0].pack > PACK_ROWS);
        let d = plan(&i, &model);
        assert!(d.pooled_rows as f64 / d.pooled_ms > d.local_rows as f64 / d.local_ms, "{d:?}");
        assert!(d.pooled.is_none());
        // Shorter prefixes fit and pool.
        let short: Vec<PromptDesc> = (0..3).map(|k| prompt(0, k, u64::from(k), 4000, 4400)).collect();
        assert!(plan(&input(&ranks, &short), &model).pooled.is_some());
    }

    /// Replays the replay's candidate steps through the planner: per step, the per-rank rows and estimate, the
    /// pooled plan (slices, rows, tails) and estimate, and the choice must match the replay's. Returns the
    /// records checked and the descriptions of those that differ.
    fn cross_check(text: &str) -> (usize, Vec<String>) {
        use serde_json::Value;
        let v: Value = serde_json::from_str(text).expect("fixture JSON");
        let c = &v["config"];
        let n = |x: &Value| x.as_u64().expect("unsigned") as u32;
        let model = StepModel::default();
        let mut bad = Vec::new();
        let records = v["records"].as_array().expect("records");
        for rec in records {
            let tag = format!("seed {} step {}", rec["seed"], rec["step"]);
            let ranks: Vec<RankDesc> = rec["ranks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| RankDesc { decode_rows: n(&r[0]), decodes: n(&r[1]) })
                .collect();
            let prompts: Vec<PromptDesc> = rec["prompts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| PromptDesc { owner: n(&p[0]) as u8, slot: 0, order: p[1].as_u64().unwrap(), prefix: n(&p[2]), total: n(&p[3]), poolable: true })
                .collect();
            let input = Input {
                chunk_rows: c["chunk_rows"].as_u64().unwrap() as usize,
                machine_rows: c["machine_rows"].as_u64().unwrap() as usize,
                idle_decode_rows: c["idle_decode_rows"].as_u64().unwrap() as usize,
                drafts: rec["drafts"].as_bool().unwrap(),
                ranks: &ranks,
                prompts: &prompts,
            };
            let close = |a: f64, b: &Value| (a - b.as_f64().unwrap()).abs() <= 1e-9 * a.abs().max(1.0);
            let (lrows, lprompt) = local_rows(&input);
            let want: Vec<u32> = rec["local"]["rows"].as_array().unwrap().iter().map(n).collect();
            if lrows.to_vec() != want || lprompt != rec["local"]["prompt_rows"].as_u64().unwrap() {
                bad.push(format!("{tag}: local rows {lrows:?} / {lprompt}, replay {want:?} / {}", rec["local"]["prompt_rows"]));
                continue;
            }
            if !close(model.extend_ms(&lrows, input.drafts), &rec["local"]["ms"]) {
                bad.push(format!("{tag}: local estimate {} against {}", model.extend_ms(&lrows, input.drafts), rec["local"]["ms"]));
                continue;
            }
            let p = pooled(&input);
            let mut got: Vec<(usize, u64, u32, u32)> = p.slices.iter().map(|s| (s.rank, prompts[s.prompt].order, s.start, s.rows)).collect();
            let r = &rec["pooled"];
            let mut want: Vec<(usize, u64, u32, u32)> = r["slices"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| (s[0].as_u64().unwrap() as usize, s[1].as_u64().unwrap(), n(&s[2]), n(&s[3])))
                .collect();
            got.sort();
            want.sort();
            let rows: Vec<u32> = r["rows"].as_array().unwrap().iter().map(n).collect();
            if got != want || p.rows.to_vec() != rows || (p.moved, p.deferred, p.shed) != (n(&r["moved"]), n(&r["deferred"]), n(&r["shed"])) {
                bad.push(format!("{tag}: pooled plan differs: {got:?} against {want:?}"));
                continue;
            }
            if !close(model.pooled_ms(&input, &p), &r["ms"]) {
                bad.push(format!("{tag}: pooled estimate {} against {}", model.pooled_ms(&input, &p), r["ms"]));
                continue;
            }
            // The replay knows no indexer groups: a prompt other ranks compute that starts inside one
            // keeps the step per rank.
            let inside = p.slices.iter().any(|s| {
                let q = &prompts[s.prompt];
                usize::from(q.owner) != s.rank && !q.prefix.is_multiple_of(CP_GROUP)
            });
            if plan(&input, &model).pooled.is_some() != (rec["chose_pooled"].as_bool().unwrap() && !inside) {
                bad.push(format!("{tag}: the choice differs"));
            }
        }
        (records.len(), bad)
    }

    #[test]
    fn the_planner_matches_the_replay() {
        let (checked, bad) = cross_check(include_str!("../tests/fixtures/cp-plan-replay.json"));
        assert!(checked > 50, "{checked} records");
        assert!(bad.is_empty(), "{} of {checked} differ: {:?}", bad.len(), &bad[..bad.len().min(5)]);
        // The whole replay when given (HY4F_CP_REPLAY_FIXTURE: every candidate step of three seeds).
        if let Ok(path) = std::env::var("HY4F_CP_REPLAY_FIXTURE") {
            let text = std::fs::read_to_string(&path).expect("HY4F_CP_REPLAY_FIXTURE");
            let (checked, bad) = cross_check(&text);
            assert!(bad.is_empty(), "{} of {checked} differ: {:?}", bad.len(), &bad[..bad.len().min(5)]);
            eprintln!("cp_plan cross-check: {checked} replay steps match ({path})");
        }
    }

    #[test]
    fn no_boundary_between_ranks_falls_inside_an_indexer_group() {
        let model = StepModel::default();
        let (mut pooled_steps, mut off_group_totals) = (0, 0);
        for seed in 0..600u32 {
            // A fixed scramble (no crate for random numbers here).
            let at = |k: u32, n: u32| {
                let x = (seed + 1).wrapping_mul(0x9E37_79B1) ^ (k + 1).wrapping_mul(0x85EB_CA77);
                (x ^ (x >> 15)).wrapping_mul(0xC2B2_AE3D).rotate_left(13) % n
            };
            let ranks: [RankDesc; CP_RANKS] = std::array::from_fn(|r| {
                let decodes = at(r as u32, 33);
                RankDesc { decode_rows: decodes * [1, 6][at(20 + r as u32, 2) as usize], decodes }
            });
            // Prompts of every length, their prefixes whole groups.
            let prompts: Vec<PromptDesc> = (0..1 + at(40, 6))
                .map(|k| {
                    let total = 300 + at(50 + k, 9000);
                    prompt(at(60 + k, 8) as u8, k as u16, u64::from(k), at(70 + k, total / 4) * CP_GROUP, total)
                })
                .collect();
            let i = input(&ranks, &prompts);
            let Some(p) = plan(&i, &model).pooled else { continue };
            check(&i, &p);
            pooled_steps += 1;
            for (k, q) in prompts.iter().enumerate() {
                let (slices, owner) = (p.of_prompt(k), usize::from(q.owner));
                if slices.iter().all(|s| s.rank == owner) {
                    continue;
                }
                off_group_totals += u32::from(!q.total.is_multiple_of(CP_GROUP));
                assert!(slices.iter().all(|s| s.start % CP_GROUP == 0), "seed {seed} prompt {k}: {slices:?}");
                let last = slices.last().unwrap();
                assert!(last.rank == owner || (last.start + last.rows) % CP_GROUP == 0, "seed {seed} prompt {k}: {slices:?}");
            }
        }
        assert!(pooled_steps > 100 && off_group_totals > 100, "{pooled_steps} steps, {off_group_totals} prompts");
    }

    #[test]
    fn a_prompt_that_starts_inside_an_indexer_group_keeps_the_step_per_rank() {
        let model = StepModel::default();
        let ranks = [RankDesc::default(); CP_RANKS];
        for (prefix, pools) in [(2048, true), (2049, false), (2050, false), (2051, false), (2052, true)] {
            let one = [prompt(2, 0, 1, prefix, 8192)];
            assert_eq!(plan(&input(&ranks, &one), &model).pooled.is_some(), pools, "prefix {prefix}");
        }
    }

    #[test]
    fn a_moved_tail_starts_on_a_group() {
        // 302 tokens: the last 128 would start at 174; the other rank keeps two more rows.
        let ranks = [RankDesc::default(); CP_RANKS];
        let prompts = [prompt(5, 1, 1, 0, 302), prompt(2, 0, 2, 0, 8192)];
        let i = input(&ranks, &prompts);
        let mut p = pooled(&i);
        assert_eq!(p.of_prompt(0).iter().map(|s| (s.rank, s.start, s.rows)).collect::<Vec<_>>(), vec![(0, 0, 174), (5, 174, 128)]);
        assert!(keep_groups_whole(&mut p, &prompts, CHUNK as u32));
        check(&i, &p);
        assert_eq!(p.of_prompt(0).iter().map(|s| (s.rank, s.start, s.rows)).collect::<Vec<_>>(), vec![(0, 0, 176), (5, 176, 126)]);
    }

    #[test]
    fn local_rows_follow_the_per_rank_budget() {
        let ranks = [RankDesc { decode_rows: 6, decodes: 1 }; CP_RANKS];
        let one = [prompt(2, 0, 1, 0, 8192)];
        let (rows, prompt_rows) = local_rows(&input(&ranks, &one));
        // One rank with prompts: its budget is the chunk rows.
        assert_eq!(rows[2], CHUNK as u32);
        assert_eq!(prompt_rows, (CHUNK - 6) as u64);
        assert!(rows.iter().enumerate().all(|(r, &n)| r == 2 || n == 6));
    }
}
