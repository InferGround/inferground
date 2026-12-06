//! Host reference for expert-parallel dispatch and combine (the pure-CPU reference for EP dispatch and combine).
//!
//! What this is: a pure, single-threaded, f32 CPU model of the token movement
//! DeepEP performs for DeepInfer's MoE, plus the un-parallelised form of the
//! same arithmetic. It has no CUDA, no device, no file I/O and no dependency
//! on the rest of the workspace. Its job is to be obviously right, not fast:
//! it exists so the IPC-based transport of the device transport can be checked against an
//! independent implementation instead of against itself.
//!
//! # Semantics (transcribed from the pinned sources, not invented)
//!
//! Source paths: `models/dsv41f/b200x8/...` is this repository. Every other source
//! path below is inside the pinned DeepInfer checkout (commit `774ce24`), whose
//! `vendor/DeepEP` submodule is DeepEP `93eb6eb`.
//!
//! Placement:
//!
//! * Expert `e` lives on rank `e / experts_per_rank` (contiguous blocks), not
//!   on rank `e % num_ranks`. DeepEP's own reference computes a destination
//!   rank as `expert_start_idx = dst_rank_idx * num_experts_per_rank`
//!   (`vendor/DeepEP/deep_ep/utils/refs.py:35-36,63-77`), and its tests do the
//!   same (`vendor/DeepEP/tests/ep/test_ep.py`: `topk_idx // (num_experts //
//!   num_ranks)`).
//! * `topk_idx[t][j] == -1` means "this slot selects no expert". DeepEP masks
//!   such a slot out of the send set (`refs.py:66-77`), records it as `-1` on
//!   the receiving side (`refs.py:112-117`), and its combine reference ignores
//!   it (`refs.py:171`: `ref_y[topk_idx == -1] = 0`).
//! * The DSV4.1 checkpoint has 384 routed experts and selects 6 per token
//!   (`models/dsv41f/b200x8/ds41f-model/src/config.rs:274-275`); at EP8 each rank
//!   owns 48. DeepInfer's physical expert count is the routed count plus any
//!   EPLB replicas (`deepinfer/model_executor/models/v4_modules/mlp.py:199-205`),
//!   so the reference takes the assignment as geometry rather than hard-coding
//!   the checkpoint's 384/48.
//!
//! Dispatch, expanded layout (`do_expand=True` at
//! `deepinfer/model_executor/models/v4_modules/mlp.py:461-491`; the DeepEP
//! README's "expanded layout"):
//!
//! * A token is sent once per destination rank that owns at least one of its
//!   selected experts. A second selected expert on the same rank adds a second
//!   *row* on that rank, not a second token; `psum_num_recv_tokens_per_scaleup_rank`
//!   counts a token once per rank even when several of its experts land there
//!   (`vendor/DeepEP/deep_ep/buffers/ep.py:41-44`).
//! * A rank's receive buffer contains one row per (token, local expert), the
//!   rows grouped by local expert id ascending. Within one expert the valid
//!   rows are sorted by `src_token_global_idx = src_rank * num_max_tokens_per_rank
//!   + src_local_token_idx` ascending, and that expert's alignment padding rows
//!   follow its valid rows (`deep_ep/buffers/ep.py:177-205`, `refs.py:22,90`).
//! * An expert's count is rounded up to `expert_alignment` only when the next
//!   expert starts: `start(i) = align(psum[i-1], alignment)`,
//!   `psum[i] = start(i) + count(i)`. The buffer ends at `psum[last]`; there is
//!   no trailing padding after the last expert. The EPHandle docstring states
//!   exactly this (`deep_ep/buffers/ep.py:47-56`), and DeepEP's epilogue
//!   computes `num_expanded_tokens` as the sum of the *unaligned* counts
//!   (`vendor/DeepEP/csrc/buffers/ep.hpp:637`), which equals `psum[last]`.
//! * `recv_topk_idx` on a receiving rank is local: the rank's `expert_start` is
//!   subtracted and slots for experts on other ranks become `-1`
//!   (`refs.py:112-117`).
//!
//! Combine:
//!
//! * DeepInfer's expert stage applies the router weight to each expanded row
//!   before combine (`vendor/DeepEP/README.md:279`: "The expert computation
//!   applies these router weights before combine; combine sums the supplied
//!   expert outputs"), and DeepInfer passes the shared expert's output as
//!   `bias` (`mlp.py:493-510,565-601`). Combine therefore is: sum the token's
//!   supplied rows, add the bias once.
//! * This reference performs that sum in two levels, the way the transport
//!   delivers it: sum the rows received on one rank (in expanded order, which
//!   is local-expert ascending), then add the rank partials in ascending rank
//!   order. That is one documented order among the orders a real combine may
//!   use, so the identity test compares with a tolerance rather than bitwise
//!   for `topk > 1` (see "Tolerance" below).
//!
//! # What eight `sym_buffer_ptrs` mean here
//!
//! The port's fused MoE entry takes `sym_buffer_ptrs: *const i64` and
//! `num_sym_ranks` (`models/dsv41f/b200x8/ds41f-cli/src/layer0.rs:123-135`; the ABI
//! comment is in `models/dsv41f/b200x8/ds41f-shim/csrc/d41f_abi_lib.h`, around
//! `d41f_mega_moe_args`). `sym_buffer_ptrs[r]` is the device base of rank r's
//! symmetric buffer and the kernel reaches peers through that array: one base
//! per rank, all buffers carrying the same internal layout. The ABI also
//! requires the local rank's entry to be the handle's own base,
//! `sym_buffer_ptrs[rank_idx] == (int64_t)(intptr_t)sym_buffer->base`: a kernel
//! told the wrong local base writes the wrong range and the symptom looks like
//! a GEMM precision problem. The driver fills a one-element array today, which
//! is correct only for `num_ranks == 1` (`layer0.rs:4248`,
//! `ds41f-shim/src/d41f_lib.rs:7890`).
//!
//! This module models exactly that shape: [`Dispatched::ranks`] is one buffer
//! per rank, and [`RecvRegion`] computes the byte address a dispatched row
//! would occupy as `sym_buffer_ptrs[dst_rank] + base_offset + row * row_bytes`.
//! Combine reads `sym_buffer_ptrs[src_rank] + ...`. The pointer test in this
//! file fills eight `Vec<u8>` buffers, writes through those addresses and reads
//! them back, so the eight-pointer arithmetic is exercised on the host without
//! a device.
//!
//! # Tolerance
//!
//! Both sides evaluate the same terms in f32 and round every product the same
//! way; they differ only in the association order of at most `topk` additions.
//! f32 addition is not associative, so bitwise equality is the wrong
//! requirement once `topk > 1`. [`IDENTITY_ABS_TOL`] and
//! [`IDENTITY_REL_TOL`] are 1e-6, about twice the 4.77e-7 largest
//! re-association error observed on the fixed-seed tests, while a dropped,
//! duplicated or mis-weighted term is O(term) and cannot hide under them. For
//! `topk == 1` there is no re-association and the round-trip is asserted
//! bitwise.

/// Error type: a string, because this is a reference and the message is the
/// diagnostic the caller needs.
pub type Error = String;

/// Absolute tolerance used by the identity tests, on top of
/// [`IDENTITY_REL_TOL`].
///
/// The test fixtures keep terms at O(1); re-associating at most six f32
/// additions moves the result by a few units in the last place, and the
/// observed maximum is reported by the identity tests. A routing bug moves the
/// result by at least one term.
pub const IDENTITY_ABS_TOL: f32 = 1e-6;

/// Relative tolerance used by the identity tests, applied to
/// `max(|got|, |want|)` elementwise.
pub const IDENTITY_REL_TOL: f32 = 1e-6;

/// Round `value` up to the next multiple of `alignment`.
///
/// This is DeepEP's `math::align`; `alignment` must be positive.
pub fn align_up(value: usize, alignment: usize) -> usize {
    assert!(alignment > 0, "align_up: alignment must be positive");
    value.div_ceil(alignment) * alignment
}

/// Expert placement and the geometry one dispatch call needs.
///
/// `max_tokens_per_rank` is the value DeepEP calls
/// `num_max_tokens_per_rank`; it is part of the fix-up
/// `src_token_global_idx = src_rank * num_max_tokens_per_rank + local` and
/// every rank must agree on it (`vendor/DeepEP/deep_ep/utils/refs.py:22`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EPLayout {
    /// Total routed physical experts across all ranks.
    pub num_experts: usize,
    /// Expert-parallel world size.
    pub num_ranks: usize,
    /// Experts selected per token (the checkpoint's `num_experts_per_tok`).
    pub topk: usize,
    /// Hidden width of one token row.
    pub hidden: usize,
    /// Per-expert row-count alignment (`deep_gemm.get_mk_alignment_for_contiguous_layout()`).
    pub expert_alignment: usize,
    /// DeepEP's `num_max_tokens_per_rank`; source token indices are local to it.
    pub max_tokens_per_rank: usize,
}

impl EPLayout {
    /// Build and validate a layout.
    pub fn new(
        num_experts: usize,
        num_ranks: usize,
        topk: usize,
        hidden: usize,
        expert_alignment: usize,
        max_tokens_per_rank: usize,
    ) -> Result<Self, Error> {
        let layout = Self {
            num_experts,
            num_ranks,
            topk,
            hidden,
            expert_alignment,
            max_tokens_per_rank,
        };
        layout.validate()?;
        Ok(layout)
    }

    /// The DSV4.1 checkpoint at EP8: 384 routed experts, 6 per token, 48 per rank.
    ///
    /// This is the shape the port and DeepInfer both run; the EPLB replica
    /// count is zero for the shipped checkpoint, so physical equals routed.
    pub fn dsv41_ep8(hidden: usize, expert_alignment: usize, max_tokens_per_rank: usize) -> Self {
        Self {
            num_experts: 384,
            num_ranks: 8,
            topk: 6,
            hidden,
            expert_alignment,
            max_tokens_per_rank,
        }
    }

    /// Reject geometries the placement arithmetic cannot express.
    pub fn validate(&self) -> Result<(), Error> {
        if self.num_experts == 0 {
            return Err("EPLayout: num_experts must be positive".into());
        }
        if self.num_ranks == 0 {
            return Err("EPLayout: num_ranks must be positive".into());
        }
        if !self.num_experts.is_multiple_of(self.num_ranks) {
            return Err(format!(
                "EPLayout: {} experts do not split evenly over {} ranks",
                self.num_experts, self.num_ranks
            ));
        }
        if self.topk == 0 || self.topk > self.num_experts {
            return Err(format!(
                "EPLayout: topk must be in 1..={}, got {}",
                self.num_experts, self.topk
            ));
        }
        if self.hidden == 0 {
            return Err("EPLayout: hidden must be positive".into());
        }
        if self.expert_alignment == 0 {
            return Err("EPLayout: expert_alignment must be positive".into());
        }
        if self.max_tokens_per_rank == 0 {
            return Err("EPLayout: max_tokens_per_rank must be positive".into());
        }
        Ok(())
    }

    /// Number of experts owned by one rank (`num_experts / num_ranks`).
    pub fn experts_per_rank(&self) -> usize {
        self.num_experts / self.num_ranks
    }

    /// Global id of the first expert owned by `rank`.
    ///
    /// The blocks are contiguous: expert `e` is owned by
    /// `e / experts_per_rank` (`refs.py:63-77`).
    pub fn expert_start(&self, rank: usize) -> usize {
        rank * self.experts_per_rank()
    }

    /// Owning rank of a global expert id, or `None` for `-1` and out-of-range.
    ///
    /// Negative ids are mapped to `None` explicitly. Rust's integer division
    /// truncates toward zero, so a naive `(-1_i64 / 48) as usize` would return
    /// rank 0 and silently route a masked slot to expert 0. DeepEP treats `-1`
    /// as "no selection" (`deep_ep/buffers/ep.py:598-600`).
    pub fn rank_of_expert(&self, expert: i64) -> Option<usize> {
        if expert < 0 || expert as usize >= self.num_experts {
            return None;
        }
        Some(expert as usize / self.experts_per_rank())
    }
}

/// One row of a rank's expanded receive buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpandedRow {
    /// Row index inside this rank's receive buffer, including padding slots.
    pub row: usize,
    /// Index into the caller's global token array.
    pub token: usize,
    /// Position in the token's top-k list (0..topk-1).
    pub slot: usize,
    /// Global expert id selected in that slot.
    pub expert: usize,
    /// Local expert id on this rank (`expert - expert_start(rank)`).
    pub local_expert: usize,
    /// Router weight of this (token, slot).
    pub weight: f32,
    /// DeepEP's `src_token_global_idx` for the source token.
    pub src_token_global: usize,
}

/// One receive-metadata row: the content of `recv_src_metadata`,
/// `recv_topk_idx` and `recv_topk_weights` for a token on one rank.
#[derive(Clone, Debug, PartialEq)]
pub struct RecvToken {
    /// Index into the caller's global token array.
    pub token: usize,
    /// DeepEP's source rank for this token (`topk_idx` row owner).
    pub src_rank: usize,
    /// The token's index inside its source rank's local token buffer.
    pub src_local: usize,
    /// DeepEP's `src_token_global_idx = src_rank * max_tokens_per_rank + src_local`.
    pub src_token_global: usize,
    /// Per slot: the local expert id, or `-1` when the slot's expert is on
    /// another rank (or masked out). Mirrors `recv_topk_idx`.
    pub local_topk_idx: Vec<i32>,
    /// Per slot: the original router weight, kept in full even for slots that
    /// are not on this rank (DeepEP sends the whole top-k row; `refs.py:81-82`).
    pub topk_weights: Vec<f32>,
    /// Per slot: the row index in this rank's expanded buffer, or `-1` when the
    /// slot is not on this rank. Mirrors `EPHandle.recv_src_metadata[:, 2:]`.
    pub expanded_slot: Vec<i32>,
}

/// One rank's symmetric-buffer content after dispatch.
#[derive(Clone, Debug)]
pub struct RankBuffer {
    /// Rank index this buffer belongs to.
    pub rank: usize,
    /// One metadata row per token that has at least one expert on this rank,
    /// sorted by `src_token_global` ascending (`ep.py:138-169`).
    pub recv_tokens: Vec<RecvToken>,
    /// Unaligned token count per local expert; this is
    /// `num_unaligned_recv_tokens_per_expert` in DeepEP.
    pub num_tokens_per_expert: Vec<usize>,
    /// DeepEP's `psum_num_recv_tokens_per_expert`: for expert `i`,
    /// `align(psum[i-1]) + count(i)`; the last entry is the buffer's row count.
    pub psum_num_recv_tokens_per_expert: Vec<usize>,
    /// First row index of each local expert (aligned).
    pub expert_offsets: Vec<usize>,
    /// Rows in this rank's expanded buffer, including padding; equals
    /// `psum_num_recv_tokens_per_expert.last()`.
    pub num_expanded_tokens: usize,
    /// Valid rows only, in expanded order (local expert ascending, then
    /// `src_token_global` ascending, then slot ascending). Padding rows are
    /// absent from this list.
    pub expanded_rows: Vec<ExpandedRow>,
    /// The received activations, `[num_expanded_tokens, hidden]` row-major.
    ///
    /// Padding rows are zero here so the reference is byte-deterministic. The
    /// device path leaves them unspecified unless `do_zero_padding=True`
    /// (DeepInfer does not pass it, `mlp.py:469-491`); combine never reads them.
    pub x: Vec<f32>,
}

/// The result of one dispatch call: every rank's buffer.
#[derive(Clone, Debug)]
pub struct Dispatched {
    /// Geometry used for the call.
    pub layout: EPLayout,
    /// Number of tokens across all source ranks.
    pub num_tokens: usize,
    /// Per source rank, how many tokens it contributed (the token array is
    /// their concatenation in rank order).
    pub source_tokens_per_rank: Vec<usize>,
    /// One buffer per destination rank, indexed by rank.
    pub ranks: Vec<RankBuffer>,
}

/// A pending expanded row before its final row index is assigned.
#[derive(Clone)]
struct PendingRow {
    slot: usize,
    token: usize,
    expert: usize,
    local_expert: usize,
    src_token_global: usize,
}

/// Validate one routing table.
fn check_routing(
    layout: &EPLayout,
    num_tokens: usize,
    topk_idx: &[i64],
    topk_weights: &[f32],
) -> Result<(), Error> {
    let expected = num_tokens
        .checked_mul(layout.topk)
        .ok_or_else(|| "routing: token count * topk overflows usize".to_string())?;
    if topk_idx.len() != expected {
        return Err(format!(
            "routing: topk_idx has {} entries, expected {} tokens * {} topk",
            topk_idx.len(),
            num_tokens,
            layout.topk
        ));
    }
    if topk_weights.len() != expected {
        return Err(format!(
            "routing: topk_weights has {} entries, expected {} tokens * {} topk",
            topk_weights.len(),
            num_tokens,
            layout.topk
        ));
    }
    for (i, &expert) in topk_idx.iter().enumerate() {
        if expert < -1 {
            return Err(format!(
                "routing: topk_idx[{i}] = {expert} is below the -1 sentinel"
            ));
        }
        if expert >= 0 && expert as usize >= layout.num_experts {
            return Err(format!(
                "routing: topk_idx[{i}] = {expert} is outside 0..{}",
                layout.num_experts
            ));
        }
    }
    Ok(())
}

/// Expand `source_tokens_per_rank` into per-token source coordinates.
///
/// The global token array is the concatenation of the ranks' local token
/// buffers in rank order, so token `t` belongs to exactly one source rank.
fn token_sources(
    source_tokens_per_rank: &[usize],
    layout: &EPLayout,
) -> Result<(usize, Vec<usize>, Vec<usize>), Error> {
    if source_tokens_per_rank.len() != layout.num_ranks {
        return Err(format!(
            "dispatch: source_tokens_per_rank has {} entries, expected {} ranks",
            source_tokens_per_rank.len(),
            layout.num_ranks
        ));
    }
    let mut src_rank = Vec::new();
    let mut src_local = Vec::new();
    for (rank, &count) in source_tokens_per_rank.iter().enumerate() {
        if count > layout.max_tokens_per_rank {
            return Err(format!(
                "dispatch: rank {rank} contributes {count} tokens, above \
                 max_tokens_per_rank {}",
                layout.max_tokens_per_rank
            ));
        }
        for local in 0..count {
            src_rank.push(rank);
            src_local.push(local);
        }
    }
    Ok((src_rank.len(), src_rank, src_local))
}

/// Dispatch every token's hidden state to the ranks that own its experts.
///
/// `x` is `[num_tokens, layout.hidden]`, the concatenation of the source
/// ranks' local token buffers in rank order. `topk_idx` and `topk_weights` are
/// `[num_tokens, layout.topk]`, with global physical expert ids and `-1` for a
/// masked slot.
///
/// Returns one [`RankBuffer`] per destination rank. The expanded buffers are
/// the per-rank content that eight `sym_buffer_ptrs` would point at; the row
/// arithmetic is [`RecvRegion`].
pub fn dispatch(
    x: &[f32],
    source_tokens_per_rank: &[usize],
    topk_idx: &[i64],
    topk_weights: &[f32],
    layout: &EPLayout,
) -> Result<Dispatched, Error> {
    layout.validate()?;
    let (num_tokens, src_rank, src_local) = token_sources(source_tokens_per_rank, layout)?;
    check_routing(layout, num_tokens, topk_idx, topk_weights)?;
    if x.len() != num_tokens * layout.hidden {
        return Err(format!(
            "dispatch: x has {} floats, expected {} tokens * {} hidden",
            x.len(),
            num_tokens,
            layout.hidden
        ));
    }

    let hidden = layout.hidden;
    let topk = layout.topk;
    let experts_per_rank = layout.experts_per_rank();

    // Pass 1: count, per destination rank, how many rows each local expert
    // receives. A selected expert on rank r contributes one row on rank r; a
    // second selected expert on the same rank contributes a second row.
    let mut counts = vec![vec![0usize; experts_per_rank]; layout.num_ranks];
    for token in 0..num_tokens {
        for slot in 0..topk {
            let expert = topk_idx[token * topk + slot];
            if let Some(rank) = layout.rank_of_expert(expert) {
                counts[rank][expert as usize - layout.expert_start(rank)] += 1;
            }
        }
    }

    // Pass 2: alignment-padded offsets. start(i) = align(psum[i-1]); the
    // buffer ends at psum[last], with no pad after the last expert
    // (deep_ep/buffers/ep.py:47-56).
    let mut expert_offsets = vec![vec![0usize; experts_per_rank]; layout.num_ranks];
    let mut psum = vec![vec![0usize; experts_per_rank]; layout.num_ranks];
    let mut num_expanded = vec![0usize; layout.num_ranks];
    for rank in 0..layout.num_ranks {
        let mut next = 0usize;
        for local in 0..experts_per_rank {
            next = align_up(next, layout.expert_alignment);
            expert_offsets[rank][local] = next;
            next += counts[rank][local];
            psum[rank][local] = next;
        }
        num_expanded[rank] = next;
    }

    // Pass 3: collect each rank's pending rows, sort them into expanded order,
    // then hand out row indices from the per-expert cursor.
    let mut pending = vec![Vec::<PendingRow>::new(); layout.num_ranks];
    for token in 0..num_tokens {
        for slot in 0..topk {
            let expert = topk_idx[token * topk + slot];
            let Some(rank) = layout.rank_of_expert(expert) else {
                continue;
            };
            pending[rank].push(PendingRow {
                slot,
                token,
                expert: expert as usize,
                local_expert: expert as usize - layout.expert_start(rank),
                src_token_global: src_rank[token] * layout.max_tokens_per_rank + src_local[token],
            });
        }
    }
    // Two-key deterministic order (`deep_ep/buffers/ep.py:177-205`): expert
    // first, then source token global index. Slot breaks ties for the (invalid
    // but representable) case of one expert selected twice by one token, so the
    // output stays independent of input enumeration.
    for rows in pending.iter_mut() {
        rows.sort_by_key(|row| (row.local_expert, row.src_token_global, row.slot));
    }

    let mut slot_row = vec![-1i32; num_tokens * topk];
    let mut ranks = Vec::with_capacity(layout.num_ranks);
    for rank in 0..layout.num_ranks {
        let mut cursors = expert_offsets[rank].clone();
        let mut expanded_rows = Vec::with_capacity(pending[rank].len());
        for row in &pending[rank] {
            let row_index = cursors[row.local_expert];
            cursors[row.local_expert] += 1;
            slot_row[row.token * topk + row.slot] = row_index as i32;
            expanded_rows.push(ExpandedRow {
                row: row_index,
                token: row.token,
                slot: row.slot,
                expert: row.expert,
                local_expert: row.local_expert,
                weight: topk_weights[row.token * topk + row.slot],
                src_token_global: row.src_token_global,
            });
        }

        // Copy the selected rows into this rank's buffer; padding stays zero.
        let mut received = vec![0.0f32; num_expanded[rank] * hidden];
        for row in &expanded_rows {
            let src = row.token * hidden;
            let dst = row.row * hidden;
            received[dst..dst + hidden].copy_from_slice(&x[src..src + hidden]);
        }

        // The non-expanded receive metadata: one row per (token, rank) pair,
        // with local expert ids and expanded row indices per slot.
        let mut recv_tokens = Vec::new();
        for token in 0..num_tokens {
            let mut local_topk_idx = vec![-1i32; topk];
            let mut expanded_slot = vec![-1i32; topk];
            let mut any = false;
            for slot in 0..topk {
                let expert = topk_idx[token * topk + slot];
                if let Some(expert_rank) = layout.rank_of_expert(expert) {
                    if expert_rank == rank {
                        local_topk_idx[slot] = expert as i32 - layout.expert_start(rank) as i32;
                        expanded_slot[slot] = slot_row[token * topk + slot];
                        any = true;
                    }
                }
            }
            if any {
                recv_tokens.push(RecvToken {
                    token,
                    src_rank: src_rank[token],
                    src_local: src_local[token],
                    src_token_global: src_rank[token] * layout.max_tokens_per_rank
                        + src_local[token],
                    local_topk_idx,
                    topk_weights: topk_weights[token * topk..(token + 1) * topk].to_vec(),
                    expanded_slot,
                });
            }
        }
        recv_tokens.sort_by_key(|recv| recv.src_token_global);

        ranks.push(RankBuffer {
            rank,
            recv_tokens,
            num_tokens_per_expert: counts[rank].clone(),
            psum_num_recv_tokens_per_expert: psum[rank].clone(),
            expert_offsets: expert_offsets[rank].clone(),
            num_expanded_tokens: num_expanded[rank],
            expanded_rows,
            x: received,
        });
    }

    Ok(Dispatched {
        layout: layout.clone(),
        num_tokens,
        source_tokens_per_rank: source_tokens_per_rank.to_vec(),
        ranks,
    })
}

/// Run the expert stage the way DeepInfer does: one call per expanded row,
/// and the router weight is applied by the expert computation before combine
/// (`vendor/DeepEP/README.md:279`).
///
/// `expert(global_expert_id, x_row)` must be pure and return `hidden` floats;
/// it is called once per expanded row, exactly like the routed expert GEMM.
/// Padding rows stay zero.
pub fn run_weighted_experts<F>(dispatched: &Dispatched, expert: F) -> Result<Vec<Vec<f32>>, Error>
where
    F: Fn(usize, &[f32]) -> Vec<f32>,
{
    let hidden = dispatched.layout.hidden;
    let mut out = Vec::with_capacity(dispatched.ranks.len());
    for rank in &dispatched.ranks {
        let mut rows = vec![0.0f32; rank.num_expanded_tokens * hidden];
        for row in &rank.expanded_rows {
            let src = row.row * hidden;
            let values = expert(row.expert, &rank.x[src..src + hidden]);
            if values.len() != hidden {
                return Err(format!(
                    "expert({}, ..) returned {} floats, expected {}",
                    row.expert,
                    values.len(),
                    hidden
                ));
            }
            let dst = &mut rows[src..src + hidden];
            for (i, value) in values.iter().enumerate() {
                dst[i] = row.weight * *value;
            }
        }
        out.push(rows);
    }
    Ok(out)
}

/// Combine the ranks' supplied (already weighted) expert outputs back to their
/// source tokens, adding `bias` once per token (`mlp.py:493-510,565-601`).
///
/// `weighted_expert_rows[rank]` is `[rank.num_expanded_tokens, hidden]`, the
/// same layout [`run_weighted_experts`] returns. `bias` is
/// `[num_tokens, hidden]` (DeepInfer passes the shared expert's output here).
///
/// Reduction order, documented so a later transport diff can reason about the
/// last bits: for each token, the rows on one rank are accumulated in expanded
/// order (local expert ascending), then the rank partials are added in
/// ascending rank order, then the bias is added.
pub fn combine(
    dispatched: &Dispatched,
    weighted_expert_rows: &[Vec<f32>],
    bias: Option<&[f32]>,
) -> Result<Vec<f32>, Error> {
    let hidden = dispatched.layout.hidden;
    let num_tokens = dispatched.num_tokens;
    if weighted_expert_rows.len() != dispatched.ranks.len() {
        return Err(format!(
            "combine: got {} rank buffers, expected {}",
            weighted_expert_rows.len(),
            dispatched.ranks.len()
        ));
    }
    for (rank, rows) in dispatched.ranks.iter().zip(weighted_expert_rows) {
        let expected = rank.num_expanded_tokens * hidden;
        if rows.len() != expected {
            return Err(format!(
                "combine: rank {} has {} floats, expected {} expanded rows * {} hidden",
                rank.rank,
                rows.len(),
                rank.num_expanded_tokens,
                hidden
            ));
        }
    }
    if let Some(bias) = bias {
        if bias.len() != num_tokens * hidden {
            return Err(format!(
                "combine: bias has {} floats, expected {} tokens * {} hidden",
                bias.len(),
                num_tokens,
                hidden
            ));
        }
    }

    // Row references grouped by source token, in rank-major then expanded
    // order. This is the order the transport delivered them in.
    let mut by_token: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_tokens];
    for (rank_index, rank) in dispatched.ranks.iter().enumerate() {
        for row in &rank.expanded_rows {
            by_token[row.token].push((rank_index, row.row));
        }
    }

    let mut y = vec![0.0f32; num_tokens * hidden];
    let mut rank_partial = vec![0.0f32; hidden];
    for (token, rows) in by_token.iter().enumerate() {
        let base = token * hidden;
        let mut cursor = 0usize;
        while cursor < rows.len() {
            let rank_index = rows[cursor].0;
            rank_partial.fill(0.0);
            while cursor < rows.len() && rows[cursor].0 == rank_index {
                let row = rows[cursor].1;
                let src = &weighted_expert_rows[rank_index][row * hidden..][..hidden];
                for i in 0..hidden {
                    rank_partial[i] += src[i];
                }
                cursor += 1;
            }
            for i in 0..hidden {
                y[base + i] += rank_partial[i];
            }
        }
        if let Some(bias) = bias {
            for i in 0..hidden {
                y[base + i] += bias[base + i];
            }
        }
    }
    Ok(y)
}

/// The un-parallelised MoE: for each token,
/// `bias + sum over slots j of weight[j] * expert(topk_idx[j], x)`, skipping
/// masked (`-1`) slots, in ascending slot order.
///
/// This is the result dispatch/combine must reproduce. The terms and their f32
/// products are identical to the parallel path; only the summation order can
/// differ, which is why the identity test uses a tolerance.
pub fn moe_reference<F>(
    x: &[f32],
    topk_idx: &[i64],
    topk_weights: &[f32],
    layout: &EPLayout,
    expert: F,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>, Error>
where
    F: Fn(usize, &[f32]) -> Vec<f32>,
{
    layout.validate()?;
    if !topk_idx.len().is_multiple_of(layout.topk) {
        return Err(format!(
            "moe_reference: topk_idx has {} entries, not a multiple of topk {}",
            topk_idx.len(),
            layout.topk
        ));
    }
    let num_tokens = topk_idx.len() / layout.topk;
    check_routing(layout, num_tokens, topk_idx, topk_weights)?;
    let hidden = layout.hidden;
    if x.len() != num_tokens * hidden {
        return Err(format!(
            "moe_reference: x has {} floats, expected {} tokens * {} hidden",
            x.len(),
            num_tokens,
            hidden
        ));
    }
    if let Some(bias) = bias {
        if bias.len() != num_tokens * hidden {
            return Err(format!(
                "moe_reference: bias has {} floats, expected {} tokens * {} hidden",
                bias.len(),
                num_tokens,
                hidden
            ));
        }
    }

    let mut y = vec![0.0f32; num_tokens * hidden];
    for token in 0..num_tokens {
        let base = token * hidden;
        let mut acc = vec![0.0f32; hidden];
        for slot in 0..layout.topk {
            let expert_id = topk_idx[token * layout.topk + slot];
            if expert_id < 0 {
                continue;
            }
            let values = expert(expert_id as usize, &x[base..base + hidden]);
            if values.len() != hidden {
                return Err(format!(
                    "expert({}, ..) returned {} floats, expected {}",
                    expert_id,
                    values.len(),
                    hidden
                ));
            }
            let weight = topk_weights[token * layout.topk + slot];
            for i in 0..hidden {
                acc[i] += weight * values[i];
            }
        }
        if let Some(bias) = bias {
            for i in 0..hidden {
                acc[i] += bias[base + i];
            }
        }
        y[base..base + hidden].copy_from_slice(&acc);
    }
    Ok(y)
}

/// Per-rank token load: the metric that explains MoE tail latency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RankLoad {
    /// Rank index.
    pub rank: usize,
    /// Expanded rows received by this rank (one per selected local expert).
    pub total_rows: usize,
    /// Local experts that received at least one row.
    pub num_experts_with_load: usize,
    /// Largest per-expert token count on this rank.
    pub max_tokens_per_expert: usize,
    /// `total_rows / experts_per_rank`; empty experts count as zero.
    pub mean_tokens_per_expert: f64,
}

/// Load across the whole EP group.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadSummary {
    /// One entry per rank, in rank order.
    pub per_rank: Vec<RankLoad>,
    /// Largest per-expert token count across every rank.
    pub max_tokens_per_expert: usize,
    /// `total expanded rows / num_experts` across the group.
    pub mean_tokens_per_expert: f64,
}

/// Summarise dispatch load: per rank max/mean tokens per expert, plus the
/// group-wide max/mean. Means include empty experts, because an idle expert is
/// exactly what an unbalanced router creates.
pub fn load_report(dispatched: &Dispatched) -> LoadSummary {
    let experts_per_rank = dispatched.layout.experts_per_rank();
    let mut per_rank = Vec::with_capacity(dispatched.ranks.len());
    let mut max_all = 0usize;
    let mut rows_all = 0usize;
    for rank in &dispatched.ranks {
        let mut max = 0usize;
        let mut with_load = 0usize;
        let mut rows = 0usize;
        for &count in &rank.num_tokens_per_expert {
            max = max.max(count);
            rows += count;
            if count > 0 {
                with_load += 1;
            }
        }
        max_all = max_all.max(max);
        rows_all += rows;
        per_rank.push(RankLoad {
            rank: rank.rank,
            total_rows: rows,
            num_experts_with_load: with_load,
            max_tokens_per_expert: max,
            mean_tokens_per_expert: rows as f64 / experts_per_rank as f64,
        });
    }
    LoadSummary {
        per_rank,
        max_tokens_per_expert: max_all,
        mean_tokens_per_expert: rows_all as f64 / dispatched.layout.num_experts as f64,
    }
}

/// Byte layout of the region that receives dispatched activations inside each
/// rank's symmetric buffer.
///
/// Under the eight-pointer contract the destination address of an expanded
/// row is `sym_buffer_ptrs[rank] + base_offset + row * hidden * elem_bytes`.
/// The offset region is identical on every rank (that is what makes one
/// pointer per rank sufficient), only the base differs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecvRegion {
    /// Byte offset of row 0 from the rank's buffer base.
    pub base_offset: usize,
    /// Hidden width of one row, in elements.
    pub hidden: usize,
    /// Bytes per element (2 for bf16, 1 for fp8_e4m3).
    pub elem_bytes: usize,
}

impl RecvRegion {
    /// Bytes occupied by one expanded row.
    pub fn row_bytes(&self) -> usize {
        self.hidden * self.elem_bytes
    }

    /// Byte offset of `expanded_row` from the rank's buffer base.
    pub fn row_offset(&self, expanded_row: usize) -> usize {
        self.base_offset + expanded_row * self.row_bytes()
    }

    /// Address of `expanded_row` on `rank`: the arithmetic a dispatch kernel
    /// performs through `sym_buffer_ptrs[rank]`.
    pub fn row_addr(
        &self,
        sym_buffer_ptrs: &[u64],
        rank: usize,
        expanded_row: usize,
    ) -> Result<u64, Error> {
        let base = *sym_buffer_ptrs.get(rank).ok_or_else(|| {
            format!(
                "RecvRegion: sym_buffer_ptrs has {} entries, no rank {rank}",
                sym_buffer_ptrs.len()
            )
        })?;
        Ok(base + self.row_offset(expanded_row) as u64)
    }
}

/// Elementwise `max |a[i] - b[i]|`; an empty comparison is zero.
pub fn max_abs_diff(got: &[f32], want: &[f32]) -> Result<f32, Error> {
    if got.len() != want.len() {
        return Err(format!(
            "max_abs_diff: lengths differ ({} vs {})",
            got.len(),
            want.len()
        ));
    }
    let mut max = 0.0f32;
    for (a, b) in got.iter().zip(want) {
        let diff = (a - b).abs();
        if diff > max {
            max = diff;
        }
    }
    Ok(max)
}

/// Check `|got[i] - want[i]| <= abs_tol + rel_tol * max(|got[i]|, |want[i]|)`
/// for every element. Returns the first violation with its index.
pub fn close_enough(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32) -> Result<(), Error> {
    if got.len() != want.len() {
        return Err(format!(
            "close_enough: lengths differ ({} vs {})",
            got.len(),
            want.len()
        ));
    }
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        let allowed = abs_tol + rel_tol * a.abs().max(b.abs());
        let diff = (a - b).abs();
        if diff > allowed {
            return Err(format!(
                "close_enough: index {i}: got {a:e}, want {b:e}, diff {diff:e} \
                 exceeds {allowed:e} (abs {abs_tol:e} + rel {rel_tol:e})"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const HIDDEN: usize = 8;

    /// The real checkpoint geometry, with a small hidden width so the test
    /// fixtures stay readable.
    fn real_layout(topk: usize, max_tokens: usize, alignment: usize) -> EPLayout {
        EPLayout::new(384, 8, topk, HIDDEN, alignment, max_tokens).unwrap()
    }

    fn small_layout(
        num_experts: usize,
        num_ranks: usize,
        topk: usize,
        hidden: usize,
        max_tokens: usize,
    ) -> EPLayout {
        EPLayout::new(num_experts, num_ranks, topk, hidden, 1, max_tokens).unwrap()
    }

    /// Deterministic xorshift generator: tests must be reproducible, and the
    /// crate deliberately has no dependencies.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed ^ 0x9e37_79b9_7f4a_7c15)
        }

        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 32) as u32
        }

        fn unit(&mut self) -> f32 {
            (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
        }

        fn symmetric(&mut self) -> f32 {
            self.unit() * 2.0 - 1.0
        }

        fn range(&mut self, low: usize, high: usize) -> usize {
            low + (self.next_u32() as usize) % (high - low)
        }
    }

    fn random_x(rng: &mut Rng, num_tokens: usize, hidden: usize) -> Vec<f32> {
        (0..num_tokens * hidden).map(|_| rng.symmetric()).collect()
    }

    fn random_bias(rng: &mut Rng, num_tokens: usize, hidden: usize) -> Vec<f32> {
        (0..num_tokens * hidden).map(|_| rng.symmetric()).collect()
    }

    /// Top-k without replacement, in [0, num_experts), and router weights
    /// normalised to the checkpoint's `routed_scaling_factor` of 1.5.
    fn random_routing(rng: &mut Rng, num_tokens: usize, layout: &EPLayout) -> (Vec<i64>, Vec<f32>) {
        let mut topk_idx = vec![-1i64; num_tokens * layout.topk];
        let mut topk_weights = vec![0.0f32; num_tokens * layout.topk];
        for token in 0..num_tokens {
            let mut chosen: Vec<usize> = Vec::with_capacity(layout.topk);
            while chosen.len() < layout.topk {
                let candidate = rng.range(0, layout.num_experts);
                if !chosen.contains(&candidate) {
                    chosen.push(candidate);
                }
            }
            let mut sum = 0.0f32;
            for (slot, &expert) in chosen.iter().enumerate() {
                topk_idx[token * layout.topk + slot] = expert as i64;
                let weight = 0.05 + rng.unit();
                topk_weights[token * layout.topk + slot] = weight;
                sum += weight;
            }
            for slot in 0..layout.topk {
                topk_weights[token * layout.topk + slot] *= 1.5 / sum;
            }
        }
        (topk_idx, topk_weights)
    }

    fn identity_expert(_expert: usize, x: &[f32]) -> Vec<f32> {
        x.to_vec()
    }

    /// A deterministic per-expert affine map: non-trivial, elementwise, and
    /// sensitive to a wrong expert id or a wrong weight.
    fn mixing_expert(expert: usize, x: &[f32]) -> Vec<f32> {
        let scale = 0.5 + ((expert * 37) % 11) as f32 * 0.25;
        let shift = ((expert * 53) % 7) as f32 * 0.125 - 0.375;
        x.iter().map(|value| scale * *value + shift).collect()
    }

    fn all_tokens_on_rank_zero(num_tokens: usize, num_ranks: usize) -> Vec<usize> {
        let mut sources = vec![0usize; num_ranks];
        sources[0] = num_tokens;
        sources
    }

    /// Run both paths on the same inputs and assert the identity within the
    /// documented tolerance. Returns the observed maximum absolute difference
    /// so the test can print it and the report can quote it.
    fn identity_check(
        layout: &EPLayout,
        x: &[f32],
        sources: &[usize],
        topk_idx: &[i64],
        topk_weights: &[f32],
        expert: fn(usize, &[f32]) -> Vec<f32>,
        bias: Option<&[f32]>,
    ) -> f32 {
        let num_tokens = topk_idx.len() / layout.topk;
        let dispatched = dispatch(x, sources, topk_idx, topk_weights, layout).expect("dispatch");
        assert_eq!(dispatched.num_tokens, num_tokens);
        let weighted = run_weighted_experts(&dispatched, expert).expect("expert stage");
        let parallel = combine(&dispatched, &weighted, bias).expect("combine");
        let reference =
            moe_reference(x, topk_idx, topk_weights, layout, expert, bias).expect("reference");
        let observed = max_abs_diff(&parallel, &reference).expect("lengths");
        close_enough(&parallel, &reference, IDENTITY_ABS_TOL, IDENTITY_REL_TOL).unwrap_or_else(
            |error| panic!("identity failed: {error} (observed max_abs_diff {observed:e})"),
        );
        observed
    }

    fn print_load(label: &str, summary: &LoadSummary) {
        eprintln!(
            "[{label}] group max_tokens_per_expert={} mean_tokens_per_expert={:.6}",
            summary.max_tokens_per_expert, summary.mean_tokens_per_expert
        );
        for rank in &summary.per_rank {
            eprintln!(
                "  rank {}: rows={} experts_with_load={} max_tokens_per_expert={} \
                 mean_tokens_per_expert={:.6}",
                rank.rank,
                rank.total_rows,
                rank.num_experts_with_load,
                rank.max_tokens_per_expert,
                rank.mean_tokens_per_expert
            );
        }
    }

    #[test]
    fn expert_placement_is_a_contiguous_block_per_rank() {
        let layout = EPLayout::dsv41_ep8(HIDDEN, 128, 64);
        assert_eq!(layout.experts_per_rank(), 48);
        assert_eq!(layout.expert_start(0), 0);
        assert_eq!(layout.expert_start(1), 48);
        assert_eq!(layout.expert_start(7), 336);
        assert_eq!(layout.rank_of_expert(0), Some(0));
        assert_eq!(layout.rank_of_expert(47), Some(0));
        // 48 is rank 1 under contiguous placement; modulo would say rank 0.
        assert_eq!(layout.rank_of_expert(48), Some(1));
        assert_eq!(layout.rank_of_expert(383), Some(7));
        // -1 is "no expert", and out-of-range ids are rejected, not wrapped.
        assert_eq!(layout.rank_of_expert(-1), None);
        assert_eq!(layout.rank_of_expert(384), None);
    }

    #[test]
    fn dispatch_copies_every_selected_row_bitwise_and_never_drops_one() {
        let layout = real_layout(6, 97, 4);
        let mut rng = Rng::new(0x1234_5678);
        let x = random_x(&mut rng, 97, HIDDEN);
        let (topk_idx, topk_weights) = random_routing(&mut rng, 97, &layout);
        let dispatched = dispatch(
            &x,
            &all_tokens_on_rank_zero(97, layout.num_ranks),
            &topk_idx,
            &topk_weights,
            &layout,
        )
        .expect("dispatch");

        let mut seen = vec![0usize; 97 * layout.topk];
        let mut total_rows = 0usize;
        for rank in &dispatched.ranks {
            let mut occupied = vec![false; rank.num_expanded_tokens];
            for row in &rank.expanded_rows {
                total_rows += 1;
                let key = row.token * layout.topk + row.slot;
                seen[key] += 1;
                assert_eq!(row.expert as i64, topk_idx[key]);
                assert_eq!(row.weight, topk_weights[key]);
                assert_eq!(
                    row.local_expert,
                    row.expert - layout.expert_start(rank.rank)
                );
                assert_eq!(
                    row.src_token_global, row.token,
                    "all tokens come from rank 0 in this fixture"
                );
                assert!(
                    row.row < rank.num_expanded_tokens,
                    "row index outside the rank buffer"
                );
                assert!(!occupied[row.row], "two rows share one slot");
                occupied[row.row] = true;
                let dst = row.row * HIDDEN;
                let src = row.token * HIDDEN;
                for i in 0..HIDDEN {
                    assert_eq!(
                        rank.x[dst + i].to_bits(),
                        x[src + i].to_bits(),
                        "rank {} row {} does not carry the input bytes",
                        rank.rank,
                        row.row
                    );
                }
                // The row sits in its own expert's aligned interval.
                let start = rank.expert_offsets[row.local_expert];
                let end = start + rank.num_tokens_per_expert[row.local_expert];
                assert!(
                    (start..end).contains(&row.row),
                    "row {} outside expert {} interval {}..{}",
                    row.row,
                    row.local_expert,
                    start,
                    end
                );
            }
            // Padding rows must be zero and must not be claimed by a valid row.
            for (row, is_occupied) in occupied.iter().enumerate() {
                if !is_occupied {
                    for i in 0..HIDDEN {
                        assert_eq!(rank.x[row * HIDDEN + i], 0.0, "padding is not zero");
                    }
                }
            }
        }
        assert_eq!(total_rows, 97 * layout.topk);
        assert!(
            seen.iter().all(|count| *count == 1),
            "every selected slot must appear exactly once across all ranks"
        );

        // The aligned prefix-sum relation from the EPHandle docstring.
        for rank in &dispatched.ranks {
            let mut previous = 0usize;
            for local in 0..layout.experts_per_rank() {
                let aligned = align_up(previous, layout.expert_alignment);
                assert_eq!(rank.expert_offsets[local], aligned);
                assert_eq!(
                    rank.psum_num_recv_tokens_per_expert[local],
                    aligned + rank.num_tokens_per_expert[local]
                );
                previous = rank.psum_num_recv_tokens_per_expert[local];
            }
            assert_eq!(rank.num_expanded_tokens, previous);
        }
    }

    #[test]
    fn one_token_with_two_local_experts_is_one_receive_row_and_two_expanded_rows() {
        let layout = real_layout(2, 1, 1);
        let x = vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0];
        let topk_idx = vec![0i64, 1i64]; // both on rank 0
        let topk_weights = vec![0.5f32, 0.5];
        let dispatched = dispatch(
            &x,
            &[1, 0, 0, 0, 0, 0, 0, 0],
            &topk_idx,
            &topk_weights,
            &layout,
        )
        .expect("dispatch");
        let rank0 = &dispatched.ranks[0];
        assert_eq!(
            rank0.recv_tokens.len(),
            1,
            "one token, one destination rank"
        );
        assert_eq!(rank0.expanded_rows.len(), 2, "two local experts, two rows");
        assert_eq!(rank0.num_expanded_tokens, 2);
        assert_eq!(rank0.num_tokens_per_expert[0], 1);
        assert_eq!(rank0.num_tokens_per_expert[1], 1);
        let recv = &rank0.recv_tokens[0];
        assert_eq!(recv.local_topk_idx, vec![0, 1]);
        assert_eq!(recv.expanded_slot, vec![0, 1]);
        for rank in &dispatched.ranks[1..] {
            assert_eq!(rank.num_expanded_tokens, 0);
            assert!(rank.expanded_rows.is_empty());
        }
        // 0.5*x + 0.5*x == x for these normal values.
        let weighted = run_weighted_experts(&dispatched, identity_expert).expect("expert");
        let combined = combine(&dispatched, &weighted, None).expect("combine");
        for (got, want) in combined.iter().zip(&x) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    #[test]
    fn expert_alignment_pads_only_between_experts() {
        // Rank 0 receives: expert 0 -> 3 rows, expert 1 -> 1 row, expert 2 -> 0,
        // expert 3 -> 5 rows, and expert 47 -> 3 rows (no other expert loaded).
        let layout = real_layout(1, 12, 4);
        let tokens = 3 + 1 + 5 + 3;
        let mut topk_idx = Vec::new();
        let mut weights = Vec::new();
        for _ in 0..3 {
            topk_idx.push(0);
            weights.push(1.0);
        }
        topk_idx.push(1);
        weights.push(1.0);
        for _ in 0..5 {
            topk_idx.push(3);
            weights.push(1.0);
        }
        for _ in 0..3 {
            topk_idx.push(47);
            weights.push(1.0);
        }
        let x: Vec<f32> = (0..tokens * HIDDEN).map(|v| v as f32).collect();
        let dispatched = dispatch(
            &x,
            &all_tokens_on_rank_zero(tokens, layout.num_ranks),
            &topk_idx,
            &weights,
            &layout,
        )
        .expect("dispatch");
        let rank0 = &dispatched.ranks[0];
        assert_eq!(rank0.num_tokens_per_expert[0], 3);
        assert_eq!(rank0.num_tokens_per_expert[1], 1);
        assert_eq!(rank0.num_tokens_per_expert[2], 0);
        assert_eq!(rank0.num_tokens_per_expert[3], 5);
        assert_eq!(rank0.num_tokens_per_expert[47], 3);
        assert_eq!(rank0.expert_offsets[0], 0);
        assert_eq!(rank0.psum_num_recv_tokens_per_expert[0], 3);
        assert_eq!(rank0.expert_offsets[1], 4);
        assert_eq!(rank0.psum_num_recv_tokens_per_expert[1], 5);
        assert_eq!(rank0.expert_offsets[2], 8);
        assert_eq!(rank0.psum_num_recv_tokens_per_expert[2], 8);
        assert_eq!(rank0.expert_offsets[3], 8);
        assert_eq!(rank0.psum_num_recv_tokens_per_expert[3], 13);
        assert_eq!(rank0.expert_offsets[47], 16);
        assert_eq!(rank0.psum_num_recv_tokens_per_expert[47], 19);
        // The last expert ends unaligned at 19: there is no trailing pad, so
        // the buffer is 19 rows, not align(19, 4) = 20.
        assert_eq!(rank0.num_expanded_tokens, 19);
        assert_eq!(rank0.x.len(), 19 * HIDDEN);
    }

    #[test]
    fn eight_sym_buffer_pointers_address_eight_rank_buffers() {
        let layout = real_layout(6, 33, 4);
        let mut rng = Rng::new(0xabcd_ef01);
        let x = random_x(&mut rng, 33, HIDDEN);
        let (topk_idx, topk_weights) = random_routing(&mut rng, 33, &layout);
        let dispatched = dispatch(
            &x,
            &all_tokens_on_rank_zero(33, layout.num_ranks),
            &topk_idx,
            &topk_weights,
            &layout,
        )
        .expect("dispatch");

        // Eight independent allocations stand in for the eight IPC-mapped
        // device buffers; their host addresses stand in for device bases.
        let row_bytes = HIDDEN * std::mem::size_of::<f32>();
        let base_offset = 256usize;
        let mut buffers: Vec<Vec<u8>> = dispatched
            .ranks
            .iter()
            .map(|rank| vec![0u8; base_offset + rank.num_expanded_tokens * row_bytes])
            .collect();
        let ptrs: Vec<u64> = buffers
            .iter()
            .map(|buffer| buffer.as_ptr() as u64)
            .collect();
        for (a, b) in ptrs.iter().zip(&ptrs[1..]) {
            assert_ne!(a, b, "rank buffers must be distinct allocations");
        }

        let region = RecvRegion {
            base_offset,
            hidden: HIDDEN,
            elem_bytes: std::mem::size_of::<f32>(),
        };
        for rank in &dispatched.ranks {
            let base = ptrs[rank.rank];
            let buffer_start = buffers[rank.rank].as_ptr() as u64;
            let buffer_end = buffer_start + buffers[rank.rank].len() as u64;
            for row in &rank.expanded_rows {
                let address = region
                    .row_addr(&ptrs, rank.rank, row.row)
                    .expect("row address");
                assert!(
                    (buffer_start..buffer_end).contains(&address),
                    "rank {} row {} address outside its own buffer",
                    rank.rank,
                    row.row
                );
                assert_eq!(
                    address,
                    base + base_offset as u64 + (row.row * row_bytes) as u64
                );
                assert_eq!(
                    region.row_offset(row.row),
                    base_offset + row.row * row_bytes
                );
                // Write the row through the address exactly as a dispatch
                // kernel would, then read it back and compare the bytes.
                let offset = (address - buffer_start) as usize;
                for (i, value) in rank.x[row.row * HIDDEN..][..HIDDEN].iter().enumerate() {
                    let bytes = value.to_le_bytes();
                    let at = offset + i * std::mem::size_of::<f32>();
                    buffers[rank.rank][at..at + std::mem::size_of::<f32>()].copy_from_slice(&bytes);
                }
                for i in 0..HIDDEN {
                    let at = offset + i * std::mem::size_of::<f32>();
                    let bytes: [u8; 4] = buffers[rank.rank][at..at + 4]
                        .try_into()
                        .expect("four bytes");
                    assert_eq!(
                        f32::from_le_bytes(bytes).to_bits(),
                        x[row.token * HIDDEN + i].to_bits(),
                        "the eight-pointer write did not preserve the row"
                    );
                }
            }
        }
    }

    #[test]
    fn the_identity_holds_on_random_input() {
        let layout = real_layout(6, 257, 4);
        let mut rng = Rng::new(0x0bad_c0de);
        let x = random_x(&mut rng, 257, HIDDEN);
        let (topk_idx, topk_weights) = random_routing(&mut rng, 257, &layout);
        let observed = identity_check(
            &layout,
            &x,
            &all_tokens_on_rank_zero(257, layout.num_ranks),
            &topk_idx,
            &topk_weights,
            mixing_expert,
            None,
        );
        eprintln!("identity max_abs_diff = {observed:e}");
    }

    #[test]
    fn the_identity_holds_when_tokens_come_from_every_rank() {
        let layout = real_layout(6, 16, 4);
        let mut rng = Rng::new(0x5eed_1234);
        let sources = vec![16usize; layout.num_ranks];
        let num_tokens = 16 * layout.num_ranks;
        let x = random_x(&mut rng, num_tokens, HIDDEN);
        let (topk_idx, topk_weights) = random_routing(&mut rng, num_tokens, &layout);
        let observed = identity_check(
            &layout,
            &x,
            &sources,
            &topk_idx,
            &topk_weights,
            mixing_expert,
            None,
        );
        // Source coordinates are rank * max_tokens_per_rank + local.
        let dispatched =
            dispatch(&x, &sources, &topk_idx, &topk_weights, &layout).expect("dispatch");
        for rank in &dispatched.ranks {
            for recv in &rank.recv_tokens {
                assert_eq!(
                    recv.src_token_global,
                    recv.src_rank * layout.max_tokens_per_rank + recv.src_local
                );
            }
            let mut sorted = rank
                .recv_tokens
                .iter()
                .map(|recv| recv.src_token_global)
                .collect::<Vec<_>>();
            let original = sorted.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, original, "receive metadata must be sorted");
        }
        eprintln!("multi-source identity max_abs_diff = {observed:e}");
    }

    #[test]
    fn the_identity_holds_with_a_shared_expert_bias() {
        let layout = real_layout(6, 129, 8);
        let mut rng = Rng::new(0xfeed_face);
        let x = random_x(&mut rng, 129, HIDDEN);
        let bias = random_bias(&mut rng, 129, HIDDEN);
        let (topk_idx, topk_weights) = random_routing(&mut rng, 129, &layout);
        let observed = identity_check(
            &layout,
            &x,
            &all_tokens_on_rank_zero(129, layout.num_ranks),
            &topk_idx,
            &topk_weights,
            mixing_expert,
            Some(&bias),
        );
        eprintln!("bias identity max_abs_diff = {observed:e}");
    }

    #[test]
    fn a_single_slot_round_trip_is_bitwise() {
        let layout = real_layout(1, 100, 100);
        let mut rng = Rng::new(0x1111_2222);
        let x = random_x(&mut rng, 100, HIDDEN);
        let (topk_idx, topk_weights) = random_routing(&mut rng, 100, &layout);
        let dispatched = dispatch(
            &x,
            &all_tokens_on_rank_zero(100, layout.num_ranks),
            &topk_idx,
            &topk_weights,
            &layout,
        )
        .expect("dispatch");
        let weighted = run_weighted_experts(&dispatched, identity_expert).expect("expert");
        let combined = combine(&dispatched, &weighted, None).expect("combine");
        // topk == 1: one term per token, weight 1.5 from the fixture generator.
        // Even with a scale, permutation must not change a single product.
        for token in 0..100 {
            for i in 0..HIDDEN {
                let got = combined[token * HIDDEN + i];
                let want = topk_weights[token] * x[token * HIDDEN + i];
                assert_eq!(got.to_bits(), want.to_bits(), "token {token} element {i}");
            }
        }

        // The plan's pure permutation identity, `unpermute(permute(x)) == x`,
        // with every weight held at one.
        let unit_weights = vec![1.0f32; 100];
        let dispatched = dispatch(
            &x,
            &all_tokens_on_rank_zero(100, layout.num_ranks),
            &topk_idx,
            &unit_weights,
            &layout,
        )
        .expect("dispatch");
        let weighted = run_weighted_experts(&dispatched, identity_expert).expect("expert");
        let round_trip = combine(&dispatched, &weighted, None).expect("combine");
        for token in 0..100 {
            for i in 0..HIDDEN {
                assert_eq!(
                    round_trip[token * HIDDEN + i].to_bits(),
                    x[token * HIDDEN + i].to_bits(),
                    "unpermute(permute(x)) changed token {token} element {i}"
                );
            }
        }
    }

    #[test]
    fn masked_slots_neither_route_nor_contribute() {
        let layout = real_layout(3, 4, 1);
        let mut rng = Rng::new(0x3333_4444);
        let x = random_x(&mut rng, 4, HIDDEN);
        // A masked slot carries a deliberately large weight: if a naive
        // implementation multiplied it in, the identity would fail loudly.
        let topk_idx = vec![
            0i64, -1, 48, // token 0: ranks 0, masked, 1
            -1, -1, 96, // token 1: rank 2 only
            -1, -1, -1, // token 2: nothing selected
            100, -1, -1, // token 3: rank 2 (expert 100 / 48 = 2)
        ];
        let topk_weights = vec![
            0.25f32, 9.0, 0.75, //
            9.0, 9.0, 1.0, //
            9.0, 9.0, 9.0, //
            1.0, 9.0, 9.0,
        ];
        let dispatched = dispatch(
            &x,
            &all_tokens_on_rank_zero(4, layout.num_ranks),
            &topk_idx,
            &topk_weights,
            &layout,
        )
        .expect("dispatch");
        let mut rows = 0usize;
        for rank in &dispatched.ranks {
            rows += rank.expanded_rows.len();
        }
        assert_eq!(rows, 4, "only the four unmasked slots produce rows");
        for rank in &dispatched.ranks {
            for row in &rank.expanded_rows {
                assert_eq!(
                    row.expert as i64,
                    topk_idx[row.token * layout.topk + row.slot]
                );
            }
        }
        // Token 2 selected nothing: it must not appear anywhere.
        assert!(dispatched
            .ranks
            .iter()
            .all(|rank| rank.expanded_rows.iter().all(|row| row.token != 2)));
        let observed = identity_check(
            &layout,
            &x,
            &all_tokens_on_rank_zero(4, layout.num_ranks),
            &topk_idx,
            &topk_weights,
            mixing_expert,
            None,
        );
        eprintln!("masked identity max_abs_diff = {observed:e}");
    }

    #[test]
    fn skewed_all_tokens_to_one_expert() {
        let layout = real_layout(1, 32, 4);
        let mut rng = Rng::new(0x5555_6666);
        let x = random_x(&mut rng, 32, HIDDEN);
        let topk_idx = vec![0i64; 32];
        let topk_weights = vec![1.0f32; 32];
        let sources = all_tokens_on_rank_zero(32, layout.num_ranks);
        let dispatched =
            dispatch(&x, &sources, &topk_idx, &topk_weights, &layout).expect("dispatch");
        let summary = load_report(&dispatched);
        print_load("all-to-one-expert", &summary);
        assert_eq!(summary.max_tokens_per_expert, 32);
        assert_eq!(summary.per_rank[0].total_rows, 32);
        assert_eq!(summary.per_rank[0].num_experts_with_load, 1);
        assert_eq!(summary.per_rank[0].max_tokens_per_expert, 32);
        assert!((summary.per_rank[0].mean_tokens_per_expert - 32.0 / 48.0).abs() < 1e-12);
        for rank in &summary.per_rank[1..] {
            assert_eq!(rank.total_rows, 0);
            assert_eq!(rank.max_tokens_per_expert, 0);
            assert_eq!(rank.mean_tokens_per_expert, 0.0);
        }
        assert!((summary.mean_tokens_per_expert - 32.0 / 384.0).abs() < 1e-12);
        // topk == 1 with weight 1: the round trip is exact.
        let weighted = run_weighted_experts(&dispatched, identity_expert).expect("expert");
        let combined = combine(&dispatched, &weighted, None).expect("combine");
        for (got, want) in combined.iter().zip(&x) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        identity_check(
            &layout,
            &x,
            &sources,
            &topk_idx,
            &topk_weights,
            mixing_expert,
            None,
        );
    }

    #[test]
    fn skewed_all_tokens_to_experts_on_one_rank() {
        let layout = real_layout(6, 48, 4);
        let mut rng = Rng::new(0x7777_8888);
        let x = random_x(&mut rng, 48, HIDDEN);
        // Every token selects the same six experts, all on rank 0: the worst
        // rank imbalance the checkpoint's top-6 can produce.
        let mut topk_idx = Vec::new();
        let mut topk_weights = Vec::new();
        for _ in 0..48 {
            for expert in 0..6i64 {
                topk_idx.push(expert);
                topk_weights.push(1.0 / 6.0);
            }
        }
        let sources = all_tokens_on_rank_zero(48, layout.num_ranks);
        let dispatched =
            dispatch(&x, &sources, &topk_idx, &topk_weights, &layout).expect("dispatch");
        let summary = load_report(&dispatched);
        print_load("all-to-one-rank", &summary);
        assert_eq!(summary.per_rank[0].total_rows, 48 * 6);
        assert_eq!(summary.per_rank[0].num_experts_with_load, 6);
        assert_eq!(summary.per_rank[0].max_tokens_per_expert, 48);
        assert!((summary.per_rank[0].mean_tokens_per_expert - 6.0).abs() < 1e-12);
        for rank in &summary.per_rank[1..] {
            assert_eq!(rank.total_rows, 0);
            assert_eq!(rank.max_tokens_per_expert, 0);
        }
        assert_eq!(summary.max_tokens_per_expert, 48);
        assert!((summary.mean_tokens_per_expert - 288.0 / 384.0).abs() < 1e-12);
        identity_check(
            &layout,
            &x,
            &sources,
            &topk_idx,
            &topk_weights,
            mixing_expert,
            None,
        );
    }

    #[test]
    fn skewed_one_token_spans_all_eight_ranks() {
        // The checkpoint's top-6 can span at most six ranks, so the "all eight
        // ranks" shape uses one expert per rank and topk == 8. This is the
        // transport edge the real checkpoint cannot reach; the next test is
        // its topk == 6 counterpart.
        let layout = small_layout(8, 8, 8, 4, 1);
        let mut rng = Rng::new(0x9999_aaaa);
        let x = random_x(&mut rng, 1, 4);
        let topk_idx: Vec<i64> = (0..8).collect();
        let topk_weights = vec![1.0f32 / 8.0; 8];
        let sources = all_tokens_on_rank_zero(1, layout.num_ranks);
        let dispatched =
            dispatch(&x, &sources, &topk_idx, &topk_weights, &layout).expect("dispatch");
        let summary = load_report(&dispatched);
        print_load("one-token-all-eight-ranks", &summary);
        assert_eq!(summary.max_tokens_per_expert, 1);
        assert!((summary.mean_tokens_per_expert - 1.0).abs() < 1e-12);
        for rank in &summary.per_rank {
            assert_eq!(rank.total_rows, 1);
            assert_eq!(rank.max_tokens_per_expert, 1);
            assert_eq!(rank.mean_tokens_per_expert, 1.0);
        }
        identity_check(
            &layout,
            &x,
            &sources,
            &topk_idx,
            &topk_weights,
            mixing_expert,
            None,
        );
    }

    #[test]
    fn skewed_one_token_spans_six_real_ranks_at_topk_six() {
        let layout = real_layout(6, 1, 1);
        let mut rng = Rng::new(0xbbbb_cccc);
        let x = random_x(&mut rng, 1, HIDDEN);
        // One expert on each of ranks 0..5; ranks 6 and 7 stay idle.
        let topk_idx = vec![0i64, 48, 96, 144, 192, 240];
        let topk_weights = vec![1.0f32 / 6.0; 6];
        let sources = all_tokens_on_rank_zero(1, layout.num_ranks);
        let dispatched =
            dispatch(&x, &sources, &topk_idx, &topk_weights, &layout).expect("dispatch");
        let summary = load_report(&dispatched);
        print_load("one-token-six-real-ranks", &summary);
        assert_eq!(summary.max_tokens_per_expert, 1);
        assert!((summary.mean_tokens_per_expert - 6.0 / 384.0).abs() < 1e-12);
        for rank in &summary.per_rank[..6] {
            assert_eq!(rank.total_rows, 1);
            assert!((rank.mean_tokens_per_expert - 1.0 / 48.0).abs() < 1e-12);
        }
        for rank in &summary.per_rank[6..] {
            assert_eq!(rank.total_rows, 0);
        }
        identity_check(
            &layout,
            &x,
            &sources,
            &topk_idx,
            &topk_weights,
            mixing_expert,
            None,
        );
    }

    #[test]
    fn skewed_eight_tokens_one_per_rank() {
        // Eight tokens ("k tokens" with k = the number of ranks), each with a
        // top-k of one, one distinct expert per rank: a perfect permutation.
        let layout = small_layout(8, 8, 1, 4, 8);
        let mut rng = Rng::new(0xdddd_eeee);
        let x = random_x(&mut rng, 8, 4);
        let topk_idx: Vec<i64> = (0..8).collect();
        let topk_weights = vec![1.0f32; 8];
        let sources = all_tokens_on_rank_zero(8, layout.num_ranks);
        let dispatched =
            dispatch(&x, &sources, &topk_idx, &topk_weights, &layout).expect("dispatch");
        let summary = load_report(&dispatched);
        print_load("eight-tokens-one-per-rank", &summary);
        assert_eq!(summary.max_tokens_per_expert, 1);
        assert!((summary.mean_tokens_per_expert - 1.0).abs() < 1e-12);
        for rank in &summary.per_rank {
            assert_eq!(rank.total_rows, 1);
            assert_eq!(rank.max_tokens_per_expert, 1);
            assert_eq!(rank.mean_tokens_per_expert, 1.0);
        }
        let weighted = run_weighted_experts(&dispatched, identity_expert).expect("expert");
        let combined = combine(&dispatched, &weighted, None).expect("combine");
        for (got, want) in combined.iter().zip(&x) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        identity_check(
            &layout,
            &x,
            &sources,
            &topk_idx,
            &topk_weights,
            mixing_expert,
            None,
        );
    }

    #[test]
    fn skewed_single_token_with_topk_one() {
        let layout = real_layout(1, 1, 1);
        let mut rng = Rng::new(0xffff_0001);
        let x = random_x(&mut rng, 1, HIDDEN);
        let topk_idx = vec![100i64]; // expert 100 is on rank 2
        let topk_weights = vec![1.0f32];
        let sources = all_tokens_on_rank_zero(1, layout.num_ranks);
        let dispatched =
            dispatch(&x, &sources, &topk_idx, &topk_weights, &layout).expect("dispatch");
        let summary = load_report(&dispatched);
        print_load("single-token-topk-one", &summary);
        assert_eq!(summary.max_tokens_per_expert, 1);
        assert!((summary.mean_tokens_per_expert - 1.0 / 384.0).abs() < 1e-12);
        assert_eq!(summary.per_rank[2].total_rows, 1);
        assert!((summary.per_rank[2].mean_tokens_per_expert - 1.0 / 48.0).abs() < 1e-12);
        for (rank_index, rank) in summary.per_rank.iter().enumerate() {
            if rank_index != 2 {
                assert_eq!(rank.total_rows, 0);
            }
        }
        let weighted = run_weighted_experts(&dispatched, identity_expert).expect("expert");
        let combined = combine(&dispatched, &weighted, None).expect("combine");
        for (got, want) in combined.iter().zip(&x) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        identity_check(
            &layout,
            &x,
            &sources,
            &topk_idx,
            &topk_weights,
            mixing_expert,
            None,
        );
    }

    #[test]
    fn empty_dispatch_is_empty() {
        let layout = real_layout(6, 1, 1);
        let sources = vec![0usize; layout.num_ranks];
        let dispatched = dispatch(&[], &sources, &[], &[], &layout).expect("dispatch");
        assert_eq!(dispatched.num_tokens, 0);
        assert!(dispatched
            .ranks
            .iter()
            .all(|rank| rank.num_expanded_tokens == 0));
        let combined =
            combine(&dispatched, &vec![Vec::new(); layout.num_ranks], None).expect("combine");
        assert!(combined.is_empty());
    }

    #[test]
    fn the_identity_comparator_rejects_a_dropped_row() {
        // The comparator must not be vacuous: removing one token's only term
        // has to fail. This is the permanent counterpart of the manual red
        // proof that drops the last token inside dispatch.
        let layout = real_layout(6, 17, 4);
        let mut rng = Rng::new(0x1234_abcd);
        let x = random_x(&mut rng, 17, HIDDEN);
        let (topk_idx, topk_weights) = random_routing(&mut rng, 17, &layout);
        let sources = all_tokens_on_rank_zero(17, layout.num_ranks);
        let dispatched =
            dispatch(&x, &sources, &topk_idx, &topk_weights, &layout).expect("dispatch");
        let reference = moe_reference(&x, &topk_idx, &topk_weights, &layout, mixing_expert, None)
            .expect("reference");
        let mut weighted = run_weighted_experts(&dispatched, mixing_expert).expect("expert");
        // Drop the contribution of the last valid row.
        let last_rank = weighted.len() - 1;
        let last_row = dispatched.ranks[last_rank]
            .expanded_rows
            .last()
            .expect("fixture produced at least one row")
            .row;
        for value in &mut weighted[last_rank][last_row * HIDDEN..(last_row + 1) * HIDDEN] {
            *value = 0.0;
        }
        let sabotaged = combine(&dispatched, &weighted, None).expect("combine");
        assert!(
            close_enough(&sabotaged, &reference, IDENTITY_ABS_TOL, IDENTITY_REL_TOL).is_err(),
            "a dropped contribution must be detected"
        );
        // The same comparison on the unsabotaged data passes.
        let correct = run_weighted_experts(&dispatched, mixing_expert).expect("expert");
        let correct = combine(&dispatched, &correct, None).expect("combine");
        close_enough(&correct, &reference, IDENTITY_ABS_TOL, IDENTITY_REL_TOL)
            .expect("the unsabotaged identity must pass");
    }

    #[test]
    fn the_identity_comparator_rejects_a_double_counted_bias() {
        let layout = real_layout(6, 17, 4);
        let mut rng = Rng::new(0x4321_dcba);
        let x = random_x(&mut rng, 17, HIDDEN);
        let bias = random_bias(&mut rng, 17, HIDDEN);
        let (topk_idx, topk_weights) = random_routing(&mut rng, 17, &layout);
        let sources = all_tokens_on_rank_zero(17, layout.num_ranks);
        let dispatched =
            dispatch(&x, &sources, &topk_idx, &topk_weights, &layout).expect("dispatch");
        let weighted = run_weighted_experts(&dispatched, mixing_expert).expect("expert");
        let once = combine(&dispatched, &weighted, Some(&bias)).expect("combine");
        let reference = moe_reference(
            &x,
            &topk_idx,
            &topk_weights,
            &layout,
            mixing_expert,
            Some(&bias),
        )
        .expect("reference");
        close_enough(&once, &reference, IDENTITY_ABS_TOL, IDENTITY_REL_TOL)
            .expect("bias added once must pass");
        let twice: Vec<f32> = once.iter().zip(&bias).map(|(v, b)| v + b).collect();
        assert!(
            close_enough(&twice, &reference, IDENTITY_ABS_TOL, IDENTITY_REL_TOL).is_err(),
            "a twice-added bias must be detected"
        );
    }
}
