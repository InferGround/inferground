//! The eight-card **sharded routed-expert step**.
//!
//! The single-card device body (`forward_device.rs::mlp_device`) computes every
//! routed expert of the layer locally, in router slot order. This module is the
//! eight-card twin of that step: it keeps the router selection global (the router
//! itself stays replicated in this revision), splits the selected cells by the one
//! [`ExpertSplitPlan`] owner table, moves each cell's activation to the owner card
//! through the landed symmetric four-slot data plane ([`hy4f_kernels::sym`]) or
//! the per-segment fallback, has each card compute **only its own cells** with the
//! same kernels the single-card path uses (`grouped_gemm` `Plain` +
//! `moe::swiglu_mul`), and combines the per-cell output rows back into the home
//! card's accumulator **in router slot order**. The accumulation order and the
//! per-cell kernels are the single-card ones, so the combined f64 accumulator is
//! the same value the local walk produces; the step is a refinement of the 5e-3
//! equivalence gate, not a new approximation.
//!
//! Three facts this module owns, each judgeable without a card:
//!
//!   * the **partition**: every `(token, slot)` cell of the layer lands on exactly
//!     one owner card and one receiver row, and the combine list is a permutation
//!     of the dispatch list (no drop, no duplicate);
//!   * the **accumulation order**: the home card's combine walk visits slots in
//!     ascending order, so a software replay of the segment list reproduces the
//!     single-card accumulator exactly;
//!   * the **named refusal**: a sharded round that cannot come up (no CUDA build, no
//!     card set, peer access refused by policy) says so by name, never through a
//!     fabricated row.
//!
//! What this revision deliberately does **not** shard: the attention half, the
//! dense layers and the shared expert stay replicated on the home card (the
//! DP-attention device half is G-P5B-15, a separate gate). The line this module
//! emits names that scope.

use hy4f_kernels::act_quant;
use hy4f_kernels::fp8_layout::{self, Fp8ScaleFmt};
use hy4f_kernels::grouped_gemm::{self, GroupedGemmKind};
use hy4f_kernels::sym::{self, SymSeg, SymSlotTable};
use hy4f_kernels::{
    can_access_peer, clear_latched, d2d_async, d2d_sync, device_count, enable_peer_access, set_device,
    DeviceBuf, Event, Stream,
};

use crate::ep8::{
    ExpertSplitPlan, WireDtype, WirePlan, EP8_EXPERTS_PER_LAYER, EP8_HIDDEN, EP8_LAYERS,
    EP8_PER_CARD_EXPERTS,
};
#[path = "ep8_weight_cache.rs"]
mod weight_cache;
#[path = "ep8_card_workers.rs"]
mod card_workers;
#[path = "r4_card_owners.rs"]
pub(crate) mod r4_card_owners;
pub use card_workers::OwnedExpertWorkers;
#[cfg(all(test, target_os = "linux", hy4f_internal))]
#[path = "r4_local_bank_device_tests.rs"]
mod r4_local_bank_device_tests;
#[path = "r4_local_slots.rs"]
pub(crate) mod r4_local_slots;
#[path = "r4_payload_workers.rs"]
mod r4_payload_workers;
pub use r4_payload_workers::DevicePayloadWorkers;
use weight_cache::{WeightCache, WeightKey};
pub(crate) use weight_cache::reuse_round;
use crate::w8a8;
use crate::{Error, Result, ROUTED_TOP_K};

/// Named reason the sharded step has no CUDA build behind it.
pub const REASON_NO_CUDA: &str = "no-cuda-build";
/// Named reason the requested card set is not present.
pub const REASON_NO_CARDS: &str = "cards-unavailable";
/// Named reason a device measurement failed.
pub const REASON_NO_MEASURE: &str = "device-measure-failed";
/// The tensor suffix of an FP8 block scale, kept in step with the loader's own
/// constant (this is a literal of the checkpoint format, not a second registry).
const SCALE_SUFFIX: &str = crate::weights::SCALE_SUFFIX;

/// Which GEMM the sharded expert step runs for its per-cell FP8 projections.
///
/// The single-card reference runs its routed experts through
/// [`crate::forward_device`]'s switch-selected GEMM, so the eight-card twin has to
/// make the same choice or the two arms are not arm-vs-arm. `F32` is the old
/// `grouped_gemm` `Plain` call (bit-for-bit the behaviour before the w8a8 arm); `Mma` is the
/// block-scaled w8a8 entry the single-card path uses when `HY4F_W8A8_GEMM=1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertGemmArm {
    /// `grouped_gemm` `Plain` with the f32 activation (the path before the w8a8 arm).
    F32,
    /// The block-scaled `mma` entry: quantise the one activation row to e4m3 + 1x128 scales
    /// and let the kernel fold one `s_a * s_w` per 128-K block.
    Mma,
}

/// Resolve the sharded expert step's GEMM from the process w8a8 switches.
///
/// The sharded step has no quantise->dequantise bridge (the bridge is a host
/// round trip on the single-card path), so the bridge arm is refused by name instead
/// of silently computing the experts in f32. A switch-off or block-scaled `mma` process is
/// accepted; the `mma` arm is the one the w8a8 baseline certifies.
pub fn expert_gemm_arm(switches: w8a8::W8a8Switches) -> Result<ExpertGemmArm> {
    if switches.gemm == w8a8::GemmArm::Mma {
        return Ok(ExpertGemmArm::Mma);
    }
    if switches.quantises() {
        return Err(Error::new(
            "ep8-moe: the sharded expert step has no quantise->dequantise bridge; \
             HY4F_W8A8=1 with HY4F_W8A8_GEMM=0 is refused by name (run HY4F_W8A8=0 or \
             HY4F_W8A8_GEMM=1) instead of silently computing the experts in f32",
        ));
    }
    Ok(ExpertGemmArm::F32)
}

/// One `(token, slot)` routed cell and the card that owns its expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cell {
    pub token: u32,
    pub slot: u8,
    pub expert: u16,
    pub card: u8,
}

/// One combine term: the owner card's output row for `(token, slot)` and the home
/// card's destination row, in the order the home accumulates them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CombineRow {
    pub token: u32,
    pub slot: u8,
    pub expert: u16,
    pub card: u8,
    /// Row index inside the owner card's `oh` slot (mirrors its receive row).
    pub src_row: u32,
    /// Row index inside the home card's `comb` slot.
    pub dst_row: u32,
}

/// The one-layer partition and its dispatch/combine segment lists.
///
/// Built from [`ExpertSplitPlan::build_uniform`] (the single owner table) and
/// [`WirePlan`] (the one segment generator); this module never re-derives an owner.
#[derive(Debug, Clone)]
pub struct MoeShardPlan {
    cards: u32,
    /// The EP8 plan layer ordinal: the index into the owner/wire plane, which
    /// spans only the routed-expert layers (`EP8_LAYERS`).
    layer: u32,
    /// The checkpoint trunk layer whose `model.layers.<l>.mlp.experts.<e>.*`
    /// tensors the owned-only compute reads. It equals `layer` for a synthetic
    /// plan built without a trunk schedule; a real trunk pass sets it to the
    /// sparse layer id (dense layers have no routed-expert tensor at all).
    tensor_layer: u32,
    n_tok: u32,
    k: u32,
    hidden: u32,
    owners: Vec<u8>,
    picked: Vec<u32>,
    wts: Vec<f32>,
    /// `cells[card]`: the rows that card receives, in receiver-row order.
    cells: Vec<Vec<Cell>>,
    /// `combine[home]`: the home card's accumulation walk, `(token, slot)` ascending.
    combine: Vec<Vec<CombineRow>>,
    dispatch_segs: Vec<SymSeg>,
    combine_segs: Vec<SymSeg>,
    /// The partition of every routed cell, indexed by `(token * k + slot)`.
    cell_meta: Vec<CellMeta>,
    hidden_rows: Vec<u32>,
    recv_rows: Vec<u32>,
    comb_rows: Vec<u32>,
}

/// One routed cell's placement: home card, owner card, and the byte offsets of its
/// hidden (source) and receive (destination) rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CellMeta {
    token: u32,
    slot: u8,
    expert: u16,
    home: u8,
    dest: u8,
    hidden_off: u64,
    recv_off: u64,
}

impl MoeShardPlan {
    /// Build the partition from the global router selection and the token owners.
    ///
    /// `picked[t * k + s]` is the expert id of slot `s` of token `t`; `wts` is the
    /// matching f32 gate; `owners[t]` is the home card of token `t`. Every id must
    /// be a real expert of the layer, so the same contract the single-card path
    /// enforces through `check_router_selection` applies here.
    pub fn build(
        cards: u32,
        layer: u32,
        n_tok: u32,
        picked: &[u32],
        wts: &[f32],
        owners: &[u8],
    ) -> Result<Self> {
        if cards < 2 {
            return Err(Error::new(format!(
                "ep8-moe: a sharded step needs at least two cards, got {cards}"
            )));
        }
        if n_tok == 0 {
            return Err(Error::new("ep8-moe: a round with no token has no cell to route"));
        }
        let k = ROUTED_TOP_K as u32;
        if picked.len() != (n_tok * k) as usize || wts.len() != picked.len() {
            return Err(Error::new(format!(
                "ep8-moe: the router selection is {} id(s) / {} weight(s), the [{n_tok}, {k}] \
                 contract needs {}",
                picked.len(),
                wts.len(),
                n_tok * k
            )));
        }
        if owners.len() != n_tok as usize {
            return Err(Error::new(format!(
                "ep8-moe: {} token owner(s) for {n_tok} token(s)",
                owners.len()
            )));
        }
        if owners.iter().any(|o| *o as u32 >= cards) {
            return Err(Error::new(format!(
                "ep8-moe: a token owner is outside 0..{cards}"
            )));
        }
        for (i, e) in picked.iter().enumerate() {
            if *e >= EP8_EXPERTS_PER_LAYER {
                return Err(Error::new(format!(
                    "ep8-moe: the router selection cell {i} names expert {e}, outside \
                     0..{EP8_EXPERTS_PER_LAYER}"
                )));
            }
        }
        // The owner table is the real per-layer table (77 layers), so the lookup is
        // valid for the caller's layer id; the uniform rule is layer-invariant.
        let split = ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, EP8_LAYERS, cards as u8)
            .map_err(|e| Error::new(format!("ep8-moe: expert split: {e}")))?;
        let selected: Vec<i32> = picked.iter().map(|e| *e as i32).collect();
        let wire = WirePlan::build(
            &split,
            layer,
            &selected,
            owners,
            n_tok as usize,
            k,
            WireDtype::Fp8E4M3,
            None,
        )
        .map_err(|e| Error::new(format!("ep8-moe: wire plan: {e}")))?;

        // The MoE payload is the f32 activation row the single-card step feeds its
        // first GEMM (`h3`): the trunk hidden width, one row per `(token, slot)`.
        let hidden = EP8_HIDDEN as u32;
        let row_bytes = hidden as u64 * 4;
        let index = |token: u32, slot: u8| (token * k + slot as u32) as usize;
        let cells_count = (n_tok * k) as usize;

        // The hidden row each dispatch segment moves, indexed inside the home
        // card's own cell list (home, destination, token, slot order).
        let mut cell_meta = vec![
            CellMeta {
                token: 0,
                slot: 0,
                expert: 0,
                home: 0,
                dest: 0,
                hidden_off: 0,
                recv_off: 0,
            };
            cells_count
        ];
        let mut hidden_rows = vec![0u32; cards as usize];
        for (home, hidden_count) in hidden_rows.iter_mut().enumerate() {
            for dest in 0..cards as usize {
                for seg in &wire.dispatch[home][dest] {
                    let i = index(seg.token, seg.slot);
                    let hidden_off = *hidden_count as u64 * row_bytes;
                    *hidden_count += 1;
                    cell_meta[i] = CellMeta {
                        token: seg.token,
                        slot: seg.slot,
                        expert: seg.expert,
                        home: home as u8,
                        dest: dest as u8,
                        hidden_off,
                        recv_off: 0,
                    };
                }
            }
        }

        let mut recv_rows = vec![0u32; cards as usize];
        let mut cells: Vec<Vec<Cell>> = vec![Vec::new(); cards as usize];
        for dest in 0..cards as usize {
            for home in 0..cards as usize {
                for seg in &wire.dispatch[home][dest] {
                    let i = index(seg.token, seg.slot);
                    let recv_off = recv_rows[dest] as u64 * row_bytes;
                    recv_rows[dest] += 1;
                    cell_meta[i].recv_off = recv_off;
                    cells[dest].push(Cell {
                        token: seg.token,
                        slot: seg.slot,
                        expert: seg.expert,
                        card: dest as u8,
                    });
                }
            }
        }
        let mut recv_row_of = vec![0u32; cells_count];
        for m in &cell_meta {
            recv_row_of[index(m.token, m.slot)] = (m.recv_off / row_bytes) as u32;
        }

        // The home's accumulation walk: token ascending, slot ascending inside each
        // token. The source row comes from the dispatch-side assignment, so the
        // combine list cannot drift from the receive layout.
        let mut combine: Vec<Vec<CombineRow>> = vec![Vec::new(); cards as usize];
        let mut comb_rows = vec![0u32; cards as usize];
        for (t, home) in owners.iter().enumerate() {
            let home = *home as usize;
            for s in 0..k {
                let i = index(t as u32, s as u8);
                let dest = split.owner(layer, picked[i]);
                combine[home].push(CombineRow {
                    token: t as u32,
                    slot: s as u8,
                    expert: picked[i] as u16,
                    card: dest,
                    src_row: recv_row_of[i],
                    dst_row: comb_rows[home],
                });
                comb_rows[home] += 1;
            }
        }

        let mut dispatch_segs = Vec::with_capacity(cells_count);
        for home in 0..cards as usize {
            for dest in 0..cards as usize {
                for seg in &wire.dispatch[home][dest] {
                    let i = index(seg.token, seg.slot);
                    dispatch_segs.push(SymSeg::dispatch(
                        home as i32,
                        cell_meta[i].hidden_off,
                        dest as i32,
                        cell_meta[i].recv_off,
                        row_bytes,
                    ));
                }
            }
        }
        let mut combine_segs = Vec::with_capacity(cells_count);
        for (home, rows) in combine.iter().enumerate() {
            for row in rows {
                combine_segs.push(SymSeg::combine(
                    row.card as i32,
                    row.src_row as u64 * row_bytes,
                    home as i32,
                    row.dst_row as u64 * row_bytes,
                    row_bytes,
                ));
            }
        }

        let plan = Self {
            cards,
            layer,
            tensor_layer: layer,
            n_tok,
            k,
            hidden,
            owners: owners.to_vec(),
            picked: picked.to_vec(),
            wts: wts.to_vec(),
            cells,
            combine,
            dispatch_segs,
            combine_segs,
            cell_meta,
            hidden_rows,
            recv_rows,
            comb_rows,
        };
        plan.check()?;
        Ok(plan)
    }

    /// The hidden width of one MoE activation row carried on the wire.
    pub fn hidden(&self) -> u32 {
        self.hidden
    }

    pub fn cards(&self) -> u32 {
        self.cards
    }

    pub fn layer(&self) -> u32 {
        self.layer
    }

    /// The checkpoint trunk layer whose routed-expert tensors this round reads.
    ///
    /// This is deliberately a second number, not a restatement of [`Self::layer`]:
    /// the EP8 plan ordinal indexes the owner/wire plane (`0..EP8_LAYERS`), while
    /// the checkpoint names layers by their trunk id, and the dense trunk layers
    /// carry no routed expert at all. Conflating the two is what made the first
    /// eight-card lease request `model.layers.0.mlp.experts.*` (layer 0 is dense).
    pub fn tensor_layer(&self) -> u32 {
        self.tensor_layer
    }

    /// Set the checkpoint trunk layer this plan's owned-only compute reads.
    ///
    /// Used by the eager trunk pass, which only knows the trunk layer id after it
    /// has derived the EP8 ordinal from the sparse-layer schedule.
    pub fn with_tensor_layer(mut self, tensor_layer: u32) -> Self {
        self.tensor_layer = tensor_layer;
        self
    }

    pub fn n_tok(&self) -> u32 {
        self.n_tok
    }

    pub fn k(&self) -> u32 {
        self.k
    }

    /// Bytes of one routed cell row.
    pub fn row_bytes(&self) -> u64 {
        self.hidden as u64 * 4
    }

    /// The rows this card receives.
    pub fn cells(&self, card: u32) -> &[Cell] {
        &self.cells[card as usize]
    }

    /// The home card's accumulation walk, in the order it accumulates.
    pub fn combine_rows(&self, home: u32) -> &[CombineRow] {
        &self.combine[home as usize]
    }

    pub fn dispatch_segments(&self) -> &[SymSeg] {
        &self.dispatch_segs
    }

    pub fn combine_segments(&self) -> &[SymSeg] {
        &self.combine_segs
    }

    /// Byte offset of `(token, slot)`'s row inside its home card's `hidden` slot.
    pub fn hidden_offset(&self, token: u32, slot: u8) -> u64 {
        self.cell_meta[(token * self.k + slot as u32) as usize].hidden_off
    }

    pub fn hidden_rows(&self, card: u32) -> u32 {
        self.hidden_rows[card as usize]
    }

    pub fn recv_rows(&self, card: u32) -> u32 {
        self.recv_rows[card as usize]
    }

    pub fn comb_rows(&self, card: u32) -> u32 {
        self.comb_rows[card as usize]
    }

    /// Distinct experts of this layer's selection that `card` must compute. A card
    /// that owns none of the eight selected experts computes zero rows (the data
    /// plane's zero-slot destination), which is legal and is reported.
    pub fn selected_experts_per_card(&self) -> Vec<u32> {
        let mut out = vec![0u32; self.cards as usize];
        for (card, rows) in self.cells.iter().enumerate() {
            let mut seen: Vec<u16> = Vec::new();
            for c in rows {
                if !seen.contains(&c.expert) {
                    seen.push(c.expert);
                }
            }
            out[card] = seen.len() as u32;
        }
        out
    }

    /// The per-cell partition invariant: every `(token, slot)` appears exactly once
    /// on the receive side and exactly once on the combine side, an owner card only
    /// receives experts it owns, the home walk is slot-ascending, and the segment
    /// legs match the four-slot contract.
    pub fn check(&self) -> Result<()> {
        let table = SymSlotTable::new(self.cards)
            .map_err(|e| Error::new(format!("ep8-moe: slot table: {e}")))?;
        table
            .check_size()
            .map_err(|e| Error::new(format!("ep8-moe: table bytes: {e}")))?;
        for seg in self.dispatch_segs.iter().chain(self.combine_segs.iter()) {
            seg.validate(&table)
                .map_err(|e| Error::new(format!("ep8-moe: segment: {e}")))?;
        }
        let split = ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, EP8_LAYERS, self.cards as u8)
            .map_err(|e| Error::new(format!("ep8-moe: expert split: {e}")))?;
        let mut seen = vec![0u8; (self.n_tok * self.k) as usize];
        for (card, rows) in self.cells.iter().enumerate() {
            for c in rows {
                let i = (c.token * self.k + c.slot as u32) as usize;
                seen[i] += 1;
                if split.owner(self.layer, c.expert as u32) != card as u8 {
                    return Err(Error::new(format!(
                        "ep8-moe: card {card} received expert {} which the owner table gives to \
                         another card",
                        c.expert
                    )));
                }
            }
        }
        if seen.iter().any(|n| *n != 1) {
            return Err(Error::new(
                "ep8-moe: the receive partition is not a permutation of the routed cells",
            ));
        }
        let mut combined = vec![0u8; (self.n_tok * self.k) as usize];
        for rows in &self.combine {
            for r in rows {
                let i = (r.token * self.k + r.slot as u32) as usize;
                combined[i] += 1;
            }
        }
        if combined.iter().any(|n| *n != 1) {
            return Err(Error::new(
                "ep8-moe: the combine walk is not a permutation of the routed cells",
            ));
        }
        for (home, rows) in self.combine.iter().enumerate() {
            let tokens = self.owners.iter().filter(|o| **o as usize == home).count();
            let want = tokens as u32 * self.k;
            if rows.len() as u32 != want {
                return Err(Error::new(format!(
                    "ep8-moe: home card {home} accumulates {} term(s), its {tokens} owned token(s) \
                     need {want}",
                    rows.len()
                )));
            }
            let mut prev: Option<(u32, u8)> = None;
            for r in rows {
                if let Some((t, s)) = prev {
                    if (r.token, r.slot) <= (t, s) {
                        return Err(Error::new(format!(
                            "ep8-moe: home card {home}'s combine walk is not in ascending \
                             (token, slot) order"
                        )));
                    }
                }
                prev = Some((r.token, r.slot));
            }
        }
        Ok(())
    }

    /// Software replay of the home accumulation: the same f64 accumulator walk
    /// (`accumulate_scaled` over the per-cell f32 rows, in slot order) narrowed once
    /// to f32, exactly the composition the single-card `mlp_device` runs.
    ///
    /// `per_cell[card][row]` is the owner card's f32 output for its receive row
    /// `row`; the result is indexed by token.
    pub fn replay_combine(&self, per_cell: &[Vec<Vec<f32>>]) -> Result<Vec<Vec<f32>>> {
        if per_cell.len() != self.cards as usize {
            return Err(Error::new(format!(
                "ep8-moe: {} card row lists for {} cards",
                per_cell.len(),
                self.cards
            )));
        }
        let hidden = self.hidden as usize;
        let mut acc = vec![vec![0f64; hidden]; self.n_tok as usize];
        for rows in &self.combine {
            for r in rows {
                let card = r.card as usize;
                let row = per_cell
                    .get(card)
                    .and_then(|v| v.get(r.src_row as usize))
                    .ok_or_else(|| {
                        Error::new(format!(
                            "ep8-moe: the replay has no row {} for card {card}",
                            r.src_row
                        ))
                    })?;
                if row.len() != hidden {
                    return Err(Error::new(format!(
                        "ep8-moe: card {card} row {} is {} wide, the hidden contract is {hidden}",
                        r.src_row,
                        row.len()
                    )));
                }
                let wi = (r.token * self.k + r.slot as u32) as usize;
                let w = self.wts[wi] as f64;
                for (o, v) in acc[r.token as usize].iter_mut().zip(row.iter()) {
                    *o += w * (*v as f64);
                }
            }
        }
        Ok(acc
            .into_iter()
            .map(|row| row.into_iter().map(|v| v as f32).collect())
            .collect())
    }

    /// The sequence of `(slot, owner card, receive row)` a token's home card walks.
    pub fn token_walk(&self, token: u32) -> Vec<(u8, u8, u32)> {
        let home = self.owners[token as usize] as usize;
        self.combine[home]
            .iter()
            .filter(|r| r.token == token)
            .map(|r| (r.slot, r.card, r.src_row))
            .collect()
    }

    pub fn picked(&self) -> &[u32] {
        &self.picked
    }

    pub fn wts(&self) -> &[f32] {
        &self.wts
    }

    pub fn owners(&self) -> &[u8] {
        &self.owners
    }
}

/// One card's expert compute: it receives its dispatched rows and writes one
/// output row per received row, in the same order.
///
/// The device implementation ([`OwnedExpertCompute`]) is the real `grouped_gemm` +
/// `swiglu_mul` path; a host implementation can be used by a caller that wants to
/// exercise the partition without a card.
pub struct CardRound<'a> {
    pub card: u8,
    pub cells: &'a [Cell],
    pub recv: &'a DeviceBuf,
    pub output: &'a mut DeviceBuf,
}

pub trait CardExpertCompute {
    /// Compute every received row of `recv` into `oh` on `card`.
    fn compute(
        &mut self,
        card: u8,
        layer: u32,
        cells: &[Cell],
        recv: &DeviceBuf,
        oh: &mut DeviceBuf,
        hidden: u32,
    ) -> Result<()>;

    /// Control implementations may broadcast all cards before collecting replies.
    fn compute_all(&mut self, layer: u32, rounds: &mut [CardRound<'_>], hidden: u32) -> Result<()> {
        for round in rounds {
            set_device(round.card as i32)?;
            self.compute(round.card, layer, round.cells, round.recv, round.output, hidden)?;
        }
        Ok(())
    }
}

/// The per-card device buffers one sharded round needs. The four named slots are
/// the symmetric table's contract; the `_d2d` twins let the fallback and the
/// symmetric path write to distinct memory so they can be compared.
struct CardBufs {
    hidden: DeviceBuf,
    recv: DeviceBuf,
    recv_d2d: DeviceBuf,
    oh: DeviceBuf,
    comb: DeviceBuf,
    comb_d2d: DeviceBuf,
    table: DeviceBuf,
}

/// The first byte at which two buffers disagree, named as
/// `<direction>:card<C>:byte<B>` (or `:len<a>vs<b>` when the lengths differ).
///
/// `None` only when the two buffers are byte-identical, which is what makes a
/// `bitwise` claim in [`MoeShardReport::line`] a comparison result rather than an
/// assumption. The direction names the four-slot leg the bytes came from.
pub(crate) fn first_byte_diff(direction: &str, card: usize, a: &[u8], b: &[u8]) -> Option<String> {
    if a.len() != b.len() {
        return Some(format!("{direction}:card{card}:len{}vs{}", a.len(), b.len()));
    }
    a.iter()
        .zip(b.iter())
        .position(|(x, y)| x != y)
        .map(|off| format!("{direction}:card{card}:byte{off}"))
}

/// The measured outcome of one sharded round.
#[derive(Debug, Clone)]
pub struct MoeShardReport {
    pub cards: u32,
    /// The EP8 plan layer ordinal the owner/wire plane was built for.
    pub layer: u32,
    /// The checkpoint trunk layer the owned-only compute read its expert tensors
    /// from (the sparse layer id). It differs from `layer` whenever the trunk has
    /// dense layers below the sparse one.
    pub trunk_layer: u32,
    pub n_tok: u32,
    pub cells: usize,
    pub recv_rows: u32,
    /// `Some(true)` when the symmetric path ran and agreed byte for byte with the
    /// per-segment fallback; `Some(false)` when both ran and disagreed;
    /// `None` when peer access was unavailable and only the fallback could run.
    pub sym_vs_d2d_bitwise: Option<bool>,
    /// The first byte the two paths disagreed on, as
    /// `<direction>:card<C>:byte<B>`. `None` when they agreed or the comparison
    /// did not run.
    pub sym_first_diff: Option<String>,
    /// The combine rows read back per home card.
    pub comb_rows: Vec<u32>,
    /// `sym` when the batched path ran, `d2d` otherwise. Never silent.
    pub peer: &'static str,
    /// The symmetric launch's own error, when it failed and the round degraded to
    /// the per-segment path. Observation only.
    pub sym_note: Option<String>,
    /// Whether the run's attention stage gate was load bearing. `false` unless
    /// the forward's own gate witness said otherwise, so the round line cannot
    /// over-claim. This is the gate half only; `attention=` stays the placement
    /// scope, which is `replicated` while the KV arena is process-wide.
    pub attention_gate_owned: bool,
}

impl MoeShardReport {
    /// The `hy4f-p5b-moe-shard` line: this revision's own evidence surface.
    ///
    /// It is an observation of the sharded step's own scope: only the routed
    /// experts moved, the attention placement scope is `replicated`, and the
    /// attention gate witness is the one the forward reported (never a literal).
    /// It carries no threshold.
    pub fn line(&self) -> String {
        let mut line = format!(
            "hy4f-p5b-moe-shard detail=cards={} layer={} trunk_layer={} tokens={} cells={} \
             recv_rows={} owned_only=yes attention=replicated attention_gate={} \
             shared_expert=replicated peer={} \
             sym_ran={} sym_vs_d2d={} comb_rows={}",
            self.cards,
            self.layer,
            self.trunk_layer,
            self.n_tok,
            self.cells,
            self.recv_rows,
            if self.attention_gate_owned { "owned" } else { "none" },
            self.peer,
            if self.peer == "sym" { "yes" } else { "no" },
            match self.sym_vs_d2d_bitwise {
                Some(true) => "bitwise".to_string(),
                Some(false) => "differ".to_string(),
                None => "not-run".to_string(),
            },
            self.comb_rows
                .iter()
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );
        // The first differing byte is only printed when the comparison actually
        // disagreed; a bitwise or not-run round has nothing to name.
        if let Some(at) = &self.sym_first_diff {
            if self.sym_vs_d2d_bitwise == Some(false) {
                line.push_str(&format!(" sym_first_diff={at}"));
            }
        }
        line
    }
}

/// The peer mode one run's sharded rounds actually exercised.
///
/// `sym` only when **every** round took the symmetric batched path; `d2d` when
/// every round degraded to the per-segment fallback; `mixed` when the rounds
/// disagree; `none` when no round ran. A caller must print this value rather
/// than a constant: a run that fell back to D2D is never presented as the
/// symmetric path.
pub fn shard_peer(reports: &[MoeShardReport]) -> &'static str {
    if reports.is_empty() {
        return "none";
    }
    if reports.iter().all(|r| r.peer == "sym") {
        "sym"
    } else if reports.iter().all(|r| r.peer == "d2d") {
        "d2d"
    } else {
        "mixed"
    }
}

/// The eight-card sharded step over the landed four-slot data plane.
pub struct MoeShardDevice {
    plan: MoeShardPlan,
    token_capacity: Option<u32>,
    bufs: Vec<CardBufs>,
    desc: DeviceBuf,
    peer_all: bool,
    /// The activation rows the caller staged, indexed by token, replayed for the
    /// host expectation of the destination buffers.
    host_hidden: Vec<Vec<u8>>,
    /// Whether each round also runs the per-segment fallback and the host byte comparison.
    /// `HY4F_EP8_SHARD_COMPARE=0` turns the diagnostic off for a performance run; the
    /// p5b equivalence lane keeps it on (the default) so `sym_vs_d2d` stays a measured claim.
    compare: bool,
    /// Whether the attention half of this run is gated by the stage boundary
    /// ([`crate::forward_device::EagerForwardDevice::attention_gate_owned`]). It
    /// is threaded in by the caller so the round's own line agrees with the run's
    /// summary instead of declaring the scope from a literal.
    attention_gate_owned: bool,
    poisoned: bool,
}

impl MoeShardDevice {
    /// Establish peer access and allocate the four-slot buffers on every card.
    pub fn alloc(plan: MoeShardPlan) -> Result<Self> {
        Self::alloc_impl(plan, false)
    }

    /// Reserve every slot for the largest possible receiver set in this geometry.
    pub fn alloc_reusable(plan: MoeShardPlan) -> Result<Self> {
        Self::alloc_impl(plan, true)
    }

    /// Cold decode tables validate the actual four-slot allocations rather
    /// than inferring a 64-row capacity from the requested decode token count.
    #[allow(dead_code)]
    pub(crate) fn device_route_cold_tables(&self, route_rows: usize) -> Result<crate::r4_device_protocol::ColdTables> {
        if self.bufs.len()!=8 {return Err(Error::new("device-route cold tables require all eight physical cards"));}
        let spans=std::array::from_fn(|card| {
            let b=&self.bufs[card];
            let slots=[&b.hidden,&b.recv,&b.oh,&b.comb];
            std::array::from_fn(|slot| crate::r4_device_protocol::Span {
                address:slots[slot].ptr() as usize,bytes:slots[slot].bytes(),card:slots[slot].device() as u8,
            })
        });
        crate::r4_device_protocol::ColdTables::new(spans,route_rows)
    }

    fn alloc_impl(plan: MoeShardPlan, reserve: bool) -> Result<Self> {
        Self::alloc_impl_capacity(plan,reserve,None)
    }
    fn alloc_impl_capacity(plan:MoeShardPlan,reserve:bool,token_capacity:Option<u32>)->Result<Self> {
        if hy4f_kernels::is_stub_build() {
            return Err(Error::new(
                "ep8-moe: the sharded device step requires a CUDA build (this binary was built \
                 declarations-only)",
            ));
        }
        let cards = plan.cards();
        let present = device_count()?;
        if present < cards {
            return Err(Error::new(format!(
                "ep8-moe: {cards} cards were requested but the runtime reports {present}"
            )));
        }
        let mut peer_all = true;
        for c in 0..cards {
            set_device(c as i32)?;
            for p in 0..cards {
                if p == c {
                    continue;
                }
                if can_access_peer(c as i32, p as i32)? {
                    enable_peer_access(p as i32)?;
                } else {
                    peer_all = false;
                }
            }
        }
        sym::PEER_ENABLED.store(peer_all, std::sync::atomic::Ordering::Relaxed);
        set_device(0)?;

        let row_bytes = plan.row_bytes() as usize;
        let capacity = token_capacity.unwrap_or(plan.n_tok()) as usize * plan.k() as usize;
        let mut bufs = Vec::with_capacity(cards as usize);
        for c in 0..cards as usize {
            set_device(c as i32)?;
            let hidden = DeviceBuf::alloc((if reserve { capacity } else { plan.hidden_rows(c as u32) as usize }) * row_bytes)?;
            let recv = DeviceBuf::alloc((if reserve { capacity } else { plan.recv_rows(c as u32) as usize }) * row_bytes)?;
            let recv_d2d = DeviceBuf::alloc((if reserve { capacity } else { plan.recv_rows(c as u32) as usize }) * row_bytes)?;
            let oh = DeviceBuf::alloc((if reserve { capacity } else { plan.recv_rows(c as u32) as usize }) * row_bytes)?;
            let comb = DeviceBuf::alloc((if reserve { capacity } else { plan.comb_rows(c as u32) as usize }) * row_bytes)?;
            let comb_d2d = DeviceBuf::alloc((if reserve { capacity } else { plan.comb_rows(c as u32) as usize }) * row_bytes)?;
            let table = DeviceBuf::alloc(sym::sym_table_bytes(cards))?;
            bufs.push(CardBufs {
                hidden,
                recv,
                recv_d2d,
                oh,
                comb,
                comb_d2d,
                table,
            });
        }
        let mut host_table = vec![0u64; cards as usize * 4];
        for (c, b) in bufs.iter().enumerate() {
            host_table[c * 4] = b.hidden.ptr() as u64;
            host_table[c * 4 + 1] = b.recv.ptr() as u64;
            host_table[c * 4 + 2] = b.oh.ptr() as u64;
            host_table[c * 4 + 3] = b.comb.ptr() as u64;
        }
        let table_bytes: Vec<u8> = host_table.iter().flat_map(|p| p.to_le_bytes()).collect();
        for (c, card) in bufs.iter_mut().enumerate() {
            set_device(c as i32)?;
            card.table.write(0, &table_bytes)?;
        }
        set_device(0)?;
        let scratch = plan.dispatch_segments().len().max(plan.combine_segments().len())
            * std::mem::size_of::<SymSeg>();
        let scratch = if reserve { capacity * std::mem::size_of::<SymSeg>() } else { scratch };
        let desc = DeviceBuf::alloc(scratch.max(8))?;
        let compare = match std::env::var("HY4F_EP8_SHARD_COMPARE") {
            Err(_) => true,
            Ok(v) if v == "1" => true,
            Ok(v) if v == "0" => false,
            Ok(v) => {
                return Err(Error::new(format!(
                    "ep8-moe: HY4F_EP8_SHARD_COMPARE={v} must be 0 or 1"
                )))
            }
        };

        Ok(Self {
            plan,
            token_capacity,
            bufs,
            desc,
            peer_all,
            host_hidden: Vec::new(),
            compare,
            attention_gate_owned: false,
            poisoned: false,
        })
    }

    /// Explicit maximum capacity; active token counts may shrink and recover.
    pub(crate) fn alloc_reusable_bounded(plan:MoeShardPlan,token_capacity:u32)->Result<Self> {
        check_round_capacity(&plan,&plan,token_capacity)?;
        Self::alloc_impl_capacity(plan,true,Some(token_capacity))
    }
    /// All prior actors have drained before the synchronous coordinator calls this.
    pub(crate) fn reset_plan_bounded(&mut self,plan:MoeShardPlan)->Result<()> {
        if self.poisoned {return Err(Error::new("ep8-moe: a failed sharded device cannot be reused"));}
        let capacity=self.token_capacity.ok_or_else(||Error::new("ep8-moe: round has no explicit variable-token capacity"))?;
        check_round_capacity(&self.plan,&plan,capacity)?;
        if self.bufs.len()!=plan.cards() as usize || self.desc.device()!=0 {
            return Err(Error::new("ep8-moe: bounded round device inventory changed"));
        }
        for (card,b) in self.bufs.iter().enumerate() {
            let buffers=[&b.hidden,&b.recv,&b.recv_d2d,&b.oh,&b.comb,&b.comb_d2d,&b.table];
            if buffers.iter().any(|buffer|buffer.device()!=card as i32) {
                return Err(Error::new("ep8-moe: bounded slot has a foreign device owner"));
            }
            check_round_slots(&plan,card as u32,buffers.map(|buffer|buffer.bytes()),self.desc.bytes())?;
        }
        self.plan=plan;self.host_hidden.clear();Ok(())
    }
    pub(crate) fn bounded_capacity(&self)->Option<(u32,usize)> {
        self.token_capacity.map(|tokens| {
            let minimum=self.bufs.iter().flat_map(|b|[&b.hidden,&b.recv,&b.recv_d2d,&b.oh,&b.comb,&b.comb_d2d])
                .map(|buffer|buffer.bytes()).min().unwrap_or(0);
            (tokens,minimum/self.plan.row_bytes() as usize)
        })
    }

    /// Rebind routing metadata only after a completed round. Slot pointers stay stable.
    pub fn reset_plan(&mut self, plan: MoeShardPlan) -> Result<()> {
        if self.poisoned {
            return Err(Error::new("ep8-moe: a failed sharded device cannot be reused"));
        }
        check_round_geometry(&self.plan, &plan)?;
        let row_bytes = plan.row_bytes() as usize;
        for (c, b) in self.bufs.iter().enumerate() {
            if b.hidden.bytes() < plan.hidden_rows(c as u32) as usize * row_bytes
                || b.recv.bytes() < plan.recv_rows(c as u32) as usize * row_bytes
                || b.comb.bytes() < plan.comb_rows(c as u32) as usize * row_bytes {
                return Err(Error::new("ep8-moe: replacement plan exceeds reserved slot capacity"));
            }
        }
        self.plan = plan;
        self.host_hidden.clear();
        Ok(())
    }

    /// Declare whether this run's attention stage gate is load bearing. The
    /// default is `false` (no gate witness), so a caller that does not know the
    /// run's gate state cannot accidentally claim it.
    pub fn set_attention_gate_owned(&mut self, owned: bool) {
        self.attention_gate_owned = owned;
    }

    pub fn attention_gate_owned(&self) -> bool {
        self.attention_gate_owned
    }

    pub fn plan(&self) -> &MoeShardPlan {
        &self.plan
    }

    pub fn peer_all(&self) -> bool {
        self.peer_all
    }

    /// Stage one f32 activation row per token. Every routed cell of that token
    /// dispatches this same row (all slots read the same hidden state), which is
    /// what the single-card `mlp_device` feeds each expert.
    pub fn upload_token_rows(&mut self, rows: &[Vec<f32>]) -> Result<()> {
        let plan = self.plan.clone();
        if rows.len() != plan.n_tok() as usize {
            return Err(Error::new(format!(
                "ep8-moe: {} activation row(s) for {} token(s)",
                rows.len(),
                plan.n_tok()
            )));
        }
        let hidden = plan.hidden() as usize;
        let row_bytes = plan.row_bytes() as usize;
        let mut host: Vec<Vec<u8>> = Vec::with_capacity(rows.len());
        for row in rows {
            if row.len() != hidden {
                return Err(Error::new(format!(
                    "ep8-moe: the activation row is {} wide, hidden is {hidden}",
                    row.len()
                )));
            }
            let mut bytes = Vec::with_capacity(row_bytes);
            for v in row {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            host.push(bytes);
        }
        for home in 0..plan.cards() as usize {
            set_device(home as i32)?;
            for t in 0..plan.n_tok() {
                for s in 0..plan.k() as u8 {
                    if plan.owners()[t as usize] as usize != home {
                        continue;
                    }
                    let off = plan.hidden_offset(t, s) as usize;
                    self.bufs[home].hidden.write(off, &host[t as usize])?;
                }
            }
        }
        set_device(0)?;
        self.host_hidden = host;
        Ok(())
    }

    /// Run one sharded round: dispatch, per-card owned-only compute, combine.
    ///
    /// A symmetric launch that fails **degrades to the per-segment path** rather
    /// than aborting: the round continues on the D2D copies, `sym_vs_d2d` stays
    /// `None`, and the report's `peer` records what actually ran.
    ///
    /// `sym_vs_d2d` is a *comparison*, never an assumption: when the symmetric
    /// path runs, the per-segment fallback is also run into its own `_d2d` twins
    /// and the four slots are compared byte for byte. The twins are separate
    /// allocations (`CardBufs`), so the two paths cannot overwrite each other; a
    /// round that skipped the fallback would be comparing the sym output with
    /// uninitialised memory.
    pub fn run(&mut self, compute: &mut dyn CardExpertCompute) -> Result<MoeShardReport> {
        if self.poisoned {
            return Err(Error::new("ep8-moe: a failed sharded device cannot run again"));
        }
        self.poisoned = true;
        let result = self.run_inner(compute);
        if result.is_ok() { self.poisoned = false; }
        result
    }

    fn run_inner(&mut self, compute: &mut dyn CardExpertCompute) -> Result<MoeShardReport> {
        let plan = self.plan.clone();
        set_device(0)?;
        let dispatch = plan.dispatch_segments().to_vec();
        let combine = plan.combine_segments().to_vec();
        let mut sym_note: Option<String> = None;
        if self.peer_all {
            // The peer-access bring-up runs before this call; drain the thread's
            // sticky last error at that boundary so a benign "already enabled"
            // code is named as latched here instead of being charged to the sym
            // launch below (a kernel wrapper peeks, it cannot tell them apart).
            if let Err(e) = clear_latched("ep8-moe sym dispatch bring-up") {
                sym_note = Some(e.to_string());
                self.peer_all = false;
            }
        }
        if self.peer_all {
            // The dispatch leg reads each home's own `hidden` (slot 0) and writes the
            // destination's `recv` (slot 1).
            let res = sym::sym_copy_across_batched(&mut self.desc, &self.bufs[0].table, &dispatch);
            if let Err(e) = res {
                sym_note = Some(e.to_string());
                self.peer_all = false;
            } else if let Err(e) = self.fence_sym_launch() {
                sym_note = Some(e.to_string());
                self.peer_all = false;
            }
        }
        // Which buffer the owned-only compute reads: the symmetric `recv` when the
        // batched dispatch ran, the fallback's `recv_d2d` twin otherwise.
        let sym_dispatch_ran = self.peer_all;
        if !sym_dispatch_ran {
            self.copy_per_segment(false)?;
        }
        // The per-card owned-only compute. Each card sees only the rows whose expert
        // it owns; a card with none computes nothing and is still visited.
        let mut rounds: Vec<_> = self.bufs.iter_mut().enumerate().map(|(c, card)| CardRound {
            card: c as u8, cells: plan.cells(c as u32),
            recv: if sym_dispatch_ran { &card.recv } else { &card.recv_d2d },
            output: &mut card.oh,
        }).collect();
        compute.compute_all(plan.tensor_layer(), &mut rounds, plan.hidden())?;
        set_device(0)?;
        if self.peer_all {
            // The combine leg reads the owner card's `oh` (slot 2) and writes the
            // home's `comb` (slot 3).
            let res = sym::sym_copy_across_batched(&mut self.desc, &self.bufs[0].table, &combine);
            if let Err(e) = res {
                sym_note = Some(e.to_string());
                self.peer_all = false;
            } else if let Err(e) = self.fence_sym_launch() {
                sym_note = Some(e.to_string());
                self.peer_all = false;
            }
        }
        let sym_combine_ran = self.peer_all;
        // `sym_vs_d2d` is a claim only when both legs ran on the symmetric path.
        let mut sym_bitwise = if sym_dispatch_ran && sym_combine_ran {
            Some(true)
        } else {
            None
        };
        let mut sym_first_diff: Option<String> = None;
        if self.compare {
        if sym_dispatch_ran && sym_combine_ran {
            // Both symmetric launches are fenced above, so the per-segment copies
            // below (synchronous legacy-stream `cudaMemcpy`) cannot race them. Run
            // the fallback into its own `_d2d` twins on the same input; otherwise
            // `sym_vs_d2d` would compare the sym output with uninitialised memory.
            self.copy_per_segment(false)?;
            self.copy_per_segment(true)?;
        } else if !sym_combine_ran {
            // The dispatch leg degraded: only the combine twin can be compared.
            self.copy_per_segment(true)?;
        }
        let mut host_exact = true;
        let want_recv = if self.host_hidden.is_empty() {
            None
        } else {
            Some(plan.replay_dispatch(&self.host_hidden)?)
        };
        for c in 0..plan.cards() as usize {
            set_device(c as i32)?;
            let recv_d2d = self.read_active(&self.bufs[c].recv_d2d, plan.recv_rows(c as u32))?;
            let comb_d2d = self.read_active(&self.bufs[c].comb_d2d, plan.comb_rows(c as u32))?;
            let recv = if sym_dispatch_ran {
                self.read_active(&self.bufs[c].recv, plan.recv_rows(c as u32))?
            } else {
                recv_d2d.clone()
            };
            if sym_dispatch_ran && sym_combine_ran && sym_bitwise == Some(true) {
                let comb = self.read_active(&self.bufs[c].comb, plan.comb_rows(c as u32))?;
                let at = first_byte_diff("recv", c, &recv, &recv_d2d)
                    .or_else(|| first_byte_diff("comb", c, &comb, &comb_d2d));
                if let Some(at) = at {
                    sym_bitwise = Some(false);
                    sym_first_diff = Some(at);
                }
            }
            if let Some(want) = &want_recv {
                if recv != want[c] {
                    host_exact = false;
                }
            }
        }
        set_device(0)?;
        if !host_exact {
            return Err(Error::new(
                "ep8-moe: a destination buffer did not match the segment-list replay",
            ));
        }
        } else {
            sym_bitwise = None;
        }
        Ok(MoeShardReport {
            cards: plan.cards(),
            layer: plan.layer(),
            trunk_layer: plan.tensor_layer(),
            n_tok: plan.n_tok(),
            cells: plan.dispatch_segments().len(),
            recv_rows: (0..plan.cards()).map(|c| plan.recv_rows(c)).sum(),
            sym_vs_d2d_bitwise: sym_bitwise,
            sym_first_diff,
            comb_rows: (0..plan.cards()).map(|c| plan.comb_rows(c)).collect(),
            peer: if sym_dispatch_ran && sym_combine_ran {
                "sym"
            } else {
                "d2d"
            },
            sym_note,
            attention_gate_owned: self.attention_gate_owned,
        })
    }

    /// Read one home card's combine slot: the per-cell owner outputs, in the home's
    /// accumulation walk order. A caller folds these into its accumulator (or
    /// replays them through [`MoeShardPlan::replay_combine`]). It reads whichever
    /// slot the round actually wrote (the symmetric `comb`, or the fallback's
    /// `comb_d2d` twin after a degradation).
    pub fn read_comb_rows(&self, home: u32) -> Result<Vec<Vec<f32>>> {
        set_device(home as i32)?;
        let plan = &self.plan;
        let row_bytes = plan.row_bytes() as usize;
        let bytes = if self.peer_all {
            self.read_active(&self.bufs[home as usize].comb, plan.comb_rows(home))?
        } else {
            self.read_active(&self.bufs[home as usize].comb_d2d, plan.comb_rows(home))?
        };
        let mut out = Vec::with_capacity(plan.comb_rows(home) as usize);
        for i in 0..plan.comb_rows(home) as usize {
            let mut row = vec![0f32; plan.hidden() as usize];
            let off = i * row_bytes;
            for (j, v) in row.iter_mut().enumerate() {
                let b = &bytes[off + j * 4..off + j * 4 + 4];
                *v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            out.push(row);
        }
        set_device(0)?;
        Ok(out)
    }

    fn read_active(&self, buf: &DeviceBuf, rows: u32) -> Result<Vec<u8>> {
        let mut out = vec![0u8; rows as usize * self.plan.row_bytes() as usize];
        buf.read(0, &mut out)?;
        Ok(out)
    }

    /// Fence the per-thread default stream the symmetric launches land on, so the
    /// per-card compute streams and the host-side fallback copies observe their
    /// writes.
    ///
    /// The batched copy is a kernel on `cudaStreamPerThread` (see
    /// `hy4f_kernels::host::per_thread_stream`), while the owned-only compute runs
    /// on one non-blocking stream per card; there is no implicit ordering between
    /// them, so without this fence the compute could read `recv` before the
    /// dispatch wrote it. A one-byte D2H read is queued on the same per-thread
    /// stream and waits for it. `desc` is the plan's own live scratch, so it is
    /// always at least 8 bytes.
    fn fence_sym_launch(&self) -> Result<()> {
        let mut probe = [0u8; 1];
        self.desc.read(0, &mut probe)?;
        Ok(())
    }

    /// The per-segment fallback: one synchronous device-to-device copy per segment.
    fn copy_per_segment(&self, combine: bool) -> Result<()> {
        let plan = &self.plan;
        let segs = if combine {
            plan.combine_segments()
        } else {
            plan.dispatch_segments()
        };
        set_device(0)?;
        for seg in segs {
            let src_card = seg.src_card as usize;
            let dst_card = seg.dst_card as usize;
            let src_base = if combine {
                self.bufs[src_card].oh.ptr() as u64
            } else {
                self.bufs[src_card].hidden.ptr() as u64
            };
            let dst_base = if combine {
                self.bufs[dst_card].comb_d2d.ptr() as u64
            } else {
                self.bufs[dst_card].recv_d2d.ptr() as u64
            };
            let src = (src_base + seg.src_off) as *const std::ffi::c_void;
            let dst = (dst_base + seg.dst_off) as *mut std::ffi::c_void;
            // SAFETY: interior pointers of live `DeviceBuf` allocations held by
            // `self.bufs`, offset by a segment the plan validated against the same
            // extents, with peer access established above.
            unsafe { d2d_sync(dst, src, seg.bytes as usize)? };
        }
        Ok(())
    }
}

impl MoeShardPlan {
    /// Replay the dispatch segment list in software over the staged per-token rows,
    /// producing the host expectation of every destination `recv` buffer. The owner
    /// outputs are device-produced, so the combine side is checked by the symmetric
    /// path itself (byte for byte against the fallback) rather than replayed here.
    pub fn replay_dispatch(&self, host_hidden: &[Vec<u8>]) -> Result<Vec<Vec<u8>>> {
        if host_hidden.len() != self.n_tok as usize {
            return Err(Error::new(format!(
                "ep8-moe: {} staged row(s) for {} token(s)",
                host_hidden.len(),
                self.n_tok
            )));
        }
        let row_bytes = self.row_bytes() as usize;
        let mut recv: Vec<Vec<u8>> = (0..self.cards)
            .map(|c| vec![0u8; self.recv_rows(c) as usize * row_bytes])
            .collect();
        for m in &self.cell_meta {
            let row = &host_hidden[m.token as usize];
            if row.len() != row_bytes {
                return Err(Error::new(format!(
                    "ep8-moe: the staged row for token {} is {} B, the wire row is {row_bytes}",
                    m.token,
                    row.len()
                )));
            }
            let off = m.recv_off as usize;
            recv[m.dest as usize][off..off + row_bytes].copy_from_slice(row);
        }
        Ok(recv)
    }
}

/// The project rule, stated once (standing):
/// on B200 every test that uses more than one card must do its **host-side** work
/// in several processes or threads, otherwise the bottleneck is the host.
///
/// The rule is enforced here by [`check_multi_card_host_staging`] on the owned
/// expert read staging and by [`check_expert_bytes_staged`] on every device
/// upload, by the checked path table [`multi_card_host_paths`], and by the
/// `host_parallel_rule` test module (which carries the constructive negatives).
/// A new multi-card host loop must be added to that table with the parallel
/// helper that carries it -- a serial entry is refused by
/// [`check_multi_card_host_parallelism`], so it cannot land silently.
pub const MULTI_CARD_HOST_RULE: &str =
    "on B200 a multi-card test must do its host work in several processes or threads";

/// One host-side staging path of the sharded (multi-card) step, with the parallel
/// helper that carries it. [`check_multi_card_host_parallelism`] refuses a table
/// that holds a serial entry, so registering a path is a test-visible promise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiCardHostPath {
    /// The `path:line`-style name this table is about (file plus symbol).
    pub path: &'static str,
    /// The helper that splits this path's host work over workers.
    pub helper: &'static str,
    /// True when the path's host work is split over several workers. A `false`
    /// entry is a rule violation and is refused by the checker.
    pub threaded: bool,
}

/// Every host-side staging path of the sharded multi-card step, with the parallel
/// helper that carries it.
///
/// This is the checked table the project rule asks for: the per-layer streamed
/// upload (`HostBytes::bytes_for_many`), the per-card expert weight read staging
/// (`stage_keys_parallel`, driven by [`OwnedExpertCompute::stage_experts`]), the
/// per-layer cached-MLA row widen (`par_widen_bf16` /
/// `parallel_widen_cached_mla_rows`), and -- since the per-process launcher -- the per-rank arena
/// assembly (`assemble_rank_geometries`) and the one-card-one-process launcher
/// (`CardLauncher::spawn`). A future path that is not in this table, or is in it
/// with `threaded: false`, is a gate failure rather than a silent host
/// serialisation.
pub fn multi_card_host_paths() -> Vec<MultiCardHostPath> {
    vec![
        MultiCardHostPath {
            path: "ep8_card_workers.rs:OwnedExpertWorkers::compute_all",
            helper: "Fanout::run (bounded persistent card threads, broadcast before collect)",
            threaded: true,
        },
        MultiCardHostPath {
            path: "forward_device.rs:HostBytes::bytes_for_many",
            helper: "read_entry_many (std::thread::scope, bounded chunks)",
            threaded: true,
        },
        MultiCardHostPath {
            path: "ep8_moe.rs:OwnedExpertCompute::stage_experts",
            helper: "stage_keys_parallel (std::thread::scope, bounded chunks)",
            threaded: true,
        },
        MultiCardHostPath {
            path: "forward_device.rs:cached_mla_rows_f32",
            helper: "parallel_widen_cached_mla_rows / par_widen_bf16",
            threaded: true,
        },
        MultiCardHostPath {
            path: "mtp78_device.rs:Mtp78StagedWindow::stage",
            helper: "stage_keys_parallel (std::thread::scope, bounded chunks)",
            threaded: true,
        },
        MultiCardHostPath {
            path: "dp_launcher.rs:CardLauncher::spawn",
            helper: "CardLauncher::spawn (one std::process::Command child per bound rank; \
                     one OS process per card)",
            threaded: true,
        },
        MultiCardHostPath {
            path: "dp_launcher.rs:assemble_rank_geometries",
            helper: "assemble_rank_geometries_with_threads (std::thread::scope, bounded chunks)",
            threaded: true,
        },
        // The 78-layer *host reference* is a single-process baseline, and
        // its own host loops are where the measured 732.7 s leg went. The rule's wording is
        // about multi-card tests, but the helper it names is the project's only checked
        // split, so the host reference registers its two loops here as well and a future
        // serial rewrite is refused the same way.
        MultiCardHostPath {
            path: "lib.rs:Model::read_entries",
            helper: "stage_keys_parallel (std::thread::scope, bounded chunks)",
            threaded: true,
        },
        MultiCardHostPath {
            path: "forward.rs:moe_mlp",
            helper: "map_parallel (std::thread::scope, bounded chunks)",
            threaded: true,
        },
    ]
}

/// Refuse a multi-card host path table that holds a serial entry.
///
/// The constructive negative is a hand-made table with `threaded: false`: the
/// checker must name it instead of accepting it, which is what makes the rule a
/// gate and not a comment.
pub fn check_multi_card_host_parallelism(paths: &[MultiCardHostPath]) -> Result<()> {
    for p in paths {
        if !p.threaded {
            return Err(Error::new(format!(
                "ep8-moe: the multi-card host path '{}' is serial; {MULTI_CARD_HOST_RULE} \
                 (helper it must go through: '{}')",
                p.path, p.helper
            )));
        }
    }
    if paths.is_empty() {
        return Err(Error::new(format!(
            "ep8-moe: the multi-card host path table is empty; {MULTI_CARD_HOST_RULE} \
             requires every multi-card host path to be registered with its parallel helper"
        )));
    }
    Ok(())
}

/// The structural rule check for one multi-card host staging step: when more than
/// one card is in play and the step actually has more than one key to stage, the
/// staging must be handed to at least two workers.
///
/// `cards <= 1` is exempt (the rule is about multi-card tests), and a step with at
/// most one key has nothing to split, so it is exempt too -- it is not a serial
/// *path*, it is a path with a single item.
pub fn check_multi_card_host_staging(cards: u32, workers: usize, keys: usize) -> Result<()> {
    if cards > 1 && keys > 1 && workers < 2 {
        return Err(Error::new(format!(
            "ep8-moe: {cards} cards with {keys} host staging keys would run on {workers} \
             worker(s); {MULTI_CARD_HOST_RULE}"
        )));
    }
    Ok(())
}

/// The structural invariant of the expert read path: every device upload of an
/// expert tensor is fed by bytes that the parallel staging helper published, never
/// by a direct serial read. A miss is a named refusal.
pub fn check_expert_bytes_staged(name: &str, staged: bool) -> Result<()> {
    if !staged {
        return Err(Error::new(format!(
            "ep8-moe: the expert tensor '{name}' reached the device upload without going \
             through the parallel staging helper (stage_experts/stage_keys_parallel); \
             {MULTI_CARD_HOST_RULE}"
        )));
    }
    Ok(())
}

/// The host-staging worker count of one owned-expert round.
///
/// A multi-card round asks for at least two workers even when the machine reports
/// fewer usable CPUs: the rule is "do not serialise", not a speed claim, so the
/// split is demanded structurally (two chunks) rather than left to the machine.
/// Correctness is unaffected by the count: the per-key reads are independent and
/// every byte vector is placed back at its request index.
pub fn expert_stage_workers(cards: u32) -> usize {
    let by_machine = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let floor = if cards > 1 { 2 } else { 1 };
    by_machine.clamp(1, EP8_STAGE_THREADS).max(floor)
}

/// The host-staging thread cap of the owned-expert round, matching the trunk
/// staging cap so both host paths are bounded the same way.
pub const EP8_STAGE_THREADS: usize = 8;

/// Read `keys` through `read` with `workers` bounded chunks, preserving request
/// order and bytes.
///
/// This is the parallel twin of the serial `keys.iter().map(read)` loop: each
/// worker reads a contiguous chunk of independent keys and every result is placed
/// back at its request index, so the returned order and bytes are the serial
/// loop's. A worker that dies before publishing leaves a `None` slot, which is a
/// named error rather than a missing tensor.
pub fn stage_keys_parallel<K, F>(keys: &[K], workers: usize, read: F) -> Result<Vec<Vec<u8>>>
where
    K: Sync,
    F: Fn(&K) -> Result<Vec<u8>> + Sync,
{
    let n = keys.len();
    let mut out: Vec<Option<Result<Vec<u8>>>> = (0..n).map(|_| None).collect();
    let workers = workers.max(1).min(n.max(1));
    if workers <= 1 || n == 0 {
        for (i, k) in keys.iter().enumerate() {
            out[i] = Some(read(k));
        }
    } else {
        let per = n.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (t, chunk) in keys.chunks(per).enumerate() {
                let base = t * per;
                let read = &read;
                handles.push(scope.spawn(move || {
                    let local: Vec<Result<Vec<u8>>> = chunk.iter().map(read).collect();
                    (base, local)
                }));
            }
            for handle in handles {
                let Ok((base, local)) = handle.join() else {
                    continue;
                };
                for (k, v) in local.into_iter().enumerate() {
                    if let Some(slot) = out.get_mut(base + k) {
                        *slot = Some(v);
                    }
                }
            }
        });
    }
    out.into_iter()
        .enumerate()
        .map(|(i, slot)| {
            slot.unwrap_or_else(|| {
                Err(Error::new(format!(
                    "ep8-moe: the host staging worker holding key {i} failed before \
                     publishing its bytes"
                )))
            })
        })
        .collect()
}

/// The worker count of one single-process host loop that splits `keys` independent items.
///
/// The same cap and the same machine reading as [`expert_stage_workers`], without the
/// multi-card floor: a one-process loop splits over the machine's own CPUs, capped at
/// [`EP8_STAGE_THREADS`] so a wide node cannot be oversubscribed by one leg, and never asks
/// for more workers than there are items. `keys <= 1` is not a split point.
pub fn host_parallel_workers(keys: usize) -> usize {
    let by_machine = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    by_machine.clamp(1, EP8_STAGE_THREADS).min(keys.max(1))
}

/// Map `map` over `keys` with `workers` bounded chunks, preserving request order.
///
/// This is [`stage_keys_parallel`] without the byte-vector shape: the per-key work is
/// independent, each worker fills a contiguous chunk, every result is placed back at its
/// request index, and the returned vector is the serial `keys.iter().map(map)` order. A
/// failing worker is not swallowed: the first index whose slot was never published is a
/// named error, and the *earliest* failing key's error is the one returned, which is the
/// serial loop's error too.
///
/// The host reference's MoE uses this for the `top_k` slots of one row
/// (`forward.rs:moe_mlp`): the slots are independent, so their projections are computed in
/// parallel, while the f64 accumulation stays serial in slot order so no value moves.
pub fn map_parallel<K, T, F>(keys: &[K], workers: usize, map: F) -> Result<Vec<T>>
where
    K: Sync,
    T: Send,
    F: Fn(&K) -> Result<T> + Sync,
{
    let n = keys.len();
    let mut out: Vec<Option<Result<T>>> = (0..n).map(|_| None).collect();
    let workers = workers.max(1).min(n.max(1));
    if workers <= 1 || n == 0 {
        for (i, k) in keys.iter().enumerate() {
            out[i] = Some(map(k));
        }
    } else {
        let per = n.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (t, chunk) in keys.chunks(per).enumerate() {
                let base = t * per;
                let map = &map;
                handles.push(scope.spawn(move || {
                    let local: Vec<Result<T>> = chunk.iter().map(map).collect();
                    (base, local)
                }));
            }
            for handle in handles {
                let Ok((base, local)) = handle.join() else {
                    continue;
                };
                for (k, v) in local.into_iter().enumerate() {
                    if let Some(slot) = out.get_mut(base + k) {
                        *slot = Some(v);
                    }
                }
            }
        });
    }
    let mut ordered: Vec<Result<T>> = Vec::with_capacity(n);
    for (i, slot) in out.into_iter().enumerate() {
        ordered.push(match slot {
            Some(result) => result,
            None => Err(Error::new(format!(
                "ep8-moe: the host worker holding key {i} failed before publishing its \
                 result; {MULTI_CARD_HOST_RULE}"
            ))),
        });
    }
    // The serial loop stops at the first failing key; returning the lowest index's error
    // keeps a failing reference identical to the serial one, error text included.
    let mut values = Vec::with_capacity(n);
    for item in ordered {
        values.push(item?);
    }
    Ok(values)
}

/// The real per-card expert compute: `down(silu(gate(x)) * up(x))` per received
/// row, through the same `grouped_gemm` `Plain` + `moe::swiglu_mul` kernels the
/// single-card path uses.
///
/// The weights come from an [`ExpertTensorSource`] (the checkpoint, or a test
/// fixture). The host bytes are staged once per `(expert, tensor)` per layer by
/// [`Self::stage_experts`] -- in parallel, per [`MULTI_CARD_HOST_RULE`] -- and the
/// device copies are layer-scoped by default. An explicit per-card budget enables
/// model-lifetime residency with admission and LRU eviction before compute launches.
pub struct OwnedExpertCompute {
    cards: u32,
    hidden: u32,
    inter: u32,
    source: Box<dyn ExpertTensorSource + Send + Sync>,
    streams: Vec<Stream>,
    scratch: Vec<ExpertScratch>,
    batch: Vec<BatchScratch>,
    batched: bool,
    /// The host-side staging cache: the parallel read result, keyed by
    /// `(expert, tensor index into EXPERT_TENSOR_NAMES)`. It is shared by every
    /// card (the source has no card axis), so one expert's bytes are read once per
    /// layer, not once per card.
    host_bytes: std::collections::BTreeMap<(u32, u8), std::sync::Arc<Vec<u8>>>,
    /// Instance-local copies keyed by card, checkpoint layer, expert and tensor role.
    cache: WeightCache<DeviceBuf>,
    // Cache entries are non-owning views; declared before arena owners for drop order.
    r3_arenas: Vec<std::sync::Arc<std::sync::Mutex<DeviceBuf>>>,
    r3_requested: bool,
    r3_legacy_requested: bool,
    r3_legacy_card: Option<u8>,
    r3_card: Option<u8>,
    r3_arena_bytes: usize,

    poisoned: bool,
    cached_layer: Option<u32>,
    /// The worker count this round stages its host bytes with (>= 2 when `cards > 1`).
    stage_workers: usize,
    /// How many host keys this round has staged in parallel (the round's own
    /// witness that the parallel helper carried the reads).
    staged_keys: u64,
    /// The GEMM every per-cell projection of this compute runs (resolved once).
    arm: ExpertGemmArm,
    /// How many per-cell FP8 projections this compute has served (the reader's
    /// witness that the arm actually ran, not merely that the switch was set).
    gemm_calls: u64,
    /// How many of those projections ran the block-scaled activation quantiser.
    quantiser_runs: u64,
}

/// The six per-expert tensors one owned-expert round reads, in the order the
/// single-card path asks for them: gate/up/down weight and its block scale. The
/// scale entries are pinned to `SCALE_SUFFIX` by a test, so the parallel staging
/// and the serial loop cannot drift apart.
pub const EXPERT_TENSOR_NAMES: [&str; 6] = [
    "gate_proj.weight",
    "gate_proj.weight_scale_inv",
    "up_proj.weight",
    "up_proj.weight_scale_inv",
    "down_proj.weight",
    "down_proj.weight_scale_inv",
];

/// The three per-expert weight bases whose `SCALE_SUFFIX` companions complete
/// [`EXPERT_TENSOR_NAMES`].
pub const EXPERT_TENSOR_BASES: [&str; 3] =
    ["gate_proj.weight", "up_proj.weight", "down_proj.weight"];

/// The six tensor names built from [`EXPERT_TENSOR_BASES`] and `SCALE_SUFFIX`.
///
/// The production path names a tensor from the `EXPERT_TENSOR_NAMES` table; this
/// builder is the table's independent statement of the same names, and the
/// `the_tensor_name_table_is_the_bases_plus_scale_suffix` test pins the two
/// together, so a base or a scale suffix cannot be changed in one place only.
pub fn expert_tensor_names() -> [String; 6] {
    let mut out: [String; 6] = Default::default();
    for (i, base) in EXPERT_TENSOR_BASES.iter().enumerate() {
        out[i * 2] = (*base).to_string();
        out[i * 2 + 1] = format!("{base}{SCALE_SUFFIX}");
    }
    out
}


/// The M7 batch path's per-card buffers: up to 8 one-row cells share one quantised
/// activation and one grouped launch per projection. Allocated only when
/// HY4F_EP8_BATCHED_GEMM=1, so the opt-in path costs nothing by default.
struct BatchScratch {
    gate: DeviceBuf,
    up: DeviceBuf,
    act: DeviceBuf,
    q: DeviceBuf,
    a_scale: DeviceBuf,
    aq: DeviceBuf,
    aq_scale: DeviceBuf,
}

struct ExpertScratch {
    gate: DeviceBuf,
    up: DeviceBuf,
    act: DeviceBuf,
    y: DeviceBuf,
    /// One activation row of `max(hidden, inter)` e4m3 bytes: the activation quantiser output.
    q: DeviceBuf,
    /// The row's f32 scales, one per 128-column group (`act_groups(cols)`).
    s: DeviceBuf,
}

/// Where one expert's FP8 weight and its F32 block scale come from.
///
/// The read is `&self` and the source is `Sync`, which is what lets the owned
/// expert compute hand the round's whole `(expert, tensor)` key list to
/// [`stage_keys_parallel`] and stage it over several workers
/// ([`MULTI_CARD_HOST_RULE`]). One tensor at a time is still what is asked for;
/// the source does not need to know about threads.
/// Tensor bytes must remain immutable for the lifetime of the compute instance.
/// Replacing a checkpoint or its FP8 layout requires a new instance and cache.
pub trait ExpertTensorSource: Sync {
    /// The bytes of `name` for `(layer, expert)`. `gate_proj.weight`,
    /// `up_proj.weight`, `down_proj.weight` and their `.weight_scale` companions are
    /// the only names this step asks for; an absent tensor is a named error, never
    /// a zero.
    fn tensor(&self, layer: u32, expert: u32, name: &str) -> Result<Vec<u8>>;
    /// A full immutable sparse trunk inventory, required only by resident mode.
    fn resident_spec(&self) -> Result<Option<crate::r3_resident::ResidentSpec>> {
        Ok(None)
    }

}

impl OwnedExpertCompute {
    /// Allocate the per-card scratch and create one stream per card.
    pub fn new(
        cards: u32,
        hidden: u32,
        inter: u32,
        source: Box<dyn ExpertTensorSource + Send + Sync>,
    ) -> Result<Self> {
        if crate::r4_grouped_moe::enabled(std::env::var("HY4F_R4_CUTLASS_MOE").ok().as_deref())? {
            return Err(Error::new("r4-grouped: the qualified mode requires persistent card workers"));
        }
        Self::new_with_reservation(cards,hidden,inter,source,0)
    }

    fn new_with_reservation(cards:u32,hidden:u32,inter:u32,
        source:Box<dyn ExpertTensorSource+Send+Sync>,reserve:usize)->Result<Self> {
        if crate::r4_router::requested()? {return Err(Error::new("fixed-owner router requires the actual typed persistent-worker budget factory"));}
        if !crate::r4_grouped_moe::expert_graphs::valid_reservation(reserve) {return Err(Error::new("r4-grouped: unrecognized original-budget reservation"));}
        if hy4f_kernels::is_stub_build() {return Err(Error::new("ep8-moe: the owned-expert compute requires a CUDA build"));}
        let total=weight_cache::cache_budget(std::env::var("HY4F_EP8_WEIGHT_CACHE_MIB").ok().as_deref())?;
        let original=crate::r4_grouped_moe::weight_budget_with_reservation(total,reserve)?;
        let partition=crate::r4_router_budget::Partition::new(total,reserve,original,false).map_err(Error::new)?;
        Self::new_with_partition(cards,hidden,inter,source,partition)
    }

    fn new_with_partition(cards:u32,hidden:u32,inter:u32,
        source:Box<dyn ExpertTensorSource+Send+Sync>,partition:crate::r4_router_budget::Partition)->Result<Self> {
        let reserve=partition.original_reserved();
        if !crate::r4_grouped_moe::expert_graphs::valid_reservation(reserve) {
            return Err(Error::new("r4-grouped: unrecognized original-budget reservation"));
        }
        if hy4f_kernels::is_stub_build() {
            return Err(Error::new(
                "ep8-moe: the owned-expert compute requires a CUDA build",
            ));
        }
        let total=weight_cache::cache_budget(std::env::var("HY4F_EP8_WEIGHT_CACHE_MIB").ok().as_deref())?;
        partition.validate(total,crate::r4_router::requested()?).map_err(Error::new)?;
        let original=crate::r4_grouped_moe::weight_budget_with_reservation(total,reserve)?;
        if original.checked_sub(partition.router_reserved())!=Some(partition.weights()) {return Err(Error::new("fixed-owner router actual ResidentPlan budget differs from the original partition"));}
        let budget=partition.weights();
        let (r3_requested, r3_legacy_requested) = crate::r3_resident::flags(
            std::env::var("HY4F_R3_EXPERT_RESIDENT").ok().as_deref(),
            std::env::var("HY4F_R3_LEGACY_PRELOAD").ok().as_deref())?;
        let arm = expert_gemm_arm(w8a8::switches()?)?;
        let batched = match std::env::var("HY4F_EP8_BATCHED_GEMM") {
            Err(_) => false,
            Ok(v) if v == "1" => true,
            Ok(v) if v == "0" => false,
            Ok(v) => {
                return Err(Error::new(format!(
                    "ep8-moe: HY4F_EP8_BATCHED_GEMM={v} must be 0 or 1"
                )))
            }
        };
        // One activation row is quantised at a time; the widest projection the
        // per-cell walk serves is `max(hidden, inter)` columns, and the block-scaled entry
        // wants one f32 scale per 128-column group of that row.
        let max_cols = hidden.max(inter);
        let scale_groups = max_cols.div_ceil(128);
        let mut streams = Vec::with_capacity(cards as usize);
        let mut scratch = Vec::with_capacity(cards as usize);
        for c in 0..cards {
            set_device(c as i32)?;
            streams.push(Stream::new_nonblocking()?);
            scratch.push(ExpertScratch {
                gate: DeviceBuf::alloc(inter as usize * 4)?,
                up: DeviceBuf::alloc(inter as usize * 4)?,
                act: DeviceBuf::alloc(inter as usize * 4)?,
                y: DeviceBuf::alloc(hidden as usize * 4)?,
                q: DeviceBuf::alloc(max_cols as usize)?,
                s: DeviceBuf::alloc(scale_groups as usize * 4)?,
            });
        }
        let mut batch = Vec::new();
        if batched {
            let hidden_groups = hidden.div_ceil(128) as usize;
            let inter_groups = inter.div_ceil(128) as usize;
            for c in 0..cards {
                set_device(c as i32)?;
                batch.push(BatchScratch {
                    gate: DeviceBuf::alloc(8 * inter as usize * 4)?,
                    up: DeviceBuf::alloc(8 * inter as usize * 4)?,
                    act: DeviceBuf::alloc(8 * inter as usize * 4)?,
                    q: DeviceBuf::alloc(8 * hidden as usize)?,
                    a_scale: DeviceBuf::alloc(8 * hidden_groups * 4)?,
                    aq: DeviceBuf::alloc(8 * inter as usize)?,
                    aq_scale: DeviceBuf::alloc(8 * inter_groups * 4)?,
                });
            }
        }
        set_device(0)?;
        Ok(Self {
            cards,
            hidden,
            inter,
            source,
            streams,
            scratch,
            batch,
            batched,
            host_bytes: std::collections::BTreeMap::new(),
            cache: WeightCache::new(cards, budget),
            r3_arenas: Vec::new(),
            r3_requested,
            r3_legacy_requested,
            r3_legacy_card: None,
            r3_card: None,
            r3_arena_bytes: 0,

            poisoned: false,
            cached_layer: None,
            stage_workers: expert_stage_workers(cards),
            staged_keys: 0,
            arm,
            gemm_calls: 0,
            quantiser_runs: 0,
        })
    }

    /// Construct-time local expert storage, following SGLang FusedMoE ownership.
    /// On any failure the entire compute remains poisoned, including partial views.
    pub fn preload_card(&mut self, card: u8, spec: &crate::r3_resident::ResidentSpec) -> Result<()> {
        if self.poisoned || !self.r3_requested || self.r3_card.is_some() || self.cached_layer.is_some() {
            return Err(Error::new("resident expert preload requires a fresh resident-mode expert owner"));
        }
        self.poisoned = true;
        let plan = crate::r3_resident::ResidentPlan::build(self.cards, card, self.hidden, self.inter, spec, self.cache.snapshot().budget)?;
        set_device(card as i32)?;
        for layer in &plan.layers {
            let mut arena = DeviceBuf::alloc(layer.bytes)?;
            for slot in &layer.slots {
                if slot.expert % self.cards != u32::from(card)
                    || slot.offset.checked_add(slot.bytes).is_none_or(|end| end > arena.bytes()) {
                    return Err(Error::new("resident expert slot owner or arena extent mismatch"));
                }
                let name = Self::tensor_name(layer.layer, slot.expert, EXPERT_TENSOR_NAMES[slot.tensor as usize]);
                let bytes = self.source.tensor(layer.layer, slot.expert, &name)?;
                if bytes.len() != slot.bytes {
                    return Err(Error::new(format!("resident expert tensor size mismatch: {name} expected={} got={}", slot.bytes, bytes.len())));
                }
                arena.write(slot.offset, &bytes)?;
            }
            let needed: Vec<_> = layer.slots.iter().map(|slot| (WeightKey {
                card, layer: layer.layer, expert: slot.expert, tensor: slot.tensor,
            }, slot.bytes)).collect();
            self.cache.prepare(card, &needed)?;
            for slot in &layer.slots {
                let key = WeightKey { card, layer: layer.layer, expert: slot.expert, tensor: slot.tensor };
                let view = DeviceBuf::from_dev_ptr(arena.ptr_at(slot.offset).cast_mut(), slot.bytes);
                self.cache.insert(key, slot.bytes, view)?;
            }
            self.r3_arenas.push(std::sync::Arc::new(std::sync::Mutex::new(arena)));
        }
        self.r3_arena_bytes = plan.total_bytes;
        self.r3_card = Some(card);
        self.poisoned = false;
        println!("hy4f-r3-expert-ready card={card} layers={} keys={} arena_allocations={} arena_bytes={} cache={}",
            plan.layers.len(), plan.layers.iter().map(|layer| layer.slots.len()).sum::<usize>(),
            self.r3_arenas.len(), self.r3_arena_bytes, self.cache.fields());
        Ok(())
    }

    /// Measurement preparation: retain the original one-allocation-per-tensor loader.
    /// This creates the same full-ready contract without applying the arena optimization.
    pub fn preload_legacy_card(&mut self, card: u8, spec: &crate::r3_resident::ResidentSpec) -> Result<()> {
        if self.poisoned || !self.r3_legacy_requested || self.r3_requested
            || self.r3_legacy_card.is_some() || self.cached_layer.is_some() {
            return Err(Error::new("resident legacy preload requires a fresh exclusive owner"));
        }
        self.poisoned = true;
        let plan = crate::r3_resident::ResidentPlan::build(self.cards, card, self.hidden, self.inter, spec, self.cache.snapshot().budget)?;
        for layer in &plan.layers {
            self.cached_layer = Some(layer.layer);
            let needed: Vec<_> = layer.slots.iter().map(|slot| (WeightKey {
                card, layer:layer.layer, expert:slot.expert, tensor:slot.tensor,
            },slot.bytes)).collect();
            self.cache.prepare(card,&needed)?;
            for slot in &layer.slots {
                let name = Self::tensor_name(layer.layer,slot.expert,EXPERT_TENSOR_NAMES[slot.tensor as usize]);
                let bytes = self.source.tensor(layer.layer,slot.expert,&name)?;
                if bytes.len()!=slot.bytes {
                    return Err(Error::new(format!("resident legacy preload tensor extent mismatch: {name}")));
                }
                self.host_bytes.insert((slot.expert,slot.tensor),std::sync::Arc::new(bytes));
                let _view = self.weight(card,slot.expert,slot.tensor)?;
                self.host_bytes.remove(&(slot.expert,slot.tensor));
            }
        }
        self.cached_layer = None;
        self.r3_legacy_card = Some(card);
        self.poisoned = false;
        println!("hy4f-r3-legacy-ready card={card} planned_arena_bytes={} tensor_allocations={} cache={}",
            plan.total_bytes,plan.layers.iter().map(|layer|layer.slots.len()).sum::<usize>(),self.cache.fields());
        Ok(())
    }

    pub fn legacy_preload_metrics(&self) -> (bool,u64) {
        (self.r3_legacy_card.is_some(),if self.r3_legacy_card.is_some() {self.cache.snapshot().misses} else {0})
    }

    pub fn resident_metrics(&self) -> (bool, u64, u64) {
        (self.r3_card.is_some(), self.r3_arenas.len() as u64, self.r3_arena_bytes as u64)
    }

    /// Cold atlas admission retains the actual GPU arena allocations, even if
    /// the cache or its compute owner is dropped before a bound graph context.
    pub(crate) fn resident_bank(&self, card: u8) -> Result<crate::r4_resident_bank::ResidentBank> {
        if self.poisoned || self.r3_card != Some(card) || self.r3_legacy_card.is_some()
            || (self.cards,self.hidden,self.inter) != (8,6144,2048) || self.r3_arenas.len()!=75 {
            return Err(Error::new("device-route atlas requires the complete immutable resident bank"));
        }
        let mut pointers=Vec::with_capacity(75*32*6);
        for layer in 3..78 {
            for local in 0..32 {
                for tensor in 0..6 {
                    let key=WeightKey {card,layer,expert:u32::from(card)+8*local,tensor};
                    let view=self.cache.peek(&key).ok_or_else(||Error::new("device-route atlas has a missing resident tensor"))?;
                    let bytes=if tensor%2==0 {12582912} else {3072};
                    if view.bytes()!=bytes || view.device()!=i32::from(card) || view.owns_device_storage() {
                        return Err(Error::new("device-route atlas tensor extent or ownership mismatch"));
                    }
                    pointers.push(view.ptr() as usize);
                }
            }
        }
        crate::r4_resident_bank::ResidentBank::new(card,self.r3_arenas.clone(),pointers)
    }

    fn tensor_name(layer: u32, expert: u32, suffix: &str) -> String {
        format!("model.layers.{layer}.mlp.experts.{expert}.{suffix}")
    }

    /// The worker count this round stages its host bytes with.
    pub fn stage_workers(&self) -> usize {
        self.stage_workers
    }

    /// How many host keys this round has staged through the parallel helper (the
    /// round's own witness that the reads did not serialise).
    pub fn staged_keys(&self) -> u64 {
        self.staged_keys
    }

    /// Stage the round's expert bytes: every `(expert, tensor)` the cells of this
    /// round need, read in parallel and cached per `(expert, tensor index)`.
    ///
    /// This is the multi-card host path the project rule names: the read loop is
    /// the serial one no longer, it is [`stage_keys_parallel`] with
    /// [`Self::stage_workers`] bounded chunks, and the gate
    /// [`check_multi_card_host_staging`] refuses a round that would run it on a
    /// single worker. The bytes are the serial path's exactly: each key is read
    /// through the same `source.tensor` call and placed back at its key index.
    fn stage_experts(&mut self, layer: u32, cells: &[Cell]) -> Result<()> {
        if let Some(card) = self.r3_card.or(self.r3_legacy_card) {
            for cell in cells {
                for tensor in 0..EXPERT_TENSOR_NAMES.len() as u8 {
                    let key = WeightKey { card: cell.card, layer, expert: u32::from(cell.expert), tensor };
                    if cell.card != card || !self.cache.contains(&key) {
                        return Err(Error::new("resident expert bank refuses generation-time expert refill or foreign owner"));
                    }
                }
            }
            return Ok(());
        }

        let mut keys: Vec<(u32, u8)> = Vec::new();
        for cell in cells {
            let expert = cell.expert as u32;
            for (i, _) in EXPERT_TENSOR_NAMES.iter().enumerate() {
                let key = (expert, i as u8);
                let device_key = WeightKey { card: cell.card, layer, expert, tensor: i as u8 };
                if !self.cache.contains(&device_key) && !self.host_bytes.contains_key(&key) && !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }
        check_multi_card_host_staging(self.cards, self.stage_workers, keys.len())?;
        if keys.is_empty() {
            return Ok(());
        }
        let workers = self.stage_workers.min(keys.len().max(1));
        let source = &*self.source;
        let bytes = stage_keys_parallel(&keys, workers, |(expert, idx)| {
            let name = Self::tensor_name(layer, *expert, EXPERT_TENSOR_NAMES[*idx as usize]);
            source.tensor(layer, *expert, &name)
        })?;
        for (key, b) in keys.into_iter().zip(bytes) {
            self.host_bytes.insert(key, std::sync::Arc::new(b));
        }
        self.staged_keys = self.staged_keys.saturating_add(1);
        Ok(())
    }

    /// The device copy of one staged expert tensor on `card`.
    ///
    /// The bytes must already have been published by [`Self::stage_experts`]; a
    /// miss is a named refusal ([`check_expert_bytes_staged`]), never a serial
    /// read on the side.
    fn weight(&mut self, card: u8, expert: u32, idx: u8) -> Result<DeviceBuf> {
        let device_key = WeightKey { card, layer: self.cached_layer.expect("a round selected its layer"), expert, tensor: idx };
        if !self.cache.contains(&device_key) {
            if self.r3_card.is_some() || self.r3_legacy_card.is_some() {
                return Err(Error::new("resident expert key is missing; lazy refill is forbidden"));
            }
            let index = (expert, idx);
            let name = Self::tensor_name(
                self.cached_layer.unwrap_or(0),
                expert,
                EXPERT_TENSOR_NAMES[idx as usize],
            );
            let staged = self.host_bytes.get(&index).cloned();
            let bytes = match staged {
                Some(bytes) => bytes,
                None => {
                    check_expert_bytes_staged(&name, false)?;
                    unreachable!("check_expert_bytes_staged(false) always refuses")
                }
            };
            set_device(card as i32)?;
            let mut buf = DeviceBuf::alloc(bytes.len().max(1))?;
            buf.write(0, &bytes)?;
            self.cache.insert(device_key, bytes.len(), buf)?;
        } else {
            self.cache.hit(&device_key);
        }
        let buf = self.cache.peek(&device_key).expect("just inserted");
        Ok(DeviceBuf::from_dev_ptr(
            buf.ptr() as *mut std::ffi::c_void,
            buf.bytes(),
        ))
    }

    /// The model-local qualified grouped seam; the bank remains owned by self.
    #[allow(clippy::too_many_arguments)]
    fn compute_grouped(&mut self,backend:&mut crate::r4_grouped_moe::Backend,card:u8,
        layer:u32,tokens:u32,cells:&[Cell],recv:&DeviceBuf,output:&mut DeviceBuf,hidden:u32)->Result<()> {
        if self.poisoned {return Err(Error::new("r4-grouped: failed expert compute cannot be reused"));}
        self.poisoned=true;
        let result=(|| {
            crate::r4_grouped_moe::geometry(self.cards,self.hidden,self.inter)?;
            crate::r4_grouped_moe::round(layer,tokens)?;
            if hidden!=self.hidden || self.r3_card!=Some(card) || !self.r3_requested {
                return Err(Error::new("r4-grouped: successful owner-specific resident preload required"));
            }
            let plan=crate::r4_group_plan::Plan::build(layer,card,tokens,cells)?;
            if plan.physical_rows()>crate::r4_grouped_moe::MAX_ROWS {
                return Err(Error::new("r4-grouped: initial one-row producer cell capacity exceeded"));
            }
            if cells.is_empty(){return Ok(());}
            if self.cached_layer!=Some(layer){self.host_bytes.clear();self.cached_layer=Some(layer);self.staged_keys=0;}
            self.stage_experts(layer,cells)?;
            let mut needed=Vec::new();
            for cell in cells {for tensor in 0..6 {
                let key=WeightKey{card,layer,expert:cell.expert as u32,tensor};
                let bytes=self.cache.bytes(&key).ok_or_else(||Error::new("r4-grouped: immutable bank entry missing"))?;
                needed.push((key,bytes));
            }}
            self.cache.prepare(card,&needed)?;set_device(card as i32)?;
            let mut weights=Vec::new();
            for (local,&count) in plan.counts().iter().enumerate() {
                if count==0 {continue;}
                let expert=card as u32+8*local as u32;
                weights.push(crate::r4_grouped_moe::ExpertWeights{expert:expert as u16,tensors:[
                    self.weight(card,expert,0)?,self.weight(card,expert,1)?,self.weight(card,expert,2)?,
                    self.weight(card,expert,3)?,self.weight(card,expert,4)?,self.weight(card,expert,5)?]});
            }
            backend.run(&plan,&weights,recv,output)?;
            self.gemm_calls=self.gemm_calls.saturating_add(cells.len() as u64*3);
            self.quantiser_runs=self.quantiser_runs.saturating_add(2);Ok(())
        })();
        if result.is_ok(){self.poisoned=false;}result
    }
    #[allow(clippy::too_many_arguments)]
    fn compute_grouped_tiled(&mut self,backend:&mut crate::r4_grouped_moe::Backend,card:u8,
        layer:u32,tokens:u32,cells:&[Cell],recv:&DeviceBuf,output:&mut DeviceBuf,hidden:u32,capacity:u32)->Result<()> {
        if self.poisoned {return Err(Error::new("r4-grouped: failed expert compute cannot be reused"));}
        self.poisoned=true;
        let result=(|| {
            crate::r4_grouped_moe::geometry(self.cards,self.hidden,self.inter)?;
            crate::r4_grouped_moe::round_bounded(layer,tokens,capacity)?;
            if hidden!=self.hidden || self.r3_card!=Some(card) || !self.r3_requested {
                return Err(Error::new("r4-grouped: successful owner-specific resident preload required"));
            }
            let plan=crate::r4_group_plan::Plan::build(layer,card,tokens,cells)?;
            if cells.is_empty(){return Ok(());}
            if self.cached_layer!=Some(layer){self.host_bytes.clear();self.cached_layer=Some(layer);self.staged_keys=0;}
            self.stage_experts(layer,cells)?;
            let mut needed=Vec::new();
            for cell in cells {for tensor in 0..6 {
                let key=WeightKey{card,layer,expert:cell.expert as u32,tensor};
                let bytes=self.cache.bytes(&key).ok_or_else(||Error::new("r4-grouped: immutable bank entry missing"))?;
                needed.push((key,bytes));
            }}
            self.cache.prepare(card,&needed)?;set_device(card as i32)?;
            let mut weights=Vec::new();
            for (local,&count) in plan.counts().iter().enumerate() {
                if count==0 {continue;}
                let expert=card as u32+8*local as u32;
                weights.push(crate::r4_grouped_moe::ExpertWeights{expert:expert as u16,tensors:[
                    self.weight(card,expert,0)?,self.weight(card,expert,1)?,self.weight(card,expert,2)?,
                    self.weight(card,expert,3)?,self.weight(card,expert,4)?,self.weight(card,expert,5)?]});
            }
            backend.run_tiled(&plan,&weights,recv,output)?;
            self.gemm_calls=self.gemm_calls.saturating_add(cells.len() as u64*3);
            self.quantiser_runs=self.quantiser_runs.saturating_add(plan.physical_rows().div_ceil(crate::r4_grouped_moe::MAX_ROWS) as u64*2);Ok(())
        })();
        if result.is_ok(){self.poisoned=false;}result
    }

    /// The GEMM arm this compute resolved at construction.
    pub fn arm(&self) -> ExpertGemmArm {
        self.arm
    }

    /// The arm witness the eight-card producer prints next to the eight-card arm.
    ///
    /// `calls` is the number of per-cell projections the arm actually served, so
    /// a line that says `arm=s4` cannot come from the parsed switches alone
    /// (an earlier defect). A run with no cell therefore prints `calls=0`
    /// instead of claiming the arm ran.
    pub fn gemm_witness_line(&self) -> String {
        let gemm = match self.arm {
            ExpertGemmArm::Mma => format!(
                "hy4f-p5b-expert-arm detail=arm=s4 kernel=hy4f_w8a8_gemm_kernel \
                 calls={} quantiser_runs={} judge=none",
                self.gemm_calls, self.quantiser_runs
            ),
            ExpertGemmArm::F32 => format!(
                "hy4f-p5b-expert-arm detail=arm=f32 kernel=grouped_gemm_plain \
                 calls={} quantiser_runs=0 judge=none",
                self.gemm_calls
            ),
        };
        format!("{gemm} {}", self.cache.fields())
    }
}


impl OwnedExpertCompute {
    /// The opt-in M7 batch path: one quantised activation and three grouped block-scaled launches
    /// (gate, up, down) serve all of this card's cells in a round. The per-row swiglu is
    /// intentionally still a loop; batching it is a later, separately judged step.
    fn compute_batched(
        &mut self,
        card: u8,
        layer: u32,
        cells: &[Cell],
        recv: &DeviceBuf,
        oh: &mut DeviceBuf,
        hidden: u32,
    ) -> Result<()> {
        let n = cells.len();
        if n > 8 {
            return Err(Error::new(format!(
                "ep8-moe: the batch path supports at most 8 cells, got {n}"
            )));
        }
        if hidden != self.hidden {
            return Err(Error::new(format!(
                "ep8-moe: the compute was built for hidden={} but the batch says {hidden}",
                self.hidden
            )));
        }
        self.stage_experts(layer, cells)?;
        set_device(card as i32)?;
        let inter = self.inter;
        let hidden = self.hidden;
        let mut gate_w = Vec::with_capacity(n);
        let mut gate_s = Vec::with_capacity(n);
        let mut up_w = Vec::with_capacity(n);
        let mut up_s = Vec::with_capacity(n);
        let mut down_w = Vec::with_capacity(n);
        let mut down_s = Vec::with_capacity(n);
        for cell in cells {
            if cell.card != card {
                return Err(Error::new(format!(
                    "ep8-moe: card {card} was handed a cell owned by card {}",
                    cell.card
                )));
            }
            let expert = cell.expert as u32;
            gate_w.push(self.weight(card, expert, 0)?);
            gate_s.push(self.weight(card, expert, 1)?);
            up_w.push(self.weight(card, expert, 2)?);
            up_s.push(self.weight(card, expert, 3)?);
            down_w.push(self.weight(card, expert, 4)?);
            down_s.push(self.weight(card, expert, 5)?);
        }
        let gate_groups: Vec<grouped_gemm::W8a8Group<'_>> = (0..n)
            .map(|row| grouped_gemm::W8a8Group {
                weight: &gate_w[row],
                scale: &gate_s[row],
                rows: 1,
                in_row_off: row as u32,
                out_row_off: row as u32,
            })
            .collect();
        let up_groups: Vec<grouped_gemm::W8a8Group<'_>> = (0..n)
            .map(|row| grouped_gemm::W8a8Group {
                weight: &up_w[row],
                scale: &up_s[row],
                rows: 1,
                in_row_off: row as u32,
                out_row_off: row as u32,
            })
            .collect();
        let down_groups: Vec<grouped_gemm::W8a8Group<'_>> = (0..n)
            .map(|row| grouped_gemm::W8a8Group {
                weight: &down_w[row],
                scale: &down_s[row],
                rows: 1,
                in_row_off: row as u32,
                out_row_off: row as u32,
            })
            .collect();
        let hidden_groups = hidden.div_ceil(128);
        let inter_groups = inter.div_ceil(128);
        {
            let batch = &mut self.batch[card as usize];
            let stream = &self.streams[card as usize];
            act_quant::act_quant_dynamic_f32(
                stream,
                recv,
                &mut batch.q,
                &mut batch.a_scale,
                n as u32,
                hidden,
                Fp8ScaleFmt::F32,
            )
            .map_err(|e| Error::new(format!("ep8-moe: batch activation quantiser: {e}")))?;
            grouped_gemm::w8a8_grouped_gemm_device(
                stream,
                &batch.q,
                &batch.a_scale,
                &gate_groups,
                &mut batch.gate,
                hidden,
                inter,
                inter_groups,
                hidden_groups,
            )
            .map_err(|e| Error::new(format!("ep8-moe: batched gate gemm: {e}")))?;
            grouped_gemm::w8a8_grouped_gemm_device(
                stream,
                &batch.q,
                &batch.a_scale,
                &up_groups,
                &mut batch.up,
                hidden,
                inter,
                inter_groups,
                hidden_groups,
            )
            .map_err(|e| Error::new(format!("ep8-moe: batched up gemm: {e}")))?;
            for row in 0..n {
                let gate_row = DeviceBuf::from_dev_ptr(
                    batch.gate.ptr_at(row * inter as usize * 4) as *mut std::ffi::c_void,
                    inter as usize * 4,
                );
                let up_row = DeviceBuf::from_dev_ptr(
                    batch.up.ptr_at(row * inter as usize * 4) as *mut std::ffi::c_void,
                    inter as usize * 4,
                );
                let act_row = DeviceBuf::from_dev_ptr(
                    batch.act.ptr_at(row * inter as usize * 4) as *mut std::ffi::c_void,
                    inter as usize * 4,
                );
                let mut act_row = act_row;
                hy4f_kernels::moe::swiglu_mul(stream, &gate_row, &up_row, &mut act_row, inter as usize)
                    .map_err(|e| Error::new(format!("ep8-moe: batched swiglu row {row}: {e}")))?;
            }
            act_quant::act_quant_dynamic_f32(
                stream,
                &batch.act,
                &mut batch.aq,
                &mut batch.aq_scale,
                n as u32,
                inter,
                Fp8ScaleFmt::F32,
            )
            .map_err(|e| Error::new(format!("ep8-moe: batch down quantiser: {e}")))?;
            grouped_gemm::w8a8_grouped_gemm_device(
                stream,
                &batch.aq,
                &batch.aq_scale,
                &down_groups,
                oh,
                inter,
                hidden,
                hidden_groups,
                inter_groups,
            )
            .map_err(|e| Error::new(format!("ep8-moe: batched down gemm: {e}")))?;
            let fence = Event::new_disable_timing()?;
            fence.record(stream)?;
            fence.sync()?;
        }
        self.gemm_calls = self.gemm_calls.saturating_add(3 * n as u64);
        self.quantiser_runs = self.quantiser_runs.saturating_add(3 * n as u64);
        Ok(())
    }
}

impl CardExpertCompute for OwnedExpertCompute {
    fn compute(
        &mut self, card: u8, layer: u32, cells: &[Cell], recv: &DeviceBuf,
        oh: &mut DeviceBuf, hidden: u32,
    ) -> Result<()> {
        if self.poisoned {
            return Err(Error::new("ep8-moe: failed expert compute cannot be reused"));
        }
        self.poisoned = true;
        let result = self.compute_round(card, layer, cells, recv, oh, hidden);
        if result.is_ok() { self.poisoned = false; }
        result
    }
}

impl OwnedExpertCompute {
    fn compute_round(
        &mut self,
        card: u8,
        layer: u32,
        cells: &[Cell],
        recv: &DeviceBuf,
        oh: &mut DeviceBuf,
        hidden: u32,
    ) -> Result<()> {
        if cells.is_empty() {
            return Ok(());
        }
        if card as u32 >= self.cards {
            return Err(Error::new(format!(
                "ep8-moe: the compute was built for {} cards, card {card} is out of range",
                self.cards
            )));
        }
        if hidden != self.hidden {
            return Err(Error::new(format!(
                "ep8-moe: the compute was built for hidden={} but the plan says {hidden}",
                self.hidden
            )));
        }
        if self.r3_legacy_requested && self.r3_legacy_card != Some(card) {
            return Err(Error::new("resident legacy preload requires successful owner-specific preparation"));
        }
        if self.r3_requested && self.r3_card != Some(card) {
            return Err(Error::new("resident expert compute requires successful owner-specific preload"));
        }
        if self.cached_layer != Some(layer) {
            self.host_bytes.clear();
            if !self.cache.persistent() { self.cache.clear(); }
            self.cached_layer = Some(layer);
            self.staged_keys = 0;
        }
        // Admit the full round before any non-owning weight aliases can be queued.
        for cell in cells {
            if cell.card != card {
                return Err(Error::new(format!("ep8-moe: card {card} was handed a cell owned by card {}", cell.card)));
            }
        }
        self.stage_experts(layer, cells)?;
        let mut needed = Vec::with_capacity(cells.len() * EXPERT_TENSOR_NAMES.len());
        for cell in cells {
            for idx in 0..EXPERT_TENSOR_NAMES.len() as u8 {
                let key = WeightKey { card, layer, expert: cell.expert as u32, tensor: idx };
                let bytes = self.cache.bytes(&key).or_else(|| self.host_bytes.get(&(key.expert, idx)).map(|b| b.len()))
                    .ok_or_else(|| Error::new("ep8-moe: a working-set tensor was not staged"))?;
                needed.push((key, bytes));
            }
        }
        self.cache.prepare(card, &needed)?;
        if self.batched && cells.len() > 1 && self.arm == ExpertGemmArm::Mma {
            return self.compute_batched(card, layer, cells, recv, oh, hidden);
        }
        // The host half of this round: every expert tensor the cells below ask for
        // is read once, in parallel, before the first device upload. See
        // MULTI_CARD_HOST_RULE / stage_experts.
        self.stage_experts(layer, cells)?;
        set_device(card as i32)?;
        let arm = self.arm;
        let mut gemm_calls = 0u64;
        let mut quantiser_runs = 0u64;
        let row_bytes = hidden as usize * 4;
        for (row, cell) in cells.iter().enumerate() {
            if cell.card != card {
                return Err(Error::new(format!(
                    "ep8-moe: card {card} was handed a cell owned by card {}",
                    cell.card
                )));
            }
            let expert = cell.expert as u32;
            // The six per-expert tensors, in the single-card path's order; the
            // bytes were staged in parallel by stage_experts above and the device
            // copies are cached per card.
            let gate_w = self.weight(card, expert, 0)?;
            let gate_s = self.weight(card, expert, 1)?;
            let up_w = self.weight(card, expert, 2)?;
            let up_s = self.weight(card, expert, 3)?;
            let down_w = self.weight(card, expert, 4)?;
            let down_s = self.weight(card, expert, 5)?;

            let input = DeviceBuf::from_dev_ptr(
                recv.ptr_at(row * row_bytes) as *mut std::ffi::c_void,
                row_bytes,
            );
            let stream = &self.streams[card as usize];
            let scratch = &mut self.scratch[card as usize];
            expert_gemm(
                arm,
                stream,
                &input,
                hidden,
                self.inter,
                &gate_w,
                &gate_s,
                &mut scratch.gate,
                &mut scratch.q,
                &mut scratch.s,
            )
            .map_err(|e| Error::new(format!("ep8-moe: gate gemm: {e}")))?;
            gemm_calls += 1;
            if arm == ExpertGemmArm::Mma {
                quantiser_runs += 1;
            }
            expert_gemm(
                arm,
                stream,
                &input,
                hidden,
                self.inter,
                &up_w,
                &up_s,
                &mut scratch.up,
                &mut scratch.q,
                &mut scratch.s,
            )
            .map_err(|e| Error::new(format!("ep8-moe: up gemm: {e}")))?;
            gemm_calls += 1;
            if arm == ExpertGemmArm::Mma {
                quantiser_runs += 1;
            }
            hy4f_kernels::moe::swiglu_mul(
                stream,
                &scratch.gate,
                &scratch.up,
                &mut scratch.act,
                self.inter as usize,
            )
            .map_err(|e| Error::new(format!("ep8-moe: swiglu: {e}")))?;
            expert_gemm(
                arm,
                stream,
                &scratch.act,
                self.inter,
                hidden,
                &down_w,
                &down_s,
                &mut scratch.y,
                &mut scratch.q,
                &mut scratch.s,
            )
            .map_err(|e| Error::new(format!("ep8-moe: down gemm: {e}")))?;
            gemm_calls += 1;
            if arm == ExpertGemmArm::Mma {
                quantiser_runs += 1;
            }
            // SAFETY: both addresses are interior pointers of live allocations; the
            // source row is `hidden` f32 and the destination row is the same width.
            //
            // Stream-ordered: the copy is queued after this cell's down GEMM/swiglu,
            // and the next cell's GEMM is queued after the copy, so `scratch.y` is safe
            // to reuse without a host sync. Fencing the stream here serialised every
            // cell (1824 cells/pass) and left the GPU idle between them.
            unsafe {
                d2d_async(stream, oh.ptr_mut_at(row * row_bytes), scratch.y.ptr(), row_bytes)?;
            }
        }
        // One fence per round, not per cell: the async copies are ordered after each
        // cell's down GEMM and before the next cell's GEMM on the same stream, and the
        // caller must not observe `oh` before the last copy completes. The old code
        // also blocked on a synchronous copy per cell, which serialised every cell.
        let stream = &self.streams[card as usize];
        let fence = Event::new_disable_timing()?;
        fence.record(stream)?;
        fence.sync()?;
        self.gemm_calls = self.gemm_calls.saturating_add(gemm_calls);
        self.quantiser_runs = self.quantiser_runs.saturating_add(quantiser_runs);
        Ok(())
    }
}

/// One per-cell FP8 projection through the arm the process selected.
///
/// `F32` is byte-for-byte the pre-w8a8 `grouped_gemm` `Plain` call. `Mma` quantises
/// the single activation row with the same f32 activation-quantiser entry the single-card path uses
/// and hands the e4m3 bytes + 1x128 scales to the block-scaled w8a8 kernel, so the
/// eight-card expert output is the same value the single-card walk produces for
/// the same cell.
#[allow(clippy::too_many_arguments)]
fn expert_gemm(
    arm: ExpertGemmArm,
    stream: &Stream,
    x: &DeviceBuf,
    in_dim: u32,
    out_dim: u32,
    weight: &DeviceBuf,
    scale: &DeviceBuf,
    out: &mut DeviceBuf,
    q: &mut DeviceBuf,
    q_scale: &mut DeviceBuf,
) -> Result<()> {
    match arm {
        ExpertGemmArm::F32 => grouped_gemm::grouped_gemm_device(
            stream,
            x,
            weight,
            scale,
            out,
            1,
            in_dim,
            out_dim,
            GroupedGemmKind::Plain,
        )
        .map_err(|e| Error::new(format!("ep8-moe: grouped gemm: {e}"))),
        ExpertGemmArm::Mma => {
            act_quant::act_quant_dynamic_f32(
                stream,
                x,
                q,
                q_scale,
                1,
                in_dim,
                Fp8ScaleFmt::F32,
            )
            .map_err(|e| Error::new(format!("ep8-moe: block-scaled activation quantiser: {e}")))?;
            let (scale_rows, scale_cols) = fp8_layout::scale_shape(out_dim, in_dim);
            grouped_gemm::w8a8_gemm_device(
                stream,
                q,
                q_scale,
                weight,
                scale,
                out,
                1,
                in_dim,
                out_dim,
                scale_rows,
                scale_cols,
            )
            .map_err(|e| Error::new(format!("ep8-moe: block-scaled w8a8 gemm: {e}")))
        }
    }
}

/// A named refusal line for the sharded step.
pub fn refusal(reason: &str, detail: &str) -> String {
    format!(
        "hy4f-p5b-moe-shard FAIL reason={reason} detail={}",
        crate::p5b_device::sanitize_detail(detail)
    )
}

/// The uniform per-card expert count the plan layer proves (the owner table is the
/// same one the split line reports), kept here so a caller does not retype it.
pub fn per_card_experts() -> usize {
    EP8_PER_CARD_EXPERTS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owners_uniform(cards: u32, n_tok: u32) -> Vec<u8> {
        (0..n_tok).map(|t| (t % cards) as u8).collect()
    }

    fn selection(n_tok: u32, k: u32) -> (Vec<u32>, Vec<f32>) {
        let picked: Vec<u32> =
            (0..n_tok * k).map(|i| (i * 7 + 3) % EP8_EXPERTS_PER_LAYER).collect();
        let wts: Vec<f32> = (0..n_tok * k).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
        (picked, wts)
    }

    fn expert_row(hidden: u32, expert: u32) -> Vec<f32> {
        (0..hidden as usize)
            .map(|j| expert as f32 * 0.5 + (j % 13) as f32 * 0.125)
            .collect()
    }

    #[test]
    fn every_cell_lands_on_exactly_one_owner_and_one_row() {
        let cards = 8;
        let n_tok = 8;
        let k = ROUTED_TOP_K as u32;
        let (picked, wts) = selection(n_tok, k);
        let plan =
            MoeShardPlan::build(cards, 3, n_tok, &picked, &wts, &owners_uniform(cards, n_tok))
                .expect("a uniform owner table routes every cell");
        plan.check().expect("the partition is a permutation");
        assert_eq!(plan.cells.iter().flatten().count(), (n_tok * k) as usize);
        assert_eq!(plan.dispatch_segments().len(), (n_tok * k) as usize);
        assert_eq!(plan.combine_segments().len(), (n_tok * k) as usize);
        let total: u32 = (0..cards).map(|c| plan.recv_rows(c)).sum();
        assert_eq!(total, n_tok * k);
        let hidden_total: u32 = (0..cards).map(|c| plan.hidden_rows(c)).sum();
        assert_eq!(hidden_total, n_tok * k);
    }

    #[test]
    fn a_card_only_receives_experts_it_owns() {
        let cards = 8;
        let (picked, wts) = selection(cards, ROUTED_TOP_K as u32);
        let plan =
            MoeShardPlan::build(cards, 5, cards, &picked, &wts, &owners_uniform(cards, cards))
                .expect("the plan builds");
        let split = ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, EP8_LAYERS, cards as u8).unwrap();
        for card in 0..cards {
            for c in plan.cells(card) {
                assert_eq!(split.owner(5, c.expert as u32), card as u8);
            }
        }
    }

    #[test]
    fn the_home_walk_is_slot_order_and_matches_the_single_card_accumulator() {
        let cards = 8;
        let n_tok = 1;
        let k = ROUTED_TOP_K as u32;
        let (picked, wts) = selection(n_tok, k);
        let plan =
            MoeShardPlan::build(cards, 9, n_tok, &picked, &wts, &owners_uniform(cards, n_tok))
                .expect("one token routes");

        // A synthetic per-expert output: the sharded per-cell rows and the
        // single-card per-slot rows are the same function of the expert id, which is
        // what the real kernels produce for the same expert and the same input.
        let mut per_cell: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cards as usize];
        for card in 0..cards {
            for c in plan.cells(card) {
                per_cell[card as usize].push(expert_row(plan.hidden(), c.expert as u32));
            }
        }
        let sharded = plan.replay_combine(&per_cell).expect("the replay runs");
        assert_eq!(sharded.len(), n_tok as usize);

        // The single-card walk: accumulate `w[slot] * row(picked[slot])` in slot order
        // in f64 and narrow once, exactly `mlp_device`.
        let hidden = plan.hidden() as usize;
        let mut acc = vec![0f64; hidden];
        for s in 0..k as usize {
            let y = expert_row(plan.hidden(), picked[s]);
            for (o, v) in acc.iter_mut().zip(y.iter()) {
                *o += wts[s] as f64 * (*v as f64);
            }
        }
        for (a, b) in sharded[0].iter().zip(acc.iter()) {
            assert_eq!(a.to_bits(), (*b as f32).to_bits(), "bitwise equal to the local walk");
        }

        let walk = plan.token_walk(0);
        assert_eq!(walk.len(), k as usize);
        for (i, (slot, _, _)) in walk.iter().enumerate() {
            assert_eq!(*slot as usize, i);
        }
    }

    #[test]
    fn the_segment_replay_matches_the_plan_offsets() {
        let cards = 4;
        let n_tok = 4;
        let k = ROUTED_TOP_K as u32;
        let (picked, wts) = selection(n_tok, k);
        let plan =
            MoeShardPlan::build(cards, 7, n_tok, &picked, &wts, &owners_uniform(cards, n_tok))
                .expect("the plan builds");
        // One distinguishable byte pattern per token.
        let rows: Vec<Vec<u8>> = (0..n_tok)
            .map(|t| vec![(t + 1) as u8; plan.row_bytes() as usize])
            .collect();
        let recv = plan.replay_dispatch(&rows).expect("the dispatch replays");
        let total_recv: usize = recv.iter().map(|v| v.len()).sum();
        assert_eq!(total_recv, (n_tok * k) as usize * plan.row_bytes() as usize);
        // Every receive row carries the pattern of the token the plan assigned it.
        let row_bytes = plan.row_bytes() as usize;
        for card in 0..cards {
            for (i, cell) in plan.cells(card).iter().enumerate() {
                let off = i * row_bytes;
                assert_eq!(
                    &recv[card as usize][off..off + row_bytes],
                    rows[cell.token as usize].as_slice(),
                    "card {card} row {i} carries token {}'s activation",
                    cell.token
                );
            }
        }
    }

    #[test]
    fn the_partition_refuses_an_out_of_range_or_mis_sized_selection() {
        let (picked, wts) = selection(8, ROUTED_TOP_K as u32);
        let mut bad = picked.clone();
        bad[0] = EP8_EXPERTS_PER_LAYER;
        assert!(MoeShardPlan::build(8, 0, 8, &bad, &wts, &owners_uniform(8, 8)).is_err());
        assert!(
            MoeShardPlan::build(8, 0, 8, &picked[..3], &wts[..3], &owners_uniform(8, 8)).is_err()
        );
        assert!(MoeShardPlan::build(1, 0, 8, &picked, &wts, &owners_uniform(8, 8)).is_err());
        assert!(MoeShardPlan::build(8, 0, 0, &[], &[], &[]).is_err());
    }

    #[test]
    fn a_zero_slot_card_is_legal_and_reported() {
        let cards = 8;
        let k = ROUTED_TOP_K as u32;
        let picked: Vec<u32> = (0..k).map(|s| s * 8).collect();
        let wts: Vec<f32> = vec![1.0; k as usize];
        let plan = MoeShardPlan::build(cards, 0, 1, &picked, &wts, &[0]).expect("routes");
        plan.check().expect("zero-slot cards are legal");
        let per_card = plan.selected_experts_per_card();
        assert_eq!(per_card.iter().sum::<u32>(), k);
        assert_eq!(per_card[0], k);
        assert!(plan.cells(cards - 1).is_empty());
    }

    #[test]
    fn the_scope_line_names_the_attention_gate_it_was_given_and_carries_no_threshold() {
        let report = MoeShardReport {
            cards: 8,
            layer: 3,
            trunk_layer: 3,
            n_tok: 1,
            cells: 8,
            recv_rows: 8,
            sym_vs_d2d_bitwise: Some(true),
            sym_first_diff: None,
            comb_rows: vec![8, 0, 0, 0, 0, 0, 0, 0],
            peer: "sym",
            sym_note: None,
            attention_gate_owned: false,
        };
        let line = report.line();
        assert!(line.starts_with("hy4f-p5b-moe-shard detail="));
        assert!(line.contains("owned_only=yes"));
        // Placement stays the honest replicated label: a round that was not told
        // the run's gate state must not claim it either.
        assert!(line.contains("attention=replicated"), "{line}");
        assert!(line.contains("attention_gate=none"), "{line}");
        assert!(line.contains("shared_expert=replicated"));
        assert!(line.contains("sym_vs_d2d=bitwise"));
        assert!(!line.contains("sym_first_diff"), "a bitwise round names no diff");
        assert!(!line.contains("<="), "the line carries no threshold");
        assert!(!line.contains(">="), "the line carries no threshold");

        // ... and a round told the run's stage gate is load bearing says exactly
        // that, without moving the placement scope.
        let mut owned = report.clone();
        owned.attention_gate_owned = true;
        let line = owned.line();
        assert!(line.contains("attention_gate=owned"), "{line}");
        assert!(
            line.contains("attention=replicated"),
            "the gate witness must not inflate the placement scope: {line}"
        );
    }

    #[test]
    fn a_differing_round_names_the_first_byte_and_a_bitwise_round_does_not() {
        // The honesty rule: `differ` must carry the first offending byte, and
        // `bitwise` is only ever printed when the byte comparison said so.
        let mut report = MoeShardReport {
            cards: 8,
            layer: 0,
            trunk_layer: 3,
            n_tok: 1,
            cells: 8,
            recv_rows: 8,
            sym_vs_d2d_bitwise: Some(false),
            sym_first_diff: Some("recv:card2:byte16".to_string()),
            comb_rows: vec![8, 0, 0, 0, 0, 0, 0, 0],
            peer: "sym",
            sym_note: None,
            attention_gate_owned: false,
        };
        let line = report.line();
        assert!(line.contains("sym_vs_d2d=differ"), "{line}");
        assert!(line.contains("sym_first_diff=recv:card2:byte16"), "{line}");
        // A `bitwise` claim with a diff attached is a contradiction and must not
        // print the stale diff.
        report.sym_vs_d2d_bitwise = Some(true);
        let line = report.line();
        assert!(line.contains("sym_vs_d2d=bitwise"), "{line}");
        assert!(!line.contains("sym_first_diff"), "{line}");
    }

    #[test]
    fn the_byte_difference_is_the_first_and_length_aware() {
        assert_eq!(first_byte_diff("recv", 0, b"abc", b"abc"), None);
        assert_eq!(
            first_byte_diff("recv", 2, b"abc", b"abd").as_deref(),
            Some("recv:card2:byte2")
        );
        assert_eq!(
            first_byte_diff("comb", 7, b"ab", b"abc").as_deref(),
            Some("comb:card7:len2vs3")
        );
    }

    #[test]
    fn the_refusal_is_one_line_and_names_the_reason() {
        let line = refusal(REASON_NO_CUDA, "the producer was built without nvcc");
        assert!(line.starts_with("hy4f-p5b-moe-shard FAIL reason=no-cuda-build"));
        assert_eq!(line.lines().count(), 1);
        assert!(!line.contains("OK"));
    }

    // -----------------------------------------------------------------------
    // The user's standing rule: on B200 a multi-card test must not serialise its
    // host work. These tests are the gate; each carries its constructive negative.
    // -----------------------------------------------------------------------

    #[test]
    fn the_tensor_name_table_is_the_bases_plus_scale_suffix() {
        assert_eq!(EXPERT_TENSOR_BASES.len() * 2, EXPERT_TENSOR_NAMES.len());
        let built = expert_tensor_names();
        for (i, (got, want)) in built.iter().zip(EXPERT_TENSOR_NAMES.iter()).enumerate() {
            assert_eq!(
                got, want,
                "the tensor name at index {i} drifted between the table and the \
                 bases+SCALE_SUFFIX builder"
            );
        }
        assert!(built[1].ends_with(SCALE_SUFFIX), "{}", built[1]);
        assert!(built[3].ends_with(SCALE_SUFFIX), "{}", built[3]);
        assert!(built[5].ends_with(SCALE_SUFFIX), "{}", built[5]);
        assert!(!built[0].ends_with(SCALE_SUFFIX), "{}", built[0]);
    }

    #[test]
    fn the_multi_card_host_path_table_is_non_empty_and_fully_parallel() {
        let paths = multi_card_host_paths();
        check_multi_card_host_parallelism(&paths).expect("the landed table must be threaded");
        assert!(
            paths
                .iter()
                .any(|p| p.path.contains("OwnedExpertCompute::stage_experts")),
            "the owned-expert read staging must be in the table"
        );
        assert!(
            paths
                .iter()
                .any(|p| p.path.contains("HostBytes::bytes_for_many")),
            "the per-layer streamed upload must be in the table"
        );
        assert!(
            paths.iter().all(|p| !p.helper.is_empty()),
            "every path must name the parallel helper that carries it"
        );
        // Constructive negative 1: a serial entry is refused by name.
        let mut with_serial = paths.clone();
        with_serial.push(MultiCardHostPath {
            path: "ep8_moe.rs:a-future-serial-loop",
            helper: "none",
            threaded: false,
        });
        let err = check_multi_card_host_parallelism(&with_serial)
            .expect_err("a serial multi-card host path must be refused");
        let msg = err.to_string();
        assert!(msg.contains("a-future-serial-loop"), "{msg}");
        assert!(msg.contains(MULTI_CARD_HOST_RULE), "{msg}");
        // Constructive negative 2: an empty table is refused (an unregistered path
        // must not read as "nothing to check").
        assert!(check_multi_card_host_parallelism(&[]).is_err());
    }

    #[test]
    fn a_multi_card_staging_step_refuses_a_single_worker() {
        // The violation: eight cards, many keys, one host worker.
        let err = check_multi_card_host_staging(8, 1, 48)
            .expect_err("8 cards staged on 1 worker must be refused");
        let msg = err.to_string();
        assert!(msg.contains("8 cards"), "{msg}");
        assert!(msg.contains(MULTI_CARD_HOST_RULE), "{msg}");
        // Zero workers is not a split either.
        assert!(check_multi_card_host_staging(8, 0, 48).is_err());
        // The landed shape: eight cards over at least two workers.
        check_multi_card_host_staging(8, 2, 48).expect("2 workers is a split");
        check_multi_card_host_staging(8, EP8_STAGE_THREADS, 48).expect("the capped split passes");
        // Exemptions, each named: the single-card path is out of the rule's scope,
        // and a step with a single key has nothing to split.
        check_multi_card_host_staging(1, 1, 48).expect("one card is out of scope");
        check_multi_card_host_staging(8, 1, 1).expect("a single key cannot be split");
        // The gate's own witness line: the multi-card staging step goes through
        // the parallel helper and refuses a single worker.
        println!(
            "hy4f-host-parallel OK rule={MULTI_CARD_HOST_RULE} path=ep8_moe::OwnedExpertCompute::stage_experts \
             helper=stage_keys_parallel workers_8cards={} min=2 gate=check_multi_card_host_staging judge=none",
            expert_stage_workers(8)
        );
    }

    #[test]
    fn expert_stage_workers_are_never_serial_for_multi_card() {
        assert!(expert_stage_workers(8) >= 2, "8 cards must ask for >= 2 workers");
        assert!(expert_stage_workers(8) <= EP8_STAGE_THREADS);
        assert!(expert_stage_workers(2) >= 2, "2 cards must ask for >= 2 workers");
        assert!(expert_stage_workers(1) >= 1);
        assert!(expert_stage_workers(1) <= EP8_STAGE_THREADS);
    }

    #[test]
    fn an_expert_upload_must_be_fed_by_the_parallel_staging() {
        // Constructive negative: an unstaged key is refused by name.
        let err = check_expert_bytes_staged("model.layers.3.mlp.experts.7.up_proj.weight", false)
            .expect_err("an unstaged key must be refused");
        let msg = err.to_string();
        assert!(msg.contains("up_proj.weight"), "{msg}");
        assert!(msg.contains("stage_keys_parallel"), "{msg}");
        assert!(msg.contains(MULTI_CARD_HOST_RULE), "{msg}");
        check_expert_bytes_staged("model.layers.3.mlp.experts.7.up_proj.weight", true)
            .expect("a staged key passes");
    }

    #[test]
    fn stage_keys_parallel_is_order_and_byte_identical_to_the_serial_loop() {
        let keys: Vec<u32> = (0..37).collect();
        let read = |k: &u32| Ok(vec![(*k % 251) as u8; 1 + (*k as usize % 5)]);
        let serial: Vec<Vec<u8>> = keys
            .iter()
            .map(|k| read(k).expect("the serial reference read"))
            .collect();
        for workers in [1usize, 2, 3, 5, 8, 37, 64] {
            let got = stage_keys_parallel(&keys, workers, read).expect("the split reads");
            assert_eq!(got, serial, "workers={workers} changed the order or the bytes");
        }
        // Empty input and a single key are not split points.
        assert!(stage_keys_parallel::<u32, _>(&[], 8, read)
            .expect("an empty key list reads")
            .is_empty());
        let one = stage_keys_parallel(&[9u32], 8, read).expect("one key reads");
        assert_eq!(one, vec![vec![9u8; 5]]);
        // Constructive negative: a worker's named error is not swallowed and no
        // partial vector is returned (the staging helper is all-or-nothing, the
        // same contract the serial loop has).
        let failing = |k: &u32| {
            if *k == 11 {
                Err(Error::new("ep8-moe: no such expert tensor"))
            } else {
                Ok(vec![*k as u8])
            }
        };
        let err = stage_keys_parallel(&keys, 4, failing)
            .expect_err("a failing key must refuse the whole staging step");
        assert!(err.to_string().contains("no such expert tensor"), "{err}");
    }

    #[test]
    fn the_sharded_expert_gemm_follows_the_switch_and_refuses_s2() {
        let off = w8a8::W8a8Switches::parse(None, None).expect("the default switches parse");
        assert_eq!(expert_gemm_arm(off).expect("off resolves"), ExpertGemmArm::F32);
        let s4 = w8a8::W8a8Switches::parse(Some("1"), Some("1")).expect("mma arm parses");
        assert_eq!(expert_gemm_arm(s4).expect("mma arm resolves"), ExpertGemmArm::Mma);
        let s2 = w8a8::W8a8Switches::parse(Some("1"), Some("0")).expect("the bridge arm parses");
        let err = expert_gemm_arm(s2).expect_err("the sharded bridge arm must refuse");
        assert!(
            err.to_string().contains("no quantise->dequantise bridge"),
            "{err}"
        );
    }
}


/// Geometry is fixed for the lifetime of reusable communication storage.
fn check_round_geometry(current: &MoeShardPlan, next: &MoeShardPlan) -> Result<()> {
    if current.cards() != next.cards() || current.hidden() != next.hidden()
        || current.n_tok() != next.n_tok() || current.k() != next.k() {
        return Err(Error::new("ep8-moe: replacement plan changes reserved round geometry"));
    }
    Ok(())
}

#[cfg(test)]
mod reusable_round_tests {
    use super::*;
    #[test]
    fn rerouting_and_owner_changes_preserve_geometry_but_not_active_extents() {
        let w = [0.125; 8];
        let a = MoeShardPlan::build(8, 0, 1, &[0,1,2,3,4,5,6,7], &w, &[0]).unwrap();
        let b = MoeShardPlan::build(8, 1, 1, &[32,64,96,128,160,192,224,255], &w, &[7]).unwrap();
        check_round_geometry(&a, &b).unwrap();
        assert_ne!(a.comb_rows(0), b.comb_rows(0));
        for p in [&a, &b] {
            let rows = p.n_tok() * p.k();
            for card in 0..p.cards() {
                assert!(p.recv_rows(card) <= rows);
                assert!(p.hidden_rows(card) <= rows);
                assert!(p.comb_rows(card) <= rows);
            }
            let input = vec![vec![0x3f; p.row_bytes() as usize]];
            let active = p.replay_dispatch(&input).unwrap();
            for (card, bytes) in active.iter().enumerate() {
                assert_eq!(bytes.len(), p.recv_rows(card as u32) as usize * p.row_bytes() as usize);
            }
        }
        let two = MoeShardPlan::build(8, 0, 2, &[0;16], &[0.125;16], &[0,1]).unwrap();
        assert!(check_round_geometry(&a, &two).is_err());
        let four = MoeShardPlan::build(4, 0, 1, &[0,1,2,3,4,5,6,7], &w, &[0]).unwrap();
        assert!(check_round_geometry(&a, &four).is_err());
    }
}


/// Selects the independent per-card executor without changing expert arithmetic.
/// One executor lives per process, so the size gap between the variants costs nothing.
#[allow(clippy::large_enum_variant)]
pub(crate) enum ExpertExecutor {
    Serial(OwnedExpertCompute),
    Workers(card_workers::OwnedExpertWorkers),
}

impl ExpertExecutor {
    pub fn new(cards: u32, hidden: u32, inter: u32, source: Box<dyn ExpertTensorSource + Send + Sync>) -> Result<Self> {
        match std::env::var("HY4F_EP8_CARD_WORKERS").as_deref() {
            Err(_) | Ok("0") => Ok(Self::Serial(OwnedExpertCompute::new(cards, hidden, inter, source)?)),
            Ok("1") => Ok(Self::Workers(card_workers::OwnedExpertWorkers::new(cards, hidden, inter, source)?)),
            Ok(_) => Err(Error::new("ep8-workers: HY4F_EP8_CARD_WORKERS must be 0 or 1")),
        }
    }
    pub fn gemm_witness_line(&self) -> String {
        match self {
            Self::Serial(compute) => format!("{} card_workers=0", compute.gemm_witness_line()),
            Self::Workers(workers) => workers.witness_line(),
        }
    }
}

impl CardExpertCompute for ExpertExecutor {
    fn compute(&mut self, card: u8, layer: u32, cells: &[Cell], recv: &DeviceBuf, output: &mut DeviceBuf, hidden: u32) -> Result<()> {
        match self {
            Self::Serial(compute) => compute.compute(card, layer, cells, recv, output, hidden),
            Self::Workers(workers) => workers.compute(card, layer, cells, recv, output, hidden),
        }
    }
    fn compute_all(&mut self, layer: u32, rounds: &mut [CardRound<'_>], hidden: u32) -> Result<()> {
        match self {
            Self::Serial(compute) => compute.compute_all(layer, rounds, hidden),
            Self::Workers(workers) => workers.compute_all(layer, rounds, hidden),
        }
    }
}


impl MoeShardDevice {
    /// Device-input / device-output refinement of the existing expert round.
    /// Inputs must have completed their producing streams before this call.
    /// The caller retains every owner until ALL card actors and P2P legs drain.
    /// This strict opt-in entry refuses peer degradation and host comparison;
    /// the legacy `run` behavior is unchanged.
    pub fn run_device(
        &mut self,
        compute: &mut OwnedExpertWorkers,
        payloads: &mut DevicePayloadWorkers,
        inputs: &[(u8, DeviceBuf)],
    ) -> Result<Vec<(u8, DeviceBuf)>> {
        self.run_device_transport(compute, payloads, inputs, false)
    }

    /// Explicit fixed-row transport variant; all original completion fences remain.
    pub fn run_device_parallel(
        &mut self,
        compute: &mut OwnedExpertWorkers,
        payloads: &mut DevicePayloadWorkers,
        inputs: &[(u8, DeviceBuf)],
    ) -> Result<Vec<(u8, DeviceBuf)>> {
        self.run_device_transport(compute, payloads, inputs, true)
    }

    fn copy_device_leg(&mut self, combine: bool, parallel: bool) -> Result<()> {
        let segments = if combine { self.plan.combine_segments() } else { self.plan.dispatch_segments() };
        if parallel {
            let capacities = std::array::from_fn(|index| {
                let card = &self.bufs[index / 4];
                match index % 4 {
                    0 => card.hidden.bytes(), 1 => card.recv.bytes(),
                    2 => card.oh.bytes(), 3 => card.comb.bytes(), _ => unreachable!(),
                }
            });
            if segments.len()>64 && self.token_capacity.is_some() {
                hy4f_kernels::r4_parallel_copy::copy_bounded(&mut self.desc,&self.bufs[0].table,segments,&capacities)?;
            } else {
                hy4f_kernels::r4_parallel_copy::copy(&mut self.desc, &self.bufs[0].table, segments, &capacities)?;
            }
        } else {
            sym::sym_copy_across_batched(&mut self.desc, &self.bufs[0].table, segments)?;
        }
        Ok(())
    }

    fn run_device_transport(
        &mut self,
        compute: &mut OwnedExpertWorkers,
        payloads: &mut DevicePayloadWorkers,
        inputs: &[(u8, DeviceBuf)],
        parallel: bool,
    ) -> Result<Vec<(u8, DeviceBuf)>> {
        if self.poisoned {
            return Err(Error::new("r4-payload: failed round cannot be reused"));
        }
        if self.compare {
            return Err(Error::new(
                "r4-payload: explicit HY4F_EP8_SHARD_COMPARE=0 required",
            ));
        }
        self.poisoned = true;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if !self.peer_all {
                return Err(Error::new(
                    "r4-payload: peer access unavailable; strict policy refuses fallback",
                ));
            }
            compute.prepare_r4_round(&self.plan)?;
            payloads.stage(&self.plan, &mut self.bufs, inputs)?;
            set_device(0)?;
            clear_latched("r4-payload symmetric dispatch boundary")?;
            self.copy_device_leg(false, parallel)?;
            self.fence_sym_launch()?;
            let mut rounds: Vec<_> = self
                .bufs
                .iter_mut()
                .enumerate()
                .map(|(owner, slot)| CardRound {
                    card: owner as u8,
                    cells: self.plan.cells(owner as u32),
                    recv: &slot.recv,
                    output: &mut slot.oh,
                })
                .collect();
            compute.compute_all(self.plan.tensor_layer(), &mut rounds, self.plan.hidden())?;
            set_device(0)?;
            self.copy_device_leg(true, parallel)?;
            self.fence_sym_launch()?;
            payloads.finish(&self.plan, &self.bufs)
        }))
        .unwrap_or_else(|_| Err(Error::new("r4-payload: device round panicked")));
        // Card actors fence even when their handler fails. The remaining borrowed
        // work is the original symmetric launch on GPU0's per-thread stream.
        let drained = set_device(0)
            .map_err(Error::from)
            .and_then(|_| self.fence_sym_launch());
        if let Err(failure) = drained {
            eprintln!("r4-payload: symmetric final fence failed: {failure}; aborting with live input and slots");
            std::process::abort();
        }
        if result.is_ok() {
            self.poisoned = false;
        } else {
            payloads.poison();
        }
        result
    }
}

fn check_round_capacity(current:&MoeShardPlan,next:&MoeShardPlan,capacity:u32)->Result<()> {
    if !(1..=512).contains(&capacity) || current.cards()!=8 || current.hidden()!=6144 || current.k()!=8
        || current.cards()!=next.cards() || current.hidden()!=next.hidden() || current.k()!=next.k()
        || current.n_tok()>capacity || next.n_tok()>capacity {
        return Err(Error::new("ep8-moe: bounded replacement changes fixed geometry or exceeds explicit token capacity"));
    }
    Ok(())
}
fn check_round_slots(plan:&MoeShardPlan,card:u32,slots:[usize;7],descriptor:usize)->Result<()> {
    if card>=plan.cards() {return Err(Error::new("ep8-moe: bounded slot card exceeds inventory"));}
    let width=plan.row_bytes() as usize;
    let needed=[plan.hidden_rows(card),plan.recv_rows(card),plan.recv_rows(card),plan.recv_rows(card),plan.comb_rows(card),plan.comb_rows(card)]
        .map(|rows|rows as usize*width);
    let segments=plan.dispatch_segments().len().max(plan.combine_segments().len());
    if slots[..6].iter().zip(needed).any(|(&actual,need)|actual<need)
        || slots[6]<sym::sym_table_bytes(plan.cards()) || descriptor<segments*std::mem::size_of::<SymSeg>() {
        return Err(Error::new("ep8-moe: bounded replacement exceeds a real payload, table or descriptor extent"));
    }
    Ok(())
}
#[cfg(test)]
mod bounded_round_tests {
    use super::*;
    fn plan(tokens:u32,active:u8)->MoeShardPlan {
        let picked:Vec<_>=(0..tokens).flat_map(|t|(0..8).map(move|slot|(17*t+19*slot)%256)).collect();
        let owners:Vec<_>=(0..tokens).map(|t|(t%active as u32) as u8).collect();
        MoeShardPlan::build(8,0,tokens,&picked,&vec![0.125;tokens as usize*8],&owners).unwrap()
    }
    #[test]
    fn fixed_capacity_survives_prefill_decode_and_next_request_without_shrinking() {
        for (capacity,active,counts) in [(3,1,vec![3,1,1,3,1]),(24,8,vec![24,8,8,24,8]),(512,8,vec![512,8,256,24,512])] {
            let mut current=plan(counts[0],active);
            let payload=capacity as usize*8*6144*4;
            let mut slots=[payload;7];slots[6]=sym::sym_table_bytes(8);
            let descriptor=capacity as usize*8*std::mem::size_of::<SymSeg>();
            for count in counts {
                let next=plan(count,active);check_round_capacity(&current,&next,capacity).unwrap();
                for card in 0..8 {check_round_slots(&next,card,slots,descriptor).unwrap();}
                current=next;
            }
            assert!(check_round_capacity(&current,&plan(capacity+1,active),capacity).is_err());
        }
        let three=plan(3,1);let one=plan(1,1);
        assert!(check_round_geometry(&three,&one).is_err());
        check_round_capacity(&three,&one,3).unwrap();
        for capacity in [0,513,u32::MAX] {assert!(check_round_capacity(&three,&one,capacity).is_err());}
    }
    #[test]
    fn every_real_slot_table_and_descriptor_is_checked_before_plan_mutation() {
        let next=plan(24,8);let mut slots=[24*8*6144*4;7];slots[6]=sym::sym_table_bytes(8);
        let desc=24*8*std::mem::size_of::<SymSeg>();
        for card in 0..8 {
            let needed=[next.hidden_rows(card),next.recv_rows(card),next.recv_rows(card),next.recv_rows(card),next.comb_rows(card),next.comb_rows(card)];
            for (slot,&rows) in needed.iter().enumerate() {
                if rows==0 {continue;}
                let mut short=slots;short[slot]=rows as usize*6144*4-1;
                assert!(check_round_slots(&next,card,short,desc).is_err());
            }
            let mut short=slots;short[6]-=1;assert!(check_round_slots(&next,card,short,desc).is_err());
            let required=next.dispatch_segments().len().max(next.combine_segments().len())*std::mem::size_of::<SymSeg>();
            assert!(check_round_slots(&next,card,slots,required-1).is_err());
        }
        assert!(check_round_slots(&next,8,slots,desc).is_err());
        let four=MoeShardPlan::build(4,0,1,&[0,1,2,3,4,5,6,7],&[0.125;8],&[0]).unwrap();
        assert!(check_round_capacity(&next,&four,24).is_err());
    }
}

#[path="r4_device_transport.rs"]
mod r4_device_transport;
pub(crate) use r4_device_transport::DeviceRouteTransport;
#[path="r4_moe_segment.rs"]
pub(crate) mod r4_moe_segment;
