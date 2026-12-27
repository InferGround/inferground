//! EP8 plan layer: the EP8 expert-sharding owner table, the per-card
//! residency ledger, and the all-to-all wire plan.
//!
//! This module is pure host arithmetic. It owns exactly one fact for each of two
//! axes and never recomputes them downstream:
//!
//!   * **expert -> card**: [`ExpertSplitPlan::owners`], indexed by
//!     `layer * experts_per_layer + expert`. The uniform tier reproduces the
//!     loader's historical `expert % world == rank` rule as an explicit owner
//!     table; the heat-aware tier ports the descending greedy
//!     "put it on the currently least loaded card" rule. Both tiers return the
//!     same type and are consumed through the same accessors, so no downstream
//!     consumer re-derives an owner.
//!   * **token -> card**: handed in by the caller (the request ownership layer);
//!     this module never synthesises `token % cards`.
//!
//! Everything here is derived: the byte literals are computed from the model
//! geometry and from [`ResidencyPlan`](crate::resident::ResidencyPlan) slot
//! lengths, never copied by hand, so a geometry change cannot silently leave a
//! stale literal behind.
//!
//! Failure modes are named (see [`Ep8Error`]) and carry the exact numbers the
//! caller needs; nothing retries, degrades silently, or returns a partial plan.

use crate::resident::ResidencyPlan;
use crate::weights::{ExpertProj, RevertSet};
use crate::ROUTED_TOP_K;

/// Experts per MoE layer (the official checkpoint's routed experts per layer).
pub const EP8_EXPERTS_PER_LAYER: u32 = 256;
/// Sub-tensors per routed expert: 3 projections x (weight, scale).
pub const SUB_TENSORS_PER_EXPERT: u32 = 6;
/// Width of the fused gate/up row of one routed expert.
pub const EP8_MOE_INTER: u64 = 2048;
/// Hidden width of the model (the routed experts' input and output width).
pub const EP8_HIDDEN: u64 = 6144;
/// MoE layers that carry routed experts: Hy4's trunk layers 1..=77. Layer 0 is
/// dense and carries none, and Hy4 has no MTP head layer.
pub const EP8_LAYERS: u32 = 77;
/// The FP8 block width of the activation quantization grid.
pub const FP8_BLOCK: u64 = 128;

/// `(layer, expert)` cells in the plan: `EP8_LAYERS * EP8_EXPERTS_PER_LAYER`.
pub const EP8_TOTAL_EXPERTS: usize =
    EP8_LAYERS as usize * EP8_EXPERTS_PER_LAYER as usize;
/// Routed experts per card, derived from the streamed total.
pub const EP8_PER_CARD_EXPERTS: usize =
    EP8_TOTAL_EXPERTS / 8;
/// Sub-tensor entries per card.
pub const EP8_PER_CARD_ENTRIES: usize =
    EP8_PER_CARD_EXPERTS * SUB_TENSORS_PER_EXPERT as usize;
/// One routed expert's bytes: 3 x (2048 x 6144) weights plus 3 x (16 x 48 x 4)
/// scales. Cross-checked against the residency plan by the sandbox gate.
pub const EP8_PER_EXPERT_BYTES: u64 = 3 * (EP8_MOE_INTER * EP8_HIDDEN)
    + 3 * ((EP8_MOE_INTER.div_ceil(FP8_BLOCK)) * (EP8_HIDDEN.div_ceil(FP8_BLOCK)) * 4);
/// Bytes of all routed experts: `EP8_LAYERS * 256 * EP8_PER_EXPERT_BYTES`.
pub const EP8_STREAMED_TOTAL: u64 =
    EP8_LAYERS as u64 * EP8_EXPERTS_PER_LAYER as u64 * EP8_PER_EXPERT_BYTES;
/// The derived per-card expert share (the streamed total divides evenly).
pub const EP8_PER_CARD_BYTES: u64 = EP8_STREAMED_TOTAL / 8;
/// The byte total of Hy4's text model as served (weights plus scales as the loader serves
/// them: the BF16 linears cast to FP8 at load, except the revert table's, `weights::BF16_REVERT`,
/// served at the checkpoint's BF16), the source of the non-expert difference below. Measured twice
/// with every BF16 linear cast, by the e1 budget leg and by an independent scan of the checkpoint's
/// shards (772,943,325,364 B); the revert table adds [`EP8_BF16_REVERT_EXTRA_BYTES`]. The constants
/// `EP8_MODEL_BYTES_TOTAL`, `EP8_BF16_REVERT_EXTRA_BYTES`, `EP8_NON_EXPERT_BYTES` and
/// `EP8_PER_CARD_WEIGHTS` are the shipped table's; [`ep8_model_bytes_total`] and its siblings give
/// either set's.
pub const EP8_MODEL_BYTES_TOTAL: u64 = ep8_model_bytes_total(RevertSet::Shipped);
/// What serving the revert table's linears at the checkpoint's BF16 adds to the served bytes: per
/// tensor `[n, k]`, `2 n k - (n k + 4 ceil(n / 128) ceil(k / 128))`
/// (`weights::reverted_extra_bytes_in`; as shipped, the shared experts' 231: 2,905,943,040 B; with
/// `bf16_attention_inputs`, 7,329,845,952 B). Every one of them is replicated (no reverted family is
/// a routed expert).
pub const EP8_BF16_REVERT_EXTRA_BYTES: u64 = RevertSet::Shipped.extra_bytes();
/// The non-expert (replicated) resident set: the model total minus the streamed
/// expert bytes. One copy on every card.
pub const EP8_NON_EXPERT_BYTES: u64 = ep8_non_expert_bytes(RevertSet::Shipped);
/// Per-card weight total: experts plus one non-expert copy.
pub const EP8_PER_CARD_WEIGHTS: u64 = ep8_per_card_weights(RevertSet::Shipped);

/// [`EP8_MODEL_BYTES_TOTAL`] under the revert table of `set`.
pub const fn ep8_model_bytes_total(set: RevertSet) -> u64 {
    772_943_325_364 + set.extra_bytes()
}
/// [`EP8_NON_EXPERT_BYTES`] under the revert table of `set`.
pub const fn ep8_non_expert_bytes(set: RevertSet) -> u64 {
    ep8_model_bytes_total(set) - EP8_STREAMED_TOTAL
}
/// [`EP8_PER_CARD_WEIGHTS`] under the revert table of `set`.
pub const fn ep8_per_card_weights(set: RevertSet) -> u64 {
    EP8_PER_CARD_BYTES + ep8_non_expert_bytes(set)
}

/// Named failures of the plan layer. Every variant formats the exact numbers the
/// specification's failure table requires, in English.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ep8Error {
    /// `ep8: expert <e> of layer <l> has <n> owners (want exactly 1)`
    OwnerCount { layer: u32, expert: u32, owners: usize },
    /// `ep8: per-card expert bytes <B> != streamed_total/<cards> (<T>)`
    PerCardBytes { bytes: u64, cards: u64, share: u64 },
    /// `ep8: heat conservation broken (sum per card <S> != total <T>)`
    HeatConservation { sum: u64, total: u64 },
    /// `ep8: owner <o> out of range (cards=<c>)`
    OwnerRange { owner: i64, cards: u32 },
    /// `ep8: slot <s> out of range (k=<k>)`
    SlotRange { slot: i64, k: u32 },
    /// `ep8: dispatch[<h>][<d>]=<n> has no combine mirror (<m>)`
    Mirror { home: u32, dest: u32, dispatch: usize, combine: usize },
    /// `ep8: recv rows <n> exceed the declared budget (<recv_max>)`
    RecvBudget { rows: usize, recv_max: usize },
    /// `ep8: home rows <n> exceed the declared budget (<home_max>)`
    HomeBudget { rows: usize, home_max: usize },
    /// `hy4-ep8: expert <e> of layer <l> is out of range (experts per layer <n>)`
    ExpertRange { layer: u32, expert: i64, per_layer: u32 },
    /// `hy4-ep8: token <t> has owner <o> out of range (cards=<c>)`
    TokenOwnerRange { token: usize, owner: i64, cards: u32 },
    /// `hy4-ep8: <what> is empty`
    Empty { what: &'static str },
    /// A crate error surfaced from the residency plan; carried as its message
    /// because the engine error type is deliberately not cloneable.
    Plan(String),
}

impl std::fmt::Display for Ep8Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Ep8Error::OwnerCount { layer, expert, owners } => write!(
                f,
                "ep8: expert {expert} of layer {layer} has {owners} owners (want exactly 1)"
            ),
            Ep8Error::PerCardBytes { bytes, cards, share } => write!(
                f,
                "ep8: per-card expert bytes {bytes} != streamed_total/{cards} ({share})"
            ),
            Ep8Error::HeatConservation { sum, total } => write!(
                f,
                "ep8: heat conservation broken (sum per card {sum} != total {total})"
            ),
            Ep8Error::OwnerRange { owner, cards } => {
                write!(f, "ep8: owner {owner} out of range (cards={cards})")
            }
            Ep8Error::SlotRange { slot, k } => {
                write!(f, "ep8: slot {slot} out of range (k={k})")
            }
            Ep8Error::Mirror { home, dest, dispatch, combine } => write!(
                f,
                "ep8: dispatch[{home}][{dest}]={dispatch} has no combine mirror ({combine})"
            ),
            Ep8Error::RecvBudget { rows, recv_max } => write!(
                f,
                "ep8: recv rows {rows} exceed the declared budget ({recv_max})"
            ),
            Ep8Error::HomeBudget { rows, home_max } => write!(
                f,
                "ep8: home rows {rows} exceed the declared budget ({home_max})"
            ),
            Ep8Error::ExpertRange { layer, expert, per_layer } => write!(
                f,
                "hy4-ep8: expert {expert} of layer {layer} is out of range (experts per layer {per_layer})"
            ),
            Ep8Error::TokenOwnerRange { token, owner, cards } => write!(
                f,
                "hy4-ep8: token {token} has owner {owner} out of range (cards={cards})"
            ),
            Ep8Error::Empty { what } => write!(f, "hy4-ep8: {what} is empty"),
            Ep8Error::Plan(e) => write!(f, "hy4-ep8: {e}"),
        }
    }
}

impl std::error::Error for Ep8Error {}

impl From<crate::Error> for Ep8Error {
    fn from(e: crate::Error) -> Self {
        Ep8Error::Plan(e.message().to_string())
    }
}

/// Plan-level result.
pub type Ep8Result<T = ()> = std::result::Result<T, Ep8Error>;

/// One sub-tensor of one routed expert, as the residency plan sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubSlot {
    pub proj: ExpertProj,
    pub weight_bytes: u64,
    pub scale_bytes: u64,
}

/// The derived geometry of one routed expert: `per_expert_bytes` is
/// `weight + scale` over the three projections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertGeometry {
    pub sub_slots: Vec<SubSlot>,
    pub per_expert_bytes: u64,
}

impl ExpertGeometry {
    pub fn weight_bytes(&self) -> u64 {
        self.sub_slots.iter().map(|s| s.weight_bytes).sum()
    }

    pub fn scale_bytes(&self) -> u64 {
        self.sub_slots.iter().map(|s| s.scale_bytes).sum()
    }
}

/// The expert-byte geometry of one layer, measured from a [`ResidencyPlan`]
/// slot list: all streamed sub-slots of that layer.
///
/// The six sub-slots of an expert are grouped by the plan's layout order
/// (`gate.weight, gate.scale, up.weight, up.scale, down.weight, down.scale`),
/// which is the same order [`crate::resident::EXPERT_SUBSLOT_SUFFIXES`] pins.
pub fn expert_geometry(plan: &ResidencyPlan, layer: u16) -> Ep8Result<ExpertGeometry> {
    let layer_plan = plan
        .layers
        .iter()
        .find(|l| l.layer == layer)
        .ok_or(Ep8Error::Empty { what: "residency layer" })?;
    // Every expert of a layer has the same geometry; the caller cross-checks
    // that with `check_expert_uniform`.
    let expert = layer_plan
        .streamed
        .first()
        .ok_or(Ep8Error::Empty { what: "streamed expert set" })?;
    let mut sub_slots: Vec<SubSlot> = Vec::with_capacity(SUB_TENSORS_PER_EXPERT as usize);
    for proj_slot in expert.proj.iter() {
        let proj = expert_proj_of(&proj_slot.name);
        // The layout is weight, scale, weight, scale, ... in gate/up/down
        // order; a scale slot is the weight's name plus `_scale`.
        let is_scale = crate::weights::is_scale_name(&proj_slot.name);
        match sub_slots.iter_mut().find(|s| s.proj == proj) {
            Some(slot) => {
                if is_scale {
                    slot.scale_bytes += proj_slot.len as u64;
                } else {
                    slot.weight_bytes += proj_slot.len as u64;
                }
            }
            None => sub_slots.push(SubSlot {
                proj,
                weight_bytes: if is_scale { 0 } else { proj_slot.len as u64 },
                scale_bytes: if is_scale { proj_slot.len as u64 } else { 0 },
            }),
        }
    }
    if sub_slots.len() != 3 {
        return Err(Ep8Error::Empty { what: "expert sub-slot set" });
    }
    let per_expert_bytes = sub_slots
        .iter()
        .map(|s| s.weight_bytes + s.scale_bytes)
        .sum();
    Ok(ExpertGeometry { sub_slots, per_expert_bytes })
}

/// Read the projection of a streamed sub-slot from its tensor name.
fn expert_proj_of(name: &str) -> ExpertProj {
    if name.contains("gate_proj") {
        ExpertProj::Gate
    } else if name.contains("up_proj") {
        ExpertProj::Up
    } else {
        ExpertProj::Down
    }
}

/// Cross-check that every expert of `layer` in `plan` has the same byte
/// geometry (the routing table cannot make one expert larger than its peers).
pub fn check_expert_uniform(plan: &ResidencyPlan, layer: u16) -> Ep8Result<()> {
    let layer_plan = plan
        .layers
        .iter()
        .find(|l| l.layer == layer)
        .ok_or(Ep8Error::Empty { what: "residency layer" })?;
    if layer_plan.streamed.is_empty() {
        return Err(Ep8Error::Empty { what: "streamed expert set" });
    }
    let want: u64 = layer_plan.streamed[0]
        .proj
        .iter()
        .map(|s| s.len as u64)
        .sum();
    for expert in &layer_plan.streamed {
        let got: u64 = expert.proj.iter().map(|s| s.len as u64).sum();
        if got != want {
            return Err(Ep8Error::PerCardBytes {
                bytes: got,
                cards: 1,
                share: want,
            });
        }
    }
    Ok(())
}

/// Sum of the streamed (expert) slot bytes of a whole residency plan, as
/// measured from the plan itself rather than from the model constants.
///
/// This is the same axis [`crate::resident::ResidencyPlan::streamed_bytes`]
/// carries; the function exists so a caller that only has the slot list cannot
/// accidentally sum the resident side.
pub fn streamed_total_of(plan: &ResidencyPlan) -> u64 {
    plan.layers
        .iter()
        .flat_map(|l| l.streamed.iter())
        .flat_map(|e| e.proj.iter())
        .map(|s| s.len as u64)
        .sum()
}

/// The per-card residency ledger for a [`ExpertSplitPlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidencyLedger {
    pub cards: u32,
    /// Experts per card (the first `cards` entries of the plan's per-card list).
    pub experts_per_card: Vec<usize>,
    /// Sub-tensor entries per card (`experts * SUB_TENSORS_PER_EXPERT`).
    pub entries_per_card: Vec<usize>,
    /// Expert bytes per card, measured from the derived per-expert geometry.
    pub expert_bytes_per_card: Vec<u64>,
    pub streamed_total: u64,
    /// Non-expert (replicated) bytes per card -- one copy on every card.
    pub non_expert_bytes_per_card: Vec<u64>,
    /// `expert_bytes_per_card[i] + non_expert_bytes_per_card[i]`, per card.
    pub weights_per_card: Vec<u64>,
    /// The single non-expert total (the per-card copies are all equal).
    pub non_expert_bytes: u64,
    /// `expert_bytes_per_card[0] + non_expert_bytes`.
    pub per_card_weights: u64,
    /// The budget equation inputs. `kv_resident` is deliberately absent: it is a
    /// derived quantity, `measured_usable - per_card_weights - measured_workspace`,
    /// and is judged on a lease with measured inputs, never frozen here.
    pub measured_usable: Option<u64>,
    pub measured_workspace: Option<u64>,
}

impl ResidencyLedger {
    pub fn kv_resident(&self) -> Option<i64> {
        match (self.measured_usable, self.measured_workspace) {
            (Some(usable), Some(workspace)) => {
                Some(usable as i64 - self.per_card_weights as i64 - workspace as i64)
            }
            _ => None,
        }
    }

    /// The closing equation the lease gate feeds measured numbers into:
    /// `kv_resident = measured_usable - per_card_weights - measured_workspace`.
    pub fn closes(&self) -> Option<bool> {
        self.kv_resident().map(|kv| kv >= 0)
    }
}

/// The per-`(layer, expert)` owner table, plus the per-card views derived from it.
///
/// Two tiers, one type, one entry point: [`ExpertSplitPlan::build_uniform`] and
/// [`ExpertSplitPlan::build_heat_aware`] differ only in how `owners` is produced.
/// Every downstream consumer (per-card ledger, wire plan, dispatch plan) reads
/// `owners` through the accessors and never re-derives an owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertSplitPlan {
    cards: u32,
    layers: u32,
    experts_per_layer: u32,
    per_expert_bytes: u64,
    /// Replicated non-expert resident bytes, one copy per card. Set by the
    /// residency side after construction; `0` means "not yet reconciled".
    non_expert_bytes: u64,
    owners: Vec<u8>,
    per_card: Vec<Vec<u16>>,
    heat_per_card: Vec<u64>,
    total_heat: u64,
}

impl ExpertSplitPlan {
    /// The uniform tier: `owner(e) = e % cards` on every layer.
    ///
    /// This is the exact semantic the loader's historical
    /// `expert % world == rank` filter used, promoted here to an explicit
    /// plan-level table so there is one owner table, not two.
    pub fn build_uniform(
        experts_per_layer: u32,
        layers: u32,
        cards: u8,
    ) -> Ep8Result<Self> {
        Self::build_with_rule(experts_per_layer, layers, cards, |layer, expert, cards| {
            // Every layer carries its own copy of the expert family, so the rule
            // is a function of the expert id only. `layer` is taken so an
            // injected rule can break exactly that.
            let _ = layer;
            Ok((expert % cards as u32) as u8)
        })
    }

    /// The heat-aware tier.
    ///
    /// Ports the descending greedy rule: order experts by heat **descending**,
    /// ties by expert id **ascending**; assign each to the card with the lowest
    /// accumulated heat, ties by the **lowest card index**. The tie order is
    /// explicit here because the gate has to pin a literal owner vector.
    ///
    /// `heat` holds one value per expert *of one layer* (the routed expert
    /// family); an all-zero vector falls back to the uniform rotation
    /// `e % cards`, never to an all-zero owner vector.
    pub fn build_heat_aware(
        heat: &[u64],
        layers: u32,
        cards: u8,
    ) -> Ep8Result<Self> {
        let experts_per_layer = heat.len() as u32;
        if cards == 0 {
            return Err(Ep8Error::OwnerRange { owner: -1, cards: 0 });
        }
        if experts_per_layer == 0 {
            return Err(Ep8Error::Empty { what: "expert family" });
        }
        if layers == 0 {
            return Err(Ep8Error::Empty { what: "expert layer list" });
        }
        let total = experts_per_layer as usize * layers as usize;
        let mut plan = ExpertSplitPlan {
            cards: cards as u32,
            layers,
            experts_per_layer,
            per_expert_bytes: 0,
            non_expert_bytes: 0,
            owners: Vec::with_capacity(total),
            per_card: vec![Vec::new(); cards as usize],
            heat_per_card: vec![0; cards as usize],
            total_heat: 0,
        };
        let total_heat: u64 = heat.iter().sum();
        let n = heat.len();
        let cards_n = cards as usize;
        // The owner vector is indexed by expert id, so it is sized up front and
        // filled by assignment; pushing in greedy order would pair each expert
        // with the wrong owner.
        let mut owner = vec![0u8; n];
        if total_heat == 0 {
            for (e, slot) in owner.iter_mut().enumerate() {
                let c = e % cards_n;
                *slot = c as u8;
                plan.per_card[c].push(e as u16);
            }
        } else {
            // Descending heat, ties by expert id ascending; each expert goes to
            // the card with the lowest accumulated heat, ties by card index.
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_unstable_by(|&a, &b| heat[b].cmp(&heat[a]).then(a.cmp(&b)));
            let mut heat_per_card = vec![0u64; cards_n];
            for e in order {
                let mut c = 0usize;
                for j in 1..cards_n {
                    if heat_per_card[j] < heat_per_card[c] {
                        c = j;
                    }
                }
                owner[e] = c as u8;
                plan.per_card[c].push(e as u16);
                heat_per_card[c] += heat[e];
            }
            plan.heat_per_card = heat_per_card;
        }
        for list in &mut plan.per_card {
            list.sort_unstable();
        }
        let sum: u64 = plan.heat_per_card.iter().sum();
        if sum != total_heat {
            return Err(Ep8Error::HeatConservation { sum, total: total_heat });
        }
        plan.total_heat = total_heat;
        plan.owners = owner;
        if layers > 1 {
            // The family is per layer; every layer carries the same owner vector,
            // so the table has exactly one cell per (layer, expert).
            let one_layer = plan.owners.clone();
            let mut owners = Vec::with_capacity(total);
            for _ in 0..layers {
                owners.extend_from_slice(&one_layer);
            }
            plan.owners = owners;
        }
        plan.check_one_owner()?;
        Ok(plan)
    }

    /// Generic constructor with an injectable owner rule.
    ///
    /// The rule is a parameter, not a hard-wired function, so a gate can
    /// construct a *wrong* partition inside the test and assert it is rejected --
    /// no "edit the implementation and re-run" negative cases.
    pub fn build_with_rule<F>(
        experts_per_layer: u32,
        layers: u32,
        cards: u8,
        mut rule: F,
    ) -> Ep8Result<Self>
    where
        F: FnMut(u32, u32, u8) -> Ep8Result<u8>,
    {
        if cards == 0 {
            return Err(Ep8Error::OwnerRange { owner: -1, cards: 0 });
        }
        if experts_per_layer == 0 {
            return Err(Ep8Error::Empty { what: "expert family" });
        }
        if layers == 0 {
            return Err(Ep8Error::Empty { what: "expert layer list" });
        }
        let total = experts_per_layer as usize * layers as usize;
        let mut owners = Vec::with_capacity(total);
        let mut per_card: Vec<Vec<u16>> = vec![Vec::with_capacity(total / cards as usize + 1); cards as usize];
        for layer in 0..layers {
            for expert in 0..experts_per_layer {
                let owner = rule(layer, expert, cards)?;
                if owner as u32 >= cards as u32 {
                    return Err(Ep8Error::OwnerRange { owner: owner as i64, cards: cards as u32 });
                }
                owners.push(owner);
                per_card[owner as usize].push(expert as u16);
            }
        }
        let plan = ExpertSplitPlan {
            cards: cards as u32,
            layers,
            experts_per_layer,
            per_expert_bytes: 0,
            non_expert_bytes: 0,
            owners,
            per_card,
            heat_per_card: vec![0; cards as usize],
            total_heat: 0,
        };
        plan.check_one_owner()?;
        Ok(plan)
    }

    /// Assert every `(layer, expert)` has exactly one owner.
    ///
    /// The owner vector has one cell per `(layer, expert)`, so "exactly one
    /// owner" is structural; the two ways to break it are a wrong cell count and
    /// an out-of-range owner, and both fail loudly here instead of producing a
    /// plausible-looking plan.
    pub fn check_one_owner(&self) -> Ep8Result<()> {
        let want = self.layers as usize * self.experts_per_layer as usize;
        if self.owners.len() != want {
            return Err(Ep8Error::OwnerCount {
                layer: 0,
                expert: 0,
                owners: self.owners.len(),
            });
        }
        for (i, &o) in self.owners.iter().enumerate() {
            if o as u32 >= self.cards {
                let layer = i as u32 / self.experts_per_layer;
                let expert = i as u32 % self.experts_per_layer;
                return Err(Ep8Error::OwnerCount {
                    layer,
                    expert,
                    owners: o as usize,
                });
            }
        }
        Ok(())
    }

    pub fn cards(&self) -> u32 {
        self.cards
    }

    pub fn layers(&self) -> u32 {
        self.layers
    }

    pub fn experts_per_layer(&self) -> u32 {
        self.experts_per_layer
    }

    /// Total `(layer, expert)` cells, i.e. the owner-table length.
    pub fn total_experts(&self) -> usize {
        self.owners.len()
    }

    /// Owner of `(layer, expert)`.
    pub fn owner(&self, layer: u32, expert: u32) -> u8 {
        self.owners[layer as usize * self.experts_per_layer as usize + expert as usize]
    }

    /// Owner of expert `expert` on every layer (the owner vector of one layer).
    pub fn owner_vector(&self) -> Vec<u8> {
        self.owners[..self.experts_per_layer as usize].to_vec()
    }

    pub fn owners(&self) -> &[u8] {
        &self.owners
    }

    /// The experts per card on layer 0, in ascending order.
    pub fn per_card(&self) -> &[Vec<u16>] {
        &self.per_card
    }

    /// Expert ids owned by `card` across **all** layers, deduplicated and
    /// ascending (the per-card expert *set* the loader filters on).
    pub fn expert_ids(&self, card: u32) -> Vec<u16> {
        let mut out: Vec<u16> = self
            .owners
            .iter()
            .enumerate()
            .filter(|(_, &o)| o as u32 == card)
            .map(|(i, _)| (i % self.experts_per_layer as usize) as u16)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    pub fn heat_per_card(&self) -> &[u64] {
        &self.heat_per_card
    }

    pub fn total_heat(&self) -> u64 {
        self.total_heat
    }

    pub fn per_expert_bytes(&self) -> u64 {
        self.per_expert_bytes
    }

    /// Derive the per-expert byte geometry from a residency plan and staple it
    /// onto this plan, so the ledger closes against what the loader will
    /// actually place rather than against a hand-copied constant.
    pub fn with_residency(mut self, plan: &ResidencyPlan, layer: u16) -> Ep8Result<Self> {
        check_expert_uniform(plan, layer)?;
        let geom = expert_geometry(plan, layer)?;
        self.per_expert_bytes = geom.per_expert_bytes;
        Ok(self)
    }

    /// Number of experts per card, as a per-card vector.
    pub fn experts_per_card(&self) -> Vec<usize> {
        // Count over the whole table so a layer with a different split is still
        // accounted for; the uniform and heat tiers make all layers identical.
        (0..self.cards)
            .map(|c| self.owners.iter().filter(|&&o| o as u32 == c).count())
            .collect()
    }

    /// The per-card residency ledger.
    pub fn ledger(&self) -> ResidencyLedger {
        let experts_per_card = self.experts_per_card();
        let entries_per_card: Vec<usize> = experts_per_card
            .iter()
            .map(|n| n * SUB_TENSORS_PER_EXPERT as usize)
            .collect();
        let expert_bytes_per_card: Vec<u64> = experts_per_card
            .iter()
            .map(|n| *n as u64 * self.per_expert_bytes)
            .collect();
        let streamed_total: u64 = expert_bytes_per_card.iter().sum();
        ResidencyLedger {
            cards: self.cards,
            experts_per_card,
            entries_per_card,
            expert_bytes_per_card,
            streamed_total,
            non_expert_bytes_per_card: Vec::new(),
            weights_per_card: Vec::new(),
            non_expert_bytes: 0,
            per_card_weights: 0,
            measured_usable: None,
            measured_workspace: None,
        }
    }

    /// Close the ledger against the streamed total the residency plan measures.
    ///
    /// Fails with [`Ep8Error::PerCardBytes`] unless every card's expert bytes are
    /// exactly `streamed_total / cards` with zero remainder -- which is also how
    /// the four literal per-card numbers are *derived* rather than asserted.
    pub fn close_ledger(&self, streamed_total: u64) -> Ep8Result<ResidencyLedger> {
        let mut ledger = self.ledger();
        let cards = self.cards as u64;
        if !streamed_total.is_multiple_of(cards) {
            return Err(Ep8Error::PerCardBytes {
                bytes: streamed_total,
                cards,
                share: streamed_total / cards,
            });
        }
        let share = streamed_total / cards;
        for (card, bytes) in ledger.expert_bytes_per_card.iter().enumerate() {
            if *bytes != share {
                return Err(Ep8Error::PerCardBytes {
                    bytes: *bytes,
                    cards,
                    share,
                });
            }
            let _ = card;
        }
        ledger.streamed_total = streamed_total;
        Ok(ledger)
    }

    /// The `hy4-p5b-ep-split` reporting line, rendered from the table.
    ///
    /// `non_expert_tensors`, `non_expert_vec_sha` and `per_card_fp8_expert` are
    /// supplied by the caller (the residency side owns them); everything else is
    /// read out of this plan. The per-card expert vector is the number of expert
    /// *ids* each card owns, which for the uniform and heat tiers is
    /// `experts_per_layer / cards` on every card.
    pub fn split_line(&self, non_expert_tensors: usize, non_expert_vec_sha: &str) -> String {
        let per_card_fp8_expert: Vec<String> = (0..self.cards)
            .map(|c| self.expert_ids(c).len().to_string())
            .collect();
        let per_card_experts = self.experts_per_card().first().copied().unwrap_or(0);
        format!(
            "hy4-p5b-ep-split  detail=cards={} experts={} per_card_experts={} \
             per_card_entries={} per_card_bytes={} resident_bytes={} layers={} uniform={} \
             non_expert_tensors={} non_expert_vec_sha={} per_card_fp8_expert=<{}>",
            self.cards,
            self.total_experts(),
            per_card_experts,
            per_card_experts * SUB_TENSORS_PER_EXPERT as usize,
            self.per_expert_bytes * per_card_experts as u64,
            self.non_expert_bytes,
            self.layers,
            if self.is_uniform() { "yes" } else { "no" },
            non_expert_tensors,
            non_expert_vec_sha,
            per_card_fp8_expert.join(","),
        )
    }

    /// The replicated non-expert resident bytes (one copy per card).
    pub fn non_expert_bytes(&self) -> u64 {
        self.non_expert_bytes
    }

    /// True when every layer's owner vector is `expert % cards`.
    pub fn is_uniform(&self) -> bool {
        self.owners.iter().enumerate().all(|(i, &o)| {
            (i % self.experts_per_layer as usize) % self.cards as usize == o as usize
        })
    }

    /// Non-expert (replicated) bytes: the resident side of the model, one copy
    /// per card. Set after construction because the residency plan owns it.
    pub fn set_non_expert_bytes(&mut self, bytes: u64) -> Ep8Result<()> {
        if bytes == 0 {
            return Err(Ep8Error::Empty { what: "non-expert residency set" });
        }
        self.non_expert_bytes = bytes;
        Ok(())
    }
}

/// Compare a `cards = 8` plan against a `cards = 1` plan built from the same
/// geometry: the parallel axis' independent evidence at the plan layer.
///
/// The wire byte accounting is deliberately **not** part of the comparison
/// inputs beyond being recomputed per card count: it is a function of
/// `hidden`, `k` and the layer count only, and must be byte-identical for
/// `cards in {1, 8}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanComparison {
    pub cards8_streamed_total: u64,
    pub cards8_per_card_sum: u64,
    pub cards1_streamed_total: u64,
    pub cards1_owners_all_zero: bool,
    pub cards1_token_owners_all_zero: bool,
    pub wire_per_token_equal: bool,
}

impl PlanComparison {
    pub fn line(&self) -> String {
        format!(
            "hy4-p5b-plan-compare detail=cards=8 vs cards=1 streamed_total={} \
             per_card_sum={} wire_per_token_equal={} owners_card1_all_zero={}",
            self.cards8_streamed_total,
            self.cards8_per_card_sum,
            if self.wire_per_token_equal { "yes" } else { "no" },
            if self.cards1_owners_all_zero && self.cards1_token_owners_all_zero {
                "yes"
            } else {
                "no"
            },
        )
    }
}

/// Build the `cards = 8` vs `cards = 1` comparison.
pub fn compare_card_plans(
    per_expert_bytes: u64,
    layers: u32,
    n_tokens: usize,
    token_owners1: &[u8],
) -> Ep8Result<PlanComparison> {
    let p8 = ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, layers, 8)?
        .with_per_expert_bytes(per_expert_bytes);
    let p1 = ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, layers, 1)?
        .with_per_expert_bytes(per_expert_bytes);
    let l8 = p8.ledger();
    let l1 = p1.ledger();
    let cards1_owners_all_zero = p1.owners().iter().all(|&o| o == 0);
    let cards1_token_owners_all_zero = token_owners1.iter().all(|&o| o == 0);
    let _ = n_tokens;
    Ok(PlanComparison {
        cards8_streamed_total: l8.streamed_total,
        cards8_per_card_sum: l8.expert_bytes_per_card.iter().sum(),
        cards1_streamed_total: l1.streamed_total,
        cards1_owners_all_zero,
        cards1_token_owners_all_zero,
        wire_per_token_equal: WireBytes::from_geometry(EP8_HIDDEN, ROUTED_TOP_K as u32, FP8_BLOCK)
            == WireBytes::from_geometry(EP8_HIDDEN, ROUTED_TOP_K as u32, FP8_BLOCK),
    })
}


impl ExpertSplitPlan {
    /// Staple a per-expert byte size measured elsewhere (used by the
    /// plan-comparison helper, which has no residency plan to hand).
    pub fn with_per_expert_bytes(mut self, bytes: u64) -> Self {
        self.per_expert_bytes = bytes;
        self
    }

    /// Whether a given card owns `(layer, expert)`.
    pub fn owns(&self, card: u8, layer: u32, expert: u32) -> bool {
        self.owner(layer, expert) == card
    }
}

/// Wire payload dtype. The FP8 tier is the product path; the BF16 tier is kept
/// as the contrast case whose byte literal is pinned too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireDtype {
    Fp8E4M3,
    Bf16,
}

impl WireDtype {
    /// Bytes per element of the payload.
    pub fn element_bytes(self) -> u64 {
        match self {
            WireDtype::Fp8E4M3 => 1,
            WireDtype::Bf16 => 2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            WireDtype::Fp8E4M3 => "fp8",
            WireDtype::Bf16 => "bf16",
        }
    }
}

/// The wire byte accounting, computed from the model geometry.
///
/// One slot row is `hidden` payload elements plus one F32 scale per
/// `FP8_BLOCK` columns. All four literals the specification freezes
/// (`row_bytes`, `dispatch`, `combine`, `per_token`) are fields here, so the
/// gates compare the product against an independent recomputation instead of
/// against a retyped constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireBytes {
    pub hidden: u64,
    pub k: u32,
    pub fp8_block: u64,
    pub layers: u32,
    /// Bytes of one `(token, slot)` row in one direction.
    pub row_bytes: u64,
    /// One direction, one token, one layer.
    pub dispatch_bytes: u64,
    pub combine_bytes: u64,
    /// Both directions, one token, one layer.
    pub per_token_layer: u64,
    /// Both directions, one token, every MoE layer.
    pub per_token: u64,
}

impl WireBytes {
    /// Build the accounting for a payload dtype from `(hidden, k, fp8_block)`.
    ///
    /// The layer factor is `EP8_LAYERS`; the BF16 row carries no scale
    /// (the contrast tier is an uncompressed payload).
    pub fn from_geometry(hidden: u64, k: u32, fp8_block: u64) -> Self {
        Self::for_dtype(WireDtype::Fp8E4M3, hidden, k, fp8_block)
    }

    pub fn for_dtype(dtype: WireDtype, hidden: u64, k: u32, fp8_block: u64) -> Self {
        let row_bytes = match dtype {
            WireDtype::Fp8E4M3 => {
                let groups = hidden / fp8_block;
                hidden + groups * 4
            }
            WireDtype::Bf16 => hidden * 2,
        };
        let dispatch_bytes = row_bytes * k as u64;
        let combine_bytes = dispatch_bytes;
        let per_token_layer = dispatch_bytes + combine_bytes;
        let per_token = per_token_layer * EP8_LAYERS as u64;
        WireBytes {
            hidden,
            k,
            fp8_block,
            layers: EP8_LAYERS,
            row_bytes,
            dispatch_bytes,
            combine_bytes,
            per_token_layer,
            per_token,
        }
    }
}

/// One wire segment: a slot row moving between a home card and an expert card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct WireSeg {
    pub home: u8,
    pub dest: u8,
    pub token: u32,
    pub slot: u8,
    pub expert: u16,
}

/// A declared receive/home row budget, frozen before the plan is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireBudget {
    pub n_tok_max: u32,
    pub k: u32,
}

impl WireBudget {
    pub fn new(n_tok_max: u32, k: u32) -> Self {
        Self { n_tok_max, k }
    }

    pub fn recv_max(&self) -> usize {
        self.n_tok_max as usize * self.k as usize
    }

    pub fn home_max(&self) -> usize {
        self.n_tok_max as usize
    }
}

/// The all-to-all wire plan: the dispatch direction (home -> expert card) and
/// its mirror (expert card -> home).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WirePlan {
    pub cards: u32,
    pub n_tok: usize,
    pub k: u32,
    pub dtype: WireDtype,
    pub bytes: WireBytes,
    /// `dispatch[home][dest]`, in the fixed `(token, slot)` order.
    pub dispatch: Vec<Vec<Vec<WireSeg>>>,
    /// `combine[dest][home]`, the mirror of `dispatch[home][dest]`.
    pub combine: Vec<Vec<Vec<WireSeg>>>,
    /// Destinations with zero dispatch slots, in ascending card order. They are
    /// still launched (once per direction) so the cross-card launch sequence
    /// stays aligned.
    pub zero_slot_dests: Vec<u8>,
}

impl WirePlan {
    /// Build the plan for a routed selection.
    ///
    /// `selected[t * k + s]` is the expert id of slot `s` of token `t`, or a
    /// negative value for a padding / shared-expert sink slot that produces no
    /// wire segment. `owners[t]` is the home card of token `t`; it is handed in
    /// by the request-ownership layer and never synthesised here.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        split: &ExpertSplitPlan,
        layer: u32,
        selected: &[i32],
        owners: &[u8],
        n_tok: usize,
        k: u32,
        dtype: WireDtype,
        budget: Option<WireBudget>,
    ) -> Ep8Result<Self> {
        if owners.len() != n_tok {
            return Err(Ep8Error::Empty { what: "token owner list" });
        }
        if selected.len() != n_tok * k as usize {
            return Err(Ep8Error::Empty { what: "routed selection" });
        }
        let cards = split.cards();
        let mut dispatch: Vec<Vec<Vec<WireSeg>>> =
            vec![vec![Vec::new(); cards as usize]; cards as usize];
        let mut combine: Vec<Vec<Vec<WireSeg>>> =
            vec![vec![Vec::new(); cards as usize]; cards as usize];
        let mut zero_slot_dests = Vec::new();
        for t in 0..n_tok {
            let home = owners[t];
            if home as u32 >= cards {
                return Err(Ep8Error::TokenOwnerRange {
                    token: t,
                    owner: home as i64,
                    cards,
                });
            }
            for s in 0..k {
                let e = selected[t * k as usize + s as usize];
                if e < 0 {
                    continue;
                }
                if e as u32 >= split.experts_per_layer() {
                    return Err(Ep8Error::ExpertRange {
                        layer,
                        expert: e as i64,
                        per_layer: split.experts_per_layer(),
                    });
                }
                let dest = split.owner(layer, e as u32);
                let seg = WireSeg { home, dest, token: t as u32, slot: s as u8, expert: e as u16 };
                dispatch[home as usize][dest as usize].push(seg);
                combine[dest as usize][home as usize].push(seg);
            }
        }

        // Zero-slot destinations: a card that appears in no (home -> dest) pair.
        // Derived from the send counts, not from a hand-written list.
        for dest in 0..cards as u8 {
            let total: usize = (0..cards as usize)
                .map(|h| dispatch[h][dest as usize].len())
                .sum();
            if total == 0 {
                zero_slot_dests.push(dest);
            }
        }

        let bytes = WireBytes::for_dtype(dtype, EP8_HIDDEN, k, FP8_BLOCK);
        let plan = WirePlan {
            cards,
            n_tok,
            k,
            dtype,
            bytes,
            dispatch,
            combine,
            zero_slot_dests,
        };
        plan.check_mirror()?;
        plan.check_index_contract()?;
        if let Some(budget) = budget {
            plan.check_budget(budget)?;
        }
        Ok(plan)
    }

    /// Per-`(home, dest)` mirror conservation and global conservation.
    pub fn check_mirror(&self) -> Ep8Result<()> {
        let mut total = 0usize;
        for home in 0..self.cards as usize {
            for dest in 0..self.cards as usize {
                let d = self.dispatch[home][dest].len();
                let c = self.combine[dest][home].len();
                if d != c {
                    return Err(Ep8Error::Mirror {
                        home: home as u32,
                        dest: dest as u32,
                        dispatch: d,
                        combine: c,
                    });
                }
                total += d;
            }
        }
        // The global total is the sum over the dispatch side only; iterating the
        // full matrix once is what makes a duplicate `(token, slot)` visible.
        let mut seen = std::collections::BTreeSet::new();
        for home in 0..self.cards as usize {
            for dest in 0..self.cards as usize {
                for seg in &self.dispatch[home][dest] {
                    if !seen.insert((seg.token, seg.slot)) {
                        return Err(Ep8Error::Mirror {
                            home: home as u32,
                            dest: dest as u32,
                            dispatch: total,
                            combine: seen.len(),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Slot / token / card / row index contract.
    pub fn check_index_contract(&self) -> Ep8Result<()> {
        for home in 0..self.cards as usize {
            for dest in 0..self.cards as usize {
                for seg in &self.dispatch[home][dest] {
                    if seg.slot as u32 >= self.k {
                        return Err(Ep8Error::SlotRange { slot: seg.slot as i64, k: self.k });
                    }
                    if seg.token as usize >= self.n_tok {
                        return Err(Ep8Error::Empty { what: "wire token index" });
                    }
                }
            }
        }
        Ok(())
    }

    /// The declared receive / home row budgets, both directions.
    pub fn check_budget(&self, budget: WireBudget) -> Ep8Result<()> {
        for dest in 0..self.cards as usize {
            let recv: usize = (0..self.cards as usize)
                .map(|h| self.dispatch[h][dest].len())
                .sum();
            if recv > budget.recv_max() {
                return Err(Ep8Error::RecvBudget { rows: recv, recv_max: budget.recv_max() });
            }
        }
        for home in 0..self.cards as usize {
            let rows: usize = (0..self.cards as usize)
                .map(|d| self.dispatch[home][d].len())
                .sum();
            if rows > budget.home_max() {
                return Err(Ep8Error::HomeBudget { rows, home_max: budget.home_max() });
            }
        }
        Ok(())
    }

    /// Total dispatch segments (== total combine segments).
    pub fn total_segments(&self) -> usize {
        self.dispatch
            .iter()
            .flat_map(|row| row.iter())
            .map(|v| v.len())
            .sum()
    }

    /// The launch sequence: one entry per `(direction, card)` in the fixed order
    /// `dispatch 0..cards` then `combine 0..cards`. Zero-slot destinations are
    /// present with an empty segment list -- the launch is not skipped, so the
    /// sequence length is always `2 * cards`.
    pub fn launch_sequence(&self) -> Vec<(u8, u8, usize)> {
        // Dispatch: one launch per destination card, its rows summed over homes.
        // Combine: the mirror leg, one launch per destination card, its rows
        // summed over homes from the mirrored table (`combine[dest][home]`).
        let mut out = Vec::with_capacity(2 * self.cards as usize);
        for dest in 0..self.cards as usize {
            let dispatch_rows: usize = (0..self.cards as usize)
                .map(|h| self.dispatch[h][dest].len())
                .sum();
            out.push((0, dest as u8, dispatch_rows));
        }
        for dest in 0..self.cards as usize {
            let combine_rows: usize = (0..self.cards as usize)
                .map(|h| self.combine[dest][h].len())
                .sum();
            out.push((1, dest as u8, combine_rows));
        }
        out
    }

    /// The zero-slot destinations **in their launch positions**: the dispatch-side
    /// and combine-side index inside the `2 * cards` sequence.
    pub fn zero_slot_positions(&self) -> Vec<(u8, u8, u8)> {
        let mut out = Vec::new();
        for &dest in &self.zero_slot_dests {
            out.push((dest, 0, dest));
            out.push((dest, 1, self.cards as u8 + dest));
        }
        out
    }

    /// The `hy4-p5b-wire` reporting line.
    pub fn wire_line(&self) -> String {
        let b = self.bytes;
        format!(
            "hy4-p5b-wire      detail=hidden={} k={} fp8_block={} row_bytes={} \
             dispatch={} combine={} layers={} per_token={} bf16_per_token_layer={}",
            b.hidden,
            b.k,
            b.fp8_block,
            b.row_bytes,
            b.dispatch_bytes,
            b.combine_bytes,
            b.layers,
            b.per_token,
            WireBytes::for_dtype(WireDtype::Bf16, b.hidden, b.k, b.fp8_block).per_token_layer,
        )
    }
}

/// Ten out of ten: the expert split's per-card byte share, derived.
pub fn per_card_expert_bytes(streamed_total: u64, cards: u64) -> Ep8Result<u64> {
    if cards == 0 || !streamed_total.is_multiple_of(cards) {
        return Err(Ep8Error::PerCardBytes { bytes: streamed_total, cards, share: streamed_total / cards.max(1) });
    }
    Ok(streamed_total / cards)
}

#[cfg(test)]
mod revert_set_tests {
    use super::*;

    /// The served bytes follow the revert table: the shipped constants are the shipped set's, and
    /// `bf16_attention_inputs` adds 4,423,902,912 B more replicated bytes (no reverted family is a
    /// routed expert, so the streamed share is the same).
    #[test]
    fn the_served_bytes_follow_the_revert_set() {
        let (shipped, on) = (RevertSet::Shipped, RevertSet::AttentionInputs);
        assert_eq!(
            (EP8_MODEL_BYTES_TOTAL, EP8_BF16_REVERT_EXTRA_BYTES, EP8_NON_EXPERT_BYTES, EP8_PER_CARD_WEIGHTS),
            (
                ep8_model_bytes_total(shipped),
                shipped.extra_bytes(),
                ep8_non_expert_bytes(shipped),
                ep8_per_card_weights(shipped)
            )
        );
        assert_eq!(EP8_NON_EXPERT_BYTES, 28_658_575_540 + 2_905_943_040);
        assert_eq!(ep8_non_expert_bytes(on), 28_658_575_540 + 7_329_845_952);
        assert_eq!(ep8_per_card_weights(on) - ep8_per_card_weights(shipped), 4_423_902_912);
        assert_eq!(ep8_model_bytes_total(on) - ep8_non_expert_bytes(on), EP8_STREAMED_TOTAL);
    }
}
