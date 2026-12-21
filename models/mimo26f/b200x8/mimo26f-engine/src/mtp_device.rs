//! The device-side MTP draft step -- the draft slot accounting, the
//! weight source of the resident MTP slots, and the write-path entry that refuses a
//! rejected draft token by name.
//!
//! # What this module owns
//!
//! The MTP *mechanism* (the draft/verify state machine and the greedy-equivalence
//! criterion) lives in [`crate::mtp`] and is not changed here. This module is the
//! device leg's address book:
//!
//! 1. a draft token's KV slot is computed from the **target request's block table**
//!    ([`DraftSlots::slot_for`]): `physical(target_req, pos) * block_tokens +
//!    pos % block_tokens`. This ports the upstream `compute_new_slot_mapping`
//!    (`vllm/v1/spec_decode/utils.py:241-270`), where the slots come from
//!    `cad.block_table_tensor`. The draft layer is an independent KV *layer*, but it
//!    does **not** get an independent block table: the layer axis and the block-table
//!    axis are separate, and only the layer is independent. [`DraftSlots`] therefore
//!    owns no block table at all ([`DraftSlots::draft_owned_blocks`] is empty).
//! 2. the draft weights come **only** from the resident plan: [`DeviceDraftWeights`]
//!    is built from a [`ResidencyPlan`] plus the [`WeightArena`] that holds its slots
//!    and refuses any slot the arena does not know. There is no private weight buffer,
//!    no direct checkpoint read and no second mmap path.
//! 3. a rejected draft token carries [`PADDING_SLOT_ID`] (`u32::MAX`, outside every
//!    real block), and the **write-path entry** ([`resolve_draft_write`], called first
//!    by [`write_draft_token`]) refuses that slot by name before any byte is touched.
//!    Upstream masks the refused token's slot to prevent the save
//!    (`vllm/v1/spec_decode/utils.py:266-269`); the sentinel is the same and the
//!    refusal is structural here: `KvTables`/`KvGeometry` resolve a *block-table entry*
//!    (a logical block number) and a *position*, never a slot, so a slot guard cannot
//!    live in the address arithmetic -- it lives at the one entry every write passes
//!    through.
//! 4. the head operator chain's **frozen op order** ([`MTP_DRAFT_CHAIN`]), the existing
//!    kernel each op reuses ([`DraftChainOp::kernel`], [`check_chain_kernel`]) and the
//!    measured `mtp_plan` tensor surface of every op ([`DraftChainPlan`]) are stated as
//!    product data, so a lease run cannot execute a different order or add a kernel. The
//!    temperature-0 identity criterion is the checked function [`draft_identity`].
//!
//! # The sandbox and the device
//!
//! [`HostDraftSink`] writes through the host twin arena ([`KvHost`]) and shares its
//! [`KvTables`], so the sandbox can judge the slot accounting, the refusal and the
//! byte-level "a rejected token wrote nothing" property on product code. The device
//! operator leg (the same accounting over `KvDevice`) is the lease gate G-P5A2-10;
//! nothing here fakes it.

use std::collections::BTreeSet;

use mimo26f_kernels::kv_dev::KvTables;
use mimo26f_kernels::DeviceBuf;

use crate::kv::KvHost;
use crate::mtp::{
    mtp_plan, MtpConfig, MTP78_N_ROUTED_EXPERTS, MTP78_ROUTED_EXPERT_TENSORS, MTP_LAYER,
};
use crate::resident::{ResidencyPlan, TensorSlot, WeightArena, EXPERT_SUBSLOT_SUFFIXES};
use crate::{Error, Result};

/// The padding sentinel of the draft step, re-exported from the kernel layer so the
/// engine and the device block table spell it once. A refused draft token's slot is
/// this value (`u32::MAX`) and the write entry refuses it by name.
pub use mimo26f_kernels::kv_dev::PADDING_SLOT_ID;

// ---------------------------------------------------------------------------
// Named failures
// ---------------------------------------------------------------------------

/// A refused token tried to reach the KV write path.
fn padding_is_not_writable(slot: u32) -> Error {
    Error::new(format!(
        "mtp: refused to write KV for slot {slot}: PADDING_SLOT_ID is not writable"
    ))
}

/// A slot that the target request's own block table does not produce.
fn outside_owned_blocks(slot: u32, req: u32) -> Error {
    Error::new(format!(
        "mtp: draft slot {slot} is outside the target request {req}'s owned blocks"
    ))
}

/// A refused token whose slot was not the padding sentinel: a malformed plan.
fn refused_without_padding(slot: u32) -> Error {
    Error::new(format!(
        "mtp: a refused draft token must carry PADDING_SLOT_ID, got slot {slot}"
    ))
}

/// A slot computation whose `physical * block_tokens` overflows.
fn slot_overflow(physical: u32, block_tokens: u32) -> Error {
    Error::new(format!(
        "mtp: draft slot for physical block {physical} with block_tokens {block_tokens} overflows u32"
    ))
}

// ---------------------------------------------------------------------------
// Draft slots from the target request's block table
// ---------------------------------------------------------------------------

/// The draft step's slot view of the **target** request's block table.
///
/// The table is a snapshot of the target request's row: the device draft step resolves
/// through the device block table, which is exactly a copy of that row, so the
/// accounting carries its own copy and the host arena stays free to be written. The
/// snapshot is taken through [`KvTables::table`] and resolved through
/// [`KvTables::resolve_row`], the same resolution [`KvTables::physical`] uses -- there
/// is still exactly one logical -> physical path.
#[derive(Clone, Debug)]
pub struct DraftSlots {
    table: Vec<u32>,
    blocks: u32,
    req: u32,
    block_tokens: u32,
}

impl DraftSlots {
    /// Bind to the target request `req` of `tables`. The request must be attached and
    /// `block_tokens` must be non-zero; both are named refusals.
    pub fn from_tables(tables: &KvTables, req: u32, block_tokens: u32) -> Result<Self> {
        if block_tokens == 0 {
            return Err(Error::new("mtp: block_tokens must be >= 1"));
        }
        let table = tables
            .table(req)
            .ok_or_else(|| {
                Error::new(format!(
                    "mtp: the target request {req} is not attached to the block table"
                ))
            })?
            .to_vec();
        Ok(Self {
            table,
            blocks: tables.blocks(),
            req,
            block_tokens,
        })
    }

    /// The target request the draft slots are resolved through.
    pub fn target_request(&self) -> u32 {
        self.req
    }

    /// The KV block size the slots are resolved with.
    pub fn block_tokens(&self) -> u32 {
        self.block_tokens
    }

    /// The target request's table snapshot (logical order).
    pub fn target_table(&self) -> &[u32] {
        &self.table
    }

    /// The draft's own block table: empty, by construction. The draft layer has an
    /// independent KV layer id but no independent block table.
    pub fn draft_owned_blocks(&self) -> &'static [u32] {
        &[]
    }

    /// `draft_slot(target_req, pos) = physical(target_req, pos) * block_tokens +
    /// (pos % block_tokens)` -- the upstream `compute_new_slot_mapping` arithmetic.
    pub fn slot_for(&self, pos: u32) -> Result<u32> {
        let physical = KvTables::resolve_row(&self.table, self.blocks, self.block_tokens, pos)
            .map_err(|e| {
                Error::new(format!(
                    "mtp: cannot resolve the target request {} at position {pos}: {e}",
                    self.req
                ))
            })?;
        physical
            .checked_mul(self.block_tokens)
            .and_then(|base| base.checked_add(pos % self.block_tokens))
            .ok_or_else(|| slot_overflow(physical, self.block_tokens))
    }
}

// ---------------------------------------------------------------------------
// One draft iteration's slot plan
// ---------------------------------------------------------------------------

/// What the verify decided about one draft token.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DraftDecision {
    /// The target accepted the token: its KV row is written.
    Accepted,
    /// The target rejected the token: its slot is the padding sentinel and its KV row
    /// is never written.
    Refused,
}

/// One draft token's planned KV slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DraftSlotPlan {
    /// The draft index inside the iteration (0-based).
    pub index: u32,
    /// The target position the token would occupy.
    pub pos: u32,
    /// The token's KV slot: a real slot for an accepted token, [`PADDING_SLOT_ID`]
    /// for a refused one.
    pub slot: u32,
    /// The verify's decision.
    pub decision: DraftDecision,
}

/// Plan one draft iteration's slots `draft_tokens` wide: accepted tokens get their
/// target-table slot, refused tokens get [`PADDING_SLOT_ID`].
pub fn plan_iteration(
    slots: &DraftSlots,
    positions: &[u32],
    decisions: &[DraftDecision],
) -> Result<Vec<DraftSlotPlan>> {
    if positions.is_empty() {
        return Err(Error::new("mtp: a draft iteration needs at least one token"));
    }
    if positions.len() != decisions.len() {
        return Err(Error::new(format!(
            "mtp: draft iteration has {} positions but {} decisions",
            positions.len(),
            decisions.len()
        )));
    }
    let mut out = Vec::with_capacity(positions.len());
    for (index, (&pos, &decision)) in positions.iter().zip(decisions).enumerate() {
        let slot = match decision {
            DraftDecision::Accepted => slots.slot_for(pos)?,
            DraftDecision::Refused => PADDING_SLOT_ID,
        };
        out.push(DraftSlotPlan {
            index: index as u32,
            pos,
            slot,
            decision,
        });
    }
    Ok(out)
}

/// The resolved address of one accepted draft token's KV write.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DraftWrite {
    /// The target request the row belongs to.
    pub req: u32,
    /// The target position.
    pub pos: u32,
    /// The real KV slot (never [`PADDING_SLOT_ID`]).
    pub slot: u32,
}

/// The **single write-path entry**: turn a planned draft token into the `(req, pos)`
/// a KV write uses, refusing the padding sentinel by name at the entry.
///
/// A refused token never reaches a byte: this is the first statement of every write
/// path ([`write_draft_token`] and [`run_draft_iteration`]). A slot that the target
/// request's block table does not produce is refused too, so a caller cannot address a
/// block outside the target request's owned set.
pub fn resolve_draft_write(slots: &DraftSlots, entry: &DraftSlotPlan) -> Result<DraftWrite> {
    if entry.slot == PADDING_SLOT_ID {
        return Err(padding_is_not_writable(entry.slot));
    }
    let req = slots.target_request();
    let expected = slots.slot_for(entry.pos)?;
    if entry.slot != expected {
        return Err(outside_owned_blocks(entry.slot, req));
    }
    Ok(DraftWrite {
        req,
        pos: entry.pos,
        slot: entry.slot,
    })
}

// ---------------------------------------------------------------------------
// The KV byte sink
// ---------------------------------------------------------------------------

/// The byte sink a draft-step KV write goes through. The host reference implements it
/// over [`KvHost`] (the sandbox leg); the device leg implements it over `KvDevice`.
pub trait DraftKvSink {
    /// Write one packed MLA row (`pass || scale || rot`) for `(req, pos)`.
    fn write_mla_row(
        &mut self,
        req: u32,
        pos: u32,
        layer: u32,
        pass: &[u8],
        scale: &[u8],
        rot: &[u8],
    ) -> Result<()>;
    /// Read one packed MLA row back, for the byte-level checks.
    fn read_mla_row(
        &self,
        req: u32,
        pos: u32,
        layer: u32,
        pass: &mut [u8],
        scale: &mut [u8],
        rot: &mut [u8],
    ) -> Result<()>;
}

/// The host twin arena as a draft-step sink: the sandbox leg, sharing the same
/// [`KvTables`] the slot accounting reads.
pub struct HostDraftSink<'a> {
    pub host: &'a mut KvHost,
}

impl DraftKvSink for HostDraftSink<'_> {
    fn write_mla_row(
        &mut self,
        req: u32,
        pos: u32,
        layer: u32,
        pass: &[u8],
        scale: &[u8],
        rot: &[u8],
    ) -> Result<()> {
        self.host.write_mla(req, layer, pos, pass, scale, rot)
    }

    fn read_mla_row(
        &self,
        req: u32,
        pos: u32,
        layer: u32,
        pass: &mut [u8],
        scale: &mut [u8],
        rot: &mut [u8],
    ) -> Result<()> {
        self.host.read_mla(req, layer, pos, pass, scale, rot)
    }
}

/// Write one draft token through `sink`. The refusal of a padding slot is the entry's
/// first statement, so a refused token reaches no sink and no byte.
pub fn write_draft_token<S: DraftKvSink>(
    sink: &mut S,
    slots: &DraftSlots,
    entry: &DraftSlotPlan,
    layer: u32,
    pass: &[u8],
    scale: &[u8],
    rot: &[u8],
) -> Result<()> {
    let write = resolve_draft_write(slots, entry)?;
    sink.write_mla_row(write.req, write.pos, layer, pass, scale, rot)
}

/// What one draft iteration wrote and refused.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DraftIterationReport {
    /// Accepted tokens whose row was written.
    pub accepted: u32,
    /// Refused tokens whose row was not written.
    pub refused: u32,
    /// The accepted writes, in plan order.
    pub written: Vec<DraftWrite>,
}

/// Run one draft iteration: accepted tokens go through the write entry, refused
/// tokens are counted and never reach it. A refused token whose slot is not the
/// padding sentinel is a malformed plan and is refused by name.
pub fn run_draft_iteration<S: DraftKvSink>(
    sink: &mut S,
    slots: &DraftSlots,
    plan: &[DraftSlotPlan],
    layer: u32,
    pass: &[u8],
    scale: &[u8],
    rot: &[u8],
) -> Result<DraftIterationReport> {
    let mut written = Vec::new();
    let mut refused = 0u32;
    for entry in plan {
        match entry.decision {
            DraftDecision::Refused => {
                if entry.slot != PADDING_SLOT_ID {
                    return Err(refused_without_padding(entry.slot));
                }
                refused += 1;
            }
            DraftDecision::Accepted => {
                write_draft_token(sink, slots, entry, layer, pass, scale, rot)?;
                written.push(DraftWrite {
                    req: slots.target_request(),
                    pos: entry.pos,
                    slot: entry.slot,
                });
            }
        }
    }
    Ok(DraftIterationReport {
        accepted: written.len() as u32,
        refused,
        written,
    })
}

// ---------------------------------------------------------------------------
// The resident weight source
// ---------------------------------------------------------------------------

/// The checkpoint name of the trunk LM head. Step 8 runs it because the checkpoint has no
/// `shared_head.head`, so it is the one **trunk** tensor the MTP
/// weight view must carry.
pub const LM_HEAD_NAME: &str = "lm_head.weight";

/// The full checkpoint-name prefix of the layer-78 routed-expert family.
fn expert_prefix() -> String {
    format!("model.layers.{MTP_LAYER}.mlp.experts.")
}

/// The named refusal for the absent layer-78 routed-expert family, naming the family and
/// the streamed plan section it must come from.
fn expert_family_refusal(missing: Option<&str>) -> Error {
    let missing = missing
        .map(|name| format!(" (asked for {name})"))
        .unwrap_or_default();
    Error::new(format!(
        "mtp: the layer-{MTP_LAYER} routed-expert family ({prefix}<e>.{{gate,up,down}}_proj.weight + \
         weight_scale_inv, {MTP78_ROUTED_EXPERT_TENSORS} names) is required by the moe op, but the \
         residency plan's layer-{MTP_LAYER} streamed set (LayerPlan.streamed) carries none{missing}; \
         the routed experts are streamed, not resident, so the MTP weight view must carry their \
         streamed slots",
        prefix = expert_prefix()
    ))
}

/// The named refusal for the absent trunk `lm_head.weight`, naming the global plan source.
fn trunk_head_refusal() -> Error {
    Error::new(format!(
        "mtp: the draft head op needs the trunk {LM_HEAD_NAME} (the checkpoint has no \
         shared_head.head), but the residency plan's global resident set (GLOBAL_LAYER) carries no \
         {LM_HEAD_NAME} slot; the trunk head weight must be staged through the residency plan, not \
         read from a private path"
    ))
}

/// The MTP weights of the device draft step, taken from the resident plan.
///
/// Construction takes exactly a [`ResidencyPlan`] and the [`WeightArena`] that owns
/// its slots: there is no weight argument of any other kind, so a private buffer or a
/// direct checkpoint read cannot be substituted silently. Every **resident** slot must
/// be registered in the arena (the plan's own slots are), and the four MTP artifacts
/// must all have a plan slot -- a missing one is a named refusal, never a fallback.
///
/// The layer-78 routed experts are [`TensorRole::is_streamed`], so they live in the
/// layer's [`crate::resident::LayerPlan::streamed`] set, not its resident slots: this
/// view carries their slots too (`expert_slots`) because the `moe` op consumes them,
/// and they are staged through the streamed window rather than the resident arena --
/// which is why they are not arena-checked here. Step 8's trunk `lm_head.weight`
/// (`shared_head.head` is absent) is a **global** resident slot and is carried as
/// `trunk_head`. A family or a source this view does not hold refuses by name (see
/// [`Self::require_expert_family`] / [`Self::require_trunk_head`]), never by falling
/// back to a private read.
#[derive(Clone, Debug)]
pub struct DeviceDraftWeights {
    /// The four MTP-specific artifacts, in `mtp_plan` order.
    artifacts: Vec<TensorSlot>,
    /// Layer 78's resident slots, in plan order.
    head: Vec<TensorSlot>,
    /// Layer 78's **streamed** routed-expert slots, in plan order (6 per expert:
    /// `gate/up/down` weight + `weight_scale_inv`).
    experts: Vec<TensorSlot>,
    /// The trunk `lm_head.weight` slot (`shared_head.head` is absent), if the plan holds it.
    trunk_head: Option<TensorSlot>,
    /// `artifacts` + `head` + `trunk_head`: the resident half of the whole weight source.
    source: Vec<TensorSlot>,
}

/// Check one slot list for the contiguous layer-78 routed-expert family: every ordinal
/// from 0 must be present with its six sub-slots in the fixed order. Returns the expert
/// count.
///
/// This is the **one** ordinal rule for the layer-78 routed-expert family: the MTP weight
/// view ([`DeviceDraftWeights::require_expert_family`]) and the eager driver's own layer-78
/// window (the `mtp78-device` check) both call it, so the plan's `LayerPlan.streamed`
/// enumeration and the device leg's window cannot drift apart. An empty family, a gap in
/// the ordinals, a duplicated ordinal or a sub-slot out of order is refused by name
/// (`model.layers.78.mlp.experts.<e>.<leaf>`), so a wrong expert ordinal cannot pass as a
/// plausible family.
pub fn check_expert_family_slots(slots: &[TensorSlot]) -> Result<usize> {
    if slots.is_empty() {
        return Err(expert_family_refusal(None));
    }
    if !slots.len().is_multiple_of(EXPERT_SUBSLOT_SUFFIXES.len()) {
        return Err(Error::new(format!(
            "mtp: the layer-{MTP_LAYER} routed-expert streamed set has {} slot(s), which is not a \
             multiple of the {} sub-slots per expert; the family is truncated or duplicated",
            slots.len(),
            EXPERT_SUBSLOT_SUFFIXES.len()
        )));
    }
    let experts = slots.len() / EXPERT_SUBSLOT_SUFFIXES.len();
    for ordinal in 0..experts {
        for (i, suffix) in EXPERT_SUBSLOT_SUFFIXES.iter().enumerate() {
            let want = format!("{}{ordinal}.{suffix}", expert_prefix());
            let got = &slots[ordinal * EXPERT_SUBSLOT_SUFFIXES.len() + i].name;
            if got != &want {
                return Err(Error::new(format!(
                    "mtp: the layer-{MTP_LAYER} routed-expert family is not the contiguous \
                     checkpoint family: expert ordinal {ordinal} sub-slot {i} is '{got}', \
                     expected '{want}'; a wrong expert ordinal is refused, not renumbered"
                )));
            }
        }
    }
    Ok(experts)
}

impl DeviceDraftWeights {
    /// Collect the MTP weight slots from `plan` and bind them to `arena`.
    ///
    /// The resident half (the four artifacts, layer 78's resident slots and the trunk
    /// `lm_head.weight`) is checked against `arena` here. The streamed routed-expert
    /// family is collected but not arena-checked: its slots address the reusable streamed
    /// window, not the resident arena. A plan with no layer-78 streamed set, or with no
    /// trunk head, is not refused at construction -- the ops that need them refuse by name
    /// through [`Self::require_expert_family`] / [`Self::require_trunk_head`], so the
    /// refusal names the family and the missing plan section instead of a bare slot name.
    pub fn from_plan(plan: &ResidencyPlan, arena: &WeightArena) -> Result<Self> {
        let planned = mtp_plan(&MtpConfig::model())?;
        let mut artifacts = Vec::new();
        for tensor in planned.iter().filter(|t| t.is_specific()) {
            let slot = plan
                .layers
                .iter()
                .flat_map(|layer| layer.resident.iter())
                .find(|slot| slot.name == tensor.name)
                .ok_or_else(|| {
                    Error::new(format!(
                        "mtp: the residency plan has no slot for the MTP tensor {}",
                        tensor.name
                    ))
                })?;
            artifacts.push(slot.clone());
        }
        let head_layer = plan
            .layers
            .iter()
            .find(|layer| layer.layer == MTP_LAYER)
            .ok_or_else(|| {
                Error::new(format!(
                    "mtp: the residency plan has no layer {MTP_LAYER} entry for the MTP head"
                ))
            })?;
        let head = head_layer.resident.clone();
        // The routed experts are streamed (the one role `TensorRole::is_streamed` marks),
        // so `LayerPlan.streamed` is their single source of truth -- the same axis the
        // budget and the trunk's own layer transfer read.
        let experts: Vec<TensorSlot> = head_layer.streamed_slots().cloned().collect();
        let trunk_head = plan
            .layers
            .iter()
            .flat_map(|layer| layer.resident.iter())
            .find(|slot| slot.name == LM_HEAD_NAME)
            .cloned();
        let mut source = Vec::with_capacity(artifacts.len() + head.len() + 1);
        source.extend_from_slice(&artifacts);
        source.extend_from_slice(&head);
        if let Some(head_slot) = &trunk_head {
            source.push(head_slot.clone());
        }
        for slot in &source {
            arena.check_slot(slot).map_err(|e| {
                Error::new(format!(
                    "mtp: the MTP weight slot {} is not in the resident arena: {e}",
                    slot.name
                ))
            })?;
        }
        Ok(Self {
            artifacts,
            head,
            experts,
            trunk_head,
            source,
        })
    }

    /// The four MTP artifacts, in `mtp_plan` order.
    pub fn artifacts(&self) -> &[TensorSlot] {
        &self.artifacts
    }

    /// Layer 78's resident slots, in plan order.
    pub fn head_slots(&self) -> &[TensorSlot] {
        &self.head
    }

    /// Layer 78's streamed routed-expert slots, in plan order (6 per expert).
    pub fn expert_slots(&self) -> &[TensorSlot] {
        &self.experts
    }

    /// True when `name` is one of the layer-78 **streamed** routed-expert slots this view
    /// carries.
    ///
    /// The streamed half is deliberately not in [`Self::weight_source`]: its offsets address
    /// the reusable streamed window, not the resident arena. A caller that must route the
    /// read to the staged window rather than to the resident arena asks here, so the
    /// streamed axis is decided by the same view that owns the slots. A name this view does
    /// not carry is not streamed.
    pub fn is_streamed_slot(&self, name: &str) -> bool {
        self.experts.iter().any(|slot| slot.name == name)
    }

    /// The trunk `lm_head.weight` slot (step 8), or a named refusal naming the missing
    /// global plan source.
    pub fn trunk_head_slot(&self) -> Result<&TensorSlot> {
        self.trunk_head.as_ref().ok_or_else(trunk_head_refusal)
    }

    /// Refuse when the layer-78 routed-expert family is absent, naming the family and the
    /// streamed plan section it must come from.
    pub fn require_trunk_head(&self) -> Result<&TensorSlot> {
        self.trunk_head_slot()
    }

    /// The contiguous layer-78 routed-expert family this view holds: every ordinal from 0
    /// must be present with its six sub-slots in the fixed order. Returns the expert count.
    ///
    /// An empty family, a gap in the ordinals, a duplicated ordinal or a sub-slot out of
    /// order is refused by name (`model.layers.78.mlp.experts.<e>.<leaf>`), so a wrong
    /// expert ordinal cannot pass as a plausible family.
    pub fn require_expert_family(&self) -> Result<usize> {
        check_expert_family_slots(&self.experts)
    }

    /// [`Self::require_expert_family`] plus the checkpoint's own count: `n_routed_experts`
    /// experts and `3 x (weight + scale) x 256` names. The real path asks for this, so a
    /// plan that carries only part of the routed family is a named refusal.
    pub fn require_checkpoint_expert_family(&self) -> Result<usize> {
        let experts = self.require_expert_family()?;
        let slots = self.experts.len();
        if experts != MTP78_N_ROUTED_EXPERTS as usize
            || slots != MTP78_ROUTED_EXPERT_TENSORS
        {
            return Err(Error::new(format!(
                "mtp: the layer-{MTP_LAYER} routed-expert family carries {experts} expert(s) / {slots} \
                 slot(s), but the checkpoint's single constant is {MTP78_N_ROUTED_EXPERTS} experts / \
                 {MTP78_ROUTED_EXPERT_TENSORS} names; a partial family is refused"
            )));
        }
        Ok(experts)
    }

    /// Every planned MTP slot (artifacts, the head layer, then the trunk head): the
    /// resident half of the weight source.
    pub fn weight_source(&self) -> &[TensorSlot] {
        &self.source
    }

    /// The planned slot of one tensor name, or a named refusal. The routed-expert family
    /// and the trunk head are resolved here too, so the whole 8-op chain's tensor surface
    /// has one lookup entrance.
    pub fn slot_for(&self, name: &str) -> Result<&TensorSlot> {
        if let Some(slot) = self.source.iter().find(|slot| slot.name == name) {
            return Ok(slot);
        }
        if let Some(slot) = self.experts.iter().find(|slot| slot.name == name) {
            return Ok(slot);
        }
        Err(self.missing_source(name))
    }

    /// The refusal for a name this view does not hold: family-level when the name is in
    /// the routed-expert family or is the trunk head, so the *source* is named rather than
    /// only the tensor.
    fn missing_source(&self, name: &str) -> Error {
        if name.starts_with(&expert_prefix()) && self.experts.is_empty() {
            return expert_family_refusal(Some(name));
        }
        if name == LM_HEAD_NAME && self.trunk_head.is_none() {
            return trunk_head_refusal();
        }
        Error::new(format!(
            "mtp: the residency plan has no MTP slot named {name}"
        ))
    }

    /// True only for a slot this plan produced; a private weight buffer's slot is not
    /// one of them and is refused by name -- for the routed family too, so a second,
    /// private expert path is refused instead of trusted.
    pub fn check_slot(&self, slot: &TensorSlot) -> Result<()> {
        if self.source.iter().any(|planned| planned == slot)
            || self.experts.iter().any(|planned| planned == slot)
        {
            Ok(())
        } else {
            Err(Error::new(format!(
                "mtp: slot {} is not a planned MTP slot (a private weight buffer is refused)",
                slot.name
            )))
        }
    }

    /// A non-owning device view of one planned MTP slot.
    pub fn view(&self, arena: &WeightArena, slot: &TensorSlot) -> Result<DeviceBuf> {
        self.check_slot(slot)?;
        Ok(arena.view(slot))
    }
}

// ---------------------------------------------------------------------------
// The head operator chain: the frozen op order and the kernels it reuses
// ---------------------------------------------------------------------------
//
// `mtp.rs` fixes *which tensors* the head owns and `forward.rs` fixes the draft/verify
// state machine, but neither executes layer 78: `Model::forward_speculative` takes a
// `DraftSource` seam and the head's projections are the device side. This section is the
// contract the device leg must follow: the exact op order, the existing kernel entry each
// op reuses, and the `mtp_plan` tensor surface each op consumes. It runs no kernel and it
// holds no weight; it makes the chain judgeable without a GPU and refuses a chain that
// deviates, so the lease leg cannot silently run a different order.

/// One operator of the layer-78 MTP draft chain, in the order it must run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DraftChainOp {
    /// `hnorm` RMSNorm of the target step's hidden state.
    Hnorm,
    /// `enorm` RMSNorm of the draft step's embedding row.
    Enorm,
    /// `eh_proj`: the `[enorm(e), hnorm(h)]` BF16 projection back to hidden width.
    ///
    /// Spec deviation O3 (recorded, not silent): the first version of this comment said
    /// `[hnorm(h); enorm(e)]`. The ported upstream layout is **`e` first**
    /// (`deepseek_v32/nvidia/mtp.py` + `common/kernels.py` + the llama.cpp twin's
    /// `ggml_concat(ctx0, e_norm, h_norm, 0)`), and the order is carried as an explicit
    /// [`crate::mtp_head::ConcatOrder`] parameter on the host twin, so it is judged by a
    /// gate (G-MTP78-1) rather than by this comment.
    EhProj,
    /// Layer 78's attention block (the trunk's five MLA projections).
    Attention,
    /// Layer 78's own DSA indexer: step 0 computes the top-k, later steps reuse it.
    Indexer,
    /// Layer 78's routed MoE (the 256-expert family of `mtp_expert_names`) **including**
    /// the shared-expert family (the block's MLP is a MoE with
    /// `n_shared_experts = 1`).
    Moe,
    /// `shared_head.norm`, the last norm before the trunk head.
    SharedHeadNorm,
    /// The trunk `lm_head` GEMV and the greedy argmax: the draft logits and token.
    DraftHead,
}

/// The `model.layers.<MTP_LAYER>.` prefix every head tensor name shares.
fn layer78(name: &str) -> String {
    format!("model.layers.{MTP_LAYER}.{name}")
}

impl DraftChainOp {
    /// The op's name in the chain line and in every refusal.
    pub fn name(self) -> &'static str {
        match self {
            Self::Hnorm => "hnorm",
            Self::Enorm => "enorm",
            Self::EhProj => "eh_proj",
            Self::Attention => "attention",
            Self::Indexer => "indexer",
            Self::Moe => "moe",
            Self::SharedHeadNorm => "shared_head.norm",
            Self::DraftHead => "lm_head",
        }
    }

    /// The activation the op produces, so the order is readable as a data flow.
    pub fn output(self) -> &'static str {
        match self {
            Self::Hnorm => "h_norm",
            Self::Enorm => "e_norm",
            Self::EhProj => "layer_input",
            Self::Attention => "attention_out",
            Self::Indexer => "index_topk",
            Self::Moe => "mlp_out",
            Self::SharedHeadNorm => "normed",
            Self::DraftHead => "draft_logits",
        }
    }

    /// The **existing** kernel entry this op reuses. No new kernel may enter the chain;
    /// [`check_chain_kernel`] refuses anything outside this set.
    pub fn kernel(self) -> &'static str {
        match self {
            Self::Hnorm | Self::Enorm | Self::SharedHeadNorm => "mimo26f_kernels::norm::rms_norm_device",
            Self::EhProj | Self::DraftHead => "mimo26f_kernels::lm_head::lm_head_gemv_device",
            Self::Attention | Self::Indexer | Self::Moe => {
                "forward_device::EagerForwardDevice::compute_layer"
            }
        }
    }

    /// The `mtp_plan` tensors the op consumes, in full checkpoint-name form. The four
    /// MTP-specific artifacts are `hnorm`/`enorm`/`eh_proj`/`shared_head.norm`; the
    /// layer-78 block's tensors are the ones `mtp_plan` measures for it. `lm_head` is the
    /// **trunk** head (`shared_head.head` is absent), so the last op consumes no
    /// layer-78 tensor and is bound through the global plan entry instead.
    pub fn tensors(self) -> Vec<String> {
        let names: &[&str] = match self {
            Self::Hnorm => &["hnorm.weight"],
            Self::Enorm => &["enorm.weight"],
            Self::EhProj => &["eh_proj.weight"],
            Self::Attention => &[
                "input_layernorm.weight",
                "self_attn.q_a_proj.weight",
                "self_attn.q_a_proj.weight_scale_inv",
                "self_attn.q_a_layernorm.weight",
                "self_attn.q_b_proj.weight",
                "self_attn.q_b_proj.weight_scale_inv",
                "self_attn.kv_a_proj_with_mqa.weight",
                "self_attn.kv_a_proj_with_mqa.weight_scale_inv",
                "self_attn.kv_a_layernorm.weight",
                "self_attn.kv_b_proj.weight",
                "self_attn.kv_b_proj.weight_scale_inv",
                "self_attn.o_proj.weight",
                "self_attn.o_proj.weight_scale_inv",
            ],
            Self::Indexer => &[
                "self_attn.indexer.wk.weight",
                "self_attn.indexer.wk.weight_scale_inv",
                "self_attn.indexer.wq_b.weight",
                "self_attn.indexer.wq_b.weight_scale_inv",
                "self_attn.indexer.weights_proj.weight",
                "self_attn.indexer.k_norm.weight",
                "self_attn.indexer.k_norm.bias",
            ],
            Self::Moe => &[
                "post_attention_layernorm.weight",
                "mlp.gate.weight",
                "mlp.gate.e_score_correction_bias",
                // The shared-expert family: the six names `mtp_plan` missed
                // before the 27 -> 33 correction. `glm4_moe.py` builds the layer's MLP with
                // `shared_experts.*`, so the MoE op consumes them.
                "mlp.shared_experts.gate_proj.weight",
                "mlp.shared_experts.gate_proj.weight_scale_inv",
                "mlp.shared_experts.up_proj.weight",
                "mlp.shared_experts.up_proj.weight_scale_inv",
                "mlp.shared_experts.down_proj.weight",
                "mlp.shared_experts.down_proj.weight_scale_inv",
            ],
            Self::SharedHeadNorm => &["shared_head.norm.weight"],
            Self::DraftHead => &[],
        };
        names.iter().map(|n| layer78(n)).collect()
    }
}

/// The frozen execution order of one draft step's head chain.
///
/// `eh_proj` runs before the layer-78 block, the block before `shared_head.norm`, and the
/// norm before the draft head. `index_share` only changes *where the indexer's set comes
/// from* on steps after step 0; it never changes this op order.
pub const MTP_DRAFT_CHAIN: [DraftChainOp; 8] = [
    DraftChainOp::Hnorm,
    DraftChainOp::Enorm,
    DraftChainOp::EhProj,
    DraftChainOp::Attention,
    DraftChainOp::Indexer,
    DraftChainOp::Moe,
    DraftChainOp::SharedHeadNorm,
    DraftChainOp::DraftHead,
];

/// Refuse a chain whose op order is not the frozen one. The refusal names the first
/// position that differs and both op names, so a permuted chain is judged, not assumed.
pub fn check_op_order(order: &[DraftChainOp]) -> Result<()> {
    if order.len() != MTP_DRAFT_CHAIN.len() {
        return Err(Error::new(format!(
            "mtp: the draft chain has {} op(s), the frozen chain has {}",
            order.len(),
            MTP_DRAFT_CHAIN.len()
        )));
    }
    for (i, (got, want)) in order.iter().zip(MTP_DRAFT_CHAIN.iter()).enumerate() {
        if got != want {
            return Err(Error::new(format!(
                "mtp: the draft chain op {i} is {} but the frozen order requires {}",
                got.name(),
                want.name()
            )));
        }
    }
    Ok(())
}

/// Refuse a kernel that is not one of the entries the frozen chain reuses: the device
/// draft step adds no kernel, so a new entry is a named refusal rather than a silent
/// growth of the kernel surface.
pub fn check_chain_kernel(kernel: &str) -> Result<()> {
    if MTP_DRAFT_CHAIN.iter().any(|op| op.kernel() == kernel) {
        Ok(())
    } else {
        Err(Error::new(format!(
            "mtp: the draft chain may only reuse the existing kernels, {kernel} is not one of them"
        )))
    }
}

/// The layer-78 head chain bound to the resident weight plan.
///
/// Construction is the device leg's only weight entry: it checks the chain tensor surface
/// against the measured `mtp_plan`, then binds every chain tensor to a slot of
/// [`DeviceDraftWeights`] (which itself comes from [`ResidencyPlan`] + [`WeightArena`]). A
/// tensor the plan measures but the residency plan does not hold, or a chain tensor the
/// plan does not measure, is a named refusal -- never a private buffer and never a
/// substituted name.
#[derive(Clone, Debug)]
pub struct DraftChainPlan {
    ops: Vec<DraftChainOp>,
    kernels: Vec<&'static str>,
    tensors: Vec<String>,
}

impl DraftChainPlan {
    /// The **declared** routed-expert family of layer 78: its 1536 names.
    ///
    /// The family is on the chain (the `Moe` op must consume it) but is declared as a
    /// pattern rather than listed in `mtp_plan`, which keeps 1536 literals out of the
    /// measured plan without hiding them: [`DraftChainPlan::role_inventory`] hands the
    /// parsed set to the gate, which diffs it against the official shard names.
    pub fn expert_family() -> Result<ExpertFamily> {
        ExpertFamily::declared(&MtpConfig::model())
    }

    /// The chain's role inventory: `(plan, experts)` where `plan` is the 33 non-routed
    /// names of `mtp_plan` and `experts` is the 1536-name routed family.
    ///
    /// The judgeable surface of layer 78 is the **union**, not `mtp_plan` alone: a
    /// two-way diff over `plan` stays green when the whole 1536-name expert family is
    /// missing, which is exactly the blind spot a plan-only diff has.
    pub fn role_inventory() -> Result<(BTreeSet<String>, ExpertFamily)> {
        let plan: BTreeSet<String> = mtp_plan(&MtpConfig::model())?
            .into_iter()
            .map(|t| t.name)
            .collect();
        Ok((plan, Self::expert_family()?))
    }

    /// Check the frozen chain's tensor surface against the measured `mtp_plan` and return
    /// the plan. This is the part a sandbox can judge without weights.
    ///
    /// The check is **two-way**: a chain tensor the plan does not measure and a measured
    /// plan tensor the chain does not consume are both named refusals.
    pub fn surface() -> Result<Self> {
        Self::surface_from(&MTP_DRAFT_CHAIN)
    }

    /// [`DraftChainPlan::surface`] over an explicit chain, so a gate can inject a permuted
    /// or extended chain and watch the refusal fire.
    pub fn surface_from(chain: &[DraftChainOp]) -> Result<Self> {
        let measured: BTreeSet<String> = mtp_plan(&MtpConfig::model())?
            .into_iter()
            .map(|t| t.name)
            .collect();
        let mut tensors = Vec::new();
        for op in chain {
            let names = op.tensors();
            check_op_tensors(*op, &names, &measured)?;
            tensors.extend(names);
        }
        let consumed: BTreeSet<String> = tensors.iter().cloned().collect();
        check_plan_consumed(&measured, &consumed)?;
        Ok(Self {
            ops: chain.to_vec(),
            kernels: chain.iter().map(|op| op.kernel()).collect(),
            tensors,
        })
    }

    /// The full binding: the measured surface **and** one resident plan slot per chain
    /// tensor. The device draft step is built from this, so a tensor without a resident
    /// slot is refused by name before any kernel runs.
    ///
    /// The layer-78 indexer is checked first and refused by name: a missing
    /// indexer weight must not fall back to a dense MLA block, because the checkpoint
    /// measures an indexer for layer 78 even though `indexer_types` omits it.
    pub fn from_weights(weights: &DeviceDraftWeights) -> Result<Self> {
        let plan = Self::surface()?;
        // The non-indexer ops bind first, so a partial plan still names the first op that
        // needs a tensor (the historical refusal shape). The indexer is then checked by its
        // own layer-78 indexer entrance, which has the dense-MLA refusal text.
        for op in MTP_DRAFT_CHAIN.iter().filter(|op| **op != DraftChainOp::Indexer) {
            for name in op.tensors() {
                weights.slot_for(&name).map_err(|e| {
                    Error::new(format!(
                        "mtp: the draft chain op {} needs tensor {name}, but {e}",
                        op.name()
                    ))
                })?;
            }
        }
        require_layer78_indexer(weights)?;
        Ok(plan)
    }

    /// The frozen op order.
    pub fn ops(&self) -> &[DraftChainOp] {
        &self.ops
    }

    /// The existing kernel entry of every op, in order (one entry per op).
    pub fn kernels(&self) -> &[&'static str] {
        &self.kernels
    }

    /// Every layer-78 tensor the chain consumes, in op order.
    pub fn tensors(&self) -> &[String] {
        &self.tensors
    }

    /// The chain as one line: `ops=hnorm>enorm>...>lm_head tensors=33 hnorm_eps=1e-5
    /// enorm_eps=1e-5`, with both eps fields rendered from the single
    /// [`crate::mtp::MTP78_EPS`] constant (G-MTP78-0).
    pub fn line(&self) -> String {
        let ops: Vec<&str> = self.ops.iter().map(|op| op.name()).collect();
        format!(
            "ops={} tensors={} hnorm_eps={:e} enorm_eps={:e}",
            ops.join(">"),
            self.tensors.len(),
            crate::mtp::MTP78_EPS,
            crate::mtp::MTP78_EPS
        )
    }
}

/// The declared routed-expert family of layer 78: 256 experts x 3 leaves x
/// `{weight, weight_scale_inv}` = 1536 names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertFamily {
    names: Vec<String>,
}

impl ExpertFamily {
    /// Parse the family from the one pattern [`crate::mtp::mtp_expert_family_names`]
    /// states, so "the family is declared" is a code fact the gate can re-parse.
    pub fn declared(cfg: &MtpConfig) -> Result<Self> {
        Ok(Self {
            names: crate::mtp::mtp_expert_family_names(cfg)?,
        })
    }

    /// The family's names.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Wrap an explicit name list. Used by the gate's negative injection (a family with a
    /// whole leaf family dropped); production always parses via [`ExpertFamily::declared`].
    pub fn from_names(names: Vec<String>) -> Self {
        Self { names }
    }

    /// The family's count (1536 for the checkpoint's 256 experts).
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// True when the family is empty (never true for a validated config; present so the
    /// `len`/`is_empty` lint pair stays honest).
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}

/// Check one op's tensor list against the measured plan: a name the plan does not measure
/// is the unmeasured-tensor refusal, naming the op and the tensor.
///
/// Public so a gate can inject a foreign temperature name into a real op and watch the
/// two-way diff go red without editing the frozen chain.
pub fn check_op_tensors(
    op: DraftChainOp,
    names: &[String],
    measured: &BTreeSet<String>,
) -> Result<()> {
    for name in names {
        if !measured.contains(name) {
            return Err(Error::new(format!(
                "mtp: the draft chain op {} consumes {name}, which the measured mtp_plan \
                 ({} names) does not contain",
                op.name(),
                measured.len()
            )));
        }
    }
    Ok(())
}

/// The reverse direction of that diff: every measured plan tensor must be consumed by
/// the chain. A plan tensor no op consumes is named, never ignored.
pub fn check_plan_consumed(measured: &BTreeSet<String>, consumed: &BTreeSet<String>) -> Result<()> {
    let extra: Vec<&String> = measured.difference(consumed).collect();
    if !extra.is_empty() {
        return Err(Error::new(format!(
            "mtp: the measured mtp_plan carries {} tensor(s) no chain op consumes: {:?}",
            extra.len(),
            extra
        )));
    }
    Ok(())
}

/// The two-way difference over the **role inventory**: `shard` is the layer-78 name set
/// the checkpoint measures, `(plan, experts)` is what the chain declares.
///
/// Both directions are named, and the expert family's count is reported, so dropping the
/// 1536-name family cannot pass by staying silent: the missing direction is the whole
/// family.
pub fn diff_role_inventory(
    shard: &BTreeSet<String>,
    plan: &BTreeSet<String>,
    experts: &ExpertFamily,
) -> Result<()> {
    let mut declared: BTreeSet<String> = plan.clone();
    for name in experts.names() {
        declared.insert(name.clone());
    }
    let missing: Vec<&String> = declared.difference(shard).collect();
    let extra: Vec<&String> = shard.difference(&declared).collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(Error::new(format!(
            "mtp: the layer-78 role inventory differs from the checkpoint shard in both \
             directions: declared-but-not-in-shard={} (experts={}), \
             in-shard-but-not-declared={}; the first few are {:?} / {:?}",
            missing.len(),
            experts.len(),
            extra.len(),
            missing.iter().take(4).collect::<Vec<_>>(),
            extra.iter().take(4).collect::<Vec<_>>()
        )));
    }
    Ok(())
}

/// Refuse a missing layer-78 indexer by name.
///
/// Layer 78 owns a DSA indexer even though the official `indexer_types` omits it (the
/// registry measures 22 indexer tensors: 21 trunk full layers + layer 78). A head that
/// quietly ran a dense MLA block would silently reuse the wrong top-k, so the absence of
/// any indexer tensor is a named refusal, never a fallback.
pub fn require_layer78_indexer(weights: &DeviceDraftWeights) -> Result<()> {
    for name in [
        "self_attn.indexer.wk.weight",
        "self_attn.indexer.wk.weight_scale_inv",
        "self_attn.indexer.wq_b.weight",
        "self_attn.indexer.wq_b.weight_scale_inv",
        "self_attn.indexer.weights_proj.weight",
        "self_attn.indexer.k_norm.weight",
        "self_attn.indexer.k_norm.bias",
    ] {
        if weights.slot_for(&layer78(name)).is_err() {
            return Err(Error::new(format!(
                "mtp78: layer {MTP_LAYER} needs its own DSA indexer; a dense-MLA fallback \
                 is not permitted (missing {})",
                layer78(name)
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The S = 1 row-slot compaction twin
// ---------------------------------------------------------------------------

/// The upstream `compact_topk_indices` step's named refusal.
///
/// The message names both slots, so a wrong gather says which row it read and which
/// block slot the table carries, instead of silently addressing the wrong KV row.
fn index_row_slot_mismatch(row: u32, slot: u32) -> Error {
    Error::new(format!(
        "mtp78: index row slot {row} does not map to block slot {slot}; the S=1 identity \
         could not be established"
    ))
}

/// The row -> block-slot gather of the DSA index table: the twin of the upstream
/// `compact_topk_indices` step the head's indexer feeds.
///
/// The indexer emits its selected keys as **row slots** (logical rows of the request's
/// own visible context, numbered from 0 in position order). The sparse MLA consumer
/// addresses the paged cache by **block slot**, so every selected row is resolved
/// through the request's row -> block-slot table. A row outside that table is named
/// rather than read out of bounds.
pub fn compact_index_rows(rows: &[u32], request_slot_ids: &[u32]) -> Result<Vec<u32>> {
    rows.iter()
        .map(|&row| {
            request_slot_ids.get(row as usize).copied().ok_or_else(|| {
                Error::new(format!(
                    "mtp78: index row slot {row} is outside the {}-entry block-slot table",
                    request_slot_ids.len()
                ))
            })
        })
        .collect()
}

/// The `S = 1` identity twin (G-MTP78-10).
///
/// With a single request and one query position per step there is no row shift inside a
/// step, so the selected row slot must be its own ordinal and the block slot the index
/// table carries must be exactly the one the request's block table resolves that row to:
/// `index_row_slot(r) == r  =>  block_slot(r) == slot_ids[r]`. The gather is recomputed
/// here from the **authoritative** block-slot table (not read back out of the index
/// table), so a table built with a missing row shift is a named refusal rather than a
/// silently wrong address. This is the twin the upstream `compact_topk_indices` needs;
/// there is no separate device row-shift operator for `S = 1`.
pub fn check_index_row_slot_identity(
    rows: &[u32],
    index_block_slots: &[u32],
    request_slot_ids: &[u32],
) -> Result<()> {
    if rows.len() != index_block_slots.len() {
        return Err(Error::new(format!(
            "mtp78: the index table carries {} row slot(s) but {} block slot(s)",
            rows.len(),
            index_block_slots.len()
        )));
    }
    let gathered = compact_index_rows(rows, request_slot_ids)?;
    for (ordinal, ((&row, &slot), &want)) in rows
        .iter()
        .zip(index_block_slots.iter())
        .zip(gathered.iter())
        .enumerate()
    {
        if row as usize != ordinal || slot != want {
            return Err(index_row_slot_mismatch(row, slot));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The temperature-0 identity criterion, as a checked function
// ---------------------------------------------------------------------------

/// The token-for-token identity of one speculative run against the plain run at
/// temperature 0: the E5 criterion the device draft step must satisfy
/// (`tests/e5_mtp.rs`). Producing it as a value keeps the criterion
/// checkable without a GPU and lets the evidence line report the exact first divergence.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DraftIdentity {
    /// True only when the two sequences are element-wise equal.
    pub identical: bool,
    /// The first index that differs, or the shorter length when one sequence is a prefix
    /// of the other; `None` only when the sequences are identical.
    pub first_diff: Option<usize>,
    /// The length compared: the plain sequence's length.
    pub len: usize,
}

impl DraftIdentity {
    /// `identical=yes first_diff=none`, or `identical=no first_diff=<i>`.
    pub fn line(&self) -> String {
        let ident = if self.identical { "yes" } else { "no" };
        match self.first_diff {
            Some(i) => format!("identical={ident} first_diff={i}"),
            None => format!("identical={ident} first_diff=none"),
        }
    }
}

/// The temperature-0 identity criterion: `plain` (the non-speculative greedy sequence)
/// and `spec` (the speculative one) must be equal element for element. An empty sequence
/// is refused by name rather than reported as a vacuous `identical=yes`.
pub fn draft_identity(plain: &[u32], spec: &[u32]) -> Result<DraftIdentity> {
    if plain.is_empty() || spec.is_empty() {
        return Err(Error::new(
            "mtp: the temperature-0 draft identity criterion needs two non-empty token \
             sequences",
        ));
    }
    let shared = plain.len().min(spec.len());
    let first = (0..shared).find(|&i| plain[i] != spec[i]);
    let first_diff = match first {
        Some(i) => Some(i),
        None if plain.len() == spec.len() => None,
        None => Some(shared),
    };
    Ok(DraftIdentity {
        identical: plain == spec,
        first_diff,
        len: plain.len(),
    })
}
