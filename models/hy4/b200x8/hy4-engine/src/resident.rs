//! Device weight residency: the per-layer plan, its arena views and the
//! byte ledger.
//!
//! The plan is derived from the loader's [`LoadPlan`]. The resident/streamed
//! split has exactly one source of truth, [`TensorRole::is_streamed`] -- the same
//! predicate [`crate::Model::budget_with_capacity`] uses -- so a plan can never
//! disagree with the budget it is checked against (review finding F8).
//!
//! Layout rules (gate G-P5A1-14):
//!
//!   * every slot offset is 4096-byte aligned (O_DIRECT reads and pinned
//!     staging need it);
//!   * a scale slot's length is the block-grid length from
//!     [`hy4_kernels::fp8_layout::scale_shape`], never re-derived here;
//!   * one expert's six sub-slots sit in the fixed order `gate.weight,
//!     gate.scale, up.weight, up.scale, down.weight, down.scale`, and experts
//!     are ascending, so the layout is reproducible byte for byte.
//!
//! Nothing in this module touches a device on its own: [`ResidencyPlan`] is pure
//! host arithmetic, and the arena entrances that need real memory return named
//! errors in the declarations-only build instead of panicking.

use std::collections::BTreeMap;

use hy4_kernels::fp8_layout::{scale_shape, validate_block_shapes};
use hy4_kernels::DeviceBuf;

use crate::weights::{
    ExpertProj, LoadPlan, PlanCounters, PlanEntry, RevertSet, TensorRole, EXPECTED_CHECKPOINT_SCALES,
    EXPECTED_INDEX_ENTRIES, EXPECTED_SKIPPED_ENTRIES, EXPECTED_TOTAL_TENSORS, EXPECTED_WEIGHTS, SCALE_SUFFIX,
};
use crate::{Error, MemoryBudget, Result};

/// Slot alignment required by O_DIRECT reads and pinned staging.
pub const SLOT_ALIGN: usize = 4096;

/// Layer id for tensors the registry gives no layer (`embed_tokens`, `lm_head`,
/// the final norm). An explicit sentinel, so such a tensor can never be mistaken
/// for a trunk layer; it sorts after every real layer.
pub const GLOBAL_LAYER: u16 = u16::MAX;

/// The six sub-slots of one expert, in the order the `Plain` grouped-GEMM path
/// expects (the host decode step chose `Plain` x2 over the fused `GateUpFused` weight layout).
pub const EXPERT_SUBSLOT_SUFFIXES: [&str; 6] = [
    "gate_proj.weight",
    "gate_proj.weight_scale",
    "up_proj.weight",
    "up_proj.weight_scale",
    "down_proj.weight",
    "down_proj.weight_scale",
];

/// Projection names in the fixed gate/up/down order, for error messages.
const EXPERT_PROJ_NAMES: [&str; 3] = ["gate", "up", "down"];

/// One tensor slot inside an arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSlot {
    pub name: String,
    pub off: usize,
    pub len: usize,
}

/// One expert's complete streamed set: 3 projections x (weight, scale).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertSlot {
    pub expert: u16,
    pub proj: [TensorSlot; 6],
}

/// One layer's slots: the resident tensors of that layer and its streamed experts.
///
/// The two offset spaces are deliberately separate:
///
///   * `resident[i].off` is a **global** offset inside the resident arena,
///     strictly increasing and non-overlapping across all layers;
///   * `streamed[e].proj[j].off` is a **layer-local** offset inside the reusable
///     layer-arena window, 0-based, strictly increasing within that layer,
///     expert-major and then the fixed six-slot order. The 77 layers are *not*
///     laid out in one address space: the MVP arena is one `DeviceBuf::alloc` of
///     the peak window.
///
/// `streamed_bytes` is that layer's accounting sum of streamed slot lengths
/// (weight + scale), which is what `MemoryBudget::expert_bytes_per_layer`
/// measures; the aligned arena window is `ResidencyPlan::streamed_arena_bytes`.
///
/// Global (layer-less) tensors live in the [`GLOBAL_LAYER`] entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPlan {
    pub layer: u16,
    pub resident: Vec<TensorSlot>,
    pub streamed: Vec<ExpertSlot>,
    pub streamed_bytes: u64,
}

impl LayerPlan {
    /// Every streamed sub-slot of this layer, in layout order.
    pub fn streamed_slots(&self) -> impl Iterator<Item = &TensorSlot> {
        self.streamed.iter().flat_map(|e| e.proj.iter())
    }

    /// Sum of the resident slot lengths.
    pub fn resident_bytes(&self) -> u64 {
        self.resident.iter().map(|s| s.len as u64).sum()
    }
}

/// The device residency plan for one checkpoint.
///
/// Two offset spaces, not one:
///
///   * `resident_bytes` is the accounting sum of the whole resident set, laid out
///     in one global offset space; it must equal `MemoryBudget::resident_bytes`;
///   * `streamed_peak_bytes` is `max(layer.streamed_bytes)` over the layers and
///     must equal `MemoryBudget::expert_bytes_per_layer`. The streamed slots of
///     each layer are layer-local (0-based), and one layer-arena window of that
///     peak size is allocated and reused - not 77 windows at once.
///
/// `streamed_bytes` is the sum over all layers (the ledger total).
/// `resident_arena_bytes` and `streamed_arena_bytes` are the allocation sizes
/// after 4096-byte alignment; they are at least the corresponding accounting
/// sums because every slot start is aligned (the difference is per-slot padding).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidencyPlan {
    pub layers: Vec<LayerPlan>,
    pub resident_bytes: u64,
    pub streamed_peak_bytes: u64,
    pub streamed_bytes: u64,
    pub resident_arena_bytes: u64,
    pub streamed_arena_bytes: u64,
}

/// Per-layer grouping while building: resident entries in plan order, experts by
/// projection.
#[derive(Default)]
struct LayerBuild<'a> {
    resident: Vec<&'a PlanEntry>,
    experts: BTreeMap<u16, [Option<&'a PlanEntry>; 3]>,
}

/// Round `off` up to the next [`SLOT_ALIGN`] boundary.
fn align_up(off: usize) -> Result<usize> {
    let rem = off % SLOT_ALIGN;
    if rem == 0 {
        return Ok(off);
    }
    off.checked_add(SLOT_ALIGN - rem)
        .ok_or_else(|| Error::new("resident: arena offset overflow while aligning to 4096 B"))
}

/// The slot length of one planned weight.
fn entry_len(e: &PlanEntry) -> Result<usize> {
    let bytes = usize::try_from(e.bytes).map_err(|_| {
        Error::new(format!(
            "resident: {} is {} B, which does not fit this host's address space",
            e.name, e.bytes
        ))
    })?;
    if bytes == 0 {
        return Err(Error::new(format!(
            "resident: {} has a zero-byte weight",
            e.name
        )));
    }
    Ok(bytes)
}

/// The slot length of one block scale, on the 128-block grid.
///
/// The grid comes from [`scale_shape`] and is cross-checked against the declared
/// shape with [`validate_block_shapes`]; the formula `ceil(out/128) * ceil(in/128) * 4`
/// is never re-derived here.
fn scale_slot_len(e: &PlanEntry) -> Result<usize> {
    let (rows, cols) = e.shape_2d().ok_or_else(|| {
        Error::new(format!(
            "resident: {} carries a block scale but is not 2-D (shape {:?})",
            e.name, e.shape
        ))
    })?;
    let scale = e
        .scale
        .as_ref()
        .ok_or_else(|| Error::new(format!("resident: {} has no block scale to size", e.name)))?;
    let (want_rows, want_cols) = scale_shape(rows, cols);
    let (declared_rows, declared_cols) = match scale.shape.as_slice() {
        [r, c] => (
            u32::try_from(*r)
                .map_err(|_| Error::new(format!("resident: {} scale rows overflow", e.name)))?,
            u32::try_from(*c)
                .map_err(|_| Error::new(format!("resident: {} scale cols overflow", e.name)))?,
        ),
        _ => {
            return Err(Error::new(format!(
                "resident: {} scale shape {:?} is not 2-D",
                e.name, scale.shape
            )))
        }
    };
    validate_block_shapes(rows, cols, declared_rows, declared_cols).map_err(|err| {
        Error::new(format!(
            "resident: {} scale shape {:?} is off the 128-block grid: {err}",
            e.name, scale.shape
        ))
    })?;
    let elems = (want_rows as usize)
        .checked_mul(want_cols as usize)
        .ok_or_else(|| Error::new(format!("resident: {} scale grid overflows", e.name)))?;
    // The official checkpoint stores F32 scales: 4 bytes per grid element.
    let len = elems
        .checked_mul(4)
        .ok_or_else(|| Error::new(format!("resident: {} scale length overflows", e.name)))?;
    if scale.bytes != len as u64 {
        return Err(Error::new(format!(
            "resident: {} scale declares {} B but the 128-block grid implies {len} B",
            e.name, scale.bytes
        )));
    }
    Ok(len)
}

/// Projection column in the fixed gate/up/down order.
fn proj_index(p: ExpertProj) -> usize {
    match p {
        ExpertProj::Gate => 0,
        ExpertProj::Up => 1,
        ExpertProj::Down => 2,
    }
}

/// The `(expert, projection)` of a streamed entry.
///
/// Only [`TensorRole::is_streamed`] decides *whether* an entry is streamed; this
/// just reads the expert coordinates the streamed role carries.
fn streamed_key(e: &PlanEntry) -> Result<(u16, ExpertProj)> {
    match e.role {
        TensorRole::Fp8Expert { expert, proj, .. } => Ok((expert, proj)),
        _ => Err(Error::new(format!(
            "resident: {} is classified streamed but is not an expert tensor",
            e.name
        ))),
    }
}

impl ResidencyPlan {
    /// Build the residency plan for a load plan.
    ///
    /// Deterministic: the same [`LoadPlan`] always yields byte-identical
    /// [`LayerPlan`] values, because layers come from a `BTreeMap`, resident
    /// entries are sorted by name, and experts are ascending with their six
    /// sub-slots in the fixed order.
    pub fn build(plan: &LoadPlan) -> Result<Self> {
        let mut grouped: BTreeMap<u16, LayerBuild<'_>> = BTreeMap::new();
        for e in &plan.entries {
            let layer = e.role.layer().unwrap_or(GLOBAL_LAYER);
            let build = grouped.entry(layer).or_default();
            if e.role.is_streamed() {
                let (expert, proj) = streamed_key(e)?;
                build.experts.entry(expert).or_insert_with(|| [None; 3])[proj_index(proj)] =
                    Some(e);
            } else {
                build.resident.push(e);
            }
        }

        let mut layers = Vec::with_capacity(grouped.len());
        let mut resident_cursor = 0usize;
        let mut resident_bytes = 0u64;
        let mut streamed_bytes = 0u64;
        let mut streamed_peak_bytes = 0u64;
        let mut streamed_arena_bytes = 0usize;

        for (layer, mut build) in grouped {
            build.resident.sort_by(|a, b| a.name.cmp(&b.name));

            let mut resident = Vec::with_capacity(build.resident.len() * 2);
            for e in build.resident {
                let len = entry_len(e)?;
                resident_cursor = align_up(resident_cursor)?;
                resident.push(TensorSlot {
                    name: e.name.clone(),
                    off: resident_cursor,
                    len,
                });
                resident_cursor = resident_cursor
                    .checked_add(len)
                    .ok_or_else(|| Error::new("resident: resident arena offset overflow"))?;
                resident_bytes += len as u64;
                if e.scale.is_some() {
                    let scale_len = scale_slot_len(e)?;
                    resident_cursor = align_up(resident_cursor)?;
                    resident.push(TensorSlot {
                        name: format!("{}{}", e.name, SCALE_SUFFIX),
                        off: resident_cursor,
                        len: scale_len,
                    });
                    resident_cursor = resident_cursor
                        .checked_add(scale_len)
                        .ok_or_else(|| Error::new("resident: resident arena offset overflow"))?;
                    resident_bytes += scale_len as u64;
                }
            }

            let mut streamed = Vec::with_capacity(build.experts.len());
            let mut off = 0usize;
            for (expert, projs) in build.experts {
                let mut proj: [TensorSlot; 6] = std::array::from_fn(|_| TensorSlot {
                    name: String::new(),
                    off: 0,
                    len: 0,
                });
                for (pi, entry) in projs.iter().enumerate() {
                    let e = entry.ok_or_else(|| {
                        Error::new(format!(
                            "resident: layer {layer} expert {expert} is missing its {} tensor",
                            EXPERT_PROJ_NAMES[pi]
                        ))
                    })?;
                    let weight_len = entry_len(e)?;
                    off = align_up(off)?;
                    let weight_off = off;
                    off = off
                        .checked_add(weight_len)
                        .ok_or_else(|| Error::new("resident: streamed arena offset overflow"))?;
                    let scale_len = scale_slot_len(e)?;
                    off = align_up(off)?;
                    let scale_off = off;
                    off = off
                        .checked_add(scale_len)
                        .ok_or_else(|| Error::new("resident: streamed arena offset overflow"))?;
                    proj[2 * pi] = TensorSlot {
                        name: e.name.clone(),
                        off: weight_off,
                        len: weight_len,
                    };
                    proj[2 * pi + 1] = TensorSlot {
                        name: format!("{}{}", e.name, SCALE_SUFFIX),
                        off: scale_off,
                        len: scale_len,
                    };
                    streamed_bytes += weight_len as u64 + scale_len as u64;
                }
                streamed.push(ExpertSlot { expert, proj });
            }

            let layer_streamed: u64 = streamed
                .iter()
                .flat_map(|e| e.proj.iter())
                .map(|s| s.len as u64)
                .sum();
            streamed_peak_bytes = streamed_peak_bytes.max(layer_streamed);
            streamed_arena_bytes = streamed_arena_bytes.max(align_up(off)?);

            layers.push(LayerPlan {
                layer,
                resident,
                streamed,
                streamed_bytes: layer_streamed,
            });
        }

        Ok(ResidencyPlan {
            layers,
            resident_bytes,
            streamed_peak_bytes,
            streamed_bytes,
            resident_arena_bytes: align_up(resident_cursor)? as u64,
            streamed_arena_bytes: streamed_arena_bytes as u64,
        })
    }

    /// The ordering contract: experts ascending, each expert's six sub-slots in
    /// the fixed gate/up/down weight-then-scale order.
    ///
    /// Kept separate from [`ResidencyPlan::build`] so the check can be handed a
    /// deliberately shuffled plan and must go red.
    pub fn check_order(&self) -> Result<()> {
        for layer in &self.layers {
            let mut last: Option<u16> = None;
            for expert in &layer.streamed {
                if let Some(prev) = last {
                    if expert.expert <= prev {
                        return Err(Error::new(format!(
                            "resident: layer {} experts are not strictly ascending \
                             (expert {} follows {prev})",
                            layer.layer, expert.expert
                        )));
                    }
                }
                last = Some(expert.expert);
                for (i, slot) in expert.proj.iter().enumerate() {
                    let want = EXPERT_SUBSLOT_SUFFIXES[i];
                    if !slot.name.ends_with(want) {
                        return Err(Error::new(format!(
                            "resident: layer {} expert {} sub-slot {i} is '{}', \
                             expected a '{want}' tensor",
                            layer.layer, expert.expert, slot.name
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// The streamed-peak contract: every layer's `streamed_bytes` agrees with its
    /// slots and fits the announced peak window.
    ///
    /// The peak is the max over layers, so a plan whose field was mutated past it
    /// (or desynchronised from the slots) goes red by name.
    pub fn check_streamed_peak(&self) -> Result<()> {
        for layer in &self.layers {
            let actual: u64 = layer.streamed_slots().map(|s| s.len as u64).sum();
            if layer.streamed_bytes != actual {
                return Err(Error::new(format!(
                    "resident: layer {} streamed_bytes={} disagrees with its {} streamed slots ({actual})",
                    layer.layer,
                    layer.streamed_bytes,
                    layer.streamed_slots().count()
                )));
            }
            if layer.streamed_bytes > self.streamed_peak_bytes {
                return Err(Error::new(format!(
                    "resident: layer {} streamed_bytes={} exceeds streamed_peak_bytes={}",
                    layer.layer, layer.streamed_bytes, self.streamed_peak_bytes
                )));
            }
        }
        Ok(())
    }

    /// Reconcile this plan against the loader counters it was built from.
    ///
    /// The relations are fixture-agnostic (gate G-P5A1-12a): a scale missing from
    /// the plan, an expert with a short sub-slot set, or a tensor counted twice
    /// all make exactly one of them fail by name.
    pub fn reconcile(&self, plan: &LoadPlan) -> Result<()> {
        let c: &PlanCounters = &plan.counters;
        let resident_slots: usize = self.layers.iter().map(|l| l.resident.len()).sum();
        let streamed_slots: usize = self
            .layers
            .iter()
            .map(|l| l.streamed_slots().filter(|s| s.len > 0).count())
            .sum();

        relation(
            "counters.fp8_weights == counters.scales",
            "counters.fp8_weights",
            c.fp8_weights as u64,
            "counters.scales",
            c.scales as u64,
        )?;
        if !c.experts.is_multiple_of(3) {
            return Err(Error::new(format!(
                "resident: reconcile failed: counters.experts={} is not a multiple of 3 \
                 (one weight per expert projection)",
                c.experts
            )));
        }
        relation(
            "streamed sub-slots == counters.experts * 2",
            "streamed sub-slots",
            streamed_slots as u64,
            "counters.experts * 2",
            (c.experts as u64) * 2,
        )?;
        relation(
            "resident + streamed slots == fp8_weights + scales + unquantized_weights",
            "resident + streamed slots",
            (resident_slots + streamed_slots) as u64,
            "fp8_weights + scales + unquantized_weights",
            (c.fp8_weights + c.scales + c.unquantized_weights) as u64,
        )?;
        relation(
            "resident_bytes + streamed_bytes == bytes_fp8 + bytes_scales + bytes_high_precision",
            "resident_bytes + streamed_bytes",
            self.resident_bytes.saturating_add(self.streamed_bytes),
            "bytes_fp8 + bytes_scales + bytes_high_precision",
            c.bytes_fp8
                .saturating_add(c.bytes_scales)
                .saturating_add(c.bytes_high_precision),
        )?;
        relation(
            "counters.unknown == 0",
            "counters.unknown",
            c.unknown as u64,
            "zero",
            0,
        )?;
        relation(
            "counters.pending_entries == 0",
            "counters.pending_entries",
            c.pending_entries as u64,
            "zero",
            0,
        )?;
        Ok(())
    }

    /// Reconcile the plan with the loader's [`MemoryBudget`] (gate G-P5A1-2).
    ///
    /// The third relation is the double-counting trap: a tensor that appears in
    /// both the resident and the streamed side makes the two sums exceed the
    /// model total even when each side looks plausible alone.
    pub fn reconcile_with_budget(&self, budget: &MemoryBudget) -> Result<()> {
        relation(
            "plan.resident_bytes == budget.resident_bytes",
            "plan.resident_bytes",
            self.resident_bytes,
            "budget.resident_bytes",
            budget.resident_bytes,
        )?;
        relation(
            "plan.streamed_peak_bytes == budget.expert_bytes_per_layer",
            "plan.streamed_peak_bytes",
            self.streamed_peak_bytes,
            "budget.expert_bytes_per_layer",
            budget.expert_bytes_per_layer,
        )?;
        relation(
            "resident_bytes + streamed_bytes == budget.model_bytes_total",
            "plan.resident_bytes + plan.streamed_bytes",
            self.resident_bytes.saturating_add(self.streamed_bytes),
            "budget.model_bytes_total",
            budget.model_bytes_total,
        )?;
        Ok(())
    }
}

/// Named equality check: report the relation and both numbers.
fn relation(
    relation: &str,
    left_label: &str,
    left: u64,
    right_label: &str,
    right: u64,
) -> Result<()> {
    if left != right {
        return Err(Error::new(format!(
            "resident: reconcile failed: {relation}: {left_label}={left} != {right_label}={right}"
        )));
    }
    Ok(())
}

/// Validate a slot set against an arena: every offset 4096-aligned, every slot
/// inside the arena, and no two slots overlapping.
pub fn validate_arena_slots(arena_bytes: usize, slots: &[&TensorSlot]) -> Result<()> {
    for slot in slots {
        if !slot.off.is_multiple_of(SLOT_ALIGN) {
            return Err(Error::new(format!(
                "resident: slot {} offset {} is not {SLOT_ALIGN}-byte aligned",
                slot.name, slot.off
            )));
        }
        if slot.len == 0 {
            return Err(Error::new(format!(
                "resident: slot {} has zero length",
                slot.name
            )));
        }
        let end = slot.off.checked_add(slot.len).ok_or_else(|| {
            Error::new(format!(
                "resident: slot {} offset + length overflows",
                slot.name
            ))
        })?;
        if end > arena_bytes {
            return Err(Error::new(format!(
                "resident: slot {} out of arena (end {end} > arena {arena_bytes})",
                slot.name
            )));
        }
    }

    let mut order: Vec<&TensorSlot> = slots.to_vec();
    order.sort_by_key(|s| (s.off, s.len));
    for pair in order.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if a.off + a.len > b.off {
            return Err(Error::new(format!(
                "resident: slot {} overlaps {} ({}..{} vs {}..{})",
                a.name,
                b.name,
                a.off,
                a.off + a.len,
                b.off,
                b.off + b.len
            )));
        }
    }
    Ok(())
}

/// Validate one layer against the loader plan: every slot 4096-aligned, no empty
/// slot, and every scale slot exactly on the 128-block grid of its weight.
///
/// Arena bounds are checked separately by [`validate_arena_slots`], because the
/// resident and streamed slots live in two different arenas.
pub fn check_layer_grid(layer: &LayerPlan, plan: &LoadPlan) -> Result<()> {
    let entries: BTreeMap<&str, &PlanEntry> =
        plan.entries.iter().map(|e| (e.name.as_str(), e)).collect();
    for slot in &layer.resident {
        check_slot_grid(slot, &entries)?;
    }
    for slot in layer.streamed_slots() {
        check_slot_grid(slot, &entries)?;
    }
    Ok(())
}

fn check_slot_grid(slot: &TensorSlot, entries: &BTreeMap<&str, &PlanEntry>) -> Result<()> {
    if !slot.off.is_multiple_of(SLOT_ALIGN) {
        return Err(Error::new(format!(
            "resident: slot {} offset {} is not {SLOT_ALIGN}-byte aligned",
            slot.name, slot.off
        )));
    }
    if slot.len == 0 {
        return Err(Error::new(format!(
            "resident: slot {} has zero length",
            slot.name
        )));
    }
    if let Some(base) = crate::weights::scale_base_name(&slot.name) {
        let entry = entries.get(base).ok_or_else(|| {
            Error::new(format!(
                "resident: scale slot {} has no weight entry in the plan",
                slot.name
            ))
        })?;
        let want = scale_slot_len(entry)?;
        if slot.len != want {
            return Err(Error::new(format!(
                "resident: scale slot {} length {} is off the 128-block grid of {base} ({want})",
                slot.name, slot.len
            )));
        }
    }
    Ok(())
}

/// A layer-scoped device weight arena: one buffer plus the offset table of the
/// slots the current layer occupies.
///
/// Views are non-owning [`DeviceBuf`]s over the arena (`from_dev_ptr`), so the
/// existing device operators can read a sub-range without a copy and without a
/// second owner.
pub struct WeightArena {
    buf: DeviceBuf,
    slots: Vec<TensorSlot>,
}

impl WeightArena {
    /// Allocate a device arena of `bytes`.
    ///
    /// In the declarations-only build there is no device to allocate on, so this
    /// returns a named error rather than a buffer that cannot be used.
    pub fn alloc(bytes: usize) -> Result<Self> {
        let buf = DeviceBuf::alloc(bytes)
            .map_err(|e| Error::new(format!("resident: arena alloc of {bytes} B failed: {e}")))?;
        Ok(WeightArena {
            buf,
            slots: Vec::new(),
        })
    }

    /// Adopt an existing buffer: a reused layer arena, or a non-owning view a
    /// caller (or a test) already holds.
    pub fn attach(buf: DeviceBuf) -> Self {
        WeightArena {
            buf,
            slots: Vec::new(),
        }
    }

    /// Byte length of the arena.
    pub fn bytes(&self) -> usize {
        self.buf.bytes()
    }

    /// Allocation owner recorded by the existing buffer, without a CUDA query.
    pub fn device(&self) -> i32 {
        self.buf.device()
    }

    /// The registered slots, in arena order.
    pub fn slots(&self) -> &[TensorSlot] {
        &self.slots
    }

    /// Validate and record the slot set this arena holds. Refuses overlapping,
    /// out-of-range or unaligned slots by name.
    pub fn register(&mut self, slots: impl IntoIterator<Item = TensorSlot>) -> Result<()> {
        let slots: Vec<TensorSlot> = slots.into_iter().collect();
        {
            let refs: Vec<&TensorSlot> = slots.iter().collect();
            validate_arena_slots(self.buf.bytes(), &refs)?;
        }
        self.slots = slots;
        Ok(())
    }

    /// A non-owning device view of one slot.
    pub fn view(&self, slot: &TensorSlot) -> DeviceBuf {
        DeviceBuf::from_dev_ptr(self.buf.ptr_at(slot.off).cast_mut(), slot.len)
    }

    /// True when `slot` is one of this arena's registered slots.
    pub fn check_slot(&self, slot: &TensorSlot) -> Result<()> {
        if self.slots.iter().any(|s| s == slot) {
            Ok(())
        } else {
            Err(Error::new(format!(
                "resident: slot {} is not registered in this arena",
                slot.name
            )))
        }
    }

    /// Read one registered slot back as bytes.
    ///
    /// This is the host twin's byte entrance into the one weight source: a host
    /// oracle that must see exactly the arena bytes the device leg sees reads them
    /// here rather than opening a second path to the checkpoint. A pinned arena is
    /// read through its host mapping (no copy, no CUDA); a VRAM arena goes through
    /// the ordinary copy-back. The slot must be registered, so a private buffer
    /// cannot be read as if it were a plan slot.
    pub fn read_slot_bytes(&self, slot: &TensorSlot) -> Result<Vec<u8>> {
        self.check_slot(slot)?;
        if slot.off + slot.len > self.buf.bytes() {
            return Err(Error::new(format!(
                "resident: slot {} is {} B at offset {}, outside the {}-byte arena",
                slot.name,
                slot.len,
                slot.off,
                self.buf.bytes()
            )));
        }
        if let Some(all) = self.buf.host_bytes() {
            return Ok(all[slot.off..slot.off + slot.len].to_vec());
        }
        let mut out = vec![0u8; slot.len];
        self.buf
            .read(slot.off, &mut out)
            .map_err(|e| Error::new(format!("resident: read {} failed: {e}", slot.name)))?;
        Ok(out)
    }

    /// Upload host bytes into one registered slot.
    ///
    /// The source length must match the slot: a short or long read is a named
    /// error, never a silent truncation.
    pub fn upload(&mut self, slot: &TensorSlot, host: &[u8]) -> Result<()> {
        if host.len() != slot.len {
            return Err(Error::new(format!(
                "resident: upload {} failed: host source is {} B, slot is {} B",
                slot.name,
                host.len(),
                slot.len
            )));
        }
        self.check_slot(slot)?;
        self.buf
            .write(slot.off, host)
            .map_err(|e| Error::new(format!("resident: upload {} failed: {e}", slot.name)))
    }
}

/// The residency byte ledger. Observation only: it never
/// decides anything, it produces the named line and the conservation check.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResidencyLedger {
    pub layers: usize,
    pub resident_bytes: u64,
    pub layer_bytes_uploaded: u64,
    pub peak_resident_bytes: u64,
    pub released_bytes: u64,
    pub host_read_bytes: u64,
    pub h2d_calls: u64,
    pub h2d_bytes: u64,
    pub prefetch_hits: u64,
}

impl ResidencyLedger {
    /// Account one H2D upload of `bytes` for `layer`.
    pub fn record_upload(&mut self, layer: u16, bytes: u64) {
        self.layers = self.layers.max(layer as usize + 1);
        self.layer_bytes_uploaded = self.layer_bytes_uploaded.saturating_add(bytes);
        self.h2d_calls += 1;
        self.h2d_bytes = self.h2d_bytes.saturating_add(bytes);
        let resident = self.resident_bytes.saturating_add(bytes);
        self.peak_resident_bytes = self.peak_resident_bytes.max(resident);
    }

    /// Account the release of one streamed layer arena.
    pub fn record_release(&mut self, bytes: u64) {
        self.released_bytes = self.released_bytes.saturating_add(bytes);
    }

    /// The exact named line the lane log parses.
    pub fn named_line(&self) -> String {
        format!(
            "hy4-resident detail layers={} resident_bytes={} peak_resident_bytes={} \
             uploaded_bytes={} released_bytes={} host_read_bytes={} h2d_calls={} prefetch_hits={}",
            self.layers,
            self.resident_bytes,
            self.peak_resident_bytes,
            self.layer_bytes_uploaded,
            self.released_bytes,
            self.host_read_bytes,
            self.h2d_calls,
            self.prefetch_hits
        )
    }

    /// The conservation identity:
    /// `uploaded + resident_initial == released + resident_final + peak_arena`.
    ///
    /// A byte that was uploaded but neither stays resident nor is released makes
    /// the ledger unbalanced, which is a named error naming every term.
    pub fn check_conservation(
        &self,
        resident_initial: u64,
        resident_final: u64,
        peak_arena_bytes: u64,
    ) -> Result<()> {
        let left = self.layer_bytes_uploaded.saturating_add(resident_initial);
        let right = self
            .released_bytes
            .saturating_add(resident_final)
            .saturating_add(peak_arena_bytes);
        if left != right {
            return Err(Error::new(format!(
                "resident: ledger does not conserve bytes: uploaded({}) + resident_initial({}) \
                 = {left} != released({}) + resident_final({}) + peak_arena({}) = {right}",
                self.layer_bytes_uploaded,
                resident_initial,
                self.released_bytes,
                resident_final,
                peak_arena_bytes
            )));
        }
        Ok(())
    }
}

/// The zero-streaming declaration.
///
/// A disabled policy can only exist with a non-empty reason, so "stream nothing"
/// can never be a silent no-op - the failure mode vLLM's `create_offloader`
/// demonstrates by returning a `NoopOffloader`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamingPolicy {
    /// Stream the routed experts layer by layer.
    Streamed,
    /// Dispatch with zero streaming, with the mandatory declaration of why.
    ExplicitlyDisabled { reason: String },
}

impl StreamingPolicy {
    /// The declared default: stream the routed experts.
    pub fn streamed() -> Self {
        StreamingPolicy::Streamed
    }

    /// Declare zero streaming. A non-empty reason is mandatory.
    pub fn disabled(reason: impl Into<String>) -> Result<Self> {
        let reason = reason.into();
        if reason.trim().is_empty() {
            return Err(Error::new(
                "resident: zero streaming must declare a non-empty reason (a silent no-op is \
                 forbidden)",
            ));
        }
        Ok(StreamingPolicy::ExplicitlyDisabled { reason })
    }

    /// Resolve the zero-streaming axis from a switch plus an optional
    /// declaration. The switch alone can never produce a disabled policy.
    pub fn from_switch(streaming: bool, declaration: Option<String>) -> Result<Self> {
        if streaming {
            return Ok(StreamingPolicy::Streamed);
        }
        match declaration {
            Some(reason) => StreamingPolicy::disabled(reason),
            None => Err(Error::new(
                "resident: zero streaming was requested without an explicit reason \
                 (a silent no-op is forbidden)",
            )),
        }
    }

    /// Whether experts are streamed.
    pub fn is_streamed(&self) -> bool {
        matches!(self, StreamingPolicy::Streamed)
    }

    /// The declared reason, when streaming is disabled.
    pub fn reason(&self) -> Option<&str> {
        match self {
            StreamingPolicy::Streamed => None,
            StreamingPolicy::ExplicitlyDisabled { reason } => Some(reason),
        }
    }

    /// The named line that makes the choice explicit in a lane log.
    pub fn named_line(&self) -> String {
        match self {
            StreamingPolicy::Streamed => "hy4-resident streaming=streamed".to_string(),
            StreamingPolicy::ExplicitlyDisabled { reason } => {
                format!("hy4-resident streaming=disabled reason={reason}")
            }
        }
    }
}

/// The measured real-checkpoint inventory by role label.
///
/// The single in-code copy of the table: the sandbox leg judges the structural
/// relations in [`ResidencyPlan::reconcile`], the real-weight leg compares
/// `counters.by_label` against this, and [`expected_by_label_selfcheck`] keeps it
/// consistent with `weights::registry::EXPECTED_*`.
///
/// The BF16 linears split between the `fp8.*` and the `bf16.*` labels by the revert table
/// (`weights::BF16_REVERT`): 393 dense/attention projections (239 of them the checkpoint's BF16),
/// 42 indexer projections and 231 shared-expert projections in all. A label the table leaves at 0
/// (as shipped: `bf16.linear`, `bf16.indexer` and `fp8.shared_expert`) is listed with 0 and absent
/// from a plan's counters. This is the shipped table's ([`RevertSet::Shipped`]); either set's is
/// [`expected_by_label_in`].
pub const EXPECTED_BY_LABEL: &[(&str, usize)] = &expected_by_label_in(RevertSet::Shipped);

/// [`EXPECTED_BY_LABEL`] under the revert table of `set` (`weights::RevertSet::counts`).
pub const fn expected_by_label_in(set: RevertSet) -> [(&'static str, usize); 17] {
    let c = set.counts();
    [
        ("bf16.embed", 1),
        ("bf16.indexer", c.indexer),
        ("bf16.indexer.weights_proj", 21),
        ("bf16.kv_b", 78),
        ("bf16.linear", c.linear),
        ("bf16.lm_head", 1),
        ("bf16.norm", 355),
        ("bf16.router", 77),
        ("bf16.shared_expert", c.shared),
        ("f32.hc", 468),
        ("f32.hc_head", 3),
        ("f32.router_bias", 77),
        ("f32.sink", 78),
        ("fp8.expert", 59_136),
        ("fp8.indexer", 42 - c.indexer),
        ("fp8.linear", 393 - c.linear),
        ("fp8.shared_expert", 231 - c.shared),
    ]
}

/// Cross-check a by-label table against `weights::registry::EXPECTED_*` (the shipped table's
/// counts; [`check_label_table_in`] for either set).
///
/// A real assertion, not a comment: the four closure equations of the inventory
/// are computed from `table` and compared with the registry constants.
pub fn check_label_table(table: &[(&str, usize)]) -> Result<()> {
    check_label_table_in(RevertSet::Shipped, table)
}

/// [`check_label_table`] against the counts of the revert table of `set`.
pub fn check_label_table_in(set: RevertSet, table: &[(&str, usize)]) -> Result<()> {
    let counts = set.counts();
    let total: usize = table.iter().map(|(_, n)| *n).sum();
    let fp8: usize = table
        .iter()
        .filter(|(label, _)| label.starts_with("fp8."))
        .map(|(_, n)| *n)
        .sum();
    let high_precision: usize = table
        .iter()
        .filter(|(label, _)| !label.starts_with("fp8."))
        .map(|(_, n)| *n)
        .sum();
    relation(
        "sum(EXPECTED_BY_LABEL) == EXPECTED_WEIGHTS",
        "sum(EXPECTED_BY_LABEL)",
        total as u64,
        "EXPECTED_WEIGHTS",
        EXPECTED_WEIGHTS as u64,
    )?;
    relation(
        "sum(fp8.*) == EXPECTED_QUANTIZED_WEIGHTS",
        "sum(fp8.*)",
        fp8 as u64,
        "EXPECTED_QUANTIZED_WEIGHTS",
        counts.quantized() as u64,
    )?;
    relation(
        "sum(non-fp8) == EXPECTED_UNQUANTIZED_WEIGHTS",
        "sum(non-fp8)",
        high_precision as u64,
        "EXPECTED_UNQUANTIZED_WEIGHTS",
        counts.unquantized() as u64,
    )?;
    relation(
        "EXPECTED_WEIGHTS + EXPECTED_CHECKPOINT_SCALES == EXPECTED_TOTAL_TENSORS",
        "EXPECTED_WEIGHTS + EXPECTED_CHECKPOINT_SCALES",
        (EXPECTED_WEIGHTS + EXPECTED_CHECKPOINT_SCALES) as u64,
        "EXPECTED_TOTAL_TENSORS",
        EXPECTED_TOTAL_TENSORS as u64,
    )?;
    relation(
        "EXPECTED_TOTAL_TENSORS + EXPECTED_SKIPPED_ENTRIES == EXPECTED_INDEX_ENTRIES",
        "EXPECTED_TOTAL_TENSORS + EXPECTED_SKIPPED_ENTRIES",
        (EXPECTED_TOTAL_TENSORS + EXPECTED_SKIPPED_ENTRIES) as u64,
        "EXPECTED_INDEX_ENTRIES",
        EXPECTED_INDEX_ENTRIES as u64,
    )?;
    Ok(())
}

/// The self-check of [`EXPECTED_BY_LABEL`] against the registry constants.
pub fn expected_by_label_selfcheck() -> Result<()> {
    check_label_table(EXPECTED_BY_LABEL)
}

/// Compare real loader counters against [`EXPECTED_BY_LABEL`] label by label, under the process's
/// revert table (`weights::active_revert_set`, the table the loader classified with:
/// [`expected_by_label_in`]).
///
/// Used by the real-weight leg of gate G-P5A1-12; the fixture leg judges the
/// structural relations instead.
pub fn check_by_label(counters: &PlanCounters) -> Result<()> {
    let expected = expected_by_label_in(crate::weights::active_revert_set());
    for (label, want) in &expected {
        match counters.by_label.get(*label) {
            Some(got) if got == want => {}
            // A label the revert table leaves at 0 has no plan entry.
            None if *want == 0 => {}
            Some(got) => {
                return Err(Error::new(format!(
                    "resident: by_label[{label}] = {got}, expected {want}"
                )))
            }
            None => {
                return Err(Error::new(format!(
                    "resident: by_label is missing '{label}' (expected {want})"
                )))
            }
        }
    }
    let listed = expected.iter().filter(|(_, want)| *want > 0).count();
    let present = counters.by_label.values().filter(|&&n| n > 0).count();
    if present != listed {
        let extra: Vec<&str> = counters
            .by_label
            .keys()
            .copied()
            .filter(|key| !expected.iter().any(|(label, _)| label == key))
            .collect();
        return Err(Error::new(format!(
            "resident: by_label has {} labels, expected {} (extra: {extra:?})",
            present,
            listed
        )));
    }
    Ok(())
}

#[cfg(test)]
mod revert_set_label_tests {
    use super::{check_label_table, check_label_table_in, expected_by_label_in, EXPECTED_BY_LABEL};
    use crate::weights::RevertSet;

    /// Each set's by-label table closes against its own counts (and only against them): the shipped
    /// one is [`EXPECTED_BY_LABEL`]; with `bf16_attention_inputs`, 239 `bf16.linear`, 2
    /// `bf16.indexer` and 231 `bf16.shared_expert`, 154 `fp8.linear` (the checkpoint's FP8 o_proj and
    /// linear_gate) and 40 `fp8.indexer` remain.
    #[test]
    fn each_sets_label_table_closes_against_its_counts() {
        assert_eq!(EXPECTED_BY_LABEL, &expected_by_label_in(RevertSet::Shipped)[..]);
        check_label_table(EXPECTED_BY_LABEL).unwrap();
        let on = expected_by_label_in(RevertSet::AttentionInputs);
        check_label_table_in(RevertSet::AttentionInputs, &on).unwrap();
        assert!(check_label_table(&on).is_err() && check_label_table_in(RevertSet::AttentionInputs, EXPECTED_BY_LABEL).is_err());
        let get = |label: &str| on.iter().find(|(l, _)| *l == label).unwrap().1;
        assert_eq!(
            (get("bf16.linear"), get("bf16.indexer"), get("bf16.shared_expert")),
            (239, 2, 231)
        );
        assert_eq!((get("fp8.linear"), get("fp8.indexer"), get("fp8.shared_expert")), (154, 40, 0));
    }
}
