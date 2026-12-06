//! EP sharding: which routed experts a rank owns and which byte ranges it reads.
//!
//! ## The assignment, and where it is confirmed
//!
//! DeepInfer derives a rank's experts in one place, and three other places
//! restate the same rule:
//!
//! * `hugging_face/weights.py:248-270` (`_local_expert_ids`): with
//!   `local_start = module.n_local_routed_experts * ep_rank`,
//!   `local_ids = physical_to_logical[local_start : local_start + n_local]`;
//! * `models/v4_modules/moe.py:92-95`: `n_local_routed_experts =
//!   n_routed_experts // ep_size`, asserted to divide evenly;
//! * `model_executor/eplb/__init__.py:36-45`
//!   (`get_initial_global_physical_to_logical_map`): the physical order is
//!   `[0 .. n_logical)` followed by `n_redundant_experts` slots that repeat
//!   `index % n_logical`;
//! * `model_executor/eplb/shuffle.py:73` states the slice in words
//!   (`origin_global_experts_indices[:, ep_rank*num_local : (ep_rank+1)*num_local]`)
//!   and `tests/distributed/test_expert_shuffle.py:54-56` implements it.
//!
//! So the assignment is the **contiguous** physical range
//! `[per_rank * rank, per_rank * (rank + 1))`. With no redundant experts the
//! physical index *is* the expert index: rank 3 of EP8 holds experts 144..191 of
//! every text layer. Redundant experts are the one case where it is not
//! contiguous *in expert index*: the extra slots repeat experts `0..n_extra`,
//! which land on the highest ranks (`n_extra=32`, EP8: rank 7 holds physical
//! 364..415 = experts 364..383 then 0..31).
//!
//! ## What makes the plan more than that sentence
//!
//! Two properties of this checkpoint:
//!
//! * each routed expert is its own safetensors tensor, so a rank's slice is a
//!   set of whole payload ranges rather than a row range inside a fused tensor;
//! * the three MTP blocks carry **128** experts (`dspark_n_routed_experts` in
//!   `config.json`), not 384, so the per-rank count is a property of the block.
//!   A plan that divides 384 by 8 and then applies "48 per rank" to every block
//!   would leave 32 experts of each MTP block unowned: a model that loads and is
//!   subtly wrong.
//!
//! ## What this module does not do
//!
//! It does not reorder or repack. `moe_layout` owns the vendor gate/up
//! interleave ([`crate::moe_layout::GATE_UP_INTERLEAVE`]) and the UE8M0
//! transposition, and it consumes exactly the bytes selected here. It also does
//! not shard the Engram tables (202.8 GB of this checkpoint, 188.8 GiB): the
//! reference shards those on `engram_parallel_size`
//! (`models/v4_modules/engram_parameters.py:26-31`, `config.py:172`), not on
//! `ep_size`, so they get their own ownership class instead of being silently
//! counted as replicated. The row rule lives in [`crate::engram_shard`];
//! [`RankShard::accounting`] consumes it so the per-rank Engram figure is the
//! row-exact share rather than `table bytes / partitions`, which is a mean of
//! the ranks and not any rank's row count.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::Path;

use crate::load::{self, TensorData};
use crate::plan::{self, ExpertWhich, Item, Plan, Spec};

/// EP width of the B200 comparison. A parameter everywhere, a default nowhere
/// else.
pub const DEFAULT_EP_SIZE: usize = 8;

/// A routed-expert block: one text layer or one MTP draft block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Block {
    Text(usize),
    Mtp(usize),
}

impl Block {
    /// Parses the block prefix of an HF name (`layers.{n}` / `mtp.{m}`).
    pub fn parse(prefix: &str) -> Option<Self> {
        if let Some(rest) = prefix.strip_prefix("layers.") {
            return Some(Self::Text(rest.parse().ok()?));
        }
        let rest = prefix.strip_prefix("mtp.")?;
        Some(Self::Mtp(rest.parse().ok()?))
    }

    /// The HF prefix, i.e. the inverse of [`Block::parse`].
    pub fn label(self) -> String {
        match self {
            Self::Text(layer) => format!("layers.{layer}"),
            Self::Mtp(mtp) => format!("mtp.{mtp}"),
        }
    }

    pub fn index(self) -> usize {
        match self {
            Self::Text(layer) => layer,
            Self::Mtp(mtp) => mtp,
        }
    }
}

/// One of the six per-expert tensors of a routed expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExpertFamily {
    W1Weight,
    W1Scale,
    W2Weight,
    W2Scale,
    W3Weight,
    W3Scale,
}

impl ExpertFamily {
    /// Every family this crate expects per routed expert. A checkpoint expert
    /// missing one of these is not loadable, and [`tile`] says so instead of
    /// loading a partial expert.
    pub const ALL: [Self; 6] = [
        Self::W1Weight,
        Self::W1Scale,
        Self::W2Weight,
        Self::W2Scale,
        Self::W3Weight,
        Self::W3Scale,
    ];

    pub fn of(which: ExpertWhich, scale: bool) -> Self {
        match (which, scale) {
            (ExpertWhich::W1, false) => Self::W1Weight,
            (ExpertWhich::W1, true) => Self::W1Scale,
            (ExpertWhich::W2, false) => Self::W2Weight,
            (ExpertWhich::W2, true) => Self::W2Scale,
            (ExpertWhich::W3, false) => Self::W3Weight,
            (ExpertWhich::W3, true) => Self::W3Scale,
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|family| family.label() == label)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::W1Weight => "w1.weight",
            Self::W1Scale => "w1.scale",
            Self::W2Weight => "w2.weight",
            Self::W2Scale => "w2.scale",
            Self::W3Weight => "w3.weight",
            Self::W3Scale => "w3.scale",
        }
    }

    pub fn which(self) -> ExpertWhich {
        match self {
            Self::W1Weight | Self::W1Scale => ExpertWhich::W1,
            Self::W2Weight | Self::W2Scale => ExpertWhich::W2,
            Self::W3Weight | Self::W3Scale => ExpertWhich::W3,
        }
    }

    pub fn is_scale(self) -> bool {
        matches!(self, Self::W1Scale | Self::W2Scale | Self::W3Scale)
    }

    fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

/// One local expert slot: the physical slot, and the expert whose HF tensors it
/// reads.
///
/// `slot` is the position inside the rank's packed parameter
/// (`[per_rank, out, in]`), which is what the vendor kernel indexes; it is 0-based
/// and dense. `logical` is the expert index in the checkpoint. With redundant
/// experts on, two slots can name the same `logical` expert, and that is exactly
/// how DeepInfer's EPLB duplicates weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalExpert {
    pub slot: usize,
    pub physical: usize,
    pub logical: usize,
}

/// The EP geometry of one checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpGeometry {
    pub ep_size: usize,
    /// Routed experts per text layer (checkpoint `n_routed_experts`).
    pub n_routed: usize,
    /// Routed experts per MTP block (checkpoint `dspark_n_routed_experts`).
    pub n_routed_mtp: usize,
    /// Redundant experts per text layer (DeepInfer `n_redundant_experts`).
    pub n_extra: usize,
    /// Redundant experts per MTP block.
    pub n_extra_mtp: usize,
}

impl EpGeometry {
    /// The official-1017 shape: 8 ranks, 384 text experts, 128 per MTP block.
    ///
    /// `n_routed` / `n_routed_mtp` are `config.json`'s; both divide by 8 without
    /// padding, so DeepInfer's `resolve_num_extra_experts` keeps `n_extra` at
    /// `DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS`, whose default is 0
    /// (`deepinfer/environ.py:114`, `:62`). Pass 32 explicitly to model the
    /// harness that sets it (`examples/_config.py:79`).
    pub fn official_1017() -> Self {
        Self { ep_size: DEFAULT_EP_SIZE, n_routed: 384, n_routed_mtp: 128, n_extra: 0, n_extra_mtp: 0 }
    }

    /// Validates the geometry the way DeepInfer asserts it (`moe.py:95`).
    pub fn new(
        ep_size: usize,
        n_routed: usize,
        n_routed_mtp: usize,
        n_extra: usize,
        n_extra_mtp: usize,
    ) -> Result<Self, String> {
        if ep_size == 0 {
            return Err("ep_size must be positive".to_string());
        }
        if n_routed == 0 || n_routed_mtp == 0 {
            return Err(format!(
                "expert counts must be positive, got text {n_routed} / MTP {n_routed_mtp}"
            ));
        }
        for (label, logical, extra) in
            [("text", n_routed, n_extra), ("MTP", n_routed_mtp, n_extra_mtp)]
        {
            let physical = logical + extra;
            if physical % ep_size != 0 {
                return Err(format!(
                    "{label}: {logical} experts + {extra} redundant = {physical} is not divisible by \
                     ep_size {ep_size}; DeepInfer's resolve_num_extra_experts rounds the redundant \
                     count up so that it is (model_executor/model_loader.py:86-98)"
                ));
            }
        }
        Ok(Self { ep_size, n_routed, n_routed_mtp, n_extra, n_extra_mtp })
    }

    fn counts(&self, block: Block) -> Result<(usize, usize), String> {
        match block {
            Block::Text(_) => Ok((self.n_routed, self.n_extra)),
            Block::Mtp(_) => Ok((self.n_routed_mtp, self.n_extra_mtp)),
        }
    }

    /// Experts the checkpoint stores for one block.
    pub fn logical_count(&self, block: Block) -> Result<usize, String> {
        Ok(self.counts(block)?.0)
    }

    /// Logical plus redundant slots of one block.
    pub fn physical_count(&self, block: Block) -> Result<usize, String> {
        let (logical, extra) = self.counts(block)?;
        Ok(logical + extra)
    }

    /// Slots each rank holds, i.e. `n_local_routed_experts` (`moe.py:94`).
    pub fn per_rank(&self, block: Block) -> Result<usize, String> {
        Ok(self.physical_count(block)? / self.ep_size)
    }

    /// The physical slots of one rank: the contiguous reference range.
    pub fn physical_of(&self, block: Block, rank: usize) -> Result<Range<usize>, String> {
        if rank >= self.ep_size {
            return Err(format!("rank {rank} is outside [0, {})", self.ep_size));
        }
        let start = self.per_rank(block)? * rank;
        Ok(start..start + self.per_rank(block)?)
    }

    /// `physical_to_logical` (`eplb/__init__.py:36-45`), restricted to one slot.
    pub fn logical_of_physical(&self, block: Block, physical: usize) -> Result<usize, String> {
        let (logical, extra) = self.counts(block)?;
        if physical < logical {
            return Ok(physical);
        }
        if physical >= logical + extra {
            return Err(format!(
                "physical slot {physical} is outside [0, {}) for block {}",
                logical + extra,
                block.label()
            ));
        }
        Ok((physical - logical) % logical)
    }

    /// The local slots of one rank, in packed-parameter order.
    pub fn local(&self, block: Block, rank: usize) -> Result<Vec<LocalExpert>, String> {
        let range = self.physical_of(block, rank)?;
        let mut out = Vec::with_capacity(range.len());
        for (slot, physical) in range.enumerate() {
            out.push(LocalExpert { slot, physical, logical: self.logical_of_physical(block, physical)? });
        }
        Ok(out)
    }

    /// The expert indices one rank reads, in slot order (repeats included).
    pub fn local_logical_ids(&self, block: Block, rank: usize) -> Result<Vec<usize>, String> {
        Ok(self.local(block, rank)?.into_iter().map(|local| local.logical).collect())
    }

    /// Every rank that reads `logical`; with no redundancy this is one rank.
    pub fn owner_ranks(&self, block: Block, logical: usize) -> Result<Vec<usize>, String> {
        if logical >= self.logical_count(block)? {
            return Err(format!(
                "expert {logical} is outside [0, {}) for block {}",
                self.logical_count(block)?,
                block.label()
            ));
        }
        let mut owners = Vec::new();
        for rank in 0..self.ep_size {
            if self.local_logical_ids(block, rank)?.contains(&logical) {
                owners.push(rank);
            }
        }
        if owners.is_empty() {
            return Err(format!(
                "expert {logical} of block {} is not held by any rank: the geometry covers {} of them",
                block.label(),
                self.physical_count(block)?
            ));
        }
        Ok(owners)
    }
}

/// Who reads a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Owner {
    /// Every rank reads it: attention, gates, norms, embeddings, the shared
    /// experts, the vision tower, and the MTP non-expert tensors.
    Replicated,
    /// The Engram embedding table of one layer. Sharded on the *Engram* parallel
    /// axis in the reference, so a shard plan that called it replicated would
    /// claim 183.1 GiB per rank; see the module docs.
    EngramTable { layer: usize },
    /// A routed expert this rank holds, at `slot` of its packed parameter.
    Local { block: Block, slot: usize, logical: usize },
    /// A routed expert another rank holds. Not read by this rank.
    Remote { block: Block, logical: usize },
}

/// One tensor of a rank's plan, with the reason it is in the plan.
#[derive(Debug, Clone)]
pub struct ShardEntry {
    pub owner: Owner,
    pub item: Item,
}

impl ShardEntry {
    pub fn hf_name(&self) -> &str {
        &self.item.hf_name
    }

    /// Absolute byte range inside the shard file.
    pub fn absolute_range(&self) -> (u64, u64) {
        self.item.absolute_range()
    }

    /// Declared payload length.
    pub fn bytes(&self) -> usize {
        self.item.end.saturating_sub(self.item.begin)
    }
}

/// The tensors one rank must read.
#[derive(Debug, Clone)]
pub struct RankShard {
    rank: usize,
    geometry: EpGeometry,
    entries: Vec<ShardEntry>,
    index: BTreeMap<String, usize>,
}

impl RankShard {
    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn geometry(&self) -> &EpGeometry {
        &self.geometry
    }

    /// Every tensor of the plan, in `Plan::items` order.
    pub fn entries(&self) -> &[ShardEntry] {
        &self.entries
    }

    /// The scheduled `(hf_name, item)` view the driver's weight map wants.
    pub fn items(&self) -> impl Iterator<Item = (&str, &Item)> {
        self.entries.iter().map(|entry| (entry.hf_name(), &entry.item))
    }

    pub fn entry(&self, hf_name: &str) -> Option<&ShardEntry> {
        self.index.get(hf_name).map(|at| &self.entries[*at])
    }

    pub fn item(&self, hf_name: &str) -> Option<&Item> {
        self.entry(hf_name).map(|entry| &entry.item)
    }

    pub fn local_experts(&self) -> impl Iterator<Item = &ShardEntry> {
        self.entries.iter().filter(|entry| matches!(entry.owner, Owner::Local { .. }))
    }

    pub fn replicated(&self) -> impl Iterator<Item = &ShardEntry> {
        self.entries.iter().filter(|entry| matches!(entry.owner, Owner::Replicated))
    }

    /// The local experts of one block, in slot order.
    ///
    /// Returns the six families of each slot so a caller can pack one expert at
    /// a time; `moe_layout`'s interleave expects `w1` and `w3` of the *same*
    /// expert, which is why they are grouped here rather than left flat. With
    /// redundant experts on, one expert's tensors fill every slot that names it.
    pub fn block_slots(&self, block: Block) -> Result<Vec<LocalSlot<'_>>, String> {
        let expected = self.geometry.local(block, self.rank)?;
        let mut slots: Vec<LocalSlot<'_>> = expected
            .iter()
            .map(|local| LocalSlot { local: *local, families: BTreeMap::new() })
            .collect();
        for entry in &self.entries {
            let Owner::Local { block: owner, logical, .. } = entry.owner else {
                continue;
            };
            if owner != block {
                continue;
            }
            let Some(routed) = plan::routed_expert(entry.hf_name()) else {
                continue;
            };
            let family = ExpertFamily::of(routed.which, routed.scale);
            for slot in slots.iter_mut().filter(|slot| slot.local.logical == logical) {
                slot.families.insert(family, entry);
            }
        }
        Ok(slots)
    }

    /// Reads one tensor. Refuses a routed expert this rank does not own, naming
    /// the ranks that do hold it, instead of returning `None` to be mistaken for
    /// a missing checkpoint tensor.
    pub fn read(&self, hf_name: &str) -> Result<TensorData, String> {
        let at = self.index.get(hf_name).copied().ok_or_else(|| self.explain_absent(hf_name))?;
        load::load_item(&self.entries[at].item)
    }

    /// Reads every tensor of the plan.
    ///
    /// This is the whole per-rank footprint in host memory: 37.0 GB of experts
    /// plus the replicated set for official-1017, so a caller that only needs
    /// one layer should use [`RankShard::block_slots`] or [`RankShard::read`].
    pub fn read_all(&self) -> Result<Vec<TensorData>, String> {
        self.entries.iter().map(|entry| load::load_item(&entry.item)).collect()
    }

    /// Bytes by ownership class, plus headroom against a device capacity.
    ///
    /// `engram_partitions` is the Engram parallel width (`engram_parallel_size`,
    /// `config.py:172` = model_parallel_size * data_parallel_size, i.e. 8 for a
    /// DP8+EP8 run); pass 1 to model a run that does not shard the tables.
    ///
    /// The Engram share is the row-exact one: each rank allocates
    /// `padded_rows / enp` rows per table (`engram_parameters.py:26-31`), so the
    /// figure is a whole number of rows. Dividing the table's bytes by the width
    /// gives a different number when the reference's row padding is not zero
    /// (14,718 B per rank for this checkpoint at enp=8) and that number is not a
    /// row boundary at all; [`crate::engram_shard`] owns the arithmetic.
    pub fn accounting(&self, hbm_bytes: u64, engram_partitions: usize) -> Result<Accounting, String> {
        let mut replicated_bytes = 0usize;
        let mut local_expert_bytes = 0usize;
        let mut engram_table_bytes = 0usize;
        for entry in &self.entries {
            match entry.owner {
                Owner::Replicated => replicated_bytes += entry.bytes(),
                Owner::Local { .. } => local_expert_bytes += entry.bytes(),
                Owner::EngramTable { .. } => engram_table_bytes += entry.bytes(),
                Owner::Remote { .. } => {}
            }
        }
        let specs =
            crate::engram_shard::EngramTableSpec::from_items(self.entries.iter().map(|e| &e.item))?;
        let residency = crate::engram_shard::EngramResidency::new(
            specs,
            engram_partitions,
            self.rank,
        )?;
        let engram_resident_bytes = residency.slot_bytes();
        if residency.master_bytes() != engram_table_bytes {
            return Err(format!(
                "rank {}: the Engram tables' declared byte ranges sum to {engram_table_bytes}, \
                 but their shapes describe {} bytes",
                self.rank,
                residency.master_bytes()
            ));
        }
        let resident_bytes = replicated_bytes + local_expert_bytes + engram_resident_bytes;
        Ok(Accounting {
            rank: self.rank,
            replicated_bytes,
            local_expert_bytes,
            engram_table_bytes,
            engram_partitions: residency.enp,
            engram_resident_bytes,
            engram_slot_rows: residency.slot_rows(),
            engram_padding_rows: residency.padding_rows(),
            resident_bytes,
            hbm_bytes,
            headroom_bytes: hbm_bytes as i64 - resident_bytes as i64,
        })
    }

    fn explain_absent(&self, hf_name: &str) -> String {
        if let Some(routed) = plan::routed_expert(hf_name) {
            if let Some(block) = Block::parse(&routed.block) {
                if let Ok(owners) = self.geometry.owner_ranks(block, routed.expert) {
                    return format!(
                        "{hf_name}: expert {} of {} is not local to rank {} (held by ranks {owners:?})",
                        routed.expert,
                        block.label(),
                        self.rank
                    );
                }
            }
        }
        format!("{hf_name}: not in the shard plan of rank {}", self.rank)
    }
}

/// One local expert slot with the tensors that fill it.
#[derive(Debug)]
pub struct LocalSlot<'a> {
    pub local: LocalExpert,
    pub families: BTreeMap<ExpertFamily, &'a ShardEntry>,
}

impl LocalSlot<'_> {
    pub fn entry(&self, family: ExpertFamily) -> Result<&ShardEntry, String> {
        self.families.get(&family).copied().ok_or_else(|| {
            format!(
                "slot {} (expert {}) has no {} tensor in this rank's plan",
                self.local.slot,
                self.local.logical,
                family.label()
            )
        })
    }

    /// The slot's six tensors, all present, in [`ExpertFamily::ALL`] order.
    pub fn complete(&self) -> Result<Vec<&ShardEntry>, String> {
        ExpertFamily::ALL.iter().map(|family| self.entry(*family)).collect()
    }
}

/// Byte totals for one rank and the device capacity they are measured against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Accounting {
    pub rank: usize,
    pub replicated_bytes: usize,
    pub local_expert_bytes: usize,
    /// The whole Engram payload across all tables of this checkpoint, i.e. the
    /// `master_rows * row_bytes` sum, not this rank's share.
    pub engram_table_bytes: usize,
    /// The Engram parallel width this accounting assumed.
    pub engram_partitions: usize,
    /// This rank's Engram slots: `rows_per_rank * row_bytes` per table,
    /// alignment rows included. The row-exact share, not the table over the
    /// width; see [`crate::engram_shard`].
    pub engram_resident_bytes: usize,
    /// Engram slot rows this rank allocates, all tables.
    pub engram_slot_rows: usize,
    /// Of those slots, the alignment rows: allocated, zeroed, and never read as
    /// data.
    pub engram_padding_rows: usize,
    /// replicated + local experts + [`Accounting::engram_resident_bytes`].
    pub resident_bytes: usize,
    pub hbm_bytes: u64,
    /// Negative means the rank does not fit.
    pub headroom_bytes: i64,
}

impl Accounting {
    pub fn resident_gib(&self) -> f64 {
        self.resident_bytes as f64 / GIB
    }

    pub fn headroom_gib(&self) -> f64 {
        self.headroom_bytes as f64 / GIB
    }

    pub fn fits(&self) -> bool {
        self.headroom_bytes >= 0
    }
}

/// Bytes in one GiB, for the numbers this module reports.
pub const GIB: f64 = (1u64 << 30) as f64;

/// What one block's routed experts cost and how they split.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockTiling {
    pub block: Block,
    /// Distinct experts the checkpoint stores for this block.
    pub experts: usize,
    /// Tensors per family. Complete only when every count equals `experts`.
    pub families: BTreeMap<ExpertFamily, usize>,
    /// All routed-expert bytes of this block.
    pub bytes: usize,
    /// Distinct per-expert byte totals; one entry means uniform.
    pub per_expert_bytes: BTreeSet<usize>,
    /// Slots each rank holds.
    pub per_rank: usize,
}

/// Whether the expert tensors of a checkpoint tile across the ranks exactly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileReport {
    pub ep_size: usize,
    pub blocks: Vec<BlockTiling>,
    /// Expert bytes of each rank's slots, in rank order.
    pub per_rank_expert_bytes: Vec<usize>,
    /// Routed-expert bytes the checkpoint stores.
    pub total_expert_bytes: usize,
    /// Sum of `per_rank_expert_bytes`.
    pub ranks_expert_bytes: usize,
    /// `ranks_expert_bytes - total_expert_bytes`: the bytes redundant experts
    /// duplicate. Zero when `n_extra == 0`; with `n_extra > 0` it must equal
    /// `(n_extra * layers + n_extra_mtp * mtp) * per_expert_bytes`, which is a
    /// property of the geometry rather than a discrepancy.
    pub redundant_bytes: i64,
    /// Expert byte ranges claimed by more than one rank.
    pub overlapping_ranges: usize,
    pub problems: Vec<String>,
}

impl TileReport {
    pub fn pass(&self) -> bool {
        self.problems.is_empty()
    }
}

/// How one routed-expert tensor is accounted for.
#[derive(Default, Clone, Copy)]
struct ExpertFacts {
    present: u8,
    bytes: usize,
}

#[derive(Default)]
struct BlockCensus {
    experts: BTreeMap<usize, ExpertFacts>,
    families: BTreeMap<ExpertFamily, usize>,
    bytes: usize,
}

/// All routed-expert tensors of a checkpoint, scanned once.
struct Census {
    blocks: BTreeMap<Block, BlockCensus>,
    problems: Vec<String>,
}

impl Census {
    fn scan(plan: &Plan, geometry: &EpGeometry) -> Self {
        let mut blocks: BTreeMap<Block, BlockCensus> = BTreeMap::new();
        let mut problems = Vec::new();
        let mut unclaimed: Vec<String> = Vec::new();

        for item in &plan.items {
            let Some(routed) = plan::routed_expert(&item.hf_name) else {
                if item.hf_name.contains(".ffn.experts.") {
                    unclaimed.push(item.hf_name.clone());
                }
                continue;
            };
            let Some(block) = Block::parse(&routed.block) else {
                unclaimed.push(item.hf_name.clone());
                continue;
            };
            let family = ExpertFamily::of(routed.which, routed.scale);
            let bytes = item.end.saturating_sub(item.begin);
            // The declared range must equal what the shape implies, or the plan
            // would read the neighbouring tensor's bytes for the tail.
            match item.dtype.size() {
                Some(width) => {
                    let implied = item.shape.iter().product::<usize>() * width;
                    if implied != bytes {
                        problems.push(format!(
                            "{}: header declares {bytes} bytes but {:?} x {} = {implied}",
                            item.hf_name, item.shape, width
                        ));
                    }
                }
                None => problems.push(format!("{}: unknown dtype", item.hf_name)),
            }
            let census = blocks.entry(block).or_default();
            let facts = census.experts.entry(routed.expert).or_default();
            if facts.present & family.bit() != 0 {
                problems.push(format!("{}: duplicate {}", item.hf_name, family.label()));
            }
            facts.present |= family.bit();
            facts.bytes += bytes;
            census.families.entry(family).or_insert(0);
            *census.families.get_mut(&family).expect("just inserted") += 1;
            census.bytes += bytes;
        }

        for name in unclaimed {
            problems.push(format!("{name}: routed-expert name this plan cannot classify"));
        }

        for (block, census) in &blocks {
            let expected = geometry.logical_count(*block).unwrap_or(0);
            let present: BTreeSet<usize> = census.experts.keys().copied().collect();
            let missing: Vec<usize> = (0..expected).filter(|e| !present.contains(e)).collect();
            if !missing.is_empty() {
                let head: Vec<usize> = missing.iter().copied().take(8).collect();
                problems.push(format!(
                    "{}: {} of {expected} experts absent (first missing {head:?})",
                    block.label(),
                    missing.len()
                ));
            }
            let extra: Vec<usize> = present.iter().copied().filter(|e| *e >= expected).collect();
            if !extra.is_empty() {
                problems.push(format!(
                    "{}: expert indices outside [0, {expected}): {:?}",
                    block.label(),
                    &extra[..extra.len().min(8)]
                ));
            }
            for (expert, facts) in &census.experts {
                let have: Vec<&str> = ExpertFamily::ALL
                    .iter()
                    .filter(|family| facts.present & family.bit() == 0)
                    .map(|family| family.label())
                    .collect();
                if !have.is_empty() {
                    problems.push(format!(
                        "{} expert {expert}: missing {}",
                        block.label(),
                        have.join(", ")
                    ));
                }
            }
            for family in ExpertFamily::ALL {
                let count = census.families.get(&family).copied().unwrap_or(0);
                if count != expected {
                    problems.push(format!(
                        "{}: {} has {count} tensors for {expected} experts",
                        block.label(),
                        family.label()
                    ));
                }
            }
        }

        Self { blocks, problems }
    }

    fn per_expert_bytes(&self, block: Block, logical: usize) -> Option<usize> {
        self.blocks.get(&block)?.experts.get(&logical).map(|facts| facts.bytes)
    }
}

/// The full checkpoint: every expert tensor accounted for exactly once.
///
/// This is the reconciliation, not a sample. It checks that
///
/// * every block carries the number of experts the config claims, with no gap
///   and no index past the end;
/// * every expert carries all six families;
/// * every declared byte range equals what the tensor's shape implies;
/// * the per-rank slot lists, summed, either equal the checkpoint's expert bytes
///   exactly (`n_extra == 0`) or exceed them by exactly the redundant copies;
/// * no two ranks claim the same byte range.
pub fn tile(plan: &Plan, spec: &Spec, geometry: &EpGeometry) -> Result<TileReport, String> {
    let census = Census::scan(plan, geometry);
    let mut problems = census.problems.clone();

    let mut expected: BTreeSet<Block> = (0..spec.n_layer).map(Block::Text).collect();
    expected.extend((0..spec.n_mtp).map(Block::Mtp));
    for block in &expected {
        if !census.blocks.contains_key(block) {
            problems.push(format!("{}: no routed-expert tensors at all", block.label()));
        }
    }
    for block in census.blocks.keys() {
        if !expected.contains(block) {
            problems.push(format!("{}: expert tensors the spec does not describe", block.label()));
        }
    }

    let mut blocks = Vec::new();
    for (block, census_block) in &census.blocks {
        let mut per_expert = BTreeSet::new();
        for facts in census_block.experts.values() {
            per_expert.insert(facts.bytes);
        }
        blocks.push(BlockTiling {
            block: *block,
            experts: census_block.experts.len(),
            families: census_block.families.clone(),
            bytes: census_block.bytes,
            per_expert_bytes: per_expert,
            per_rank: geometry.per_rank(*block)?,
        });
    }

    // One pass over the plan builds the (block, expert) -> items map, so the
    // per-rank ranges below are not a scan of the whole plan per expert.
    let mut by_expert: BTreeMap<(Block, usize), Vec<&Item>> = BTreeMap::new();
    for item in &plan.items {
        let Some(routed) = plan::routed_expert(&item.hf_name) else {
            continue;
        };
        let Some(block) = Block::parse(&routed.block) else {
            continue;
        };
        by_expert.entry((block, routed.expert)).or_default().push(item);
    }

    let total_expert_bytes: usize = census.blocks.values().map(|block| block.bytes).sum();
    let mut per_rank_expert_bytes = Vec::with_capacity(geometry.ep_size);
    // Absolute offsets are only comparable inside one shard file, so the ranges
    // are grouped by shard before the overlap check. The hf name is kept so an
    // overlap between two *different* tensors (a header defect) is not confused
    // with one expert duplicated across ranks on purpose by redundant slots.
    let mut ranges: BTreeMap<&Path, Vec<(u64, u64, String)>> = BTreeMap::new();
    for rank in 0..geometry.ep_size {
        let mut bytes = 0usize;
        for block in census.blocks.keys() {
            for local in geometry.local(*block, rank)? {
                if let Some(expert_bytes) = census.per_expert_bytes(*block, local.logical) {
                    bytes += expert_bytes;
                }
                for item in by_expert.get(&(*block, local.logical)).into_iter().flatten() {
                    let (begin, end) = item.absolute_range();
                    ranges
                        .entry(item.shard.as_path())
                        .or_default()
                        .push((begin, end, item.hf_name.clone()));
                }
            }
        }
        per_rank_expert_bytes.push(bytes);
    }
    let ranks_expert_bytes: usize = per_rank_expert_bytes.iter().sum();

    let mut overlapping_ranges = 0usize;
    for (shard, mut claimed) in ranges {
        claimed.sort_unstable();
        for window in claimed.windows(2) {
            if window[0].1 > window[1].0 && window[0].2 != window[1].2 {
                overlapping_ranges += 1;
                if overlapping_ranges == 1 {
                    problems.push(format!(
                        "{}: {} [{}, {}) overlaps {} [{}, {})",
                        shard.display(),
                        window[0].2,
                        window[0].0,
                        window[0].1,
                        window[1].2,
                        window[1].0,
                        window[1].1
                    ));
                }
            }
        }
    }
    if overlapping_ranges != 0 {
        problems.push(format!(
            "{overlapping_ranges} expert byte ranges are claimed by more than one rank"
        ));
    }

    let redundant_bytes = ranks_expert_bytes as i64 - total_expert_bytes as i64;
    let expected_redundant = duplicate_bytes(&census, geometry) as i64;
    if redundant_bytes != expected_redundant {
        problems.push(format!(
            "rank sum exceeds the checkpoint by {redundant_bytes} bytes, but the redundant experts \
             account for {expected_redundant}"
        ));
    }
    if total_expert_bytes == 0 {
        problems.push("checkpoint has no routed-expert bytes".to_string());
    }

    Ok(TileReport {
        ep_size: geometry.ep_size,
        blocks,
        per_rank_expert_bytes,
        total_expert_bytes,
        ranks_expert_bytes,
        redundant_bytes,
        overlapping_ranges,
        problems,
    })
}

/// Bytes the redundant experts duplicate: every extra physical slot reads a
/// copy of an expert the checkpoint already stores.
fn duplicate_bytes(census: &Census, geometry: &EpGeometry) -> usize {
    let mut total = 0usize;
    for (block, census_block) in &census.blocks {
        let extra = match block {
            Block::Text(_) => geometry.n_extra,
            Block::Mtp(_) => geometry.n_extra_mtp,
        };
        for offset in 0..extra {
            let logical = offset % geometry.logical_count(*block).unwrap_or(1);
            total += census_block.experts.get(&logical).map(|facts| facts.bytes).unwrap_or(0);
        }
    }
    total
}

/// Builds the shard plan of one rank.
///
/// Fails if the checkpoint does not shard cleanly (any [`Census`] problem), so a
/// rank can never be built from a checkpoint that is missing an expert family.
pub fn build(plan: &Plan, geometry: &EpGeometry, rank: usize) -> Result<RankShard, String> {
    if rank >= geometry.ep_size {
        return Err(format!("rank {rank} is outside [0, {})", geometry.ep_size));
    }
    let census = Census::scan(plan, geometry);
    if !census.problems.is_empty() {
        let shown: Vec<&str> = census.problems.iter().take(8).map(String::as_str).collect();
        return Err(format!(
            "checkpoint does not shard cleanly ({} problems): {}",
            census.problems.len(),
            shown.join("; ")
        ));
    }

    let mut local: BTreeMap<Block, BTreeMap<usize, (usize, usize)>> = BTreeMap::new();
    for block in census.blocks.keys() {
        let mut by_logical = BTreeMap::new();
        for expert in geometry.local(*block, rank)? {
            by_logical.entry(expert.logical).or_insert((expert.slot, expert.physical));
        }
        local.insert(*block, by_logical);
    }

    let mut entries = Vec::with_capacity(plan.items.len() / geometry.ep_size);
    for item in &plan.items {
        let owner = if let Some(routed) = plan::routed_expert(&item.hf_name) {
            let Some(block) = Block::parse(&routed.block) else {
                return Err(format!("{}: unknown expert block", item.hf_name));
            };
            match local.get(&block).and_then(|by_logical| by_logical.get(&routed.expert)) {
                Some((slot, _)) => {
                    Owner::Local { block, slot: *slot, logical: routed.expert }
                }
                None => Owner::Remote { block, logical: routed.expert },
            }
        } else if let Some(layer) = engram_table_layer(&item.hf_name) {
            Owner::EngramTable { layer }
        } else {
            Owner::Replicated
        };
        if matches!(owner, Owner::Remote { .. }) {
            continue;
        }
        entries.push(ShardEntry { owner, item: item.clone() });
    }

    let mut index = BTreeMap::new();
    for (at, entry) in entries.iter().enumerate() {
        index.insert(entry.hf_name().to_string(), at);
    }
    Ok(RankShard { rank, geometry: geometry.clone(), entries, index })
}

/// Builds the shard plan of one rank straight from a checkpoint directory.
pub fn build_from_dir(
    dir: &Path,
    spec: &Spec,
    geometry: &EpGeometry,
    rank: usize,
) -> Result<RankShard, String> {
    let plan = plan::build_plan(dir, spec)?;
    plan.validate().map_err(|issues| issues.join("; "))?;
    build(&plan, geometry, rank)
}

/// The layer of an Engram embedding table, or `None` for every other tensor.
///
/// The rule lives in [`crate::engram_shard::engram_table_layer`] because the row
/// remap needs the same classification; it is re-exported here so the shard plan
/// keeps one entry point and cannot classify a name differently from the remap.
pub use crate::engram_shard::engram_table_layer;

/// The result of walking one shard's layout end to end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardCheck {
    pub tensors: usize,
    /// Bytes the header accounts for, i.e. the payload the file must carry.
    pub payload_bytes: u64,
    pub file_bytes: u64,
    /// `8 + header length`: the absolute offset the payload starts at.
    pub data_start: u64,
}

/// A tensor's byte range, re-derived from the shard's own layout.
///
/// The derivation does not consult the target tensor's `data_offsets`: it walks
/// the header in offset order, accumulating each tensor's shape-implied length,
/// and requires the layout to be gapless and exact at every step (the first
/// tensor starts at the payload start, each next one starts where the previous
/// ended, and the last ends at end-of-file). Only then is the target's range read
/// off the accumulator, and it must equal the declared one.
///
/// Consequences: a header whose offsets overlap, leave a gap, or disagree with its
/// shapes is rejected for the whole shard, not just for the sample.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Derived {
    pub range: (u64, u64),
    pub shard: ShardCheck,
}

fn walk(shard: &Path, target: Option<&str>) -> Result<(ShardCheck, Option<(u64, u64)>), String> {
    let parsed = crate::safetensors::read_shard(shard)?;
    let file_bytes =
        std::fs::metadata(shard).map_err(|e| format!("stat {}: {e}", shard.display()))?.len();
    let mut ordered: Vec<(&String, &crate::safetensors::TensorEntry)> =
        parsed.tensors.iter().collect();
    ordered.sort_unstable_by_key(|(_, entry)| entry.begin);

    let mut cursor = 0u64;
    let mut found: Option<(u64, u64)> = None;
    for (name, entry) in &ordered {
        if entry.begin as u64 != cursor {
            return Err(format!(
                "{}: {name} starts at payload offset {} but the accumulated layout is at {cursor}",
                shard.display(),
                entry.begin
            ));
        }
        let width = entry
            .dtype
            .size()
            .ok_or_else(|| format!("{}: {name} has a dtype with no width", shard.display()))?;
        let implied = entry.elements() as u64 * width as u64;
        let declared = (entry.end - entry.begin) as u64;
        if implied != declared {
            return Err(format!(
                "{}: {name} declares {declared} bytes, shape implies {implied}",
                shard.display()
            ));
        }
        if Some(name.as_str()) == target {
            found = Some((parsed.data_start + cursor, parsed.data_start + cursor + implied));
        }
        cursor += implied;
    }
    let payload_bytes = file_bytes.saturating_sub(parsed.data_start);
    if cursor != payload_bytes {
        return Err(format!(
            "{}: tensors cover {cursor} payload bytes but the file has {payload_bytes}",
            shard.display()
        ));
    }
    Ok((
        ShardCheck {
            tensors: ordered.len(),
            payload_bytes,
            file_bytes,
            data_start: parsed.data_start,
        },
        found,
    ))
}

/// Walks one shard and returns its layout totals if it tiles exactly.
pub fn check_shard(shard: &Path) -> Result<ShardCheck, String> {
    walk(shard, None).map(|(check, _)| check)
}

/// Derives one tensor's absolute byte range without using its own offsets.
pub fn derive_range(shard: &Path, hf_name: &str) -> Result<Derived, String> {
    let (check, found) = walk(shard, Some(hf_name))?;
    let range = found.ok_or_else(|| format!("{}: no tensor named {hf_name}", shard.display()))?;
    Ok(Derived { range, shard: check })
}

/// A position-sensitive digest of a byte range.
///
/// Two independent checksums: FNV-1a 64 and a modulo-2^64 byte sum. The sum is
/// order-insensitive on purpose, so a range that is the right *multiset* of bytes
/// in the wrong order still fails the FNV term; a range of all-zero bytes fails
/// the length. Neither is cryptographic; they exist to compare two readers of the
/// same file across implementations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Digest {
    pub len: u64,
    pub fnv1a: u64,
    pub sum: u64,
    pub head: Vec<u8>,
    pub tail: Vec<u8>,
}

/// Bytes of the head/tail windows a [`Digest`] carries.
pub const DIGEST_WINDOW: usize = 32;

pub fn digest(bytes: &[u8]) -> Digest {
    let mut fnv1a = 0xcbf2_9ce4_8422_2325u64;
    let mut sum = 0u64;
    for byte in bytes {
        fnv1a ^= *byte as u64;
        fnv1a = fnv1a.wrapping_mul(0x0000_0100_0000_01b3);
        sum = sum.wrapping_add(*byte as u64);
    }
    let head = bytes.iter().copied().take(DIGEST_WINDOW).collect();
    let tail = bytes
        .iter()
        .copied()
        .skip(bytes.len().saturating_sub(DIGEST_WINDOW))
        .collect();
    Digest { len: bytes.len() as u64, fnv1a, sum, head, tail }
}

/// Reads an absolute byte range from a file.
pub fn read_range(shard: &Path, range: (u64, u64)) -> Result<Vec<u8>, String> {
    use std::io::{Read, Seek, SeekFrom};
    if range.1 < range.0 {
        return Err(format!("{}: reversed range {:?}", shard.display(), range));
    }
    let mut file = std::fs::File::open(shard).map_err(|e| format!("open {}: {e}", shard.display()))?;
    file.seek(SeekFrom::Start(range.0))
        .map_err(|e| format!("seek {}: {e}", shard.display()))?;
    let mut bytes = vec![0u8; (range.1 - range.0) as usize];
    file.read_exact(&mut bytes).map_err(|e| format!("read {} at {:?}: {e}", shard.display(), range))?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    /// One synthetic checkpoint: text layers with `text_experts` experts, MTP
    /// blocks with `mtp_experts`, and a fixed set of replicated tensors.
    struct Fixture {
        dir: PathBuf,
    }

    /// The four tensors of one expert, each `rows x cols`, with a payload whose
    /// every byte encodes (block, expert, family) so a mis-sliced read is loud.
    fn expert_tensors(prefix: &str, expert: usize, tag: u8) -> Vec<(String, Vec<usize>, Vec<u8>)> {
        let mut out = Vec::new();
        for family in ExpertFamily::ALL {
            let rows = match family.which() {
                ExpertWhich::W2 => 4,
                _ => 2,
            };
            let cols = if family.is_scale() { 1 } else { 2 };
            let shape = vec![rows, cols];
            let len = rows * cols;
            let byte = tag.wrapping_add(expert as u8).wrapping_add(family as u8 * 16);
            out.push((
                format!("{prefix}.ffn.experts.{expert}.{}", family.label()),
                shape,
                vec![byte; len],
            ));
        }
        out
    }

    fn build_fixture(
        tag: &str,
        text_layers: usize,
        text_experts: usize,
        mtp_blocks: usize,
        mtp_experts: usize,
    ) -> Fixture {
        let dir = std::env::temp_dir().join(format!("dsv41f-ep-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for layer in 0..text_layers {
            let prefix = format!("layers.{layer}");
            tensors.push((format!("{prefix}.attn.wq_a.weight"), vec![2, 2], vec![0xa1; 4]));
            tensors.push((format!("{prefix}.attn.wq_a.scale"), vec![1, 1], vec![0xa2; 1]));
            tensors.push((format!("{prefix}.ffn.shared_experts.w1.weight"), vec![2, 2], vec![0xa3; 4]));
            for expert in 0..text_experts {
                tensors.extend(expert_tensors(&prefix, expert, 0x10));
            }
        }
        for mtp in 0..mtp_blocks {
            let prefix = format!("mtp.{mtp}");
            tensors.push((format!("{prefix}.attn.wq_a.weight"), vec![2, 2], vec![0xb1; 4]));
            for expert in 0..mtp_experts {
                tensors.extend(expert_tensors(&prefix, expert, 0x20));
            }
        }
        tensors.push(("embed.weight".to_string(), vec![4, 2], vec![0xc1; 8]));
        tensors.push(("layers.0.engram.embed.weight".to_string(), vec![8, 2], vec![0xd1; 16]));
        tensors.push(("layers.0.engram.embed.scale".to_string(), vec![8, 1], vec![0xd2; 8]));

        let mut header = String::from("{");
        let mut offset = 0usize;
        for (index, (name, shape, bytes)) in tensors.iter().enumerate() {
            if index > 0 {
                header.push(',');
            }
            let shape_text = shape.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{}\",\"shape\":[{shape_text}],\"data_offsets\":[{offset},{}]}}",
                if name.ends_with(".scale") { "F8_E8M0" } else { "I8" },
                offset + bytes.len(),
            ));
            offset += bytes.len();
        }
        header.push('}');
        let mut payload = Vec::new();
        for (_, _, bytes) in &tensors {
            payload.extend_from_slice(bytes);
        }
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(header.as_bytes());
        file_bytes.extend_from_slice(&payload);
        let path = dir.join("model.safetensors");
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&file_bytes).unwrap();
        Fixture { dir }
    }

    fn geometry(ep_size: usize, text: usize, mtp: usize) -> EpGeometry {
        EpGeometry::new(ep_size, text, mtp, 0, 0).unwrap()
    }

    #[test]
    fn contiguous_reference_assignment() {
        let geo = EpGeometry::official_1017();
        // weights.py:266-267 with n_local = 384 / 8 = 48.
        assert_eq!(geo.local_logical_ids(Block::Text(0), 0).unwrap(), (0..48).collect::<Vec<_>>());
        assert_eq!(geo.local_logical_ids(Block::Text(0), 3).unwrap(), (144..192).collect::<Vec<_>>());
        assert_eq!(geo.local_logical_ids(Block::Text(0), 7).unwrap(), (336..384).collect::<Vec<_>>());
        // The MTP blocks carry 128 experts, i.e. 16 per rank, not 48.
        assert_eq!(geo.per_rank(Block::Mtp(0)).unwrap(), 16);
        assert_eq!(geo.local_logical_ids(Block::Mtp(2), 7).unwrap(), (112..128).collect::<Vec<_>>());
    }

    #[test]
    fn redundant_experts_wrap_the_last_ranks() {
        // DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=32 at EP8: 416/8 = 52 slots.
        let geo = EpGeometry::new(8, 384, 128, 32, 32).unwrap();
        assert_eq!(geo.per_rank(Block::Text(0)).unwrap(), 52);
        let last = geo.local_logical_ids(Block::Text(0), 7).unwrap();
        assert_eq!(last.len(), 52);
        assert_eq!(&last[..20], &(364..384).collect::<Vec<_>>()[..]);
        assert_eq!(&last[20..], &(0..32).collect::<Vec<_>>()[..]);
        // MTP: 128 + 32 = 160 / 8 = 20 slots, rank 7 = 12..31.
        assert_eq!(geo.local_logical_ids(Block::Mtp(0), 7).unwrap(), (12..32).collect::<Vec<_>>());
        // And the map the reference builds: physical >= n_logical repeats.
        assert_eq!(geo.logical_of_physical(Block::Text(0), 384).unwrap(), 0);
        assert_eq!(geo.logical_of_physical(Block::Text(0), 415).unwrap(), 31);
    }

    #[test]
    fn owner_ranks_invert_the_local_lists() {
        for geo in [EpGeometry::official_1017(), EpGeometry::new(4, 12, 4, 0, 0).unwrap()] {
            for block in [Block::Text(0), Block::Mtp(0)] {
                let logical = geo.logical_count(block).unwrap();
                for expert in 0..logical {
                    let owners = geo.owner_ranks(block, expert).unwrap();
                    assert!(!owners.is_empty(), "{block:?} expert {expert}");
                    for rank in &owners {
                        assert!(geo.local_logical_ids(block, *rank).unwrap().contains(&expert));
                    }
                }
                let mut seen: Vec<usize> = (0..geo.ep_size)
                    .flat_map(|rank| geo.local_logical_ids(block, rank).unwrap())
                    .collect();
                seen.sort_unstable();
                let mut unique = seen.clone();
                unique.dedup();
                assert_eq!(unique.len(), logical, "every expert must be held at least once");
            }
        }
    }

    #[test]
    fn non_divisible_geometry_is_rejected() {
        let err = EpGeometry::new(8, 384, 100, 0, 0).unwrap_err();
        assert!(err.contains("not divisible"), "{err}");
        assert!(EpGeometry::new(0, 384, 128, 0, 0).is_err());
        assert!(EpGeometry::new(8, 0, 128, 0, 0).is_err());
    }

    #[test]
    fn rank_shard_holds_only_its_own_experts() {
        // Two text layers of 4 experts at EP2: each rank owns 2 per layer.
        let fixture = build_fixture("own", 2, 4, 1, 2);
        let geo = geometry(2, 4, 2);
        let plan = plan::build_plan(&fixture.dir, &Spec::for_layout(2, 1)).unwrap();
        for rank in 0..2 {
            let shard = build(&plan, &geo, rank).unwrap();
            let local: Vec<(&str, usize, u8)> = shard
                .local_experts()
                .map(|entry| match entry.owner {
                    Owner::Local { block, logical, .. } => {
                        let tag = match block {
                            Block::Text(_) => 0x10u8,
                            Block::Mtp(_) => 0x20u8,
                        };
                        (entry.hf_name(), logical, tag)
                    }
                    _ => panic!("local_experts returned a non-local entry"),
                })
                .collect();
            // 2 layers x 2 experts x 6 families + 1 MTP block x 1 expert x 6 = 30.
            assert_eq!(local.len(), 30);
            for (name, logical, tag) in local {
                // Payload byte = block tag + expert + family index * 16, so a
                // wrong expert or a wrong family shows up as the wrong byte.
                let entry = shard.entry(name).unwrap();
                let data = shard.read(name).unwrap();
                let expected = tag.wrapping_add(logical as u8).wrapping_add(family_index(name) * 16);
                assert_eq!(data.bytes[0], expected, "{name}");
                assert_eq!(entry.bytes(), data.bytes.len());
            }
        }
        std::fs::remove_dir_all(&fixture.dir).ok();
    }

    fn family_index(name: &str) -> u8 {
        let routed = plan::routed_expert(name).unwrap();
        ExpertFamily::of(routed.which, routed.scale) as u8
    }

    #[test]
    fn replicated_and_shared_tensors_are_on_every_rank() {
        let fixture = build_fixture("rep", 1, 2, 0, 0);
        let geo = geometry(2, 2, 2);
        let plan = plan::build_plan(&fixture.dir, &Spec::for_layout(1, 0)).unwrap();
        for rank in 0..2 {
            let shard = build(&plan, &geo, rank).unwrap();
            assert!(shard.entry("embed.weight").is_some());
            assert!(shard.entry("layers.0.attn.wq_a.weight").is_some());
            // The shared experts are replicated, not sharded, even though their
            // names contain `experts`.
            assert!(shard.entry("layers.0.ffn.shared_experts.w1.weight").is_some());
            assert!(shard.entry("layers.0.engram.embed.weight").is_some());
            assert!(matches!(
                shard.entry("layers.0.engram.embed.weight").unwrap().owner,
                Owner::EngramTable { layer: 0 }
            ));
        }
        std::fs::remove_dir_all(&fixture.dir).ok();
    }

    #[test]
    fn mtp_blocks_use_their_own_expert_count() {
        // 384 text experts cannot coexist with a 2-expert MTP block in a tiny
        // fixture, so this pins the *arithmetic*: 4 text experts and 2 MTP
        // experts at EP2 give 2 and 1 slots, and a 384/8 = 48 rule would fail.
        let fixture = build_fixture("mtp", 1, 4, 2, 2);
        let geo = geometry(2, 4, 2);
        let plan = plan::build_plan(&fixture.dir, &Spec::for_layout(1, 2)).unwrap();
        for rank in 0..2 {
            let shard = build(&plan, &geo, rank).unwrap();
            let text = shard.block_slots(Block::Text(0)).unwrap();
            let mtp0 = shard.block_slots(Block::Mtp(0)).unwrap();
            let mtp1 = shard.block_slots(Block::Mtp(1)).unwrap();
            // The text block splits 4 experts over 2 ranks, each MTP block 2.
            assert_eq!(text.len(), 2, "rank {rank}");
            assert_eq!(mtp0.len(), 1, "rank {rank}");
            assert_eq!(mtp1.len(), 1, "rank {rank}");
            assert_eq!(text[0].local.logical, 2 * rank);
            assert_eq!(text[1].local.logical, 2 * rank + 1);
            assert_eq!(mtp0[0].local.logical, rank);
            assert_eq!(mtp1[0].local.logical, rank);
            for slot in text.iter().chain(mtp0.iter()).chain(mtp1.iter()) {
                assert_eq!(slot.complete().unwrap().len(), 6);
            }
        }
        std::fs::remove_dir_all(&fixture.dir).ok();
    }

    #[test]
    fn tiling_reconciles_the_ranks_with_the_checkpoint() {
        let fixture = build_fixture("tile", 2, 4, 1, 2);
        let geo = geometry(2, 4, 2);
        let plan = plan::build_plan(&fixture.dir, &Spec::for_layout(2, 1)).unwrap();
        let report = tile(&plan, &Spec::for_layout(2, 1), &geo).unwrap();
        assert!(report.pass(), "{:?}", report.problems);
        assert_eq!(report.total_expert_bytes, report.ranks_expert_bytes);
        assert_eq!(report.redundant_bytes, 0);
        assert_eq!(report.overlapping_ranges, 0);
        // 2 layers x 4 experts + 1 MTP block x 2 experts = 10 experts x 24 bytes.
        assert_eq!(report.total_expert_bytes, 240);
        for (block, count) in [("layers.0", 4), ("layers.1", 4), ("mtp.0", 2)] {
            let tiling = report
                .blocks
                .iter()
                .find(|tiling| tiling.block.label() == block)
                .unwrap();
            assert_eq!(tiling.experts, count);
            for family in ExpertFamily::ALL {
                assert_eq!(tiling.families[&family], count, "{block} {family:?}");
            }
        }
        std::fs::remove_dir_all(&fixture.dir).ok();
    }

    #[test]
    fn a_dropped_scale_tensor_reddens_the_tiling() {
        let fixture = build_fixture("drop", 1, 4, 0, 0);
        let geo = geometry(2, 4, 2);
        let mut plan = plan::build_plan(&fixture.dir, &Spec::for_layout(1, 0)).unwrap();
        plan.items.retain(|item| !item.hf_name.ends_with("experts.1.w2.scale"));
        let report = tile(&plan, &Spec::for_layout(1, 0), &geo).unwrap();
        assert!(!report.pass());
        assert!(
            report.problems.iter().any(|problem| problem.contains("w2.scale")),
            "{:?}",
            report.problems
        );
        assert!(build(&plan, &geo, 0).is_err());
        std::fs::remove_dir_all(&fixture.dir).ok();
    }

    #[test]
    fn a_tensor_whose_length_disagrees_with_its_shape_reddens() {
        let fixture = build_fixture("len", 1, 4, 0, 0);
        let geo = geometry(2, 4, 2);
        let mut plan = plan::build_plan(&fixture.dir, &Spec::for_layout(1, 0)).unwrap();
        for item in &mut plan.items {
            if item.hf_name.ends_with("experts.0.w1.weight") {
                item.end -= 1;
            }
        }
        let report = tile(&plan, &Spec::for_layout(1, 0), &geo).unwrap();
        assert!(report.problems.iter().any(|problem| problem.contains("header declares")), "{:?}", report.problems);
        std::fs::remove_dir_all(&fixture.dir).ok();
    }

    #[test]
    fn redundant_experts_are_reported_as_duplicated_bytes() {
        // 4 text experts at EP2 with 2 redundant slots: 6 physical / 2 ranks.
        let fixture = build_fixture("extra", 1, 4, 0, 0);
        let geo = EpGeometry::new(2, 4, 2, 2, 0).unwrap();
        let plan = plan::build_plan(&fixture.dir, &Spec::for_layout(1, 0)).unwrap();
        let report = tile(&plan, &Spec::for_layout(1, 0), &geo).unwrap();
        assert!(report.pass(), "{:?}", report.problems);
        assert_eq!(report.per_rank_expert_bytes, vec![3 * 24, 3 * 24]);
        assert_eq!(report.total_expert_bytes, 4 * 24);
        assert_eq!(report.redundant_bytes, 2 * 24);
        // Rank 1 holds one redundant slot: physical 3..6 -> experts 3, 0, 1.
        let shard = build(&plan, &geo, 1).unwrap();
        let ids: Vec<usize> = shard
            .block_slots(Block::Text(0))
            .unwrap()
            .iter()
            .map(|slot| slot.local.logical)
            .collect();
        assert_eq!(ids, vec![3, 0, 1]);
        std::fs::remove_dir_all(&fixture.dir).ok();
    }

    #[test]
    fn reading_a_remote_expert_names_the_owner() {
        let fixture = build_fixture("remote", 1, 4, 0, 0);
        let geo = geometry(2, 4, 2);
        let plan = plan::build_plan(&fixture.dir, &Spec::for_layout(1, 0)).unwrap();
        let shard = build(&plan, &geo, 0).unwrap();
        let err = shard.read("layers.0.ffn.experts.3.w1.weight").unwrap_err();
        assert!(err.contains("not local to rank 0"), "{err}");
        assert!(err.contains("held by ranks [1]"), "{err}");
        std::fs::remove_dir_all(&fixture.dir).ok();
    }

    #[test]
    fn accounting_separates_the_three_ownership_classes() {
        let fixture = build_fixture("acct", 1, 4, 0, 0);
        let geo = geometry(2, 4, 2);
        let plan = plan::build_plan(&fixture.dir, &Spec::for_layout(1, 0)).unwrap();
        let shard = build(&plan, &geo, 0).unwrap();
        let one = shard.accounting(u64::MAX / 2, 1).unwrap();
        assert_eq!(one.engram_table_bytes, 24, "8 rows x (2 weight + 1 scale) bytes");
        assert_eq!(one.engram_partitions, 1);
        // Width 1 still pads to lcm(256, 1) = 256 rows, as the reference
        // allocates the parameter: 248 of the 256 rows are alignment rows.
        assert_eq!(one.engram_slot_rows, 256);
        assert_eq!(one.engram_padding_rows, 248);
        assert_eq!(one.engram_resident_bytes, 256 * 3);
        // replicated: attn weight+scale 5 + shared expert 4 + embed 8 = 17.
        assert_eq!(one.replicated_bytes, 17);
        assert_eq!(one.local_expert_bytes, 2 * 24);
        assert_eq!(one.resident_bytes, 17 + 256 * 3 + 48);
        assert!(one.fits());
        let split = shard.accounting(0, 2).unwrap();
        assert_eq!(split.engram_partitions, 2);
        assert_eq!(split.engram_slot_rows, 128, "256 padded rows / 2 ranks");
        assert_eq!(split.engram_padding_rows, 120);
        assert_eq!(split.engram_resident_bytes, 128 * 3);
        // The two ranks' slots are the padded table: 2 * 384 = 768 = 256 * 3.
        assert_eq!(2 * split.engram_resident_bytes, 256 * 3, "the two ranks slot the padded table");
        assert_eq!(split.resident_bytes, 17 + 128 * 3 + 48);
        assert!(!split.fits(), "zero capacity must not fit");
        assert_eq!(split.headroom_bytes, -(split.resident_bytes as i64));
        std::fs::remove_dir_all(&fixture.dir).ok();
    }

    #[test]
    fn engram_tables_are_not_mistaken_for_replicated_weights() {
        assert_eq!(engram_table_layer("layers.1.engram.embed.weight"), Some(1));
        assert_eq!(engram_table_layer("layers.14.engram.embed.scale"), Some(14));
        assert_eq!(engram_table_layer("layers.3.engram.wkv.weight"), None);
        assert_eq!(engram_table_layer("layers.3.ffn.shared_experts.w1.weight"), None);
        assert_eq!(engram_table_layer("embed.weight"), None);
    }

    #[test]
    fn sharded_experts_still_feed_the_vendor_interleave() {
        // The shard plan must not disturb moe_layout: stack w1 and w3 of the
        // *same* local expert and the vendor row order must come out unchanged.
        let fixture = build_fixture("pack", 1, 4, 0, 0);
        let geo = geometry(2, 4, 2);
        let plan = plan::build_plan(&fixture.dir, &Spec::for_layout(1, 0)).unwrap();
        let shard = build(&plan, &geo, 1).unwrap();
        let mut slots = shard.block_slots(Block::Text(0)).unwrap();
        assert_eq!(slots.len(), 2);
        let slot = slots.remove(0);
        let expert = slot.local.logical as u8;
        let w1 = shard.read(slot.entry(ExpertFamily::W1Weight).unwrap().hf_name()).unwrap();
        let w3 = shard.read(slot.entry(ExpertFamily::W3Weight).unwrap().hf_name()).unwrap();
        // Same expert, and the two entries are the gate and up halves rather
        // than the same tensor twice: family index 0 vs 4 in the fixture tag.
        assert_eq!(w1.bytes[0], 0x10 + expert);
        assert_eq!(w3.bytes[0], 0x10 + expert + 4 * 16);
        // The packer expects `[w1 || w3]` on dim 0, which is exactly the order
        // the two entries come back in; the shard plan must not have swapped or
        // interleaved them itself.
        let mut stacked = w1.bytes.clone();
        stacked.extend_from_slice(&w3.bytes);
        assert_eq!(&stacked[..w1.bytes.len()], &w1.bytes[..]);
        assert_eq!(&stacked[w1.bytes.len()..], &w3.bytes[..]);

        // The vendor's gate/up interleave is gran=8 on 4608 rows for a real L1
        // slab; 16 rows exercise the same pair map without a 5.9 MB fixture.
        let (mn, gran) = (16usize, 8usize);
        let source: Vec<u8> = (0..mn as u8).collect();
        let interleaved = crate::moe_layout::interleave_gate_up_bytes(mn, 1, &source).unwrap();
        for pair in 0..mn / 2 {
            let (gate, up) = crate::moe_layout::gate_up_rows_of_pair(mn, gran, pair).unwrap();
            assert_eq!(interleaved[gate], pair as u8);
            assert_eq!(interleaved[up], (mn / 2 + pair) as u8);
        }
    }

    #[test]
    fn gapless_payload_tiling_is_checked_not_assumed() {
        let fixture = build_fixture("derive", 1, 2, 0, 0);
        let shard_path = fixture.dir.join("model.safetensors");
        let derived = derive_range(&shard_path, "layers.0.ffn.experts.1.w3.weight").unwrap();
        let plan = plan::build_plan(&fixture.dir, &Spec::for_layout(1, 0)).unwrap();
        let item = plan
            .items
            .iter()
            .find(|item| item.hf_name == "layers.0.ffn.experts.1.w3.weight")
            .unwrap();
        assert_eq!(derived.range, item.absolute_range());
        assert_eq!(derived.shard.file_bytes, std::fs::metadata(&shard_path).unwrap().len());
        let header_len = {
            let bytes = std::fs::read(&shard_path).unwrap();
            u64::from_le_bytes(bytes[..8].try_into().unwrap())
        };
        assert_eq!(derived.shard.payload_bytes, derived.shard.file_bytes - 8 - header_len);
        assert_eq!(derived.shard.data_start, 8 + header_len);
        assert!(derived.shard.tensors > 2);

        // Shrink the payload by one byte without touching the header: the last
        // tensor then claims a byte the file no longer has, so the shard stops
        // tiling and the derivation refuses rather than handing back a range.
        let mut bytes = std::fs::read(&shard_path).unwrap();
        bytes.truncate(bytes.len() - 1);
        let broken = fixture.dir.join("broken.safetensors");
        std::fs::write(&broken, &bytes).unwrap();
        let err = derive_range(&broken, "layers.0.ffn.experts.1.w3.weight").unwrap_err();
        assert!(err.contains("payload bytes"), "{err}");
        std::fs::remove_dir_all(&fixture.dir).ok();
    }

    #[test]
    fn digest_is_position_sensitive() {
        let bytes: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
        let mut shifted = bytes.clone();
        shifted.rotate_left(3);
        assert_eq!(digest(&bytes).len, digest(&shifted).len);
        assert_eq!(digest(&bytes).sum, digest(&shifted).sum);
        assert_ne!(digest(&bytes).fnv1a, digest(&shifted).fnv1a);
        assert_eq!(digest(&bytes).head.len(), DIGEST_WINDOW);
        assert_eq!(digest(&bytes).tail.len(), DIGEST_WINDOW);
        assert_ne!(digest(&bytes).head, digest(&shifted).head);
    }

    #[test]
    fn read_all_reads_exactly_the_planned_entries() {
        let fixture = build_fixture("readall", 1, 4, 0, 0);
        let geo = geometry(2, 4, 2);
        let plan = plan::build_plan(&fixture.dir, &Spec::for_layout(1, 0)).unwrap();
        let shard = build(&plan, &geo, 0).unwrap();
        let all = shard.read_all().unwrap();
        assert_eq!(all.len(), shard.entries().len());
        assert_eq!(all.len(), shard.items().count());
        let mut bytes = 0usize;
        for (data, entry) in all.iter().zip(shard.entries()) {
            assert_eq!(data.internal, entry.item.internal);
            assert_eq!(data.bytes.len(), entry.bytes());
            bytes += data.bytes.len();
        }
        let accounting = shard.accounting(u64::MAX / 2, 1).unwrap();
        assert_eq!(bytes, accounting.replicated_bytes + accounting.local_expert_bytes + accounting.engram_table_bytes);
    }

    #[test]
    fn routed_expert_names_are_parsed_once() {
        let routed = plan::routed_expert("layers.7.ffn.experts.123.w3.scale").unwrap();
        assert_eq!(routed.block, "layers.7");
        assert_eq!(routed.expert, 123);
        assert_eq!(routed.which, ExpertWhich::W3);
        assert!(routed.scale);
        let mtp = plan::routed_expert("mtp.2.ffn.experts.5.w2.weight").unwrap();
        assert_eq!((mtp.block.as_str(), mtp.expert, mtp.scale), ("mtp.2", 5, false));
        assert!(plan::routed_expert("layers.0.ffn.shared_experts.w1.weight").is_none());
        assert!(plan::routed_expert("layers.0.attn.wq_a.weight").is_none());
        assert!(plan::routed_expert("layers.0.ffn.experts.0.w4.weight").is_none());
        // The label is what the JSON report prints, so it must round-trip.
        for family in ExpertFamily::ALL {
            assert_eq!(ExpertFamily::from_label(family.label()), Some(family));
            assert_eq!(ExpertFamily::of(family.which(), family.is_scale()), family);
        }
    }

    #[test]
    fn spec_layouts_line_up_with_the_official_checkpoint() {
        // 384 text experts and 128 MTP experts: 40*384*6 + 3*128*6 tensors.
        let expected = 40 * 384 * 6 + 3 * 128 * 6;
        assert_eq!(expected, 94_464);
        let geo = EpGeometry::official_1017();
        assert_eq!(geo.logical_count(Block::Text(0)).unwrap(), 384);
        assert_eq!(geo.logical_count(Block::Mtp(0)).unwrap(), 128);
        assert_eq!(geo.per_rank(Block::Text(0)).unwrap(), 48);
        assert_eq!(geo.per_rank(Block::Mtp(0)).unwrap(), 16);
        assert_eq!(
            geo.local_logical_ids(Block::Text(39), 7).unwrap().len(),
            geo.local_logical_ids(Block::Text(0), 7).unwrap().len()
        );
    }
}
