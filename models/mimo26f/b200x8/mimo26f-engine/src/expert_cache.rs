//! Cross-step routed-expert window cache.
//!
//! The eager trunk used to stage a layer's **whole** streamed expert window on every
//! decode step: all 256 expert sets of all 75 sparse layers, even though the router uses
//! `top_k` (8) of them. The first measured lease pass was ~283 s, so the 18-pass arm
//! projected to ~85 min and the budget gate refused it by design.
//!
//! This cache is the eager twin of [`crate::mtp78_device`]'s routed-on-demand window
//! (`IG_MIMO26F_MTP78_LAZY_CACHE_EXPERTS`): it keeps a bounded LRU of **(layer, expert)**
//! sets, so a decode step reads an expert only when the router selects one this process
//! has not staged before. A hit is served from the layer arena window without any read
//! and without a second upload; a miss goes through the same host entrance the whole
//! window used (`HostBytes::bytes_for_many`) and the same staging entrance (`UploadRing`
//! + [`crate::forward_device::StageLease`]) the pass uses.
//!
//! # Bitwise safety
//!
//! The cache changes **when** a tensor is read, never the bytes or the tensor layout the
//! kernels see. A cached set is placed in the same arena at a set-aligned offset
//! `set * stride + rel[sub]`, where `rel` is the plan's own within-expert offset, so the
//! weight/scale alignment the FP8 grouped GEMM expects is preserved. The unit gate
//! `p5b_expert_cache_on_off_is_bitwise_and_hits_do_not_read` replays the same selections
//! with the cache on and off and compares the consumed bytes bit for bit.
//!
//! # Bound
//!
//! [`P5B_EXPERT_CACHE_ENV`] selects the set count (default [64]), [`P5B_EXPERT_CACHE_BYTES_ENV`]
//! an optional byte bound. The effective capacity is the smallest of: the requested set
//! count, the byte bound divided by the per-set stride, and the layer arena's own set
//! count. A zero capacity is a named refusal, never a silently disabled cache.

use crate::resident::{ExpertSlot, LayerPlan, ResidencyPlan, TensorSlot};
use crate::{Error, Result};
use std::collections::{BTreeMap, VecDeque};

/// The environment switch: `1` (default) enables the cross-step cache, `0` disables it.
pub const P5B_EXPERT_CACHE_ENV: &str = "IG_MIMO26F_P5B_LAZY_EXPERTS";

/// The environment bound: how many expert sets the cache keeps (default [64]).
pub const P5B_EXPERT_CACHE_EXPERTS_ENV: &str = "IG_MIMO26F_P5B_LAZY_CACHE_EXPERTS";

/// The optional byte bound of the cache (`stride * capacity` is what it retains).
pub const P5B_EXPERT_CACHE_BYTES_ENV: &str = "IG_MIMO26F_P5B_LAZY_CACHE_BYTES";

/// The default number of expert sets retained across decode steps.
pub const P5B_EXPERT_CACHE_EXPERTS_DEFAULT: usize = 64;

/// The default host-byte cache bound across decode steps: enough expert sets to hold a
/// full step's selection (`~600` on the shipped 78-layer/8-expert shape) without
/// retaining the whole 78-layer window.
pub const P5B_EXPERT_CACHE_HOST_EXPERTS_DEFAULT: usize = 1024;

/// The default host-byte budget: 32 GiB. The device layer arena still holds the 256-set
/// window; this is the host copy that lets a later step re-stage a selected expert
/// without a checkpoint read.
pub const P5B_EXPERT_CACHE_HOST_BYTES_DEFAULT: u64 = 32 * 1024 * 1024 * 1024;

/// The number of tensors in one expert set (gate/up/down weight + block scale).
pub const EXPERT_SET_TENSORS: usize = 6;

/// One layer's routed-expert geometry: the six within-set offsets, the aligned per-set
/// stride, and the slot names of every expert of the layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertGeometry {
    /// The layer ordinal.
    pub layer: u16,
    /// The arena byte length this geometry is bounded by.
    pub arena_bytes: usize,
    /// `rel[sub]` is the plan's own within-expert offset of sub-slot `sub`.
    pub rel: [usize; EXPERT_SET_TENSORS],
    /// `lens[sub]` is the planned byte length of sub-slot `sub`.
    pub lens: [usize; EXPERT_SET_TENSORS],
    /// The aligned distance between two consecutive expert sets.
    pub stride: usize,
    /// Per expert: the plan's six slot names, in `rel`/`lens` order.
    pub names: BTreeMap<u16, [String; EXPERT_SET_TENSORS]>,
    /// How many sets the layer arena can hold (`arena_bytes / stride`).
    pub sets_by_arena: usize,
}

impl ExpertGeometry {
    /// The set byte length (accounting, without alignment padding).
    pub fn set_bytes(&self) -> u64 {
        self.lens.iter().map(|&len| len as u64).sum()
    }

    /// The six arena slots of `expert` when it sits in cache set `set`.
    pub fn slots_at(&self, set: usize, expert: u16) -> Result<[TensorSlot; EXPERT_SET_TENSORS]> {
        let names = self.names.get(&expert).ok_or_else(|| {
            Error::new(format!(
                "expert-cache: layer {} has no routed expert {expert} in its streamed plan",
                self.layer
            ))
        })?;
        let mut out: [TensorSlot; EXPERT_SET_TENSORS] = std::array::from_fn(|_| TensorSlot {
            name: String::new(),
            off: 0,
            len: 0,
        });
        for sub in 0..EXPERT_SET_TENSORS {
            out[sub] = TensorSlot {
                name: names[sub].clone(),
                off: set * self.stride + self.rel[sub],
                len: self.lens[sub],
            };
        }
        Ok(out)
    }

    /// Derive the geometry of one layer from its `LayerPlan.streamed` enumeration.
    fn from_layer(layer: &LayerPlan, arena_bytes: usize) -> Result<Option<Self>> {
        let Some(first) = layer.streamed.first() else {
            return Ok(None);
        };
        if layer.streamed.len() == 1 {
            return Err(Error::new(format!(
                "expert-cache: layer {} has a single routed expert; the cross-step cache needs \
                 at least two sets to derive the layer's aligned stride",
                layer.layer
            )));
        }
        let base = first.proj[0].off;
        if first.proj.iter().any(|s| s.off < base) {
            return Err(Error::new(format!(
                "expert-cache: layer {} expert {} has a sub-slot before the set base",
                layer.layer, first.expert
            )));
        }
        let mut rel = [0usize; EXPERT_SET_TENSORS];
        let mut lens = [0usize; EXPERT_SET_TENSORS];
        for sub in 0..EXPERT_SET_TENSORS {
            rel[sub] = first.proj[sub].off - base;
            lens[sub] = first.proj[sub].len;
        }
        let second = layer
            .streamed
            .get(1)
            .ok_or_else(|| Error::new("expert-cache: missing the second expert set"))?;
        let stride = second.proj[0].off.checked_sub(base).ok_or_else(|| {
            Error::new(format!(
                "expert-cache: layer {} expert order is not ascending",
                layer.layer
            ))
        })?;
        if stride == 0 {
            return Err(Error::new(format!(
                "expert-cache: layer {} expert stride is zero",
                layer.layer
            )));
        }
        let mut names = BTreeMap::new();
        for (index, slot) in layer.streamed.iter().enumerate() {
            let slot_base = slot.proj[0].off;
            if slot.proj.iter().any(|s| s.off < slot_base) {
                return Err(Error::new(format!(
                    "expert-cache: layer {} expert {} has a sub-slot before the set base",
                    layer.layer, slot.expert
                )));
            }
            let mut slot_names: [String; EXPERT_SET_TENSORS] =
                std::array::from_fn(|_| String::new());
            for sub in 0..EXPERT_SET_TENSORS {
                if slot.proj[sub].off - slot_base != rel[sub]
                    || slot.proj[sub].len != lens[sub]
                {
                    return Err(Error::new(format!(
                        "expert-cache: layer {} expert {} does not share the layer's expert \
                         layout (sub {sub}), so one set stride cannot address it",
                        layer.layer, slot.expert
                    )));
                }
                slot_names[sub] = slot.proj[sub].name.clone();
            }
            // Every expert must sit exactly one stride after the previous one; the plan
            // builds the streamed window expert-major, so a gap means a different layout
            // and the cache would address the wrong bytes.
            let want = base + index * stride;
            if slot_base != want {
                return Err(Error::new(format!(
                    "expert-cache: layer {} expert {} is at offset {}, expected {want} under \
                     the layer's uniform {stride}-byte set stride",
                    layer.layer, slot.expert, slot_base
                )));
            }
            names.insert(slot.expert, slot_names);
        }
        let sets_by_arena = arena_bytes / stride;
        if sets_by_arena == 0 {
            return Err(Error::new(format!(
                "expert-cache: layer {} set stride {stride} B exceeds the {arena_bytes}-byte \
                 streamed arena, so no expert set can be cached",
                layer.layer
            )));
        }
        Ok(Some(Self {
            layer: layer.layer,
            arena_bytes,
            rel,
            lens,
            stride,
            names,
            sets_by_arena,
        }))
    }
}

/// A cached expert's location: which cache set holds it and the six arena slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertLocation {
    pub layer: u16,
    pub expert: u16,
    pub set: usize,
    pub slots: [TensorSlot; EXPERT_SET_TENSORS],
}

/// A lookup miss: the caller must read and stage these slots, then [`ExpertWindowCache::commit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertMiss {
    pub location: ExpertLocation,
    /// The plan's requested `(name, len)` pairs, in set order.
    pub reqs: Vec<(String, usize)>,
}

/// One lookup result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExpertLookup {
    /// The set is in the device layer arena: no read, no upload.
    Hit(ExpertLocation),
    /// The set is retained on the host but not in the current device set: no read, but
    /// the bytes must be staged again (the same ring entrance, a different set).
    HostHit(ExpertMiss, Vec<Vec<u8>>),
    /// Neither resident: read through the host entrance and stage.
    Miss(ExpertMiss),
}

/// Why a miss did not commit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertCacheStats {
    /// The host-byte tier's retained-set capacity (the cross-step bound).
    pub capacity: usize,
    /// The device layer arena's set capacity (one window, at most 256 sets).
    pub device_capacity: usize,
    pub experts_resident: usize,
    pub hits: u64,
    pub misses: u64,
    pub bytes_read: u64,
    pub bytes_saved: u64,
    pub set_bytes: u64,
    pub stride: u64,
    pub enabled: bool,
}

impl ExpertCacheStats {
    /// The evidence suffix both arm lines and the phase line carry.
    pub fn fields(&self) -> String {
        format!(
            "cache={} experts_resident={} cache_capacity={} cache_device_sets={} hits={} \
             misses={} bytes_read={} bytes_saved={} cache_bytes={} cache_stride={}",
            if self.enabled { "on" } else { "off" },
            self.experts_resident,
            self.capacity,
            self.device_capacity,
            self.hits,
            self.misses,
            self.bytes_read,
            self.bytes_saved,
            self.set_bytes.saturating_mul(self.experts_resident as u64),
            self.stride
        )
    }
}

/// The bounded cross-step cache.
///
/// Two tiers, one weight source: the **device** tier is the caller's streamed layer
/// arena (`set * stride + rel`), and the **host** tier is a bounded byte cache of the
/// selected sets. A device hit needs neither a read nor an upload; a host hit needs no
/// checkpoint read but is staged again through the caller's ring; a miss reads through
/// the caller's `HostBytes::bytes_for_many` entrance. No second weight arena is created,
/// so the "one streamed weight source" rule still holds.
#[derive(Debug)]
pub struct ExpertWindowCache {
    geometry: BTreeMap<u16, ExpertGeometry>,
    capacity: usize,
    requested_capacity: usize,
    byte_budget: Option<u64>,
    order: VecDeque<(u16, u16)>,
    set_of: BTreeMap<(u16, u16), usize>,
    hits: u64,
    misses: u64,
    bytes_read: u64,
    bytes_saved: u64,
    host: BTreeMap<(u16, u16), Vec<Vec<u8>>>,
    host_order: VecDeque<(u16, u16)>,
    host_bytes: u64,
    host_capacity: usize,
    host_byte_budget: u64,
}

impl ExpertWindowCache {
    /// Build the cache for `plan`, bounded by `max_experts` sets and the layer arena.
    ///
    /// A plan with no streamed layer or a zero `max_experts` is a named refusal: the
    /// cache is enabled only when there is something to cache.
    pub fn from_plan(plan: &ResidencyPlan, max_experts: usize) -> Result<Self> {
        Self::from_plan_with_budget(plan, max_experts, None)
    }

    /// As [`Self::from_plan`], with an optional retained-byte bound.
    pub fn from_plan_with_budget(
        plan: &ResidencyPlan,
        max_experts: usize,
        byte_budget: Option<u64>,
    ) -> Result<Self> {
        if max_experts == 0 {
            return Err(Error::new(
                "expert-cache: capacity 0 would disable the cache silently; use cache=off \
                 explicitly or a non-zero set count",
            ));
        }
        let arena_bytes = usize::try_from(plan.streamed_arena_bytes).map_err(|_| {
            Error::new("expert-cache: the streamed arena length does not fit usize")
        })?;
        let mut geometry = BTreeMap::new();
        let mut min_sets = usize::MAX;
        let mut max_stride = 0usize;
        for layer in &plan.layers {
            if let Some(g) = ExpertGeometry::from_layer(layer, arena_bytes)? {
                min_sets = min_sets.min(g.sets_by_arena);
                max_stride = max_stride.max(g.stride);
                geometry.insert(g.layer, g);
            }
        }
        if geometry.is_empty() {
            return Err(Error::new(
                "expert-cache: the residency plan has no streamed routed-expert layer, so there \
                 is no expert window to cache",
            ));
        }
        let mut capacity = max_experts.min(min_sets);
        if let Some(bytes) = byte_budget {
            if bytes == 0 {
                return Err(Error::new(
                    "expert-cache: the byte budget is 0, which would disable the cache silently",
                ));
            }
            let by_bytes = usize::try_from(bytes / max_stride.max(1) as u64).unwrap_or(usize::MAX);
            capacity = capacity.min(by_bytes.max(1));
        }
        if capacity == 0 {
            return Err(Error::new(
                "expert-cache: the streamed arena is smaller than one expert set, so no set can \
                 be cached",
            ));
        }
        Ok(Self {
            geometry,
            capacity,
            requested_capacity: max_experts,
            byte_budget,
            order: VecDeque::new(),
            set_of: BTreeMap::new(),
            hits: 0,
            misses: 0,
            bytes_read: 0,
            bytes_saved: 0,
            host: BTreeMap::new(),
            host_order: VecDeque::new(),
            host_bytes: 0,
            host_capacity: max_experts,
            host_byte_budget: u64::MAX,
        })
    }

    /// Build the cache from its environment switches.
    ///
    /// `Ok(None)` means the cache is explicitly off (`IG_MIMO26F_P5B_LAZY_EXPERTS=0`); an
    /// unparsable value is a named refusal, never a silent fallback.
    pub fn from_env(plan: &ResidencyPlan) -> Result<Option<Self>> {
        match std::env::var(P5B_EXPERT_CACHE_ENV) {
            Ok(raw) if matches!(raw.trim(), "0" | "off" | "false") => return Ok(None),
            Ok(raw) if !raw.trim().is_empty() && !matches!(raw.trim(), "1" | "on" | "true") => {
                return Err(Error::new(format!(
                    "expert-cache: unknown {P5B_EXPERT_CACHE_ENV} value '{raw}'; expected 1/on \
                     or 0/off"
                )))
            }
            _ => {}
        }
        let max_experts = match std::env::var(P5B_EXPERT_CACHE_EXPERTS_ENV) {
            Ok(raw) if raw.trim().is_empty() => P5B_EXPERT_CACHE_EXPERTS_DEFAULT,
            Ok(raw) => raw.trim().parse::<usize>().map_err(|_| {
                Error::new(format!(
                    "expert-cache: {P5B_EXPERT_CACHE_EXPERTS_ENV}='{raw}' is not a set count"
                ))
            })?,
            Err(_) => P5B_EXPERT_CACHE_EXPERTS_DEFAULT,
        };
        let budget = match std::env::var(P5B_EXPERT_CACHE_BYTES_ENV) {
            Ok(raw) if raw.trim().is_empty() => None,
            Ok(raw) => Some(raw.trim().parse::<u64>().map_err(|_| {
                Error::new(format!(
                    "expert-cache: {P5B_EXPERT_CACHE_BYTES_ENV}='{raw}' is not a byte count"
                ))
            })?),
            Err(_) => None,
        };
        let mut cache = Self::from_plan_with_budget(plan, max_experts, budget)?;
        cache.host_capacity = P5B_EXPERT_CACHE_HOST_EXPERTS_DEFAULT;
        cache.host_byte_budget = match std::env::var(P5B_EXPERT_CACHE_BYTES_ENV) {
            Ok(raw) if !raw.trim().is_empty() => raw.trim().parse::<u64>().map_err(|_| {
                Error::new(format!(
                    "expert-cache: {P5B_EXPERT_CACHE_BYTES_ENV}='{raw}' is not a byte count"
                ))
            })?,
            _ => P5B_EXPERT_CACHE_HOST_BYTES_DEFAULT,
        };
        Ok(Some(cache))
    }

    /// The effective capacity in expert sets.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The requested capacity, before the arena/byte bound.
    pub fn requested_capacity(&self) -> usize {
        self.requested_capacity
    }

    /// The optional retained-byte bound.
    pub fn byte_budget(&self) -> Option<u64> {
        self.byte_budget
    }

    /// Whether `(layer, expert)` is resident right now.
    pub fn holds(&self, layer: u16, expert: u16) -> bool {
        self.set_of.contains_key(&(layer, expert))
    }

    fn geometry_of(&self, layer: u16) -> Result<&ExpertGeometry> {
        self.geometry.get(&layer).ok_or_else(|| {
            Error::new(format!(
                "expert-cache: layer {layer} has no routed-expert geometry in the plan; the \
                 cache holds only the plan's streamed expert families"
            ))
        })
    }

    /// The set a miss would fill: a free set, else the least-recently-used one. This is a
    /// pure read; the maps change only in [`Self::commit`], so a failed read cannot evict
    /// a still-resident expert.
    fn candidate_set(&self) -> usize {
        let used: std::collections::BTreeSet<usize> = self.set_of.values().copied().collect();
        for set in 0..self.capacity {
            if !used.contains(&set) {
                return set;
            }
        }
        let evict = *self
            .order
            .front()
            .expect("a full cache has an LRU entry");
        self.set_of[&evict]
    }

    /// Look one expert up, refreshing the LRU order on a hit.
    pub fn lookup(&mut self, layer: u16, expert: u16) -> Result<ExpertLookup> {
        let resident = {
            let geometry = self.geometry_of(layer)?;
            if !geometry.names.contains_key(&expert) {
                return Err(Error::new(format!(
                    "expert-cache: layer {layer} has no routed expert {expert} in the plan's \
                     streamed family ({} experts)",
                    geometry.names.len()
                )));
            }
            self.set_of
                .get(&(layer, expert))
                .copied()
                .map(|set| (set, geometry.set_bytes()))
        };
        if let Some((set, set_bytes)) = resident {
            self.hits += 1;
            self.bytes_saved = self.bytes_saved.saturating_add(set_bytes);
            if let Some(pos) = self.order.iter().position(|&k| k == (layer, expert)) {
                self.order.remove(pos);
            }
            self.order.push_back((layer, expert));
            let slots = self.geometry_of(layer)?.slots_at(set, expert)?;
            return Ok(ExpertLookup::Hit(ExpertLocation {
                layer,
                expert,
                set,
                slots,
            }));
        }
        let set = self.candidate_set();
        let slots = self.geometry_of(layer)?.slots_at(set, expert)?;
        let reqs: Vec<(String, usize)> = slots.iter().map(|s| (s.name.clone(), s.len)).collect();
        let location = ExpertLocation {
            layer,
            expert,
            set,
            slots,
        };
        let miss = ExpertMiss { location, reqs };
        if let Some(bytes) = self.host.get(&(layer, expert)).cloned() {
            if let Some(pos) = self.host_order.iter().position(|&k| k == (layer, expert)) {
                self.host_order.remove(pos);
            }
            self.host_order.push_back((layer, expert));
            return Ok(ExpertLookup::HostHit(miss, bytes));
        }
        Ok(ExpertLookup::Miss(miss))
    }

    /// Store the host bytes of one set, evicting the host LRU until the set and byte
    /// bounds hold. The device set is not touched here.
    fn store_host(&mut self, key: (u16, u16), bytes: Vec<Vec<u8>>) {
        let len: u64 = bytes.iter().map(|b| b.len() as u64).sum();
        if let Some(old) = self.host.remove(&key) {
            self.host_bytes = self
                .host_bytes
                .saturating_sub(old.iter().map(|b| b.len() as u64).sum::<u64>());
            if let Some(pos) = self.host_order.iter().position(|&k| k == key) {
                self.host_order.remove(pos);
            }
        }
        while (self.host.len() >= self.host_capacity
            || self.host_bytes.saturating_add(len) > self.host_byte_budget)
            && !self.host_order.is_empty()
        {
            let evict = self.host_order.pop_front().expect("non-empty");
            if let Some(old) = self.host.remove(&evict) {
                self.host_bytes = self
                    .host_bytes
                    .saturating_sub(old.iter().map(|b| b.len() as u64).sum::<u64>());
            }
        }
        self.host_bytes = self.host_bytes.saturating_add(len);
        self.host.insert(key, bytes);
        self.host_order.push_back(key);
    }

    /// Insert a staged set into the device arena's LRU, evicting the oldest set if full.
    fn insert_device_set(&mut self, miss: &ExpertMiss) -> Result<()> {
        let key = (miss.location.layer, miss.location.expert);
        let set = miss.location.set;
        if set >= self.capacity {
            return Err(Error::new(format!(
                "expert-cache: cache set {set} is outside the {}-set capacity",
                self.capacity
            )));
        }
        if let Some((&evicted, _)) = self.set_of.iter().find(|(_, &s)| s == set) {
            self.set_of.remove(&evicted);
            if let Some(pos) = self.order.iter().position(|&k| k == evicted) {
                self.order.remove(pos);
            }
        }
        self.set_of.insert(key, set);
        self.order.push_back(key);
        Ok(())
    }

    /// Commit a staged miss: evict the LRU expert if the set was full, insert this one,
    /// and account the bytes just read.
    pub fn commit(&mut self, miss: &ExpertMiss, bytes_read: u64) -> Result<()> {
        let key = (miss.location.layer, miss.location.expert);
        if self.set_of.contains_key(&key) {
            return Err(Error::new(format!(
                "expert-cache: layer {} expert {} was committed twice; one expert set has \
                 exactly one cache position",
                key.0, key.1
            )));
        }
        self.insert_device_set(miss)?;
        self.misses += 1;
        self.bytes_read = self.bytes_read.saturating_add(bytes_read);
        Ok(())
    }

    /// Commit a host hit: stage it into a device set without counting a read, and count
    /// the set as a cache hit (its bytes were not re-read).
    fn commit_host_hit(&mut self, miss: &ExpertMiss, bytes: &[Vec<u8>]) -> Result<()> {
        let key = (miss.location.layer, miss.location.expert);
        self.insert_device_set(miss)?;
        self.hits += 1;
        let set_bytes = self
            .geometry_of(key.0)?
            .set_bytes();
        self.bytes_saved = self.bytes_saved.saturating_add(set_bytes);
        self.store_host(key, bytes.to_vec());
        Ok(())
    }

    /// Every currently cached slot, for registering the layer arena's slot table. The
    /// names are the plan's own names, so the kernels' `streamed_view` lookup is unchanged.
    pub fn registered_slots(&self) -> Result<Vec<TensorSlot>> {
        let mut out = Vec::with_capacity(self.set_of.len() * EXPERT_SET_TENSORS);
        for (&(layer, expert), &set) in &self.set_of {
            let geometry = self.geometry_of(layer)?;
            out.extend(geometry.slots_at(set, expert)?);
        }
        Ok(out)
    }

    /// Read and stage every selected expert that is not resident, in selection order.
    ///
    /// `read` is the caller's one host byte entrance (`HostBytes::bytes_for_many`), and
    /// `stage` is the caller's one arena entrance (`UploadRing::submit`, which carries the
    /// [`crate::forward_device::StageLease`]). A hit calls neither, so the second decode
    /// step's read count is at most the first step's.
    pub fn ensure_selected<F, S>(
        &mut self,
        layer: u16,
        selected: &[u16],
        mut read: F,
        mut stage: S,
    ) -> Result<Vec<ExpertLocation>>
    where
        F: FnMut(&[(String, usize)]) -> Result<Vec<Vec<u8>>>,
        S: FnMut(&ExpertLocation, &[Vec<u8>]) -> Result<()>,
    {
        let mut out = Vec::with_capacity(selected.len());
        for &expert in selected {
            match self.lookup(layer, expert)? {
                ExpertLookup::Hit(location) => out.push(location),
                ExpertLookup::HostHit(miss, bytes) => {
                    stage(&miss.location, &bytes)?;
                    self.commit_host_hit(&miss, &bytes)?;
                    out.push(miss.location);
                }
                ExpertLookup::Miss(miss) => {
                    let bytes = read(&miss.reqs)?;
                    if bytes.len() != miss.reqs.len() {
                        return Err(Error::new(format!(
                            "expert-cache: layer {layer} expert {expert} asked for {} tensor(s) \
                             and the host entrance returned {}",
                            miss.reqs.len(),
                            bytes.len()
                        )));
                    }
                    let mut read_bytes = 0u64;
                    for ((name, len), raw) in miss.reqs.iter().zip(bytes.iter()) {
                        if raw.len() != *len {
                            return Err(Error::new(format!(
                                "expert-cache: {name} read {} B, the plan slot is {len} B; a \
                                 short or long tensor is refused rather than truncated",
                                raw.len()
                            )));
                        }
                        read_bytes += raw.len() as u64;
                    }
                    stage(&miss.location, &bytes)?;
                    self.store_host((layer, expert), bytes.clone());
                    self.commit(&miss, read_bytes)?;
                    out.push(miss.location);
                }
            }
        }
        Ok(out)
    }

    /// The evidence counters.
    pub fn stats(&self) -> ExpertCacheStats {
        let (set_bytes, stride) = self
            .geometry
            .values()
            .next()
            .map(|g| (g.set_bytes(), g.stride as u64))
            .unwrap_or((0, 0));
        ExpertCacheStats {
            capacity: self.host_capacity,
            device_capacity: self.capacity,
            experts_resident: self.host.len(),
            hits: self.hits,
            misses: self.misses,
            bytes_read: self.bytes_read,
            bytes_saved: self.bytes_saved,
            set_bytes,
            stride,
            enabled: true,
        }
    }

    /// The named line (`mimo26f-p5b-expert-cache detail=...`).
    pub fn line(&self) -> String {
        format!(
            "mimo26f-p5b-expert-cache detail={} capacity_requested={} cache_bytes_retained={}",
            self.stats().fields(),
            self.requested_capacity,
            self.stats().set_bytes.saturating_mul(self.set_of.len() as u64)
        )
    }
}

/// The disabled-cache statistics (`cache=off`), so both arms can print the same fields.
pub fn disabled_stats() -> ExpertCacheStats {
    ExpertCacheStats::default()
}

/// Fill a plan slot table from a synthetic layer: test-only helper exported so the
/// integration gate can build the same geometry the real plan builds.
#[doc(hidden)]
pub fn synthetic_layer(layer: u16, experts: u16, stride: usize, lens: &[usize; 6]) -> LayerPlan {
    let mut streamed = Vec::new();
    for expert in 0..experts {
        let base = expert as usize * stride;
        let mut proj: [TensorSlot; 6] = std::array::from_fn(|_| TensorSlot {
            name: String::new(),
            off: 0,
            len: 0,
        });
        let mut off = base;
        for (sub, &len) in lens.iter().enumerate() {
            proj[sub] = TensorSlot {
                name: format!("model.layers.{layer}.mlp.experts.{expert}.t{sub}"),
                off,
                len,
            };
            off += len;
        }
        streamed.push(ExpertSlot { expert, proj });
    }
    let streamed_bytes = streamed
        .iter()
        .flat_map(|e| e.proj.iter())
        .map(|s| s.len as u64)
        .sum();
    LayerPlan {
        layer,
        resident: Vec::new(),
        streamed,
        streamed_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::BTreeMap as Map;

    const LENS: [usize; 6] = [64, 16, 64, 16, 64, 16];
    const STRIDE: usize = 4096;

    fn plan(layer: u16, experts: u16) -> ResidencyPlan {
        let layer = synthetic_layer(layer, experts, STRIDE, &LENS);
        ResidencyPlan {
            layers: vec![layer],
            resident_bytes: 0,
            streamed_peak_bytes: experts as u64 * LENS.iter().sum::<usize>() as u64,
            streamed_bytes: experts as u64 * LENS.iter().sum::<usize>() as u64,
            resident_arena_bytes: 0,
            streamed_arena_bytes: experts as u64 * STRIDE as u64,
        }
    }

    /// A deterministic byte table and the two counted entrances.
    struct Fixture {
        bytes: Map<String, Vec<u8>>,
        arena: Map<String, Vec<u8>>,
        reads: usize,
        read_names: Vec<String>,
        stages: usize,
        stage_slots: usize,
    }

    impl Fixture {
        fn new(plan: &ResidencyPlan) -> Self {
            let mut bytes = Map::new();
            for layer in &plan.layers {
                for expert in &layer.streamed {
                    for (sub, slot) in expert.proj.iter().enumerate() {
                        let seed = (slot.off as u8).wrapping_add((sub as u8) << 4);
                        bytes.insert(slot.name.clone(), vec![seed; slot.len]);
                    }
                }
            }
            Self {
                bytes,
                arena: Map::new(),
                reads: 0,
                read_names: Vec::new(),
                stages: 0,
                stage_slots: 0,
            }
        }

        fn read(&mut self, reqs: &[(String, usize)]) -> Result<Vec<Vec<u8>>> {
            self.reads += 1;
            let mut out = Vec::with_capacity(reqs.len());
            for (name, len) in reqs {
                self.read_names.push(name.clone());
                let raw = self
                    .bytes
                    .get(name)
                    .cloned()
                    .ok_or_else(|| Error::new(format!("fixture has no bytes for {name}")))?;
                if raw.len() != *len {
                    return Err(Error::new("fixture length mismatch"));
                }
                out.push(raw);
            }
            Ok(out)
        }

        fn stage(&mut self, slots: &[TensorSlot], bytes: &[Vec<u8>]) -> Result<()> {
            self.stages += 1;
            self.stage_slots += slots.len();
            for (slot, raw) in slots.iter().zip(bytes.iter()) {
                self.arena.insert(slot.name.clone(), raw.clone());
            }
            Ok(())
        }

        /// The bytes a consumer would see for the cached locations, in selection order.
        fn consume(&self, locations: &[ExpertLocation]) -> Vec<u8> {
            let mut out = Vec::new();
            for location in locations {
                for slot in &location.slots {
                    out.extend_from_slice(
                        self.arena
                            .get(&slot.name)
                            .unwrap_or_else(|| panic!("slot {} was not staged", slot.name)),
                    );
                }
            }
            out
        }
    }

    /// Cache-off: read every selected expert's six tensors through the same table.
    fn consume_off(fixture: &Fixture, layer: u16, selected: &[u16]) -> Vec<u8> {
        let mut out = Vec::new();
        for &expert in selected {
            for (sub, &len) in LENS.iter().enumerate() {
                let name = format!("model.layers.{layer}.mlp.experts.{expert}.t{sub}");
                let raw = fixture
                    .bytes
                    .get(&name)
                    .unwrap_or_else(|| panic!("no bytes for {name}"));
                assert_eq!(raw.len(), len);
                out.extend_from_slice(raw);
            }
        }
        out
    }

    #[test]
    fn p5b_expert_cache_on_off_is_bitwise_and_hits_do_not_read() {
        let plan = plan(3, 8);
        let mut cache = ExpertWindowCache::from_plan(&plan, 5).expect("the cache");
        let fixture = RefCell::new(Fixture::new(&plan));
        let steps: [&[u16]; 3] = [
            &[1, 4, 6, 7],
            &[1, 4, 6, 7], // identical selection: every set must hit
            &[1, 2, 4, 6], // one new expert: exactly one miss
        ];
        let mut off = Vec::new();
        let mut on = Vec::new();
        for (step, selected) in steps.iter().enumerate() {
            off.push(consume_off(&fixture.borrow(), 3, selected));
            let reads_before = fixture.borrow().reads;
            let stages_before = fixture.borrow().stages;
            let locations = cache
                .ensure_selected(
                    3,
                    selected,
                    |reqs| fixture.borrow_mut().read(reqs),
                    |location, bytes| fixture.borrow_mut().stage(&location.slots, bytes),
                )
                .expect("the cache fills");
            on.push(fixture.borrow().consume(&locations));
            if step == 1 {
                assert_eq!(
                    fixture.borrow().reads,
                    reads_before,
                    "an identical selection must not read again"
                );
                assert_eq!(
                    fixture.borrow().stages,
                    stages_before,
                    "an identical selection must not stage again"
                );
            }
            if step == 2 {
                assert_eq!(
                    fixture.borrow().reads - reads_before,
                    1,
                    "one newly selected expert is exactly one read"
                );
                assert_eq!(fixture.borrow().stages - stages_before, 1);
            }
        }
        for (step, (a, b)) in off.iter().zip(on.iter()).enumerate() {
            assert_eq!(a, b, "step {step}: cache-on bytes must equal cache-off bytes");
        }
        let stats = cache.stats();
        assert_eq!(stats.capacity, 5);
        assert_eq!(stats.experts_resident, 5, "four first-step experts + expert 2");
        assert_eq!(stats.misses, 5);
        assert_eq!(stats.hits, 4 + 3, "step 2's four + step 3's three resident");
        assert_eq!(
            stats.bytes_saved,
            stats.hits * stats.set_bytes,
            "every hit's whole set is a saved read"
        );
        assert_eq!(
            fixture.borrow().reads,
            5,
            "one read per expert set, not per tensor"
        );
        println!(
            "p5b-expert-cache-bitwise OK steps=3 cache=on/off bytes_identical=yes \
             experts_resident={} hits={} misses={} bytes_read={} bytes_saved={}",
            stats.experts_resident, stats.hits, stats.misses, stats.bytes_read, stats.bytes_saved
        );
    }

    #[test]
    fn p5b_expert_cache_is_bounded_and_evicts_lru() {
        let plan = plan(5, 8);
        let mut cache = ExpertWindowCache::from_plan(&plan, 2).expect("the cache");
        cache.host_capacity = 8;
        cache.host_byte_budget = u64::MAX;
        let fixture = RefCell::new(Fixture::new(&plan));
        for expert in [0u16, 1, 2] {
            cache
                .ensure_selected(
                    5,
                    &[expert],
                    |reqs| fixture.borrow_mut().read(reqs),
                    |location, bytes| fixture.borrow_mut().stage(&location.slots, bytes),
                )
                .expect("fills");
        }
        assert!(
            !cache.holds(5, 0),
            "the least-recently-used set must be evicted"
        );
        assert!(cache.holds(5, 1) && cache.holds(5, 2));
        assert_eq!(cache.registered_slots().expect("slots").len(), 2 * 6);
        // The evicted expert is still retained on the host, so the next step re-stages
        // it without a checkpoint read: the cross-step hit the budget projection needs.
        let before_reads = fixture.borrow().reads;
        let before_stages = fixture.borrow().stages;
        let before_hits = cache.stats().hits;
        cache
            .ensure_selected(
                5,
                &[0],
                |reqs| fixture.borrow_mut().read(reqs),
                |location, bytes| fixture.borrow_mut().stage(&location.slots, bytes),
            )
            .expect("host re-stage");
        assert_eq!(
            fixture.borrow().reads,
            before_reads,
            "a host-resident set must not be re-read"
        );
        assert_eq!(
            fixture.borrow().stages,
            before_stages + 1,
            "a host-resident set is staged through the same arena entrance"
        );
        assert_eq!(cache.stats().hits, before_hits + 1);
        assert!(cache.holds(5, 0));
        println!(
            "p5b-expert-cache-bound OK capacity={} resident={} lru_evicted=yes \
             host_hit_no_read=yes",
            cache.capacity(),
            cache.stats().experts_resident
        );
    }

    #[test]
    fn p5b_expert_cache_refuses_bad_geometry_and_short_reads() {
        let plan = plan(7, 8);
        let err = ExpertWindowCache::from_plan(&plan, 0).expect_err("zero capacity");
        assert!(err.message().contains("capacity 0"), "{err}");
        let mut cache = ExpertWindowCache::from_plan(&plan, 2).expect("the cache");
        let err = cache.lookup(7, 99).expect_err("unknown expert");
        assert!(err.message().contains("no routed expert 99"), "{err}");
        let err = cache.lookup(9, 0).expect_err("unknown layer");
        assert!(err.message().contains("no routed-expert geometry"), "{err}");
        let fixture = RefCell::new(Fixture::new(&plan));
        let err = cache
            .ensure_selected(
                7,
                &[0],
                |reqs| {
                    let mut out = fixture.borrow_mut().read(reqs)?;
                    out[0].pop();
                    Ok(out)
                },
                |location, bytes| fixture.borrow_mut().stage(&location.slots, bytes),
            )
            .expect_err("a short read is refused");
        assert!(err.message().contains("short or long tensor"), "{err}");
        assert!(
            !cache.holds(7, 0),
            "a refused read must not commit a cache position"
        );
        println!("p5b-expert-cache-refusals OK zero_capacity=refused unknown=refused short_read=refused");
    }

    #[test]
    fn p5b_expert_cache_byte_budget_bounds_the_retained_sets() {
        let plan = plan(11, 8);
        // Two sets fit in 2 * stride; ask for eight but retain two.
        let cache = ExpertWindowCache::from_plan_with_budget(&plan, 8, Some(2 * STRIDE as u64))
            .expect("the byte-bounded cache");
        assert_eq!(cache.capacity(), 2);
        assert_eq!(cache.byte_budget(), Some(2 * STRIDE as u64));
        println!(
            "p5b-expert-cache-budget OK requested=8 byte_budget={} capacity={}",
            cache.byte_budget().unwrap_or(0),
            cache.capacity()
        );
    }
}
