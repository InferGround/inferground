//! Cross-step weight residency for the **host** decode path ("lane slimming").
//!
//! `forward.rs::forward_layer_batch_host` used to call `Model::read_layer_without_experts`
//! once per layer and `Model::read_experts` once per router selection, on **every** decode
//! step. The 78-layer host decode therefore re-opened the checkpoint shards and re-read the
//! same attention/indexer/norm/router/shared-expert tensors (and the routed experts the
//! router happened to select) from disk on every call. That is the leg measured at ~132 s
//! per step and 732.7 s for one host-reference walk, and it is the silent
//! region between `leg=stage` and `leg=ops` in the `e5-mtp` lane.
//!
//! This module is the host twin of the residency machinery the **device** path already has:
//! [`crate::expert_cache`]'s bounded cross-step cache and `forward_device.rs`'s lazy expert
//! fill. Those are device-only by construction -- they are addressed through the layer
//! arena's slot table and filled through the upload ring -- so the host path, which has no
//! arena and consumes raw `LayerBytes` directly, could not use them. What it can reuse is
//! the same **policy**: a bounded byte cache whose misses are the only checkpoint reads.
//!
//! # What is retained
//!
//! * one [`LayerBytes`] per trunk layer, holding exactly the non-expert tensors
//!   `Model::read_layer_without_experts` returns (attention projections, norms, indexer,
//!   router gate/bias, the shared expert or the dense MLP) -- the same set the device path
//!   keeps resident;
//! * one [`LayerBytes`] per `(layer, routed expert)` actually selected by the router, the
//!   same granularity as the device expert cache's `(layer, expert)` sets.
//!
//! A hit returns the **same** `Arc<LayerBytes>` a miss produced, so no byte is copied and
//! no value can move: this cache changes *when* a tensor is read, never its bytes.
//!
//! # Bound, eviction and refusal
//!
//! [`E5_RESIDENCY_BYTES_ENV`] is a hard byte budget (default
//! [`E5_RESIDENCY_BYTES_DEFAULT`]). Layers are **pinned**: they are what every step reads,
//! so dropping one would reintroduce the per-step per-layer read this change removes. The
//! routed experts are a bounded LRU inside the remaining bytes; an eviction is explicit
//! (counted in [`ResidencyStats::expert_evictions`] and on the witness line), never a
//! hidden side effect. A miss that cannot fit even after all expert sets were evicted is a
//! **named refusal** -- the cache never silently falls back to re-reading on every step.
//! `IG_MIMO26F_E5_RESIDENCY=0` is the explicit, documented way to run without the cache.
//!
//! # Witness
//!
//! [`ResidencyStats::witness_line`] is the flushed
//! `mimo26f-e5-residency detail layers_resident=... experts_resident=... bytes=...
//! budget_bytes=... reads_total=... bytes_total=... evictions=...` line the `e5-mtp`
//! producer emits after the host decode. `reads_total` counts checkpoint **tensor** reads issued by this
//! cache (each weight and each block-scale sibling is one read), so a second identical
//! decode adds zero.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use crate::weights::TensorRole;
use crate::{Error, LayerBytes, Model, Result};

/// The switch: `1` (default) retains layer/expert bytes across steps, `0` disables.
pub const E5_RESIDENCY_ENV: &str = "IG_MIMO26F_E5_RESIDENCY";

/// The byte budget of the retained bytes.
pub const E5_RESIDENCY_BYTES_ENV: &str = "IG_MIMO26F_E5_RESIDENCY_BYTES";

/// The default budget: 40 GiB.
///
/// One 78-layer decode retains 36.77 GiB (the plan's own accounting: 16.83 GB of
/// non-expert layer tensors + 22.65 GB of routed experts), so a 40 GiB bound holds the
/// first walk with ~3.5 GB to spare. It is deliberately **below** the node's documented
/// host-RAM ceiling ("available host RAM < ~44 GiB"): a larger budget would
/// let the process be OOM-killed before it could emit the named refusal, which is the one
/// failure mode this bound exists to prevent. A machine with more RAM can raise
/// [`E5_RESIDENCY_BYTES_ENV`] explicitly; a second decode whose experts do not recur will
/// then fit too.
pub const E5_RESIDENCY_BYTES_DEFAULT: u64 = 40 * 1024 * 1024 * 1024;

/// The witness prefix the producer flushes.
pub const E5_RESIDENCY_WITNESS: &str = "mimo26f-e5-residency";

/// One snapshot of the cache state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidencyStats {
    pub layers_resident: usize,
    pub experts_resident: usize,
    /// Bytes retained in the cache right now.
    pub bytes: u64,
    pub budget_bytes: u64,
    /// Checkpoint tensor reads issued by the cache (weight + block-scale sibling each count).
    pub reads_total: u64,
    /// Bytes those reads returned.
    pub bytes_total: u64,
    pub layer_hits: u64,
    pub expert_hits: u64,
    /// Misses that had to read (one per resident layer/expert).
    pub layer_misses: u64,
    pub expert_misses: u64,
    /// Routed-expert sets dropped to make room inside the byte budget (layers are pinned).
    pub expert_evictions: u64,
    /// Bytes those evicted expert sets had retained.
    pub expert_bytes_evicted: u64,
}

impl ResidencyStats {
    /// The flushed witness line, in the exact field order the `e5-mtp` lane expects.
    pub fn witness_line(&self) -> String {
        format!(
            "{E5_RESIDENCY_WITNESS} detail layers_resident={} experts_resident={} bytes={} \
             budget_bytes={} reads_total={} bytes_total={} evictions={}",
            self.layers_resident,
            self.experts_resident,
            self.bytes,
            self.budget_bytes,
            self.reads_total,
            self.bytes_total,
            self.expert_evictions,
        )
    }
}

/// The bounded cross-step host weight cache.
pub struct HostResidency {
    budget_bytes: u64,
    bytes: u64,
    reads_total: u64,
    bytes_total: u64,
    layer_hits: u64,
    expert_hits: u64,
    layer_misses: u64,
    expert_misses: u64,
    expert_evictions: u64,
    expert_bytes_evicted: u64,
    layers: BTreeMap<u16, Arc<LayerBytes>>,
    experts: BTreeMap<(u16, u16), Arc<LayerBytes>>,
    /// Expert sets in least-recently-used order. Layers are pinned; only experts move.
    expert_order: VecDeque<(u16, u16)>,
}

impl std::fmt::Debug for HostResidency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostResidency")
            .field("budget_bytes", &self.budget_bytes)
            .field("bytes", &self.bytes)
            .field("layers_resident", &self.layers.len())
            .field("experts_resident", &self.experts.len())
            .field("reads_total", &self.reads_total)
            .field("bytes_total", &self.bytes_total)
            .field("expert_evictions", &self.expert_evictions)
            .finish()
    }
}

impl HostResidency {
    /// Build the cache from the environment.
    ///
    /// `Ok(None)` means the cache is explicitly off (`IG_MIMO26F_E5_RESIDENCY=0`). An
    /// unparsable switch, a zero budget or an unparsable budget is a named refusal: a typo
    /// must not silently turn the cache off or unbounded.
    pub fn from_env() -> Result<Option<Self>> {
        match std::env::var(E5_RESIDENCY_ENV) {
            Ok(value) => {
                let value = value.trim();
                if value == "0" {
                    return Ok(None);
                }
                if value != "1" {
                    return Err(Error::new(format!(
                        "residency: {E5_RESIDENCY_ENV}={value:?} is neither 0 (off) nor 1 (on); \
                         refusing rather than guessing whether the host decode caches weights"
                    )));
                }
            }
            Err(std::env::VarError::NotPresent) => {}
            Err(e) => {
                return Err(Error::new(format!(
                    "residency: {E5_RESIDENCY_ENV} is not readable as UTF-8: {e}"
                )))
            }
        }
        let budget = match std::env::var(E5_RESIDENCY_BYTES_ENV) {
            Ok(value) => {
                let parsed = value.trim().parse::<u64>().map_err(|_| {
                    Error::new(format!(
                        "residency: {E5_RESIDENCY_BYTES_ENV}={value:?} is not a byte count; \
                         refusing rather than guessing a budget"
                    ))
                })?;
                parsed
            }
            Err(std::env::VarError::NotPresent) => E5_RESIDENCY_BYTES_DEFAULT,
            Err(e) => {
                return Err(Error::new(format!(
                    "residency: {E5_RESIDENCY_BYTES_ENV} is not readable as UTF-8: {e}"
                )))
            }
        };
        Self::with_budget(budget).map(Some)
    }

    /// A cache with an explicit byte budget. A zero budget is a named refusal.
    pub fn with_budget(budget_bytes: u64) -> Result<Self> {
        if budget_bytes == 0 {
            return Err(Error::new(format!(
                "residency: a byte budget of 0 would disable the cache silently; set \
                 {E5_RESIDENCY_ENV}=0 to disable it explicitly"
            )));
        }
        Ok(Self {
            budget_bytes,
            bytes: 0,
            reads_total: 0,
            bytes_total: 0,
            layer_hits: 0,
            expert_hits: 0,
            layer_misses: 0,
            expert_misses: 0,
            expert_evictions: 0,
            expert_bytes_evicted: 0,
            layers: BTreeMap::new(),
            experts: BTreeMap::new(),
            expert_order: VecDeque::new(),
        })
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub fn stats(&self) -> ResidencyStats {
        ResidencyStats {
            layers_resident: self.layers.len(),
            experts_resident: self.experts.len(),
            bytes: self.bytes,
            budget_bytes: self.budget_bytes,
            reads_total: self.reads_total,
            bytes_total: self.bytes_total,
            layer_hits: self.layer_hits,
            expert_hits: self.expert_hits,
            layer_misses: self.layer_misses,
            expert_misses: self.expert_misses,
            expert_evictions: self.expert_evictions,
            expert_bytes_evicted: self.expert_bytes_evicted,
        }
    }

    /// One layer's non-expert bytes: a cached hit, or the one read that populates it.
    pub fn layer_bytes(&mut self, model: &Model, layer: u16) -> Result<Arc<LayerBytes>> {
        if let Some(hit) = self.layers.get(&layer) {
            self.layer_hits = self.layer_hits.saturating_add(1);
            return Ok(Arc::clone(hit));
        }
        let entries: Vec<&crate::weights::PlanEntry> = model
            .layer_entries(layer)?
            .into_iter()
            .filter(|e| !matches!(e.role, TensorRole::Fp8Expert { .. }))
            .collect();
        let planned: u64 = entries.iter().map(|e| e.resident_bytes()).sum();
        let what = format!("layer {layer}'s non-expert tensors");
        self.check_budget(&what, planned)?;
        let bytes = model.read_layer_without_experts(layer)?;
        self.account(&what, &bytes)?;
        self.layer_misses = self.layer_misses.saturating_add(1);
        let arc = Arc::new(bytes);
        self.layers.insert(layer, Arc::clone(&arc));
        Ok(arc)
    }

    /// One routed expert's bytes: a cached hit, or the one read that populates it.
    ///
    /// Layers are pinned, so only expert sets can be dropped. When the new set does not fit,
    /// the least-recently-used expert sets are evicted **explicitly** (counted in
    /// [`ResidencyStats::expert_evictions`], never silent); the cache refuses by name only
    /// when even the layers plus the one expert set cannot fit, because that is the smallest
    /// unit the current layer needs.
    pub fn expert_bytes(
        &mut self,
        model: &Model,
        layer: u16,
        expert: u16,
    ) -> Result<Arc<LayerBytes>> {
        let key = (layer, expert);
        if let Some(hit) = self.experts.get(&key) {
            self.expert_hits = self.expert_hits.saturating_add(1);
            let arc = Arc::clone(hit);
            // Move the hit to the back (most recently used).
            if let Some(pos) = self.expert_order.iter().position(|k| *k == key) {
                self.expert_order.remove(pos);
            }
            self.expert_order.push_back(key);
            return Ok(arc);
        }
        let entries = model.expert_entries(layer, expert)?;
        let planned: u64 = entries.iter().map(|e| e.resident_bytes()).sum();
        let what = format!("layer {layer}'s routed expert {expert}");
        self.make_room_for_expert(&what, planned)?;
        let bytes = model.read_experts(layer, &[expert])?;
        self.account(&what, &bytes)?;
        self.expert_misses = self.expert_misses.saturating_add(1);
        let arc = Arc::new(bytes);
        self.experts.insert(key, Arc::clone(&arc));
        self.expert_order.push_back(key);
        Ok(arc)
    }

    /// Evict least-recently-used expert sets until `need` more bytes fit.
    ///
    /// A layer is never evicted: it is read by every step, so dropping it would reintroduce
    /// the per-step per-layer read this cache exists to remove. If the budget cannot hold
    /// the pinned layers plus this one expert set, [`Self::check_budget`] refuses by name.
    fn make_room_for_expert(&mut self, what: &str, need: u64) -> Result<()> {
        while self.bytes.saturating_add(need) > self.budget_bytes {
            let Some(oldest) = self.expert_order.pop_front() else {
                return self.check_budget(what, need);
            };
            if let Some(dropped) = self.experts.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(dropped.bytes);
                self.expert_evictions = self.expert_evictions.saturating_add(1);
                self.expert_bytes_evicted =
                    self.expert_bytes_evicted.saturating_add(dropped.bytes);
            }
        }
        Ok(())
    }

    /// Refuse **before** reading when the planned bytes do not fit.
    fn check_budget(&self, what: &str, need: u64) -> Result<()> {
        let after = self.bytes.saturating_add(need);
        if after > self.budget_bytes {
            return Err(Error::new(format!(
                "residency: the host decode residency cache cannot hold {what}: {need} B needed, \
                 {} B already resident, {after} B > {} B budget ({E5_RESIDENCY_BYTES_ENV}); \
                 refusing instead of re-reading the checkpoint on every decode step",
                self.bytes, self.budget_bytes
            )));
        }
        Ok(())
    }

    /// Book the bytes a successful read actually returned, and refuse if the plan
    /// under-declared them (the read happened, but retaining it would exceed the budget).
    fn account(&mut self, what: &str, bytes: &LayerBytes) -> Result<()> {
        let after = self.bytes.saturating_add(bytes.bytes);
        if after > self.budget_bytes {
            return Err(Error::new(format!(
                "residency: the host decode residency cache cannot retain {what}: the read \
                 returned {} B, {} B already resident, {after} B > {} B budget \
                 ({E5_RESIDENCY_BYTES_ENV}); refusing rather than falling back to re-reading",
                bytes.bytes, self.bytes, self.budget_bytes
            )));
        }
        self.bytes = after;
        self.reads_total = self
            .reads_total
            .saturating_add(bytes.tensors.len() as u64);
        self.bytes_total = self.bytes_total.saturating_add(bytes.bytes);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zero_budget_is_a_named_refusal_and_the_line_has_the_contract_fields() {
        let err = HostResidency::with_budget(0).expect_err("zero must be refused");
        assert!(format!("{err}").contains("residency:"), "{err}");
        let cache = HostResidency::with_budget(1024).expect("cache");
        let line = cache.stats().witness_line();
        assert_eq!(
            line,
            "mimo26f-e5-residency detail layers_resident=0 experts_resident=0 bytes=0 \
             budget_bytes=1024 reads_total=0 bytes_total=0 evictions=0"
        );
    }

    #[test]
    fn a_budget_smaller_than_the_planned_bytes_is_refused_before_any_read() {
        let cache = HostResidency::with_budget(1024).expect("cache");
        let err = cache
            .check_budget("layer 0's non-expert tensors", 2048)
            .expect_err("must refuse");
        let text = format!("{err}");
        assert!(text.contains("residency:"), "{text}");
        assert!(text.contains("budget"), "{text}");
        assert!(text.contains("re-reading"), "{text}");
    }
}
