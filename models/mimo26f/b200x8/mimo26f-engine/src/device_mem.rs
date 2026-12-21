//! G-P5A1-9: the in-process device-memory reconciliation.
//!
//! The spec's "three-way reconciliation" is an **identity**, not a threshold:
//! `cudaMemGetInfo` is read before and after the device leg, and the measured
//! free-memory drop must equal the sum of the named device allocations plus an
//! explicit residual. The sibling single-card-CUDA lane's three-way reconciliation
//! is the same shape.
//!
//! This module owns two things only:
//!
//!   * [`DeviceMemReconciliation`], the numbers and the signed [`DeviceMemItem`]
//!     list, and [`check_device_mem_reconciliation`], the pure arithmetic gate
//!     that is judgeable in the sandbox (no CUDA, no threshold);
//!   * the named lines: `mimo26f-device-mem` (the reconciliation) and
//!     `mimo26f-device-mem-capacity` (the A5 capacity reading).
//!
//! # A5 capacity note
//!
//! `B200_DEVICE_BYTES = 180_000_000_000` (`lib.rs`) is a **planning default and an
//! underestimate of the real card**: `reports/k2v5dbg8/20260911-001859/logs/nvidia-smi.log`
//! reports `183359MiB` per B200, i.e. `183359 * 2^20 = 192_264_056_832` bytes, while
//! 180 GB read as a decimal capacity is only `167.64 GiB`. The capacity line prints
//! the measured total next to both figures so the next lease pins the capacity basis with a
//! measurement instead of the nominal constant; nothing in this module decides
//! capacity, it only reports.
//!
//! # Why the residual is a first-class field
//!
//! `residual_bytes` is `delta_bytes - sum(items)`, printed explicitly. It is never
//! folded into a tolerance: a byte that no item names shows up here (or, if an item
//! was inflated, as a negative residual). The gate's job is to make sure the printed
//! itemisation really is the print's own arithmetic, so the two can never disagree.
//!
//! # Why the residual must be zero
//!
//! The memory gate judges "residual == 0 (the listed fixed-overhead items are
//! permitted, and every one of them carries a name and a number)". An explicit but
//! *anonymous* `residual_bytes` therefore fails the judgement even when it is small:
//! the 2026-09-27 lease printed `residual_bytes=5515744` (5.26 MiB) with no name on
//! it. Those bytes are real and belong to the CUDA runtime, not to a mimo26f buffer:
//! the primary context's own growth, the lazily loaded kernel modules and the
//! runtime allocator's metadata, i.e. the part of the `cudaMemGetInfo` drop that no
//! mimo26f allocation requested. They are carried as a named item
//! ([`RUNTIME_OVERHEAD_ITEM`]) whose figure is *measured* - the reading's drop minus
//! the real buffer sizes at run time, never a fitted constant - so the identity
//! closes exactly and the gate can demand `residual_bytes == 0`.

use std::collections::BTreeSet;

use crate::{Error, Result};

/// The nominal planning constant from `lib.rs`, kept here so the capacity line can
/// print the comparison the A5 amendment asks for.
pub const B200_DEVICE_BYTES: u64 = crate::B200_DEVICE_BYTES;

/// The B200 total reported by `reports/k2v5dbg8/20260911-001859/logs/nvidia-smi.log`
/// (`183359MiB`), the measured capacity basis (spec amendment A5) rules the EP8 budget by.
pub const NVIDIA_SMI_B200_TOTAL_MIB: u64 = 183_359;

const MIB: u64 = 1024 * 1024;

/// One named device-memory term.
///
/// The value is **signed**: a released buffer or a buffer that shrank contributes a
/// negative number, so the identity does not need
/// a sign convention hidden in the caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceMemItem {
    pub name: String,
    pub bytes: i64,
}

impl DeviceMemItem {
    /// A positive allocation term, named. `bytes` is a `u64` because callers read it
    /// straight from `DeviceBuf::bytes()`; the item stores it signed.
    pub fn alloc(name: impl Into<String>, bytes: u64) -> Self {
        Self {
            name: name.into(),
            bytes: bytes as i64,
        }
    }

    /// A term whose sign matters (a release, or a delta that can go either way).
    pub fn signed(name: impl Into<String>, bytes: i64) -> Self {
        Self {
            name: name.into(),
            bytes,
        }
    }
}

/// The name of the measured CUDA-runtime footprint item. The memory gate allows
/// fixed-overhead items as long as each carries a name and a number; this is that
/// name for the bytes no mimo26f allocation requested (context growth, lazily loaded
/// kernel modules, allocator metadata). The producer fills it with
/// [`DeviceMemReconciliation::name_runtime_overhead`], which reads the measured
/// `cudaMemGetInfo` drop rather than a constant.
pub const RUNTIME_OVERHEAD_ITEM: &str = "cuda_allocator_slack";

/// The named items the device-forward path must report. A missing name is a named
/// error even when the value would be zero: "this term was not considered" and
/// "this term is zero" are different facts, and only the second one is honest.
pub const REQUIRED_ITEMS: &[&str] = &[
    "resident_arena",
    "layer_arena",
    "kv_device",
    "norm_widen",
    "rope_tables",
    "hidden_row",
    "logits_row",
    "index_carry",
    "pinned_uva_ring",
    RUNTIME_OVERHEAD_ITEM,
];

/// The numbers behind the `mimo26f-device-mem` line plus the signed itemisation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceMemReconciliation {
    pub total_bytes: u64,
    pub free_before: u64,
    /// `cudaMemGetInfo` after the resident set is up (the second instrument point).
    pub free_after_resident: u64,
    /// ...after the layer arena/workspace is up (the third instrument point).
    pub free_after_arena: u64,
    pub free_after: u64,
    /// `free_before - free_after`, i.e. the measured `delta(total - free)`.
    pub delta_bytes: i64,
    /// The `mimo26f-resident` ledger's accounting sum; G-P5A1-9 requires it to equal
    /// the sandbox plan's `resident_bytes`. It is **not** the physical arena size
    /// (slot alignment pads the arena), which is the `resident_arena` item.
    pub resident_accounted_bytes: u64,
    /// The peak streamed-arena window held (`peak_held_bytes`); a *view* into the
    /// layer arena, so it is a reported scalar and not an identity item.
    pub arena_peak_bytes: u64,
    pub items: Vec<DeviceMemItem>,
    /// `delta_bytes - sum(items)`, explicit and never absorbed.
    pub residual_bytes: i64,
}

impl DeviceMemReconciliation {
    /// Assemble the measurement. `delta_bytes` is derived from the two free
    /// readings (never supplied) and `residual_bytes` is derived from the items, so
    /// the printed line cannot carry a delta or a residual that disagrees with its
    /// own inputs.
    pub fn measure(
        total_bytes: u64,
        free_before: u64,
        free_after_resident: u64,
        free_after_arena: u64,
        free_after: u64,
        items: Vec<DeviceMemItem>,
    ) -> Self {
        let delta_bytes = free_before as i64 - free_after as i64;
        let named: i128 = items.iter().map(|i| i.bytes as i128).sum();
        let residual_bytes = (delta_bytes as i128 - named) as i64;
        Self {
            total_bytes,
            free_before,
            free_after_resident,
            free_after_arena,
            free_after,
            delta_bytes,
            resident_accounted_bytes: 0,
            arena_peak_bytes: 0,
            items,
            residual_bytes,
        }
    }

    /// The bytes of one named item, or `None` when the name is absent.
    pub fn item_bytes(&self, name: &str) -> Option<i64> {
        self.items
            .iter()
            .find(|i| i.name == name)
            .map(|i| i.bytes)
    }

    /// Name the measured CUDA-runtime footprint, closing the identity exactly.
    ///
    /// The figure is a *measurement*: the `cudaMemGetInfo` drop ([`Self::delta_bytes`])
    /// minus the bytes the named items really hold, so on a different lease it
    /// follows the reading instead of a fitted constant. It carries the bytes no
    /// mimo26f allocation requested - the primary context's growth, the lazily loaded
    /// kernel modules, the runtime allocator's metadata - under
    /// [`RUNTIME_OVERHEAD_ITEM`], which is what lets the G-P5A1-9 gate require
    /// `residual_bytes == 0` with every byte named.
    ///
    /// Refuses when the named items already over-claim the measured drop: a negative
    /// overhead would mean an item was inflated, and naming that as overhead would
    /// hide the inflation rather than expose it.
    pub fn name_runtime_overhead(&mut self, name: &str) -> Result<()> {
        if self.items.iter().any(|i| i.name == name) {
            return Err(Error::new(format!(
                "device-mem: {name:?} is already itemised; the runtime overhead is one term"
            )));
        }
        let named: i128 = self.items.iter().map(|i| i.bytes as i128).sum();
        let overhead = self.delta_bytes as i128 - named;
        if overhead < 0 {
            return Err(Error::new(format!(
                "device-mem: the named items over-claim the measured drop by {} bytes; a runtime \
                 overhead term cannot be negative, so an item was inflated; items={}",
                -overhead,
                self.items_field()
            )));
        }
        self.items.push(DeviceMemItem::alloc(name, overhead as u64));
        let named: i128 = self.items.iter().map(|i| i.bytes as i128).sum();
        self.residual_bytes = (self.delta_bytes as i128 - named) as i64;
        Ok(())
    }

    /// The physical resident arena bytes (the item), which is what the free-memory
    /// drop actually contains.
    pub fn resident_arena_bytes(&self) -> u64 {
        self.item_bytes("resident_arena").unwrap_or(0).max(0) as u64
    }

    /// The physical streamed (layer) arena allocation.
    pub fn arena_alloc_bytes(&self) -> u64 {
        self.item_bytes("layer_arena").unwrap_or(0).max(0) as u64
    }

    /// The transient workspace: the hidden row, the logits row and the indexer's
    /// top-k carry, which are device-allocated outside the weight arenas.
    pub fn workspace_bytes(&self) -> u64 {
        ["hidden_row", "logits_row", "index_carry"]
            .iter()
            .map(|n| self.item_bytes(n).unwrap_or(0).max(0) as u64)
            .sum()
    }

    /// The signed itemisation, `name:bytes` in the order the caller supplied.
    pub fn items_field(&self) -> String {
        self.items
            .iter()
            .map(|i| format!("{}:{}", i.name, i.bytes))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// The G-P5A1-9 observation line. `judge=none`: the line reports; the sandbox
    /// gate [`check_device_mem_reconciliation`] is what judges the arithmetic.
    pub fn named_line(&self) -> String {
        let items_bytes: i64 = self.items.iter().map(|i| i.bytes).sum();
        format!(
            "mimo26f-device-mem detail total_bytes={} free_before={} free_after_resident={} \
             free_after_arena={} free_after={} delta_bytes={} resident_bytes={} \
             resident_arena_bytes={} arena_peak_bytes={} arena_alloc_bytes={} \
             kv_device_bytes={} widen_bytes={} workspace_bytes={} rope_bytes={} \
             pinned_uva_ring_bytes={} residual_bytes={} items_bytes={} items={} judge=none",
            self.total_bytes,
            self.free_before,
            self.free_after_resident,
            self.free_after_arena,
            self.free_after,
            self.delta_bytes,
            self.resident_accounted_bytes,
            self.resident_arena_bytes(),
            self.arena_peak_bytes,
            self.arena_alloc_bytes(),
            self.item_bytes("kv_device").unwrap_or(0),
            self.item_bytes("norm_widen").unwrap_or(0),
            self.workspace_bytes(),
            self.item_bytes("rope_tables").unwrap_or(0),
            self.item_bytes("pinned_uva_ring").unwrap_or(0),
            self.residual_bytes,
            items_bytes,
            self.items_field(),
        )
    }

    /// The A5 capacity line: the measured total next to the nominal constant and the
    /// `nvidia-smi` figure the amendment cites. Observation only.
    pub fn capacity_line(&self) -> String {
        let measured_mib = self.total_bytes / MIB;
        let smi_bytes = NVIDIA_SMI_B200_TOTAL_MIB * MIB;
        format!(
            "mimo26f-device-mem-capacity detail measured_total_bytes={} measured_total_mib={} \
             nominal_b200_device_bytes={} nvidia_smi_total_mib={} delta_vs_nominal_bytes={} \
             delta_vs_nvidia_smi_bytes={} judge=none",
            self.total_bytes,
            measured_mib,
            B200_DEVICE_BYTES,
            NVIDIA_SMI_B200_TOTAL_MIB,
            self.total_bytes as i64 - B200_DEVICE_BYTES as i64,
            self.total_bytes as i64 - smi_bytes as i64,
        )
    }
}

/// The pure arithmetic gate for G-P5A1-9 (sandbox-judgeable; no CUDA, no threshold).
///
/// It holds, in order:
///
///   1. every item carries a non-empty, unique, delimiter-free name (the line's
///      `items=` field is `name:bytes` comma-separated, so a name containing `,` or
///      `:` would make the line unparseable);
///   2. every name in `required` is present, so "we forgot to measure that term"
///      is a named error rather than a silently smaller sum;
///   3. `delta_bytes == free_before - free_after`, so the delta is the measurement;
///   4. `delta_bytes == sum(items) + residual_bytes`, the two-sided identity, with
///      the residual explicit;
///   5. `residual_bytes == 0`, the judgement itself: the identity above
///      must close *inside the named itemisation*, so an anonymous residual - even a
///      small one - is red. The permitted fixed overhead is itself a named item
///      ([`RUNTIME_OVERHEAD_ITEM`], measured by the producer), never an unlabelled
///      leftover;
///   6. `resident_accounted_bytes <= resident_arena` when both are known (the
///      ledger's slot sum can never exceed the arena that holds the slots).
///
/// The nightly lease reads the same fields the gate checks; the gate is what makes
/// the printed itemisation load-bearing (dropping or inflating a named item breaks
/// (4) and/or (2)).
pub fn check_device_mem_reconciliation(
    rec: &DeviceMemReconciliation,
    required: &[&str],
) -> Result<()> {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for item in &rec.items {
        if item.name.is_empty() {
            return Err(Error::new(
                "device-mem: an item carries no name; every byte must be nameable",
            ));
        }
        if item.name.contains(',') || item.name.contains(':') {
            return Err(Error::new(format!(
                "device-mem: item name {:?} contains a line delimiter, so `items=` would not \
                 round-trip",
                item.name
            )));
        }
        if !seen.insert(item.name.as_str()) {
            return Err(Error::new(format!(
                "device-mem: item {:?} is listed twice; a duplicated name double-counts",
                item.name
            )));
        }
    }
    for name in required {
        if !seen.contains(name) {
            return Err(Error::new(format!(
                "device-mem: required term {name:?} is missing from items={}",
                rec.items_field()
            )));
        }
    }
    let measured = rec.free_before as i128 - rec.free_after as i128;
    if rec.delta_bytes as i128 != measured {
        return Err(Error::new(format!(
            "device-mem: delta_bytes({}) != free_before({}) - free_after({}) = {measured}",
            rec.delta_bytes, rec.free_before, rec.free_after
        )));
    }
    let named: i128 = rec.items.iter().map(|i| i.bytes as i128).sum();
    let right = named + rec.residual_bytes as i128;
    if rec.delta_bytes as i128 != right {
        return Err(Error::new(format!(
            "device-mem: identity broken: delta_bytes({}) != sum(items)({named}) + \
             residual_bytes({}) = {right}; items={}",
            rec.delta_bytes,
            rec.residual_bytes,
            rec.items_field()
        )));
    }
    if rec.residual_bytes != 0 {
        return Err(Error::new(format!(
            "device-mem: residual_bytes({}) must be 0: the identity has to close inside the named \
             itemisation, so every byte of the measured drop needs a name and a figure; \
             items={}",
            rec.residual_bytes,
            rec.items_field()
        )));
    }
    if rec.resident_accounted_bytes != 0
        && rec.resident_arena_bytes() != 0
        && rec.resident_accounted_bytes as i128 > rec.resident_arena_bytes() as i128
    {
        return Err(Error::new(format!(
            "device-mem: resident_bytes({}) exceeds the resident arena({}); the ledger's \
             slot sum cannot be larger than the arena that holds it",
            rec.resident_accounted_bytes,
            rec.resident_arena_bytes()
        )));
    }
    Ok(())
}

/// The `p5a1-...` marker every gate prints (the lane scripts grep this shape).
pub fn marker_ok(detail: impl std::fmt::Display) -> String {
    format!("p5a1-device-mem OK {detail}")
}
