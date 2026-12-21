//! The **per-rank** KV / indexer-K byte ledger and the per-rank tier
//! budget.
//!
//! B5 landed the rank binding and left this quantity as a named refusal
//! (`dp_launcher::per_rank_kv_bytes`), because a per-rank number must never be a
//! global total divided by the card count. This module is the real computation.
//! Every input is derived from a source that already exists:
//!
//! * the **rank set** is the same [`RankPlan`] B6 judges (`cards` plus the bound
//!   ranks), so the ledger and the host-parallelism judgement cannot refer to
//!   different sets;
//! * the **owner** of a request is [`ReqOwnership::owner_rank`], the one ownership
//!   source of truth (`dp_attn.rs`), never a locally recomputed modulo;
//! * the **row geometry** is [`KvConfig`] plus [`KvDtype`]: one packed MLA row per
//!   token per layer (656 B FP8 / 1152 B BF16) and one indexer-K row per token per
//!   **full** layer (132 B / 260 B), with `index_topk` (2048) the kernel's
//!   selection width (`mimo26f_kernels::indexer::INDEX_TOPK`);
//! * the **budget** default is the plan's 44 GiB per-card KV budget
//!   (`kv_tier_1m::KV_BUDGET_GIB`), not a new constant.
//!
//! # The accounting identity (G-P5D5-11)
//!
//! For a rank `r` owning requests `Q(r)`:
//!
//! ```text
//! tokens(r)        = sum_{q in Q(r)} tokens(q)
//! kv_rows(r)       = tokens(r) * layers
//! kv_bytes(r)      = kv_rows(r) * mla_row_bytes            (by layer, same row)
//! indexer_k_rows(r)= tokens(r) * full_layers
//! indexer_k_bytes(r)= indexer_k_rows(r) * indexer_row_bytes
//! total(r)         = kv_bytes(r) + indexer_k_bytes(r)
//! ```
//!
//! The per-layer vectors ([`RankKvRows::kv_by_layer`],
//! [`RankKvRows::indexer_k_by_layer`]) are the same numbers un-summed, so a judge
//! can recompute layer by layer; the totals are their sums (checked in
//! [`RankKvRows::check_layers`]).
//!
//! # The tier budget and the host-spill policy (G-P5D5-11b)
//!
//! [`RankTierBudget`] caps three quantities: the device tier, the host tier and the
//! rank's aggregate (`device + host`). [`RankTierBudget::place`] fills the device
//! tier first and **spills the overflow into the host tier** when the policy
//! allows it; a rank that cannot fit is refused **by name** with the exact number
//! that failed (device, host or total). There is no silent over-subscription:
//! the default budget has no host tier at all (`host_bytes == 0`), so a rank that
//! does not fit the device tier is refused until a host tier is declared.
//!
//! The witness line is [`PerRankKvLedger::line`]:
//!
//! ```text
//! mimo26f-p5d5-kv-ledger detail cards=<c> rank=<r> ranks=<...> tokens=<t> layers=<l>
//!   full_layers=<n> topk=<k> kv_row_bytes=<b> indexer_row_bytes=<b> kv_rows=<n>
//!   kv_bytes=<b> indexer_k_rows=<n> indexer_bytes=<b> device_bytes=<b>
//!   host_bytes=<b> spilled=<b> device_budget=<b> host_budget=<b> budget=<b>
//!   judge=fit
//! ```
//!
//! [`check_witness_line`] is the recomputation the judge mirrors in shell: it
//! never trusts the printed bytes, it re-derives them from `tokens` and the
//! frozen row geometry and then compares the tier split against the declared
//! budget (a line that widens its own budget is refused).

use std::collections::BTreeMap;

use mimo26f_kernels::indexer::INDEX_TOPK;

use crate::dp_attn::{DpAttnError, DpAttnResult, ReqOwnership};
use crate::dp_launcher::RankPlan;
use crate::kv::KvConfig;
use crate::kv_tier_1m::{KV_BUDGET_GIB, ONE_M_TOKENS, TRUNK_LAYERS};

/// One GiB in bytes (the budget unit the plan quotes).
pub const GIB_BYTES: u64 = 1 << 30;

/// The real trunk layer count, re-exported from the capacity module so the ledger
/// does not carry a second copy.
pub const LEDGER_TRUNK_LAYERS: u32 = TRUNK_LAYERS;

fn named(message: String) -> DpAttnError {
    DpAttnError::Chain(message)
}

/// One request's KV demand: the token rows the owning rank must hold for it.
///
/// `tokens` is the request's resident row count (the number of positions whose
/// packed MLA row and indexer-K row live in the owning rank's arena). A zero-row
/// request is refused: it would make the ledger look smaller than the arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestKv {
    request: u32,
    tokens: u64,
}

impl RequestKv {
    pub const fn new(request: u32, tokens: u64) -> Self {
        Self { request, tokens }
    }

    pub const fn request(&self) -> u32 {
        self.request
    }

    pub const fn tokens(&self) -> u64 {
        self.tokens
    }
}

/// The frozen row geometry every byte in the ledger is recomputed from.
///
/// Built from a [`KvConfig`] and the checkpoint's `index_topk`, so the row sizes
/// come from [`crate::kv::KvDtype`] (one source) and the selection width from the
/// kernel selector's ceiling. [`Self::from_config`] additionally checks that the
/// derived per-token `kv + indexer` equals [`KvConfig::per_token_bytes`] -- the
/// number the plan quotes -- so a geometry drift is a named refusal instead of a
/// plausible-looking line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerGeometry {
    layers: u32,
    full_layers: Vec<u16>,
    kv_row_bytes: u32,
    indexer_row_bytes: u32,
    index_topk: u32,
}

impl LedgerGeometry {
    /// Derive the geometry from a validated [`KvConfig`] and the checkpoint's
    /// `index_topk`. `index_topk` is the DSA selection width, in `1..=INDEX_TOPK`.
    pub fn from_config(cfg: &KvConfig, index_topk: u32) -> DpAttnResult<Self> {
        cfg.validate().map_err(DpAttnError::from)?;
        let geom = Self {
            layers: cfg.layers,
            full_layers: cfg.full_layers.clone(),
            kv_row_bytes: cfg.dtype.mla_bytes(),
            indexer_row_bytes: cfg.dtype.indexer_row_bytes(),
            index_topk,
        };
        geom.validate()?;
        let derived = geom.per_token_bytes();
        let quoted = cfg.per_token_bytes().total;
        if derived != quoted {
            return Err(named(format!(
                "per-rank kv ledger: the derived per-token geometry ({derived} B) disagrees with \
                 the KV config's per-token bytes ({quoted} B); the ledger must not re-derive \
                 magic numbers"
            )));
        }
        Ok(geom)
    }

    /// The real checkpoint geometry: 78 trunk layers, the 21-full-layer schedule,
    /// FP8 packed rows and the kernel's 2048-key selection width.
    pub fn real() -> Self {
        let cfg = crate::kv_tier_1m::one_m_kv_config();
        Self::from_config(&cfg, INDEX_TOPK).expect("the real 1M KV geometry is valid")
    }

    fn validate(&self) -> DpAttnResult<()> {
        if self.layers == 0 {
            return Err(named(
                "per-rank kv ledger: a geometry with no layers has no KV rows".to_string(),
            ));
        }
        if self.full_layers.is_empty() {
            return Err(named(
                "per-rank kv ledger: the indexer-K half needs at least one full layer".to_string(),
            ));
        }
        let mut seen = vec![false; self.layers as usize];
        for &layer in &self.full_layers {
            if layer as u32 >= self.layers {
                return Err(named(format!(
                    "per-rank kv ledger: full layer {layer} is out of range for {} layers",
                    self.layers
                )));
            }
            if seen[layer as usize] {
                return Err(named(format!(
                    "per-rank kv ledger: full layer {layer} is listed twice"
                )));
            }
            seen[layer as usize] = true;
        }
        if self.kv_row_bytes == 0 || self.indexer_row_bytes == 0 {
            return Err(named(
                "per-rank kv ledger: a zero-byte KV or indexer-K row cannot be accounted"
                    .to_string(),
            ));
        }
        if self.index_topk == 0 || self.index_topk > INDEX_TOPK {
            return Err(named(format!(
                "per-rank kv ledger: index_topk={} is outside 1..={INDEX_TOPK} (the kernel \
                 selector's ceiling)",
                self.index_topk
            )));
        }
        Ok(())
    }

    pub const fn layers(&self) -> u32 {
        self.layers
    }

    pub fn full_layers(&self) -> &[u16] {
        &self.full_layers
    }

    pub fn full_layer_count(&self) -> u32 {
        self.full_layers.len() as u32
    }

    pub const fn kv_row_bytes(&self) -> u32 {
        self.kv_row_bytes
    }

    pub const fn indexer_row_bytes(&self) -> u32 {
        self.indexer_row_bytes
    }

    pub const fn index_topk(&self) -> u32 {
        self.index_topk
    }

    /// Bytes one token costs on the KV half: one packed MLA row per layer.
    pub fn per_token_kv_bytes(&self) -> u64 {
        self.layers as u64 * self.kv_row_bytes as u64
    }

    /// Bytes one token costs on the indexer-K half: one row per full layer.
    pub fn per_token_indexer_bytes(&self) -> u64 {
        self.full_layer_count() as u64 * self.indexer_row_bytes as u64
    }

    /// Bytes one token costs in both halves.
    pub fn per_token_bytes(&self) -> u64 {
        self.per_token_kv_bytes() + self.per_token_indexer_bytes()
    }
}

/// What the tier policy did with one rank's bytes: the device/host split and the
/// spilled subset of the host tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierPlacement {
    device_bytes: u64,
    host_bytes: u64,
    spilled_bytes: u64,
}

impl TierPlacement {
    pub const fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    pub const fn host_bytes(&self) -> u64 {
        self.host_bytes
    }

    pub const fn spilled_bytes(&self) -> u64 {
        self.spilled_bytes
    }

    pub const fn total_bytes(&self) -> u64 {
        self.device_bytes + self.host_bytes
    }
}

/// Whether a rank that does not fit the device tier may spill into the host tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpillPolicy {
    /// Fill the device tier, spill the overflow into the host tier.
    Spill,
    /// Refuse instead of spilling: the rank must be fully device resident.
    Refuse,
}

/// The per-rank tier budget: a device cap, a host cap and an aggregate cap.
///
/// The three caps are deliberately separate, because they answer three different
/// questions and each has its own named refusal:
///
/// * `device_bytes` -- how much of the rank's KV may live on the card;
/// * `host_bytes` -- how much overflow the host tier may hold for this rank;
/// * `total_bytes` -- the rank's aggregate cap (`resident + host`), which may be
///   **tighter** than the two tiers' sum (the plan's 44 GiB figure is such a cap).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankTierBudget {
    device_bytes: u64,
    host_bytes: u64,
    total_bytes: u64,
}

impl RankTierBudget {
    /// A budget with the device and host caps; the aggregate cap is their sum.
    pub fn new(device_bytes: u64, host_bytes: u64) -> DpAttnResult<Self> {
        if device_bytes == 0 {
            return Err(named(
                "per-rank kv ledger: a zero device tier budget would refuse every rank"
                    .to_string(),
            ));
        }
        let total_bytes = device_bytes.checked_add(host_bytes).ok_or_else(|| {
            named(format!(
                "per-rank kv ledger: the tier budgets overflow (device={device_bytes} \
                 host={host_bytes})"
            ))
        })?;
        Self::with_total(device_bytes, host_bytes, total_bytes)
    }

    /// A budget whose aggregate cap is explicit and **tighter** than the tier sum.
    pub fn with_total(
        device_bytes: u64,
        host_bytes: u64,
        total_bytes: u64,
    ) -> DpAttnResult<Self> {
        if device_bytes == 0 {
            return Err(named(
                "per-rank kv ledger: a zero device tier budget would refuse every rank"
                    .to_string(),
            ));
        }
        if total_bytes == 0 {
            return Err(named(
                "per-rank kv ledger: a zero total tier budget would refuse every rank".to_string(),
            ));
        }
        let tier_sum = device_bytes.checked_add(host_bytes).ok_or_else(|| {
            named(format!(
                "per-rank kv ledger: the tier budgets overflow (device={device_bytes} \
                 host={host_bytes})"
            ))
        })?;
        if total_bytes > tier_sum {
            return Err(named(format!(
                "per-rank kv ledger: the total tier budget {total_bytes} is larger than the two \
                 tiers it caps (device={device_bytes} host={host_bytes} sum={tier_sum})"
            )));
        }
        Ok(Self {
            device_bytes,
            host_bytes,
            total_bytes,
        })
    }

    /// The plan's 44 GiB per-card KV budget as a **device-only** budget: no host
    /// tier is assumed until a caller declares one, because assuming host capacity
    /// that is not installed is exactly the silent over-subscription B7 forbids.
    pub fn per_card() -> Self {
        Self {
            device_bytes: KV_BUDGET_GIB * GIB_BYTES,
            host_bytes: 0,
            total_bytes: KV_BUDGET_GIB * GIB_BYTES,
        }
    }

    /// The per-card budget plus an explicit host-spill allowance.
    pub fn with_host_spill(host_bytes: u64) -> DpAttnResult<Self> {
        Self::new(KV_BUDGET_GIB * GIB_BYTES, host_bytes)
    }

    pub const fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    pub const fn host_bytes(&self) -> u64 {
        self.host_bytes
    }

    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Place `kv_bytes + indexer_k_bytes` for `rank` against this budget.
    ///
    /// The checks run in the order the placement happens, so the refusal always
    /// names the tier that actually failed: the **device** cap (only violated when
    /// spilling is refused), then the **host** cap for the spill, then the
    /// **total** cap that no split can escape. Every refusal names the rank and
    /// the exact number that failed.
    pub fn place(
        &self,
        rank: u8,
        kv_bytes: u64,
        indexer_k_bytes: u64,
        policy: SpillPolicy,
    ) -> DpAttnResult<TierPlacement> {
        let total = kv_bytes.checked_add(indexer_k_bytes).ok_or_else(|| {
            named(format!(
                "per-rank kv ledger: rank {rank} byte counts overflow (kv_bytes={kv_bytes} \
                 indexer_bytes={indexer_k_bytes})"
            ))
        })?;
        let (device_bytes, spilled_bytes) = match policy {
            SpillPolicy::Spill => {
                let device = total.min(self.device_bytes);
                (device, total - device)
            }
            SpillPolicy::Refuse => (total, 0),
        };
        if device_bytes > self.device_bytes {
            return Err(named(format!(
                "per-rank kv ledger: rank {rank} kv_bytes={total} exceeds the device tier budget \
                 {} (kv={kv_bytes} indexer={indexer_k_bytes}; spill is refused by the policy)",
                self.device_bytes
            )));
        }
        if spilled_bytes > self.host_bytes {
            return Err(named(format!(
                "per-rank kv ledger: rank {rank} kv_bytes={total} exceeds the host tier budget \
                 {} (spilled={spilled_bytes} after {} on the device; kv={kv_bytes} \
                 indexer={indexer_k_bytes})",
                self.host_bytes, device_bytes
            )));
        }
        if total > self.total_bytes {
            return Err(named(format!(
                "per-rank kv ledger: rank {rank} kv_bytes={total} exceeds the total tier budget \
                 {} (kv={kv_bytes} indexer={indexer_k_bytes}; device={} host={})",
                self.total_bytes, self.device_bytes, self.host_bytes
            )));
        }
        Ok(TierPlacement {
            device_bytes,
            host_bytes: spilled_bytes,
            spilled_bytes,
        })
    }
}

/// One rank's KV / indexer-K byte ledger row.
///
/// `tokens` is the sum over the requests this rank owns, and the byte totals are
/// derived from it. The per-layer vectors carry the same numbers un-summed so the
/// "by layer" identity is checkable: [`Self::check_layers`] runs the sum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankKvRows {
    rank: u8,
    requests: Vec<u32>,
    tokens: u64,
    kv_rows: u64,
    kv_bytes: u64,
    indexer_k_rows: u64,
    indexer_k_bytes: u64,
    device_bytes: u64,
    host_bytes: u64,
    spilled_bytes: u64,
    kv_by_layer: Vec<u64>,
    indexer_k_by_layer: Vec<(u16, u64)>,
}

impl RankKvRows {
    pub const fn rank(&self) -> u8 {
        self.rank
    }

    /// The requests this rank owns, in admission order.
    pub fn requests(&self) -> &[u32] {
        &self.requests
    }

    pub const fn tokens(&self) -> u64 {
        self.tokens
    }

    pub const fn kv_rows(&self) -> u64 {
        self.kv_rows
    }

    pub const fn kv_bytes(&self) -> u64 {
        self.kv_bytes
    }

    pub const fn indexer_k_rows(&self) -> u64 {
        self.indexer_k_rows
    }

    pub const fn indexer_k_bytes(&self) -> u64 {
        self.indexer_k_bytes
    }

    pub const fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    pub const fn host_bytes(&self) -> u64 {
        self.host_bytes
    }

    pub const fn spilled_bytes(&self) -> u64 {
        self.spilled_bytes
    }

    /// The rank's whole KV footprint: MLA rows plus indexer-K rows.
    pub const fn total_bytes(&self) -> u64 {
        self.kv_bytes + self.indexer_k_bytes
    }

    /// Per-layer MLA bytes: one element per trunk layer, in layer order.
    pub fn kv_by_layer(&self) -> &[u64] {
        &self.kv_by_layer
    }

    /// Per-full-layer indexer-K bytes: `(layer, bytes)` in the full-layer order.
    pub fn indexer_k_by_layer(&self) -> &[(u16, u64)] {
        &self.indexer_k_by_layer
    }

    /// The layer sum must equal the totals: this is the "by layer" half of the
    /// accounting identity, not a restatement of it.
    pub fn check_layers(&self) -> DpAttnResult<()> {
        let kv_sum: u64 = self.kv_by_layer.iter().sum();
        if kv_sum != self.kv_bytes {
            return Err(named(format!(
                "per-rank kv ledger: rank {} per-layer KV bytes sum to {kv_sum}, not {}",
                self.rank, self.kv_bytes
            )));
        }
        let indexer_sum: u64 = self.indexer_k_by_layer.iter().map(|(_, b)| *b).sum();
        if indexer_sum != self.indexer_k_bytes {
            return Err(named(format!(
                "per-rank kv ledger: rank {} per-full-layer indexer-K bytes sum to {indexer_sum}, \
                 not {}",
                self.rank, self.indexer_k_bytes
            )));
        }
        Ok(())
    }
}

/// The per-rank KV / indexer-K ledger for a [`RankPlan`]: one row per bound rank.
///
/// [`Self::build`] is the arm's **pre-allocation gate**: it computes every bound
/// rank's rows and bytes from the plan, the ownership table and the geometry, and
/// refuses the whole arm (rather than one rank) when any rank exceeds its tier
/// budget. Nothing is allocated by this type, so an over-budget rank is refused
/// before any arena exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerRankKvLedger {
    cards: u8,
    ranks: Vec<u8>,
    geometry: LedgerGeometry,
    budget: RankTierBudget,
    rows: Vec<RankKvRows>,
}

impl PerRankKvLedger {
    /// Build the ledger for `plan`'s rank set.
    ///
    /// Refused by name: an ownership table whose card count differs from the
    /// plan's (a different rank set), a request that is not admitted, a duplicate
    /// request entry, a zero-token request, and any rank over its tier budget.
    pub fn build(
        plan: &RankPlan,
        own: &ReqOwnership,
        cfg: &KvConfig,
        requests: &[RequestKv],
        budget: RankTierBudget,
        policy: SpillPolicy,
    ) -> DpAttnResult<Self> {
        if own.cards() != plan.cards() {
            return Err(named(format!(
                "per-rank kv ledger: the rank plan has {} card(s) but the ownership table has {} \
                 (the ledger keys the same rank set B6 judges)",
                plan.cards(),
                own.cards()
            )));
        }
        let geometry = LedgerGeometry::from_config(cfg, INDEX_TOPK)?;
        let mut seen: BTreeMap<u32, bool> = BTreeMap::new();
        let mut per_rank_tokens: BTreeMap<u8, (Vec<u32>, u64)> = BTreeMap::new();
        for &rank in plan.ranks() {
            per_rank_tokens.insert(rank, (Vec::new(), 0));
        }
        for request in requests {
            if request.tokens == 0 {
                return Err(named(format!(
                    "per-rank kv ledger: request {} has zero KV rows; an empty request cannot be \
                     accounted",
                    request.request
                )));
            }
            if seen.insert(request.request, true).is_some() {
                return Err(named(format!(
                    "per-rank kv ledger: request {} appears twice in the ledger input",
                    request.request
                )));
            }
            let owner = own.owner_rank(request.request)?;
            let slot = per_rank_tokens.get_mut(&owner).ok_or_else(|| {
                named(format!(
                    "per-rank kv ledger: request {} is owned by rank {owner}, which is not bound \
                     by the plan's rank set <{}>",
                    request.request,
                    plan.ranks()
                        .iter()
                        .map(|r| r.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                ))
            })?;
            slot.0.push(request.request);
            slot.1 = slot.1.checked_add(request.tokens).ok_or_else(|| {
                named(format!(
                    "per-rank kv ledger: rank {owner} token count overflows at request {}",
                    request.request
                ))
            })?;
        }
        let mut rows = Vec::with_capacity(plan.ranks().len());
        for &rank in plan.ranks() {
            let (requests, tokens) = per_rank_tokens
                .get(&rank)
                .cloned()
                .expect("every plan rank has a slot");
            let row = Self::row_for(rank, requests, tokens, &geometry, &budget, policy)?;
            row.check_layers()?;
            rows.push(row);
        }
        Ok(Self {
            cards: plan.cards(),
            ranks: plan.ranks().to_vec(),
            geometry,
            budget,
            rows,
        })
    }

    fn row_for(
        rank: u8,
        requests: Vec<u32>,
        tokens: u64,
        geometry: &LedgerGeometry,
        budget: &RankTierBudget,
        policy: SpillPolicy,
    ) -> DpAttnResult<RankKvRows> {
        let kv_rows = tokens.checked_mul(geometry.layers as u64).ok_or_else(|| {
            named(format!(
                "per-rank kv ledger: rank {rank} KV row count overflows (tokens={tokens} \
                 layers={})",
                geometry.layers
            ))
        })?;
        let kv_bytes = kv_rows
            .checked_mul(geometry.kv_row_bytes as u64)
            .ok_or_else(|| {
                named(format!(
                    "per-rank kv ledger: rank {rank} KV byte count overflows (rows={kv_rows} \
                     row_bytes={})",
                    geometry.kv_row_bytes
                ))
            })?;
        let indexer_k_rows = tokens
            .checked_mul(geometry.full_layer_count() as u64)
            .ok_or_else(|| {
                named(format!(
                    "per-rank kv ledger: rank {rank} indexer-K row count overflows (tokens={tokens} \
                     full_layers={})",
                    geometry.full_layer_count()
                ))
            })?;
        let indexer_k_bytes = indexer_k_rows
            .checked_mul(geometry.indexer_row_bytes as u64)
            .ok_or_else(|| {
                named(format!(
                    "per-rank kv ledger: rank {rank} indexer-K byte count overflows (rows={indexer_k_rows} \
                     row_bytes={})",
                    geometry.indexer_row_bytes
                ))
            })?;
        let placement = budget.place(rank, kv_bytes, indexer_k_bytes, policy)?;
        let kv_by_layer = (0..geometry.layers)
            .map(|_| tokens * geometry.kv_row_bytes as u64)
            .collect();
        let indexer_k_by_layer = geometry
            .full_layers
            .iter()
            .map(|&layer| (layer, tokens * geometry.indexer_row_bytes as u64))
            .collect();
        Ok(RankKvRows {
            rank,
            requests,
            tokens,
            kv_rows,
            kv_bytes,
            indexer_k_rows,
            indexer_k_bytes,
            device_bytes: placement.device_bytes,
            host_bytes: placement.host_bytes,
            spilled_bytes: placement.spilled_bytes,
            kv_by_layer,
            indexer_k_by_layer,
        })
    }

    pub const fn cards(&self) -> u8 {
        self.cards
    }

    /// The ledger's rank set: the same `RankPlan` ranks B6 judges, in plan order.
    pub fn ranks(&self) -> &[u8] {
        &self.ranks
    }

    pub fn geometry(&self) -> &LedgerGeometry {
        &self.geometry
    }

    pub const fn budget(&self) -> &RankTierBudget {
        &self.budget
    }

    pub fn rows(&self) -> &[RankKvRows] {
        &self.rows
    }

    /// One rank's row. A rank outside the ledger's set is refused by name: the
    /// per-rank quantity never falls back to a global or divided scalar.
    pub fn row(&self, rank: u8) -> DpAttnResult<&RankKvRows> {
        self.rows.iter().find(|r| r.rank == rank).ok_or_else(|| {
            named(format!(
                "per-rank kv ledger: rank {rank} is not bound by the plan's rank set <{}>",
                self.ranks
                    .iter()
                    .map(|r| r.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ))
        })
    }

    /// The sum over bound ranks: the global footprint the per-rank rows add up to.
    pub fn total_bytes(&self) -> u64 {
        self.rows.iter().map(|r| r.total_bytes()).sum()
    }

    pub fn total_tokens(&self) -> u64 {
        self.rows.iter().map(|r| r.tokens).sum()
    }

    fn ranks_field(&self) -> String {
        format!(
            "<{}>",
            self.ranks
                .iter()
                .map(|r| r.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )
    }

    /// The per-rank witness line. Every byte is recomputable from `tokens` and the
    /// frozen row geometry; the tier split is recomputable from the declared
    /// budgets, which [`check_witness_line`] compares against the real budget.
    pub fn line(&self, rank: u8) -> DpAttnResult<String> {
        let row = self.row(rank)?;
        Ok(format!(
            "mimo26f-p5d5-kv-ledger detail cards={} rank={} ranks={} tokens={} layers={} \
             full_layers={} topk={} kv_row_bytes={} indexer_row_bytes={} kv_rows={} kv_bytes={} \
             indexer_k_rows={} indexer_bytes={} device_bytes={} host_bytes={} spilled={} \
             device_budget={} host_budget={} budget={} judge=fit",
            self.cards,
            rank,
            self.ranks_field(),
            row.tokens,
            self.geometry.layers,
            self.geometry.full_layer_count(),
            self.geometry.index_topk,
            self.geometry.kv_row_bytes,
            self.geometry.indexer_row_bytes,
            row.kv_rows,
            row.kv_bytes,
            row.indexer_k_rows,
            row.indexer_k_bytes,
            row.device_bytes,
            row.host_bytes,
            row.spilled_bytes,
            self.budget.device_bytes,
            self.budget.host_bytes,
            self.budget.total_bytes,
        ))
    }

    /// Every bound rank's witness line, in plan order.
    pub fn lines(&self) -> Vec<String> {
        self.rows
            .iter()
            .map(|row| self.line(row.rank).expect("a row exists for every rank in the set"))
            .collect()
    }
}

/// A witness line that has been recomputed and accepted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedLedgerRow {
    pub cards: u8,
    pub rank: u8,
    pub ranks: Vec<u8>,
    pub tokens: u64,
    pub kv_rows: u64,
    pub kv_bytes: u64,
    pub indexer_k_rows: u64,
    pub indexer_k_bytes: u64,
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub spilled_bytes: u64,
    pub total_bytes: u64,
}

const LEDGER_PREFIX: &str = "mimo26f-p5d5-kv-ledger detail ";

fn parse_fields(line: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for token in line.split_whitespace() {
        if let Some((key, value)) = token.split_once('=') {
            out.insert(key.to_string(), value.to_string());
        }
    }
    out
}

fn field_number(fields: &BTreeMap<String, String>, key: &str) -> DpAttnResult<u64> {
    let raw = fields.get(key).ok_or_else(|| {
        named(format!(
            "per-rank kv ledger: the witness line is missing {key}"
        ))
    })?;
    raw.parse::<u64>().map_err(|_| {
        named(format!(
            "per-rank kv ledger: the witness line's {key}={raw} is not a byte count"
        ))
    })
}

/// Recompute a witness line and accept it only when every number adds up.
///
/// `expected_cards` is the rank-set key: the line's `cards` must equal it and its
/// `ranks=<...>` must be exactly `0..expected_cards`, so a ledger keyed to a
/// different rank set than the one B6 judges is refused. `geometry` and `budget`
/// are the real values: a line that declares different geometry or a wider budget
/// is refused instead of being believed.
pub fn check_witness_line(
    geometry: &LedgerGeometry,
    expected_cards: u8,
    budget: &RankTierBudget,
    line: &str,
) -> DpAttnResult<CheckedLedgerRow> {
    if !line.starts_with(LEDGER_PREFIX) {
        return Err(named(format!(
            "per-rank kv ledger: not a `{LEDGER_PREFIX}` witness line: {line}"
        )));
    }
    let fields = parse_fields(line);
    let judge = fields
        .get("judge")
        .ok_or_else(|| named("per-rank kv ledger: the witness line carries no judge token".to_string()))?;
    if judge != "fit" {
        return Err(named(format!(
            "per-rank kv ledger: the witness line's judge={judge} is not `fit`"
        )));
    }
    let cards = field_number(&fields, "cards")?;
    if cards != expected_cards as u64 {
        return Err(named(format!(
            "per-rank kv ledger: the witness line is keyed to cards={cards}, but the judged rank set \
             has {expected_cards}"
        )));
    }
    let rank = field_number(&fields, "rank")?;
    let ranks_raw = fields
        .get("ranks")
        .ok_or_else(|| named("per-rank kv ledger: the witness line is missing ranks".to_string()))?;
    let ranks_text = ranks_raw
        .strip_prefix('<')
        .and_then(|v| v.strip_suffix('>'))
        .ok_or_else(|| {
            named(format!(
                "per-rank kv ledger: the witness line's ranks={ranks_raw} is not <a,b,...>"
            ))
        })?;
    let mut ranks = Vec::new();
    for part in ranks_text.split(',') {
        let value = part.parse::<u64>().map_err(|_| {
            named(format!(
                "per-rank kv ledger: the witness line's ranks entry {part} is not a rank"
            ))
        })?;
        if value >= cards {
            return Err(named(format!(
                "per-rank kv ledger: rank {value} is outside the line's own cards={cards}"
            )));
        }
        ranks.push(value as u8);
    }
    let expected: Vec<u8> = (0..expected_cards).collect();
    if ranks != expected {
        return Err(named(format!(
            "per-rank kv ledger: the witness line's rank set <{}> is not the judged set <{}>",
            ranks.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(","),
            expected.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(",")
        )));
    }
    if !ranks.contains(&(rank as u8)) || rank >= cards {
        return Err(named(format!(
            "per-rank kv ledger: the witness line's rank={rank} is not in its own rank set"
        )));
    }

    let layers = field_number(&fields, "layers")?;
    let full_layers = field_number(&fields, "full_layers")?;
    let topk = field_number(&fields, "topk")?;
    let kv_row_bytes = field_number(&fields, "kv_row_bytes")?;
    let indexer_row_bytes = field_number(&fields, "indexer_row_bytes")?;
    if layers != geometry.layers as u64
        || full_layers != geometry.full_layer_count() as u64
        || topk != geometry.index_topk as u64
        || kv_row_bytes != geometry.kv_row_bytes as u64
        || indexer_row_bytes != geometry.indexer_row_bytes as u64
    {
        return Err(named(format!(
            "per-rank kv ledger: the witness line's geometry (layers={layers} \
             full_layers={full_layers} topk={topk} kv_row_bytes={kv_row_bytes} \
             indexer_row_bytes={indexer_row_bytes}) is not the frozen geometry \
             (layers={} full_layers={} topk={} kv_row_bytes={} indexer_row_bytes={})",
            geometry.layers,
            geometry.full_layer_count(),
            geometry.index_topk,
            geometry.kv_row_bytes,
            geometry.indexer_row_bytes
        )));
    }
    let tokens = field_number(&fields, "tokens")?;
    let kv_rows = field_number(&fields, "kv_rows")?;
    let kv_bytes = field_number(&fields, "kv_bytes")?;
    let indexer_k_rows = field_number(&fields, "indexer_k_rows")?;
    let indexer_k_bytes = field_number(&fields, "indexer_bytes")?;
    let overflow = || {
        named(format!(
            "per-rank kv ledger: rank {rank} tokens={tokens} overflow the recomputation"
        ))
    };
    let expected_kv_rows = tokens
        .checked_mul(geometry.layers as u64)
        .ok_or_else(overflow)?;
    let expected_kv_bytes = expected_kv_rows
        .checked_mul(geometry.kv_row_bytes as u64)
        .ok_or_else(overflow)?;
    let expected_indexer_rows = tokens
        .checked_mul(geometry.full_layer_count() as u64)
        .ok_or_else(overflow)?;
    let expected_indexer_bytes = expected_indexer_rows
        .checked_mul(geometry.indexer_row_bytes as u64)
        .ok_or_else(overflow)?;
    if kv_rows != expected_kv_rows
        || kv_bytes != expected_kv_bytes
        || indexer_k_rows != expected_indexer_rows
        || indexer_k_bytes != expected_indexer_bytes
    {
        return Err(named(format!(
            "per-rank kv ledger: rank {rank} bytes do not add up: line says kv_rows={kv_rows} \
             kv_bytes={kv_bytes} indexer_k_rows={indexer_k_rows} indexer_bytes={indexer_k_bytes}, \
             recomputed from tokens={tokens} kv_rows={expected_kv_rows} \
             kv_bytes={expected_kv_bytes} indexer_k_rows={expected_indexer_rows} \
             indexer_bytes={expected_indexer_bytes}"
        )));
    }

    let device_bytes = field_number(&fields, "device_bytes")?;
    let host_bytes = field_number(&fields, "host_bytes")?;
    let spilled = field_number(&fields, "spilled")?;
    let total = device_bytes
        .checked_add(host_bytes)
        .ok_or_else(|| named("per-rank kv ledger: the line's tier split overflows".to_string()))?;
    let expected_total = expected_kv_bytes
        .checked_add(expected_indexer_bytes)
        .ok_or_else(overflow)?;
    if total != expected_total {
        return Err(named(format!(
            "per-rank kv ledger: rank {rank} tier split does not add up: device={device_bytes} + \
             host={host_bytes} = {total}, but kv+indexer = {expected_total}"
        )));
    }
    if spilled != host_bytes {
        return Err(named(format!(
            "per-rank kv ledger: rank {rank} records spilled={spilled}, but its host tier holds \
             {host_bytes}"
        )));
    }
    let device_budget = field_number(&fields, "device_budget")?;
    let host_budget = field_number(&fields, "host_budget")?;
    let budget_field = field_number(&fields, "budget")?;
    if device_budget != budget.device_bytes()
        || host_budget != budget.host_bytes()
        || budget_field != budget.total_bytes()
    {
        return Err(named(format!(
            "per-rank kv ledger: rank {rank} declares a budget (device={device_budget} \
             host={host_budget} total={budget_field}) that is not the judged budget (device={} \
             host={} total={})",
            budget.device_bytes(),
            budget.host_bytes(),
            budget.total_bytes()
        )));
    }
    let placement = budget.place(rank as u8, expected_kv_bytes, expected_indexer_bytes, SpillPolicy::Spill)?;
    if placement.device_bytes() != device_bytes
        || placement.host_bytes() != host_bytes
        || placement.spilled_bytes() != spilled
    {
        return Err(named(format!(
            "per-rank kv ledger: rank {rank} was placed device={device_bytes} host={host_bytes} \
             spilled={spilled}, but the tier policy places device={} host={} spilled={}",
            placement.device_bytes(),
            placement.host_bytes(),
            placement.spilled_bytes()
        )));
    }
    Ok(CheckedLedgerRow {
        cards: cards as u8,
        rank: rank as u8,
        ranks,
        tokens,
        kv_rows,
        kv_bytes,
        indexer_k_rows,
        indexer_k_bytes,
        device_bytes,
        host_bytes,
        spilled_bytes: spilled,
        total_bytes: total,
    })
}

/// The real 1M single-sequence token count, re-exported so a caller does not
/// re-type it.
pub const LEDGER_ONE_M_TOKENS: u64 = ONE_M_TOKENS as u64;
