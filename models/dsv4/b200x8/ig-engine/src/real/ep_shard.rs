//! E1 (expert-shard placement + KV-pool expansion): model-side owner map,
//! fail-loud per-card weight ledger and KV-capacity accounting.
//!
//! Three pieces, all default-OFF (nothing runs unless IG_EP_SHARD is set):
//!
//! * **E1a subset loading** - EpShard (rank/world) + a private ShardPlan
//!   (expert -> rank). The engine only admits/warm-loads the experts this
//!   rank owns, and Model::read_expert_bytes rejects non-owned experts.
//!   ig-ep-cli drives the same owner map, so placement and the runtime mask
//!   cannot drift.
//! * **E1b placement plan + OOM ledger** - heat-aware greedy placement ported
//!   from the feature-gated crates/inferground-engine/src/ep.rs::EpPlan::build
//!   (contiguous index split is the default, matching the existing EP lane),
//!   plus CardBudget::check (worst-card weight bytes <= capacity - reserve)
//!   so an over-budget shard fails loud instead of OOMing mid-run.
//! * **E1c KV accounting** - kv_bytes/extra_kv_tokens turn the HBM a shard
//!   frees into an exact KV token budget for the report.
//!
//! Red lines honoured here: model-side only (models/dsv4/b200x8/**), no crates
//! signature change, IG_TIERS is NOT revived (a sharded run simply skips the
//! tier planner, see build_tiers), and the single-card default path is
//! bit-for-bit unchanged when IG_EP_SHARD is unset.

use super::{Attn, Ffn, Result};

/// Bytes per GiB as f64 (matches the engine-wide reporting convention).
pub(crate) const GIB: f64 = (1u64 << 30) as f64;
/// Extra cache budget above the exact owner working set so a few small slabs
/// still fit the pooled slot size.
pub(crate) const SHARD_CACHE_SLACK: usize = 64 << 20;

/// How the expert -> rank map is derived.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanMode {
    /// Contiguous blocks e / (n_expert/world), identical to the historical
    /// ig-ep-cli mask. No heat data required.
    Contiguous,
    /// Heat-aware greedy split (port of EpPlan::build).
    Heat,
}

impl PlanMode {
    fn from_env() -> PlanMode {
        match std::env::var("IG_EP_PLAN").ok().as_deref() {
            Some("heat") => PlanMode::Heat,
            _ => PlanMode::Contiguous,
        }
    }
}

/// Sharded-run configuration: one process serves one rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EpShard {
    pub rank: u32,
    pub world: u32,
}

impl EpShard {
    /// IG_EP_SHARD=<world> opt-in; IG_EP_RANK selects the rank (default 0).
    fn from_env() -> Option<EpShard> {
        let world = std::env::var("IG_EP_SHARD")
            .ok()?
            .trim()
            .parse::<u32>()
            .ok()?;
        if world < 2 {
            return None;
        }
        let rank = std::env::var("IG_EP_RANK")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0);
        if rank >= world {
            return None;
        }
        Some(EpShard { rank, world })
    }
}

/// Deterministic expert -> rank placement plan.
#[derive(Debug, Clone)]
#[allow(dead_code)] // heat_per_card/mode are diagnostics kept for the report
pub(crate) struct ShardPlan {
    cards: usize,
    /// expert id -> owner rank.
    owner: Vec<u8>,
    /// per-rank owned expert ids (ascending for deterministic diagnostics).
    per_card: Vec<Vec<u32>>,
    /// per-rank accumulated heat (load-balance diagnostic; all 0 for contiguous).
    heat_per_card: Vec<u64>,
    /// global heat sum (conserved across the split).
    total_heat: u64,
    mode: PlanMode,
}

impl ShardPlan {
    /// Contiguous block split: owner(e) = min(e / (n_expert/world), world-1).
    /// This reproduces the ig-ep-cli experts_per_rank mask exactly.
    fn build_contiguous(n_expert: usize, cards: usize) -> ShardPlan {
        let per = (n_expert / cards).max(1);
        let mut owner = vec![0u8; n_expert];
        let mut per_card: Vec<Vec<u32>> = vec![Vec::new(); cards];
        for e in 0..n_expert {
            let c = (e / per).min(cards - 1);
            owner[e] = c as u8;
            per_card[c].push(e as u32);
        }
        ShardPlan {
            cards,
            owner,
            per_card,
            heat_per_card: vec![0; cards],
            total_heat: 0,
            mode: PlanMode::Contiguous,
        }
    }

    /// Heat-aware greedy split: sort experts by descending heat (stable by id)
    /// and assign each to the currently least-loaded rank. Falls back to a
    /// round-robin when there is no heat data.
    fn build_heat(heat: &[u64], cards: usize) -> ShardPlan {
        assert!(cards > 0, "ShardPlan::build_heat: cards must be > 0");
        let n = heat.len();
        let total_heat: u64 = heat.iter().sum();
        let mut owner = vec![0u8; n];
        let mut per_card: Vec<Vec<u32>> = vec![Vec::new(); cards];
        let mut heat_per_card = vec![0u64; cards];
        if total_heat == 0 {
            for e in 0..n {
                let c = e % cards;
                owner[e] = c as u8;
                per_card[c].push(e as u32);
            }
        } else {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_unstable_by_key(|&e| std::cmp::Reverse(heat[e]));
            for e in order {
                let mut c = 0usize;
                for k in 1..cards {
                    if heat_per_card[k] < heat_per_card[c] {
                        c = k;
                    }
                }
                owner[e] = c as u8;
                per_card[c].push(e as u32);
                heat_per_card[c] += heat[e];
            }
        }
        for list in &mut per_card {
            list.sort_unstable();
        }
        ShardPlan {
            cards,
            owner,
            per_card,
            heat_per_card,
            total_heat,
            mode: PlanMode::Heat,
        }
    }

    pub(crate) fn cards(&self) -> usize {
        self.cards
    }

    pub(crate) fn n_expert(&self) -> usize {
        self.owner.len()
    }

    pub(crate) fn owner(&self, expert: usize) -> usize {
        self.owner[expert] as usize
    }

    pub(crate) fn per_card(&self) -> &[Vec<u32>] {
        &self.per_card
    }

    pub(crate) fn total_heat(&self) -> u64 {
        self.total_heat
    }
}


/// Routed-expert triple bytes for one expert (fused gate/up shares one slab).
fn triple_bytes(
    gate: &super::ExpertTensor,
    up: &super::ExpertTensor,
    down: &super::ExpertTensor,
    fused_up_off: u64,
) -> u64 {
    gate.expert_bytes
        + if fused_up_off != 0 {
            0
        } else {
            up.expert_bytes
        }
        + down.expert_bytes
}




/// Number of routed experts this rank owns.
pub(crate) fn owner_expert_count(plan: &ShardPlan, rank: usize) -> usize {
    plan.per_card().get(rank).map(|v| v.len()).unwrap_or(0)
}

/// Per-rank expert bytes for a synthetic per-expert byte table. Pure host: the
/// unit-test invariant is that the split conserves the total byte count.
pub(crate) fn per_rank_expert_bytes(plan: &ShardPlan, expert_bytes: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; plan.cards()];
    for e in 0..plan.n_expert() {
        let b = expert_bytes.get(e).copied().unwrap_or(0);
        let c = plan.owner(e);
        out[c] = out[c].saturating_add(b);
    }
    out
}


/// One per-card weight ledger entry (bytes).
#[derive(Debug, Clone, Copy)]
pub(crate) struct CardBudget {
    pub card_bytes: u64,
    pub expert_bytes: u64,
    pub other_bytes: u64,
    pub reserve_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BudgetVerdict {
    Fits { headroom: u64 },
    Over { over_by: u64 },
}

impl CardBudget {
    pub(crate) fn need(&self) -> u64 {
        self.expert_bytes
            .saturating_add(self.other_bytes)
            .saturating_add(self.reserve_bytes)
    }

    /// Fail-loud verdict: Over means the worst card cannot hold the shard.
    pub(crate) fn check(&self) -> BudgetVerdict {
        if self.need() <= self.card_bytes {
            BudgetVerdict::Fits {
                headroom: self.card_bytes - self.need(),
            }
        } else {
            BudgetVerdict::Over {
                over_by: self.need() - self.card_bytes,
            }
        }
    }
}



/// Largest context (in tokens) that freed_bytes can add to the KV pool.
pub(crate) fn extra_kv_tokens(freed_bytes: u64, kv_bytes_per_token: u64) -> u64 {
    if kv_bytes_per_token == 0 {
        0
    } else {
        freed_bytes / kv_bytes_per_token
    }
}


/// A2.9 step 2-2: static device residence for the routed experts one EP rank
/// owns. Built once per Model (the first State, env-gated by
/// IG_EP_STATIC_DEV): every owned gate/up/down slab is read once and copied
/// into the arena, and a flat [n_layer][n_expert] ExpertPtrs table points at
/// them. Non-owned experts stay NULL. gather_ptrs then turns the device
/// selected buffer into the per-slot pointers the slot-indexed MoE kernels
/// consume, so a sharded rank never builds a host distinct/ptrs. Default off:
/// without the env var nothing is allocated and the old path is byte-identical.
#[allow(dead_code)] // arena owns the pointed-to slabs; the counters are diagnostics
pub(crate) struct EpStaticDev {
    /// Flat [n_layer][n_expert] ExpertPtrs on the rank's primary device.
    pub table: ig_kernels::DeviceBuf,
    /// Backing store of the resident owned slabs (layer/expert-major).
    pub arena: ig_kernels::DeviceBuf,
    /// Owned experts whose triple landed in the arena.
    pub n_resident: usize,
    /// Arena bytes (diagnostics).
    pub bytes: u64,
    /// S4-lite-K2 (a): tensor-major slab index when `IG_MOE_MMQ_EP=1`.
    pub mmq: Option<EpStaticMmq>,
}

/// S4-lite-K2 (a): the grouped-MMQ view of the static arena. With
/// `IG_MOE_MMQ_EP=1` the arena is built tensor-major, so for each MoE layer
/// and each of gate/up/down the owned experts form one contiguous
/// `[n_local][out][in]` slab whose channel stride is exactly `expert_bytes` -
/// the fixed stride the MMQ `ids_dst`/`expert_bounds` entry needs. The same
/// per-expert pointers still go into `table`, so the legacy dp4a kernels keep
/// working on the same arena and an MMQ refusal can fall back byte for byte.
pub(crate) struct EpStaticMmq {
    /// (layer, [gate, up, down] byte offset inside `arena`), layer-ascending.
    pub slabs: Vec<(usize, [usize; 3])>,
    /// Device i32 [n_expert]: global expert id -> slab channel, -1 not owned.
    pub local_of_expert: ig_kernels::DeviceBuf,
    /// Slab channels (owned experts) and the per-matrix quant codes.
    pub n_local: u32,
    pub quants: [u32; 3],
    /// Per-matrix expert slab bytes, the MMQ channel stride contract.
    pub expert_bytes: [u64; 3],
    /// Per-matrix output width (rows per expert), the dst row stride.
    pub out_dims: [u32; 3],
}

impl EpStaticMmq {
    /// Byte offset of the (gate, up, down) slabs of `layer` inside the arena.
    pub fn slab_off(&self, layer: usize) -> Option<[usize; 3]> {
        self.slabs
            .binary_search_by_key(&layer, |&(il, _)| il)
            .ok()
            .map(|i| self.slabs[i].1)
    }
}

/// A2.10 5-1: capture-time snapshot of `IG_EP_STATIC_DEV`. 0 = live env (the
/// default; only set when the EP whole-step graph is armed), 1 = forced off,
/// 2 = forced on. With the graph off this is a plain live env read and the
/// default path is bit-identical.
static STATIC_DEV_SNAP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// S4-lite-K2 (a): capture-time snapshot of `IG_MOE_MMQ_EP`, same 0/1/2
/// discipline as `IG_EP_STATIC_DEV` above. Unset (or `=0`) keeps every byte of
/// the default expert chain untouched.
static MMQ_EP_SNAP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Freeze `IG_MOE_MMQ_EP` for the capture window and return its value.
pub(crate) fn snapshot_mmq_ep() -> bool {
    let on = std::env::var("IG_MOE_MMQ_EP")
        .map(|v| v != "0")
        .unwrap_or(false);
    MMQ_EP_SNAP.store(
        if on { 2 } else { 1 },
        std::sync::atomic::Ordering::Relaxed,
    );
    on
}

/// True when the grouped-MMQ Q8-static expert chain is requested. An explicit
/// `IG_MOE_MMQ_EP=0` is off, and an unset variable is off.
pub(crate) fn mmq_ep_enabled() -> bool {
    match MMQ_EP_SNAP.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => std::env::var("IG_MOE_MMQ_EP")
            .map(|v| v != "0")
            .unwrap_or(false),
    }
}

/// Freeze `IG_EP_STATIC_DEV` for the capture window and return its value.
pub(crate) fn snapshot_static_dev() -> bool {
    let on = std::env::var("IG_EP_STATIC_DEV")
        .map(|v| v != "0")
        .unwrap_or(false);
    STATIC_DEV_SNAP.store(
        if on { 2 } else { 1 },
        std::sync::atomic::Ordering::Relaxed,
    );
    on
}

/// True when the static EP device table is requested. IG_EP_STATIC_DEV=0 keeps
/// it off, so an explicit zero is not read as "on".
pub(crate) fn static_dev_enabled() -> bool {
    match STATIC_DEV_SNAP.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => std::env::var("IG_EP_STATIC_DEV")
            .map(|v| v != "0")
            .unwrap_or(false),
    }
}


/// Contiguous owner mask, identical to ig-ep-cli's experts_per_rank split
/// (expert / (n_expert/world), clamped so an uneven tail still lands on the
/// last rank). Pure host so the CPU red line can lock the arithmetic.
pub(crate) fn contiguous_owner(e: u32, n_expert: u32, world: u32, rank: u32) -> bool {
    if world < 2 || rank >= world || e >= n_expert {
        return false;
    }
    let per = (n_expert / world).max(1);
    (e / per).min(world - 1) == rank
}

/// One owned expert triple's byte layout inside EpStaticDev::arena.
struct EpSlab {
    layer: usize,
    expert: u32,
    gate_off: usize,
    up_off: Option<usize>,
    down_off: usize,
    fused_up_off: u64,
}

fn align256(x: usize) -> usize {
    (x + 255) & !255
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_plan_matches_block_mask() {
        let p = ShardPlan::build_contiguous(256, 8);
        assert_eq!(p.n_expert(), 256);
        assert_eq!(p.cards(), 8);
        for e in 0..256 {
            assert_eq!(p.owner(e), e / 32);
        }
        let mut seen = vec![0u8; 256];
        for c in 0..8 {
            for &e in &p.per_card()[c] {
                seen[e as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&x| x == 1));
    }

    #[test]
    fn contiguous_plan_covers_tail_for_uneven_split() {
        let p = ShardPlan::build_contiguous(10, 4);
        let mut seen = vec![0u8; 10];
        for c in 0..4 {
            for &e in &p.per_card()[c] {
                seen[e as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&x| x == 1));
        assert_eq!(p.owner(9), 3);
    }

    #[test]
    fn heat_plan_conserves_experts_and_heat() {
        let heat: Vec<u64> = (0..64).map(|e| ((e * 7) % 13) as u64).collect();
        let p = ShardPlan::build_heat(&heat, 8);
        let mut seen = vec![0u8; 64];
        for c in 0..8 {
            for &e in &p.per_card()[c] {
                seen[e as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&x| x == 1));
        assert_eq!(p.total_heat(), heat.iter().sum::<u64>());
    }

    #[test]
    fn heat_plan_no_heat_falls_back_to_round_robin() {
        let p = ShardPlan::build_heat(&[0u64; 16], 4);
        for e in 0..16 {
            assert_eq!(p.owner(e), e % 4);
        }
    }

    #[test]
    fn budget_verdict_fits_and_over() {
        let fits = CardBudget {
            card_bytes: 1000,
            expert_bytes: 400,
            other_bytes: 300,
            reserve_bytes: 200,
        };
        assert_eq!(fits.check(), BudgetVerdict::Fits { headroom: 100 });
        let over = CardBudget {
            card_bytes: 1000,
            expert_bytes: 900,
            other_bytes: 300,
            reserve_bytes: 200,
        };
        assert_eq!(over.check(), BudgetVerdict::Over { over_by: 400 });
    }

    #[test]
    fn extra_kv_tokens_divides_by_per_token_cost() {
        assert_eq!(extra_kv_tokens(1 << 30, 1 << 20), 1024);
        assert_eq!(extra_kv_tokens(1 << 30, 0), 0);
    }

    #[test]
    fn contiguous_owner_matches_ds_ep_cli_blocks() {
        // n=256, world=8 -> the historical e/32 == rank mask, each expert once.
        for e in 0..256u32 {
            assert_eq!(contiguous_owner(e, 256, 8, e / 32), true);
            for r in 0..8u32 {
                assert_eq!(contiguous_owner(e, 256, 8, r), r == e / 32);
            }
        }
        // Uneven tail stays owned (world=4, n=10 -> per=2, e=9 lands on rank 3).
        assert!(contiguous_owner(9, 10, 4, 3));
        assert!(!contiguous_owner(9, 10, 4, 2));
        // world=1 or out-of-range rank owns nothing (gate is off upstream).
        assert!(!contiguous_owner(0, 256, 1, 0));
        assert!(!contiguous_owner(0, 256, 8, 9));
        assert!(!contiguous_owner(256, 256, 8, 0));
    }

    #[test]
    fn per_rank_bytes_conserve_the_total() {
        let heat: Vec<u64> = (0..64).map(|e| e as u64 + 1).collect();
        let sizes: Vec<u64> = (0..64).map(|e| 1000 + (e as u64) * 7).collect();
        for plan in [
            ShardPlan::build_contiguous(64, 8),
            ShardPlan::build_heat(&heat, 8),
        ] {
            let per = per_rank_expert_bytes(&plan, &sizes);
            assert_eq!(per.iter().sum::<u64>(), sizes.iter().sum::<u64>());
        }
    }

    #[test]
    fn placement_is_deterministic() {
        let heat: Vec<u64> = (0..64).map(|e| ((e * 11) % 17) as u64).collect();
        let a = ShardPlan::build_heat(&heat, 8);
        let b = ShardPlan::build_heat(&heat, 8);
        for e in 0..64 {
            assert_eq!(a.owner(e), b.owner(e));
        }
    }

}
