//! Online expert balance (`IG_PRO_R3_EXPERT_BALANCE=1`, default off; measured on the official
//! benchmark: +1.65% against the same-day baseline, prefill and decode steps both 1.8% shorter):
//! the host side. A MegaMoE call ends when its busiest rank ends, and which experts are hot depends
//! on the traffic, so the engine counts the routed tokens of every expert during prefill and, every
//! few prefill steps, trades expert slots between ranks until no trade lowers the busiest rank
//! enough. Only where an expert lives changes (`physical / 48` is the owning rank). In the
//! score-routed layers the expert's row of the router gate and its bias move to the same slot index
//! on every rank, so those routers emit physical ids themselves; the three hash-routed layers keep
//! logical ids from their token table and a device table maps them.
//!
//! This module is pure bookkeeping, identical on every rank: the logical -> physical map, the
//! decayed token history, the trade plan and its split into batches. Every rank computes the plan
//! from the same gathered counts with the same arithmetic; the runtime compares the plan
//! fingerprints of the eight ranks before any weight moves.

use super::{pro_nccl::ProNccl, DeviceBuf, Result};
use std::ffi::c_void;

pub const EXPERTS: usize = 384;
pub const LOCAL: usize = 48;
pub const RANKS: usize = 8;
/// The 61 main layers and the NextN layer.
pub const LAYERS: usize = super::pro_native::PRO_NEXTN_LAYER + 1;

/// When and how much to trade. Chosen on recorded prefill routes of the official benchmark
/// followed by GSM8K-1000 and 1,000 code-continuation prompts: with a decaying history and an
/// update every few steps the placement caught up within 8-16 steps of each change of workload
/// and was never worse than leaving the experts where they were.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    /// The history keeps this share per all-rank prefill step.
    pub decay: f64,
    /// All-rank prefill steps between updates inside a prefill run; a run's end always updates.
    pub cadence: usize,
    /// Trades per layer and update.
    pub max_swaps: usize,
    /// A trade must lower the busiest rank by this share of the mean rank load.
    pub min_gain: f64,
    /// A layer is left alone while its busiest rank stays within this share above the mean:
    /// the history of a few steps carries that much noise from the prompts of those steps.
    pub trigger: f64,
    /// Decode reads every touched expert once whatever its token count, so a second pass levels
    /// the expected number of experts a rank touches in a full decode step: at most this many
    /// trades per layer and update (0: no such pass),
    pub activity_swaps: usize,
    /// each moving at most this share of the mean rank token load (a barely active expert for
    /// an idle one),
    pub activity_tolerance: f64,
    /// while the busiest rank expects this many more touched experts than the idlest.
    pub activity_gap: f64,
}

/// Routes per layer in a full decode step: the verify graph's rows (64, or 128 with four
/// lanes) on each of the 8 ranks, 6 experts per row.
const DECODE_ROUTES: f64 = (crate::pro_schedule::MTP_VERIFY_LANES * 32 * RANKS * 6) as f64;
/// An activity trade must level at least this much expected touch.
const ACTIVITY_MIN_GAIN: f64 = 0.25;

impl Policy {
    pub const DEFAULT: Self = Self {
        decay: 0.9,
        cadence: 8,
        max_swaps: 8,
        min_gain: 0.01,
        trigger: 0.08,
        activity_swaps: 8,
        activity_tolerance: 0.01,
        activity_gap: 2.0,
    };

    /// `IG_PRO_R3_EXPERT_BALANCE`: unset or `0` is off, `1` the default policy, otherwise
    /// `decay,cadence,max_swaps,min_gain,trigger` (no activity pass) or those five followed by
    /// `activity_swaps,activity_tolerance,activity_gap`.
    pub fn parse(value: Option<&str>) -> Result<Option<Self>> {
        let Some(value) = value.filter(|v| !v.is_empty() && *v != "0") else { return Ok(None) };
        if value == "1" {
            return Ok(Some(Self::DEFAULT));
        }
        let fields: Vec<&str> = value.split(',').collect();
        let (base, activity) = match fields.len() {
            5 => (&fields[..], None),
            8 => (&fields[..5], Some(&fields[5..])),
            _ => return Err("IG_PRO_R3_EXPERT_BALANCE must be 1 or five or eight comma-separated policy fields".into()),
        };
        let [decay, cadence, max_swaps, min_gain, trigger] = base else { unreachable!() };
        let (activity_swaps, activity_tolerance, activity_gap) = match activity {
            Some([swaps, tolerance, gap]) => (swaps.parse()?, tolerance.parse()?, gap.parse()?),
            _ => (0, 0.0, 0.0),
        };
        let policy = Self {
            decay: decay.parse()?,
            cadence: cadence.parse()?,
            max_swaps: max_swaps.parse()?,
            min_gain: min_gain.parse()?,
            trigger: trigger.parse()?,
            activity_swaps,
            activity_tolerance,
            activity_gap,
        };
        if !(policy.decay > 0.0 && policy.decay <= 1.0)
            || policy.cadence == 0
            || policy.max_swaps == 0
            || policy.max_swaps > LOCAL
            || !(policy.min_gain > 0.0 && policy.min_gain < 1.0)
            || !(policy.trigger >= 0.0 && policy.trigger < 1.0)
            || policy.activity_swaps > LOCAL
            || (policy.activity_swaps > 0
                && !(policy.activity_tolerance > 0.0 && policy.activity_tolerance < 1.0 && policy.activity_gap > 0.0))
        {
            return Err("IG_PRO_R3_EXPERT_BALANCE policy is out of range".into());
        }
        Ok(Some(policy))
    }
}

/// The contents of two physical expert slots of one layer trade places.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Exchange {
    pub layer: u16,
    pub a: u16,
    pub b: u16,
}

impl Exchange {
    pub fn ranks(&self) -> (usize, usize) {
        (self.a as usize / LOCAL, self.b as usize / LOCAL)
    }
}

/// Where every logical expert lives, and which logical expert every slot holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    physical: Vec<u16>,
    logical: Vec<u16>,
}

impl Placement {
    pub fn identity() -> Self {
        let row: Vec<u16> = (0..EXPERTS as u16).collect();
        Self { physical: row.repeat(LAYERS), logical: row.repeat(LAYERS) }
    }

    /// `rows[layer][logical] = physical`; every row is a permutation of the 384 slots.
    pub fn from_rows(rows: &[Vec<u16>]) -> Result<Self> {
        if rows.len() != LAYERS {
            return Err("Expert placement needs one row per MoE layer".into());
        }
        let mut placement = Self::identity();
        for (layer, row) in rows.iter().enumerate() {
            let mut seen = [false; EXPERTS];
            if row.len() != EXPERTS
                || row.iter().any(|&p| p as usize >= EXPERTS || std::mem::replace(&mut seen[p as usize], true))
            {
                return Err(format!("Expert placement layer {layer} is not a permutation").into());
            }
            for (logical, &physical) in row.iter().enumerate() {
                placement.physical[layer * EXPERTS + logical] = physical;
                placement.logical[layer * EXPERTS + physical as usize] = logical as u16;
            }
        }
        Ok(placement)
    }

    pub fn physical(&self, layer: usize, logical: usize) -> u16 {
        self.physical[layer * EXPERTS + logical]
    }

    pub fn logical(&self, layer: usize, physical: usize) -> u16 {
        self.logical[layer * EXPERTS + physical]
    }

    /// The device table: `layers` x 384 I32, `table[layer][logical] = physical`, identity past
    /// the placed layers.
    pub fn table(&self, layers: usize) -> Vec<i32> {
        let mut table: Vec<i32> = (0..layers * EXPERTS).map(|i| (i % EXPERTS) as i32).collect();
        for (i, &physical) in self.physical.iter().enumerate().take(layers * EXPERTS) {
            table[i] = physical as i32;
        }
        table
    }

    /// Record a finished exchange.
    pub fn apply(&mut self, exchange: &Exchange) {
        let base = exchange.layer as usize * EXPERTS;
        let (a, b) = (base + exchange.a as usize, base + exchange.b as usize);
        let (x, y) = (self.logical[a], self.logical[b]);
        self.logical.swap(a, b);
        self.physical[base + x as usize] = exchange.b;
        self.physical[base + y as usize] = exchange.a;
    }
}

/// Decayed routed-token counts per layer and logical expert.
#[derive(Clone, Debug)]
pub struct History {
    seen: Vec<f64>,
}

impl Default for History {
    fn default() -> Self {
        Self { seen: vec![0.0; LAYERS * EXPERTS] }
    }
}

impl History {
    /// Age the history by `steps` prefill steps and add their counts
    /// (`counts[layer * 384 + logical]`, summed over the ranks).
    pub fn absorb(&mut self, counts: &[u64], steps: usize, decay: f64) -> Result<()> {
        if counts.len() < LAYERS * EXPERTS {
            return Err("Expert balance counts are shorter than the placed layers".into());
        }
        // Repeated multiplication, not powi: the offline reference does the same.
        let mut keep = 1.0f64;
        for _ in 0..steps {
            keep *= decay;
        }
        for (seen, &count) in self.seen.iter_mut().zip(counts) {
            *seen = *seen * keep + count as f64;
        }
        Ok(())
    }

    pub fn layer(&self, layer: usize) -> &[f64] {
        &self.seen[layer * EXPERTS..(layer + 1) * EXPERTS]
    }
}

/// Receiving-rank load max / mean of one layer's counts under a placement (0 for an idle layer).
pub fn imbalance(placement: &Placement, layer: usize, counts: &[f64]) -> f64 {
    let mut load = [0.0f64; RANKS];
    for (logical, &count) in counts.iter().enumerate().take(EXPERTS) {
        load[placement.physical(layer, logical) as usize / LOCAL] += count;
    }
    let total: f64 = load.iter().sum();
    if total > 0.0 { load.iter().cloned().fold(0.0, f64::max) / (total / RANKS as f64) } else { 0.0 }
}

/// The trades of one update, in the order they must take effect. Per layer: move token load
/// from the busiest to the idlest rank with the pair of experts that brings the two closest,
/// until the gain falls under the policy's threshold; then level the expected touched experts
/// the same way with pairs that hardly move tokens. `placement` is not changed.
pub fn plan(placement: &Placement, history: &History, policy: &Policy) -> Vec<Exchange> {
    let mut exchanges = Vec::new();
    for layer in 0..LAYERS {
        let cost = history.layer(layer);
        let mut physical: Vec<u16> = (0..EXPERTS).map(|x| placement.physical(layer, x)).collect();
        let mut load = [0.0f64; RANKS];
        for (x, &p) in physical.iter().enumerate() {
            load[p as usize / LOCAL] += cost[x];
        }
        let mut mean = 0.0f64;
        for value in load {
            mean += value;
        }
        mean /= RANKS as f64;
        let busiest = load.iter().cloned().fold(0.0, f64::max);
        let on = |physical: &[u16], rank: usize| -> Vec<usize> {
            (0..EXPERTS).filter(|&x| physical[x] as usize / LOCAL == rank).collect()
        };
        let token_trades = if busiest < (1.0 + policy.trigger) * mean { 0 } else { policy.max_swaps };
        for _ in 0..token_trades {
            // First maximum and first minimum, as the offline reference picks them.
            let (mut a, mut b) = (0, 0);
            for rank in 1..RANKS {
                if load[rank] > load[a] {
                    a = rank;
                }
                if load[rank] < load[b] {
                    b = rank;
                }
            }
            let gap = load[a] - load[b];
            if gap <= 0.0 {
                break;
            }
            let mut best: Option<(f64, usize, usize, f64)> = None;
            let (on_a, on_b) = (on(&physical, a), on(&physical, b));
            for &x in &on_a {
                for &y in &on_b {
                    let delta = cost[x] - cost[y];
                    if delta > 0.0 && delta < gap {
                        let score = (gap - 2.0 * delta).abs();
                        if best.map_or(true, |(s, ..)| score < s) {
                            best = Some((score, x, y, delta));
                        }
                    }
                }
            }
            let Some((_, x, y, delta)) = best else { break };
            if delta.min(gap - delta) < policy.min_gain * mean {
                break;
            }
            exchanges.push(Exchange { layer: layer as u16, a: physical[x], b: physical[y] });
            physical.swap(x, y);
            load[a] -= delta;
            load[b] += delta;
        }
        // The activity pass: expected touches per decode step from the same history.
        let total = mean * RANKS as f64;
        if policy.activity_swaps == 0 || total <= 0.0 {
            continue;
        }
        let active: Vec<f64> = cost.iter().map(|&c| 1.0 - (-DECODE_ROUTES * c / total).exp()).collect();
        for _ in 0..policy.activity_swaps {
            let mut touch = [0.0f64; RANKS];
            for (x, &p) in physical.iter().enumerate() {
                touch[p as usize / LOCAL] += active[x];
            }
            let (mut a, mut b) = (0, 0);
            for rank in 1..RANKS {
                if touch[rank] > touch[a] {
                    a = rank;
                }
                if touch[rank] < touch[b] {
                    b = rank;
                }
            }
            let gap = touch[a] - touch[b];
            if gap < policy.activity_gap {
                break;
            }
            let mut best: Option<(f64, usize, usize, f64)> = None;
            let (on_a, on_b) = (on(&physical, a), on(&physical, b));
            for &x in &on_a {
                for &y in &on_b {
                    let delta = active[x] - active[y];
                    if delta > 0.0 && delta < gap && (cost[x] - cost[y]).abs() <= policy.activity_tolerance * mean {
                        let score = (gap - 2.0 * delta).abs();
                        if best.map_or(true, |(s, ..)| score < s) {
                            best = Some((score, x, y, delta));
                        }
                    }
                }
            }
            let Some((_, x, y, delta)) = best else { break };
            if delta < ACTIVITY_MIN_GAIN {
                break;
            }
            exchanges.push(Exchange { layer: layer as u16, a: physical[x], b: physical[y] });
            physical.swap(x, y);
        }
    }
    exchanges
}

/// Split a plan into batches that can each run as one round of simultaneous transfers: inside
/// a batch no slot appears twice (every slot is staged before any is overwritten) and no rank
/// takes part in more than `capacity` exchanges (its staging area). Exchanges that share a slot
/// keep their order across batches.
pub fn batches(exchanges: &[Exchange], capacity: usize) -> Vec<Vec<Exchange>> {
    let mut out = Vec::new();
    let mut remaining: Vec<Exchange> = exchanges.to_vec();
    while !remaining.is_empty() {
        let mut batch = Vec::new();
        let mut later = Vec::new();
        let mut touched = std::collections::HashSet::new();
        let mut busy = [0usize; RANKS];
        for exchange in remaining {
            let (ra, rb) = exchange.ranks();
            let (sa, sb) = ((exchange.layer, exchange.a), (exchange.layer, exchange.b));
            let free = !touched.contains(&sa) && !touched.contains(&sb)
                && busy[ra] < capacity && busy[rb] < capacity && ra != rb;
            // Taken or not, later exchanges on these slots must wait for this one.
            touched.insert(sa);
            touched.insert(sb);
            if free {
                busy[ra] += 1;
                busy[rb] += 1;
                batch.push(exchange);
            } else {
                later.push(exchange);
            }
        }
        assert!(!batch.is_empty(), "an exchange inside one rank or a zero capacity cannot be batched");
        out.push(batch);
        remaining = later;
    }
    out
}

/// FNV-1a over a plan: the ranks compare it before moving weights.
pub fn fingerprint(exchanges: &[Exchange]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |value: u16| {
        for byte in value.to_le_bytes() {
            hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for exchange in exchanges {
        eat(exchange.layer);
        eat(exchange.a);
        eat(exchange.b);
    }
    hash ^ exchanges.len() as u64
}

const GATE_ROW_BYTES: usize = 7168 * 2;
/// Per layer in the router check buffer: 384 U64 row checksums, then the 384 bias words.
const ROUTER_CHECK_BYTES: usize = EXPERTS * 12;

thread_local! {
    // The score routers of this rank, per layer (gate address, bias address).
    static ROUTERS: std::cell::RefCell<Vec<Option<(usize, usize)>>> = std::cell::RefCell::new(vec![None; LAYERS]);
}

/// The switch, read once: routers register only when the balance is on.
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(Policy::parse(std::env::var("IG_PRO_R3_EXPERT_BALANCE").ok().as_deref()), Ok(Some(_)))
    })
}

/// Register a score router of this rank: its BF16 gate (384 x 7168, one row per expert) and
/// F32 bias (384). From then on its rows follow their experts and it emits physical ids.
pub(super) fn register_router(layer: usize, gate: &DeviceBuf, bias: &DeviceBuf) -> Result<()> {
    if layer >= LAYERS || gate.bytes() != EXPERTS * GATE_ROW_BYTES || bias.bytes() != EXPERTS * 4 {
        return Err("Expert balance router registration differs".into());
    }
    ROUTERS.with(|routers| {
        let mut routers = routers.borrow_mut();
        if routers[layer].is_some() {
            return Err("Expert balance router registered twice".into());
        }
        routers[layer] = Some((gate.ptr() as usize, bias.ptr() as usize));
        Ok(())
    })
}

/// The registered score router of a layer on this thread's rank.
fn router(layer: usize) -> Option<(usize, usize)> {
    ROUTERS.with(|routers| routers.borrow().get(layer).copied().flatten())
}

/// Whether the ids of this layer's MegaMoE calls are physical already.
pub(super) fn native_ids(layer: usize) -> bool {
    router(layer).is_some()
}

/// Counts by logical expert from the gathered per-rank counts (`ranks` x `layers` x 384 U32,
/// rank major): layers whose routers emit physical ids were counted by slot.
pub fn fold_counts(raw: &[u32], layers: usize, placement: &Placement, native: &[bool]) -> Vec<u64> {
    let mut counts = vec![0u64; LAYERS * EXPERTS];
    for rank in raw.chunks_exact(layers * EXPERTS) {
        for layer in 0..LAYERS {
            for id in 0..EXPERTS {
                let logical = if native[layer] { placement.logical(layer, id) as usize } else { id };
                counts[layer * EXPERTS + logical] += rank[layer * EXPERTS + id] as u64;
            }
        }
    }
    counts
}

/// The logical experts a plan touches, in first-touch order.
pub fn involved(placement: &Placement, exchanges: &[Exchange]) -> Vec<(usize, usize)> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    let mut scratch = placement.clone();
    for exchange in exchanges {
        let layer = exchange.layer as usize;
        for slot in [exchange.a, exchange.b] {
            let logical = scratch.logical(layer, slot as usize) as usize;
            if seen.insert((layer, logical)) {
                out.push((layer, logical));
            }
        }
        scratch.apply(exchange);
    }
    out
}

/// One end of an exchange as its rank sees it: the rank stages its own slot at `own` of its
/// staging area and afterwards reads the peer's slot from `theirs` of the peer's area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transfer {
    pub peer: usize,
    pub layer: usize,
    pub slot: usize,
    pub own: usize,
    pub theirs: usize,
}

/// One rank's part of a batch, in batch order. The staging indices count every rank's
/// exchanges in batch order, so both ends derive the same ones.
pub fn transfers(rank: usize, batch: &[Exchange]) -> Vec<Transfer> {
    let mut next = [0usize; RANKS];
    let mut mine = Vec::new();
    for exchange in batch {
        let (ra, rb) = exchange.ranks();
        let (ka, kb) = (next[ra], next[rb]);
        next[ra] += 1;
        next[rb] += 1;
        let layer = exchange.layer as usize;
        if ra == rank {
            mine.push(Transfer { peer: rb, layer, slot: exchange.a as usize % LOCAL, own: ka, theirs: kb });
        } else if rb == rank {
            mine.push(Transfer { peer: ra, layer, slot: exchange.b as usize % LOCAL, own: kb, theirs: ka });
        }
    }
    mine
}

/// The staging area of every rank: a span of its MegaMoE workspace, which all ranks map. The
/// workspace starts with the control signals and token metadata (under 64 MiB for this
/// geometry); everything after is token payload that each launch writes before it reads (the
/// hybrid's W4A8 and W4A4 sessions already leave each other's payload there), and no launch is
/// pending during an update. So the area needs no memory of its own; an update zeroes what it
/// used, which leaves spans no launch has written as they were.
const STAGING_OFFSET: usize = 1 << 30;
/// Expert slots a rank stages per batch at most.
const STAGING_SLOTS: usize = 64;
const TABLE_LAYERS: usize = ig_kernels::pro_r3_probe::ROUTE_LAYERS;
const COUNT_WORDS: usize = TABLE_LAYERS * EXPERTS;
/// Words every rank contributes when the ranks compare their plans.
const AGREE_WORDS: usize = 8;

/// I32 words of a rank's checksum table: every trade of a plan touches two logical experts,
/// each with one U64 checksum (also large enough for the plan agreement words).
pub fn check_table_words(policy: &Policy) -> usize {
    (4 * LAYERS * (policy.max_swaps + policy.activity_swaps)).max(AGREE_WORDS)
}

/// The logical -> physical table on the device and the remapped-id buffers. The operator takes
/// exact-size tensors, so there is one buffer per (source id buffer, rows); they are never
/// freed, which keeps their addresses fixed for captured graphs, and two call sites never share
/// one. Captured graphs read the table when they replay, so a new placement needs no recapture.
pub(super) struct Remap {
    table: DeviceBuf,
    ids: std::collections::HashMap<(usize, usize), DeviceBuf>,
}

impl Remap {
    pub(super) fn open(placement: &Placement) -> Result<Self> {
        let mut remap = Self { table: DeviceBuf::alloc(COUNT_WORDS * 4)?, ids: std::collections::HashMap::new() };
        remap.write(placement)?;
        Ok(remap)
    }

    /// The device must be idle. Layers whose routers emit physical ids keep the identity (their
    /// calls skip the remap).
    fn write(&mut self, placement: &Placement) -> Result<()> {
        let mut table = placement.table(TABLE_LAYERS);
        for layer in (0..LAYERS).filter(|&layer| native_ids(layer)) {
            for (id, entry) in table[layer * EXPERTS..(layer + 1) * EXPERTS].iter_mut().enumerate() {
                *entry = id as i32;
            }
        }
        let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.table.write(0, &bytes)?;
        // The source is a temporary: do not rely on the write's own (relaxable) wait.
        ig_kernels::sync_per_thread()?;
        Ok(())
    }

    /// Enqueue the id remap of one MegaMoE call; the result holds `rows` x 6 physical ids.
    ///
    /// # Safety
    /// `ids` stays resident until `stream` has executed the launch.
    pub(super) unsafe fn apply(
        &mut self, ids: &DeviceBuf, rows: usize, layer: usize, stream: *mut c_void,
    ) -> Result<&DeviceBuf> {
        let remapped = match self.ids.entry((ids.ptr() as usize, rows)) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => entry.insert(DeviceBuf::alloc(rows * 6 * 4)?),
        };
        unsafe { ig_kernels::pro_r3_probe::expert_remap_on(ids, remapped, rows, &self.table, layer, stream)? };
        Ok(remapped)
    }
}

#[derive(Default)]
struct Stats {
    updates: u64,
    moving_updates: u64,
    exchanges: u64,
    batches: u64,
    micros: u64,
    worst_micros: u64,
}

/// One rank's side of the online balance: its routed-token counts, the shared bookkeeping, and
/// the transfers of its expert slots. Every rank calls `update` at the same step boundary with
/// an idle device.
pub(super) struct Balance {
    policy: Policy,
    rank: usize,
    placement: Placement,
    history: History,
    // This rank's routed tokens since the last update, U32 [64][384] by logical expert.
    counts: DeviceBuf,
    gathered: DeviceBuf,
    // Plan agreement and checksum tables: this rank's words and the eight ranks' words.
    words: DeviceBuf,
    words_all: DeviceBuf,
    // Every rank's workspace as mapped on this device, and the slots a staging area holds.
    workspace: [usize; RANKS],
    capacity: usize,
    // Per layer the four pieces of an expert slot: (base address, bytes per slot). Layers
    // register while the runtime is shared.
    layers: std::cell::RefCell<Vec<Option<[(usize, usize); 4]>>>,
    slot_bytes: usize,
    prefill_steps: usize,
    // Verification of the router rows: per registered layer the checksums of the gate rows and
    // the bias values by logical expert, taken before the first trade.
    router_rows: Vec<Option<(Vec<u64>, Vec<u32>)>>,
    row_sums: DeviceBuf,
    verify: bool,
    // IG_PRO_R3_EXPERT_BALANCE_TRACE=1: rank 0 prints one line per update.
    trace: bool,
    stats: Stats,
}

impl Balance {
    pub(super) fn open(policy: Policy, rank: usize, placement: Placement, slot_bytes: usize) -> Result<Self> {
        if rank >= RANKS || slot_bytes == 0 {
            return Err("Expert balance rank or slot extent differs".into());
        }
        let check_words = check_table_words(&policy);
        let mut balance = Self {
            policy,
            rank,
            placement,
            history: History::default(),
            counts: DeviceBuf::alloc(COUNT_WORDS * 4)?,
            gathered: DeviceBuf::alloc(RANKS * COUNT_WORDS * 4)?,
            words: DeviceBuf::alloc(check_words * 4)?,
            words_all: DeviceBuf::alloc(RANKS * check_words * 4)?,
            workspace: [0; RANKS],
            capacity: 0,
            layers: std::cell::RefCell::new(vec![None; LAYERS]),
            slot_bytes,
            prefill_steps: 0,
            router_rows: vec![None; LAYERS],
            row_sums: DeviceBuf::alloc(LAYERS * ROUTER_CHECK_BYTES)?,
            // IG_PRO_R3_EXPERT_BALANCE_VERIFY=0 skips the checksums around every transfer.
            verify: std::env::var("IG_PRO_R3_EXPERT_BALANCE_VERIFY").as_deref() != Ok("0"),
            trace: rank == 0 && std::env::var("IG_PRO_R3_EXPERT_BALANCE_TRACE").as_deref() == Ok("1"),
            stats: Stats::default(),
        };
        ig_kernels::zero(&mut balance.counts, COUNT_WORDS * 4)?;
        Ok(balance)
    }

    /// The MegaMoE workspace of every rank as mapped on this device and the extent a session
    /// uses of it; called once per session bound to the workspace.
    pub(super) fn bind_workspace(&mut self, addresses: [u64; RANKS], bytes: u64) -> Result<()> {
        let room = (bytes as usize).saturating_sub(STAGING_OFFSET) / self.slot_bytes;
        let capacity = room.min(STAGING_SLOTS);
        if capacity == 0 || addresses.contains(&0) {
            return Err("Expert balance needs a mapped MegaMoE workspace with room for its staging area".into());
        }
        self.workspace = addresses.map(|address| address as usize);
        self.capacity = if self.capacity == 0 { capacity } else { self.capacity.min(capacity) };
        Ok(())
    }

    /// Register the resident slot pieces of one MoE layer of this rank.
    pub(super) fn register(&self, layer: usize, pieces: [(*mut c_void, usize); 4]) -> Result<()> {
        let mut layers = self.layers.borrow_mut();
        if layer >= LAYERS
            || layers[layer].is_some()
            || pieces.iter().any(|(address, bytes)| address.is_null() || bytes % 4 != 0)
            || pieces.iter().map(|(_, bytes)| bytes).sum::<usize>() != self.slot_bytes
        {
            return Err("Expert balance layer registration differs".into());
        }
        layers[layer] = Some(pieces.map(|(address, bytes)| (address as usize, bytes)));
        Ok(())
    }

    /// Count the routed tokens of a prefill MegaMoE call by logical expert.
    ///
    /// # Safety
    /// `ids` stays resident until `stream` has executed the launch.
    pub(super) unsafe fn count(&mut self, ids: &DeviceBuf, rows: usize, layer: usize, stream: *mut c_void) -> Result<()> {
        unsafe { ig_kernels::pro_r3_probe::route_hist_on(ids, rows, &mut self.counts, layer, stream)? };
        Ok(())
    }

    /// Whether an update is due when a step starts: inside a prefill run after `cadence`
    /// all-rank prefill steps, and at the first other step after any.
    pub(super) fn due(&self, all_full_prefill: bool) -> bool {
        if all_full_prefill { self.prefill_steps >= self.policy.cadence } else { self.prefill_steps > 0 }
    }

    pub(super) fn note_step(&mut self, all_full_prefill: bool) {
        if all_full_prefill {
            self.prefill_steps += 1;
        }
    }

    fn pieces(&self, layer: usize) -> Result<[(usize, usize); 4]> {
        self.layers.borrow().get(layer).copied().flatten().ok_or_else(|| "Expert balance plan names an unregistered layer".into())
    }

    /// Gather `words` I32 words of every rank and return them rank major.
    fn gather(&mut self, transport: &ProNccl, words: usize) -> Result<Vec<u32>> {
        transport.gather_words(&self.words, &mut self.words_all, words)?;
        ig_kernels::sync_per_thread()?;
        let mut raw = vec![0u8; RANKS * words * 4];
        self.words_all.read(0, &mut raw)?;
        Ok(raw.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect())
    }

    /// Position-weighted checksums of the listed logical experts, each computed by its owner.
    fn checksums(&mut self, transport: &ProNccl, experts: &[(usize, usize)]) -> Result<Vec<u64>> {
        let stream = super::pro_megamoe_abi::pt_stream();
        if experts.len() * 8 > self.words.bytes() {
            return Err("Pro expert balance: a plan touches more experts than its checksum table holds".into());
        }
        ig_kernels::zero(&mut self.words, experts.len() * 8)?;
        for (index, &(layer, logical)) in experts.iter().enumerate() {
            let physical = self.placement.physical(layer, logical) as usize;
            if physical / LOCAL != self.rank {
                continue;
            }
            let mut base = 0u64;
            for (address, bytes) in self.pieces(layer)? {
                let data = (address + physical % LOCAL * bytes) as *const c_void;
                unsafe { ig_kernels::pro_r3_probe::checksum_on(data, bytes, base, &mut self.words, index, stream)? };
                base += (bytes / 4) as u64;
            }
        }
        let words = self.gather(transport, experts.len() * 2)?;
        let mut sums = vec![0u64; experts.len()];
        for rank in 0..RANKS {
            for (index, sum) in sums.iter_mut().enumerate() {
                let at = (rank * experts.len() + index) * 2;
                *sum = sum.wrapping_add(words[at] as u64 | (words[at + 1] as u64) << 32);
            }
        }
        Ok(sums)
    }

    /// The gate row checksums and bias bits, by slot, of the listed layers' registered routers
    /// (one device round trip for all of them).
    fn read_routers(&mut self, layers: &[usize]) -> Result<Vec<Option<(Vec<u64>, Vec<u32>)>>> {
        let stream = super::pro_megamoe_abi::pt_stream();
        for &layer in layers {
            let Some((gate, bias)) = router(layer) else { continue };
            let at = layer * ROUTER_CHECK_BYTES;
            unsafe {
                ig_kernels::pro_r3_probe::row_checksums_on(
                    gate as *const c_void, EXPERTS, GATE_ROW_BYTES, &mut self.row_sums, at, stream,
                )?;
                ig_kernels::pro_r3_probe::copy_on(
                    self.row_sums.ptr_mut_at(at + EXPERTS * 8), bias as *const c_void, EXPERTS * 4, stream,
                )?;
            }
        }
        ig_kernels::sync_per_thread()?;
        let mut raw = vec![0u8; LAYERS * ROUTER_CHECK_BYTES];
        self.row_sums.read(0, &mut raw)?;
        Ok(layers
            .iter()
            .map(|&layer| {
                router(layer).map(|_| {
                    let part = &raw[layer * ROUTER_CHECK_BYTES..(layer + 1) * ROUTER_CHECK_BYTES];
                    (
                        part[..EXPERTS * 8].chunks_exact(8).map(|w| u64::from_le_bytes(w.try_into().unwrap())).collect(),
                        part[EXPERTS * 8..].chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect(),
                    )
                })
            })
            .collect())
    }

    /// Move the router rows of the traded slots (gate row and bias) on this rank, in plan order.
    fn swap_router_rows(&self, exchanges: &[Exchange]) -> Result<()> {
        let stream = super::pro_megamoe_abi::pt_stream();
        for exchange in exchanges {
            let Some((gate, bias)) = router(exchange.layer as usize) else { continue };
            let (a, b) = (exchange.a as usize, exchange.b as usize);
            unsafe {
                ig_kernels::pro_r3_probe::swap_on(
                    (gate + a * GATE_ROW_BYTES) as *mut c_void, (gate + b * GATE_ROW_BYTES) as *mut c_void,
                    GATE_ROW_BYTES, stream,
                )?;
                ig_kernels::pro_r3_probe::swap_on((bias + a * 4) as *mut c_void, (bias + b * 4) as *mut c_void, 4, stream)?;
            }
        }
        Ok(())
    }

    /// Every traded layer's router holds, at each slot, the row and bias of the expert that
    /// now lives there.
    fn check_router_rows(&mut self, exchanges: &[Exchange]) -> Result<()> {
        let mut layers: Vec<usize> = exchanges.iter().map(|e| e.layer as usize).collect();
        layers.sort_unstable();
        layers.dedup();
        let now = self.read_routers(&layers)?;
        for (layer, current) in layers.into_iter().zip(now) {
            let Some((sums, biases)) = current else { continue };
            let Some((base_sums, base_biases)) = self.router_rows[layer].as_ref() else {
                return Err("Pro expert balance: a router has no reference rows".into());
            };
            for slot in 0..EXPERTS {
                let logical = self.placement.logical(layer, slot) as usize;
                if sums[slot] != base_sums[logical] || biases[slot] != base_biases[logical] {
                    return Err(format!(
                        "Pro expert balance: rank {} layer {layer} router row at slot {slot} is not expert {logical}'s",
                        self.rank
                    ).into());
                }
            }
        }
        Ok(())
    }

    /// All ranks pass this point before any continues.
    fn barrier(&mut self, transport: &ProNccl) -> Result<()> {
        self.gather(transport, 1).map(|_| ())
    }

    /// One batch: every rank copies its outgoing slots into its staging area; after a barrier
    /// every rank copies the slots meant for it out of its peers' areas; a second barrier frees
    /// the areas for the next batch.
    ///
    /// # Safety
    /// The device is idle, the workspace is bound, and every peer runs the same batch.
    unsafe fn move_batch(&mut self, transport: &ProNccl, batch: &[Exchange]) -> Result<()> {
        let stream = super::pro_megamoe_abi::pt_stream();
        let mine = transfers(self.rank, batch);
        if mine.iter().any(|t| t.own >= self.capacity || t.theirs >= self.capacity) {
            return Err("Expert balance batch exceeds the staging area".into());
        }
        let (workspace, slot_bytes) = (self.workspace, self.slot_bytes);
        let staged = |rank: usize, index: usize| workspace[rank] + STAGING_OFFSET + index * slot_bytes;
        for t in &mine {
            let mut offset = 0;
            for (address, bytes) in self.pieces(t.layer)? {
                let (to, from) = (staged(self.rank, t.own) + offset, address + t.slot * bytes);
                unsafe { ig_kernels::pro_r3_probe::copy_on(to as *mut c_void, from as *const c_void, bytes, stream)? };
                offset += bytes;
            }
        }
        ig_kernels::sync_per_thread()?;
        self.barrier(transport)?;
        for t in &mine {
            let mut offset = 0;
            for (address, bytes) in self.pieces(t.layer)? {
                let (to, from) = (address + t.slot * bytes, staged(t.peer, t.theirs) + offset);
                unsafe { ig_kernels::pro_r3_probe::copy_on(to as *mut c_void, from as *const c_void, bytes, stream)? };
                offset += bytes;
            }
        }
        ig_kernels::sync_per_thread()?;
        self.barrier(transport)
    }

    /// Gather the counts, plan, compare the plan with the other ranks, move the expert slots and
    /// publish the new table. The device is idle on entry and on return; every rank is here.
    pub(super) fn update(&mut self, transport: &ProNccl, remap: &mut Remap) -> Result<()> {
        let started = std::time::Instant::now();
        let mut marks = [0u64; 4];
        transport.gather_words(&self.counts, &mut self.gathered, COUNT_WORDS)?;
        ig_kernels::sync_per_thread()?;
        let mut raw = vec![0u8; RANKS * COUNT_WORDS * 4];
        self.gathered.read(0, &mut raw)?;
        let raw: Vec<u32> = raw.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        let native: Vec<bool> = (0..LAYERS).map(native_ids).collect();
        let counts = fold_counts(&raw, TABLE_LAYERS, &self.placement, &native);
        ig_kernels::zero(&mut self.counts, COUNT_WORDS * 4)?;
        let steps = self.prefill_steps;
        self.history.absorb(&counts, steps, self.policy.decay)?;
        self.prefill_steps = 0;
        // What the last steps saw under the placement that served them (trace only).
        let seen = |placement: &Placement| {
            let values: Vec<f64> = (0..LAYERS)
                .map(|layer| {
                    let layer_counts: Vec<f64> =
                        counts[layer * EXPERTS..(layer + 1) * EXPERTS].iter().map(|&c| c as f64).collect();
                    imbalance(placement, layer, &layer_counts)
                })
                .filter(|&v| v > 0.0)
                .collect();
            if values.is_empty() { 0.0 } else { values.iter().sum::<f64>() / values.len() as f64 }
        };
        let served = if self.trace { seen(&self.placement) } else { 0.0 };

        marks[0] = started.elapsed().as_micros() as u64;
        let exchanges = plan(&self.placement, &self.history, &self.policy);
        marks[1] = started.elapsed().as_micros() as u64;
        let (print, total) = (fingerprint(&exchanges), counts.iter().sum::<u64>());
        let mine = [print as u32, (print >> 32) as u32, exchanges.len() as u32, total as u32, (total >> 32) as u32, 0, 0, 0];
        let bytes: Vec<u8> = mine.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.words.write(0, &bytes)?;
        ig_kernels::sync_per_thread()?;
        let all = self.gather(transport, AGREE_WORDS)?;
        if all.chunks_exact(AGREE_WORDS).any(|theirs| theirs != mine) {
            return Err(format!("Pro expert balance: rank {} plans differently from its peers", self.rank).into());
        }
        self.stats.updates += 1;
        marks[2] = started.elapsed().as_micros() as u64;
        if !exchanges.is_empty() {
            let touched = involved(&self.placement, &exchanges);
            if self.verify && self.stats.moving_updates == 0 {
                // Nothing has moved yet: slot and logical expert coincide.
                let all: Vec<usize> = (0..LAYERS).collect();
                self.router_rows = self.read_routers(&all)?;
            }
            let before = if self.verify { Some(self.checksums(transport, &touched)?) } else { None };
            if self.capacity == 0 {
                return Err("Pro expert balance: the MegaMoE workspace was not bound".into());
            }
            let split = batches(&exchanges, self.capacity);
            let mut used = 0;
            for batch in &split {
                used = used.max(transfers(self.rank, batch).len());
                unsafe { self.move_batch(transport, batch)? };
            }
            if used > 0 {
                // Every peer is past the last barrier: nobody reads this area any more.
                let area = (self.workspace[self.rank] + STAGING_OFFSET) as *mut c_void;
                let stream = super::pro_megamoe_abi::pt_stream();
                unsafe { ig_kernels::pro_r3_probe::zero_on(area, used * self.slot_bytes, stream)? };
            }
            self.swap_router_rows(&exchanges)?;
            ig_kernels::sync_per_thread()?;
            for exchange in &exchanges {
                self.placement.apply(exchange);
            }
            remap.write(&self.placement)?;
            marks[3] = started.elapsed().as_micros() as u64;
            if let Some(before) = before {
                if self.checksums(transport, &touched)? != before {
                    return Err(format!("Pro expert balance: rank {} sees expert weights changed in transit", self.rank).into());
                }
                self.check_router_rows(&exchanges)?;
            }
            self.stats.moving_updates += 1;
            self.stats.exchanges += exchanges.len() as u64;
            self.stats.batches += split.len() as u64;
        }
        let micros = started.elapsed().as_micros() as u64;
        self.stats.micros += micros;
        self.stats.worst_micros = self.stats.worst_micros.max(micros);
        if self.trace {
            eprintln!(
                "PRO_R3_EXPERT_BALANCE_UPDATE {{\"update\":{},\"steps\":{},\"tokens\":{},\"exchanges\":{},\"ms\":{:.2},\"marks_ms\":[{:.2},{:.2},{:.2},{:.2}],\"served_max_over_mean\":{:.3},\"same_counts_now\":{:.3}}}",
                self.stats.updates, steps, total / 6, exchanges.len(), micros as f64 / 1e3,
                marks[0] as f64 / 1e3, marks[1] as f64 / 1e3, marks[2] as f64 / 1e3, marks[3] as f64 / 1e3,
                served, seen(&self.placement)
            );
        }
        Ok(())
    }

    pub(super) fn report(&self) {
        let stats = &self.stats;
        eprintln!(
            "PRO_R3_EXPERT_BALANCE {{\"rank\":{},\"updates\":{},\"moving_updates\":{},\"exchanges\":{},\"batches\":{},\"ms\":{:.1},\"worst_ms\":{:.1},\"verify\":{}}}",
            self.rank, stats.updates, stats.moving_updates, stats.exchanges, stats.batches,
            stats.micros as f64 / 1e3, stats.worst_micros as f64 / 1e3, self.verify
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator (the tests must not depend on a crate).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, bound: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % bound
        }
    }

    fn skewed_counts(seed: u64) -> Vec<u64> {
        let mut rng = Lcg(seed);
        (0..LAYERS * EXPERTS)
            .map(|i| {
                // A few hot experts per layer, crowded on the first ranks.
                let expert = i % EXPERTS;
                let hot = if expert < 60 && rng.next(4) == 0 { 4000 } else { 0 };
                (hot + rng.next(200)) as u64
            })
            .collect()
    }

    #[test]
    fn policy_parses_the_switch() {
        assert_eq!(Policy::parse(None).unwrap(), None);
        assert_eq!(Policy::parse(Some("0")).unwrap(), None);
        assert_eq!(Policy::parse(Some("1")).unwrap(), Some(Policy::DEFAULT));
        let custom = Policy::parse(Some("0.95,32,4,0.02,0.05")).unwrap().unwrap();
        assert_eq!(custom, Policy {
            decay: 0.95, cadence: 32, max_swaps: 4, min_gain: 0.02, trigger: 0.05,
            activity_swaps: 0, activity_tolerance: 0.0, activity_gap: 0.0,
        });
        let full = Policy::parse(Some("0.9,8,8,0.01,0.08,8,0.01,2")).unwrap().unwrap();
        assert_eq!(full, Policy::DEFAULT);
        for bad in ["yes", "0.9,8,8,0.04", "1.5,8,8,0.04,0", "0.9,0,8,0.04,0", "0.9,8,49,0.04,0", "0.9,8,8,0,0", "0.9,8,8,0.04,1",
                    "0.9,8,8,0.01,0.08,8,0.01", "0.9,8,8,0.01,0.08,49,0.01,2", "0.9,8,8,0.01,0.08,8,0,2"] {
            assert!(Policy::parse(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn placement_tracks_exchanges_both_ways() {
        let mut placement = Placement::identity();
        let mut rng = Lcg(7);
        for _ in 0..2000 {
            let layer = rng.next(LAYERS);
            let (a, b) = (rng.next(EXPERTS), rng.next(EXPERTS));
            if a == b {
                continue;
            }
            placement.apply(&Exchange { layer: layer as u16, a: a as u16, b: b as u16 });
        }
        for layer in 0..LAYERS {
            for logical in 0..EXPERTS {
                let physical = placement.physical(layer, logical) as usize;
                assert_eq!(placement.logical(layer, physical) as usize, logical);
            }
        }
        let rows: Vec<Vec<u16>> =
            (0..LAYERS).map(|l| (0..EXPERTS).map(|x| placement.physical(l, x)).collect()).collect();
        assert_eq!(Placement::from_rows(&rows).unwrap(), placement);
        let table = placement.table(64);
        assert_eq!(table.len(), 64 * EXPERTS);
        assert_eq!(table[5 * EXPERTS + 17], placement.physical(5, 17) as i32);
        assert!((0..EXPERTS).all(|x| table[63 * EXPERTS + x] as usize == x));
    }

    #[test]
    fn placement_rejects_a_non_permutation() {
        let mut rows: Vec<Vec<u16>> = (0..LAYERS).map(|_| (0..EXPERTS as u16).collect()).collect();
        rows[3][9] = 10;
        assert!(Placement::from_rows(&rows).is_err());
        assert!(Placement::from_rows(&rows[..10]).is_err());
    }

    #[test]
    fn history_decays_per_step() {
        let mut history = History::default();
        let mut counts = vec![0u64; LAYERS * EXPERTS];
        counts[0] = 1000;
        history.absorb(&counts, 8, 0.5).unwrap();
        assert_eq!(history.layer(0)[0], 1000.0);
        counts[0] = 8;
        history.absorb(&counts, 3, 0.5).unwrap();
        assert_eq!(history.layer(0)[0], 1000.0 / 8.0 + 8.0);
        assert!(history.absorb(&counts[..100], 1, 0.5).is_err());
    }

    #[test]
    fn plan_lowers_the_busiest_rank_and_respects_the_limits() {
        let mut history = History::default();
        history.absorb(&skewed_counts(11), 1, 0.9).unwrap();
        let placement = Placement::identity();
        // Token trades only: the per-layer bounds below are theirs.
        let policy = Policy { activity_swaps: 0, ..Policy::DEFAULT };
        let exchanges = plan(&placement, &history, &policy);
        assert!(!exchanges.is_empty());
        let mut after = placement.clone();
        let mut per_layer = [0usize; LAYERS];
        for exchange in &exchanges {
            let (ra, rb) = exchange.ranks();
            assert_ne!(ra, rb);
            per_layer[exchange.layer as usize] += 1;
            after.apply(exchange);
        }
        assert!(per_layer.iter().all(|&n| n <= policy.max_swaps));
        for layer in 0..LAYERS {
            let (before, now) =
                (imbalance(&placement, layer, history.layer(layer)), imbalance(&after, layer, history.layer(layer)));
            assert!(now <= before, "layer {layer}: {before} -> {now}");
            if per_layer[layer] > 0 {
                assert!(now < before);
            }
        }
        // A balanced history asks for nothing.
        let mut flat = History::default();
        flat.absorb(&vec![100; LAYERS * EXPERTS], 1, 0.9).unwrap();
        assert!(plan(&placement, &flat, &policy).is_empty());
        // The plan is a pure function of its inputs.
        assert_eq!(plan(&placement, &history, &policy), exchanges);
        assert_eq!(fingerprint(&plan(&placement, &history, &policy)), fingerprint(&exchanges));
        assert_ne!(fingerprint(&exchanges[1..]), fingerprint(&exchanges));
    }

    #[test]
    fn batches_equal_the_sequential_plan() {
        let mut rng = Lcg(23);
        for round in 0..40 {
            // Random plans with many repeated slots and rank pairs.
            let count = 1 + rng.next(120);
            let mut exchanges = Vec::new();
            while exchanges.len() < count {
                // 96 slots per layer, twelve on every rank.
                let layer = rng.next(3) as u16;
                let (a, b) = ((rng.next(96) * 4) as u16, (rng.next(96) * 4) as u16);
                if a as usize / LOCAL != b as usize / LOCAL {
                    exchanges.push(Exchange { layer, a, b });
                }
            }
            let slot = |layer: u16, id: u16| layer as usize * EXPERTS + id as usize;
            let mut sequential: Vec<usize> = (0..3 * EXPERTS).collect();
            for e in &exchanges {
                sequential.swap(slot(e.layer, e.a), slot(e.layer, e.b));
            }
            let capacity = 1 + round % 4;
            let split = batches(&exchanges, capacity);
            assert_eq!(split.iter().map(Vec::len).sum::<usize>(), exchanges.len());
            let mut batched: Vec<usize> = (0..3 * EXPERTS).collect();
            for batch in &split {
                let mut busy = [0usize; RANKS];
                let mut slots = std::collections::HashSet::new();
                // Every transfer of a batch reads the contents from before the batch.
                let before = batched.clone();
                for e in batch {
                    let (ra, rb) = e.ranks();
                    busy[ra] += 1;
                    busy[rb] += 1;
                    assert!(slots.insert(slot(e.layer, e.a)) && slots.insert(slot(e.layer, e.b)));
                    batched[slot(e.layer, e.a)] = before[slot(e.layer, e.b)];
                    batched[slot(e.layer, e.b)] = before[slot(e.layer, e.a)];
                }
                assert!(busy.iter().all(|&n| n <= capacity));
            }
            assert_eq!(batched, sequential, "round {round}");
        }
    }

    #[test]
    fn activity_pass_levels_touched_experts_without_moving_tokens() {
        // Token-balanced ranks, but rank 0 holds 40 active experts, rank 1 only 8 hot ones and
        // the others 24 each.
        let mut counts = vec![0u64; LAYERS * EXPERTS];
        for layer in 0..LAYERS {
            for expert in 0..EXPERTS {
                let rank = expert / LOCAL;
                counts[layer * EXPERTS + expert] = match rank {
                    0 => if expert % LOCAL < 40 { 1000 } else { 0 },
                    1 => if expert % LOCAL < 8 { 5000 } else { 0 },
                    _ => if expert % LOCAL < 24 { 40_000 / 24 } else { 0 },
                };
            }
        }
        let mut history = History::default();
        history.absorb(&counts, 1, 0.9).unwrap();
        let placement = Placement::identity();
        let touched = |placement: &Placement, rank: usize| {
            (0..EXPERTS).filter(|&x| placement.physical(0, x) as usize / LOCAL == rank && counts[x] > 0).count()
        };
        assert_eq!((touched(&placement, 0), touched(&placement, 1)), (40, 8));
        let off = Policy { activity_swaps: 0, ..Policy::DEFAULT };
        assert!(plan(&placement, &history, &off).is_empty());
        let policy = Policy { activity_tolerance: 0.03, ..Policy::DEFAULT };
        let exchanges = plan(&placement, &history, &policy);
        assert!(!exchanges.is_empty());
        let mut after = placement.clone();
        exchanges.iter().for_each(|e| after.apply(e));
        assert!(touched(&after, 0) < 40 && touched(&after, 1) > 8);
        // The checksum table holds every expert a plan can touch, with both passes at their limits.
        assert!(involved(&placement, &exchanges).len() * 2 <= check_table_words(&policy));
        let both = Policy { max_swaps: 48, activity_swaps: 48, ..Policy::DEFAULT };
        assert_eq!(check_table_words(&both), 4 * LAYERS * 96);
        for layer in 0..LAYERS {
            assert!(exchanges.iter().filter(|e| e.layer as usize == layer).count() <= policy.activity_swaps);
            assert!(imbalance(&after, layer, history.layer(layer)) < 1.0 + policy.activity_swaps as f64 * policy.activity_tolerance);
        }
    }

    #[test]
    fn counts_by_slot_fold_back_to_logical_experts() {
        let mut placement = Placement::identity();
        placement.apply(&Exchange { layer: 3, a: 5, b: 300 });
        placement.apply(&Exchange { layer: 0, a: 7, b: 100 });
        let layers = 64;
        let mut raw = vec![0u32; RANKS * layers * EXPERTS];
        // Rank 1 saw slot 5 of layer 3 (expert 300 lives there) and id 7 of the hash layer 0.
        raw[layers * EXPERTS + 3 * EXPERTS + 5] = 11;
        raw[layers * EXPERTS + 7] = 4;
        raw[6 * layers * EXPERTS + 3 * EXPERTS + 5] = 2;
        let mut native = vec![true; LAYERS];
        native[0] = false;
        let counts = fold_counts(&raw, layers, &placement, &native);
        assert_eq!(counts[3 * EXPERTS + 300], 13);
        assert_eq!(counts[7], 4);
        assert_eq!(counts.iter().sum::<u64>(), 17);
    }

    #[test]
    fn eight_ranks_running_the_batches_end_at_the_planned_placement() {
        // Every slot holds the logical expert it started with; each rank only follows its own
        // part of every batch, as the engine does.
        let mut history = History::default();
        history.absorb(&skewed_counts(5), 1, 0.9).unwrap();
        let mut placement = Placement::identity();
        let mut slots: Vec<Vec<u16>> =
            (0..RANKS).map(|r| (0..LAYERS * LOCAL).map(|i| (r * LOCAL + i % LOCAL) as u16).collect()).collect();
        let policy = Policy { max_swaps: 16, min_gain: 0.01, trigger: 0.0, ..Policy::DEFAULT };
        for round in 0..3 {
            if round > 0 {
                history.absorb(&skewed_counts(5 + round), 8, 0.5).unwrap();
            }
            let exchanges = plan(&placement, &history, &policy);
            assert!(!exchanges.is_empty());
            let touched = involved(&placement, &exchanges);
            let unique: std::collections::HashSet<_> = touched.iter().collect();
            assert_eq!(unique.len(), touched.len());
            let capacity = 5;
            for batch in batches(&exchanges, capacity) {
                // Stage, then read the peers' areas: the two phases of `move_batch`.
                let mut staged = vec![vec![u16::MAX; capacity]; RANKS];
                for rank in 0..RANKS {
                    for t in transfers(rank, &batch) {
                        assert!(t.own < capacity && t.peer != rank);
                        assert_eq!(std::mem::replace(&mut staged[rank][t.own], slots[rank][t.layer * LOCAL + t.slot]), u16::MAX);
                    }
                }
                for rank in 0..RANKS {
                    for t in transfers(rank, &batch) {
                        let other = transfers(t.peer, &batch).into_iter().find(|o| o.own == t.theirs).unwrap();
                        assert_eq!((other.peer, other.layer, other.theirs), (rank, t.layer, t.own));
                        slots[rank][t.layer * LOCAL + t.slot] = staged[t.peer][t.theirs];
                    }
                }
            }
            let moved: std::collections::HashSet<(usize, usize)> = touched.into_iter().collect();
            let old = placement.clone();
            exchanges.iter().for_each(|e| placement.apply(e));
            for layer in 0..LAYERS {
                for logical in 0..EXPERTS {
                    let physical = placement.physical(layer, logical) as usize;
                    assert_eq!(slots[physical / LOCAL][layer * LOCAL + physical % LOCAL] as usize, logical);
                    if !moved.contains(&(layer, logical)) {
                        assert_eq!(old.physical(layer, logical) as usize, physical);
                    }
                }
            }
        }
    }

    /// `IG_PRO_R3_BALANCE_REPLAY=<file>`: replay exported per-step counts through the policy
    /// and print what the offline reference prints (a no-op otherwise). The file is U32
    /// [steps][62][384] global counts preceded by a U32 header: steps, then one flag per step
    /// (1: the step before it ended a prefill run).
    #[test]
    fn replay_from_env_matches_the_reference() {
        let Some(path) = std::env::var_os("IG_PRO_R3_BALANCE_REPLAY") else { return };
        let policy = Policy::parse(std::env::var("IG_PRO_R3_EXPERT_BALANCE").ok().as_deref())
            .unwrap()
            .unwrap_or(Policy::DEFAULT);
        let bytes = std::fs::read(path).unwrap();
        let word = |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
        let steps = word(0) as usize;
        let breaks: Vec<bool> = (0..steps).map(|s| word(1 + s) != 0).collect();
        let data = 1 + steps;
        let mut placement = Placement::identity();
        let mut history = History::default();
        let mut pending = vec![0u64; LAYERS * EXPERTS];
        let (mut since, mut total, mut hash) = (0usize, 0usize, 0u64);
        let mut cost = Vec::with_capacity(steps);
        for step in 0..steps {
            // The engine's trigger: a finished run or a full cadence, checked when a step starts.
            if since > 0 && (breaks[step] || since >= policy.cadence) {
                history.absorb(&pending, since, policy.decay).unwrap();
                pending.iter_mut().for_each(|v| *v = 0);
                since = 0;
                let exchanges = plan(&placement, &history, &policy);
                hash ^= fingerprint(&exchanges).rotate_left((step % 64) as u32);
                total += exchanges.len();
                exchanges.iter().for_each(|e| placement.apply(e));
            }
            let mut sum = 0.0;
            let mut layers = 0;
            for layer in 0..LAYERS - 1 {
                let counts: Vec<f64> = (0..EXPERTS)
                    .map(|x| word(data + (step * LAYERS + layer) * EXPERTS + x) as f64)
                    .collect();
                let value = imbalance(&placement, layer, &counts);
                if value > 0.0 {
                    sum += value;
                    layers += 1;
                }
            }
            cost.push(if layers > 0 { sum / layers as f64 } else { 0.0 });
            for (slot, value) in pending.iter_mut().enumerate() {
                *value += word(data + step * LAYERS * EXPERTS + slot) as u64;
            }
            since += 1;
        }
        let mean = |range: std::ops::Range<usize>| cost[range.clone()].iter().sum::<f64>() / range.len() as f64;
        println!(
            "BALANCE_REPLAY steps {steps} exchanges {total} fingerprint {hash:016x} mean {:.6} last_half {:.6}",
            mean(0..steps),
            mean(steps / 2..steps)
        );
        if let Ok(expected) = std::env::var("IG_PRO_R3_BALANCE_REPLAY_EXPECT") {
            assert_eq!(format!("{total} {hash:016x}"), expected);
        }
    }
}
