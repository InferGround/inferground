//! Expert re-placement (`DS41F_R12_EXPERT_REPLACE=1`, default off): online re-placement of the routed
//! experts across the EP ranks, prefill side.
//!
//! A MegaMoE launch starts and ends on all ranks together, so a layer lasts as long as the
//! rank that receives the most routes; the other ranks spin. Which experts are popular depends
//! on the text being served (it does not transfer between corpora), so the placement is taken
//! from the routes of a producer prefill dispatch of this very run: per layer, at most
//! `max_swaps` pairs of experts trade places between the busiest and the idlest rank. The
//! weights move with the experts and the gate renames logical experts to physical slots
//! (DeepGEMM's own `to_physical_map`), so every token meets the same weights as before.
//!
//! This module is the host arithmetic only: the placement, the swap plan and the byte layout
//! of one expert slot. Every rank runs it on the same group counts and must reach the same
//! plan, so everything here is integer arithmetic with index tie-breaks.

use std::sync::OnceLock;

pub(crate) const RANKS: usize = 8;
pub(crate) const EXPERTS: usize = 384;
pub(crate) const LOCAL: usize = EXPERTS / RANKS;
/// The YOCO prefill side: only these layers see the long prefill rows.
pub(crate) const LAYERS: usize = 20;
/// Byte offset of the per-rank bulletin (the rank's route counts) in its symmetric buffer.
/// MegaMoE keeps its control signals at the base of the buffer and they must stay zero
/// between launches; everything past them is scratch the kernels rewrite before reading.
pub(crate) const BULLETIN_OFFSET: usize = 64 << 20;
/// Byte offset of the slot staging area in the symmetric buffer.
pub(crate) const STAGING_OFFSET: usize = BULLETIN_OFFSET + (1 << 20);

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R12_EXPERT_REPLACE").as_deref() == Ok("1"))
}

/// Pairs traded per layer in one round (`DS41F_R12_EXPERT_REPLACE_SWAPS`, default 8).
pub(crate) fn max_swaps() -> Result<usize, String> {
    match std::env::var("DS41F_R12_EXPERT_REPLACE_SWAPS") {
        Err(_) => Ok(8),
        Ok(text) => text
            .parse::<usize>()
            .ok()
            .filter(|swaps| (1..=LOCAL).contains(swaps))
            .ok_or_else(|| format!("DS41F_R12_EXPERT_REPLACE_SWAPS must be 1..={LOCAL}, got {text:?}")),
    }
}

/// Where every logical expert lives. Physical slot `s` belongs to rank `s / LOCAL`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    slot_of: Vec<u16>,
    logical_of: Vec<u16>,
}

impl Placement {
    pub(crate) fn identity() -> Self {
        let all: Vec<u16> = (0..EXPERTS as u16).collect();
        Self { slot_of: all.clone(), logical_of: all }
    }

    pub(crate) fn slot(&self, logical: usize) -> usize {
        self.slot_of[logical] as usize
    }

    pub(crate) fn logical(&self, slot: usize) -> usize {
        self.logical_of[slot] as usize
    }

    pub(crate) fn rank(&self, logical: usize) -> usize {
        self.slot(logical) / LOCAL
    }

    fn trade(&mut self, a: usize, b: usize) {
        let (slot_a, slot_b) = (self.slot_of[a], self.slot_of[b]);
        self.slot_of[a] = slot_b;
        self.slot_of[b] = slot_a;
        self.logical_of[slot_a as usize] = b as u16;
        self.logical_of[slot_b as usize] = a as u16;
    }

    /// The gate's `to_physical_map`: `[EXPERTS, 1]` int32, logical -> physical slot.
    pub(crate) fn map_bytes(&self) -> Vec<u8> {
        self.slot_of.iter().flat_map(|&slot| (slot as i32).to_le_bytes()).collect()
    }

    pub(crate) fn moved(&self) -> usize {
        (0..EXPERTS).filter(|&e| self.slot(e) != e).count()
    }

    #[cfg(test)]
    fn is_bijection(&self) -> bool {
        let mut seen = [false; EXPERTS];
        self.slot_of.iter().enumerate().all(|(logical, &slot)| {
            let fresh = !std::mem::replace(&mut seen[slot as usize], true);
            fresh && self.logical_of[slot as usize] as usize == logical
        })
    }
}

/// One trade: logical expert `a` leaves slot `slot_a` for `slot_b`, and `b` the other way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Swap {
    pub(crate) a: usize,
    pub(crate) b: usize,
    pub(crate) slot_a: usize,
    pub(crate) slot_b: usize,
}

pub(crate) fn rank_loads(counts: &[u64], placement: &Placement) -> [u64; RANKS] {
    let mut loads = [0u64; RANKS];
    for (logical, &count) in counts.iter().enumerate() {
        loads[placement.rank(logical)] += count;
    }
    loads
}

/// Largest rank load over the mean, in thousandths (1000 = perfectly even).
pub(crate) fn max_over_mean_permille(loads: &[u64; RANKS]) -> u64 {
    let total: u64 = loads.iter().sum();
    if total == 0 {
        return 1000;
    }
    loads.iter().max().unwrap() * 1000 * RANKS as u64 / total
}

/// At most `max_swaps` trades, each between the busiest and the idlest rank: the pair whose
/// count difference comes closest to half the gap between the two ranks, so both end near
/// their common mean. Ties go to the lower rank index and then to the lower expert ids.
/// Applies the trades to `placement` and returns them in order.
pub(crate) fn plan_swaps(counts: &[u64], placement: &mut Placement, max_swaps: usize) -> Vec<Swap> {
    assert_eq!(counts.len(), EXPERTS);
    let mut swaps = Vec::new();
    for _ in 0..max_swaps {
        let loads = rank_loads(counts, placement);
        let hi = (0..RANKS).max_by_key(|&r| (loads[r], std::cmp::Reverse(r))).unwrap();
        let lo = (0..RANKS).min_by_key(|&r| (loads[r], r)).unwrap();
        let gap = loads[hi] - loads[lo];
        if gap == 0 {
            break;
        }
        let mut best: Option<(u64, usize, usize)> = None;
        for slot_a in hi * LOCAL..(hi + 1) * LOCAL {
            let a = placement.logical(slot_a);
            for slot_b in lo * LOCAL..(lo + 1) * LOCAL {
                let b = placement.logical(slot_b);
                if counts[a] <= counts[b] {
                    continue;
                }
                let diff = counts[a] - counts[b];
                if diff >= gap {
                    continue;
                }
                // |diff - gap / 2| without fractions.
                let score = (2 * diff).abs_diff(gap);
                if best.is_none_or(|(s, x, y)| (score, a, b) < (s, x, y)) {
                    best = Some((score, a, b));
                }
            }
        }
        let Some((_, a, b)) = best else { break };
        let swap = Swap { a, b, slot_a: placement.slot(a), slot_b: placement.slot(b) };
        placement.trade(a, b);
        swaps.push(swap);
    }
    swaps
}

/// Route counts per logical expert from gate output (physical slot ids, row-major, negative
/// for a masked route).
pub(crate) fn count_routes(physical_ids: &[i64], placement: &Placement, counts: &mut [u64]) -> Result<(), String> {
    for &id in physical_ids {
        if id < 0 {
            continue;
        }
        let slot = usize::try_from(id).ok().filter(|&slot| slot < EXPERTS)
            .ok_or_else(|| format!("expert re-placement: the gate returned slot {id}"))?;
        counts[placement.logical(slot)] += 1;
    }
    Ok(())
}

/// The bytes of one expert in the four resident routed tables of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotBytes {
    pub(crate) l1: usize,
    pub(crate) l2: usize,
    pub(crate) l1_sf: usize,
    pub(crate) l2_sf: usize,
}

impl SlotBytes {
    /// `l1` is `[LOCAL, 2 * inter, hidden / 2]` packed FP4, `l2` `[LOCAL, hidden, inter / 2]`;
    /// their scale tables are `[LOCAL, mn, k / 128]` int32 with strides
    /// `(pitch * k / 128, 1, pitch)`, `pitch = align(mn, 4)`: each expert is one dense block.
    pub(crate) fn new(hidden: usize, inter: usize) -> Self {
        let pitch = |mn: usize| mn.div_ceil(4) * 4;
        Self {
            l1: 2 * inter * (hidden / 2),
            l2: hidden * (inter / 2),
            l1_sf: (hidden / 128) * pitch(2 * inter) * 4,
            l2_sf: (inter / 128) * pitch(hidden) * 4,
        }
    }

    pub(crate) fn total(&self) -> usize {
        self.l1 + self.l2 + self.l1_sf + self.l2_sf
    }

    /// `(table index, byte length, byte offset inside the staged slot)` in the fixed order
    /// l1, l2, l1_sf, l2_sf.
    pub(crate) fn parts(&self) -> [(usize, usize, usize); 4] {
        [
            (0, self.l1, 0),
            (1, self.l2, self.l1),
            (2, self.l1_sf, self.l1 + self.l2),
            (3, self.l2_sf, self.l1 + self.l2 + self.l1_sf),
        ]
    }
}

/// Byte offset, in a rank's symmetric buffer, of the slot it stages for trade number `ordinal`
/// of a pass (each trade stages one slot on each of its two ranks).
pub(crate) fn staging_offset(ordinal: usize, slot: &SlotBytes) -> usize {
    STAGING_OFFSET + ordinal * slot.total().div_ceil(256) * 256
}

/// Trades one pass can stage in a symmetric buffer of `buffer_bytes`. Between dispatches the
/// EP session is at its decode size (about 215 MB), not the prefill workspace, so a round
/// moves its trades a few at a time.
pub(crate) fn trades_per_pass(buffer_bytes: usize, slot: &SlotBytes) -> usize {
    buffer_bytes.saturating_sub(STAGING_OFFSET) / (slot.total().div_ceil(256) * 256)
}

/// Splits a round's trades, in plan order, into passes that can each be moved at once: at
/// most `per_pass` trades, no slot of a layer in two trades of the same pass. A pass stages
/// every outgoing slot before any incoming one is written, so two trades that share a slot
/// (an expert traded twice in a layer) must be in different passes, the earlier one first.
pub(crate) fn passes(trades: &[(usize, Swap)], per_pass: usize) -> Vec<Vec<(usize, Swap)>> {
    assert!(per_pass != 0);
    let mut out: Vec<Vec<(usize, Swap)>> = Vec::new();
    let mut current: Vec<(usize, Swap)> = Vec::new();
    for &(layer, swap) in trades {
        let clash = current.iter().any(|&(other, earlier)| {
            other == layer
                && [earlier.slot_a, earlier.slot_b].iter().any(|slot| *slot == swap.slot_a || *slot == swap.slot_b)
        });
        if clash || current.len() == per_pass {
            out.push(std::mem::take(&mut current));
        }
        current.push((layer, swap));
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// `DS41F_R12_EXPERT_REPLACE_VERIFY=1`: after a round every rank checks that each of its slots
/// holds the weights of the expert the new map sends there, against fingerprints the owners
/// published before anything moved.
pub(crate) fn verify_requested() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R12_EXPERT_REPLACE_VERIFY").as_deref() == Ok("1"))
}

/// Bytes sampled from each of a slot's four tables for its fingerprint.
pub(crate) const FINGERPRINT_PART: usize = 64;
pub(crate) const FINGERPRINT_BYTES: usize = 4 * FINGERPRINT_PART;
/// One rank's fingerprint board: `LAYERS x EXPERTS` fingerprints by logical expert, zero for
/// the experts it does not hold.
pub(crate) const FINGERPRINT_BOARD: usize = LAYERS * EXPERTS * FINGERPRINT_BYTES;

/// Where in a slot's table `index` the fingerprint sample starts: the middle of the table, so
/// a move that copies only a prefix of a table is caught too.
pub(crate) fn fingerprint_offset(len: usize) -> usize {
    (len / 2 / FINGERPRINT_PART) * FINGERPRINT_PART
}

/// Bytes of the per-rank bulletin: `LAYERS x EXPERTS` little-endian u64 counts.
pub(crate) const BULLETIN_BYTES: usize = LAYERS * EXPERTS * 8;

pub(crate) fn encode_counts(counts: &[Vec<u64>]) -> Vec<u8> {
    counts.iter().flat_map(|layer| layer.iter().flat_map(|c| c.to_le_bytes())).collect()
}

pub(crate) fn decode_counts(bytes: &[u8]) -> Result<Vec<Vec<u64>>, String> {
    if bytes.len() != BULLETIN_BYTES {
        return Err(format!("expert re-placement: a bulletin holds {} bytes, expected {BULLETIN_BYTES}", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(EXPERTS * 8)
        .map(|layer| layer.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed, skewed popularity: a few very hot experts clustered on some ranks.
    fn skewed(seed: u64) -> Vec<u64> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..EXPERTS)
            .map(|e| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let base = 100 + state % 900;
                if e % 37 == 0 { base * 40 } else if e % 11 == 0 { base * 8 } else { base }
            })
            .collect()
    }

    #[test]
    fn identity_places_expert_e_on_rank_e_over_48() {
        let placement = Placement::identity();
        assert!(placement.is_bijection());
        assert_eq!((placement.rank(0), placement.rank(47), placement.rank(48), placement.rank(383)), (0, 0, 1, 7));
        assert_eq!(placement.moved(), 0);
        let map = placement.map_bytes();
        assert_eq!(map.len(), EXPERTS * 4);
        assert_eq!(i32::from_le_bytes(map[4 * 383..].try_into().unwrap()), 383);
    }

    #[test]
    fn swaps_keep_the_placement_a_bijection_and_lower_the_busiest_rank() {
        for seed in 1..6 {
            let counts = skewed(seed);
            let mut placement = Placement::identity();
            let before = rank_loads(&counts, &placement);
            let swaps = plan_swaps(&counts, &mut placement, 8);
            let after = rank_loads(&counts, &placement);
            assert!(placement.is_bijection());
            assert!(!swaps.is_empty() && swaps.len() <= 8);
            // An expert may trade twice (or return home), so the moved set is at most two per trade.
            assert!((2..=2 * swaps.len()).contains(&placement.moved()));
            assert_eq!(before.iter().sum::<u64>(), after.iter().sum::<u64>());
            assert!(after.iter().max() < before.iter().max());
            assert!(max_over_mean_permille(&after) < max_over_mean_permille(&before));
            // Each trade is between ranks and records the slots as they were before it.
            let mut replay = Placement::identity();
            for swap in &swaps {
                assert_eq!((replay.slot(swap.a), replay.slot(swap.b)), (swap.slot_a, swap.slot_b));
                assert_ne!(swap.slot_a / LOCAL, swap.slot_b / LOCAL);
                replay.trade(swap.a, swap.b);
            }
            assert_eq!(replay, placement);
        }
    }

    #[test]
    fn the_plan_is_the_same_on_every_rank_and_stops_when_even() {
        let counts = skewed(3);
        let (mut one, mut two) = (Placement::identity(), Placement::identity());
        assert_eq!(plan_swaps(&counts, &mut one, 16), plan_swaps(&counts, &mut two, 16));
        let even = vec![5u64; EXPERTS];
        let mut placement = Placement::identity();
        assert!(plan_swaps(&even, &mut placement, 8).is_empty());
        assert_eq!(placement, Placement::identity());
        // More rounds never make it worse.
        let mut more = one.clone();
        plan_swaps(&counts, &mut more, 8);
        assert!(rank_loads(&counts, &more).iter().max() <= rank_loads(&counts, &one).iter().max());
    }

    #[test]
    fn routes_are_counted_by_logical_expert_under_the_current_placement() {
        let counts = skewed(2);
        let mut placement = Placement::identity();
        let swaps = plan_swaps(&counts, &mut placement, 1);
        let swap = swaps[0];
        // After the trade the gate names `a` by the slot `b` used to have.
        let untouched = (0..EXPERTS).find(|&e| e != swap.a && e != swap.b).unwrap();
        let ids = [swap.slot_b as i64, swap.slot_b as i64, swap.slot_a as i64, -1, untouched as i64];
        let mut seen = vec![0u64; EXPERTS];
        count_routes(&ids, &placement, &mut seen).unwrap();
        assert_eq!((seen[swap.a], seen[swap.b], seen[untouched]), (2, 1, 1));
        assert_eq!(seen.iter().sum::<u64>(), 4);
        assert!(count_routes(&[EXPERTS as i64], &placement, &mut seen).is_err());
    }

    #[test]
    fn slot_bytes_follow_the_resident_table_layout() {
        let slot = SlotBytes::new(5120, 2304);
        assert_eq!(slot.l1, 4608 * 2560);
        assert_eq!(slot.l2, 5120 * 1152);
        assert_eq!(slot.l1_sf, 40 * 4608 * 4);
        assert_eq!(slot.l2_sf, 18 * 5120 * 4);
        assert_eq!(slot.total(), 18_800_640);
        let parts = slot.parts();
        assert_eq!(parts[3].2 + parts[3].1, slot.total());
        assert!(parts.windows(2).all(|w| w[0].2 + w[0].1 == w[1].2));
        assert!(staging_offset(1, &slot) - staging_offset(0, &slot) >= slot.total());
        assert!(BULLETIN_OFFSET + BULLETIN_BYTES <= STAGING_OFFSET);
        // The decode-size session the first device run reported: seven trades per pass.
        let per_pass = trades_per_pass(215_436_160, &slot);
        assert_eq!(per_pass, 7);
        assert!(staging_offset(per_pass, &slot) <= 215_436_160);
        assert_eq!(trades_per_pass(STAGING_OFFSET + slot.total() - 1, &slot), 0);
        assert_eq!(trades_per_pass(0, &slot), 0);
    }

    /// The device moves a pass the way this does: read every outgoing slot first, then write
    /// every incoming one. The result must be what trading one pair after another gives.
    #[test]
    fn moving_pass_by_pass_equals_trading_one_pair_at_a_time() {
        for (seed, max_swaps, per_pass) in [(1, 8, 7), (2, 16, 7), (3, 48, 7), (4, 8, 1), (5, 24, 3), (6, 48, 64)] {
            let mut trades = Vec::new();
            let mut finals = Vec::new();
            for layer in 0..3 {
                let counts = skewed(seed * 10 + layer as u64);
                let mut placement = Placement::identity();
                trades.extend(plan_swaps(&counts, &mut placement, max_swaps).into_iter().map(|swap| (layer, swap)));
                finals.push(placement);
            }
            // Slot contents are the logical expert they hold; every layer starts as the identity.
            let mut sequential: Vec<Vec<usize>> = vec![(0..EXPERTS).collect(); 3];
            for &(layer, swap) in &trades {
                sequential[layer].swap(swap.slot_a, swap.slot_b);
            }
            let mut batched: Vec<Vec<usize>> = vec![(0..EXPERTS).collect(); 3];
            let split = passes(&trades, per_pass);
            assert_eq!(split.iter().map(Vec::len).sum::<usize>(), trades.len());
            assert_eq!(split.concat(), trades, "passes keep the plan order");
            for pass in &split {
                assert!(!pass.is_empty() && pass.len() <= per_pass);
                let staged: Vec<(usize, usize)> = pass.iter()
                    .map(|&(layer, swap)| (batched[layer][swap.slot_a], batched[layer][swap.slot_b]))
                    .collect();
                for (&(layer, swap), (was_a, was_b)) in pass.iter().zip(staged) {
                    batched[layer][swap.slot_a] = was_b;
                    batched[layer][swap.slot_b] = was_a;
                }
            }
            assert_eq!(batched, sequential, "seed {seed}, {max_swaps} swaps, {per_pass} per pass");
            // And both are what the placement says: slot s holds logical expert `logical(s)`.
            for (layer, placement) in finals.iter().enumerate() {
                assert!((0..EXPERTS).all(|slot| sequential[layer][slot] == placement.logical(slot)));
            }
        }
    }

    #[test]
    fn an_expert_traded_twice_in_a_layer_splits_the_pass() {
        let first = Swap { a: 1, b: 50, slot_a: 1, slot_b: 50 };
        let second = Swap { a: 1, b: 100, slot_a: 50, slot_b: 100 };
        let other_layer = Swap { a: 1, b: 50, slot_a: 1, slot_b: 50 };
        let split = passes(&[(0, first), (0, second), (1, other_layer)], 7);
        assert_eq!(split, vec![vec![(0, first)], vec![(0, second), (1, other_layer)]]);
        // Without the split the second trade would stage slot 50 before the first refilled it.
        assert_eq!(passes(&[(0, first), (1, other_layer)], 7).len(), 1);
    }

    #[test]
    fn fingerprints_sample_inside_every_table() {
        let slot = SlotBytes::new(5120, 2304);
        for (_, len, _) in slot.parts() {
            let offset = fingerprint_offset(len);
            assert!(offset > 0 && offset + FINGERPRINT_PART <= len && offset % FINGERPRINT_PART == 0);
        }
        // The board fits in front of the staged slots of the smallest session seen.
        assert!(STAGING_OFFSET + FINGERPRINT_BOARD < 215_436_160);
    }

    #[test]
    fn counts_round_trip_through_the_bulletin() {
        let counts: Vec<Vec<u64>> = (0..LAYERS).map(|l| skewed(l as u64 + 1)).collect();
        let bytes = encode_counts(&counts);
        assert_eq!(bytes.len(), BULLETIN_BYTES);
        assert_eq!(decode_counts(&bytes).unwrap(), counts);
        assert!(decode_counts(&bytes[1..]).is_err());
    }
}
