//! The 1M single-sequence layered-KV exercise.
//!
//! This module owns the 1M capacity arithmetic and the driver that
//! exercises the landed tier ([`KvTier`], [`HostTwinArena`]) over a materialised KV
//! set. It is **correctness only**: no thresholds, no bandwidth claims, no timing.
//!
//! # What is populated, and why
//!
//! A real 1M prefill is not run here (and is infeasible in a sandbox). The 1M KV set
//! (2^20 tokens, 8192 blocks of `block_tokens=128`) is **written directly** through the
//! host twin's row API: every block first gets a deterministic whole-block byte pattern
//! (so the round trip is judged on every byte, not only on the rows a sample would
//! touch), then representative packed MLA rows and every full-layer indexer-K row are
//! written on top with per-block patterns. The gate is capacity plus tiering
//! correctness, not a 1M forward.
//!
//! # The named line
//!
//! Two lists name the values the observation line must carry, and they differ (`one_m`
//! in one, `one_m_bytes` plus `block_tokens`/`blocks`/`deficit_bytes` in the G-P5A1-10
//! one), so [`OneMCapacity::named_line`] emits the union: every value either list names
//! appears exactly once, and the only variable fields are the observation counters.
//!
//! # The 44 GiB budget
//!
//! The driver keeps `resident_capacity` blocks on the "device" and spills the rest
//! into the host tier. For the 1M configuration that is 6842 resident and 1350 host
//! blocks; the caller passes those two numbers explicitly, and
//! [`ExerciseConfig`] refuses a geometry that cannot hold the overflow.

use crate::kv::{KvConfig, KvDtype};
use crate::kv_tier::{HostTwinArena, KvTier, KvTierConfig, KvTierLedger};
use crate::{Error, Result};

/// 1M means 2^20 = 1 048 576 tokens.
pub const ONE_M_TOKENS: u32 = 1 << 20;

/// The per-card KV budget of the parallel plan: 44 GiB.
pub const KV_BUDGET_GIB: u64 = 44;

/// Block size in tokens (`kv.rs` requires a multiple of 128).
pub const BLOCK_TOKENS: u32 = 128;

/// Trunk layers of the checkpoint this engine targets.
pub const TRUNK_LAYERS: u32 = 78;

/// The number of MLA layers carried by the packed row: every trunk layer.
pub const MLA_LAYERS: u32 = TRUNK_LAYERS;

/// The full-layer schedule: `{0,1,2}` plus every `i >= 6` with `(i - 6) % 4 == 0`.
///
/// The load-time authority is `Mimo26fConfig::full_layers()` (read straight from
/// `indexer_types`, `config.rs`); this declaration reproduces the same 21-layer
/// schedule without a checkpoint on disk, and the G-P5A1-15 gate cross-checks its
/// length against `KvConfig`.
pub fn full_layer_schedule() -> Vec<u16> {
    (0..TRUNK_LAYERS as u16)
        .filter(|&i| i <= 2 || (i >= 6 && (i - 6) % 4 == 0))
        .collect()
}

/// The real 1M KV geometry: 78 trunk layers, the 21 full layers, FP8, 128-token
/// blocks and a 2^20-token context.
pub fn one_m_kv_config() -> KvConfig {
    KvConfig {
        layers: MLA_LAYERS,
        full_layers: full_layer_schedule(),
        block_tokens: BLOCK_TOKENS,
        max_tokens: ONE_M_TOKENS,
        dtype: KvDtype::Fp8E4M3,
    }
}

// ---------------------------------------------------------------------------
// Capacity arithmetic
// ---------------------------------------------------------------------------

/// The exact 1M capacity numbers, every one derived from a [`KvConfig`] rather than
/// re-typed here. The G-P5A1-15 gate owns the independent recomputation; this struct
/// is what the named line and the exercise judge against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OneMCapacity {
    pub per_token: u64,
    pub block_tokens: u64,
    pub block_bytes: u64,
    /// 1M in blocks (`max_tokens / block_tokens`).
    pub blocks: u64,
    pub one_m_bytes: u64,
    pub kv_budget_bytes: u64,
    /// Blocks the 44 GiB budget holds: a floor, never a round-up.
    pub resident_blocks: u64,
    /// Blocks that must live in the host tier: `blocks - resident_blocks`.
    pub host_blocks: u64,
    pub deficit_bytes: u64,
}

impl OneMCapacity {
    /// Derive every number from `cfg` plus the 44 GiB budget.
    pub fn from_config(cfg: &KvConfig) -> Result<Self> {
        cfg.validate()?;
        let blocks = cfg.blocks_per_request() as u64;
        let block_bytes = cfg.block_bytes();
        if block_bytes == 0 {
            return Err(Error::new("p5a1-1m: a zero-byte block cannot be tiered"));
        }
        let one_m_bytes = cfg.capacity(blocks as u32)?.bytes;
        let kv_budget_bytes = KV_BUDGET_GIB * 1024 * 1024 * 1024;
        // A floor: a rounded resident count would not fit the budget (the G-P5A1-15
        // negative pins it).
        let resident_blocks = (kv_budget_bytes / block_bytes).min(blocks);
        let host_blocks = blocks - resident_blocks;
        let deficit_bytes = one_m_bytes.saturating_sub(kv_budget_bytes);
        let capacity = OneMCapacity {
            per_token: cfg.per_token_bytes().total,
            block_tokens: cfg.block_tokens as u64,
            block_bytes,
            blocks,
            one_m_bytes,
            kv_budget_bytes,
            resident_blocks,
            host_blocks,
            deficit_bytes,
        };
        Ok(capacity)
    }

    /// The bytes the host tier must hold for the overflow.
    pub fn host_bytes(&self) -> u64 {
        self.host_blocks * self.block_bytes
    }

    /// The exact 1M capacity literals, as a self-check. A config that
    /// does not describe the real 1M geometry is refused by name instead of producing a
    /// plausible-looking line.
    pub fn check_literals(&self) -> Result<()> {
        let wants: [(&str, u64, u64); 9] = [
            ("per_token", self.per_token, 53_940),
            ("block_tokens", self.block_tokens, 128),
            ("block_bytes", self.block_bytes, 6_904_320),
            ("blocks", self.blocks, 8_192),
            ("one_m_bytes", self.one_m_bytes, 56_560_189_440),
            ("kv_budget_bytes", self.kv_budget_bytes, 47_244_640_256),
            ("resident_blocks", self.resident_blocks, 6_842),
            ("host_blocks", self.host_blocks, 1_350),
            ("deficit_bytes", self.deficit_bytes, 9_315_549_184),
        ];
        for (name, got, want) in wants {
            if got != want {
                return Err(Error::new(format!(
                    "p5a1-1m: capacity {name} = {got}, expected {want}"
                )));
            }
        }
        if self.resident_blocks * self.block_bytes > self.kv_budget_bytes {
            return Err(Error::new(
                "p5a1-1m: the resident block count does not fit the 44 GiB budget",
            ));
        }
        Ok(())
    }

    /// The `mimo26f-kv-tier` observation line.
    ///
    /// Both spellings of the 1M byte count, `one_m` and `one_m_bytes`, are
    /// present, together with `block_tokens`, `blocks`, `kv_budget_bytes`,
    /// `host_bytes` and `deficit_bytes`. Only `spills`, `fills` and `prefetch_hits`
    /// vary between runs; they are observations and carry no threshold.
    pub fn named_line(&self, obs: &TierObservations) -> String {
        format!(
            "mimo26f-kv-tier detail per_token={} one_m={} resident_blocks={} host_blocks={} \
             block_bytes={} blocks={} block_tokens={} one_m_bytes={} kv_budget_bytes={} \
             deficit_bytes={} host_bytes={} spills={} fills={} prefetch_hits={}",
            self.per_token,
            self.one_m_bytes,
            self.resident_blocks,
            self.host_blocks,
            self.block_bytes,
            self.blocks,
            self.block_tokens,
            self.one_m_bytes,
            self.kv_budget_bytes,
            self.deficit_bytes,
            self.host_bytes(),
            obs.spills,
            obs.fills,
            obs.prefetch_hits
        )
    }
}

/// Parse a `key=value` observation line into its numeric fields.
fn parse_line(line: &str) -> std::collections::BTreeMap<String, u64> {
    let mut out = std::collections::BTreeMap::new();
    for token in line.split_whitespace() {
        if let Some((key, value)) = token.split_once('=') {
            if let Ok(value) = value.parse::<u64>() {
                out.insert(key.to_string(), value);
            }
        }
    }
    out
}

/// Check a `mimo26f-kv-tier` line against a capacity: every literal must be present and
/// equal. This is the checker the lane's line goes through; feeding it a line with a
/// wrong count is a real rejection (`p5a1-1m: line <key> = <got>, expected <want>`).
pub fn check_named_line(line: &str, capacity: &OneMCapacity) -> Result<()> {
    if !line.starts_with("mimo26f-kv-tier detail ") {
        return Err(Error::new(format!(
            "p5a1-1m: not a mimo26f-kv-tier detail line: {line}"
        )));
    }
    let fields = parse_line(line);
    let wants: [(&str, u64); 11] = [
        ("per_token", capacity.per_token),
        ("block_tokens", capacity.block_tokens),
        ("block_bytes", capacity.block_bytes),
        ("blocks", capacity.blocks),
        ("one_m", capacity.one_m_bytes),
        ("one_m_bytes", capacity.one_m_bytes),
        ("kv_budget_bytes", capacity.kv_budget_bytes),
        ("resident_blocks", capacity.resident_blocks),
        ("host_blocks", capacity.host_blocks),
        ("deficit_bytes", capacity.deficit_bytes),
        ("host_bytes", capacity.host_bytes()),
    ];
    for (key, want) in wants {
        let got = fields
            .get(key)
            .ok_or_else(|| Error::new(format!("p5a1-1m: line is missing {key}")))?;
        if *got != want {
            return Err(Error::new(format!(
                "p5a1-1m: line {key} = {got}, expected {want}"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Observation counters (observations, no thresholds)
// ---------------------------------------------------------------------------

/// Everything the run observes. Only `spills`, `fills` and `prefetch_hits` reach the
/// named line; the rest is booked as observations in the report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TierObservations {
    pub spills: u64,
    pub fills: u64,
    pub prefetch_calls: u64,
    pub prefetch_hits: u64,
    pub evictions: u64,
    pub spill_bytes: u64,
    pub fill_bytes: u64,
    pub host_high_water: u32,
    /// Blocks still in the "device" arena when the run ended.
    pub live_resident: u32,
    /// Blocks in the host tier when the run ended.
    pub live_host: u32,
}

impl TierObservations {
    /// Read the counters off a tier ledger plus the tier's live bitmap/queues.
    pub fn from_tier(ledger: &KvTierLedger, live_resident: u32, live_host: u32) -> Self {
        TierObservations {
            spills: ledger.spills,
            fills: ledger.fills,
            prefetch_calls: ledger.prefetch_calls,
            prefetch_hits: ledger.prefetch_hits,
            evictions: ledger.evictions,
            spill_bytes: ledger.spill_bytes,
            fill_bytes: ledger.fill_bytes,
            host_high_water: ledger.host_high_water,
            live_resident,
            live_host,
        }
    }
}

// ---------------------------------------------------------------------------
// The exercise
// ---------------------------------------------------------------------------

/// How much KV to materialise and how to tier it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExerciseConfig {
    /// Whole blocks written into the arena stand-in.
    pub physical_blocks: u32,
    /// Blocks kept on the "device" side (the 44 GiB budget: 6842 for 1M).
    pub resident_capacity: u32,
    /// Host slots (the host-tier block count: 1350 for 1M).
    pub host_capacity: u32,
    /// Spilled blocks that are filled back, checked, and re-spilled.
    pub fill_back: u32,
}

/// What the exercise proved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExerciseOutcome {
    pub capacity: OneMCapacity,
    pub observations: TierObservations,
    /// Blocks spilled to the host tier by the first (overflow) batch.
    pub spilled_blocks: u32,
    /// Blocks filled back, byte-checked and re-spilled.
    pub filled_blocks: u32,
    /// MLA and indexer rows individually re-read after a fill.
    pub row_checks: u32,
    /// The named refusals the guards produced, in order.
    pub guard_refusals: Vec<String>,
    /// The exact `mimo26f-kv-tier` line, ready for the lane log.
    pub line: String,
}

/// The named refusal of a read of a spilled block.
pub fn spilled_refusal(physical: u32) -> String {
    format!("kv: block {physical} is spilled, fill it before use")
}

/// A 64-bit hash over a whole block, used to judge byte-exact round trips without
/// keeping a second copy of a 6.9 MiB payload. Eight bytes per mixing step, so a
/// 1350-block pass is seconds, not minutes.
fn block_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let v = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in chunks.remainder() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The deterministic whole-block byte pattern of `block` at `offset`.
fn block_pattern(block: u32, offset: usize) -> u8 {
    let x = (block as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (offset as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let x = x ^ (x >> 29);
    ((x >> 13) as u8) | 1
}

/// The bytes of one patterned row: `block` and `tag` select the row, `len` its width.
fn row_pattern(block: u32, tag: u64, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let x = (block as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ tag.wrapping_mul(0xD6E8_FEB8_6659_FD93)
                ^ (i as u64).wrapping_mul(0xA24B_AED4_963E_E407);
            let x = x ^ (x >> 31);
            ((x >> 17) as u8) | 1
        })
        .collect()
}

/// The (layer, within-block token) positions whose packed MLA row is written and
/// re-read: the first and last token of the block for layer 0, plus the last trunk
/// layer at the first token.
fn mla_samples(cfg: &KvConfig) -> Vec<(u32, u32)> {
    vec![
        (0, 0),
        (0, cfg.block_tokens - 1),
        (cfg.layers - 1, 0),
    ]
}

fn mla_tag(layer: u32, within: u32, segment: u32) -> u64 {
    0x4D4C_4100_0000_0000
        ^ ((layer as u64) << 24)
        ^ ((within as u64) << 8)
        ^ segment as u64
}

fn indexer_tag(layer: u32) -> u64 {
    0x494E_4400_0000_0000 ^ (layer as u64)
}

/// Write the deterministic base pattern and the representative rows of every block.
fn populate_blocks(arena: &mut HostTwinArena, req: u32, blocks: u32) -> Result<()> {
    let cfg = arena.host().config().clone();
    let block_bytes = cfg.block_bytes() as usize;
    let pass_bytes = cfg.dtype.k_pass_bytes() as usize;
    let scale_bytes = cfg.dtype.mla_scale_bytes() as usize;
    let rot_bytes = cfg.dtype.k_rot_bytes() as usize;
    let row_bytes = cfg.dtype.indexer_row_bytes() as usize;
    let samples = mla_samples(&cfg);
    // One reused payload: `fill_blocks` copies it, so the 1M run never holds a second
    // copy of the arena.
    let mut payload: Vec<Vec<u8>> = vec![vec![0u8; block_bytes]];
    for physical in 0..blocks {
        for (i, byte) in payload[0].iter_mut().enumerate() {
            *byte = block_pattern(physical, i);
        }
        arena
            .host_mut()
            .fill_blocks(req, &[physical], &payload)?;
        let pos = physical * cfg.block_tokens;
        for &(layer, within) in &samples {
            let pass = row_pattern(physical, mla_tag(layer, within, 0), pass_bytes);
            let scale = row_pattern(physical, mla_tag(layer, within, 1), scale_bytes);
            let rot = row_pattern(physical, mla_tag(layer, within, 2), rot_bytes);
            arena
                .host_mut()
                .write_mla(req, layer, pos + within, &pass, &scale, &rot)?;
        }
        for &layer in &cfg.full_layers {
            let row = row_pattern(physical, indexer_tag(layer as u32), row_bytes);
            arena
                .host_mut()
                .write_indexer_k(req, layer, pos, &row)?;
        }
    }
    Ok(())
}

/// Re-read every written MLA and indexer row of one block and compare it to its
/// pattern. Returns the number of rows checked.
fn check_rows(arena: &HostTwinArena, req: u32, physical: u32, cfg: &KvConfig) -> Result<u32> {
    let pos = physical * cfg.block_tokens;
    let mut checked = 0u32;
    for &(layer, within) in &mla_samples(cfg) {
        let mut pass = vec![0u8; cfg.dtype.k_pass_bytes() as usize];
        let mut scale = vec![0u8; cfg.dtype.mla_scale_bytes() as usize];
        let mut rot = vec![0u8; cfg.dtype.k_rot_bytes() as usize];
        arena
            .host()
            .read_mla(req, layer, pos + within, &mut pass, &mut scale, &mut rot)?;
        if pass != row_pattern(physical, mla_tag(layer, within, 0), pass.len())
            || scale != row_pattern(physical, mla_tag(layer, within, 1), scale.len())
            || rot != row_pattern(physical, mla_tag(layer, within, 2), rot.len())
        {
            return Err(Error::new(format!(
                "p5a1-1m: MLA row of physical block {physical} (layer {layer}, token {within}) \
                 did not round-trip"
            )));
        }
        checked += 1;
    }
    for &layer in &cfg.full_layers {
        let mut row = vec![0u8; cfg.dtype.indexer_row_bytes() as usize];
        arena
            .host()
            .read_indexer_k(req, layer, pos, &mut row)?;
        if row != row_pattern(physical, indexer_tag(layer as u32), row.len()) {
            return Err(Error::new(format!(
                "p5a1-1m: indexer-K row of physical block {physical} (layer {layer}) did not \
                 round-trip"
            )));
        }
        checked += 1;
    }
    Ok(checked)
}

/// Run the capacity and tiering exercise over `run.physical_blocks` materialised
/// blocks: keep `resident_capacity` on the device, spill the overflow into the host
/// tier, prove byte-exact round trips (whole block plus MLA and indexer-K rows), and
/// re-assert the two guards. Correctness only.
pub fn run_capacity_exercise(cfg: &KvConfig, run: &ExerciseConfig) -> Result<ExerciseOutcome> {
    cfg.validate()?;
    if run.physical_blocks == 0 {
        return Err(Error::new("p5a1-1m: the exercise needs at least one block"));
    }
    if run.resident_capacity == 0 || run.resident_capacity > run.physical_blocks {
        return Err(Error::new(format!(
            "p5a1-1m: resident_capacity={} is outside 1..={}",
            run.resident_capacity, run.physical_blocks
        )));
    }
    let overflow_count = run.physical_blocks - run.resident_capacity;
    if run.host_capacity < overflow_count || run.host_capacity == 0 {
        return Err(Error::new(format!(
            "p5a1-1m: {} host slots cannot hold the {overflow_count}-block overflow",
            run.host_capacity
        )));
    }
    if run.fill_back > overflow_count {
        return Err(Error::new(format!(
            "p5a1-1m: fill_back={} exceeds the {overflow_count}-block overflow",
            run.fill_back
        )));
    }
    let capacity = OneMCapacity::from_config(cfg)?;

    let mut arena = HostTwinArena::new(cfg.clone(), run.physical_blocks)?;
    let table: Vec<u32> = (0..run.physical_blocks).collect();
    let req = arena.attach_request(&table)?;
    populate_blocks(&mut arena, req, run.physical_blocks)?;

    let mut tier = KvTier::new(KvTierConfig::for_kv(
        cfg,
        run.physical_blocks,
        run.host_capacity,
    )?)?;
    tier.verify_queue_integrity()?;

    let overflow: Vec<u32> = (run.resident_capacity..run.physical_blocks).collect();
    let before: Vec<u64> = overflow
        .iter()
        .map(|&physical| arena.host().block_bytes(physical).map(block_hash))
        .collect::<Result<Vec<u64>>>()?;

    // One spill batch; the tier validates every payload before it commits.
    tier.move_to_host(&mut arena, req, &overflow)?;
    for (index, &physical) in overflow.iter().enumerate() {
        if tier.is_resident(physical) {
            return Err(Error::new(format!(
                "p5a1-1m: physical block {physical} was spilled but is still marked resident"
            )));
        }
        let slot = tier.host_slot(physical).ok_or_else(|| {
            Error::new(format!(
                "p5a1-1m: physical block {physical} has no host slot after the spill"
            ))
        })?;
        if slot.payload.len() as u64 != capacity.block_bytes {
            return Err(Error::new(format!(
                "p5a1-1m: host payload of physical block {physical} is {} B, a whole block is {} B",
                slot.payload.len(),
                capacity.block_bytes
            )));
        }
        if block_hash(&slot.payload) != before[index] {
            return Err(Error::new(format!(
                "p5a1-1m: the whole-block round trip of physical block {physical} lost bytes \
                 (the MLA region and the indexer-K region move together)"
            )));
        }
    }
    tier.verify_queue_integrity()?;
    if tier.ledger().evictions != 0 {
        return Err(Error::new(
            "p5a1-1m: a spill inside the host capacity must not evict a block",
        ));
    }

    let mut guard_refusals = Vec::new();
    let spilled = overflow[0];
    match tier.guard_read(spilled) {
        Ok(()) => {
            return Err(Error::new(format!(
                "p5a1-1m: a read of spilled block {spilled} was not refused"
            )));
        }
        Err(err) => guard_refusals.push(err.to_string()),
    }
    let expected = spilled_refusal(spilled);
    if guard_refusals[0] != expected {
        return Err(Error::new(format!(
            "p5a1-1m: the spilled-block refusal was '{}', expected '{expected}'",
            guard_refusals[0]
        )));
    }

    // A subset is filled back, byte-checked row by row, then re-spilled so the host
    // tier again holds exactly the overflow count.
    let fill_set: Vec<u32> = overflow
        .iter()
        .take(run.fill_back as usize)
        .copied()
        .collect();
    let fill_before: Vec<u64> = fill_set
        .iter()
        .map(|&physical| {
            tier.host_slot(physical)
                .map(|slot| block_hash(&slot.payload))
                .ok_or_else(|| {
                    Error::new(format!(
                        "p5a1-1m: physical block {physical} is not in the host tier"
                    ))
                })
        })
        .collect::<Result<Vec<u64>>>()?;
    tier.refresh();
    for &physical in &fill_set {
        tier.prefetch(physical)?;
    }
    let filled = tier.move_to_device(&mut arena, req, &fill_set)?;
    if filled != fill_set {
        return Err(Error::new(format!(
            "p5a1-1m: the fill batch was {filled:?}, expected {fill_set:?}"
        )));
    }
    let mut row_checks = 0u32;
    for (index, &physical) in fill_set.iter().enumerate() {
        if !tier.is_resident(physical) {
            return Err(Error::new(format!(
                "p5a1-1m: physical block {physical} was filled but is not resident"
            )));
        }
        if block_hash(arena.host().block_bytes(physical)?) != fill_before[index] {
            return Err(Error::new(format!(
                "p5a1-1m: the fill of physical block {physical} did not restore the spilled bytes"
            )));
        }
        row_checks += check_rows(&arena, req, physical, cfg)?;
    }
    tier.verify_queue_integrity()?;

    if !fill_set.is_empty() {
        tier.refresh();
        tier.move_to_host(&mut arena, req, &fill_set)?;
        for &physical in &fill_set {
            let slot = tier.host_slot(physical).ok_or_else(|| {
                Error::new(format!(
                    "p5a1-1m: physical block {physical} has no host slot after the re-spill"
                ))
            })?;
            if slot.payload.len() as u64 != capacity.block_bytes {
                return Err(Error::new(format!(
                    "p5a1-1m: re-spilled payload of physical block {physical} is not a whole block"
                )));
            }
        }
        tier.verify_queue_integrity()?;
    }

    // The step boundary: a move while a step is open is refused by name, and opening a
    // step while a move is in flight is refused by name.
    let window = tier.begin_step()?;
    match tier.move_to_host(&mut arena, req, &[0]) {
        Ok(_) => {
            return Err(Error::new(
                "p5a1-1m: a tier move inside a step window was not refused",
            ));
        }
        Err(err) => guard_refusals.push(err.to_string()),
    }
    drop(window);
    let batch = tier.begin_move_batch()?;
    match tier.begin_step() {
        Ok(_) => {
            return Err(Error::new(
                "p5a1-1m: opening a step while a move is in flight was not refused",
            ));
        }
        Err(err) => guard_refusals.push(err.to_string()),
    }
    drop(batch);

    tier.verify_queue_integrity()?;
    let observations = TierObservations::from_tier(
        tier.ledger(),
        tier.resident_bitmap().count(),
        tier.host_blocks(),
    );
    let line = capacity.named_line(&observations);
    Ok(ExerciseOutcome {
        capacity,
        observations,
        spilled_blocks: overflow.len() as u32,
        filled_blocks: fill_set.len() as u32,
        row_checks,
        guard_refusals,
        line,
    })
}
