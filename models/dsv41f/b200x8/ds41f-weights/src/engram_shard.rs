//! Engram row sharding: which rank holds a master row, and its local row index.
//!
//! ## The rule, and where it is confirmed
//!
//! The Engram embedding tables are not replicated: they are split over the
//! *Engram* parallel axis, whose width is `engram_parallel_size`
//! (`deepinfer/config.py:172`, `engram_parallel_size or model_parallel_size *
//! data_parallel_size`, i.e. 8 for a DP8+EP8 run). The split is done when the
//! parameter is allocated, in `engram_parameters.py:26-31`:
//!
//! ```text
//! alignment   = lcm(256, enp)                                  (line 27)
//! padded_rows = ceil(master_rows / alignment) * alignment      (line 29)
//! per_part    = padded_rows / enp                              (line 30)
//! row_start   = rank * per_part                                (line 31)
//! param       = [per_part, embedding_dim]                      (line 34)
//! ```
//!
//! and the loader fills it in `hugging_face/weights.py:357-382`: start at
//! `row_start` (line 357), copy `valid_rows = min(per_part, table_rows -
//! row_start)` rows (line 367; the copy is lines 370-378), then zero the weight
//! rows and set the scales of `valid_rows..per_part` to 1 (lines 379-382)
//! because "HF does not store alignment rows". So, for `0 <= master <
//! master_rows` and integer
//! division:
//!
//! ```text
//! owner(master)         = master / per_part
//! local(master)         = master % per_part
//! master(owner, local)  = owner * per_part + local
//! ```
//!
//! The device-side row fetch performs the same division on the padded space
//! (`vendor/DeepEP/deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh:105-120`):
//! `num_entries_per_rank` is the runtime's `num_local_embeddings` (i.e.
//! `per_part`, `v4_modules/engram.py:86`), and
//! `intra_peer_rank_idx = peer_local_idx / num_entries_per_rank`,
//! `local_entry_idx = peer_local_idx % num_entries_per_rank`. That is the same
//! contiguous-range split read from the other end, which is why this module can
//! state the rule once instead of guessing it twice.
//!
//! ## Padding is not data
//!
//! `padded_rows - master_rows` rows exist only to make the split equal and
//! 256-aligned. They are allocated, zeroed and given unit scales, and the device
//! fetch's global index space covers them (it spans
//! `num_ranks * num_entries_per_rank = padded_rows`), so a caller that treats
//! them as data gets a row of zeros with scale 1 instead of an error. No hash
//! produces one: the per-head primes sum to exactly `master_rows`, which the
//! loader validates as `sum(primes[layer]) == rows[layer]` (`ds4_engram.c:32-38`,
//! quoted in the Engram contract), so `[0, master_rows)` is
//! the addressable space. [`EngramTable::master_of`]
//! therefore returns [`LocalRow::Padding`] rather than a number for those slots,
//! and [`EngramTable::place`] refuses a master index past the end outright.
//!
//! The padding exists on the highest rank that intersects it: for this
//! checkpoint's two tables at enp=8 that is rank 7, with 232 rows of layer 1 and
//! 214 of layer 14 (446 rows, 117,744 B of the 264 B row).
//!
//! ## What this module is not
//!
//! It does not read bytes, own a transport, or decide what a caller does with a
//! remote row. [`EngramTable::place`] answers "who owns this row and where is it
//! in the owner's table"; a caller with only its own table image must fetch a
//! remote row from its owner (the engine's device fetch does exactly that at
//! `engram_fetch.cuh:119-126`), and a host reader with the shared checkpoint can
//! read the owner's slice, which is the same bytes the owner holds.

use crate::plan::Item;
use crate::safetensors::DType;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

/// Rows per alignment block in the reference (`engram_parameters.py:27`).
pub const ROW_ALIGNMENT: usize = 256;

/// One Engram table's row geometry at a given Engram parallel width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramTable {
    master_rows: usize,
    enp: usize,
    alignment: usize,
    padded_rows: usize,
    rows_per_rank: usize,
}

impl EngramTable {
    /// The table of `master_rows` rows split over `enp` ranks.
    ///
    /// `master_rows` is the checkpoint's own row count, i.e. the sum of the
    /// per-head prime vocabularies (`engram_num_embeddings` in `config.json`,
    /// 384,006,168 for layer 1 and 384,016,682 for layer 14 of the pinned
    /// checkpoint). Fails on a zero row count or a zero width instead of
    /// dividing by zero.
    pub fn new(master_rows: usize, enp: usize) -> Result<Self, String> {
        if master_rows == 0 {
            return Err("an Engram table needs at least one row".to_string());
        }
        if enp == 0 {
            return Err("engram_parallel_size must be positive".to_string());
        }
        let alignment = (ROW_ALIGNMENT / gcd(ROW_ALIGNMENT, enp))
            .checked_mul(enp)
            .ok_or("Engram row alignment overflow")?;
        let padded_rows = master_rows
            .div_ceil(alignment)
            .checked_mul(alignment)
            .ok_or("Engram padded row count overflow")?;
        // The alignment is a multiple of the width, so the split is equal.
        let rows_per_rank = padded_rows / enp;
        debug_assert_eq!(rows_per_rank * enp, padded_rows);
        Ok(Self { master_rows, enp, alignment, padded_rows, rows_per_rank })
    }

    /// The reference's `alignment`, `lcm(256, enp)`.
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Rows the checkpoint stores, i.e. the master row space.
    pub fn master_rows(&self) -> usize {
        self.master_rows
    }

    /// Engram parallel width.
    pub fn enp(&self) -> usize {
        self.enp
    }

    /// Rows after padding to `lcm(256, enp)`, `enp * rows_per_rank`.
    pub fn padded_rows(&self) -> usize {
        self.padded_rows
    }

    /// Rows each rank's parameter holds, padding included (`num_per_part`).
    pub fn rows_per_rank(&self) -> usize {
        self.rows_per_rank
    }

    /// Rows that exist only as alignment padding.
    pub fn padding_rows(&self) -> usize {
        self.padded_rows - self.master_rows
    }

    /// The row a rank's local table starts at (`row_start`).
    pub fn row_start(&self, rank: usize) -> Result<usize, String> {
        if rank >= self.enp {
            return Err(format!("rank {rank} is outside [0, {})", self.enp));
        }
        Ok(rank * self.rows_per_rank)
    }

    /// The rank that owns `master`, the reference's `master / per_part`.
    pub fn owner_of(&self, master: usize) -> Result<usize, String> {
        self.check_master(master)?;
        Ok(master / self.rows_per_rank)
    }

    /// Where `master` lives: the owner and the row in the owner's local table.
    pub fn place(&self, master: usize) -> Result<RowPlacement, String> {
        self.check_master(master)?;
        let owner = master / self.rows_per_rank;
        let local = master - owner * self.rows_per_rank;
        Ok(RowPlacement { owner, local })
    }

    /// The inverse: what master row a rank's local row is, or padding.
    ///
    /// This is the direction a tiling check walks, so it does not reuse
    /// [`EngramTable::place`]'s division: it adds the rank's `row_start` and
    /// compares against the master row count.
    pub fn master_of(&self, rank: usize, local: usize) -> Result<LocalRow, String> {
        if rank >= self.enp {
            return Err(format!("rank {rank} is outside [0, {})", self.enp));
        }
        if local >= self.rows_per_rank {
            return Err(format!(
                "local row {local} is outside [0, {}) of rank {rank}",
                self.rows_per_rank
            ));
        }
        let master = rank * self.rows_per_rank + local;
        if master < self.master_rows {
            Ok(LocalRow::Real(master))
        } else {
            Ok(LocalRow::Padding)
        }
    }

    /// The local rows of `rank` that are real, as a range (`0..n`).
    pub fn real_locals(&self, rank: usize) -> Result<std::ops::Range<usize>, String> {
        let start = self.row_start(rank)?;
        Ok(0..self.master_rows.saturating_sub(start).min(self.rows_per_rank))
    }

    /// The local rows of `rank` that are padding, as a range.
    pub fn padding_locals(&self, rank: usize) -> Result<std::ops::Range<usize>, String> {
        let real = self.real_locals(rank)?;
        Ok(real.end..self.rows_per_rank)
    }

    /// Real master rows `rank` holds.
    pub fn real_rows(&self, rank: usize) -> Result<usize, String> {
        Ok(self.real_locals(rank)?.len())
    }

    fn check_master(&self, master: usize) -> Result<(), String> {
        if master >= self.master_rows {
            return Err(format!(
                "master row {master} is outside the {}-row table (rows [{}, {}) are alignment \
                 padding and are not data)",
                self.master_rows, self.master_rows, self.padded_rows
            ));
        }
        Ok(())
    }
}

/// A master row's home: `owner`'s local row `local`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowPlacement {
    pub owner: usize,
    pub local: usize,
}

/// What one local row of a rank holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalRow {
    /// The master row it mirrors.
    Real(usize),
    /// An alignment row: allocated, zeroed, and never a hash result.
    Padding,
}

/// One rank's slice of the tiled row space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankShare {
    pub rank: usize,
    /// Master row the rank's local row 0 is (`row_start`).
    pub row_start: usize,
    pub real_rows: usize,
    pub padding_rows: usize,
    /// Bytes read from the checkpoint: `real_rows * row_bytes`.
    pub real_bytes: usize,
    /// Bytes of alignment rows: `padding_rows * row_bytes`.
    pub padding_bytes: usize,
    /// Bytes the rank's parameter holds: `(real_rows + padding_rows) * row_bytes`.
    pub slot_bytes: usize,
}

/// The row split of one table, with the reconciliation checked rather than
/// stated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramTiling {
    pub master_rows: usize,
    pub enp: usize,
    pub alignment: usize,
    pub padded_rows: usize,
    pub rows_per_rank: usize,
    pub row_bytes: usize,
    pub shares: Vec<RankShare>,
    /// `master_rows * row_bytes`: the table the checkpoint stores.
    pub master_bytes: usize,
    /// `padded_rows * row_bytes`: the eight ranks' slots together.
    pub padded_bytes: usize,
    /// `padded_bytes - master_bytes`: the alignment rows' bytes.
    pub padding_bytes: usize,
    pub problems: Vec<String>,
}

impl EngramTiling {
    pub fn pass(&self) -> bool {
        self.problems.is_empty()
    }

    /// The figure a plain division produces: `master_bytes / enp`.
    ///
    /// It is the *mean* of the ranks' loaded bytes, not any rank's row count:
    /// when it is not a multiple of `row_bytes` no rank can hold it as whole
    /// rows. Compare [`EngramTiling::shares`], whose `slot_bytes` is the same
    /// for every rank and includes the padding.
    pub fn mean_bytes(&self) -> usize {
        self.master_bytes / self.enp
    }

    /// Every rank's resident slot is the same size, which is what makes the
    /// per-rank footprint a constant rather than a mean.
    pub fn uniform_slots(&self) -> bool {
        self.shares.iter().all(|share| share.slot_bytes == self.shares[0].slot_bytes)
    }
}

/// Tiles one table over `enp` ranks and reconciles the bytes.
///
/// The tiling is derived by *accumulating* each rank's start, not by
/// multiplying, and then checked against [`EngramTable::row_start`] and the
/// boundary rows of [`EngramTable::master_of`] / [`EngramTable::place`]. For a
/// small table (at most [`EXHAUSTIVE_ROWS`]) the whole master space is walked
/// and every row must appear exactly once; larger tables are proven by the
/// interval chain, which is exact because each rank's real rows are a contiguous
/// range by construction.
pub fn tile(table: &EngramTable, row_bytes: usize) -> EngramTiling {
    let mut problems = Vec::new();
    if row_bytes == 0 {
        problems.push("row_bytes is zero, so no byte figure is meaningful".to_string());
    }
    let mut shares = Vec::with_capacity(table.enp);
    let mut next = 0usize;
    for rank in 0..table.enp {
        let row_start = next;
        let real_rows = table.master_rows.saturating_sub(row_start).min(table.rows_per_rank);
        let padding_rows = table.rows_per_rank - real_rows;
        shares.push(RankShare {
            rank,
            row_start,
            real_rows,
            padding_rows,
            real_bytes: real_rows * row_bytes,
            padding_bytes: padding_rows * row_bytes,
            slot_bytes: table.rows_per_rank * row_bytes,
        });
        next += table.rows_per_rank;
    }

    // The accumulated start and the multiplied `row_start` are two derivations
    // of the same number; a disagreement is a defect in one of them.
    for share in &shares {
        match table.row_start(share.rank) {
            Ok(start) if start == share.row_start => {}
            Ok(start) => problems.push(format!(
                "rank {}: accumulated row_start {} but row_start() says {start}",
                share.rank, share.row_start
            )),
            Err(error) => problems.push(error),
        }
        let real = table.real_locals(share.rank);
        match real {
            Ok(range) if range.len() == share.real_rows => {}
            Ok(range) => problems.push(format!(
                "rank {}: tiling says {} real rows but real_locals says {}",
                share.rank,
                share.real_rows,
                range.len()
            )),
            Err(error) => problems.push(error),
        }
        // Boundary rows, in both directions. `place` is the division path and
        // `master_of` the addition path, so a wrong constant in either shows up.
        if share.real_rows > 0 {
            for local in [0, share.real_rows - 1] {
                match table.master_of(share.rank, local) {
                    Ok(LocalRow::Real(master)) if master == share.row_start + local => {}
                    other => problems.push(format!(
                        "rank {} local {local}: master_of returned {other:?}, expected master {}",
                        share.rank,
                        share.row_start + local
                    )),
                }
                match table.place(share.row_start + local) {
                    Ok(place)
                        if place.owner == share.rank && place.local == local => {}
                    other => problems.push(format!(
                        "rank {} local {local}: place(master {}) returned {other:?}",
                        share.rank,
                        share.row_start + local
                    )),
                }
            }
            match table.master_of(share.rank, share.real_rows) {
                Ok(LocalRow::Padding) => {}
                other if share.padding_rows > 0 => problems.push(format!(
                    "rank {}: local row {} should be padding, master_of returned {other:?}",
                    share.rank, share.real_rows
                )),
                _ => {}
            }
        } else {
            // A rank with no real rows still has a local row 0: it is padding,
            // and an error here means the rank has no rows at all.
            match table.master_of(share.rank, 0) {
                Ok(LocalRow::Padding) => {}
                other => problems.push(format!(
                    "rank {} holds no real rows but local 0 is {other:?}",
                    share.rank
                )),
            }
        }
    }

    if next != table.padded_rows {
        problems.push(format!(
            "the ranks' row starts accumulate to {next} but padded_rows is {}",
            table.padded_rows
        ));
    }
    let real_total: usize = shares.iter().map(|share| share.real_rows).sum();
    let padding_total: usize = shares.iter().map(|share| share.padding_rows).sum();
    if real_total != table.master_rows {
        problems.push(format!(
            "the shares hold {real_total} real rows but the table has {}",
            table.master_rows
        ));
    }
    if padding_total != table.padding_rows() {
        problems.push(format!(
            "the shares hold {padding_total} padding rows but the table padded {}",
            table.padding_rows()
        ));
    }
    let master_bytes = table.master_rows * row_bytes;
    let padded_bytes = table.padded_rows * row_bytes;
    let padding_bytes = padded_bytes - master_bytes;
    let real_bytes: usize = shares.iter().map(|share| share.real_bytes).sum();
    let slot_bytes: usize = shares.iter().map(|share| share.slot_bytes).sum();
    if real_bytes != master_bytes {
        problems.push(format!(
            "the ranks' real bytes sum to {real_bytes} but the table is {master_bytes}"
        ));
    }
    if slot_bytes != padded_bytes {
        problems.push(format!(
            "the ranks' slots sum to {slot_bytes} but the padded table is {padded_bytes}"
        ));
    }

    if table.master_rows <= EXHAUSTIVE_ROWS {
        problems.extend(exhaustive_problems(table));
    }

    EngramTiling {
        master_rows: table.master_rows,
        enp: table.enp,
        alignment: table.alignment,
        padded_rows: table.padded_rows,
        rows_per_rank: table.rows_per_rank,
        row_bytes,
        shares,
        master_bytes,
        padded_bytes,
        padding_bytes,
        problems,
    }
}

/// Rows below which [`tile`] walks every master row instead of chaining
/// intervals. Small enough that the walk is free, large enough to cover every
/// awkward size a test wants.
pub const EXHAUSTIVE_ROWS: usize = 1 << 16;

/// Walks the master row space and checks each row is placed exactly once.
///
/// This is the O(rows) proof [`tile`] uses for small tables. It is public
/// because the real 384M-row tables cannot afford it inside the routine gate; a
/// test that wants the exhaustive statement for them runs it per rank in
/// parallel (see the tests).
pub fn exhaustive_problems(table: &EngramTable) -> Vec<String> {
    let mut problems = Vec::new();
    let mut seen = vec![0u8; table.master_rows];
    for rank in 0..table.enp {
        let Ok(real) = table.real_locals(rank) else {
            problems.push(format!("rank {rank} has no real row range"));
            continue;
        };
        for local in real {
            match table.master_of(rank, local) {
                Ok(LocalRow::Real(master)) if master < table.master_rows => {
                    seen[master] += 1;
                }
                other => problems.push(format!(
                    "rank {rank} local {local}: master_of returned {other:?}"
                )),
            }
        }
    }
    let missing = seen.iter().filter(|count| **count == 0).count();
    let doubled = seen.iter().filter(|count| **count > 1).count();
    if missing != 0 || doubled != 0 {
        problems.push(format!(
            "{missing} master rows are in no rank and {doubled} are in more than one"
        ));
    }
    problems
}

/// The Engram tables of a checkpoint, as row geometry rather than bytes.
///
/// One entry per `layers.{n}.engram.embed.weight` / `.scale` pair, sorted by
/// layer. The two tensors of a pair must agree on the row count and both be
/// two-dimensional; the row width is derived from the declared shape and dtype
/// rather than assumed, so the byte figures follow the checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramTableSpec {
    pub layer: usize,
    pub master_rows: usize,
    /// `shape[1] * dtype_bytes` of the weight table.
    pub weight_row_bytes: usize,
    /// `shape[1] * dtype_bytes` of the scale table.
    pub scale_row_bytes: usize,
}

impl EngramTableSpec {
    /// Bytes of one row across both tensors of the pair.
    pub fn row_bytes(&self) -> usize {
        self.weight_row_bytes + self.scale_row_bytes
    }

    /// Collects the table specs from a plan's items.
    ///
    /// The names are classified by [`engram_table_layer`], the same function the
    /// shard plan uses, so a new spelling cannot be an Engram table to one side
    /// and a replicated tensor to the other.
    pub fn from_items<'a>(
        items: impl Iterator<Item = &'a crate::plan::Item>,
    ) -> Result<Vec<Self>, String> {
        use std::collections::BTreeMap;

        #[derive(Default)]
        struct Pair {
            weight: Option<(usize, usize)>,
            scale: Option<(usize, usize)>,
        }
        let mut pairs: BTreeMap<usize, Pair> = BTreeMap::new();
        for item in items {
            let Some(layer) = engram_table_layer(&item.hf_name) else {
                continue;
            };
            if item.shape.len() != 2 {
                return Err(format!("{}: an Engram table is 2-D, got {:?}", item.hf_name, item.shape));
            }
            let width = item
                .dtype
                .size()
                .ok_or_else(|| format!("{}: dtype has no byte width", item.hf_name))?
                * item.shape[1];
            let pair = pairs.entry(layer).or_default();
            let slot = if item.hf_name.ends_with(".weight") {
                &mut pair.weight
            } else {
                &mut pair.scale
            };
            if slot.replace((item.shape[0], width)).is_some() {
                return Err(format!("layer {layer}: two {} tensors", item.hf_name));
            }
        }
        let mut specs = Vec::with_capacity(pairs.len());
        for (layer, pair) in pairs {
            let (rows, weight_row_bytes) = pair
                .weight
                .ok_or_else(|| format!("layer {layer}: Engram table weight is absent from the plan"))?;
            let (scale_rows, scale_row_bytes) = pair.scale.ok_or_else(|| {
                format!("layer {layer}: Engram table scale is absent from the plan")
            })?;
            if rows != scale_rows {
                return Err(format!(
                    "layer {layer}: weight has {rows} rows but scale has {scale_rows}"
                ));
            }
            specs.push(Self { layer, master_rows: rows, weight_row_bytes, scale_row_bytes });
        }
        Ok(specs)
    }
}

/// One rank's Engram residency: the slot rows every table allocates there.
///
/// The per-rank footprint is the same for every rank (`rows_per_rank` rows per
/// table), while the bytes actually read from the checkpoint differ on the rank
/// that carries the alignment rows. Both are exposed; the accounting needs the
/// first and a loader needs the second.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramResidency {
    pub rank: usize,
    pub enp: usize,
    pub tables: Vec<EngramTableResidency>,
}

/// One table's share on the rank [`EngramResidency`] describes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramTableResidency {
    pub rank: usize,
    pub spec: EngramTableSpec,
    pub table: EngramTable,
}

impl EngramTableResidency {
    pub fn row_bytes(&self) -> usize {
        self.spec.row_bytes()
    }

    /// Rows the rank reads from the checkpoint for this table.
    pub fn real_rows(&self) -> usize {
        self.table.real_rows(self.rank).unwrap_or(0)
    }

    pub fn padding_rows(&self) -> usize {
        self.table.rows_per_rank() - self.real_rows()
    }

    /// Bytes read from the checkpoint: the table's rows in the rank's range.
    pub fn real_bytes(&self) -> usize {
        self.real_rows() * self.row_bytes()
    }

    /// Bytes the rank's parameter holds, alignment rows included.
    pub fn slot_bytes(&self) -> usize {
        self.table.rows_per_rank() * self.row_bytes()
    }

    pub fn tile(&self) -> EngramTiling {
        tile(&self.table, self.row_bytes())
    }
}

impl EngramResidency {
    /// Builds the residency of `rank` from table specs.
    pub fn new(specs: Vec<EngramTableSpec>, enp: usize, rank: usize) -> Result<Self, String> {
        let enp = enp.max(1);
        if rank >= enp {
            return Err(format!("rank {rank} is outside the Engram width {enp}"));
        }
        let mut tables = Vec::with_capacity(specs.len());
        for spec in specs {
            tables.push(EngramTableResidency {
                rank,
                table: EngramTable::new(spec.master_rows, enp)?,
                spec,
            });
        }
        Ok(Self { rank, enp, tables })
    }

    /// The whole checkpoint's Engram payload, across every table.
    pub fn master_bytes(&self) -> usize {
        self.tables.iter().map(|table| table.spec.master_rows * table.row_bytes()).sum()
    }

    /// This rank's resident Engram bytes, alignment rows included.
    pub fn slot_bytes(&self) -> usize {
        self.tables.iter().map(EngramTableResidency::slot_bytes).sum()
    }

    /// This rank's loaded Engram bytes, i.e. without alignment rows.
    pub fn real_bytes(&self) -> usize {
        self.tables.iter().map(EngramTableResidency::real_bytes).sum()
    }

    pub fn slot_rows(&self) -> usize {
        self.tables.iter().map(|table| table.table.rows_per_rank()).sum()
    }

    pub fn real_rows(&self) -> usize {
        self.tables.iter().map(EngramTableResidency::real_rows).sum()
    }

    pub fn padding_rows(&self) -> usize {
        self.tables.iter().map(EngramTableResidency::padding_rows).sum()
    }

    pub fn padding_bytes(&self) -> usize {
        self.slot_bytes() - self.real_bytes()
    }
}

/// Read the rank's checkpoint partition into caller-owned FP8 weights and UE8M0 scale bytes.
/// Each weight row holds a head, and each scale row holds one exponent per 32 channels.
/// Four consecutive exponent bytes form one little-endian packed I32 scale word.
/// The caller can pass the weight allocation to DeepEP and use the packed scale shard
/// as the local input of a rank-ordered all-gather.
/// Discard both destinations if checkpoint I/O fails.
pub fn load_fp8_engram_partition(
    weight: &Item,
    scale: &Item,
    enp: usize,
    rank: usize,
    weight_out: &mut [u8],
    scale_out: &mut [u8],
) -> Result<(), String> {
    let [rows, hidden] = *weight.shape.as_slice() else {
        return Err(format!(
            "{}: expected a two-dimensional Engram weight",
            weight.hf_name
        ));
    };
    if weight.dtype != DType::F8E4M3 || hidden == 0 || hidden % 128 != 0 {
        return Err(format!(
            "{}: expected FP8 E4M3 rows with a positive multiple of 128 columns",
            weight.hf_name
        ));
    }
    let scale_width = hidden / 32;
    if scale.dtype != DType::F8E8M0 || scale.shape != [rows, scale_width] {
        return Err(format!(
            "{}: expected UE8M0 scales with shape [{rows}, {scale_width}]",
            scale.hf_name
        ));
    }
    let table = EngramTable::new(rows, enp)?;
    let start = table.row_start(rank)?;
    let real = table.real_rows(rank)?;

    fn partition_bytes(
        item: &Item,
        table: &EngramTable,
        start: usize,
        real: usize,
        width: usize,
        output_size: usize,
    ) -> Result<(u64, usize), String> {
        let byte_overflow = || format!("{}: Engram partition byte count overflow", item.hf_name);
        let needed = table
            .rows_per_rank()
            .checked_mul(width)
            .ok_or_else(byte_overflow)?;
        if output_size != needed {
            return Err(format!(
                "{}: Engram partition destination has {output_size} bytes, expected {needed}",
                item.hf_name
            ));
        }
        let tensor_bytes = table
            .master_rows()
            .checked_mul(width)
            .ok_or_else(byte_overflow)?;
        if item.end.checked_sub(item.begin) != Some(tensor_bytes) {
            return Err(format!(
                "{}: Engram tensor payload length does not match its shape",
                item.hf_name
            ));
        }
        let tensor_end = item
            .data_start
            .checked_add(item.end as u64)
            .ok_or_else(byte_overflow)?;
        let real_bytes = real.checked_mul(width).ok_or_else(byte_overflow)?;
        // An all-padding rank has no checkpoint range to read.
        let local_offset = if real == 0 {
            0
        } else {
            start.checked_mul(width).ok_or_else(byte_overflow)?
        };
        let offset = item
            .data_start
            .checked_add(item.begin as u64)
            .and_then(|offset| offset.checked_add(local_offset as u64))
            .ok_or_else(byte_overflow)?;
        if offset.checked_add(real_bytes as u64).ok_or_else(byte_overflow)? > tensor_end {
            return Err(format!("{}: Engram partition exceeds the tensor payload", item.hf_name));
        }
        Ok((offset, real_bytes))
    }

    fn read_partition(
        item: &Item,
        offset: u64,
        real: usize,
        padding: u8,
        output: &mut [u8],
    ) -> Result<(), String> {
        let (bytes, tail) = output.split_at_mut(real);
        if !bytes.is_empty() {
            let mut read = || {
                let mut shard = File::open(&item.shard)?;
                shard.seek(SeekFrom::Start(offset))?;
                shard.read_exact(bytes)
            };
            read().map_err(|error| {
                format!(
                    "{}: read Engram partition in {} at {offset}: {error}",
                    item.hf_name,
                    item.shard.display()
                )
            })?;
        }
        tail.fill(padding);
        Ok(())
    }

    let (weight_offset, weight_real) =
        partition_bytes(weight, &table, start, real, hidden, weight_out.len())?;
    let (scale_offset, scale_real) =
        partition_bytes(scale, &table, start, real, scale_width, scale_out.len())?;
    read_partition(weight, weight_offset, weight_real, 0, weight_out)?;
    read_partition(scale, scale_offset, scale_real, 127, scale_out)
}

/// The layer of an Engram embedding table, or `None` for every other tensor.
///
/// `engram.embed.weight` / `.scale` are the tables; the projection tensors
/// around them (`engram.q_weight`, `engram.wkv.weight`, ...) are replicated
/// `ReplicatedLinear`s in the reference and stay replicated here. The shard plan
/// re-exports this function, so there is one classification of the names.
pub fn engram_table_layer(hf_name: &str) -> Option<usize> {
    let name = hf_name.strip_prefix("model.").unwrap_or(hf_name);
    let rest = name.strip_prefix("layers.")?;
    let (layer, tail) = rest.split_once('.')?;
    if tail != "engram.embed.weight" && tail != "engram.embed.scale" {
        return None;
    }
    layer.parse().ok()
}

fn gcd(a: usize, b: usize) -> usize {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checkpoint's own row counts (`config.json` `text_config.
    /// engram_num_embeddings`, confirmed against the tensor headers of
    /// `model-00047-of-00048` and `model-00048-of-00048`: shapes
    /// `[384006168,256]` and `[384016682,256]`).
    const LAYER1_ROWS: usize = 384_006_168;
    const LAYER14_ROWS: usize = 384_016_682;
    /// F8_E4M3 weight row 256 B + F8_E8M0 scale row 8 B.
    const ROW_BYTES: usize = 256 + 8;

    fn tables() -> Vec<EngramTable> {
        vec![
            EngramTable::new(LAYER1_ROWS, 8).unwrap(),
            EngramTable::new(LAYER14_ROWS, 8).unwrap(),
        ]
    }

    fn spec(layer: usize, rows: usize) -> EngramTableSpec {
        EngramTableSpec { layer, master_rows: rows, weight_row_bytes: 256, scale_row_bytes: 8 }
    }

    #[test]
    fn fp8_partition_loads_checkpoint_bytes_and_fills_all_padding() {
        use std::io::Write;

        let path =
            std::env::temp_dir().join(format!("ds41f-engram-fp8-partition-{}", std::process::id()));
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .unwrap();
        let rows = 67;
        let hidden = 128;
        let weights: Vec<_> = (0..rows)
            .flat_map(|row| std::iter::repeat_n(row as u8, hidden))
            .collect();
        let scales: Vec<_> = (0..rows).flat_map(|row| [row as u8, 1, 127, 254]).collect();
        file.write_all(&[0xBB; 17]).unwrap();
        file.write_all(&weights).unwrap();
        file.write_all(&scales).unwrap();
        drop(file);
        let weight = Item {
            hf_name: "weight".into(),
            internal: "weight".into(),
            shard: path.clone(),
            dtype: DType::F8E4M3,
            shape: vec![rows, hidden],
            begin: 7,
            end: 7 + weights.len(),
            data_start: 10,
        };
        let scale = Item {
            hf_name: "scale".into(),
            internal: "scale".into(),
            shard: path.clone(),
            dtype: DType::F8E8M0,
            shape: vec![rows, hidden / 32],
            begin: weight.end,
            end: weight.end + scales.len(),
            data_start: weight.data_start,
        };
        let mut out_weight = vec![0xFF; 32 * hidden];
        let mut out_scale = vec![0xFF; 32 * hidden / 32];
        load_fp8_engram_partition(&weight, &scale, 8, 2, &mut out_weight, &mut out_scale).unwrap();
        assert_eq!(&out_weight[..3 * hidden], &weights[64 * hidden..]);
        assert_eq!(&out_scale[..3 * 4], &scales[64 * 4..]);
        assert_eq!(
            u32::from_le_bytes(out_scale[..4].try_into().unwrap()),
            0xFE7F_0140
        );
        assert!(out_weight[3 * hidden..].iter().all(|byte| *byte == 0));
        assert!(out_scale[3 * 4..].iter().all(|byte| *byte == 127));
        load_fp8_engram_partition(&weight, &scale, 8, 7, &mut out_weight, &mut out_scale).unwrap();
        assert!(out_weight.iter().all(|byte| *byte == 0));
        assert!(out_scale.iter().all(|byte| *byte == 127));
        assert!(load_fp8_engram_partition(
            &weight,
            &scale,
            8,
            2,
            &mut out_weight[..1],
            &mut out_scale
        )
        .is_err());
        let mut invalid = weight.clone();
        invalid.data_start = u64::MAX;
        assert!(
            load_fp8_engram_partition(&invalid, &scale, 8, 2, &mut out_weight, &mut out_scale)
                .is_err()
        );
        assert!(EngramTable::new(usize::MAX, 8).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn the_rule_matches_the_reference_arithmetic() {
        let layer1 = EngramTable::new(LAYER1_ROWS, 8).unwrap();
        // engram_parameters.py:27-31 with enp=8: lcm(256,8)=256.
        assert_eq!(layer1.alignment(), 256);
        assert_eq!(layer1.padded_rows(), 384_006_400);
        assert_eq!(layer1.rows_per_rank(), 48_000_800);
        assert_eq!(layer1.padding_rows(), 232);
        assert_eq!(layer1.row_start(0).unwrap(), 0);
        assert_eq!(layer1.row_start(1).unwrap(), 48_000_800);
        assert_eq!(layer1.row_start(7).unwrap(), 336_005_600);
        // The forward map, at the boundaries of every range and inside them.
        assert_eq!(layer1.place(0).unwrap(), RowPlacement { owner: 0, local: 0 });
        assert_eq!(layer1.place(48_000_799).unwrap(), RowPlacement { owner: 0, local: 48_000_799 });
        assert_eq!(layer1.place(48_000_800).unwrap(), RowPlacement { owner: 1, local: 0 });
        assert_eq!(layer1.place(336_005_600).unwrap(), RowPlacement { owner: 7, local: 0 });
        assert_eq!(
            layer1.place(384_006_167).unwrap(),
            RowPlacement { owner: 7, local: 384_006_167 - 336_005_600 }
        );
        // The last row is real; the next padded index is not a master row at all.
        assert!(layer1.place(384_006_167).is_ok());
        let err = layer1.place(384_006_168).unwrap_err();
        assert!(err.contains("outside the 384006168-row table"), "{err}");
        assert!(err.contains("padding"), "{err}");
        // Layer 14: 384,016,682 -> 384,016,896 padded, 214 rows of padding.
        let layer14 = EngramTable::new(LAYER14_ROWS, 8).unwrap();
        assert_eq!(layer14.padded_rows(), 384_016_896);
        assert_eq!(layer14.rows_per_rank(), 48_002_112);
        assert_eq!(layer14.padding_rows(), 214);
        assert_eq!(layer14.row_start(7).unwrap(), 336_014_784);
    }

    #[test]
    fn padding_is_a_local_slot_and_never_a_master_row() {
        let table = EngramTable::new(LAYER1_ROWS, 8).unwrap();
        // Rank 7's tail is padding; ranks 0..7 have a full real range otherwise.
        let padding = table.padding_locals(7).unwrap();
        assert_eq!(padding, 48_000_568..48_000_800);
        assert_eq!(padding.len(), 232);
        assert_eq!(table.master_of(7, 48_000_567).unwrap(), LocalRow::Real(384_006_167));
        assert_eq!(table.master_of(7, 48_000_568).unwrap(), LocalRow::Padding);
        for rank in 0..7 {
            assert_eq!(table.padding_locals(rank).unwrap().len(), 0, "rank {rank}");
            assert_eq!(table.real_rows(rank).unwrap(), 48_000_800);
        }
        assert_eq!(table.real_rows(7).unwrap(), 48_000_568);
        // A table smaller than lcm(256, enp): 100 rows at enp=8 pad to 256 rows,
        // 32 per rank, so ranks 4..7 hold no real row at all. `place` still
        // refuses anything past row 99, and the padding is not a master row.
        let small = EngramTable::new(100, 8).unwrap();
        assert_eq!(small.padded_rows(), 256);
        assert_eq!(small.rows_per_rank(), 32);
        assert_eq!(small.padding_rows(), 156);
        for rank in 4..8 {
            assert_eq!(small.real_rows(rank).unwrap(), 0, "rank {rank}");
            assert_eq!(small.master_of(rank, 0).unwrap(), LocalRow::Padding);
        }
        assert_eq!(small.place(99).unwrap(), RowPlacement { owner: 3, local: 3 });
        assert!(small.place(100).is_err());
    }

    /// The eight ranks tile the master row space exactly, for the checkpoint's
    /// real tables: every row in exactly one rank, no overlap, no gap.
    ///
    /// Both 384M-row tables are walked row by row, split over the cores, so the
    /// statement is the exhaustive one and not only an interval argument. It
    /// costs about seven seconds in a debug build, which is why it is one test
    /// and not part of every routine; the interval chain `tile` checks is the
    /// same statement at O(enp), and the awkward sizes walk exhaustively in
    /// `awkward_sizes_tile_exactly`.
    #[test]
    fn eight_ranks_tile_the_real_checkpoint_tables_exactly() {
        for (table, expected_real, expected_padding, expected_start7) in [
            (tables()[0], 48_000_800, 232usize, 336_005_600usize),
            (tables()[1], 48_002_112, 214, 336_014_784),
        ] {
            let tiling = tile(&table, ROW_BYTES);
            assert!(tiling.pass(), "{:?}", tiling.problems);
            assert_eq!(tiling.shares.len(), 8);
            assert_eq!(tiling.shares[0].real_rows, expected_real);
            assert_eq!(tiling.shares[7].real_rows, expected_real - expected_padding);
            assert_eq!(tiling.shares[7].padding_rows, expected_padding);
            assert_eq!(tiling.shares[7].row_start, expected_start7);
            assert_eq!(tiling.mean_bytes(), tiling.master_bytes / 8);

            // Exhaustive: one worker per core walks whole ranks, calling the
            // forward map for every master row of the rank.
            let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            let handles: Vec<_> = (0..workers)
                .map(|worker| {
                    std::thread::spawn(move || {
                        for rank in (worker..8).step_by(workers) {
                            let real = table.real_locals(rank).unwrap();
                            let start = table.row_start(rank).unwrap();
                            for local in real {
                                let master = start + local;
                                let place = table.place(master).unwrap();
                                assert!(
                                    place.owner == rank && place.local == local,
                                    "rank {rank} local {local} master {master} got {place:?}"
                                );
                            }
                        }
                    })
                })
                .collect();
            for handle in handles {
                handle.join().expect("a rank's walk panicked");
            }
            // And the padding rows are exactly the tail of the last rank.
            let mut padding = 0usize;
            for rank in 0..8 {
                padding += table.padding_locals(rank).unwrap().len();
            }
            assert_eq!(padding, expected_padding);
        }
    }

    /// Sizes the checkpoint does not have: not a multiple of 8, not a multiple
    /// of 256, and smaller than lcm(256, enp).
    #[test]
    fn awkward_sizes_tile_exactly() {
        // 1000: not a multiple of 8 and not of 256. 1003: not a multiple of 8.
        // 100: smaller than lcm(256, 8). 257: one row past an alignment block.
        // 4096: clean, as a control that the awkward cases are not all "broken".
        for rows in [1000usize, 1003, 100, 257, 4096, 1, 255, 256, 383] {
            for enp in [8usize, 1, 3, 16] {
                let table = EngramTable::new(rows, enp).unwrap();
                let tiling = tile(&table, ROW_BYTES);
                assert!(tiling.pass(), "rows {rows} enp {enp}: {:?}", tiling.problems);
                // Every master row in exactly one rank, walked exhaustively here.
                let problems = exhaustive_problems(&table);
                assert!(problems.is_empty(), "rows {rows} enp {enp}: {problems:?}");
                assert_eq!(tiling.master_bytes, rows * ROW_BYTES);
                assert_eq!(
                    tiling.shares.iter().map(|share| share.real_rows).sum::<usize>(),
                    rows
                );
                assert_eq!(
                    tiling.shares.iter().map(|share| share.padding_rows).sum::<usize>(),
                    tiling.padded_rows - rows
                );
                assert_eq!(tiling.padded_rows, table.padded_rows());
                assert_eq!(tiling.padded_rows % enp, 0);
                assert!(tiling.uniform_slots(), "rows {rows} enp {enp}");
            }
        }
        // The specific awkward cases, named:
        let not_eight = EngramTable::new(1000, 8).unwrap();
        assert_eq!(not_eight.padded_rows(), 1024, "1000 rounds up to 4 x 256");
        assert_eq!(not_eight.rows_per_rank(), 128);
        assert_eq!(not_eight.real_rows(7).unwrap(), 1000 - 7 * 128);
        let not_256 = EngramTable::new(1003, 1).unwrap();
        assert_eq!(not_256.padded_rows(), 1024);
        let small = EngramTable::new(100, 8).unwrap();
        assert_eq!(small.real_rows(3).unwrap(), 4, "rows 96..99 on rank 3");
        assert_eq!(small.real_rows(4).unwrap(), 0);
        let past_block = EngramTable::new(257, 8).unwrap();
        assert_eq!(past_block.padded_rows(), 512);
        assert_eq!(past_block.real_rows(4).unwrap(), 1, "row 256 is the only one on rank 4");
        assert_eq!(past_block.real_rows(5).unwrap(), 0);
    }

    /// The byte figures, and the 14,718 B gap that a division hides.
    #[test]
    fn the_per_rank_bytes_are_row_exact_and_the_14718_byte_gap_is_padding() {
        let layer1 = tile(&tables()[0], ROW_BYTES);
        let layer14 = tile(&tables()[1], ROW_BYTES);
        assert!(layer1.pass(), "{:?}", layer1.problems);
        assert!(layer14.pass(), "{:?}", layer14.problems);

        // Every rank's slot is the same size, so the residency is a constant.
        let slot = layer1.shares[0].slot_bytes + layer14.shares[0].slot_bytes;
        assert_eq!(layer1.shares[0].slot_bytes, 12_672_211_200);
        assert_eq!(layer14.shares[0].slot_bytes, 12_672_557_568);
        assert_eq!(slot, 25_344_768_768);
        assert_eq!(layer1.shares[7].slot_bytes, 12_672_211_200, "rank 7 allocates the same slots");
        assert!(layer1.uniform_slots() && layer14.uniform_slots());

        // The checkpoint's payload: 8 ranks of slots, minus the padding.
        let master = layer1.master_bytes + layer14.master_bytes;
        let padded = layer1.padded_bytes + layer14.padded_bytes;
        assert_eq!(master, 202_758_032_400, "(384006168 + 384016682) * 264");
        assert_eq!(padded - master, layer1.padding_bytes + layer14.padding_bytes);
        assert_eq!(padded - master, 446 * ROW_BYTES);
        assert_eq!(padded - master, 117_744);
        assert_eq!(8 * slot, padded, "the eight ranks' shares plus padding are the table");
        assert_eq!(padded - 8 * slot, 0);

        // The division figure: total / 8. It is 14,718 B below the slot figure
        // because the padding is not in the dividend, and it is not a whole
        // number of rows (25,344,754,050 / 264 = 96,002,856.25).
        let mean = master / 8;
        assert_eq!(mean, 25_344_754_050);
        assert_eq!(slot - mean, 14_718);
        assert_eq!((slot - mean) * 8, 117_744);
        assert_eq!(mean % ROW_BYTES, 66, "the mean is not a row boundary");
        // What each rank actually reads from the checkpoint: ranks 0..6 read
        // their full range, rank 7 reads two fewer ranges' worth of rows.
        let mut loaded = 0usize;
        for rank in 0..8 {
            loaded += layer1.shares[rank].real_bytes + layer14.shares[rank].real_bytes;
        }
        assert_eq!(loaded, master, "the ranks' loaded bytes are exactly the table");
        assert_eq!(
            layer1.shares[7].real_bytes + layer14.shares[7].real_bytes,
            slot - 117_744,
            "rank 7 reads the padding rows' bytes from nothing"
        );

        // The residency object says the same thing from the plan's shapes.
        let residency = EngramResidency::new(
            vec![spec(1, LAYER1_ROWS), spec(14, LAYER14_ROWS)],
            8,
            7,
        )
        .unwrap();
        assert_eq!(residency.master_bytes(), 202_758_032_400);
        assert_eq!(residency.slot_bytes(), slot);
        assert_eq!(residency.real_bytes(), slot - 117_744);
        assert_eq!(residency.padding_bytes(), 117_744);
        assert_eq!(residency.padding_rows(), 446);
        assert_eq!(residency.slot_rows(), 96_002_912);
        assert_eq!(residency.real_rows(), 96_002_466);
    }

    /// The red proof: at enp=8 a local table indexed by the master row is not
    /// the master row.
    ///
    /// The eight images are what the reference materialises: rank r's parameter
    /// holds master rows `[row_start, row_start + per_part)`, padding zeroed
    /// (`weights.py:357-382`). The new path resolves the owner and reads *its*
    /// local row; the old path - "gather by global row index" - indexes the
    /// requesting rank's own image with the master index, which is the only way
    /// a rank that does not hold the whole table can implement it.
    ///
    /// The table is 1000 rows at enp=8, so the split is 128 rows per rank and
    /// every rank holds real rows (unlike a table smaller than lcm(256, 8),
    /// where only the low ranks would).
    #[test]
    fn at_ep8_a_global_row_index_hands_rank_1_a_row_it_does_not_own() {
        let table = EngramTable::new(1000, 8).unwrap();
        let row_bytes = 4usize;
        assert_eq!((table.rows_per_rank(), table.padded_rows()), (128, 1024));
        // The master table: row m is [m, m, m, m].
        let master: Vec<u8> = (0..table.master_rows())
            .flat_map(|m| std::iter::repeat_n(m as u8, row_bytes))
            .collect();
        let read_master = |m: usize| &master[m * row_bytes..(m + 1) * row_bytes];
        // The reference's eight images, padding rows zeroed.
        let mut images: Vec<Vec<u8>> = Vec::new();
        for rank in 0..8 {
            let mut image = vec![0u8; table.rows_per_rank() * row_bytes];
            let real = table.real_locals(rank).unwrap();
            for local in real {
                let start = table.row_start(rank).unwrap() + local;
                image[local * row_bytes..(local + 1) * row_bytes]
                    .copy_from_slice(read_master(start));
            }
            images.push(image);
        }
        let read_local = |rank: usize, local: usize| {
            &images[rank][local * row_bytes..(local + 1) * row_bytes]
        };

        // Two different ranks reading the same master row: identical bytes only
        // through the remap, which sends both to the owner's local row.
        for master_row in [0usize, 127, 128, 500, 998, 999] {
            let place = table.place(master_row).unwrap();
            let from_owner = read_local(place.owner, place.local);
            assert_eq!(from_owner, read_master(master_row), "master {master_row}");
            for rank in 0..8 {
                assert_eq!(
                    read_local(place.owner, table.place(master_row).unwrap().local),
                    read_master(master_row),
                    "rank {rank} asking for master {master_row}"
                );
            }
        }

        // The old rule, in the two forms a rank that holds only its own table can
        // write it. Form one: its own image indexed by the master row.
        let old_in_image = |rank: usize, master_row: usize| read_local(rank, master_row);
        // Rank 1 asks for master 0, which rank 0 owns; its image row 0 is master
        // row 128, so it gets a row it *does* own but not the one it asked for.
        assert_eq!(table.place(0).unwrap().owner, 0, "row 0 belongs to rank 0");
        assert_eq!(old_in_image(1, 0), read_master(128));
        assert_ne!(old_in_image(1, 0), read_master(0));
        // Form two, over a file with the rank's base applied: the same formula
        // reads `row_start(rank) + master`, which for a master row past the
        // rank's own range lands on another rank's row. Rank 1 asking for master
        // 500 (rank 3's) reads row 628, which rank 4 owns.
        let old_base = |rank: usize, master_row: usize| {
            table.row_start(rank).unwrap() + master_row
        };
        assert_eq!(table.place(500).unwrap().owner, 3);
        assert_eq!(old_base(1, 500), 628);
        assert_eq!(table.place(628).unwrap().owner, 4);
        assert_ne!(old_base(1, 500), 500);
        // Rank 0 is the identity only because its row_start is 0; a test that
        // used rank 0 alone would never see the defect.
        assert_eq!(old_in_image(0, 33), read_master(33));
        assert_eq!(table.owner_of(33).unwrap(), 0);
    }

    #[test]
    fn the_table_specs_come_from_the_plan_names_and_shapes() {
        use crate::plan::Item;
        use crate::safetensors::DType;
        use std::path::PathBuf;

        fn item(name: &str, dtype: DType, shape: Vec<usize>, bytes: usize) -> Item {
            Item {
                hf_name: name.to_string(),
                internal: name.to_string(),
                shard: PathBuf::from("model.safetensors"),
                dtype,
                shape,
                begin: 0,
                end: bytes,
                data_start: 0,
            }
        }
        let items = vec![
            item("layers.1.engram.embed.weight", DType::F8E4M3, vec![384_006_168, 256], 0),
            item("layers.1.engram.embed.scale", DType::F8E8M0, vec![384_006_168, 8], 0),
            item("layers.1.engram.wkv.weight", DType::F8E4M3, vec![5120, 7680], 0),
            item("layers.14.engram.embed.weight", DType::F8E4M3, vec![384_016_682, 256], 0),
            item("layers.14.engram.embed.scale", DType::F8E8M0, vec![384_016_682, 8], 0),
            item("embed.weight", DType::Bf16, vec![129_280, 5120], 0),
        ];
        let specs = EngramTableSpec::from_items(items.iter()).unwrap();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].layer, 1);
        assert_eq!(specs[0].master_rows, 384_006_168);
        assert_eq!(specs[0].weight_row_bytes, 256);
        assert_eq!(specs[0].scale_row_bytes, 8);
        assert_eq!(specs[0].row_bytes(), 264);
        assert_eq!(specs[1].layer, 14);
        assert_eq!(specs[1].master_rows, 384_016_682);
        // A pair that disagrees on the row count is refused, not averaged.
        let broken = vec![
            item("layers.1.engram.embed.weight", DType::F8E4M3, vec![100, 256], 0),
            item("layers.1.engram.embed.scale", DType::F8E8M0, vec![101, 8], 0),
        ];
        let err = EngramTableSpec::from_items(broken.iter()).unwrap_err();
        assert!(err.contains("100") && err.contains("101"), "{err}");
    }

}
