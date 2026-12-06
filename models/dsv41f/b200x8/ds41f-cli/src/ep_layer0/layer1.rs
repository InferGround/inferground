//! The layer-1 (Engram) exercise: text layer 1 -- an Engram layer -- through the EP path at EP8, on
//! the file-mapped host transport.
//!
//! Why layer 1, and why this is not layer 0 twice
//! ----------------------------------------------
//! `text_config.engram_layer_ids` is `[1, 14]`: layers 1 and 14 mount the Engram
//! hook. The hook's table is the one large structure that is **not replicated**:
//! 202,758,032,400 bytes over the two tables, split over the *Engram* parallel
//! axis (`engram_parallel_size`, 8 for a DP8+EP8 run) by contiguous row range,
//! each table padded up to `lcm(256, enp)` rows
//! (`engram_parameters.py:26-31`, `weights.py:357-382`). Every other weight this
//! exercise reads is either replicated or already sharded per rank by
//! [`ds41f_weights::ep_shard`]; the Engram rows are the one place where a rank
//! must read a row out of *another rank's* slice, and the row it names is
//! resolved by [`ds41f_weights::engram_shard`], not by arithmetic restated here.
//!
//! The three failures this module is built to make visible
//! ------------------------------------------------------
//! 1. **A rank indexing its own slice by the master row.** At EP8 rank `r`'s
//!    table holds rows `[r * per_part, (r+1) * per_part)`; the master row is not
//!    an index into it. Both forms of the mistake return *data*: the own slice
//!    indexed by the master row returns a row the rank owns but did not ask for
//!    (in range only for the low rows), and the shared checkpoint addressed as
//!    `row_start(requester) + master` returns another rank's row. The second is
//!    the silent one, and it is the one the red proof switches to.
//! 2. **A 264-byte interleaved stride.** An Engram row is 256 bytes of the
//!    weight tensor plus 8 bytes of the scale tensor. They are two tensors at
//!    different file offsets; a reader that walks one 264-byte stride reads the
//!    scale of one row as weight bytes of the next. [`EngramState::gather`]
//!    seeks each tensor's own row, and a test re-reads both addresses from the
//!    file and compares.
//! 3. **Padding treated as data.** The last rank's slot ends in alignment rows
//!    that are allocated, zeroed and given unit scales, so a reader that reaches
//!    one returns a plausible row of zeros. [`EngramTable::place`] refuses
//!    anything past the last master row, and the fault in test 4 is exactly the
//!    one that would reach them.
//!
//! The numbers, and which of them are the real checkpoint's
//! ---------------------------------------------------------
//! The fixture cannot hold a 202 GB table, so its row *counts* are reduced
//! (7,960 and 7,978 rows instead of 384,006,168 and 384,016,682). The row
//! *layout* is the real one -- 256 weight bytes and 8 scale bytes at two
//! offsets, 32 values per scale -- and the padding counts at EP8 are the real
//! ones (232 rows of layer 1 and 214 of layer 14, all on rank 7), so the
//! padding/real split is exercised at the same shape. The real checkpoint's byte
//! figures (25,344,768,768 B per rank's slot, 446 padding rows) are asserted
//! through the same `EngramResidency` the forward uses, at the pinned row counts
//! and without materialising them; the test says so rather than implying the
//! fixture is the real table.
//!
//! What runs, and what each comparison compares
//! -------------------------------------------
//! The layer is attention (data parallel, per source block), the Engram hook
//! (per source block: hash -> gather -> fused KV projection -> gate), the gate,
//! dispatch, the per-rank grouped expert stage, combine and the tail. Both paths
//! share every function; the only difference is the Engram **residency**: the
//! single-rank path is `enp = 1`, rank 0 (the whole padded table, every row
//! local, so the resolved address is the master row itself), and the EP path is
//! `enp = 8` with rank `r` holding `per_part` rows and fetching a peer row from
//! its owner's slice.
//!
//! * `ep_layer1_matches_the_single_rank_path` -- EP path vs single-rank path,
//!   whole layer output, the host reference's tolerance (the layer-1 instance of the
//!   stage-3.1 pair 1).
//! * `the_engram_hook_is_bitwise_equal_across_the_two_paths` -- the EP path's
//!   gathered rows and post-hook residual vs the single-rank path's: **bitwise**,
//!   because the hook does not re-associate anything. This is the layer-1
//!   analogue of the layer-0 exercise's attention/topk bitwise checks.
//! * `the_eight_ranks_engram_rows_partition_the_real_rows_and_the_padding_is_counted`
//!   -- the eight ranks' residency, through the forward's own `EngramResidency`,
//!   against each other: disjoint, union exactly the master rows, padding
//!   excluded and counted (232 + 214 at EP8), and the real checkpoint's slot and
//!   mean byte figures.
//! * `rank_sevens_padding_rows_are_never_read_by_the_forward` -- every read the
//!   forward performed, against the map: its owner's real range, never a
//!   padding slot, and the padding row that *would* have been read (the image's
//!   zeroed tail) is refused as a request.
//! * `the_row_is_two_tensors_at_two_offsets_not_a_264_byte_stride` -- the
//!   forward's read bytes vs an independent read of the checkpoint at the
//!   weight and scale tensors' own offsets, and the interleaved address as the
//!   negative control.
//! * `switching_the_gather_to_the_global_row_breaks_the_equality_and_restoring_heals_it`
//!   -- the red proof: the same run with [`GatherRule::OwnSliceAtGlobalRow`],
//!   which is the pre-remap expression, fails the equality by an O(value)
//!   amount; the delivered rule passes it. The magnitude is printed.
//! * `the_single_rank_layer_one_path_is_deterministic` -- the layer-1 single-rank
//!   path's pinned digest and a second run. Layer 0's own pinned digest test is
//!   untouched and still runs; that is what "the single-rank path is byte
//!   identical to today" means here, because layer 1 has no "today" (it never
//!   ran before).
//!
//! The gate is the delivered host oracle
//! -------------------------------------
//! `d41f_engram_gate_ref` (the body `csrc/engram_ops.cpp` compiles from the
//! wheel's reference expression) is called through
//! `crate::model40::engram_gate_oracle`, rather than re-deriving
//! `sigmoid(sqrt((x.wh * k.we) * rstd_x * rstd_k * hidden^-0.5))` here: a second
//! transcription of an operator that already has a reference is how two
//! implementations of one thing appear. The operands are host memory, which is
//! why the oracle is the legal body (the dispatching entry's device body must
//! never read host pointers).

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use ds41f_weights::engram_shard::{
    EngramResidency, EngramTable, EngramTableSpec, LocalRow,
};
use ds41f_weights::ep_shard::RankShard;
use ds41f_weights::plan::{Item, Plan};

use crate::engram_tables as et;
use crate::ref_layer0::{f32_to_fp8_e4m3, fp8_e4m3_to_f32, ue8m0_to_f32};
use crate::tapio::{bf16_round, bf16_to_f32, f32_to_bf16};

use super::*;

// ---------------------------------------------------------------------------
// geometry of the exercise
// ---------------------------------------------------------------------------

/// Trunk heads the Engram gate runs over.
///
/// The checkpoint's `hc_mult` is 4. The layer-0 exercise's reduced model has a single
/// `[tokens, hidden]` residual and no mHC trunk, so the hook runs at `hc = 1`:
/// the gate's per-head structure (its own `x`/`k` pair, its own rstd, one
/// shared `v`) is kept, and the residual the hook folds into is the same one the
/// rest of the layer uses. The oracle accepts `hc` in `1..=8`
/// (`csrc/engram_ops.cpp:150-153`), so this is a supported shape, not a bypass.
pub const ENGRAM_HC: usize = 1;

/// Weight bytes of one Engram row (`engram_head_dim` = 256, F8_E4M3).
pub const ENGRAM_ROW_WEIGHT_BYTES: usize = et::ROW_DIM;

/// Values per UE8M0 scale (`ENGRAM_SCALE_BLOCK` in the reference's layout).
pub const ENGRAM_SCALE_BLOCK: usize = 32;

/// Scale bytes of one Engram row: 256 values with one UE8M0 scale per 32.
pub const ENGRAM_ROW_SCALE_BYTES: usize = et::ROW_DIM / ENGRAM_SCALE_BLOCK;

/// Bytes of one row across both tensors: 256 + 8, *not* one 264-byte stride.
pub const ENGRAM_ROW_BYTES: usize = ENGRAM_ROW_WEIGHT_BYTES + ENGRAM_ROW_SCALE_BYTES;

/// The fixture's table row counts, in [`et::LAYERS`] order.
///
/// Reduced from the checkpoint's 384,006,168 / 384,016,682 because the real
/// tables are 202 GB. Chosen so that at EP8 each table pads to 8,192 rows and
/// the alignment rows land where the checkpoint's do: 232 rows of layer 1 and
/// 214 of layer 14, all in rank 7's tail.
pub const FIXTURE_TABLE_ROWS: [usize; 2] = [7_960, 7_978];

/// Zero bytes appended past the header's last tensor.
///
/// Not a tensor: the red proof's wrong address can run past the weight tensor,
/// and this makes it read zeros instead of whatever tensor happened to follow.
/// One row of over-read per rank of a 1,024-row slot is 7 * 1,024 * 264 bytes.
pub const TRAILING_ZERO_BYTES: usize = 2 << 20;

/// `clamp_value` the reference passes to the gate (`engram_parameters.py:71`).
pub const ENGRAM_CLAMP: f32 = 1e-6;

/// True for the layers `engram_layer_ids` names.
pub fn is_engram_layer(layer: usize) -> bool {
    et::LAYERS.contains(&layer)
}

// ---------------------------------------------------------------------------
// the fixture: layer 1's dense weights, the hook's tensors, the tables
// ---------------------------------------------------------------------------

/// The hook's replicated tensors: the fused KV projection and the two
/// per-dimension gates (`ReplicatedLinear`s in the reference, so every rank
/// holds them and they are not part of the Engram sharding).
#[derive(Clone, Debug)]
pub struct EngramW {
    /// `[hidden * (hc + 1), entries_per_token * head_dim]`, row-major f32.
    pub wkv: Vec<f32>,
    /// `[hc, hidden]`, the hidden-side gate.
    pub wh: Vec<f32>,
    /// `[hc, hidden]`, the embed-side gate.
    pub we: Vec<f32>,
}

/// One Engram table's payload as the fixture generates it, in master-row order.
pub struct EngramTableBytes {
    pub layer: usize,
    pub master_rows: usize,
    pub weight: Vec<u8>,
    pub scale: Vec<u8>,
}

/// Text layer 1: its dense tensors, the hook's tensors, both Engram tables.
pub struct Layer1 {
    pub weights: Weights,
    pub hook: EngramW,
    pub tables: Vec<EngramTableBytes>,
}

impl Layer1 {
    /// Deterministic, from streams that start after layer 0's inputs were drawn,
    /// so adding layer 1 changed no layer-0 byte.
    ///
    /// `tail_norm` is the checkpoint's single `norm.weight`, which sits outside
    /// the layers and is therefore the same tensor for every layer. Copying it
    /// in is not cosmetic: layer 0's and layer 1's dense weights are generated
    /// separately, and a layer-1 `Weights` carrying its own tail norm would make
    /// the single-rank path normalise by one vector while the EP path, reading
    /// `norm.weight` from the checkpoint, normalised by another. That difference
    /// is O(the norm vectors' difference), not O(epsilon).
    pub fn generate(shape: &Shape, tail_norm: &[f32]) -> Layer1 {
        let hidden = shape.hidden;
        let mut rng = Lcg::new(shape.seed ^ 0x1a4e_0001);
        let mut weights = Weights::generate(shape, &mut rng);
        weights.out_norm = tail_norm.to_vec();
        let fetched = et::ENTRIES_PER_TOKEN * et::ROW_DIM;
        let kv_rows = hidden * (ENGRAM_HC + 1);
        let gates = |rng: &mut Lcg| -> Vec<f32> {
            rng.vector(ENGRAM_HC * hidden, 0.15)
                .iter()
                .map(|v| bf16_round(1.0 + *v))
                .collect()
        };
        let hook = EngramW {
            // The projection's input is 6,144 wide, so a 1/sqrt(fan_in) scale
            // keeps a token's `kv` O(1) instead of O(78).
            wkv: rng.vector(kv_rows * fetched, 0.9 / (fetched as f32).sqrt()),
            wh: gates(&mut rng),
            we: gates(&mut rng),
        };
        let mut tables = Vec::with_capacity(et::LAYERS.len());
        for (at, layer) in et::LAYERS.iter().enumerate() {
            let master_rows = FIXTURE_TABLE_ROWS[at];
            let mut trng = Lcg::new(shape.seed ^ (0x7ab1_0000 + at as u32));
            let mut weight = Vec::with_capacity(master_rows * ENGRAM_ROW_WEIGHT_BYTES);
            for _ in 0..master_rows * et::ROW_DIM {
                // `f32_to_fp8_e4m3` saturates finite inputs to 0x7e, so the
                // fixture carries no NaN code (0x7f/0xff) for a test to trip on
                // by accident.
                weight.push(f32_to_fp8_e4m3(trng.scaled(1.5)));
            }
            let mut scale = Vec::with_capacity(master_rows * ENGRAM_ROW_SCALE_BYTES);
            for _ in 0..master_rows * ENGRAM_ROW_SCALE_BYTES {
                // 2^-3 .. 2^2, so the scale tensor is load-bearing: a reader that
                // used a constant 1.0 would still produce numbers.
                scale.push(124 + (trng.unit() * 6.0) as u8);
            }
            tables.push(EngramTableBytes { layer: *layer, master_rows, weight, scale });
        }
        Layer1 { weights, hook, tables }
    }

    pub fn table(&self, layer: usize) -> Result<&EngramTableBytes, String> {
        self.tables
            .iter()
            .find(|table| table.layer == layer)
            .ok_or_else(|| format!("fixture: layer {layer} has no Engram table"))
    }
}

/// The raw prompt token ids the Engram hook maps and hashes. In the real model
/// these come from the tokenizer; here they are deterministic values below the
/// compressed vocabulary, so the committed raw -> compressed table maps them
/// without leaving its range and the hash produces real slot indices.
pub fn generate_ids(shape: &Shape) -> Vec<usize> {
    let mut rng = Lcg::new(shape.seed ^ 0x1d5);
    (0..shape.tokens())
        .map(|_| (rng.unit() * et::TOKEN_VOCAB as f32) as usize)
        .collect()
}

// ---------------------------------------------------------------------------
// one rank's Engram residency
// ---------------------------------------------------------------------------

/// One rank's slice of one Engram table: exactly the rows it holds, loaded from
/// the checkpoint's `[row_start, row_start + per_part)` range.
///
/// The padding rows are materialised too, because the reference's loader does:
/// it copies `valid_rows` rows from `row_start` and then zeroes the weight rows
/// and sets the scales of `valid_rows..per_part` to 1
/// (`weights.py:367-382`). Keeping them in the image is what lets a test show
/// that the row the map refuses *would* have been a plausible row of zeros.
#[derive(Clone, Debug)]
pub struct EngramSlice {
    pub rank: usize,
    pub enp: usize,
    pub row_start: usize,
    pub real_rows: usize,
    pub rows_per_rank: usize,
    /// `rows_per_rank * 256` bytes, master rows `[row_start, ...)`.
    pub weight: Vec<u8>,
    /// `rows_per_rank * 8` bytes; padding rows carry the unit scale `127`.
    pub scale: Vec<u8>,
}

impl EngramSlice {
    fn load(
        weight: &Item,
        scale: &Item,
        table: &EngramTable,
        rank: usize,
    ) -> Result<Self, String> {
        let row_start = table.row_start(rank)?;
        let real_rows = table.real_rows(rank)?;
        let rows_per_rank = table.rows_per_rank();
        let mut slice = EngramSlice {
            rank,
            enp: table.enp(),
            row_start,
            real_rows,
            rows_per_rank,
            weight: vec![0u8; rows_per_rank * ENGRAM_ROW_WEIGHT_BYTES],
            scale: vec![UE8M0_ONE; rows_per_rank * ENGRAM_ROW_SCALE_BYTES],
        };
        read_range(
            weight,
            row_start,
            real_rows,
            ENGRAM_ROW_WEIGHT_BYTES,
            &mut slice.weight[..real_rows * ENGRAM_ROW_WEIGHT_BYTES],
        )?;
        read_range(
            scale,
            row_start,
            real_rows,
            ENGRAM_ROW_SCALE_BYTES,
            &mut slice.scale[..real_rows * ENGRAM_ROW_SCALE_BYTES],
        )?;
        Ok(slice)
    }

    pub fn weight_row(&self, local: usize) -> &[u8] {
        &self.weight[local * ENGRAM_ROW_WEIGHT_BYTES..(local + 1) * ENGRAM_ROW_WEIGHT_BYTES]
    }

    pub fn scale_row(&self, local: usize) -> &[u8] {
        &self.scale[local * ENGRAM_ROW_SCALE_BYTES..(local + 1) * ENGRAM_ROW_SCALE_BYTES]
    }

    /// The local rows this slice holds that are alignment padding.
    pub fn padding_locals(&self) -> std::ops::Range<usize> {
        self.real_rows..self.rows_per_rank
    }
}

/// Reads `rows` rows of `row_bytes` starting at `first_row` of one tensor.
///
/// The range is checked against the tensor's declared payload here: this is a
/// loader, and a row outside the tensor would be another tensor's bytes. The
/// *forward's* peer read deliberately has no such guard -- see
/// [`read_checkpoint_row`].
fn read_range(
    item: &Item,
    first_row: usize,
    rows: usize,
    row_bytes: usize,
    out: &mut [u8],
) -> Result<(), String> {
    let (start, end) = item.absolute_range();
    let at = start + (first_row * row_bytes) as u64;
    let len = (rows * row_bytes) as u64;
    if at + len > end {
        return Err(format!(
            "{}: rows {}..{} are outside the tensor's payload",
            item.hf_name,
            first_row,
            first_row + rows
        ));
    }
    let mut file =
        File::open(&item.shard).map_err(|e| format!("open {}: {e}", item.shard.display()))?;
    file.seek(SeekFrom::Start(at))
        .map_err(|e| format!("seek {}: {e}", item.shard.display()))?;
    file.read_exact(out).map_err(|e| format!("read {}: {e}", item.hf_name))
}

/// One row of one tensor at an absolute master row, no bounds check.
///
/// The absent guard is deliberate. The contract's guarantee that a row is a data
/// row is [`EngramTable::place`], applied before any address is formed; a second
/// check here would turn the red proof's wrong-row read into an I/O error and
/// hide the defect class this exercise exists to expose (the wrong row is inside
/// the file, and returns data).
fn read_checkpoint_row(
    file: &mut File,
    item: &Item,
    at_row: usize,
    row_bytes: usize,
) -> Result<Vec<u8>, String> {
    let (start, _) = item.absolute_range();
    let at = start + (at_row * row_bytes) as u64;
    file.seek(SeekFrom::Start(at))
        .map_err(|e| format!("seek {}: {e}", item.shard.display()))?;
    let mut buf = vec![0u8; row_bytes];
    file.read_exact(&mut buf)
        .map_err(|e| format!("read {} row {at_row}: {e}", item.hf_name))?;
    Ok(buf)
}

/// Where one gathered row came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowSource {
    /// The rank's own slice image, at `local`.
    OwnSlice,
    /// The owner's row, read from the shared checkpoint at `row_start(owner) +
    /// local`. This is the host stand-in for the device's `engram_fetch`: the
    /// bytes are the owner's slice, read from the file the owner loaded it
    /// from.
    PeerCheckpoint,
}

/// How the gather resolves a master row. A value, not an edit: the delivered
/// rule is [`GatherRule::Remapped`], and the red proof runs the other one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatherRule {
    /// `place(master) -> (owner, local)`, addressed at the owner's
    /// `row_start + local`; the requesting rank's own rows come from its slice.
    Remapped,
    /// The pre-remap expression: the requesting rank's base plus the global row,
    /// `row_start(requester) + master`. At `enp = 1` this is the master row
    /// itself, which is why it is correct for the single-rank path and wrong at
    /// EP8 -- for every rank except rank 0, whose `row_start` is 0.
    OwnSliceAtGlobalRow,
}

/// Everything one gather read, so a test can check the address instead of only
/// the value.
#[derive(Clone, Debug)]
pub struct EngramRead {
    pub token: usize,
    pub entry: usize,
    pub master: usize,
    pub owner: usize,
    pub local: usize,
    pub at_row: usize,
    pub source: RowSource,
    pub weight: Vec<u8>,
    pub scale: Vec<u8>,
}

#[derive(Debug)]
struct GatheredRow {
    owner: usize,
    local: usize,
    at_row: usize,
    source: RowSource,
    weight: Vec<u8>,
    scale: Vec<u8>,
}

/// One rank's Engram state: its table geometry, its own slice, and the
/// checkpoint handle a peer row is fetched through.
pub struct EngramState {
    pub layer: usize,
    /// Every Engram table of the checkpoint at this width, for this rank. The
    /// forward reads one of them; the residency covers all of them, because the
    /// per-rank footprint is the sum of its slots.
    pub residency: EngramResidency,
    pub table: EngramTable,
    pub slice: EngramSlice,
    weight: Item,
    scale: Item,
    file: File,
}

impl EngramState {
    fn new(items: &[&Item], enp: usize, rank: usize, layer: usize) -> Result<Self, String> {
        let specs = EngramTableSpec::from_items(items.iter().copied())?;
        let residency = EngramResidency::new(specs, enp, rank)?;
        let table = residency
            .tables
            .iter()
            .find(|table| table.spec.layer == layer)
            .ok_or_else(|| format!("layer {layer}: the plan has no Engram table for it"))?
            .table;
        let weight = find_item(items, &format!("layers.{layer}.engram.embed.weight"))?;
        let scale = find_item(items, &format!("layers.{layer}.engram.embed.scale"))?;
        if weight.shard != scale.shard {
            return Err(format!(
                "layer {layer}: the Engram weight and scale are in different shards ({} vs {}); \
                 one row would need two files",
                weight.shard.display(),
                scale.shard.display()
            ));
        }
        let slice = EngramSlice::load(&weight, &scale, &table, rank)?;
        let file = File::open(&weight.shard)
            .map_err(|e| format!("open {}: {e}", weight.shard.display()))?;
        Ok(Self {
            layer,
            residency,
            table,
            slice,
            weight: weight.clone(),
            scale: scale.clone(),
            file,
        })
    }

    /// The single-rank path's state: `enp = 1`, rank 0, i.e. the whole padded
    /// table on one rank and every row local.
    pub fn from_plan(
        plan: &Plan,
        enp: usize,
        rank: usize,
        layer: usize,
    ) -> Result<Self, String> {
        let items: Vec<&Item> = plan.items.iter().collect();
        Self::new(&items, enp, rank, layer)
    }

    /// One EP rank's state, built from that rank's shard plan: the residency
    /// comes from the same entries the rank loads, so the rows it holds cannot
    /// be one number here and another in the plan.
    pub fn from_shard(shard: &RankShard, enp: usize, layer: usize) -> Result<Self, String> {
        let items: Vec<&Item> = shard.entries().iter().map(|entry| &entry.item).collect();
        Self::new(&items, enp, shard.rank(), layer)
    }

    /// Resolves `master` and reads the row.
    ///
    /// The master-row check runs for **both** rules: a request outside
    /// `[0, master_rows)` is alignment padding, and it is an error naming the
    /// padding range, not a row of zeros. What the rules differ in is the
    /// *address* the (valid) master row is read at.
    fn gather(
        &mut self,
        master: usize,
        rank: usize,
        rule: GatherRule,
    ) -> Result<GatheredRow, String> {
        let place = self.table.place(master)?;
        let (owner, local, at_row) = match rule {
            GatherRule::Remapped => {
                let row_start = self.table.row_start(place.owner)?;
                (place.owner, place.local, row_start + place.local)
            }
            GatherRule::OwnSliceAtGlobalRow => {
                let row_start = self.table.row_start(rank)?;
                (rank, master, row_start + master)
            }
        };
        // The own-slice shortcut is only valid under the remap: `local` is the
        // owner's coordinate. Under the pre-remap rule `local` is the global row,
        // and indexing the own slice with it is the other form of the same
        // defect (in range for the low rows only); the fault reads the
        // checkpoint so that the address it forms is the one this exercise
        // names, `row_start(requester) + master`.
        let (weight, scale, source) = if rule == GatherRule::Remapped && owner == rank {
            (
                self.slice.weight_row(local).to_vec(),
                self.slice.scale_row(local).to_vec(),
                RowSource::OwnSlice,
            )
        } else {
            let weight =
                read_checkpoint_row(&mut self.file, &self.weight, at_row, ENGRAM_ROW_WEIGHT_BYTES)?;
            let scale =
                read_checkpoint_row(&mut self.file, &self.scale, at_row, ENGRAM_ROW_SCALE_BYTES)?;
            (weight, scale, RowSource::PeerCheckpoint)
        };
        Ok(GatheredRow { owner, local, at_row, source, weight, scale })
    }
}

fn find_item<'a>(items: &[&'a Item], name: &str) -> Result<&'a Item, String> {
    items
        .iter()
        .find(|item| item.hf_name == name)
        .copied()
        .ok_or_else(|| format!("{name} is not in the plan"))
}

/// The rank's Engram slice plus the hook's replicated tensors, as one rank
/// loads them.
pub struct RankEngram {
    pub hook: EngramW,
    pub state: EngramState,
}

// ---------------------------------------------------------------------------
// the hook
// ---------------------------------------------------------------------------

/// One table's residency as the forward saw it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramTableFacts {
    pub layer: usize,
    pub master_rows: usize,
    pub padded_rows: usize,
    pub rows_per_rank: usize,
    pub row_start: usize,
    pub real_rows: usize,
    pub padding_rows: usize,
}

/// What one rank's Engram hook did.
///
/// This is the run's record, not a control path: the forward fills it in and the
/// layer-1 exercise's checks read it back, so in a build without tests the
/// fields are written and never read. The invariants they record are enforced
/// where they are produced (see [`EngramFacts::of`]), not only by the tests.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct EngramFacts {
    pub rank: usize,
    pub enp: usize,
    pub slot_rows: usize,
    pub real_rows: usize,
    pub padding_rows: usize,
    pub slot_bytes: usize,
    pub real_bytes: usize,
    pub tables: Vec<EngramTableFacts>,
    /// The geometry of the table this layer reads: the same value the gather
    /// resolved the rows through.
    pub table: EngramTable,
    pub reads: Vec<EngramRead>,
    pub local_reads: usize,
    pub peer_reads: usize,
    /// Distinct master rows among the reads.
    pub distinct_masters: usize,
}

impl EngramFacts {
    fn of(state: &EngramState, reads: Vec<EngramRead>) -> Result<Self, String> {
        let residency = &state.residency;
        let mut tables = Vec::with_capacity(residency.tables.len());
        for table in &residency.tables {
            tables.push(EngramTableFacts {
                layer: table.spec.layer,
                master_rows: table.spec.master_rows,
                padded_rows: table.table.padded_rows(),
                rows_per_rank: table.table.rows_per_rank(),
                row_start: table.table.row_start(table.rank)?,
                real_rows: table.real_rows(),
                padding_rows: table.padding_rows(),
            });
        }
        let mut distinct: BTreeSet<usize> = BTreeSet::new();
        for read in &reads {
            distinct.insert(read.master);
        }
        // The residency's own reconciliation, checked where it is built rather
        // than only in a test: a rank's slot is its real rows plus its padding
        // rows, and the byte figures are the same statement in bytes. At the real
        // checkpoint this is 96,002,912 = 96,002,466 + 446 rows and
        // 25,344,768,768 = 25,344,651,024 + 117,744 bytes.
        let slot_rows = residency.slot_rows();
        let real_rows = residency.real_rows();
        let padding_rows = residency.padding_rows();
        let slot_bytes = residency.slot_bytes();
        let real_bytes = residency.real_bytes();
        if slot_rows != real_rows + padding_rows {
            return Err(format!(
                "engram residency: {slot_rows} slot rows != {real_rows} real + {padding_rows} \
                 padding"
            ));
        }
        let padding_bytes: usize = residency
            .tables
            .iter()
            .map(|table| table.padding_rows() * table.row_bytes())
            .sum();
        if slot_bytes.checked_sub(real_bytes) != Some(padding_bytes) {
            return Err(format!(
                "engram residency: slot {slot_bytes} - real {real_bytes} is not the padding's \
                 {padding_bytes} bytes"
            ));
        }
        let local_reads = reads.iter().filter(|r| r.source == RowSource::OwnSlice).count();
        Ok(Self {
            rank: state.slice.rank,
            enp: state.slice.enp,
            slot_rows,
            real_rows,
            padding_rows,
            slot_bytes,
            real_bytes,
            tables,
            table: state.table,
            local_reads,
            peer_reads: reads.len() - local_reads,
            distinct_masters: distinct.len(),
            reads,
        })
    }
}

/// Runs the Engram hook over one rank's token block and folds its output into
/// `residual` (`[tokens, hidden]`, in place).
///
/// The order is the reference's: hash the n-gram windows into master rows
/// (`engram_hash`), gather each row's 256 weight bytes and 8 scale bytes,
/// dequantise (FP8 e4m3 x UE8M0 per 32 values), project with the fused KV
/// matrix, then gate the trunk. Every step after the gather is the same
/// expression on the same bytes for both paths, so the hook's output is bitwise
/// equal across them and only the gather can differ.
pub fn hook_block(
    residual: &mut [f32],
    tokens: usize,
    ids: &[usize],
    hook: &EngramW,
    state: &mut EngramState,
    rank: usize,
    rule: GatherRule,
) -> Result<EngramFacts, String> {
    if ids.len() != tokens {
        return Err(format!("engram hook: {} ids for {tokens} tokens", ids.len()));
    }
    if tokens == 0 || residual.len() % tokens != 0 {
        return Err(format!(
            "engram hook: {} residual values for {tokens} tokens",
            residual.len()
        ));
    }
    let hidden = residual.len() / tokens;
    let position = et::LAYERS
        .iter()
        .position(|layer| *layer == state.layer)
        .ok_or_else(|| format!("layer {} does not mount the Engram hook", state.layer))?;
    let fetched_dim = et::ENTRIES_PER_TOKEN * et::ROW_DIM;
    let kv_rows = hidden * (ENGRAM_HC + 1);
    if hook.wkv.len() != kv_rows * fetched_dim {
        return Err(format!(
            "engram hook: wkv has {} values, [{kv_rows}, {fetched_dim}] needs {}",
            hook.wkv.len(),
            kv_rows * fetched_dim
        ));
    }
    if hook.wh.len() != ENGRAM_HC * hidden || hook.we.len() != ENGRAM_HC * hidden {
        return Err(format!(
            "engram hook: the gate weights are {} / {} values, [{ENGRAM_HC}, {hidden}] needs {}",
            hook.wh.len(),
            hook.we.len(),
            ENGRAM_HC * hidden
        ));
    }

    // S-E1: the n-gram rows. The hash is the delivered one (`model40`), and the
    // row it names is reduced into the fixture's table: a 7,960-row table cannot
    // hold an index from a 384M-row vocabulary, and the placement rule this
    // exercise tests does not depend on how the row was chosen.
    let map = crate::engram_token_map::TokenMap::load()?;
    let windows = crate::model40::ngram_windows(ids, &map)?;
    let rows = crate::model40::engram_hash_rows(&windows, position);
    if rows.len() != tokens * et::ENTRIES_PER_TOKEN {
        return Err(format!(
            "engram hook: {} hash rows for {tokens} tokens",
            rows.len()
        ));
    }

    // S-E1: fetch and dequantise each row.
    let mut fetched = vec![0.0f32; tokens * fetched_dim];
    let mut reads = Vec::with_capacity(rows.len());
    for token in 0..tokens {
        for entry in 0..et::ENTRIES_PER_TOKEN {
            let slot = rows[token * et::ENTRIES_PER_TOKEN + entry];
            if slot < 0 {
                return Err(format!("engram hook: token {token} entry {entry} has hash {slot}"));
            }
            let master = slot as usize % state.table.master_rows();
            let row = state.gather(master, rank, rule)?;
            let base = (token * et::ENTRIES_PER_TOKEN + entry) * et::ROW_DIM;
            for i in 0..et::ROW_DIM {
                // One UE8M0 scale per 32 values (`ENGRAM_SCALE_BLOCK`).
                let scale = row.scale[i / ENGRAM_SCALE_BLOCK];
                fetched[base + i] = fp8_e4m3_to_f32(row.weight[i]) * ue8m0_to_f32(scale);
            }
            reads.push(EngramRead {
                token,
                entry,
                master,
                owner: row.owner,
                local: row.local,
                at_row: row.at_row,
                source: row.source,
                weight: row.weight,
                scale: row.scale,
            });
        }
    }

    // S-E2: one fused KV projection, `sum(n_embed) -> hidden * (hc + 1)`.
    let mut kv = vec![0.0f32; tokens * kv_rows];
    for token in 0..tokens {
        let source = &fetched[token * fetched_dim..(token + 1) * fetched_dim];
        for out in 0..kv_rows {
            kv[token * kv_rows + out] =
                dot(&hook.wkv[out * fetched_dim..(out + 1) * fetched_dim], source);
        }
    }

    // S-E3: the gate, through the delivered host oracle. `bf16` is the operand
    // type the reference's trunk and kv are, and the store rounds once.
    let mut trunk_bf16: Vec<u16> = residual.iter().map(|value| f32_to_bf16(*value)).collect();
    let mut kv_bf16: Vec<u16> = kv.iter().map(|value| f32_to_bf16(*value)).collect();
    let mut fused = vec![0.0f32; ENGRAM_HC * hidden];
    for i in 0..fused.len() {
        fused[i] = hook.wh[i] * hook.we[i];
    }
    crate::model40::engram_gate_oracle(
        &mut trunk_bf16,
        &mut kv_bf16,
        &mut fused,
        tokens,
        ENGRAM_HC,
        hidden,
        EPS,
        ENGRAM_CLAMP,
    )?;
    for (dst, src) in residual.iter_mut().zip(&trunk_bf16) {
        *dst = bf16_to_f32(*src);
    }

    EngramFacts::of(state, reads)
}

// ---------------------------------------------------------------------------
// comparing the two paths
// ---------------------------------------------------------------------------

/// One full layer-1 comparison: how far the EP path is from the single-rank
/// path, and what the Engram hook did on the way.
pub struct Layer1Comparison {
    pub single: SingleRank,
    pub ep: EpRun,
    /// The stage-3.1 checks on the same run (attention and routing bitwise,
    /// coverage, offsets, padding, the three toleranced comparisons).
    pub stats: Stats,
    pub reference_moe: Vec<f32>,
    pub engram: EngramStats,
}

/// The Engram half of the comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngramStats {
    /// EP hook output vs single-rank hook output. Bitwise, so `0.0`.
    pub hook_ep_vs_single: Diff,
    /// Hook output vs the residual the hook was handed: how much the Engram path
    /// actually contributed. A no-op hook on both sides would satisfy the
    /// equality without testing anything, so this is asserted positive.
    pub hook_moved: Diff,
    pub reads: usize,
    pub local_reads: usize,
    pub peer_reads: usize,
    pub owners: usize,
    pub distinct_masters: usize,
    /// `padded_rows - master_rows` over both tables at EP8: 232 + 214.
    pub padding_rows: usize,
    /// Reads whose address is a padding row. Must be 0 on the delivered rule.
    pub padding_reads: usize,
}

fn bitwise_error(got: &str, got_values: &[f32], want: &str, want_values: &[f32]) -> Option<String> {
    if got_values.len() != want_values.len() {
        return Some(format!(
            "{got} has {} values, {want} has {}",
            got_values.len(),
            want_values.len()
        ));
    }
    for (index, (a, b)) in got_values.iter().zip(want_values).enumerate() {
        if a.to_bits() != b.to_bits() {
            return Some(format!(
                "{got} element {index} is {a:e}, {want} says {b:e}"
            ));
        }
    }
    None
}

/// Verifies the Engram half of one layer-1 run.
///
/// The pairs it compares: every read is checked against the *map*
/// ([`EngramTable`]: `place` for the division path, `row_start(owner) + local`
/// for the address, `master_of` for the addition path), the EP path's hook
/// output is compared with the *single-rank path*'s, bitwise, and the residency
/// the forward reports is checked against the map's own reconciliation
/// (`rows_per_rank = real + padding`, the slice inside the padded table).
pub fn verify_layer1(
    fixture: &Fixture,
    single: &SingleRank,
    ep: &EpRun,
) -> Result<EngramStats, String> {
    let shape = &fixture.shape;
    let single_hook = single
        .engram
        .as_ref()
        .ok_or("layer 1: the single-rank path has no Engram output")?;
    let ep_hook = ep
        .engram
        .as_ref()
        .ok_or("layer 1: the EP path has no Engram output")?;
    if let Some(mismatch) = bitwise_error(
        "the EP path's Engram residual",
        ep_hook,
        "the single-rank path's",
        single_hook,
    ) {
        return Err(format!("engram hook: {mismatch}"));
    }

    // The residual the hook was handed, per token: attention's output plus the
    // input. Recomputed from the single-rank path's own pieces.
    let mut pre_hook = fixture.x.clone();
    for (value, add) in pre_hook.iter_mut().zip(&single.attn) {
        *value += add;
    }

    let mut reads = 0usize;
    let mut local_reads = 0usize;
    let mut peer_reads = 0usize;
    let mut padding_rows = 0usize;
    let mut padding_reads = 0usize;
    let mut owners: BTreeSet<usize> = BTreeSet::new();
    let mut distinct: BTreeSet<usize> = BTreeSet::new();
    for facts in &ep.facts {
        let engram = facts
            .engram
            .as_ref()
            .ok_or_else(|| format!("rank {}: no Engram facts", facts.rank))?;
        if engram.rank != facts.rank || engram.enp != shape.ranks {
            return Err(format!(
                "rank {}: the Engram residency says rank {} of {}",
                facts.rank, engram.rank, engram.enp
            ));
        }
        if engram.reads.len() != facts.tokens * et::ENTRIES_PER_TOKEN {
            return Err(format!(
                "rank {}: {} Engram reads for {} tokens x {} entries",
                facts.rank,
                engram.reads.len(),
                facts.tokens,
                et::ENTRIES_PER_TOKEN
            ));
        }
        for table in &engram.tables {
            if table.row_start + table.rows_per_rank > table.padded_rows {
                return Err(format!(
                    "rank {}: table {} slice leaves the padded table",
                    facts.rank, table.layer
                ));
            }
            if table.real_rows + table.padding_rows != table.rows_per_rank {
                return Err(format!(
                    "rank {}: table {} has {} real and {} padding rows of {}",
                    facts.rank, table.layer, table.real_rows, table.padding_rows, table.rows_per_rank
                ));
            }
            padding_rows += table.padding_rows;
        }
        let table = engram.table;
        for read in &engram.reads {
            let place = table.place(read.master)?;
            if read.owner != place.owner || read.local != place.local {
                return Err(format!(
                    "rank {} token {} entry {}: master {} resolved to ({}, {}) but the read says \
                     ({}, {})",
                    facts.rank,
                    read.token,
                    read.entry,
                    read.master,
                    place.owner,
                    place.local,
                    read.owner,
                    read.local
                ));
            }
            let row_start = table.row_start(place.owner)?;
            if read.at_row != row_start + place.local {
                return Err(format!(
                    "rank {} token {} entry {}: read at row {} but the owner's row is {}",
                    facts.rank, read.token, read.entry, read.at_row, row_start + place.local
                ));
            }
            match table.master_of(place.owner, place.local)? {
                LocalRow::Real(master) if master == read.master => {}
                other => {
                    return Err(format!(
                        "rank {} token {} entry {}: owner {} local {} is {other:?}, not master {}",
                        facts.rank, read.token, read.entry, place.owner, place.local, read.master
                    ))
                }
            }
            if read.at_row >= table.master_rows() {
                padding_reads += 1;
            }
            if read.source == RowSource::OwnSlice {
                local_reads += 1;
                if read.owner != facts.rank {
                    return Err(format!(
                        "rank {} token {} entry {}: read its own slice for a row owned by {}",
                        facts.rank, read.token, read.entry, read.owner
                    ));
                }
            } else {
                peer_reads += 1;
                if read.owner == facts.rank {
                    return Err(format!(
                        "rank {} token {} entry {}: fetched its own row as a peer",
                        facts.rank, read.token, read.entry
                    ));
                }
            }
            reads += 1;
            owners.insert(read.owner);
            distinct.insert(read.master);
        }
    }
    if padding_reads != 0 {
        return Err(format!(
            "engram hook: {padding_reads} reads addressed an alignment row; padding is not data"
        ));
    }
    if owners.len() != shape.ranks {
        return Err(format!(
            "engram hook: rows were read from {} ranks, not {}; the fixture does not exercise the \
             whole Engram axis",
            owners.len(),
            shape.ranks
        ));
    }
    if local_reads == 0 || peer_reads == 0 {
        return Err(format!(
            "engram hook: {local_reads} local and {peer_reads} peer reads; both directions must be \
             exercised or the ownership switch is untested"
        ));
    }
    let expected_reads = shape.tokens() * et::ENTRIES_PER_TOKEN;
    if reads != expected_reads {
        return Err(format!("engram hook: {reads} reads for {expected_reads} (token, entry) pairs"));
    }
    let hook_ep_vs_single = diff(ep_hook, single_hook)?;
    let hook_moved = diff(single_hook, &pre_hook)?;
    Ok(EngramStats {
        hook_ep_vs_single,
        hook_moved,
        reads,
        local_reads,
        peer_reads,
        owners: owners.len(),
        distinct_masters: distinct.len(),
        padding_rows,
        padding_reads,
    })
}

// ---------------------------------------------------------------------------
// the two paths, and the delivered comparison
// ---------------------------------------------------------------------------

/// The EP path for layer 1 under a chosen gather rule (the red proof uses this;
/// the delivered run passes [`GatherRule::Remapped`]).
pub fn ep_with_rule(fixture: &Arc<Fixture>, rule: GatherRule) -> Result<EpRun, String> {
    ep_run_layer(fixture, 1, Fault::None, rule)
}

/// Runs layer 1 on both paths and verifies the contract.
pub fn compare_layer1(fixture: &Arc<Fixture>) -> Result<Layer1Comparison, String> {
    let single = single_rank_layer(fixture, 1)?;
    let ep = ep_with_rule(fixture, GatherRule::Remapped)?;
    let stats = verify(fixture, &single, &ep, 1)?;
    let reference_moe = stage_2_1_reference(fixture, &single, 1)?;
    let engram = verify_layer1(fixture, &single, &ep)?;
    Ok(Layer1Comparison { single, ep, stats, reference_moe, engram })
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    /// The layer-1 single-rank path's pinned digest: a regression anchor for
    /// *this* path, not "today" (layer 1 never ran before). Layer 0's own
    /// digest, pinned by the layer-0 exercise, is the "byte identical to today" claim; it
    /// still runs untouched, which is also what shows the fixture's new tensors
    /// changed no layer-0 byte.
    ///
    /// The digest moved from `542594f86006ffd7...` when the Engram started
    /// hashing the compressed token id instead of `raw_id % 99_092`: the hook's
    /// rows are a different (correct) set of table rows, so its bytes change
    /// while the path and the weights do not.
    const LAYER1_DIGEST: &str =
        "5202e45f8b92b73d573b15ccd1740925f1622f389212e1dd015a122e69eb7285";

    fn fixture() -> Arc<Fixture> {
        static FIXTURE: OnceLock<Arc<Fixture>> = OnceLock::new();
        Arc::clone(FIXTURE.get_or_init(|| {
            Arc::new(Fixture::generate(&Shape::small()).expect("generate the layer-1 fixture"))
        }))
    }

    fn comparison() -> Arc<Layer1Comparison> {
        static COMPARISON: OnceLock<Arc<Layer1Comparison>> = OnceLock::new();
        Arc::clone(COMPARISON.get_or_init(|| {
            Arc::new(compare_layer1(&fixture()).expect("stage-3.2 comparison"))
        }))
    }

    fn print_diff(label: &str, diff: Diff) {
        eprintln!(
            "[{label}] max_abs={:e} max_rel={:e} (tolerance abs {:e} + rel {:e} against \
             max(|got|,|want|))",
            diff.max_abs, diff.max_rel, IDENTITY_ABS_TOL, IDENTITY_REL_TOL
        );
    }

    /// A digest over the layer-1 single-rank path's whole output, position
    /// sensitive, in a fixed order.
    fn layer1_digest(single: &SingleRank) -> String {
        let mut bytes = Vec::new();
        for (name, values) in [
            ("attn", &single.attn),
            ("engram", single.engram.as_ref().expect("layer 1 mounts Engram")),
            ("moe", &single.moe),
            ("layer", &single.layer),
        ] {
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        for index in &single.topk_idx {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
        for weight in &single.topk_weights {
            bytes.extend_from_slice(&weight.to_le_bytes());
        }
        crate::tapio::sha256_hex(&bytes)
    }

    /// Pairs the **EP path** with the **single-rank path** on the whole layer
    /// output, at the host reference's tolerance (reused: `IDENTITY_ABS_TOL` +
    /// `IDENTITY_REL_TOL` against `max(|got|,|want|)`).
    ///
    /// Layer 1 differs from layer 0 only by the Engram hook in this reduced
    /// model, and the hook is bitwise equal across the paths (the next test), so
    /// the whole-output delta is the MoE re-association the layer-0 exercise already
    /// measured -- but it is measured again here on layer 1's own weights and
    /// its own routed rows, not inherited.
    #[test]
    fn ep_layer1_matches_the_single_rank_path() {
        let comparison = comparison();
        print_diff("layer 1: EP vs single-rank", comparison.stats.ep_vs_single);
        reference::close_enough(
            &comparison.ep.layer,
            &comparison.single.layer,
            IDENTITY_ABS_TOL,
            IDENTITY_REL_TOL,
        )
        .expect("layer 1: EP path and single-rank path must agree to the host reference's tolerance");
        print_diff(
            "layer 1: EP vs the host reference (MoE)",
            comparison.stats.ep_moe_vs_reference,
        );
        reference::close_enough(
            &comparison.ep.moe,
            &comparison.reference_moe,
            IDENTITY_ABS_TOL,
            IDENTITY_REL_TOL,
        )
        .expect("layer 1: the EP path must reproduce moe_reference");
        print_diff(
            "layer 1: single-rank vs the host reference (MoE)",
            comparison.stats.single_moe_vs_reference,
        );
        reference::close_enough(
            &comparison.single.moe,
            &comparison.reference_moe,
            IDENTITY_ABS_TOL,
            IDENTITY_REL_TOL,
        )
        .expect("layer 1: the single-rank path and moe_reference describe one function");
        assert_eq!(comparison.ep.valid_rows, comparison.stats.expected_slots);
        // The Engram hook is not a no-op: without this, a hook that returned its
        // input on both paths would satisfy every equality above.
        print_diff("layer 1: Engram hook contribution", comparison.engram.hook_moved);
        assert!(
            comparison.engram.hook_moved.max_abs > IDENTITY_ABS_TOL,
            "the Engram hook did not move the residual, so its equality is vacuous"
        );
    }

    /// Pairs the **EP path's Engram hook** with the **single-rank path's**:
    /// bitwise, not toleranced. Both paths run the same gather code on the same
    /// master rows; the residency is what differs, and a wrong row resolution
    /// would change bytes, not last bits.
    #[test]
    fn the_engram_hook_is_bitwise_equal_across_the_two_paths() {
        let comparison = comparison();
        let single = comparison.single.engram.as_ref().expect("single-rank hook");
        let ep = comparison.ep.engram.as_ref().expect("EP hook");
        if let Some(mismatch) = bitwise_error("EP hook", ep, "single-rank hook", single) {
            panic!("{mismatch}");
        }
        print_diff(
            "layer 1: EP hook vs single-rank hook",
            comparison.engram.hook_ep_vs_single,
        );
        assert_eq!(comparison.engram.hook_ep_vs_single.max_abs, 0.0);
        assert_eq!(comparison.engram.hook_ep_vs_single.max_rel, 0.0);
        eprintln!(
            "engram reads: {} ({} own slice, {} peer checkpoint) across {} owners, {} distinct \
             master rows, {} padding rows, {} padding reads",
            comparison.engram.reads,
            comparison.engram.local_reads,
            comparison.engram.peer_reads,
            comparison.engram.owners,
            comparison.engram.distinct_masters,
            comparison.engram.padding_rows,
            comparison.engram.padding_reads,
        );
    }

    /// At Engram width 1 the remap is the identity, which is why the
    /// single-rank path's bytes are the ones it always produced.
    ///
    /// Left side: the single-rank path's own reads. Right side: the map at
    /// `enp = 1` (`owner 0`, `local = master`, address `row_start(0) + local =
    /// master`). The single rank also holds 232 alignment rows at the end of its
    /// slot, and they are refused exactly as at EP8 -- so the identity is a
    /// property of the map, not a special case of it.
    #[test]
    fn at_one_rank_the_remap_is_the_identity_and_the_padding_is_still_refused() {
        let fixture = fixture();
        let single = single_rank_layer(&fixture, 1).expect("layer 1");
        assert_eq!(
            single.engram_reads.len(),
            fixture.shape.tokens() * et::ENTRIES_PER_TOKEN
        );
        let table = EngramTable::new(FIXTURE_TABLE_ROWS[0], 1).expect("enp 1");
        assert_eq!(table.rows_per_rank(), 8_192, "the whole padded table");
        assert_eq!(table.padding_rows(), 232);
        assert_eq!(table.real_rows(0).expect("rank 0"), 7_960);
        for read in &single.engram_reads {
            assert_eq!(read.owner, 0);
            assert_eq!(read.local, read.master);
            assert_eq!(read.at_row, read.master, "enp 1 must address the master row");
            assert_eq!(read.source, RowSource::OwnSlice);
            assert!(read.at_row < table.master_rows());
        }
        let mut state = EngramState::from_plan(&fixture.plan, 1, 0, 1).expect("state");
        let error = state
            .gather(table.master_rows(), 0, GatherRule::Remapped)
            .expect_err("the single rank's padding is not data either");
        assert!(error.contains("padding"), "{error}");
        eprintln!(
            "enp 1: {} reads, all identity, {} real + {} padding rows in the slot",
            single.engram_reads.len(),
            table.real_rows(0).expect("rank 0"),
            table.padding_rows()
        );
    }

    /// A peer read returns the **owner's** row, not the requester's, and an own
    /// read returns the requester's own slice at its local row.
    ///
    /// Left side: every row the EP forward read. Right side: the eight ranks'
    /// slice images, each built by the delivered loader from its own
    /// `[row_start, row_start + per_part)` range. For a read owned by another
    /// rank the requester's own image at the same local index must be a
    /// *different* row -- that is the mistake the old expression made, and the
    /// negative control makes the difference visible on this fixture instead of
    /// assuming it.
    #[test]
    fn a_peer_read_returns_the_owners_row_and_not_the_requesters() {
        let fixture = fixture();
        let shape = &fixture.shape;
        let comparison = comparison();
        let mut states = Vec::with_capacity(shape.ranks);
        for rank in 0..shape.ranks {
            let shard = fixture.shard(rank).expect("shard");
            states.push(EngramState::from_shard(&shard, shape.ranks, 1).expect("state"));
        }
        let mut peer_checked = 0usize;
        let mut peer_negative = 0usize;
        for facts in &comparison.ep.facts {
            let engram = facts.engram.as_ref().expect("engram");
            for read in &engram.reads {
                // The bytes are the owner's image at the local row.
                let owner = &states[read.owner].slice;
                assert_eq!(
                    read.weight,
                    owner.weight_row(read.local),
                    "rank {} token {} entry {}: the row is not owner {}'s local row {}",
                    facts.rank,
                    read.token,
                    read.entry,
                    read.owner,
                    read.local
                );
                assert_eq!(read.scale, owner.scale_row(read.local));
                if read.source == RowSource::PeerCheckpoint {
                    peer_checked += 1;
                    // The negative control: what the requester would have got
                    // from its own image at the same local index.
                    let requester = &states[facts.rank].slice;
                    if requester.weight_row(read.local) != read.weight {
                        peer_negative += 1;
                    }
                } else {
                    assert_eq!(read.owner, facts.rank);
                    assert_eq!(read.weight, states[facts.rank].slice.weight_row(read.local));
                }
            }
        }
        assert!(peer_checked > 0);
        assert!(
            peer_negative > 0,
            "the requester's own image at the peer's local index happened to match on every row,              so this fixture cannot distinguish the two sources"
        );
        eprintln!(
            "peer reads: {peer_checked} checked against the owner's image, {peer_negative} of them \
             differ from the requester's own row at the same index"
        );
    }

    /// The eight ranks' Engram rows partition the master row space: disjoint,
    /// and together exactly the real rows once, with the alignment rows excluded
    /// and counted.
    ///
    /// Left side: the residency the forward itself built (`EngramResidency` from
    /// the shard plan). Right side: the master row space and the delivered
    /// `master_of`, walked row by row for the fixture's tables (7,960 and 7,978
    /// rows). The read side -- every read attributed to the rank the map says
    /// owns it, and every address inside that owner's real range -- is checked by
    /// [`verify_layer1`] on the same run, and
    /// `a_peer_read_returns_the_owners_row_and_not_the_requesters` checks the
    /// bytes against the owner's slice. The real checkpoint's figures are
    /// asserted through the same constructor at the pinned row counts -- no
    /// 202 GB table is materialised, and the test says which is which.
    #[test]
    fn the_eight_ranks_engram_rows_partition_the_real_rows_and_the_padding_is_counted() {
        let fixture = fixture();
        let shape = &fixture.shape;
        let mut padding_total = 0usize;
        for (index, layer) in et::LAYERS.iter().enumerate() {
            let master_rows = FIXTURE_TABLE_ROWS[index];
            // One seen array over the master space, filled through the forward's
            // own residency for every rank.
            let mut seen = vec![0u32; master_rows];
            for rank in 0..shape.ranks {
                let shard = fixture.shard(rank).expect("shard plan");
                let state = EngramState::from_shard(&shard, shape.ranks, *layer).expect("state");
                let table = state.residency.tables.iter().find(|t| t.spec.layer == *layer).unwrap();
                assert_eq!(table.table.master_rows(), master_rows);
                let real = table.table.real_locals(rank).expect("real locals");
                assert_eq!(real.len(), table.real_rows());
                for local in real {
                    match table.table.master_of(rank, local).expect("master_of") {
                        LocalRow::Real(master) => seen[master] += 1,
                        LocalRow::Padding => panic!(
                            "rank {rank} local {local} is padding inside the real range"
                        ),
                    }
                }
                let padding = table.table.padding_locals(rank).expect("padding locals").len();
                assert_eq!(padding, table.padding_rows());
                padding_total += padding;
                // Every padding slot is the tail of the last rank's slot for this
                // fixture: ranks 0..7 hold their full range.
                if rank + 1 == shape.ranks {
                    assert_eq!(padding, table.padding_rows());
                } else {
                    assert_eq!(padding, 0, "rank {rank} table {layer}: padding on a full rank");
                }
            }
            assert!(
                seen.iter().all(|count| *count == 1),
                "table {layer}: {} master rows are in no rank and {} in more than one",
                seen.iter().filter(|c| **c == 0).count(),
                seen.iter().filter(|c| **c > 1).count()
            );
            // The fixture's padding counts are the checkpoint's: 232 and 214,
            // all on rank 7.
            assert_eq!(
                FIXTURE_TABLE_ROWS[index] % 256,
                if *layer == 1 { 24 } else { 42 },
                "the fixture's row count does not reproduce the checkpoint's remainder"
            );
        }
        eprintln!("fixture padding rows at EP8: {padding_total}");
        assert_eq!(padding_total, 232 + 214);

        // The real checkpoint, through the same constructor the forward uses.
        let specs = real_specs();
        let mut slot = 0usize;
        let mut master = 0usize;
        for rank in 0..8 {
            let residency = EngramResidency::new(specs.clone(), 8, rank).expect("residency");
            assert_eq!(residency.master_bytes(), 202_758_032_400);
            assert_eq!(residency.slot_bytes(), 25_344_768_768, "rank {rank} slot");
            assert_eq!(residency.padding_rows(), if rank == 7 { 446 } else { 0 });
            assert_eq!(
                residency.real_rows() + residency.padding_rows(),
                residency.slot_rows()
            );
            slot = residency.slot_bytes();
            master = residency.master_bytes();
        }
        eprintln!(
            "real checkpoint at EP8: slot {slot} B per rank x 8 = {} B; master {master} B; \
             mean {master}/8 = {} B",
            8 * slot,
            master / 8
        );
        assert_eq!(8 * slot - master, 446 * ENGRAM_ROW_BYTES);
        assert_eq!(446 * ENGRAM_ROW_BYTES, 117_744);
        // The average is not any rank's holding, and it is not a row boundary.
        assert_ne!(slot, master / 8);
        assert_eq!(slot - master / 8, 14_718);
        assert_ne!((master / 8) % ENGRAM_ROW_BYTES, 0);
    }

    /// No read addresses a padding row, and a *request* for one is an error
    /// rather than a row of zeros.
    ///
    /// This is the end-to-end version of the shard plan's statement: rank 7's
    /// image really does hold a zeroed weight row with a unit scale at those
    /// slots (the reference loader writes exactly that, `weights.py:379-382`), so
    /// an implementation that skipped the map's check would return a plausible
    /// row instead of failing. The check that stops it is `place`, and the test
    /// shows both halves.
    #[test]
    fn rank_sevens_padding_rows_are_never_read_by_the_forward() {
        let fixture = fixture();
        let comparison = comparison();
        let shape = &fixture.shape;
        let last = shape.ranks - 1;

        // 1. What the forward read: the address is inside the owner's real
        //    range, in the map's own terms (`master_of`, the addition path).
        for facts in &comparison.ep.facts {
            let engram = facts.engram.as_ref().expect("engram facts");
            for read in &engram.reads {
                let table = engram.table;
                match table.master_of(read.owner, read.local).expect("master_of") {
                    LocalRow::Real(master) => assert_eq!(
                        master, read.master,
                        "rank {} read ({}, {}) for master {}",
                        facts.rank, read.owner, read.local, read.master
                    ),
                    LocalRow::Padding => panic!(
                        "rank {} read the padding slot ({}, {})",
                        facts.rank, read.owner, read.local
                    ),
                }
                assert!(
                    read.at_row < table.master_rows(),
                    "rank {} read row {} past the {} master rows",
                    facts.rank,
                    read.at_row,
                    table.master_rows()
                );
            }
        }
        assert_eq!(comparison.engram.padding_reads, 0);
        // The single-rank path holds the whole padded table, so it has 232 + 214
        // alignment rows in its one slot as well; its reads must be real too.
        let single_table = EngramTable::new(FIXTURE_TABLE_ROWS[0], 1).expect("enp 1");
        assert_eq!(single_table.padding_rows(), 232);
        for read in &comparison.single.engram_reads {
            assert!(read.at_row < single_table.master_rows());
            assert_eq!(read.at_row, read.master);
        }

        // 2. The forward resolves every row through the layer-1 table. The
        //    layer-14 table is in the plan (the residency covers it, as the
        //    checkpoint does) and contributes its 214 padding rows to rank 7's
        //    slot, but no read can name it: `gather` only ever consults
        //    `EngramFacts.table`, which is the layer the forward runs.
        for facts in &comparison.ep.facts {
            let engram = facts.engram.as_ref().expect("engram facts");
            assert_eq!(engram.table.master_rows(), FIXTURE_TABLE_ROWS[0]);
            let layer14 = engram
                .tables
                .iter()
                .find(|table| table.layer == 14)
                .expect("the layer-14 table is in the residency");
            assert_eq!(layer14.master_rows, FIXTURE_TABLE_ROWS[1]);
            assert_eq!(layer14.padding_rows, if facts.rank == last { 214 } else { 0 });
            let layer1_table = engram
                .tables
                .iter()
                .find(|table| table.layer == 1)
                .expect("the layer-1 table is in the residency");
            assert_eq!(layer1_table.padding_rows, if facts.rank == last { 232 } else { 0 });
        }

        // 3. Rank 7's slot: the real rows first, then the padding rows. The
        //    padding is exactly layer 1's 232 plus layer 14's 214.
        let shard = fixture.shard(last).expect("shard");
        let state = EngramState::from_shard(&shard, shape.ranks, 1).expect("state");
        assert_eq!(state.residency.padding_rows(), 232 + 214);
        let table = state.table;
        assert_eq!(table.padding_rows(), 232);
        assert_eq!(table.real_rows(last).expect("rank 7"), 7_960 - 7 * 1_024);
        assert_eq!(state.slice.real_rows, 792);
        assert_eq!(state.slice.padding_locals(), 792..1_024);
        let padding_local = state.slice.padding_locals().start;
        assert!(
            state.slice.weight_row(padding_local).iter().all(|byte| *byte == 0),
            "the padding row's weight bytes are not zeroed, so it would not look like data"
        );
        assert!(
            state.slice.scale_row(padding_local).iter().all(|byte| *byte == UE8M0_ONE),
            "the padding row's scale is not the unit scale, so it would not look like data"
        );

        // 4. And asking for it is an error, naming the padding, on both the
        //    delivered and the pre-remap rule (the master-row check runs before
        //    the address is formed).
        for rule in [GatherRule::Remapped, GatherRule::OwnSliceAtGlobalRow] {
            let mut state = EngramState::from_shard(&shard, shape.ranks, 1).expect("state");
            let error = state
                .gather(table.master_rows(), last, rule)
                .expect_err("a padding row must not be readable");
            assert!(error.contains("padding"), "{error}");
            let error = state
                .gather(table.master_rows() + 231, last, rule)
                .expect_err("the last padding row must not be readable");
            assert!(error.contains("padding"), "{error}");
        }
        // The row before it is real, which is what makes the boundary an
        // off-by-one hazard rather than a coarse guard.
        let mut state = EngramState::from_shard(&shard, shape.ranks, 1).expect("state");
        state
            .gather(table.master_rows() - 1, last, GatherRule::Remapped)
            .expect("the last master row is data");
        eprintln!(
            "rank 7: {} real + {} padding rows of layer 1, {} + {} over both tables; the last \
             master row is readable, the first padding row is an error",
            state.slice.real_rows,
            table.padding_rows(),
            232,
            214
        );
    }

    /// The row is two tensors at two offsets, not one 264-byte stride.
    ///
    /// It compares the bytes the forward read with an independent read of the
    /// checkpoint at the weight tensor's offset and at the scale tensor's offset,
    /// and then shows the interleaved address as the negative control: at row 1
    /// it is already inside the weight tensor's *second* row, so a 264-byte
    /// stride would return a different row's weight bytes as this row's.
    #[test]
    fn the_row_is_two_tensors_at_two_offsets_not_a_264_byte_stride() {
        let fixture = fixture();
        let comparison = comparison();
        let shape = &fixture.shape;
        let shard = fixture.shard(5).expect("shard");
        let state = EngramState::from_shard(&shard, shape.ranks, 1).expect("state");
        let weight_item = find_item(
            &shard.entries().iter().map(|entry| &entry.item).collect::<Vec<_>>(),
            "layers.1.engram.embed.weight",
        )
        .expect("weight item");
        let scale_item = find_item(
            &shard.entries().iter().map(|entry| &entry.item).collect::<Vec<_>>(),
            "layers.1.engram.embed.scale",
        )
        .expect("scale item");
        assert_eq!(weight_item.shape, vec![7_960, 256]);
        assert_eq!(scale_item.shape, vec![7_960, 8]);
        assert_ne!(
            weight_item.absolute_range().0, scale_item.absolute_range().0,
            "the two tensors must sit at different file offsets"
        );
        assert_eq!(weight_item.absolute_range().1 - weight_item.absolute_range().0, 7_960 * 256);
        assert_eq!(scale_item.absolute_range().1 - scale_item.absolute_range().0, 7_960 * 8);

        // For every read the forward made, re-read both tensors' own rows and
        // compare, then read the 264-byte-stride address and require it to be
        // different for at least one row (else this fixture cannot tell the two
        // strides apart).
        let mut file = File::open(&weight_item.shard).expect("open");
        let mut interleaved_differs = 0usize;
        for facts in &comparison.ep.facts {
            let engram = facts.engram.as_ref().expect("engram facts");
            for read in &engram.reads {
                let mut weight = vec![0u8; 256];
                let mut scale = vec![0u8; 8];
                let weight_at =
                    weight_item.absolute_range().0 + (read.at_row * 256) as u64;
                let scale_at = scale_item.absolute_range().0 + (read.at_row * 8) as u64;
                file.seek(SeekFrom::Start(weight_at)).expect("seek weight");
                file.read_exact(&mut weight).expect("read weight");
                file.seek(SeekFrom::Start(scale_at)).expect("seek scale");
                file.read_exact(&mut scale).expect("read scale");
                assert_eq!(
                    read.weight, weight,
                    "rank {} read weight bytes that are not the row at its resolved address",
                    facts.rank
                );
                assert_eq!(
                    read.scale, scale,
                    "rank {} read scale bytes that are not the row at its resolved address",
                    facts.rank
                );
                // The negative control: the stride a reader that treated the row
                // as one 264-byte record would use.
                let mut interleaved = vec![0u8; 256];
                let at = weight_item.absolute_range().0 + (read.at_row * ENGRAM_ROW_BYTES) as u64;
                file.seek(SeekFrom::Start(at)).expect("seek interleaved");
                file.read_exact(&mut interleaved).expect("read interleaved");
                if interleaved != weight {
                    interleaved_differs += 1;
                }
            }
        }
        assert!(
            interleaved_differs > 0,
            "the interleaved stride reads the same bytes on this fixture, so it cannot be \
             distinguished"
        );
        // The dequantisation uses the scale tensor: one row whose scale byte is
        // not the unit exponent must come out scaled by it.
        let residency = &state.residency;
        let layer_one = residency
            .tables
            .iter()
            .find(|table| table.spec.layer == 1)
            .expect("layer-1 table");
        let mut checked = 0usize;
        for read in &comparison.ep.facts[0]
            .engram
            .as_ref()
            .expect("engram")
            .reads
        {
            let scale_byte = read.scale[0];
            if scale_byte == UE8M0_ONE {
                continue;
            }
            let dequantised = fp8_e4m3_to_f32(read.weight[0]) * ue8m0_to_f32(scale_byte);
            assert_eq!(
                ue8m0_to_f32(scale_byte),
                f32::exp2(scale_byte as f32 - 127.0)
            );
            assert!(
                dequantised.is_finite(),
                "a dequantised value is not finite: scale byte {scale_byte}"
            );
            checked += 1;
            if checked == 4 {
                break;
            }
        }
        assert!(checked > 0, "every sampled scale byte was the unit exponent");
        eprintln!(
            "engram row layout: weight [{} x 256] at {} and scale [{} x 8] at {}, {} of {} reads \
             distinguish the 256-byte stride from a 264-byte one",
            weight_item.shape[0],
            weight_item.absolute_range().0,
            scale_item.shape[0],
            scale_item.absolute_range().0,
            interleaved_differs,
            comparison.engram.reads,
        );
        assert_eq!(layer_one.table.rows_per_rank(), 1_024);
    }

    /// The red proof: the pre-remap address, `row_start(requester) + master`,
    /// breaks the equality and the delivered rule heals it.
    ///
    /// It is the defect the whole exercise is about, and it is silent: every
    /// address it forms is inside the file, and past the table it reads the
    /// fixture's trailing zeros, so the run produces finite numbers close enough
    /// to look like a numerical difference. The observed magnitude is printed and
    /// compared with the tolerance, not just asserted non-zero.
    #[test]
    fn switching_the_gather_to_the_global_row_breaks_the_equality_and_restoring_heals_it() {
        let fixture = fixture();
        let shape = &fixture.shape;
        let clean = comparison();
        let broken = ep_with_rule(&fixture, GatherRule::OwnSliceAtGlobalRow).expect("faulted run");
        let broken_diff = diff(&broken.layer, &clean.single.layer).expect("diff");
        eprintln!(
            "red proof: OwnSliceAtGlobalRow (row_start(requester) + master) gives \
             max_abs={:e} max_rel={:e} against the single-rank path (tolerance {:e} + {:e} rel)",
            broken_diff.max_abs, broken_diff.max_rel, IDENTITY_ABS_TOL, IDENTITY_REL_TOL
        );
        assert!(
            reference::close_enough(
                &broken.layer,
                &clean.single.layer,
                IDENTITY_ABS_TOL,
                IDENTITY_REL_TOL
            )
            .is_err(),
            "the pre-remap address passed the equality, so the comparison is vacuous"
        );
        assert!(
            broken_diff.max_abs > IDENTITY_ABS_TOL,
            "the wrong-row read is below the tolerance, so this fixture cannot prove the red \
             direction"
        );
        // The fault is upstream of the gate, so everything the layer derives from
        // the residual moves with it: the FFN input, the routing table and the
        // expanded row count are all different. That is not noise in the check,
        // it is the hook being load-bearing -- a wrong Engram row changes which
        // experts the token selects.
        assert_ne!(
            broken.topk_idx, clean.ep.topk_idx,
            "the wrong-row read left the routing table unchanged, so the hook's output is not              reaching the gate"
        );
        eprintln!(
            "red proof: rows {} -> {} and top-k changed, so the wrong row propagates through the gate \
             rather than only through the residual",
            clean.ep.rows, broken.rows
        );
        // Which ranks the pre-remap address actually moves. Rank 0's `row_start`
        // is 0, so `row_start(0) + master` is the master row -- the correct
        // address -- and the fault is invisible there. A test that used rank 0
        // alone (or the single-rank path) would have found nothing, which is the
        // reason this exercise runs eight ranks and the red proof counts them.
        let mut ranks_with_different_bytes = 0usize;
        for (clean_facts, broken_facts) in clean.ep.facts.iter().zip(&broken.facts) {
            let clean_reads = &clean_facts.engram.as_ref().expect("engram").reads;
            let broken_reads = &broken_facts.engram.as_ref().expect("engram").reads;
            let different = clean_reads
                .iter()
                .zip(broken_reads)
                .filter(|(a, b)| a.weight != b.weight || a.scale != b.scale)
                .count();
            if broken_facts.rank == 0 {
                assert_eq!(different, 0, "rank 0's address is the master row either way");
            } else {
                assert!(
                    different > 0,
                    "rank {} gathered the same bytes under the pre-remap address",
                    broken_facts.rank
                );
                assert!(broken_reads
                    .iter()
                    .any(|read| read.at_row >= broken_facts.engram.as_ref().unwrap().table.master_rows()));
                ranks_with_different_bytes += 1;
            }
        }
        eprintln!(
            "red proof: {} of {} ranks gathered different bytes under the pre-remap address \
             ({:e} max_abs on the layer)",
            ranks_with_different_bytes,
            shape.ranks - 1,
            broken_diff.max_abs
        );
        assert_eq!(ranks_with_different_bytes, shape.ranks - 1);

        // Restore: the delivered rule passes again, on a fresh run, with the same
        // numbers as the comparison fixture (not a cached pass).
        let restored = ep_with_rule(&fixture, GatherRule::Remapped).expect("restored run");
        reference::close_enough(
            &restored.layer,
            &clean.single.layer,
            IDENTITY_ABS_TOL,
            IDENTITY_REL_TOL,
        )
        .expect("restoring the remap must heal the equality");
        assert_eq!(restored.engram.as_ref(), clean.ep.engram.as_ref());
    }

    /// Layer 1 reads layer 1's tensors: its experts are not layer 0's, and the
    /// values it loads are the checkpoint's, through the shard plan.
    #[test]
    fn layer_one_reads_its_own_experts_and_not_layer_zeros() {
        let fixture = fixture();
        let shape = &fixture.shape;
        let shard = fixture.shard(3).expect("shard");
        let layer0 = read_rank_weights(&fixture, &shard, 0).expect("layer 0 weights");
        let layer1 = read_rank_weights(&fixture, &shard, 1).expect("layer 1 weights");
        assert_eq!(layer0.experts.len(), shape.experts_per_rank());
        assert_eq!(layer1.experts.len(), shape.experts_per_rank());
        let expert = 3 * shape.experts_per_rank();
        assert_ne!(
            layer0.experts[&expert].w1, layer1.experts[&expert].w1,
            "the two layers' expert weights are identical, so a layer mix-up would be invisible"
        );
        assert_eq!(
            layer1.experts[&expert].w1,
            fixture.layer1.weights.experts[&expert].w1,
            "rank 3's layer-1 expert is not the checkpoint's layer-1 slice"
        );
        let engram = layer1.engram.expect("layer 1 has Engram rank state");
        assert_eq!(engram.state.residency.enp, shape.ranks);
        assert_eq!(engram.state.slice.rank, 3);
        assert_eq!(engram.state.slice.row_start, 3 * 1_024);
        assert!(layer0.engram.is_none(), "layer 0 must not build Engram state");
    }

    /// The layer-1 single-rank path is deterministic and pinned.
    ///
    /// Not "byte identical to today": layer 1 never ran before. The "today"
    /// claim is layer 0's pinned digest, in `ep_layer0::tests`, which this
    /// change must leave green -- and the layer-1 path is the same function with
    /// a different `layer` index and the hook enabled.
    #[test]
    fn the_single_rank_layer_one_path_is_deterministic() {
        let fixture = fixture();
        let single = single_rank_layer(&fixture, 1).expect("layer 1");
        let digest = layer1_digest(&single);
        eprintln!("layer-1 single-rank sha256 = {digest}");
        assert_eq!(
            digest, LAYER1_DIGEST,
            "the layer-1 single-rank path's bytes changed; if deliberate, update the pinned digest \
             in this test and say why in the commit"
        );
        let again = single_rank_layer(&fixture, 1).expect("layer 1, second run");
        assert_eq!(
            layer1_digest(&again),
            digest,
            "the layer-1 single-rank path is not deterministic"
        );
    }

    /// The fixture's reduced tables carry the checkpoint's padding shape: the
    /// same remainders modulo 256, the same 232 + 214 rows on rank 7, and the
    /// same 264-byte row across two tensors.
    #[test]
    fn the_fixture_reproduces_the_checkpoints_padding_shape() {
        let fixture = fixture();
        for (index, layer) in et::LAYERS.iter().enumerate() {
            let table = fixture.layer1.table(*layer).expect("table");
            assert_eq!(table.master_rows, FIXTURE_TABLE_ROWS[index]);
            assert_eq!(table.weight.len(), table.master_rows * 256);
            assert_eq!(table.scale.len(), table.master_rows * 8);
            let table = EngramTable::new(table.master_rows, 8).expect("table");
            assert_eq!(table.padded_rows(), 8_192, "layer {layer}");
            assert_eq!(table.rows_per_rank(), 1_024);
            let want = if *layer == 1 { 232 } else { 214 };
            assert_eq!(table.padding_rows(), want, "layer {layer}");
            assert_eq!(table.real_rows(7).expect("rank 7"), 1_024 - want);
            for rank in 0..7 {
                assert_eq!(table.real_rows(rank).expect("full rank"), 1_024);
                assert_eq!(table.padding_locals(rank).expect("padding").len(), 0);
            }
        }
    }

    /// The real checkpoint's table specs: the pinned row counts and the real row
    /// layout. Row counts are `config.json`'s `engram_num_embeddings`; the row
    /// bytes are the weight tensor's 256 and the scale tensor's 8.
    fn real_specs() -> Vec<EngramTableSpec> {
        vec![
            EngramTableSpec {
                layer: 1,
                master_rows: 384_006_168,
                weight_row_bytes: 256,
                scale_row_bytes: 8,
            },
            EngramTableSpec {
                layer: 14,
                master_rows: 384_016_682,
                weight_row_bytes: 256,
                scale_row_bytes: 8,
            },
        ]
    }
}
