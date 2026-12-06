//! Offline EP shard verification: the numbers, the tiling, and sampled bytes.
//!
//! Runs against a checkpoint directory and prints one JSON object. Nothing here
//! touches a device: the work is header parsing, byte-range arithmetic, and reads
//! of exactly the ranges the shard plan claims.
//!
//! The output is meant to be compared against an independent implementation of
//! the same offsets (see the sibling check in the stage report): two routes
//! agreeing on the bytes of a sample is the evidence that the plan addresses the
//! tensor it says it addresses.
//!
//! Usage:
//!   ep-shard-check --dir /path/to/checkpoint
//!                  [--ep-size 8] [--n-routed 384] [--n-routed-mtp 128]
//!                  [--n-extra 0] [--n-extra-mtp 0] [--layers 40] [--mtp 3]
//!                  [--engram-partitions 8] [--hbm-bytes 192292798464]
//!                  [--samples 0]
//!
//! `--samples N` reads N local experts per block per rank (one family each) and
//! reports the digest of the claimed range, of the range re-derived from the
//! shard layout, and of a deliberately shifted range: a plan that seeks to the
//! wrong place fails the first two and a check that cannot tell positions apart
//! fails the third.

use std::path::{Path, PathBuf};

use ds41f_weights::engram_shard::{self, EngramTableSpec};
use ds41f_weights::ep_shard::{self, Block, EpGeometry, ExpertFamily, RankShard};
use ds41f_weights::plan::{self, Spec};
use serde_json::{json, Map, Value};

/// 183,359 MiB, the B200's HBM as `nvidia-smi --query-gpu=memory.total` reports
/// it (179.1 GiB).
const DEFAULT_HBM_BYTES: u64 = 192_292_798_464;

struct Args {
    dir: PathBuf,
    ep_size: usize,
    n_routed: usize,
    n_routed_mtp: usize,
    n_extra: usize,
    n_extra_mtp: usize,
    layers: usize,
    mtp: usize,
    engram_partitions: usize,
    hbm_bytes: u64,
    samples: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            dir: PathBuf::new(),
            ep_size: 8,
            n_routed: 384,
            n_routed_mtp: 128,
            n_extra: 0,
            n_extra_mtp: 0,
            layers: 40,
            mtp: 3,
            engram_partitions: 8,
            hbm_bytes: DEFAULT_HBM_BYTES,
            samples: 0,
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut rest = std::env::args().skip(1);
    while let Some(flag) = rest.next() {
        let mut value = || rest.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--dir" => args.dir = PathBuf::from(value()?),
            "--ep-size" => args.ep_size = value()?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--n-routed" => args.n_routed = value()?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--n-routed-mtp" => {
                args.n_routed_mtp = value()?.parse().map_err(|e| format!("{flag}: {e}"))?
            }
            "--n-extra" => args.n_extra = value()?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--n-extra-mtp" => {
                args.n_extra_mtp = value()?.parse().map_err(|e| format!("{flag}: {e}"))?
            }
            "--layers" => args.layers = value()?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--mtp" => args.mtp = value()?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--engram-partitions" => {
                args.engram_partitions = value()?.parse().map_err(|e| format!("{flag}: {e}"))?
            }
            "--hbm-bytes" => args.hbm_bytes = value()?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--samples" => args.samples = value()?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "-h" | "--help" => {
                return Err("usage: ep-shard-check --dir <DIR> [--ep-size N] [--samples N]".into())
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if args.dir.as_os_str().is_empty() {
        return Err("--dir is required".to_string());
    }
    Ok(args)
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn digest_json(digest: &ep_shard::Digest) -> Value {
    json!({
        "len": digest.len,
        "fnv1a": format!("0x{:016x}", digest.fnv1a),
        "sum": format!("0x{:016x}", digest.sum),
        "head": hex(&digest.head),
        "tail": hex(&digest.tail),
    })
}

fn main() {
    if let Err(error) = run() {
        eprintln!("ep-shard-check: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let spec = Spec::for_layout(args.layers, args.mtp);
    let geometry = EpGeometry::new(
        args.ep_size,
        args.n_routed,
        args.n_routed_mtp,
        args.n_extra,
        args.n_extra_mtp,
    )?;
    let dir = args.dir.as_path();
    let plan = plan::build_plan(dir, &spec)?;
    plan.validate().map_err(|issues| issues.join("; "))?;

    let mut out = Map::new();
    out.insert("dir".into(), json!(dir.display().to_string()));
    out.insert("ep_size".into(), json!(geometry.ep_size));
    out.insert(
        "geometry".into(),
        json!({
            "n_routed": geometry.n_routed,
            "n_routed_mtp": geometry.n_routed_mtp,
            "n_extra": geometry.n_extra,
            "n_extra_mtp": geometry.n_extra_mtp,
            "per_rank_text": geometry.per_rank(Block::Text(0))?,
            "per_rank_mtp": geometry.per_rank(Block::Mtp(0))?,
        }),
    );

    // ---- every tensor the config implies, resolved to bytes ---------------
    let report = ep_shard::tile(&plan, &spec, &geometry)?;
    out.insert(
        "tiling".into(),
        json!({
            "total_expert_bytes": report.total_expert_bytes,
            "ranks_expert_bytes": report.ranks_expert_bytes,
            "redundant_bytes": report.redundant_bytes,
            "overlapping_ranges": report.overlapping_ranges,
            "per_rank_expert_bytes": report.per_rank_expert_bytes,
            "problems": report.problems,
            "pass": report.pass(),
        }),
    );
    let mut blocks = Vec::new();
    for tiling in &report.blocks {
        blocks.push(json!({
            "block": tiling.block.label(),
            "experts": tiling.experts,
            "experts_per_rank": tiling.per_rank,
            "bytes": tiling.bytes,
            "per_expert_bytes": tiling.per_expert_bytes.iter().copied().collect::<Vec<_>>(),
            "families": tiling.families.iter().map(|(family, count)| {
                (family.label().to_string(), json!(count))
            }).collect::<Map<String, Value>>(),
        }));
    }
    out.insert("blocks".into(), Value::Array(blocks));

    // ---- Engram tables: the row split, not the table over the width --------
    // `engram_parallel_size` shards these tables on a padded row range
    // (`engram_parameters.py:26-31`), so a rank's share is a whole number of
    // rows and the eight shares plus the alignment rows are the table exactly.
    // Dividing the table's bytes by the width gives a different number when the
    // padding is not zero, and that number is not a row boundary.
    let enp = args.engram_partitions.max(1);
    let engram_specs = EngramTableSpec::from_items(plan.items.iter())?;
    let mut engram_tables = Vec::new();
    let mut engram_master = 0usize;
    let mut engram_padded = 0usize;
    let mut engram_slot_bytes = vec![0usize; enp];
    for spec in &engram_specs {
        let table = engram_shard::EngramTable::new(spec.master_rows, enp)?;
        let tiling = engram_shard::tile(&table, spec.row_bytes());
        engram_master += tiling.master_bytes;
        engram_padded += tiling.padded_bytes;
        for share in &tiling.shares {
            engram_slot_bytes[share.rank] += share.slot_bytes;
        }
        engram_tables.push(json!({
            "layer": spec.layer,
            "master_rows": tiling.master_rows,
            "alignment": tiling.alignment,
            "padded_rows": tiling.padded_rows,
            "rows_per_rank": tiling.rows_per_rank,
            "row_bytes": tiling.row_bytes,
            "master_bytes": tiling.master_bytes,
            "padded_bytes": tiling.padded_bytes,
            "padding_rows": tiling.padded_rows - tiling.master_rows,
            "padding_bytes": tiling.padding_bytes,
            "mean_bytes": tiling.mean_bytes(),
            "shares": tiling.shares.iter().map(|share| json!({
                "rank": share.rank,
                "row_start": share.row_start,
                "real_rows": share.real_rows,
                "padding_rows": share.padding_rows,
                "real_bytes": share.real_bytes,
                "padding_bytes": share.padding_bytes,
                "slot_bytes": share.slot_bytes,
            })).collect::<Vec<_>>(),
            "problems": tiling.problems,
            "pass": tiling.pass(),
        }));
    }
    let slot_bytes_total: usize = engram_slot_bytes.iter().sum();
    out.insert(
        "engram".into(),
        json!({
            "enp": enp,
            "tables": engram_tables,
            "master_bytes": engram_master,
            "padded_bytes": engram_padded,
            "padding_bytes": engram_padded - engram_master,
            "mean_bytes": engram_master / enp,
            "per_rank_slot_bytes": engram_slot_bytes,
            "slot_bytes_total": slot_bytes_total,
            "reconciles": slot_bytes_total == engram_padded,
        }),
    );

    // ---- the shards themselves: does each payload tile exactly? -----------
    let mut shard_paths: Vec<&Path> = plan.items.iter().map(|item| item.shard.as_path()).collect();
    shard_paths.sort_unstable();
    shard_paths.dedup();
    let mut shard_tensors = 0usize;
    let mut shard_payload = 0u64;
    let mut shard_files = 0u64;
    let mut shard_problems: Vec<String> = Vec::new();
    for path in &shard_paths {
        match ep_shard::check_shard(path) {
            Ok(check) => {
                shard_tensors += check.tensors;
                shard_payload += check.payload_bytes;
                shard_files += check.file_bytes;
            }
            Err(error) => shard_problems.push(error),
        }
    }
    out.insert(
        "shards".into(),
        json!({
            "count": shard_paths.len(),
            "tensors": shard_tensors,
            "payload_bytes": shard_payload,
            "file_bytes": shard_files,
            "problems": shard_problems,
        }),
    );

    // ---- the directory size the checkpoint is quoted at -------------------
    let mut dir_bytes = 0u64;
    let mut dir_files = 0usize;
    for entry in std::fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| format!("read {}: {e}", dir.display()))?;
        if entry.file_type().map_err(|e| format!("stat: {e}"))?.is_file() {
            dir_bytes += entry.metadata().map_err(|e| format!("stat: {e}"))?.len();
            dir_files += 1;
        }
    }
    out.insert("dir_bytes".into(), json!(dir_bytes));
    out.insert("dir_files".into(), json!(dir_files));

    // ---- per-rank plan, accounting, and (optionally) sampled bytes --------
    let mut ranks = Vec::new();
    let mut samples = Vec::new();
    for rank in 0..geometry.ep_size {
        let shard = ep_shard::build(&plan, &geometry, rank)?;
        let accounting = shard.accounting(args.hbm_bytes, args.engram_partitions)?;
        ranks.push(accounting_json(&accounting));
        if args.samples == 0 {
            continue;
        }
        for block in candidate_blocks(&geometry, args.layers, args.mtp) {
            let slots = shard.block_slots(block)?;
            for slot in slots.iter().take(args.samples) {
                for family in [ExpertFamily::W1Weight, ExpertFamily::W2Scale] {
                    samples.push(sample_json(&shard, block, slot.local.slot, family)?);
                }
            }
        }
        // One MTP weight as well: the blocks with 128 experts are the ones a
        // 384-only shard plan would silently drop.
        if args.mtp > 0 {
            if let Some(slot) = shard.block_slots(Block::Mtp(0))?.first() {
                samples.push(sample_json(&shard, Block::Mtp(0), slot.local.slot, ExpertFamily::W3Weight)?);
            }
        }
    }
    out.insert("ranks".into(), Value::Array(ranks));
    out.insert("samples".into(), Value::Array(samples));

    println!("{}", Value::Object(out));
    Ok(())
}

fn candidate_blocks(geometry: &EpGeometry, layers: usize, mtp: usize) -> Vec<Block> {
    let mut blocks = Vec::new();
    if layers > 0 {
        blocks.push(Block::Text(0));
    }
    if mtp > 0 && geometry.n_routed_mtp > 0 {
        blocks.push(Block::Mtp(0));
    }
    blocks
}

fn accounting_json(accounting: &ep_shard::Accounting) -> Value {
    json!({
        "rank": accounting.rank,
        "replicated_bytes": accounting.replicated_bytes,
        "local_expert_bytes": accounting.local_expert_bytes,
        "engram_table_bytes": accounting.engram_table_bytes,
        "engram_partitions": accounting.engram_partitions,
        "engram_resident_bytes": accounting.engram_resident_bytes,
        "engram_slot_rows": accounting.engram_slot_rows,
        "engram_padding_rows": accounting.engram_padding_rows,
        "resident_bytes": accounting.resident_bytes,
        "resident_gib": accounting.resident_gib(),
        "hbm_bytes": accounting.hbm_bytes,
        "headroom_bytes": accounting.headroom_bytes,
        "headroom_gib": accounting.headroom_gib(),
        "fits": accounting.fits(),
    })
}

fn sample_json(
    shard: &RankShard,
    block: Block,
    slot: usize,
    family: ExpertFamily,
) -> Result<Value, String> {
    let slots = shard.block_slots(block)?;
    let local = slots
        .iter()
        .find(|local| local.local.slot == slot)
        .ok_or_else(|| format!("{} has no slot {slot}", block.label()))?;
    let entry = local.entry(family)?;
    let claimed = entry.absolute_range();
    let derived = ep_shard::derive_range(&entry.item.shard, entry.hf_name())?;
    let bytes = ep_shard::read_range(&entry.item.shard, claimed)?;
    let digest = ep_shard::digest(&bytes);

    // A deliberately wrong range: a check that cannot tell two positions apart
    // would report the same digest and must be considered broken.
    let delta: i64 = if claimed.1 + 4096 <= derived.shard.file_bytes { 4096 } else { -4096 };
    let shifted = ((claimed.0 as i64 + delta) as u64, (claimed.1 as i64 + delta) as u64);
    let shifted_digest = ep_shard::digest(&ep_shard::read_range(&entry.item.shard, shifted)?);

    Ok(json!({
        "rank": shard.rank(),
        "block": block.label(),
        "slot": slot,
        "expert": local.local.logical,
        "name": entry.hf_name(),
        "shard": entry.item.shard.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
        "claimed": [claimed.0, claimed.1],
        "derived": [derived.range.0, derived.range.1],
        "derived_matches": derived.range == claimed,
        "shard_tensors": derived.shard.tensors,
        "shard_payload_bytes": derived.shard.payload_bytes,
        "shard_file_bytes": derived.shard.file_bytes,
        "digest": digest_json(&digest),
        "shift_delta": delta,
        "shifted_fnv1a": format!("0x{:016x}", shifted_digest.fnv1a),
        "shift_detected": shifted_digest.fnv1a != digest.fnv1a,
    }))
}
