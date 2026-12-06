//! Opt-in checkpoint proof of the original Engram lifecycle.

use crate::native_engram::{Checkpoint, Runtime, ENTRIES, RANKS, ROW_BYTES, SF_BYTES};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub(crate) fn run(args: &[String], device: bool) -> ExitCode {
    match report(args, device) {
        Ok(result) => {
            println!("{result}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("native Engram: {error}");
            ExitCode::FAILURE
        }
    }
}

fn report(args: &[String], device: bool) -> Result<Value, String> {
    let arg = |name| crate::flag(args, name).ok_or_else(|| format!("missing {name}"));
    let directory = PathBuf::from(arg("--dir")?);
    let capacity: usize = arg("--capacity")?
        .parse()
        .map_err(|_| "invalid --capacity")?;
    let checkpoint = Checkpoint::open(&directory)?;
    let budget = checkpoint.budget(capacity)?;
    if !device {
        let mut checkpoint_spans = Vec::new();
        if args.iter().any(|arg| arg == "--verify-spans") {
            for (layer, &layer_id) in crate::engram_tables::LAYERS.iter().enumerate() {
                for rank in 0..RANKS {
                    let range = checkpoint.rank_rows(layer, rank)?;
                    let mut hashes = Vec::new();
                    for row in [range.start, range.end - 1] {
                        let mut weight = [0; ROW_BYTES];
                        let mut scale = [0; SF_BYTES];
                        checkpoint.read_row(layer, row, &mut weight, &mut scale)?;
                        hashes.push(json!({
                            "row": row,
                            "weight_sum": weight.iter().map(|&byte| u64::from(byte)).sum::<u64>(),
                            "scale_exponents": scale
                        }));
                    }
                    checkpoint_spans.push(json!({
                        "layer": layer_id, "rank": rank,
                        "start": range.start, "end_exclusive": range.end, "boundary_reads": hashes
                    }));
                }
            }
        }
        return Ok(json!({
            "state": "PINNED_ENGRAM_CHECKPOINT_PLAN",
            "ranks": RANKS,
            "capacity": capacity,
            "rows": checkpoint.rows(),
            "host_backing_bytes_per_rank": budget.storage,
            "host_staging_bytes_per_rank": budget.host_staging,
            "device_resident_bytes_per_rank": budget.gpu_resident,
            "device_staging_bytes_per_rank": budget.gpu_staging,
            "checkpoint_spans": checkpoint_spans,
            "formal_paired_blocks": 0
        }));
    }

    let rank: usize = std::env::var("DS41F_RANK")
        .map_err(|_| "missing DS41F_RANK")?
        .parse()
        .map_err(|_| "invalid DS41F_RANK")?;
    if rank >= RANKS {
        return Err(format!("rank {rank} is outside the eight-device node"));
    }
    let rendezvous = PathBuf::from(arg("--rendezvous")?);
    let ep = PathBuf::from(arg("--deep-ep")?);
    let nccl = PathBuf::from(arg("--nccl")?);
    if !rendezvous.is_dir() || !ep.is_dir() || !nccl.is_dir() {
        return Err(
            "Engram needs existing rendezvous, pinned DeepEP and pinned NCCL directories".into(),
        );
    }
    let abi_path = arg("--abi")?;
    let runtime = Runtime::load(Path::new(&abi_path))?;
    let mut resident = runtime.initialize(&checkpoint, rank, capacity, &rendezvous, &ep, &nccl)?;
    let checked = (|| {
        let mut checked_weight_bytes = 0;
        let mut checked_scale_words = 0;
        for tokens in [1, 7, 16] {
            let mut indices =
                Vec::with_capacity(crate::engram_tables::LAYERS.len() * tokens * ENTRIES);
            for layer in 0..crate::engram_tables::LAYERS.len() {
                for index in 0..tokens * ENTRIES {
                    let peer = (rank + index + tokens) % RANKS;
                    let span = checkpoint.rank_rows(layer, peer)?;
                    // Include the true first and last rows of each rank's partition.
                    let offset = match (index / RANKS) % 3 {
                        0 => 0,
                        1 => span.len() - 1,
                        _ => (index * 1297 + 31) % span.len(),
                    };
                    indices.push((span.start + offset) as i32);
                }
            }
            let fetched = resident.fetch_readback(tokens, &indices)?;
            for (layer, layer_rows) in indices.chunks_exact(tokens * ENTRIES).enumerate() {
                for (index, &row) in layer_rows.iter().enumerate() {
                    let mut weight = [0; ROW_BYTES];
                    let mut scale = [0; SF_BYTES];
                    checkpoint.read_row(layer, row as usize, &mut weight, &mut scale)?;
                    let offset = index * ROW_BYTES;
                    if fetched.weights[layer][offset..offset + ROW_BYTES] != weight {
                        return Err(format!(
                            "Engram layer {layer}, checkpoint row {row}: FP8 mismatch"
                        ));
                    }
                    let token = index / ENTRIES;
                    let entry = index % ENTRIES;
                    let packs = SF_BYTES / size_of::<i32>();
                    for pack in 0..packs {
                        let column = (layer * ENTRIES + entry) * packs + pack;
                        let offset = (column * fetched.scale_columns + token) * size_of::<i32>();
                        let byte = pack * size_of::<i32>();
                        if fetched.scales[offset..offset + size_of::<i32>()]
                            != scale[byte..byte + size_of::<i32>()]
                        {
                            return Err(format!(
                                "Engram layer {layer}, checkpoint row {row}: packed scale mismatch"
                            ));
                        }
                        checked_scale_words += 1;
                    }
                    checked_weight_bytes += ROW_BYTES;
                }
            }
        }
        Ok((checked_weight_bytes, checked_scale_words))
    })();
    let closed = resident.close();
    let (checked_weight_bytes, checked_scale_words) = checked?;
    closed?;
    Ok(json!({
        "state": "PINNED_ENGRAM_CHECKPOINT_BYTES_EXACT",
        "rank": rank,
        "capacity": capacity,
        "checked_weight_bytes": checked_weight_bytes,
        "checked_scale_words": checked_scale_words,
        "closed": true,
        "formal_paired_blocks": 0
    }))
}
