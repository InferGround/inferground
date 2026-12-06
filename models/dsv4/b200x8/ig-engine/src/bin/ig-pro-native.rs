//! Direct Pro checkpoint plan, byte-read and resident-upload qualification.
//! This binary does not claim model forward or performance qualification.

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = run() {
        eprintln!("ig-pro-native: {error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("ig-pro-native requires Linux");
    std::process::exit(1);
}

#[cfg(target_os = "linux")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use ig_engine::{ProCheckpoint, ProRank};
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::Arc;

    fn value(
        args: &[String],
        at: &mut usize,
        key: &str,
    ) -> Result<String, Box<dyn std::error::Error>> {
        *at += 1;
        args.get(*at)
            .cloned()
            .ok_or_else(|| format!("{key} needs a value").into())
    }
    fn fingerprint(bytes: &[u8]) -> String {
        let mut hash = 14695981039346656037u64;
        for byte in bytes {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(1099511628211);
        }
        format!("{hash:016x}")
    }
    let mut checkpoint = std::env::var_os("IG_PRO_CHECKPOINT").map(PathBuf::from);
    let mut rank = 0usize;
    let mut world = 8usize;
    let mut device = None;
    let mut layers: Option<Vec<usize>> = None;
    let mut load = false;
    let mut host_check = false;
    let mut load_threads = 4usize;
    let mut reads = Vec::new();
    let mut uploads = Vec::new();
    let mut reserve_gib = 16u64;
    let mut report = None;
    let mut ready_dir: Option<PathBuf> = None;
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut at = 0;
    while at < args.len() {
        let key = args[at].as_str();
        match key {
            "--checkpoint" => checkpoint = Some(value(&args, &mut at, key)?.into()),
            "--rank" => rank = value(&args, &mut at, key)?.parse()?,
            "--world" => world = value(&args, &mut at, key)?.parse()?,
            "--device" => device = Some(value(&args, &mut at, key)?.parse::<i32>()?),
            "--layers" => {
                layers = Some(
                    value(&args, &mut at, key)?
                        .split(',')
                        .map(str::parse)
                        .collect::<Result<Vec<_>, _>>()?,
                )
            }
            "--read-check" => reads.push(value(&args, &mut at, key)?),
            "--upload-check" => uploads.push(value(&args, &mut at, key)?),
            "--load" => load = true,
            "--host-prefetch-check" => host_check = true,
            "--load-threads" => load_threads = value(&args, &mut at, key)?.parse()?,
            "--plan" => {}
            "--reserve-gib" => reserve_gib = value(&args, &mut at, key)?.parse()?,
            "--report" => report = Some(PathBuf::from(value(&args, &mut at, key)?)),
            "--ready-dir" => ready_dir = Some(PathBuf::from(value(&args, &mut at, key)?)),
            "--help" | "-h" => {
                println!(
                    "usage: ig-pro-native --checkpoint DIR (or IG_PRO_CHECKPOINT) [--rank R --world 8] [--layers 0,60] \
                    [--plan] [--read-check NAME] [--upload-check NAME] [--load] \
                    [--device D] [--reserve-gib N] [--report FILE]"
                );
                return Ok(());
            }
            _ => return Err(format!("unknown argument {key}").into()),
        }
        at += 1;
    }
    if host_check && (load || device.is_some() || !uploads.is_empty() || !reads.is_empty()) {
        return Err(
            "CPU host-prefetch-check cannot request device, upload, read-check or load".into(),
        );
    }
    let checkpoint = checkpoint.ok_or("--checkpoint DIR (or IG_PRO_CHECKPOINT) is required")?;
    let rank = ProRank::new(rank, world)?;
    let source = Arc::new(ProCheckpoint::open(&checkpoint)?);
    if host_check {
        let layers = layers
            .as_deref()
            .ok_or("CPU host-prefetch-check needs explicit layers")?;
        let proof = source.host_prefetch_check(rank, layers, load_threads)?;
        if let Some(report) = report {
            std::fs::write(report, serde_json::to_string_pretty(&proof)? + "\n")?;
        }
        println!("{}", serde_json::to_string(&proof)?);
        return Ok(());
    }
    let plan = source.plan(rank, layers.as_deref())?;
    let mut output = json!({"phase":"pro-native-loader", "checkpoint":checkpoint,
        "rank":rank.rank(), "world":world, "tensor_count":source.tensor_count(),
        "selected_tensor_count":plan.tensors.len(), "source_bytes":plan.source_bytes,
        "planned_device_bytes":plan.device_bytes, "layers":layers,
        "first_expert":rank.first_expert(), "end_expert":rank.end_expert(),
        "mtp_loaded":false, "gpu_used":false, "forward_qualified":false,
        "reads":[], "uploads":[]});
    let mut read_proofs = Vec::new();
    for name in reads {
        let host = source.read(rank, &name)?;
        let scale = host.scale_bytes();
        read_proofs.push(json!({"name":name,"weight_bytes":host.weight_bytes().len(),
            "weight_fnv1a64":fingerprint(host.weight_bytes()),"packed_scale_bytes":scale.len(),
            "packed_scale_fnv1a64":fingerprint(&scale)}));
    }
    output["reads"] = json!(read_proofs);
    if load || !uploads.is_empty() {
        let selected_device = device.unwrap_or(rank.rank() as i32);
        ig_kernels::set_device(selected_device)?;
        output["gpu_used"] = json!(true);
        output["device"] = json!(selected_device);
        let mut proofs = Vec::new();
        for name in uploads {
            let host = source.read(rank, &name)?;
            let gpu = host.upload()?;
            gpu.verify(&host)?;
            proofs.push(json!({"name":name,"weight_bytes":gpu.weight.bytes(),
                "packed_scale_bytes":gpu.scales.as_ref().map_or(0, |b| b.bytes()),
                "byte_exact_roundtrip":true,"pinned":gpu.weight.is_pinned()}));
        }
        output["uploads"] = json!(proofs);
        if load {
            let reserve = reserve_gib
                .checked_mul(1u64 << 30)
                .ok_or("reserve bytes overflow")?;
            let weights = source.load_rank(rank, layers.as_deref(), reserve)?;
            let (free, total) = ig_kernels::mem_info(selected_device)?;
            if let Some(directory) = &ready_dir {
                std::fs::create_dir_all(directory)?;
                std::fs::write(
                    directory.join(format!("rank-{}.ready", rank.rank())),
                    weights.uploaded_bytes.to_string(),
                )?;
                let start = std::time::Instant::now();
                while !(0..world).all(|r| directory.join(format!("rank-{r}.ready")).is_file()) {
                    if start.elapsed().as_secs() > 900 {
                        return Err("Pro resident group rendezvous timed out".into());
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                output["all_ranks_resident_together"] = json!(true);
            }
            output["resident"] = json!({"weight_bytes":weights.uploaded_bytes,
                "dense_tensor_count":weights.dense.len(),"expert_layers":weights.experts.len(),
                "free_after_bytes":free,"total_hbm_bytes":total,"reserve_bytes":reserve,
                "pinned_weight_bytes":0});
            // No kernels consume these weights yet. All H2D calls completed
            // before return, so normal owned-buffer destruction is sufficient.
        }
    }
    output["verdict"] = json!("LOADER_PASS");
    let text = serde_json::to_string_pretty(&output)? + "\n";
    if let Some(report) = report {
        std::fs::write(report, &text)?;
    }
    println!("{}", serde_json::to_string(&output)?);
    Ok(())
}
