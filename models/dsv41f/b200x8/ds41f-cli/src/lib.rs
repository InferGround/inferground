//! ig-cli-v41f entry point.
//!
//! Subsystem rules: Rust crates call the C++ shim only through the C ABI in ds41f-shim/csrc/d41f_abi.h (POD types and opaque handles, an explicit stream on every call, errors as an int32 code plus a thread-local message, no exceptions across it).
//!
//! Subcommands:
//!   (none)            print the backend smoke line
//!   plan --dir DIR    build and validate the checkpoint load plan
//!   weight-audit --dir DIR [--json PATH]  header-only weight audit
//!   slice-check --dir DIR [--layer N] [--experts N] [--json PATH]
//!                                         real-slice loader check
//!   moe-layout-check --dir DIR [--layer N] [--expert N] [--json PATH]
//!                                         mega-MoE scale-factor layout check
//!   ref-layer0 --dir DIR --out DIR         O0 reference for text layer 0
//!   ref-layer0-diff --a DIR --b DIR        compare two ref-layer0 tap sets
//!   layer0 --dir DIR --out DIR             text layer 0 through the d41f ABI
//!   layer0 --dir DIR --check-abi           descriptor gates for every entry (no device)
//!   layer0 --dir DIR --plan                the whole step list and its capability (no device)
//!   layer0-diff --a DIR --b DIR            compare an O0 tap set with an ABI tap set
//!   logits-diff --a FILE --b FILE [--shape N,V] [--json PATH] [--a-row N] [--b-row N]
//!                                          compare two f32 logit files (the logits gate)
//!   vision-geom --width W --height H       image geometry planner dump
//!   vision --dir DIR --out DIR [--run]     ViT tower through the d41f ABI
//!   vision --dir DIR --plan                the tower step table (no device)
//!   vision --dir DIR --check-abi           descriptor gates for the vision entries
//!   vision-diff --a DIR --b DIR            compare two vision tap sets
//!   ep-layer0 [--ranks N] [--tokens N] [--hidden N] [--inter N] [--seed N]
//!             [--json PATH] [--red-proof] [--walk]
//!                                          text layer 0 through the EP path on the
//!                                          file-mapped host transport;
//!                                          --walk runs layers 0..3, including the
//!                                          first cross-layer consumer

mod allocpool;
mod attncheck;
mod audit;
mod bench;
mod engram_resident;
mod engram_tables;
mod engram_token_map;
mod expert_replace;
mod kv_arena;
mod native_engram;
mod native_engram_gate;
mod native_token_embedding;
mod native_index_weight_cast;
mod native_prefill_projection;
mod native_engram_probe;
mod ep_layer0;
mod kvshare;
mod cudamem;
mod lanewarm;
mod copygate;
mod copystage;
mod decode40;
mod decbuf;
mod decolane;
mod einsum_probe;
mod gemmcheck;
mod mhc_layout_probe;
mod rope_base_probe;
mod rope_yarn_probe;
mod kv_rsqrt_probe;
mod compress_prefill_probe;
mod head_output_probe;
mod graphprobe;
mod layer0;
mod logits;
mod model40;
mod moe_oracle;
mod prefillgraph;
mod proctime;
mod ref_layer0;
mod steptime;
mod streamaudit;
mod syncgate;
mod tapio;
mod vision;

use std::path::PathBuf;
use std::process::ExitCode;

fn usage() -> String {
    "usage: ig-cli-v41f [plan --dir DIR [--layers N]] | [weight-audit --dir DIR [--json PATH]]\n\
     | [slice-check --dir DIR [--layer N] [--experts N] [--json PATH]]\n\
     | [moe-layout-check --dir DIR [--layer N] [--expert N] [--num-experts N] [--topk N]\n\
     |                   [--ranks N] [--max-tokens N] [--mma TYPE] [--tokens N,N,..] [--json PATH]]\n\
     | [ref-layer0 --dir DIR --out DIR [--n 16] [--seed N]] | [ref-layer0-diff --a DIR --b DIR]\n\
     | [layer0 --dir DIR --out DIR [--n 16] [--seed N]] | [layer0 --dir DIR --check-abi]\n\
     | [layer0 --dir DIR --plan [--n 16]]\n\
     | [model40 --dir DIR --plan | --out DIR --run [--n 16] [--token-ids FILE | --token-id-rule SEED]\n\
     |          [--ep WORLD]]\n\
     | [model40 --dir DIR --out DIR --decode [--prefill P] [--ep WORLD]]\n\
     | [model40 --dir DIR --out DIR --decode --gen G [--replay IDS] [--ep WORLD]]\n\
     | [model40 --dir DIR --bench [--n 16] [--layers N] [--warmup W] [--repeats R]\n\
     |          [--token-ids FILE | --token-id-rule SEED] [--ep WORLD]\n\
     |          [--json PATH] [--keep-taps] [--out DIR]]\n\
     | [native-engram-plan --dir DIR --capacity 16|1024 [--verify-spans]]\n\
     | [native-engram-probe --dir DIR --capacity 16|1024 --abi FILE --rendezvous DIR\n\
     |                      --deep-ep DIR --nccl DIR]\n\
     | [index-chunk-probe --ratio 1|2 --rows N --caps C[,C...] [--probe-step ROWS] [--seed S]\n\
     |                    --out NEW_DIR]\n\
     | [long-dispatch-corpus --seed S [--longs N] [--shorts N] [--max-long TOKENS] --out FILE\n\
     |                       | --check FILE [--trials T]]\n\
     | [copy-gate --out DIR]\n\
     | [layer0-diff --a DIR --b DIR]\n\
     | [ep-layer0 [--ranks N] [--tokens N] [--hidden N] [--inter N] [--seed N]\n\
     |           [--json PATH] [--red-proof] [--walk]]]\n\
     | [logits-diff --a FILE --b FILE [--shape N,V] [--json PATH] [--a-row N] [--b-row N]]\n\
     | [vision-geom --width W --height H [--dir DIR] [--patch-size N] [--downsample N]\n\
     |              [--max-n-token N] [--min-pixels N] [--max-wh-ratio N]]\n\
     | [vision --dir DIR --out DIR [--run]] | [vision --dir DIR --plan]\n\
     | [vision --dir DIR --check-abi] | [vision-diff --a DIR --b DIR]"
        .to_string()
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn run_plan(args: &[String]) -> ExitCode {
    let Some(dir) = flag(args, "--dir") else {
        eprintln!("{}", usage());
        return ExitCode::from(2);
    };
    let dir = PathBuf::from(dir);
    let config_path = dir.join("config.json");
    let config_text = std::fs::read_to_string(&config_path).ok();
    let config = config_text
        .as_deref()
        .and_then(|text| ds41f_model::config::ModelConfig::from_json(text).ok());
    let vision_blocks = config_text
        .as_deref()
        .and_then(|text| ds41f_model::config::VisionConfig::from_json(text).ok())
        .map(|vision| vision.num_hidden_layers);

    let layers = match flag(args, "--layers") {
        Some(text) => match text.parse::<usize>() {
            Ok(value) => value,
            Err(_) => {
                eprintln!("--layers must be an unsigned integer, got {text:?}");
                return ExitCode::from(2);
            }
        },
        None => match &config {
            Some(config) => config.num_hidden_layers,
            None => {
                eprintln!("no --layers and cannot read {}", config_path.display());
                return ExitCode::from(2);
            }
        },
    };

    // Without a config the plan can only map names; with one it also knows the
    // conditional layers and the MTP draft depth.
    let spec = match (&config, vision_blocks) {
        (Some(config), Some(blocks)) => match config.plan_spec(blocks).validate() {
            Ok(()) => config.plan_spec(blocks),
            Err(issues) => {
                for issue in issues {
                    eprintln!("config issue: {issue}");
                }
                return ExitCode::FAILURE;
            }
        },
        _ => ds41f_weights::plan::Spec::for_layout(layers, 0),
    };
    let mut spec = spec;
    if flag(args, "--layers").is_some() {
        spec.n_layer = layers;
    }

    let plan = match ds41f_weights::plan::build_plan(&dir, &spec) {
        Ok(plan) => plan,
        Err(err) => {
            eprintln!("PLAN FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!("items: {}", plan.items.len());
    println!("tied: {}", plan.tied.len());
    println!("unmapped: {}", plan.unmapped.len());
    println!("layers: {layers}");
    match plan.total_bytes() {
        Ok(bytes) => println!("bytes: {bytes}"),
        Err(err) => {
            eprintln!("PLAN FAILED: {err}");
            return ExitCode::FAILURE;
        }
    }
    for name in &plan.unmapped {
        println!("unmapped-name: {name}");
    }

    let mut valid = true;
    match plan.validate() {
        Ok(()) => {}
        Err(issues) => {
            valid = false;
            for issue in issues {
                println!("issue: {issue}");
            }
        }
    }

    if config.is_some() {
        println!("expected: {}", spec.expected_names().len());
        match plan.check_expected(&spec) {
            Ok(()) => println!("missing: 0"),
            Err(issues) => {
                valid = false;
                println!("missing: {}", issues.len());
                for issue in issues.iter().take(10) {
                    println!("missing-name: {issue}");
                }
            }
        }
    }

    if valid {
        println!("PLAN OK");
        ExitCode::SUCCESS
    } else {
        println!("PLAN INVALID");
        ExitCode::FAILURE
    }
}

fn number(report: &serde_json::Value, path: &[&str]) -> u64 {
    let mut value = report;
    for key in path {
        value = &value[*key];
    }
    value.as_u64().unwrap_or(0)
}

fn run_weight_audit(args: &[String]) -> ExitCode {
    let Some(dir) = flag(args, "--dir") else {
        eprintln!("{}", usage());
        return ExitCode::from(2);
    };
    let dir = PathBuf::from(dir);
    let json_target = flag(args, "--json");
    let to_stdout = json_target.as_deref() == Some("-");

    let (report, gaps) = match audit::run(&dir) {
        Ok(result) => result,
        Err(err) => {
            eprintln!("AUDIT FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(target) = json_target.as_deref() {
        let text = match serde_json::to_string_pretty(&report) {
            Ok(text) => text,
            Err(err) => {
                eprintln!("cannot serialise audit report: {err}");
                return ExitCode::FAILURE;
            }
        };
        if to_stdout {
            println!("{text}");
        } else if let Err(err) = std::fs::write(target, text) {
            eprintln!("cannot write {target}: {err}");
            return ExitCode::FAILURE;
        }
    }

    let missing_sum = |key: &str| -> u64 {
        report["missing"][key]
            .as_array()
            .map(|entries| {
                entries
                    .iter()
                    .map(|entry| entry["count"].as_u64().unwrap_or(0))
                    .sum::<u64>()
            })
            .unwrap_or(0)
    };
    let summary = format!(
        "checkpoint: {}\n\
         shards: {}  header-tensors: {}  index-entries: {}\n\
         model: {} text layers / {} routed experts / MTP {} ({} experts) / vision {} blocks\n\
         classified: exact={} vision={} passthrough={} unmapped={}\n\
         bytes: total={} text={} mtp={} vision={} global_head={}\n\
         memory: on-disk={} native-fp8-fp4={} bf16={}\n\
         missing: text={} mtp={} vision={} global={}\n\
         mismatches: shape={} dtype={}\n\
         map rules with zero hits: {}\n\
         gaps: {}\n\
         {}",
        dir.display(),
        number(&report, &["checkpoint", "shards"]),
        number(&report, &["checkpoint", "header_tensors"]),
        number(&report, &["checkpoint", "index_entries"]),
        number(&report, &["config", "num_hidden_layers"]),
        number(&report, &["config", "n_routed_experts"]),
        number(&report, &["config", "num_nextn_predict_layers"]),
        number(&report, &["config", "dspark_n_routed"]),
        number(&report, &["config", "vision_layers"]),
        number(&report, &["counts", "exact"]),
        number(&report, &["counts", "vision_mapped"]),
        number(&report, &["counts", "passthrough"]),
        number(&report, &["counts", "unmapped"]),
        number(&report, &["bytes", "total"]),
        number(&report, &["bytes", "text"]),
        number(&report, &["bytes", "mtp"]),
        number(&report, &["bytes", "vision"]),
        number(&report, &["bytes", "global_head"]),
        number(&report, &["memory", "on_disk_bytes"]),
        number(&report, &["memory", "native_fp8_fp4_bytes"]),
        number(&report, &["memory", "materialized_bf16_bytes"]),
        missing_sum("text"),
        missing_sum("mtp"),
        missing_sum("vision"),
        missing_sum("global"),
        number(&report, &["mismatches", "shape"]),
        number(&report, &["mismatches", "dtype"]),
        number(&report, &["rule_usage", "unused_count"]),
        gaps,
        if gaps == 0 { "AUDIT OK" } else { "AUDIT FAIL" },
    );
    if to_stdout {
        eprintln!("{summary}");
    } else {
        println!("{summary}");
    }
    if gaps == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_slice_check(args: &[String]) -> ExitCode {
    let Some(dir) = flag(args, "--dir") else {
        eprintln!("{}", usage());
        return ExitCode::from(2);
    };
    let dir = PathBuf::from(dir);
    let layer = match flag(args, "--layer") {
        Some(text) => match text.parse::<usize>() {
            Ok(value) => value,
            Err(_) => {
                eprintln!("--layer must be an unsigned integer, got {text:?}");
                return ExitCode::from(2);
            }
        },
        None => 0,
    };
    let experts = match flag(args, "--experts") {
        Some(text) => match text.parse::<usize>() {
            Ok(value) => value,
            Err(_) => {
                eprintln!("--experts must be an unsigned integer, got {text:?}");
                return ExitCode::from(2);
            }
        },
        None => 1,
    };
    let report = match ds41f_weights::slice::run(&dir, layer, experts) {
        Ok(report) => report,
        Err(err) => {
            eprintln!("SLICE-CHECK FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Union of check names, in first-seen order, becomes the table's columns.
    let mut names: Vec<&'static str> = Vec::new();
    for row in &report.rows {
        for check in &row.checks {
            if !names.contains(&check.name) {
                names.push(check.name);
            }
        }
    }
    let label_width = report
        .rows
        .iter()
        .map(|row| row.slice.len())
        .chain([5usize])
        .max()
        .unwrap_or(5);
    let check_width = names.iter().map(|name| name.len()).max().unwrap_or(5);

    println!("dsv41f slice-check: layer {layer}, {experts} expert(s)");
    print!("{:<label$}  {:<8} {:<13} {:>12} {:>12}  ", "slice", "dtype", "shape", "in bytes", "after bytes", label = label_width);
    for name in &names {
        print!("{:<width$} ", name, width = check_width);
    }
    println!("verdict");

    let mut failures = 0usize;
    for row in &report.rows {
        print!(
            "{:<label$}  {:<8} {:<13} {:>12} {:>12}  ",
            row.slice,
            ds41f_weights::slice::dtype_name(row.dtype),
            row.shape_text(),
            row.bytes_in,
            row.bytes_after,
            label = label_width
        );
        for name in &names {
            let status = match row.checks.iter().find(|check| check.name == *name) {
                Some(check) if check.pass => "PASS",
                Some(_) => "FAIL",
                None => "-",
            };
            print!("{:<width$} ", status, width = check_width);
        }
        println!("{}", if row.pass() { "PASS" } else { "FAIL" });
        failures += row.checks.iter().filter(|check| !check.pass).count();
    }

    println!();
    println!("invariant detail:");
    for row in &report.rows {
        for check in &row.checks {
            println!(
                "  [{}] {} :: {} :: {}",
                if check.pass { "PASS" } else { "FAIL" },
                row.slice,
                check.name,
                check.detail
            );
        }
    }
    println!();
    println!("byte footprint after transform (native precision, no bf16):");
    let mut total_in = 0usize;
    let mut total_after = 0usize;
    for (category, (bytes_in, bytes_after)) in &report.bytes {
        total_in += bytes_in;
        total_after += bytes_after;
        println!("  {category:<20} {bytes_in:>14} -> {bytes_after:>14}");
    }
    println!("  {:<20} {total_in:>14} -> {total_after:>14}", "subset total");

    if let Some(target) = flag(args, "--json") {
        let rows: Vec<serde_json::Value> = report
            .rows
            .iter()
            .map(|row| {
                let checks: Vec<serde_json::Value> = row
                    .checks
                    .iter()
                    .map(|check| {
                        serde_json::json!({
                            "name": check.name,
                            "pass": check.pass,
                            "detail": check.detail,
                        })
                    })
                    .collect();
                serde_json::json!({
                    "slice": row.slice,
                    "dtype": ds41f_weights::slice::dtype_name(row.dtype),
                    "shape": row.shape_text(),
                    "transform": row.transform,
                    "bytes_in": row.bytes_in,
                    "bytes_after": row.bytes_after,
                    "pass": row.pass(),
                    "checks": checks,
                })
            })
            .collect();
        let bytes: serde_json::Map<String, serde_json::Value> = report
            .bytes
            .iter()
            .map(|(category, (bytes_in, bytes_after))| {
                (category.clone(), serde_json::json!({"in": bytes_in, "after": bytes_after}))
            })
            .collect();
        let document = serde_json::json!({
            "schema": "dsv41f-slice-check-v1",
            "layer": layer,
            "experts": experts,
            "dir": dir.display().to_string(),
            "rows": rows,
            "bytes": bytes,
            "failures": report.failures(),
            "pass": report.pass(),
        });
        let text = match serde_json::to_string_pretty(&document) {
            Ok(text) => text,
            Err(err) => {
                eprintln!("cannot serialise slice report: {err}");
                return ExitCode::FAILURE;
            }
        };
        if target == "-" {
            println!("{text}");
        } else if let Err(err) = std::fs::write(&target, text) {
            eprintln!("cannot write {target}: {err}");
            return ExitCode::FAILURE;
        }
    }

    if report.pass() {
        println!("SLICE-CHECK OK");
        ExitCode::SUCCESS
    } else {
        println!("SLICE-CHECK FAIL ({failures} invariant(s))");
        ExitCode::FAILURE
    }
}

/// Reads the checkpoint config for the MoE geometry defaults.
fn moe_config_defaults(dir: &std::path::Path) -> (usize, usize) {
    let text = std::fs::read_to_string(dir.join("config.json")).ok();
    let json: Option<serde_json::Value> = text.and_then(|text| serde_json::from_str(&text).ok());
    let text_config = json.as_ref().and_then(|value| value.get("text_config"));
    let lookup = |key: &str| -> Option<usize> {
        text_config
            .and_then(|value| value.get(key))
            .or_else(|| json.as_ref().and_then(|value| value.get(key)))
            .and_then(|value| value.as_u64())
            .map(|value| value as usize)
    };
    (lookup("n_routed_experts").unwrap_or(384), lookup("num_experts_per_tok").unwrap_or(6))
}

/// `moe-layout-check --dir DIR [--layer N] [--expert N] [--num-experts N]
/// [--topk N] [--ranks N] [--max-tokens N] [--mma TYPE] [--tokens N,N,..]
/// [--json PATH]`
///
/// Applies the mega-MoE scale-factor transform to one real expert slab and
/// prints every invariant with its measured numbers. The transform is
/// `ds41f_weights::moe_layout`; the vendor lines it is pinned to are in that
/// module's header.
fn run_moe_layout_check(args: &[String]) -> ExitCode {
    let Some(dir) = flag(args, "--dir") else {
        eprintln!("{}", usage());
        return ExitCode::from(2);
    };
    let dir = PathBuf::from(dir);
    let number = |name: &str, default: usize| -> Result<usize, String> {
        match flag(args, name) {
            Some(text) => text.parse::<usize>().map_err(|_| format!("{name} must be an unsigned integer, got {text:?}")),
            None => Ok(default),
        }
    };
    let (default_experts, default_topk) = moe_config_defaults(&dir);
    let layer = match number("--layer", 0) {
        Ok(value) => value,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let expert = match number("--expert", 0) {
        Ok(value) => value,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let num_experts = match number("--num-experts", default_experts) {
        Ok(value) => value,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let num_topk = match number("--topk", default_topk) {
        Ok(value) => value,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let num_ranks = match number("--ranks", 1) {
        Ok(value) => value,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let max_tokens = match number("--max-tokens", 8192) {
        Ok(value) => value,
        Err(err) => {
            eprintln!("{err}");
            return ExitCode::from(2);
        }
    };
    let mma = match flag(args, "--mma").as_deref().unwrap_or("fp8xfp4") {
        text => match ds41f_weights::moe_layout::MmaKind::parse(text) {
            Ok(kind) => kind,
            Err(err) => {
                eprintln!("{err}");
                return ExitCode::from(2);
            }
        },
    };
    let tokens: Vec<usize> = match flag(args, "--tokens") {
        Some(text) => {
            let mut parsed = Vec::new();
            for part in text.split(',') {
                match part.trim().parse::<usize>() {
                    Ok(value) => parsed.push(value),
                    Err(_) => {
                        eprintln!("--tokens must be a comma separated list of unsigned integers");
                        return ExitCode::from(2);
                    }
                }
            }
            parsed
        }
        None => vec![16.min(max_tokens), 1024.min(max_tokens), max_tokens],
    };
    let tokens: Vec<usize> = {
        let mut unique: Vec<usize> = Vec::new();
        for value in tokens {
            if !unique.contains(&value) {
                unique.push(value);
            }
        }
        unique
    };

    let report = match ds41f_weights::moe_layout::run(
        &dir,
        layer,
        expert,
        num_experts,
        num_topk,
        num_ranks,
        max_tokens,
        mma,
        &tokens,
    ) {
        Ok(report) => report,
        Err(err) => {
            eprintln!("MOE-LAYOUT-CHECK FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "dsv41f moe-layout-check: layer {layer}, expert {expert}, mma {}, {} rank(s)",
        mma.as_str(),
        num_ranks
    );
    println!();
    println!(
        "{:<28} {:>5} {:>5} {:>5} {:>6} {:>10} {:>11} {:>11}  verdict",
        "tensor", "mn", "k", "sf_k", "pitch", "words", "in bytes", "after bytes"
    );
    let mut failures = 0usize;
    for row in &report.rows {
        failures += row.failures();
        println!(
            "{:<28} {:>5} {:>5} {:>5} {:>6} {:>10} {:>11} {:>11}  {}",
            row.label,
            row.mn,
            row.k,
            row.sf_k,
            row.pitch(),
            row.num_words(),
            row.bytes_in,
            row.bytes_after,
            if row.pass() { "PASS" } else { "FAIL" }
        );
    }
    println!();
    println!("invariants:");
    for row in &report.rows {
        for check in &row.invariants {
            println!(
                "  [{}] {} :: {} :: {}",
                if check.pass { "PASS" } else { "FAIL" },
                row.label,
                check.name,
                check.detail
            );
        }
    }
    for check in &report.shared {
        failures += usize::from(!check.pass);
        println!("  [{}] shared :: {} :: {}", if check.pass { "PASS" } else { "FAIL" }, check.name, check.detail);
    }
    println!();
    println!("block M and shared scale-factor pages (get_block_m_for_mega_moe):");
    println!("  {:>10} {:>8} {:>12} {:>11}", "tokens", "block_m", "sf rows", "pitch B");
    for (tokens, block_m, rows, page_bytes) in &report.block_m_table {
        println!("  {tokens:>10} {block_m:>8} {rows:>12} {page_bytes:>11}");
    }
    for note in &report.notes {
        println!("  note: {note}");
    }

    if let Some(target) = flag(args, "--json") {
        let rows: Vec<serde_json::Value> = report
            .rows
            .iter()
            .map(|row| {
                serde_json::json!({
                    "tensor": row.label,
                    "num_experts": row.num_experts,
                    "mn": row.mn,
                    "k": row.k,
                    "sf_k": row.sf_k,
                    "pitch": row.pitch(),
                    "words": row.num_words(),
                    "bytes_in": row.bytes_in,
                    "bytes_after": row.bytes_after,
                    "pass": row.pass(),
                    "invariants": row.invariants.iter().map(|check| serde_json::json!({
                        "name": check.name,
                        "pass": check.pass,
                        "detail": check.detail,
                    })).collect::<Vec<_>>(),
                })
            })
            .collect();
        let document = serde_json::json!({
            "schema": "dsv41f-moe-layout-check-v1",
            "dir": dir.display().to_string(),
            "layer": layer,
            "expert": expert,
            "mma": mma.as_str(),
            "num_ranks": num_ranks,
            "num_experts": num_experts,
            "num_topk": num_topk,
            "num_max_tokens_per_rank": max_tokens,
            "rows": rows,
            "block_m": report.block_m_table.iter().map(|(tokens, block_m, rows, page_bytes)| {
                serde_json::json!({
                    "num_tokens": tokens,
                    "block_m": block_m,
                    "sf_rows": rows,
                    "sf_page_bytes": page_bytes,
                })
            }).collect::<Vec<_>>(),
            "shared": report.shared.iter().map(|check| serde_json::json!({
                "name": check.name,
                "pass": check.pass,
                "detail": check.detail,
            })).collect::<Vec<_>>(),
            "failures": failures,
            "pass": report.pass(),
        });
        let text = match serde_json::to_string_pretty(&document) {
            Ok(text) => text,
            Err(err) => {
                eprintln!("cannot serialise moe layout report: {err}");
                return ExitCode::FAILURE;
            }
        };
        if target == "-" {
            println!("{text}");
        } else if let Err(err) = std::fs::write(&target, text) {
            eprintln!("cannot write {target}: {err}");
            return ExitCode::FAILURE;
        }
    }

    if report.pass() {
        println!("MOE-LAYOUT-CHECK OK");
        ExitCode::SUCCESS
    } else {
        println!("MOE-LAYOUT-CHECK FAIL ({failures} invariant(s))");
        ExitCode::FAILURE
    }
}

/// `vision-geom --width W --height H [--dir DIR] [--patch-size N]
/// [--downsample N] [--max-n-token N] [--min-pixels N] [--max-wh-ratio N]`
///
/// Prints the geometry the planner derives for one source size, i.e. the numbers
/// the geometry test compares against upstream (`n_llm_*`, `best_*`, `n_vit_*`, `num_tokens`) plus the two
/// prefix tables for a single-image batch. Without `--dir` the shipped
/// checkpoint's processor constants are used (patch 14, downsample 3,
/// max_n_token 1024, min_pixels 295936, no aspect clamp).
fn run_vision_geom(args: &[String]) -> ExitCode {
    let number = |name: &str| -> Option<usize> { flag(args, name).and_then(|v| v.parse().ok()) };
    let (Some(width), Some(height)) = (number("--width"), number("--height")) else {
        eprintln!("vision-geom needs --width and --height");
        eprintln!("{}", usage());
        return ExitCode::from(2);
    };

    let mut params = match flag(args, "--dir") {
        Some(dir) => {
            let path = PathBuf::from(dir).join("config.json");
            let parsed = std::fs::read_to_string(&path)
                .ok()
                .and_then(|text| ds41f_model::config::VisionConfig::from_json(&text).ok());
            match parsed {
                Some(cfg) => ds41f_model::vision_geom::GeometryParams::from_vision_config(&cfg),
                None => {
                    eprintln!("cannot read a vision_config from {}", path.display());
                    return ExitCode::from(2);
                }
            }
        }
        None => ds41f_model::vision_geom::GeometryParams {
            patch_size: 14,
            downsample_ratio: 3,
            max_n_token: 1024,
            min_pixels: 295_936,
            max_wh_ratio: None,
        },
    };
    if let Some(value) = number("--patch-size") {
        params.patch_size = value;
    }
    if let Some(value) = number("--downsample") {
        params.downsample_ratio = value;
    }
    if let Some(value) = number("--max-n-token") {
        params.max_n_token = value;
    }
    if let Some(value) = number("--min-pixels") {
        params.min_pixels = value;
    }
    if let Some(value) = number("--max-wh-ratio") {
        params.max_wh_ratio = Some(value);
    }

    let layout = ds41f_model::vision_geom::compute_image_layout(width, height, &params);
    let grid = layout.patch_grid();
    println!("source: {width}x{height}");
    println!("target: {}x{}", grid.width, grid.height);
    println!("patches: {}x{}", grid.patches_w, grid.patches_h);
    println!("llm: {}x{}", layout.n_llm_w, layout.n_llm_h);
    println!("tokens: {}", layout.num_tokens);
    println!("newline_padding: {}", grid.newline_padding);
    // False when the target is not smaller than the source in some dimension,
    // i.e. when ImageOps.contain would leave the bytes at source size.
    let noop = layout.contain_is_noop(width, height);
    println!("contain_noop: {noop}");
    match ds41f_model::vision_geom::ImageBatchGeometry::new(
        // Only meaningful as `image_raw_sizes` when contain does not resample;
        // otherwise the delivered size is the producer's (Pillow) business.
        &[[width, height]],
        &[[layout.n_vit_w, layout.n_vit_h]],
        params.downsample_ratio,
    ) {
        Some(batch) => {
            println!("cu_seqlens_vit: {:?}", batch.cu_seqlens_vit);
            if noop {
                println!("cu_raw_bytes: {:?}", batch.cu_raw_bytes);
            } else {
                println!("cu_raw_bytes: producer-owned (Pillow resamples to <= target)");
            }
            println!("num_downsampled_patch: {}", batch.num_downsampled_patch);
        }
        None => {
            println!("cu_seqlens_vit: none");
            println!("cu_raw_bytes: none");
            println!("num_downsampled_patch: 0");
        }
    }
    ExitCode::SUCCESS
}

/// What every device entry does before its model loads: the
/// load-time clock (idempotent; `cli_main` starts it first for every command)
/// and the forward's stream, which the caller owns for the life of the run.
/// `cli_main`'s device subcommands and the serving adapter (`serve_rank`) both
/// call it, so the two cannot drift apart.
pub(crate) fn device_prelude(rank: i32) -> Result<cudamem::ForwardStream, String> {
    proctime::mark_start();
    cudamem::install_forward_stream(rank)
}

/// The `ig-cli-v41f` command line; the binary (`src/main.rs`) is a thin wrapper around it,
/// so the module tree is compiled once and other crates (the serving adapter) can link it.
pub fn cli_main() -> ExitCode {
    // First statement on purpose: every manifest's load_ms is measured from this
    // instant, plus the age /proc reports for the work before it.
    proctime::mark_start();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str);
    // The forward's stream, created once per process and owned here for the life
    // of the run. It is created before the model loads because the load already
    // uploads weights through the same stream, and every entry and every copy
    // names it. The subcommands that only read, plan or compare files never touch
    // a device and must not initialize one, so they are not in this list.
    let device_command = matches!(
        command,
        Some("layer0")
            | Some("ep-layer0")
            | Some("model40")
            | Some("copy-gate")
            | Some("vision")
            | Some("vision-diff")
            | Some("einsum-probe")
            | Some("gemm-f32-probe")
            | Some("mhc-layout-probe")
            | Some("mhc-actual-probe")
            | Some("generation-sequence-probe")
            | Some("rope-base-probe")
            | Some("rope-yarn-probe")
            | Some("kv-rsqrt-probe")
            | Some("compress-prefill-probe")
            | Some("head-output-probe")
            | Some("native-engram-probe")
            | Some("index-chunk-probe")
    );
    let rank = std::env::var("DS41F_RANK")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
        .unwrap_or(0);
    let _forward_stream = if device_command {
        match device_prelude(rank) {
            Ok(stream) => Some(stream),
            Err(error) => {
                eprintln!("ig-cli-v41f: the forward's stream could not be installed: {error}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    match command {
        None => {
            println!("ig-cli-v41f backend={} stage=mock", ds41f_engine::backend());
            ExitCode::SUCCESS
        }
        Some("plan") => run_plan(&args[1..]),
        Some("weight-audit") => run_weight_audit(&args[1..]),
        Some("slice-check") => run_slice_check(&args[1..]),
        Some("moe-layout-check") => run_moe_layout_check(&args[1..]),
        Some("ref-layer0") => ref_layer0::run(&args[1..]),
        Some("ref-layer0-diff") => ref_layer0::diff(&args[1..]),
        Some("layer0") => layer0::run(&args[1..]),
        Some("einsum-probe") => einsum_probe::run(&args[1..]),
        Some("gemm-f32-probe") => gemmcheck::bf16_f32_probe(&args[1..]),
        Some("mhc-layout-probe") => mhc_layout_probe::run(&args[1..]),
        Some("mhc-actual-probe") => mhc_layout_probe::run_actual(&args[1..]),
        Some("generation-sequence-probe") => decode40::run_generation_sequence_probe(&args[1..]),
        // Validate the DS41F/D41F environment without touching CUDA (one JSON line,
        // exit 0 when usable, 2 when not).
        Some("check-env") => decode40::run_check_env(),
        Some("rope-base-probe") => rope_base_probe::run(&args[1..]),
        Some("rope-yarn-probe") => rope_yarn_probe::run(&args[1..]),
        Some("kv-rsqrt-probe") => kv_rsqrt_probe::run(&args[1..]),
        Some("compress-prefill-probe") => compress_prefill_probe::run(&args[1..]),
        Some("head-output-probe") => head_output_probe::run(&args[1..]),
        Some("native-engram-plan") => native_engram_probe::run(&args[1..], false),
        Some("native-engram-probe") => native_engram_probe::run(&args[1..], true),
        Some("model40") => model40::run(&args[1..]),
        Some("index-chunk-probe") => model40::index_chunk_probe::run(&args[1..]),
        #[cfg(target_os = "linux")]
        Some("long-dispatch-corpus") => decode40::long_dispatch_corpus::run(&args[1..]),
        Some("copy-gate") => copygate::run(&args[1..]),
        Some("ep-layer0") => ep_layer0::run(&args[1..]),
        Some("layer0-diff") => layer0::diff(&args[1..]),
        Some("logits-diff") => logits::diff(&args[1..]),
        Some("vision-geom") => run_vision_geom(&args[1..]),
        Some("vision") => vision::run(&args[1..]),
        Some("vision-diff") => vision::diff(&args[1..]),
        Some("-h") | Some("--help") => {
            println!("{}", usage());
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("unknown subcommand {other:?}");
            eprintln!("{}", usage());
            ExitCode::from(2)
        }
    }
}

/// The serving adapter around `DecodeScheduler` and `NativeDecodeBatch`
/// (one rank of `inferground serve`). The only module the serve crate uses.
#[cfg(target_os = "linux")]
pub use decode40::serve_rank;
pub use decode40::host_tier_io;
