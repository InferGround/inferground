//! The arm D file formats (src/arm.rs) and the weight bookkeeping, on the host.
//!
//! The input-format test writes a synthetic inputs directory under cargo's per-target scratch
//! directory (`CARGO_TARGET_TMPDIR`, overwritten on every run, never removed by the test).

mod common;

use std::path::PathBuf;

use hy4f_vit::arm::{read_input, FileSink};
use hy4f_vit::engine::{sha256_hex, Capacity, StageSink, Workspace};
use serde_json::json;

fn scratch(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("hy4f-vit-arm-io").join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_image(root: &std::path::Path, name: &str, gh: usize, gw: usize, meta_extra: impl FnOnce(&mut serde_json::Value)) {
    let dir = root.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let p = gh * gw;
    let bin: Vec<u8> = (0..p * 768).flat_map(|i| ((i % 251) as u16 + 0x3f00).to_le_bytes()).collect();
    std::fs::write(dir.join("pixel_values_bf16.bin"), &bin).unwrap();
    let mut meta = json!({"h_patches": gh, "w_patches": gw, "P": p, "rows": gh / 2, "cols": gw / 2 + 1, "sha256": sha256_hex(&bin)});
    meta_extra(&mut meta);
    std::fs::write(dir.join("meta.json"), serde_json::to_string(&meta).unwrap()).unwrap();
}

#[test]
fn inputs_are_read_and_checked() {
    let root = scratch("inputs");
    write_image(&root, "A", 24, 32, |_| {});
    let a = read_input(&root, "A").unwrap();
    assert_eq!((a.grid.gh, a.grid.gw, a.grid.patches(), a.grid.tokens()), (24, 32, 768, 12 * 17));
    assert_eq!(a.patches.len(), 768 * 768);
    assert_eq!(a.patches[1], 0x3f01);
    write_image(&root, "bad_rows", 24, 32, |m| m["rows"] = json!(13));
    assert!(read_input(&root, "bad_rows").unwrap_err().to_string().contains("rows x cols"));
    write_image(&root, "bad_sha", 4, 4, |m| m["sha256"] = json!("00"));
    assert!(read_input(&root, "bad_sha").unwrap_err().to_string().contains("sha256"));
    write_image(&root, "odd", 3, 4, |m| { m["rows"] = json!(1); m["cols"] = json!(3); });
    assert!(read_input(&root, "odd").unwrap_err().to_string().contains("not even"));
}

#[test]
fn dumps_write_raw_bf16_and_a_manifest() {
    let dir = scratch("dump");
    let mut sink = FileSink::new(dir.clone(), Some(vec!["merger.out".to_owned()])).unwrap();
    assert!(sink.wants("merger.out") && !sink.wants("block.00.out"));
    sink.put("merger.out", 2, 3, vec![1, 2, 3, 0x3f80, 5, 0xffff]).unwrap();
    sink.finish().unwrap();
    let raw = std::fs::read(dir.join("merger.out.bf16")).unwrap();
    assert_eq!(raw, vec![1, 0, 2, 0, 3, 0, 0x80, 0x3f, 5, 0, 0xff, 0xff]);
    let m: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(m["merger.out"]["shape"], json!([2, 3]));
    assert_eq!(m["merger.out"]["sha256"], json!(sha256_hex(&raw)));
}

#[test]
fn workspace_sizes_for_the_largest_image() {
    // P = 16384 (2048 x 2048): 905 merged rows at most for any image of that many patches.
    let cap = Capacity::for_patches(16384);
    assert_eq!((cap.merged_rows, cap.tokens), (905, 4096 + 905));
    let mib = |b: usize| b as f64 / (1 << 20) as f64;
    let total = Workspace::bytes(cap);
    println!("workspace P=16384: {:.1} MiB {:?}", mib(total), Workspace::sizes(cap));
    let cap4096 = Capacity::for_patches(4096);
    println!("workspace P=4096: {:.1} MiB", mib(Workspace::bytes(cap4096)));
    println!("device weights: {:.1} MiB", mib(hy4f_vit::weights::device_weight_bytes()));
    assert!(total < 1 << 30, "workspace above 1 GiB: {total}");
}

#[test]
#[ignore = "needs HY4F_P6_CKPT"]
fn device_weight_bytes_match_the_loaded_layouts() {
    let index = hy4f_vit::safetensors::VitIndex::open(&common::ckpt()).unwrap();
    assert_eq!(index.entries.len(), 441);
    let mut total = 0usize;
    for layer in 0..27 {
        total += hy4f_vit::weights::HostBlock::load(&index, layer).unwrap().device_bytes();
    }
    let outer = hy4f_vit::weights::HostOuter::load(&index).unwrap();
    total += outer.device_bytes();
    // device_weight_bytes counts the newline vector too (it lives in its own buffer).
    assert_eq!(total, hy4f_vit::weights::device_weight_bytes());
    println!("vit.* in the checkpoint: {} bytes; in device layout: {total} bytes", index.total_bytes());
}

#[test]
#[ignore = "needs HY4F_VIT_KERNELS (a directory written by hy4f-serve/tools/build-vit.py)"]
fn the_built_kernel_directory_checks_out() {
    // Reads and hashes the files only; nothing is opened with dlopen.
    let dir = common::data_dir("HY4F_VIT_KERNELS");
    let kd = hy4f_vit::engine::kernel_dir(&dir).unwrap();
    let lib = kd.lib;
    assert!(lib.ends_with("libhy4f_vit.so"));
    assert_eq!(sha256_hex(&kd.cubin), "0db0dd9b17b542984aa0c2ba86dcf544aa58d51cdfa13d7677a6af408722cf8a");
    assert_eq!(kd.manifest["arch"], json!("sm_100a"));
    assert_eq!(kd.manifest["modules"]["libhy4f_vit.so"]["device_digest"], kd.record["device_digest"]);
    // Every entry the engine resolves is exported (nm -D from binutils, no loading).
    let out = std::process::Command::new("nm").args(["-D", "--defined-only"]).arg(&lib).output().unwrap();
    let exports = String::from_utf8_lossy(&out.stdout).into_owned();
    let table = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/native.rs")).unwrap();
    let wanted: Vec<&str> = table.split('"').filter(|s| s.starts_with("hy4f_vit_")).collect();
    assert!(wanted.len() >= 36, "{} entries", wanted.len());
    for name in wanted {
        assert!(exports.lines().any(|l| l.split_whitespace().last() == Some(name)), "{name} is not exported");
    }
}
