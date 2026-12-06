//! End-to-end check of the `plan` subcommand against a synthetic checkpoint.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

fn synth_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dsv41f-cli-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_shard(dir: &Path, header: &str, payload_len: usize) -> PathBuf {
    let path = dir.join("model.safetensors");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend(std::iter::repeat(0u8).take(payload_len));
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(&bytes).unwrap();
    path
}

fn run(dir: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ig-cli-v41f"))
        .args(["plan", "--dir", dir.to_str().unwrap(), "--layers", "40"])
        .output()
        .expect("run ig-cli-v41f")
}

#[test]
fn plan_reports_counts_and_validates() {
    let dir = synth_dir("ok");
    let header = r#"{"embed.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"layers.0.attn.wq_a.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[8,16]}}"#;
    write_shard(&dir, header, 16);

    let out = run(&dir);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "stdout: {stdout} stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("items: 2"), "{stdout}");
    assert!(stdout.contains("bytes: 16"), "{stdout}");
    assert!(stdout.contains("PLAN OK"), "{stdout}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn plan_fails_on_truncated_payload() {
    let dir = synth_dir("bad");
    let header = r#"{"embed.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
    write_shard(&dir, header, 4);

    let out = run(&dir);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!out.status.success(), "expected failure, got: {stdout}");
    assert!(stdout.contains("PLAN INVALID"), "{stdout}");
    std::fs::remove_dir_all(&dir).ok();
}
