//! Byte-level tests for the checkpoint tensor reader.
//!
//! Until G-W2-7 the loader only ever parsed headers ("reading a plan never touches tensor
//! bytes"), so `read_tensor_bytes` / `read_tensor_range` open a genuinely new path: the
//! data region. These tests therefore cover the positives (exact bytes, windows, clamping)
//! and the negatives that matter for a 755 GB checkpoint: a name the shard does not
//! declare, and a shard that is shorter than its own header claims.

#[path = "support/temp_tree.rs"]
mod temp_tree;
use std::fs;
use std::path::PathBuf;

use mimo26f_engine::weights::{
    header_cache_clear, header_cache_stats_of, read_shard_header, read_shard_header_uncached,
    read_tensor_bytes, read_tensor_range,
};

/// Build one shard with real data bytes; returns its directory guard and the shard path.
fn write_shard(tag: &str, entries: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> (temp_tree::TempTree, PathBuf) {
    let dir = temp_tree::TempTree::new(&format!("mimo26f-w2-layer-read-{}-{tag}", std::process::id()));
    let path = dir.join("model-00001-of-00001.safetensors");

    let mut header = String::from("{");
    let mut blob: Vec<u8> = Vec::new();
    for (i, (name, dtype, shape, data)) in entries.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let shape_json: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            shape_json.join(","),
            blob.len(),
            blob.len() + data.len()
        ));
        blob.extend_from_slice(data);
    }
    header.push('}');

    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&blob);
    fs::write(&path, &file).expect("write shard");
    (dir, path)
}

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
}

#[test]
fn reads_exactly_the_declared_bytes() {
    let a = pattern(1024, 7);
    let b = pattern(300, 200);
    let (_dir, path) = write_shard(
        "exact",
        &[
            ("model.layers.3.a.weight", "F8_E4M3", vec![32, 32], a.clone()),
            ("model.layers.3.b.weight", "BF16", vec![150], b.clone()),
        ],
    );

    let got_a = read_tensor_bytes(&path, "model.layers.3.a.weight").expect("read a");
    let got_b = read_tensor_bytes(&path, "model.layers.3.b.weight").expect("read b");
    assert_eq!(got_a, a, "tensor a must come back byte for byte");
    assert_eq!(got_b, b, "tensor b must not bleed into tensor a");
}

#[test]
fn range_reads_a_window() {
    let data = pattern(512, 3);
    let (_dir, path) = write_shard(
        "window",
        &[("model.layers.4.x.weight", "F8_E4M3", vec![512], data.clone())],
    );

    let got = read_tensor_range(&path, "model.layers.4.x.weight", 5, 7).expect("window");
    assert_eq!(got, &data[5..12]);
    // A window that runs past the tensor ends at the tensor, not at the file.
    let tail = read_tensor_range(&path, "model.layers.4.x.weight", 500, 999).expect("tail");
    assert_eq!(tail, &data[500..]);
    let whole = read_tensor_bytes(&path, "model.layers.4.x.weight").expect("whole");
    assert_eq!(whole, data);
}

#[test]
fn unknown_name_is_an_error() {
    let (_dir, path) = write_shard(
        "unknown",
        &[("model.layers.5.x.weight", "F8_E4M3", vec![16], pattern(16, 1))],
    );
    let err = read_tensor_bytes(&path, "model.layers.5.missing.weight").expect_err("must fail");
    let text = format!("{err}");
    assert!(text.contains("does not declare"), "unexpected error: {text}");
}

#[test]
fn truncated_shard_is_an_error() {
    let (_dir, path) = write_shard(
        "truncated",
        &[("model.layers.6.x.weight", "F8_E4M3", vec![256], pattern(256, 9))],
    );
    let len = fs::metadata(&path).expect("stat").len();
    let bytes = fs::read(&path).expect("read");
    fs::write(&path, &bytes[..(len - 4) as usize]).expect("truncate");

    let err = read_tensor_bytes(&path, "model.layers.6.x.weight").expect_err("must fail");
    let text = format!("{err}");
    assert!(text.contains("truncated"), "unexpected error: {text}");
}

/// The host-stall property: a shard header is parsed **once per file**, not once
/// per tensor read.
///
/// A decode pass reads one tensor per streamed slot, and the uncached reader
/// re-parsed the whole JSON header for every one of them -- single-core JSON work
/// per layer while the device waited. This gate pins the cache as a property of
/// the reader: N reads of one shard cost one parse, and a changed file (different
/// `(len, mtime)` stamp) is re-parsed rather than served a stale table. An
/// implementation that dropped the cache reports `parses == N` and goes red here.
#[test]
fn shard_header_is_parsed_once_per_file() {
    let a = pattern(64, 1);
    let b = pattern(64, 2);
    let (_dir, path) = write_shard(
        "header-cache",
        &[
            ("model.layers.0.a.weight", "F8_E4M3", vec![8, 8], a.clone()),
            ("model.layers.0.b.weight", "F8_E4M3", vec![8, 8], b.clone()),
        ],
    );

    // Eight reads of two tensors from the same shard.
    header_cache_clear();
    for _ in 0..4 {
        let got_a = read_tensor_bytes(&path, "model.layers.0.a.weight").expect("read a");
        let got_b = read_tensor_bytes(&path, "model.layers.0.b.weight").expect("read b");
        assert_eq!(got_a, a, "the cached table must not change the bytes");
        assert_eq!(got_b, b, "the cached table must not change the bytes");
    }
    let (hits, parses) = header_cache_stats_of(&path).expect("the shard header is cached");
    assert_eq!(
        parses, 1,
        "the shard header must be parsed exactly once, not once per tensor"
    );
    assert_eq!(hits, 7, "every later read is served from the cache");

    // The cache is transparent: the cached table is the raw parse.
    let cached = read_shard_header(&path).expect("cached header");
    let raw = read_shard_header_uncached(&path).expect("raw header");
    assert_eq!(cached, raw, "the cache must return exactly the parsed table");

    // Invalidation: the file changes, so the entry must not be served stale.
    let bytes = fs::read(&path).expect("read shard");
    fs::write(&path, &bytes[..bytes.len() - 4]).expect("truncate");
    // The last tensor's declared extent now runs past the file, which is the
    // reader's own truncation refusal on the freshly parsed (not stale) table.
    let err = read_tensor_bytes(&path, "model.layers.0.b.weight").expect_err("must fail");
    assert!(
        format!("{err}").contains("truncated"),
        "a truncated shard must be refused: {err}"
    );
    let (_, parses_after) = header_cache_stats_of(&path).expect("still cached");
    assert_eq!(
        parses_after, 2,
        "a changed file must be parsed again, never served a stale table"
    );

    eprintln!("w2-header-cache OK parses=1 hits=7 invalidated=yes");
}

