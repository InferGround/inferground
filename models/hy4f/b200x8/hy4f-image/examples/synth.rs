//! Writes the synthetic test images (tests/common/synth.rs) into a directory for the golden
//! generator: each case's encoded file, its raw RGB source (`<file>.rgb`) and a manifest
//! (`manifest.json`). See tests/data/README.md.
//!
//! Usage: `cargo run --release -p hy4f-image --example synth -- OUT_DIR`

#[path = "../tests/common/synth.rs"]
mod synth;

use std::path::PathBuf;

fn main() {
    let out = PathBuf::from(std::env::args().nth(1).expect("usage: synth OUT_DIR"));
    std::fs::create_dir_all(&out).expect("create OUT_DIR");
    let mut manifest = Vec::new();
    for case in synth::CASES {
        let encoded = synth::encode(case);
        let name = synth::file_name(case);
        std::fs::write(out.join(&name), &encoded).expect("write the encoding");
        std::fs::write(out.join(format!("{name}.rgb")), synth::rgb(case)).expect("write the raw source");
        manifest.push(serde_json::json!({
            "file": name,
            "name": case.name,
            "format": case.format.tag(),
            "width": case.width,
            "height": case.height,
            "seed": case.seed,
            "encoded_sha256": synth::sha256_hex(&encoded),
        }));
        eprintln!("{name}: {} bytes", encoded.len());
    }
    let text = serde_json::to_string_pretty(&manifest).expect("manifest");
    std::fs::write(out.join("manifest.json"), text + "\n").expect("write the manifest");
}
