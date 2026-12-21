//! The S0 load check on the real checkpoint (read only): the engine's load transforms against the hashes
//! SGLang's own loader produced.
//!
//! ```text
//! ig-mimo26f-s0 --weights DIR [--expected-tp1 FILE] [--expected-tp8 FILE] [--out FILE.json]
//! ```
//!
//! The expected files default to `scripts/mimo26f/p2-load-expected-tp1.json` and `p2-load-expected.json`
//! of the source tree this binary was built from. Prints one `MIMO26F_S0 {json}` line (verdict PASS or
//! FAIL with counts); `--out` gets the full report. Exit status 0 PASS, 1 FAIL, 2 usage, 3 error.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use mimo26f_engine::mimo::checkpoint::Checkpoint;
use mimo26f_engine::mimo::s0::check;
use serde_json::json;

fn main() -> ExitCode {
    let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../scripts/mimo26f");
    let (mut weights, mut tp1, mut tp8, mut out): (Option<PathBuf>, PathBuf, PathBuf, Option<PathBuf>) =
        (None, scripts.join("p2-load-expected-tp1.json"), scripts.join("p2-load-expected.json"), None);
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let Some(v) = it.next() else {
            eprintln!("ig-mimo26f-s0: {a} needs a value");
            return ExitCode::from(2);
        };
        match a.as_str() {
            "--weights" => weights = Some(v.into()),
            "--expected-tp1" => tp1 = v.into(),
            "--expected-tp8" => tp8 = v.into(),
            "--out" => out = Some(v.into()),
            _ => {
                eprintln!("ig-mimo26f-s0: unknown argument {a}");
                return ExitCode::from(2);
            }
        }
    }
    let Some(weights) = weights else {
        eprintln!("usage: ig-mimo26f-s0 --weights DIR [--expected-tp1 FILE] [--expected-tp8 FILE] [--out FILE.json]");
        return ExitCode::from(2);
    };
    let t0 = std::time::Instant::now();
    let result = Checkpoint::open(&weights).and_then(|ck| {
        check(&ck, &tp1, &tp8, &mut |s| eprintln!("ig-mimo26f-s0: {s} done at {:.1} s", t0.elapsed().as_secs_f64()))
    });
    let report = match result {
        Ok(r) => r,
        Err(e) => {
            println!("MIMO26F_S0 {}", json!({"verdict": "ERROR", "error": e.to_string()}));
            return ExitCode::from(3);
        }
    };
    let mut full = report.to_json();
    full["seconds"] = json!(t0.elapsed().as_secs_f64());
    full["expected_tp1"] = json!(tp1);
    full["expected_tp8"] = json!(tp8);
    if let Some(path) = &out {
        if let Err(e) = std::fs::write(path, serde_json::to_string_pretty(&full).unwrap_or_default() + "\n") {
            eprintln!("ig-mimo26f-s0: write {}: {e}", path.display());
            return ExitCode::from(3);
        }
    }
    let short = json!({"verdict": full["verdict"], "compared": full["compared"], "matched": full["matched"],
                       "tables": full["tables"], "uncovered": full["uncovered"].as_array().map(Vec::len),
                       "failed": full["failed"].as_array().map(Vec::len), "seconds": full["seconds"]});
    println!("MIMO26F_S0 {short}");
    if report.pass() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
