//! Oracle A/B helper: dump the engine's decode logits for one checkpoint and
//! one token prefix, so the Python reference can be compared on the same input.
//!
//! This is a *helper*, not a gate: it proves nothing on its own. It is off unless
//! `IG_MIMO26F_E2_AB_DIR` names a checkpoint directory, and it prints a named line
//! either way so a lane cannot mistake "not configured" for "passed".
//!
//! # Interface contract with `scripts/mimo26f/oracle/forward_logits.py`
//!
//! * **Same checkpoint**: the normal engine load path (`Model::try_load`), so
//!   the fixture has to be a real safetensors directory.
//! * **Same prefix**: one `forward_decode` per token at positions `0..len-1`.
//! * **Same KV first pass**: BF16 KV, which is why the reference has to
//!   round-trip `k_pass`, `k_rot` and the indexer K row through bf16 too.
//! * **Same output**: the **last** position's f32 `[vocab]` logits, as JSON.
//!
//! Environment:
//!   * `IG_MIMO26F_E2_AB_DIR`    checkpoint directory (required to run; unset = SKIP)
//!   * `IG_MIMO26F_E2_AB_PREFIX` comma-separated token ids (default `3,5,7`)
//!   * `IG_MIMO26F_E2_AB_OUT`    file to write the JSON record to (optional)
//!
//! Named line (stdout/stderr, consumed by `scripts/mimo26f/oracle/e2_ab.py`):
//!   `mimo26f-e2-oracle-engine OK detail=top1=<id> vocab=<n> prefix_len=<n>`

use std::fmt::Write as _;
use std::fs;

use mimo26f_engine::forward;
use mimo26f_engine::kv::{KvDtype, KvHost};
use mimo26f_engine::Model;

/// The named line the A/B runner greps for.
const NAME: &str = "mimo26f-e2-oracle-engine";

#[test]
fn engine_logits_for_the_oracle_ab() {
    let dir = match std::env::var("IG_MIMO26F_E2_AB_DIR") {
        Ok(d) => d,
        Err(_) => {
            eprintln!("{NAME} SKIP reason=IG_MIMO26F_E2_AB_DIR unset (no fixture for the A/B)");
            return;
        }
    };
    let prefix_text =
        std::env::var("IG_MIMO26F_E2_AB_PREFIX").unwrap_or_else(|_| "3,5,7".to_string());
    let prefix: Vec<u32> = prefix_text
        .split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect();
    assert!(!prefix.is_empty(), "IG_MIMO26F_E2_AB_PREFIX produced no token ids");

    let mut model = Model::try_load(&dir).expect("the A/B checkpoint must load");
    let cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .expect("kv config");
    let kv = KvHost::with_blocks(cfg, 2).expect("bf16 arena");
    model.init_decode(kv).expect("decode state");
    let req = model.attach_request(vec![0, 1]).expect("attach");

    let mut logits: Vec<f32> = Vec::new();
    for (pos, token) in prefix.iter().enumerate() {
        logits = model
            .forward_decode(req, *token, pos as u32)
            .unwrap_or_else(|e| panic!("forward_decode token {token} at {pos}: {e}"));
    }
    assert!(!logits.is_empty(), "the decode step returned no logits");
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "the engine's logits must be finite before they can be compared"
    );

    let (top1, _) = logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, v)| {
            if *v > bv {
                (i, *v)
            } else {
                (bi, bv)
            }
        });

    let mut json = String::new();
    write!(json, "{{\"vocab\":{},\"top1\":{},\"prefix\":[", logits.len(), top1).unwrap();
    for (i, t) in prefix.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        write!(json, "{t}").unwrap();
    }
    json.push_str("],\"logits\":[");
    for (i, v) in logits.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        // `{:e}` is a shortest round-trip f32 rendering and a legal JSON number.
        write!(json, "{v:e}").unwrap();
    }
    json.push_str("]}");

    if let Ok(path) = std::env::var("IG_MIMO26F_E2_AB_OUT") {
        fs::write(&path, json.as_bytes())
            .unwrap_or_else(|e| panic!("write engine logits to {path}: {e}"));
    }

    eprintln!(
        "{NAME} OK detail=top1={top1} vocab={} prefix_len={}",
        logits.len(),
        prefix.len()
    );
}
