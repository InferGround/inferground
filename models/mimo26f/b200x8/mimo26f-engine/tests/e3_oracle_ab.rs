//! Oracle A/B helper: dump the engine's **ragged prefill batch** logits for one
//! checkpoint and per-sequence token prefixes, so the Python reference can be compared
//! on the same inputs.
//!
//! This is a *helper*, not a gate: it proves nothing on its own. It is off unless
//! `IG_MIMO26F_E3_AB_DIR` names a checkpoint directory, and it prints a named line either way
//! so a lane cannot mistake "not configured" for "passed".
//!
//! # Interface contract with `scripts/mimo26f/oracle/forward_logits.py` (batch form)
//!
//! * **Same checkpoint**: the normal engine load path (`Model::try_load`).
//! * **Same prefixes**: one sequence per `;`-separated prefix, positions `0..L_b-1`
//!   (full teacher-forced context; the reference has no KV prefix either).
//! * **Same shape**: one `Model::forward_prefill` call over the ragged batch, so this is
//!   the packed prefill layer loop with per-sequence attention, not a loop of decode steps.
//! * **Same output**: per sequence, the **last** token's f32 `[vocab]` logits
//!   as JSON.
//!
//! Environment:
//!   * `IG_MIMO26F_E3_AB_DIR`       checkpoint directory (required to run; unset = SKIP)
//!   * `IG_MIMO26F_E3_AB_PREFIXES`  per-sequence token ids, `;` between sequences and
//!     `,` inside one (default `3,5,7,9;11,13`)
//!   * `IG_MIMO26F_E3_AB_OUT`       file to write the JSON record to (optional)
//!
//! Named line (stdout/stderr, consumed by `scripts/mimo26f/oracle/e3_ab.py`):
//!   `mimo26f-e3-oracle-engine OK detail=seqs=<B> lens=[..] top1=[..]`

use std::fmt::Write as _;
use std::fs;

use mimo26f_engine::forward::{self, PrefillSeq};
use mimo26f_engine::kv::{KvDtype, KvHost};
use mimo26f_engine::Model;

/// The named line the A/B runner greps for.
const NAME: &str = "mimo26f-e3-oracle-engine";

/// Parse `3,5,7,9;11,13` into one token-id vector per sequence.
fn parse_prefixes(text: &str) -> Vec<Vec<u32>> {
    text.split(';')
        .filter(|part| !part.trim().is_empty())
        .map(|part| {
            part.split(',')
                .filter_map(|s| s.trim().parse::<u32>().ok())
                .collect::<Vec<u32>>()
        })
        .collect()
}

/// The greedy top-1 index of one `[vocab]` logits vector.
fn top1(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, v)| {
            if *v > bv {
                (i, *v)
            } else {
                (bi, bv)
            }
        })
        .0
}

#[test]
fn engine_batch_logits_for_the_oracle_ab() {
    let dir = match std::env::var("IG_MIMO26F_E3_AB_DIR") {
        Ok(d) => d,
        Err(_) => {
            eprintln!("{NAME} SKIP reason=IG_MIMO26F_E3_AB_DIR unset (no checkpoint for the batch A/B)");
            return;
        }
    };
    let prefix_text =
        std::env::var("IG_MIMO26F_E3_AB_PREFIXES").unwrap_or_else(|_| "3,5,7,9;11,13".to_string());
    let prefixes = parse_prefixes(&prefix_text);
    assert!(
        prefixes.len() >= 2,
        "the batch oracle A/B needs at least two sequences, got {} from IG_MIMO26F_E3_AB_PREFIXES={prefix_text:?}",
        prefixes.len()
    );
    assert!(
        prefixes.iter().all(|p| !p.is_empty()),
        "every sequence of IG_MIMO26F_E3_AB_PREFIXES needs at least one token"
    );

    let mut model = Model::try_load(&dir).expect("the A/B checkpoint must load");
    let cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .expect("kv config");
    // Two blocks per request (256 tokens at 128 tokens/block), one request per sequence.
    let blocks = 2 * prefixes.len() as u32;
    let kv = KvHost::with_blocks(cfg, blocks).expect("bf16 arena");
    model.init_decode(kv).expect("decode state");

    let mut requests = Vec::with_capacity(prefixes.len());
    for b in 0..prefixes.len() as u32 {
        let table = vec![2 * b, 2 * b + 1];
        requests.push(model.attach_request(table).expect("attach sequence"));
    }

    let seqs: Vec<PrefillSeq<'_>> = prefixes
        .iter()
        .zip(requests.iter())
        .map(|(tokens, req)| PrefillSeq {
            request: *req,
            tokens: tokens.as_slice(),
            pos: 0,
        })
        .collect();
    let batch = model
        .forward_prefill(&seqs)
        .unwrap_or_else(|e| panic!("forward_prefill over {} sequences: {e}", seqs.len()));
    assert_eq!(
        batch.len(),
        prefixes.len(),
        "one logits vector per sequence"
    );
    for (b, logits) in batch.iter().enumerate() {
        assert!(!logits.is_empty(), "sequence {b} returned no logits");
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "sequence {b} logits must be finite before they can be compared"
        );
    }

    let tops: Vec<usize> = batch.iter().map(|l| top1(l)).collect();
    let vocab = batch[0].len();

    let mut json = String::new();
    write!(json, "{{\"vocab\":{vocab},\"seqs\":{},\"lens\":[", prefixes.len()).unwrap();
    for (i, p) in prefixes.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        write!(json, "{}", p.len()).unwrap();
    }
    json.push_str("],\"prefixes\":[");
    for (i, p) in prefixes.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push('[');
        for (j, t) in p.iter().enumerate() {
            if j > 0 {
                json.push(',');
            }
            write!(json, "{t}").unwrap();
        }
        json.push(']');
    }
    json.push_str("],\"top1\":[");
    for (i, t) in tops.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        write!(json, "{t}").unwrap();
    }
    json.push_str("],\"logits\":[");
    for (b, logits) in batch.iter().enumerate() {
        if b > 0 {
            json.push(',');
        }
        json.push('[');
        for (i, v) in logits.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            // `{:e}` is a shortest round-trip f32 rendering and a legal JSON number.
            write!(json, "{v:e}").unwrap();
        }
        json.push(']');
    }
    json.push_str("]}");

    if let Ok(path) = std::env::var("IG_MIMO26F_E3_AB_OUT") {
        fs::write(&path, json.as_bytes())
            .unwrap_or_else(|e| panic!("write engine batch logits to {path}: {e}"));
    }

    let lens = prefixes
        .iter()
        .map(|p| p.len().to_string())
        .collect::<Vec<_>>()
        .join(",");
    let top_text = tops
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(",");
    eprintln!(
        "{NAME} OK detail=seqs={} lens=[{lens}] top1=[{top_text}]",
        prefixes.len()
    );
}
