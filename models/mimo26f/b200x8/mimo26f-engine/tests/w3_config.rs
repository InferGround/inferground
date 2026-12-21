//! Contract tests for the config reader.
//!
//! The one that matters most is `full_layers_ignores_the_topk_schedule`: it builds a
//! config whose `index_topk_freq`/pattern would imply a different full-layer set
//! than `indexer_types` and asserts that the table wins. Deriving the set from the
//! schedule is the concrete mistake the Phase 1 analysis found (it degenerates to
//! "all 78 layers full"), and it would mis-size the indexer K cache.

use std::path::PathBuf;

use mimo26f_engine::config::Mimo26fConfig;

/// The official full-layer set (21 entries), for the real-checkpoint test.
const OFFICIAL_FULL: [u16; 21] = [
    0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74,
];

fn config_json(indexer_types: &[&str], extra: &str) -> Vec<u8> {
    let types = indexer_types
        .iter()
        .map(|t| format!("\"{t}\""))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        r#"{{"num_hidden_layers":{},"num_nextn_predict_layers":1,
           "rope_parameters":{{"rope_theta":8000000,"rope_type":"default"}},
           "rope_interleave":true,
           "qk_rope_head_dim":64,"qk_nope_head_dim":192,"v_head_dim":256,
           "kv_lora_rank":512,"q_lora_rank":2048,"indexer_rope_interleave":true,
           "index_head_dim":128,"index_n_heads":32,"index_topk":2048,
           "indexer_types":[{types}]{extra}}}"#,
        indexer_types.len()
    )
    .into_bytes()
}

/// The naive schedule (`index_topk_freq` / `index_topk_offset`) that Phase 1 showed
/// degenerates to "every layer is full". Kept separate so the comparison in
/// `full_layers_ignores_the_topk_schedule` is a real computation, not a literal
/// that a reader (or clippy) can fold away.
fn schedule_full(layers: u16, freq: u16, offset: u16) -> Vec<u16> {
    (0..layers).filter(|l| (l + offset).is_multiple_of(freq)).collect()
}

#[test]
fn parses_the_fields_the_w3_contract_needs() {
    let cfg = Mimo26fConfig::from_json(&config_json(&["full", "shared", "full", "shared"], "")).unwrap();
    assert_eq!(cfg.qk_rope_head_dim, 64);
    assert_eq!(cfg.rope_theta, 8.0e6);
    assert!(cfg.indexer_rope_interleave);
    assert_eq!(cfg.index_head_dim, 128);
    assert_eq!(cfg.index_n_heads, 32);
    assert_eq!(cfg.index_topk, 2048);
    assert_eq!(cfg.full_layers(), vec![0, 2]);
    cfg.check_shape().unwrap();
}

#[test]
fn full_layers_ignores_the_topk_schedule() {
    // The schedule here says "every 1st layer is full" (freq=1), which naively
    // implies all four layers are full. `indexer_types` says two. The table wins.
    let bytes = config_json(
        &["full", "shared", "full", "shared"],
        r#","index_topk_freq":1,"index_topk_offset":0"#,
    );
    let cfg = Mimo26fConfig::from_json(&bytes).unwrap();
    assert_eq!(cfg.full_layers(), vec![0, 2], "the schedule must not be used");
    // ... and the offline formula really would disagree, so the test has teeth.
    let formula = schedule_full(4, 1, 0);
    assert_eq!(formula.len(), 4);
    assert_ne!(formula, cfg.full_layers());
}

#[test]
fn missing_or_mistyped_keys_are_refused() {
    assert!(Mimo26fConfig::from_json(br#"{}"#).is_err());
    let mut bytes = config_json(&["full"], "");
    // drop the closing brace so the JSON is truncated
    bytes.pop();
    assert!(Mimo26fConfig::from_json(&bytes).is_err());
    // a non-integer rope dim
    let bad = String::from_utf8(config_json(&["full"], "")).unwrap();
    let bad = bad.replace("\"qk_rope_head_dim\":64", "\"qk_rope_head_dim\":\"64\"");
    assert!(Mimo26fConfig::from_json(bad.as_bytes()).is_err());
    // indexer_types entries must be strings
    let bad = String::from_utf8(config_json(&["full"], "")).unwrap();
    let bad = bad.replace("\"indexer_types\":[\"full\"]", "\"indexer_types\":[1]");
    assert!(Mimo26fConfig::from_json(bad.as_bytes()).is_err());
}

#[test]
fn contract_checks_each_number() {
    // A wrong rope theta must be refused, not defaulted.
    let bad = String::from_utf8(config_json(&["full"], "")).unwrap();
    let bad = bad.replace("\"rope_theta\":8000000", "\"rope_theta\":10000");
    let cfg = Mimo26fConfig::from_json(bad.as_bytes()).unwrap();
    assert!(cfg.check_w3_contract().is_err());

    // A non-default rope_type changes every frequency and must be refused.
    let bad = String::from_utf8(config_json(&["full"], "")).unwrap();
    let bad = bad.replace("\"rope_type\":\"default\"", "\"rope_type\":\"linear\"");
    let cfg = Mimo26fConfig::from_json(bad.as_bytes()).unwrap();
    assert_eq!(cfg.rope_type, "linear");
    assert!(cfg.check_w3_contract().is_err(), "rope_type=linear must be refused");

    // A hoisted top-level rope_theta is still accepted (other writers hoist it).
    let hoisted = String::from_utf8(config_json(&["full"], "")).unwrap().replace(
        "\"rope_parameters\":{\"rope_theta\":8000000,\"rope_type\":\"default\"}",
        "\"rope_theta\":8000000",
    );
    let cfg = Mimo26fConfig::from_json(hoisted.as_bytes()).unwrap();
    assert_eq!(cfg.rope_theta, 8.0e6);

    // Half-split rope (interleave false) must be refused: GLM-5.3 is interleaved.
    let bad = String::from_utf8(config_json(&["full"], "")).unwrap();
    let bad = bad.replace("\"indexer_rope_interleave\":true", "\"indexer_rope_interleave\":false");
    let cfg = Mimo26fConfig::from_json(bad.as_bytes()).unwrap();
    assert!(cfg.check_w3_contract().is_err());

    // A layer-count/table mismatch is caught by check_shape.
    let mut bytes = config_json(&["full"], "");
    let text = String::from_utf8(bytes.clone()).unwrap();
    bytes = text.replace("\"num_hidden_layers\":1", "\"num_hidden_layers\":78").into_bytes();
    let cfg = Mimo26fConfig::from_json(&bytes).unwrap();
    assert!(cfg.check_shape().is_err());
}

#[test]
fn real_config_matches_the_official_numbers_if_available() {
    let Some(path) = std::env::var("IG_MIMO26F_CONFIG").ok().map(PathBuf::from) else {
        println!("SKIP real_config_matches...: IG_MIMO26F_CONFIG unset");
        return;
    };
    let cfg = Mimo26fConfig::load(&path).expect("load official config");
    cfg.check_w3_contract().expect("official config satisfies the config contract");
    assert_eq!(cfg.num_hidden_layers, 78);
    assert_eq!(cfg.num_nextn_predict_layers, 1);
    assert_eq!(cfg.full_layers(), OFFICIAL_FULL.to_vec());
    println!(
        "official config: full={:?} indexer_types={} index_topk={} theta={}",
        cfg.full_layers(),
        cfg.indexer_types.len(),
        cfg.index_topk,
        cfg.rope_theta
    );
}
