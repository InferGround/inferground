//! Positive oracle from the audited checkpoint.
//!
//! The expected names in `reports/dsv41f/w5-weight-audit/audit.json` were
//! produced by running the audit over the real 48-shard checkpoint, so this test
//! pins mapping decisions to real field names instead of hand-written samples.
//! A map edit that changes any recorded decision fails here until the audit is
//! regenerated.

use std::collections::BTreeSet;
use std::path::Path;

use ds41f_model::config::ModelConfig;
use ds41f_weights::names::{classify, Layout};

fn repo_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../..")
}

#[test]
fn real_checkpoint_names_keep_their_mapped_slots() {
    let report_path = repo_root().join("reports/dsv41f/w5-weight-audit/audit.json");
    let Ok(text) = std::fs::read_to_string(&report_path) else {
        eprintln!("skip: {} is absent", report_path.display());
        return;
    };
    let report: serde_json::Value = serde_json::from_str(&text).expect("audit report json");
    let config_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../ds41f-model/tests/fixtures/config.json");
    let config = ModelConfig::from_file(&config_path).expect("fixture config");
    let layout = Layout::new(config.num_hidden_layers, config.num_nextn_predict_layers);

    let samples = report["rule_usage"]["mapping_samples"]
        .as_array()
        .expect("rule_usage.mapping_samples");
    assert!(samples.len() > 100, "too few real-name samples: {}", samples.len());

    let mut tables: BTreeSet<&str> = BTreeSet::new();
    for sample in samples {
        let hf_name = sample["hf_name"].as_str().expect("hf_name");
        let internal = sample["internal"].as_str().expect("internal");
        let table = sample["table"].as_str().expect("table");
        let got = classify(hf_name, layout);
        assert_eq!(got.internal.as_deref(), Some(internal), "internal name for {hf_name}");
        assert_eq!(got.table, Some(table), "rule table for {hf_name}");
        tables.insert(table);
        // The old fallback kept the raw HF suffix; no internal name may do that.
        assert!(
            !internal.contains(".attn.wkv.") && !internal.contains(".ffn.experts."),
            "{hf_name} fell back to the raw suffix: {internal}"
        );
    }
    for table in [
        "layer_suffix",
        "head_suffix",
        "embed_suffix",
        "expert_rule",
        "scale_companion",
        "mtp_first",
        "mtp_last",
        "vision_prefix",
    ] {
        assert!(tables.contains(table), "no real-name sample exercised {table}");
    }
    for sample in samples {
        let hf_name = sample["hf_name"].as_str().expect("hf_name");
        if hf_name.ends_with(".scale") {
            assert_eq!(sample["table"], "scale_companion", "{hf_name}");
        }
    }
}
