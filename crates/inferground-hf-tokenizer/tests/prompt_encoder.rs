//! A `PromptEncoder` that tokenizes as the tokenizer does leaves every render
//! unchanged: prompt text, token ids, reasoning switch and images, on the
//! chat fixtures' requests of each family whose checkpoint is present
//! (`IG_PARITY_<FAMILY>_DIR`, as in `parity.rs`), and always on a V4.1 and a
//! V4 stand-in tokenizer that needs no checkpoint.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use inferground_hf_tokenizer::{ChatFormat, ChatFormatter, HfError, HfResult, HfTokenizer, PromptEncoder};
use serde_json::{json, Value};

/// Tokenizes as the tokenizer does and counts its calls.
#[derive(Default)]
struct Forwarding {
    text: AtomicUsize,
    pieces: AtomicUsize,
}

impl PromptEncoder for Forwarding {
    fn encode_text(&self, tokenizer: &HfTokenizer, text: &str) -> HfResult<Vec<u32>> {
        self.text.fetch_add(1, Ordering::Relaxed);
        tokenizer.encode(text, false)
    }

    fn encode_pieces(&self, tokenizer: &HfTokenizer, pieces: &[(&str, bool)]) -> HfResult<Vec<u32>> {
        self.pieces.fetch_add(1, Ordering::Relaxed);
        let mut ids = Vec::new();
        for (piece, control) in pieces {
            assert!(*control || !piece.is_empty(), "an empty text piece");
            if *control {
                ids.push(tokenizer.token_to_id(piece).ok_or_else(|| HfError(format!("no id for {piece:?}")))?);
            } else {
                ids.extend(tokenizer.encode_plain(piece)?);
            }
        }
        Ok(ids)
    }
}

/// Renders every request with and without the forwarding encoder; returns
/// the differences and the encoder.
fn compare(format: ChatFormat, tok: &HfTokenizer, reasoning: Option<&str>, image_token: Option<&str>, requests: &[(String, Value)]) -> (Vec<String>, Arc<Forwarding>) {
    let mut plain = ChatFormatter::new(format, tok, reasoning).expect("formatter");
    let mut encoded = ChatFormatter::new(format, tok, reasoning).expect("formatter");
    plain.set_image_token(image_token.map(str::to_owned));
    encoded.set_image_token(image_token.map(str::to_owned));
    let forwarding = Arc::new(Forwarding::default());
    encoded.set_prompt_encoder(Some(forwarding.clone()));
    let mut diffs = Vec::new();
    for (name, request) in requests {
        let a = plain.render(tok, request, &HashMap::new());
        let b = encoded.render(tok, request, &HashMap::new());
        match (a, b) {
            (Ok(a), Ok(b)) if a == b => {}
            (Err(a), Err(b)) if a.to_string() == b.to_string() => {}
            (a, b) => diffs.push(format!("{name}: without {a:?}\n    with {b:?}")),
        }
    }
    (diffs, forwarding)
}

fn fixture_requests(file: &str) -> Vec<(String, Value)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/parity/fixtures").join(file);
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("fixture")).expect("JSON");
    fx["cases"].as_array().unwrap().iter().map(|c| (c["name"].as_str().unwrap().to_owned(), c["request"].clone())).collect()
}

#[test]
fn checkpoint_renders_are_unchanged() {
    let families = [
        ("IG_PARITY_DEEPSEEK_V41_DIR", "chat_deepseek_v41.json", "deepseek-v41"),
        ("IG_PARITY_DEEPSEEK_V4_DIR", "chat_deepseek_v4.json", "deepseek-v4"),
        ("IG_PARITY_GLM_DIR", "chat_glm.json", "glm45"),
        ("IG_PARITY_HY4_DIR", "chat_hy4.json", "hunyuan"),
        ("IG_PARITY_MIMO_DIR", "chat_mimo.json", "mimo"),
    ];
    for (var, file, reasoning) in families {
        let Some(dir) = std::env::var_os(var) else {
            eprintln!("SKIP {file}: {var} is unset");
            continue;
        };
        let dir = Path::new(&dir);
        let tok = HfTokenizer::from_dir(dir).expect("tokenizer");
        let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let format = ChatFormat::from_model_config(&config);
        let requests = fixture_requests(file);
        let (diffs, forwarding) = compare(format, &tok, Some(reasoning), None, &requests);
        assert!(diffs.is_empty(), "{file}: {} renders differ:\n{}", diffs.len(), diffs.join("\n"));
        let calls = forwarding.text.load(Ordering::Relaxed) + forwarding.pieces.load(Ordering::Relaxed);
        assert!(calls > 0, "{file}: the encoder was never called");
        eprintln!("{file}: {} requests, {calls} encoder calls, renders unchanged", requests.len());
    }
}

/// The control tokens of the DeepSeek V4 and V4.1 encoders, with stand-in ids.
const CONTROL: &[&str] = &[
    "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
    "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
    "<\u{ff5c}System\u{ff5c}>",
    "<\u{ff5c}User\u{ff5c}>",
    "<\u{ff5c}Assistant\u{ff5c}>",
    "<think>",
    "</think>",
    "\u{ff5c}DSML\u{ff5c}",
    "<\u{ff5c}latest_reminder\u{ff5c}>",
    "<\u{ff5c}deepseek_image\u{ff5c}>",
];

/// Control tokens plus one unknown id for every other character.
fn stand_in() -> HfTokenizer {
    let added: Vec<Value> = CONTROL
        .iter()
        .enumerate()
        .map(|(i, c)| json!({"id": 10 + i, "content": c, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}))
        .collect();
    let mut vocab: serde_json::Map<String, Value> = CONTROL.iter().enumerate().map(|(i, c)| (c.to_string(), json!(10 + i))).collect();
    vocab.insert("[UNK]".into(), json!(2));
    let json = json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "."}, "behavior": "Isolated", "invert": false},
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
    });
    HfTokenizer::from_json(&json.to_string(), None).expect("stand-in tokenizer")
}

#[test]
fn deepseek_stand_in_renders_are_unchanged() {
    let tok = stand_in();
    for (format, file, reasoning) in [
        (ChatFormat::DeepSeekV41, "chat_deepseek_v41.json", "deepseek-v41"),
        (ChatFormat::DeepSeekV4, "chat_deepseek_v4.json", "deepseek-v4"),
    ] {
        let requests = fixture_requests(file);
        let (diffs, forwarding) = compare(format, &tok, Some(reasoning), Some(CONTROL[9]), &requests);
        assert!(diffs.is_empty(), "{file}: {} renders differ:\n{}", diffs.len(), diffs.join("\n"));
        assert!(forwarding.pieces.load(Ordering::Relaxed) > 0, "{file}: the encoder was never called");
        assert_eq!(forwarding.text.load(Ordering::Relaxed), 0, "{file}: a DeepSeek prompt went through encode_text");
    }
}
