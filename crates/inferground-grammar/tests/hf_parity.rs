//! llguidance parity of `GrammarCompiler` / `GrammarHandle`: masks per step,
//! draft-chain masks and the HF token table, against the fixtures
//! `tests/parity/gen_grammar.py` writes from Python llguidance 1.9.1 as SGLang
//! 0.5.22 drives it. Checkpoint directories as in inferground-hf-tokenizer's parity
//! tests; a missing or different tokenizer skips that family.
//!
//! A regex or EBNF mask may also allow added tokens by their text, which
//! llguidance never does: exactly `GrammarCompiler::text_tokens`, left out of
//! the comparison (tests/added_token_text.rs covers them).

use std::path::{Path, PathBuf};

use inferground_grammar::{ByteTokenizer, GrammarCompiler, GrammarSpec};
use serde_json::Value;
use sha2::{Digest, Sha256};

const FAMILIES: &[(&str, &str)] = &[
    ("glm", "IG_PARITY_GLM_DIR"),
    ("deepseek_v4", "IG_PARITY_DEEPSEEK_V4_DIR"),
    ("deepseek_v41", "IG_PARITY_DEEPSEEK_V41_DIR"),
];

/// The checkpoint directory named by `var`. An unset variable skips the
/// family, unless `IG_PARITY_REQUIRE=1` asks for every family to be present.
fn checkpoint_dir(family: &str, var: &str) -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os(var) {
        return Some(PathBuf::from(dir));
    }
    assert!(std::env::var("IG_PARITY_REQUIRE").as_deref() != Ok("1"), "{family}: IG_PARITY_REQUIRE=1 but {var} is unset");
    eprintln!("SKIP {family}: {var} is unset");
    None
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn without(words: &[u32], tokens: &[u32]) -> Vec<u32> {
    let mut words = words.to_vec();
    for &t in tokens {
        words[t as usize / 32] &= !(1 << (t % 32));
    }
    words
}

fn digest(words: &[u32]) -> Value {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ones: u32 = words.iter().map(|w| w.count_ones()).sum();
    serde_json::json!([ones, sha256_hex(&bytes)])
}

#[test]
fn masks_match_llguidance() {
    for (family, var) in FAMILIES {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/parity/fixtures/grammar_{family}.json"));
        let fx: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let Some(dir) = checkpoint_dir(family, var) else {
            continue;
        };
        let Ok(json) = std::fs::read_to_string(dir.join("tokenizer.json")) else {
            eprintln!("SKIP {family}: no tokenizer.json under {} (set {var})", dir.display());
            continue;
        };
        if sha256_hex(json.as_bytes()) != fx["tokenizer_sha256"].as_str().unwrap() {
            eprintln!("SKIP {family}: tokenizer.json differs from the fixture's");
            continue;
        }
        let n_vocab = fx["n_vocab"].as_u64().unwrap() as usize;
        let eos: Vec<u32> = serde_json::from_value(fx["eos"].clone()).unwrap();
        let mut failures = Vec::new();

        // The token table: length-prefixed bytes of every token.
        let mut bt = ByteTokenizer::from_json_bytes(json.as_bytes()).unwrap();
        bt.set_eos_tokens(&eos);
        let env = bt.into_tok_env(Some(n_vocab)).unwrap();
        let trie = env.tok_trie();
        let mut table = Sha256::new();
        let mut specials = Vec::new();
        for t in 0..trie.vocab_size() as u32 {
            let bytes = trie.decode(&[t]);
            table.update((bytes.len() as u32).to_le_bytes());
            table.update(&bytes);
            if trie.is_special_token(t) {
                specials.push(t);
            }
        }
        let table: String = table.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if table != fx["token_table_sha256"].as_str().unwrap() {
            failures.push(format!("{family}: token table digest {table}"));
        }
        if serde_json::json!(specials) != fx["special_tokens"] {
            failures.push(format!("{family}: {} special tokens", specials.len()));
        }

        let compiler = GrammarCompiler::from_tokenizer_json(&json, Some(n_vocab), &eos).unwrap();
        let words = compiler.words();
        let cases = fx["cases"].as_array().unwrap();
        for (i, case) in cases.iter().enumerate() {
            let spec = match case["kind"].as_str().unwrap() {
                "json_schema" => GrammarSpec::JsonSchema(case["spec"].as_str().unwrap().to_owned()),
                "json_object" => GrammarSpec::JsonObject,
                "ebnf" => GrammarSpec::Ebnf(case["spec"].as_str().unwrap().to_owned()),
                _ => GrammarSpec::Regex(case["spec"].as_str().unwrap().to_owned()),
            };
            let text_tokens = match &spec {
                GrammarSpec::Regex(_) | GrammarSpec::Ebnf(_) => compiler.text_tokens(),
                _ => &[],
            };
            let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let handle = compiler.compile(&spec).unwrap();
            let mut row = vec![0u32; words];
            for (s, (&t, want)) in ids.iter().zip(case["steps"].as_array().unwrap()).enumerate() {
                handle.fill_mask(0, &mut row).unwrap();
                let allowed = row[t as usize / 32] >> (t % 32) & 1 == 1;
                // `[popcount, sha256, token t allowed]`, the fixture's shape.
                let mut got = digest(&without(&row, text_tokens));
                got.as_array_mut().unwrap().push(Value::Bool(allowed));
                if got != *want {
                    failures.push(format!("{family} case#{i} step {s}: {got} != {want}"));
                    break;
                }
                handle.accept_token(t).unwrap();
            }
            handle.fill_mask(0, &mut row).unwrap();
            let last = digest(&without(&row, text_tokens));
            if last != case["final"] {
                failures.push(format!("{family} case#{i}: final mask {last}"));
            }
            if Value::Bool(handle.is_accepting().unwrap()) != case["accepting"] {
                failures.push(format!("{family} case#{i}: accepting"));
            }

            let draft = &case["draft"];
            let prefix = draft["prefix"].as_u64().unwrap() as usize;
            let tokens: Vec<u32> = serde_json::from_value(draft["tokens"].clone()).unwrap();
            let handle = compiler.compile(&spec).unwrap();
            handle.accept_tokens(&ids[..prefix]).unwrap();
            let rows = tokens.len() + 1;
            let mut bitmap = vec![u32::MAX; rows * words];
            // `allocate_token_bitmask` fills every word with -1 (all-allow).
            let accepted = handle.fill_draft_masks(0, &tokens, &mut bitmap).unwrap();
            let got: Vec<Value> = bitmap
                .chunks(words)
                // Rows past the first illegal draft token stay all-allow.
                .map(|row| if row.iter().all(|&w| w == u32::MAX) { digest(row) } else { digest(&without(row, text_tokens)) })
                .collect();
            if Value::Array(got.clone()) != draft["rows"] {
                failures.push(format!("{family} case#{i}: draft rows {got:?}"));
            }
            if handle.validate_draft(&tokens).unwrap() as u64 != draft["validate"].as_u64().unwrap() {
                failures.push(format!("{family} case#{i}: validate_draft"));
            }
            let _ = accepted;
        }
        eprintln!("grammar {family}: {} cases, {} mismatches", cases.len(), failures.len());
        for failure in &failures {
            eprintln!("  MISMATCH {failure}");
        }
        assert!(failures.is_empty(), "{family}: {} mismatches", failures.len());
    }
}
