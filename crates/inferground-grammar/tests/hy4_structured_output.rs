//! Structured output on the Hy4 vocabulary: a `json_schema` constraint behind
//! the reasoning gate of the `hunyuan` parser (its end tag `</think:opensource>`
//! is one added token), as the server builds it. Runs when
//! `IG_PARITY_HY4_DIR` names the checkpoint directory.

use std::path::PathBuf;
use std::sync::Arc;

use inferground_grammar::gate::ReasoningGate;
use inferground_grammar::{GrammarCompiler, GrammarSpec};

const SCHEMA: &str = r#"{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}"#;

fn compiler() -> Option<GrammarCompiler> {
    let Some(dir) = std::env::var_os("IG_PARITY_HY4_DIR").map(PathBuf::from) else {
        eprintln!("SKIP Hy4: IG_PARITY_HY4_DIR is unset");
        return None;
    };
    let config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let json = std::fs::read_to_string(dir.join("tokenizer.json")).unwrap();
    let vocab = config["vocab_size"].as_u64().unwrap() as usize;
    let eos = config["eos_token_id"].as_u64().unwrap() as u32;
    Some(GrammarCompiler::from_tokenizer_json(&json, Some(vocab), &[eos]).unwrap())
}

fn allowed(gate: &ReasoningGate, t: u32) -> bool {
    let mut row = vec![0u32; gate.words()];
    gate.fill_mask(0, &mut row).unwrap();
    row[t as usize / 32] >> (t % 32) & 1 == 1
}

#[test]
fn json_schema_follows_the_hy4_reasoning_block() {
    let Some(c) = compiler() else { return };
    let think_end = c.special_token("</think:opensource>").expect("the Hy4 think end is an added token");
    assert_eq!(think_end, 120030);
    let eos = c.eos_tokens()[0];
    let brace = c.text_token("{").unwrap();
    let mut gate = ReasoningGate::new(c.compile(&GrammarSpec::JsonSchema(SCHEMA.into())).unwrap(), Arc::new(c.reasoning_markers("</think:opensource>", None)), true);
    // Reasoning: free, the end tag included.
    let word = c.text_token("plan").unwrap();
    assert!(allowed(&gate, word) && allowed(&gate, think_end) && allowed(&gate, eos));
    gate.accept_tokens(&[word, think_end]).unwrap();
    assert!(gate.in_generation());
    // The answer: JSON only; no reasoning or tool markers, no EOS yet.
    assert!(allowed(&gate, brace));
    for marker in ["<think:opensource>", "</think:opensource>", "<tool_calls:opensource>"] {
        assert!(!allowed(&gate, c.special_token(marker).unwrap()), "{marker}");
    }
    assert!(!allowed(&gate, word) && !allowed(&gate, eos));
    for piece in ["{", "\"", "name", "\":", "\"", "Ann", "\",", "\"", "age", "\":", "3", "}"] {
        let t = c.text_token(piece).unwrap_or_else(|| panic!("{piece:?} is one token"));
        assert!(allowed(&gate, t), "{piece:?}");
        gate.accept_token(t).unwrap();
    }
    assert!(allowed(&gate, eos), "EOS ends a complete object");
}

#[test]
fn without_reasoning_the_schema_applies_from_the_first_token() {
    let Some(c) = compiler() else { return };
    let think_end = c.special_token("</think:opensource>").unwrap();
    // reasoning_effort no_think: the prompt already closed the block.
    let gate = ReasoningGate::new(c.compile(&GrammarSpec::JsonObject).unwrap(), Arc::new(c.reasoning_markers("</think:opensource>", None)), false);
    assert!(gate.in_generation());
    assert!(allowed(&gate, c.text_token("{").unwrap()));
    assert!(!allowed(&gate, think_end) && !allowed(&gate, c.text_token("plan").unwrap()));
}
