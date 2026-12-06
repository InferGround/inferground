//! `glm47_assistant_grammar` against the GBNF SGLang 0.5.22's
//! `generate_glm_grammar` emits (`tests/parity/gen_tool_grammar.py`).

use inferground_grammar::gbnf::any_to_lark;
use inferground_grammar::glm_tool_grammar::glm47_assistant_grammar;
use serde_json::Value;
use sha2::{Digest, Sha256};

#[test]
fn glm_tool_grammar_matches_sglang() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/parity/fixtures/glm_tool_grammar.json");
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = fx["cases"].as_array().unwrap();
    let mut failures = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let functions: Vec<(String, Value)> = case["functions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| (f[0].as_str().unwrap().to_owned(), f[1].clone()))
            .collect();
        let got = glm47_assistant_grammar(
            case["thinking"].as_bool().unwrap(),
            &functions,
            case["required"].as_bool().unwrap(),
            case["parallel"].as_bool().unwrap(),
        )
        .unwrap();
        let sha = |text: &str| -> String { Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect() };
        if sha(&got) == case["grammar_sha256"].as_str().unwrap() {
            let lark = any_to_lark(&got).unwrap();
            if sha(&lark) != case["lark_sha256"].as_str().unwrap() {
                let detail = case["lark"].as_str().map(|want| {
                    let line = lark.lines().zip(want.lines()).position(|(a, b)| a != b).unwrap_or(0);
                    format!("line {line}: got {:?} want {:?}", lark.lines().nth(line), want.lines().nth(line))
                });
                failures.push(format!("case#{i}: lark differs {}", detail.unwrap_or_default()));
            }
            continue;
        }
        match case["grammar"].as_str() {
            Some(want) => {
                let line = got.lines().zip(want.lines()).position(|(a, b)| a != b).unwrap_or(0);
                failures.push(format!(
                    "case#{i}: first differing line {line}\n    got  {:?}\n    want {:?}",
                    got.lines().nth(line),
                    want.lines().nth(line)
                ));
            }
            None => failures.push(format!(
                "case#{i}: {} bytes, want {} bytes",
                got.len(),
                case["grammar_len"]
            )),
        }
    }
    eprintln!("glm tool grammar: {} of {} match", cases.len() - failures.len(), cases.len());
    for failure in &failures {
        eprintln!("  MISMATCH {failure}");
    }
    assert!(failures.is_empty());
}
