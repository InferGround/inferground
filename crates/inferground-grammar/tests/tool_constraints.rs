//! tool_choice constraints against SGLang 0.5.22's default grammar backend:
//! the llguidance grammars `glm47_assistant_lark`, `dsml_tool_lark` and (with
//! a strict tool) `tool_tag_lark` must give the masks xgrammar gives SGLang's
//! own GLM GBNF and model-native structural tags
//! (`tests/parity/gen_tool_constraints.py`), over the tokens both engines
//! treat as text. Checkpoint directories as in the other parity
//! tests; a missing or different tokenizer skips that family.

use std::path::{Path, PathBuf};

use inferground_grammar::dsml_tool_grammar::{dsml_tool_lark, DsmlDialect};
use inferground_grammar::glm_tool_grammar::glm47_assistant_lark;
use inferground_grammar::hy4_tool_grammar::{hy4_tool_lark, Hy4Choice, Hy4Tool};
use inferground_grammar::tool_tags::{tool_tag_lark, TagChoice, TagStyle, TagTool};
use inferground_grammar::{GrammarCompiler, GrammarSpec};
use serde_json::Value;
use sha2::{Digest, Sha256};

const FAMILIES: &[(&str, &str)] = &[
    ("glm", "IG_PARITY_GLM_DIR"),
    ("deepseek_v4", "IG_PARITY_DEEPSEEK_V4_DIR"),
    ("deepseek_v41", "IG_PARITY_DEEPSEEK_V41_DIR"),
];

/// Families checked against their own reference (Hy4: SGLang 74c6c8e,
/// `gen_tool_constraints_hy4.py`), run whenever their directory is set.
const OTHER_FAMILIES: &[(&str, &str)] = &[("hy4", "IG_PARITY_HY4_DIR")];

/// The checkpoint directory named by `var`. An unset variable skips the
/// family, unless `IG_PARITY_REQUIRE=1` asks for every family to be present.
fn checkpoint_dir(family: &str, var: &str) -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os(var) {
        return Some(PathBuf::from(dir));
    }
    let required = FAMILIES.iter().any(|(f, _)| *f == family);
    assert!(
        !required || std::env::var("IG_PARITY_REQUIRE").as_deref() != Ok("1"),
        "{family}: IG_PARITY_REQUIRE=1 but {var} is unset"
    );
    eprintln!("SKIP {family}: {var} is unset");
    None
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn lark_for(spec: &Value, compiler: &GrammarCompiler) -> String {
    let strings = |v: &Value| -> Vec<String> {
        v.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_owned()).collect()
    };
    match spec["kind"].as_str().unwrap() {
        "hy4" => {
            let tools: Vec<Hy4Tool> = spec["tools"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| Hy4Tool { name: t[0].as_str().unwrap().to_owned(), parameters: t[1].clone() })
                .collect();
            let choice = match &spec["choice"] {
                Value::String(c) if c == "auto" => Hy4Choice::Auto,
                Value::String(_) => Hy4Choice::Required,
                named => Hy4Choice::Named(named["named"].as_str().unwrap().to_owned()),
            };
            hy4_tool_lark(":opensource", &tools, &choice, spec["parallel"].as_bool().unwrap(), |m| compiler.special_token(m).is_some()).unwrap()
        }
        "glm47" => {
            let functions: Vec<(String, Value)> = spec["functions"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| (f[0].as_str().unwrap().to_owned(), f[1].clone()))
                .collect();
            glm47_assistant_lark(
                spec["thinking"].as_bool().unwrap(),
                &functions,
                spec["required"].as_bool().unwrap(),
                spec["parallel"].as_bool().unwrap(),
                |marker| compiler.special_token(marker).is_some(),
            )
            .unwrap()
        }
        "tags" => {
            let style = match spec["style"].as_str().unwrap() {
                "glm" => TagStyle::Glm,
                "dsml_v4" => TagStyle::Dsml(DsmlDialect::V4),
                _ => TagStyle::Dsml(DsmlDialect::V41),
            };
            let choice = match &spec["choice"] {
                Value::String(c) if c == "auto" => TagChoice::Auto,
                Value::String(_) => TagChoice::Required,
                named => TagChoice::Named(named["named"].as_str().unwrap().to_owned()),
            };
            let tools: Vec<TagTool> = spec["tools"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| TagTool { name: t[0].as_str().unwrap().to_owned(), parameters: t[1].clone(), strict: t[2].as_bool().unwrap() })
                .collect();
            tool_tag_lark(style, &tools, &choice, spec["parallel"].as_bool().unwrap(), |marker| {
                compiler.special_token(marker).is_some()
            })
            .unwrap()
        }
        _ => dsml_tool_lark(
            if spec["dialect"] == "v41" { DsmlDialect::V41 } else { DsmlDialect::V4 },
            &strings(&spec["tools"]),
            spec["named"].as_bool().unwrap(),
            spec["parallel"].as_bool().unwrap(),
        ),
    }
}

#[test]
fn tool_constraints_match_xgrammar() {
    for (family, var) in FAMILIES.iter().chain(OTHER_FAMILIES) {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/parity/fixtures/tool_constraints_{family}.json"));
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
        let compiler = GrammarCompiler::from_tokenizer_json(&json, Some(n_vocab), &eos).unwrap();
        let words = compiler.words();
        let mut keep = vec![u32::MAX; words];
        if !n_vocab.is_multiple_of(32) {
            keep[words - 1] = (1u32 << (n_vocab % 32)) - 1;
        }
        for t in fx["excluded"].as_array().unwrap() {
            let t = t.as_u64().unwrap() as usize;
            keep[t / 32] &= !(1 << (t % 32));
        }
        // Strict-schema cases also leave out the tokens whose `\/` escape or
        // U+007F llguidance's JSON strings refuse and xgrammar's accept.
        let mut keep_tags = keep.clone();
        for t in fx["excluded_tags"].as_array().unwrap() {
            let t = t.as_u64().unwrap() as usize;
            keep_tags[t / 32] &= !(1 << (t % 32));
        }
        let mut failures = Vec::new();
        let cases = fx["cases"].as_array().unwrap();
        for (i, case) in cases.iter().enumerate() {
            let keep = if case["spec"]["kind"] == "tags" { &keep_tags } else { &keep };
            let lark = lark_for(&case["spec"], &compiler);
            let handle = match compiler.compile(&GrammarSpec::Lark(lark)) {
                Ok(handle) => handle,
                Err(error) => {
                    failures.push(format!("{family} case#{i}: compile: {error}"));
                    continue;
                }
            };
            let mut row = vec![0u32; words];
            let mut ok = true;
            for (s, step) in case["steps"].as_array().unwrap().iter().enumerate() {
                let next = step["next"].as_u64().unwrap() as u32;
                if let Err(error) = handle.fill_mask(0, &mut row) {
                    failures.push(format!("{family} case#{i} step {s}: {error}"));
                    ok = false;
                    break;
                }
                let next_allowed = row[next as usize / 32] >> (next % 32) & 1 == 1;
                let normalized: Vec<u32> = row.iter().zip(keep).map(|(w, k)| w & k).collect();
                let count: u32 = normalized.iter().map(|w| w.count_ones()).sum();
                let bytes: Vec<u8> = normalized.iter().flat_map(|w| w.to_le_bytes()).collect();
                if count as u64 != step["count"].as_u64().unwrap()
                    || sha256_hex(&bytes) != step["sha256"].as_str().unwrap()
                    || next_allowed != step["next_allowed"].as_bool().unwrap()
                {
                    let detail = step["allow"].as_array().map(|want| {
                        let want: Vec<u64> = want.iter().map(|v| v.as_u64().unwrap()).collect();
                        let got: Vec<u64> = (0..n_vocab as u64)
                            .filter(|&t| normalized[t as usize / 32] >> (t % 32) & 1 == 1)
                            .collect();
                        let extra: Vec<_> = got.iter().filter(|t| !want.contains(t)).take(8).collect();
                        let missing: Vec<_> = want.iter().filter(|t| !got.contains(t)).take(8).collect();
                        format!(" extra {extra:?} missing {missing:?}")
                    });
                    failures.push(format!(
                        "{family} case#{i} step {s} (next {next}): count {count} want {}, next allowed {next_allowed}{}",
                        step["count"],
                        detail.unwrap_or_default()
                    ));
                    ok = false;
                    break;
                }
                handle.accept_token(next).unwrap();
            }
            if ok {
                handle.fill_mask(0, &mut row).unwrap();
                let eos_allowed = row[eos[0] as usize / 32] >> (eos[0] % 32) & 1 == 1;
                if eos_allowed != case["eos_allowed"].as_bool().unwrap() {
                    failures.push(format!("{family} case#{i}: EOS allowed {eos_allowed} at the end"));
                }
            }
        }
        eprintln!("tool constraints {family}: {} of {} cases match", cases.len() - failures.len(), cases.len());
        for failure in &failures {
            eprintln!("  MISMATCH {failure}");
        }
        assert!(failures.is_empty(), "{family}: {} mismatches", failures.len());
    }
}

/// Parameter values refuse text the tool-call parser would split on (both
/// deliberate departures from xgrammar): GLM strict values hold no GLM marker,
/// as SGLang's whole-turn GLM grammar; DSML values (strict and not) hold
/// neither the invoke nor the block closing tag, without which the parser
/// drops the whole call. Each fixture case gives a value prefix, a token, the
/// expected verdict and the reference engines' own.
#[test]
fn values_refuse_text_the_parser_splits_on() {
    for (family, var) in FAMILIES {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/parity/fixtures/tool_constraints_{family}.json"));
        let fx: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let Some(dir) = checkpoint_dir(family, var) else {
            continue;
        };
        let Ok(json) = std::fs::read_to_string(dir.join("tokenizer.json")) else {
            eprintln!("SKIP {family}: no tokenizer.json under {}", dir.display());
            continue;
        };
        if sha256_hex(json.as_bytes()) != fx["tokenizer_sha256"].as_str().unwrap() {
            eprintln!("SKIP {family}: tokenizer.json differs from the fixture's");
            continue;
        }
        let n_vocab = fx["n_vocab"].as_u64().unwrap() as usize;
        let eos: Vec<u32> = serde_json::from_value(fx["eos"].clone()).unwrap();
        let compiler = GrammarCompiler::from_tokenizer_json(&json, Some(n_vocab), &eos).unwrap();
        let cases = fx["value_marker_refusals"].as_array().unwrap();
        assert!(!cases.is_empty(), "{family}");
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let handle = compiler.compile(&GrammarSpec::Lark(lark_for(&case["spec"], &compiler))).unwrap();
            for t in case["prefix"].as_array().unwrap() {
                handle.accept_token(t.as_u64().unwrap() as u32).unwrap_or_else(|e| panic!("{family} {name}: prefix refused: {e}"));
            }
            let token = case["token"].as_u64().unwrap() as u32;
            let mut row = vec![0u32; compiler.words()];
            handle.fill_mask(0, &mut row).unwrap();
            let allowed = row[token as usize / 32] >> (token % 32) & 1 == 1;
            assert_eq!(allowed, case["allowed"].as_bool().unwrap(), "{family} {name}");
            if let Some(whole_turn) = case["sglang_whole_turn_allows"].as_bool() {
                assert_eq!(allowed, whole_turn, "{family} {name}: follows SGLang's whole-turn grammar");
            }
        }
        eprintln!("{family} value refusals: {} cases", cases.len());
    }
}
