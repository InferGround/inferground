//! tool_choice constraints against SGLang 0.5.22's default grammar backend:
//! the llguidance grammars `glm47_assistant_lark`, `dsml_tool_lark` and (with
//! a strict tool) `tool_tag_lark` must give the masks xgrammar gives SGLang's
//! own GLM GBNF and model-native structural tags
//! (`tests/parity/gen_tool_constraints.py`), over the tokens both engines
//! treat as text. MiMo's forced calls are a JSON-array schema
//! (`json_tool_schema`, SGLang 0.5.23, `gen_tool_constraints_mimo.py`). Checkpoint directories as in the other parity
//! tests; a missing or different tokenizer skips that family.

use std::path::{Path, PathBuf};

use inferground_grammar::dsml_tool_grammar::{dsml_tool_lark, DsmlDialect};
use inferground_grammar::glm_tool_grammar::glm47_assistant_lark;
use inferground_grammar::hy4_tool_grammar::{hy4_tool_lark, Hy4Choice, Hy4Tool};
use inferground_grammar::json_tool_schema::{llguidance_schema, tool_call_array_schema, JsonTool};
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
/// `gen_tool_constraints_hy4.py`; MiMo: SGLang 0.5.23,
/// `gen_tool_constraints_mimo.py`), run whenever their directory is set.
const OTHER_FAMILIES: &[(&str, &str)] = &[("hy4", "IG_PARITY_HY4_DIR"), ("mimo", "IG_PARITY_MIMO_DIR")];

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

/// The tools and choice of a `json_array` spec, as the server passes them.
fn json_array_schema(spec: &Value) -> Result<Option<Value>, String> {
    let tools: Vec<JsonTool> = spec["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| JsonTool { name: t[0].as_str().unwrap().to_owned(), parameters: t[1].clone() })
        .collect();
    tool_call_array_schema(&tools, spec["named"].as_str(), spec["parallel"].as_bool().unwrap())
}

/// The grammar the server compiles for `spec`.
fn grammar_for(spec: &Value, compiler: &GrammarCompiler) -> GrammarSpec {
    if spec["kind"] == "json_array" {
        let schema = json_array_schema(spec).unwrap().expect("the named tool is offered");
        return GrammarSpec::JsonSchema(llguidance_schema(&schema).to_string());
    }
    GrammarSpec::Lark(lark_for(spec, compiler))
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

/// Where a JSON schema forces the next text, llguidance allows only the
/// longest token that spells it and xgrammar also its shorter prefixes (both
/// lead to the same text). True when `got` is `want` less such prefixes: every
/// token missing from it spells a proper prefix of a token it has. Needs the
/// fixture's `token_text` (MiMo only).
fn forced_text_only(fx: &Value, step: &Value, got_words: &[u32]) -> bool {
    let (Some(want), Some(text)) = (step["allow"].as_array(), fx["token_text"].as_object()) else {
        return false;
    };
    let want: Vec<u64> = want.iter().map(|v| v.as_u64().unwrap()).collect();
    let got: Vec<u64> = (0..got_words.len() as u64 * 32).filter(|&t| got_words[t as usize / 32] >> (t % 32) & 1 == 1).collect();
    let text_of = |t: u64| text[&t.to_string()].as_str().unwrap();
    !got.is_empty()
        && got.iter().all(|t| want.contains(t))
        && want
            .iter()
            .filter(|t| !got.contains(t))
            .all(|&m| got.iter().any(|&g| text_of(g).len() > text_of(m).len() && text_of(g).starts_with(text_of(m))))
}

/// An `integer` right after its `-`: llguidance also allows `0` (JSON `-0`),
/// which xgrammar refuses. True when that is the only difference. Needs the
/// fixture's `minus_tokens` and `zero_token` (MiMo only).
fn negative_zero_only(fx: &Value, case: &Value, s: usize, step: &Value, got_words: &[u32]) -> bool {
    let (Some(want), Some(minus), Some(zero)) = (step["allow"].as_array(), fx["minus_tokens"].as_array(), fx["zero_token"].as_u64()) else {
        return false;
    };
    let want: Vec<u64> = want.iter().map(|v| v.as_u64().unwrap()).collect();
    let got: Vec<u64> = (0..got_words.len() as u64 * 32).filter(|&t| got_words[t as usize / 32] >> (t % 32) & 1 == 1).collect();
    let extra: Vec<u64> = got.iter().copied().filter(|t| !want.contains(t)).collect();
    s > 0 && minus.contains(&case["ids"][s - 1]) && want.iter().all(|t| got.contains(t)) && extra == [zero]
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
            let handle = match compiler.compile(&grammar_for(&case["spec"], &compiler)) {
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
                let same = count as u64 == step["count"].as_u64().unwrap() && sha256_hex(&bytes) == step["sha256"].as_str().unwrap();
                let tolerated = case["spec"]["kind"] == "json_array"
                    && (forced_text_only(&fx, step, &normalized) || negative_zero_only(&fx, case, s, step, &normalized));
                if (!same && !tolerated) || next_allowed != step["next_allowed"].as_bool().unwrap() {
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
            let handle = compiler.compile(&grammar_for(&case["spec"], &compiler)).unwrap();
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

/// The JSON-array schema of MiMo's forced calls is SGLang's, including the
/// error on conflicting `$defs`; it needs no checkpoint.
#[test]
fn json_array_schemas_match_sglang() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/parity/fixtures/tool_constraints_mimo.json");
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let cases = fx["schema_cases"].as_array().unwrap();
    assert!(cases.len() >= 10);
    for (i, case) in cases.iter().enumerate() {
        match json_array_schema(&case["spec"]) {
            Ok(schema) => {
                assert!(case["error"].is_null(), "case#{i}: SGLang raises {}", case["error"]);
                assert_eq!(schema.as_ref(), Some(&case["schema"]), "case#{i}");
                // Key order too: llguidance generates properties in schema order.
                assert_eq!(serde_json::to_string(&schema).unwrap(), serde_json::to_string(&case["schema"]).unwrap(), "case#{i}");
            }
            Err(error) => {
                let want = case["error"].as_str().unwrap_or_else(|| panic!("case#{i}: {error}"));
                assert!(want.ends_with(&error), "case#{i}: {error} vs {want}");
            }
        }
    }
}

/// A tool without `parameters` (SGLang's `None`) reaches the constraints as
/// `null`. GLM (`func.parameters or {}`), the strict tags (xgrammar's
/// `_get_function_parameters`: unconstrained) and Hy4 (`parameters or {}`)
/// build the same grammar for it as for `{"type": "object"}`, the default
/// it had before; the JSON-array schema of MiMo gives it SGLang's empty
/// object schema.
#[test]
fn absent_parameters_build_the_grammars_they_did() {
    let object = serde_json::json!({"type": "object"});
    let weather = serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]});
    let special = |m: &str| m.starts_with("<|") || m.ends_with(":opensource>");
    for (think, required, parallel) in [(true, true, true), (false, false, true), (false, true, false)] {
        let glm = |p: &Value| {
            glm47_assistant_lark(think, &[("w".into(), weather.clone()), ("f".into(), p.clone())], required, parallel, special).unwrap()
        };
        assert_eq!(glm(&Value::Null), glm(&object));
    }
    for style in [TagStyle::Glm, TagStyle::Dsml(DsmlDialect::V4), TagStyle::Dsml(DsmlDialect::V41)] {
        for choice in [TagChoice::Auto, TagChoice::Required, TagChoice::Named("f".into())] {
            for strict in [true, false] {
                let tags = |p: &Value| {
                    let tools = [TagTool { name: "w".into(), parameters: weather.clone(), strict: true }, TagTool { name: "f".into(), parameters: p.clone(), strict }];
                    tool_tag_lark(style, &tools, &choice, true, special).unwrap()
                };
                assert_eq!(tags(&Value::Null), tags(&object), "{style:?} {choice:?} strict {strict}");
            }
        }
    }
    for choice in [Hy4Choice::Auto, Hy4Choice::Required, Hy4Choice::Named("f".into())] {
        let hy4 = |p: &Value| {
            let tools = [Hy4Tool { name: "w".into(), parameters: weather.clone() }, Hy4Tool { name: "f".into(), parameters: p.clone() }];
            hy4_tool_lark(":opensource", &tools, &choice, true, special).unwrap()
        };
        assert_eq!(hy4(&Value::Null), hy4(&object), "{choice:?}");
    }
    let tools = [JsonTool { name: "f".into(), parameters: Value::Null }];
    let schema = tool_call_array_schema(&tools, None, true).unwrap().unwrap();
    assert_eq!(schema["items"]["anyOf"][0]["properties"]["parameters"], serde_json::json!({"type": "object", "properties": {}}));
}
