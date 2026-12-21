//! SGLang parity of the `hf` front end: tokenizer round trips and incremental
//! detokenization, chat-template rendering, and the tool-call / reasoning
//! parsers, against the fixtures `tests/parity/gen_*.py` writes from SGLang
//! 0.5.22 on the local checkpoints.
//!
//! The checkpoint directories come from `IG_PARITY_<FAMILY>_DIR` (defaults as
//! in `tests/parity/common.py`). A family whose tokenizer is missing, or whose
//! `tokenizer.json` differs from the one the fixture was made with, is skipped
//! with a note. Every mismatch is listed before the test fails.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use inferground_hf_tokenizer::parse::{ReasoningOptions, ReasoningParser, ToolCallParser};
use inferground_hf_tokenizer::{ChatFormat, ChatFormatter, HfTokenizer, IncrementalDetokenizer};
use serde_json::Value;
use sha2::{Digest, Sha256};

const FAMILIES: &[(&str, &str)] = &[
    ("glm", "IG_PARITY_GLM_DIR"),
    ("deepseek_v4", "IG_PARITY_DEEPSEEK_V4_DIR"),
    ("deepseek_v41", "IG_PARITY_DEEPSEEK_V41_DIR"),
];

/// Families checked only against their own reference fixtures (not SGLang's
/// generators): Hy4 against vLLM (`gen_chat_hy4.py`).
const OTHER_FAMILIES: &[(&str, &str)] = &[("hy4", "IG_PARITY_HY4_DIR"), ("mimo", "IG_PARITY_MIMO_DIR")];

/// The checkpoint directory named by `var`. An unset variable skips the
/// family, unless `IG_PARITY_REQUIRE=1` asks for every family to be present.
fn checkpoint_dir(family: &str, var: &str) -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os(var) {
        return Some(PathBuf::from(dir));
    }
    // `IG_PARITY_REQUIRE=1` covers the SGLang 0.5.22 families; the others
    // (Hy4) run whenever their directory is set.
    let required = FAMILIES.iter().any(|(f, _)| *f == family);
    assert!(
        !required || std::env::var("IG_PARITY_REQUIRE").as_deref() != Ok("1"),
        "{family}: IG_PARITY_REQUIRE=1 but {var} is unset"
    );
    eprintln!("SKIP {family}: {var} is unset");
    None
}

fn fixture(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/parity/fixtures").join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
        .expect("fixture is JSON")
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn ids_sha256(ids: &[u32]) -> String {
    let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    sha256_hex(&bytes)
}

/// The family's checkpoint directory and tokenizer, when present and the one
/// the fixture was generated with.
fn checkpoint(family: &str, fixture: &Value) -> Option<(PathBuf, HfTokenizer)> {
    let (_, var) = FAMILIES.iter().chain(OTHER_FAMILIES).find(|(f, _)| *f == family).expect("known family");
    let dir = checkpoint_dir(family, var)?;
    let Ok(bytes) = std::fs::read(dir.join("tokenizer.json")) else {
        eprintln!("SKIP {family}: no tokenizer.json under {} (set {var})", dir.display());
        return None;
    };
    if let Some(want) = fixture["tokenizer_sha256"].as_str() {
        if sha256_hex(&bytes) != want {
            let what = format!("{family}: tokenizer.json under {} is not the fixture's ({want})", dir.display());
            assert!(std::env::var("IG_PARITY_REQUIRE").as_deref() != Ok("1"), "{what}, and IG_PARITY_REQUIRE=1");
            eprintln!("SKIP {what}");
            return None;
        }
    }
    let tokenizer = HfTokenizer::from_dir(&dir).expect("tokenizer loads");
    Some((dir, tokenizer))
}

fn report(what: &str, total: usize, failures: &[String]) {
    eprintln!("{what}: {} of {total} match", total - failures.len());
    for failure in failures.iter().take(40) {
        eprintln!("  MISMATCH {failure}");
    }
    assert!(failures.is_empty(), "{what}: {} mismatches", failures.len());
}

#[test]
fn tokenizer_round_trip_and_streaming_match_sglang() {
    for (family, _) in FAMILIES.iter().chain(OTHER_FAMILIES) {
        let fx = fixture(&format!("tokenize_{family}.json"));
        let Some((_, tok)) = checkpoint(family, &fx) else { continue };
        let tail: Vec<u32> = serde_json::from_value(fx["prompt_tail"].clone()).unwrap();
        let mut failures = Vec::new();
        let cases = fx["cases"].as_array().unwrap();
        for (i, case) in cases.iter().enumerate() {
            let text = case["text"].as_str().unwrap();
            let want: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let got = tok.encode(text, false).unwrap();
            if got != want {
                failures.push(format!("{family}#{i} encode {text:?}: {got:?} != {want:?}"));
                continue;
            }
            let decoded = case["decoded"].as_str().unwrap_or(text);
            if tok.decode(&want, false).unwrap() != decoded {
                failures.push(format!("{family}#{i} decode {text:?}"));
            }
            let decoded_skip = case["decoded_skip"].as_str().unwrap_or(decoded);
            if tok.decode(&want, true).unwrap() != decoded_skip {
                failures.push(format!("{family}#{i} decode(skip_special) {text:?}"));
            }
            let Some(stream) = case["stream"].as_array() else { continue };
            let steps: Vec<usize> = serde_json::from_value(case["steps"].clone()).unwrap();
            let mut detok = IncrementalDetokenizer::new(&tail, true);
            let mut pos = 0;
            let mut chunks = Vec::new();
            for (s, &n) in steps.iter().enumerate() {
                let ids = &want[pos..pos + n];
                pos += n;
                let chunk = if s + 1 == steps.len() {
                    detok.finish(&tok, ids, None, false).unwrap()
                } else {
                    detok.push(&tok, ids).unwrap()
                };
                chunks.push(Value::String(chunk));
            }
            if chunks != *stream {
                failures.push(format!("{family}#{i} stream {text:?}: {chunks:?} != {stream:?}"));
            }
        }
        report(&format!("tokenize {family}"), cases.len(), &failures);
    }
}

#[test]
fn chat_templates_match_sglang() {
    for (family, _) in FAMILIES {
        check_chat_fixture(family, &format!("chat_{family}.json"));
    }
}

/// sha256 of the DeepSeek-V4.1-Flash `tokenizer.json` the fixtures are made
/// with: the one in HF deepseek-ai/DeepSeek-V4.1-Flash-1017, the repository of
/// the checkpoint InferGround serves.
const DEEPSEEK_V41_TOKENIZER_SHA256: &str = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b";

/// The `added_tokens` (id, content, special) where the -1017 repository's file differs
/// from the earlier 0731 `tokenizer.json`. The V4.1 encoder writes the System
/// and deepseek_image tokens (the first two); the 0731 file has other tokens
/// at those ids and encodes the two as plain text.
const DEEPSEEK_V41_ADDED_TOKENS: &[(u32, &str, bool)] = &[
    (128799, "<\u{ff5c}System\u{ff5c}>", false),
    (129264, "<\u{ff5c}deepseek_image\u{ff5c}>", false),
    (129265, "<|place_holder_mm_span_0436|>", false),
    (129266, "<|place_holder_mm_span_0437|>", false),
    (129267, "<|place_holder_mm_span_0438|>", false),
    (129268, "<|place_holder_mm_span_0439|>", false),
    (129269, "<|place_holder_mm_span_0440|>", false),
    (129270, "<|place_holder_mm_span_0441|>", false),
    (129279, "<|place_holder_mm_span_0442|>", true),
];

/// Every V4.1-Flash fixture is made with the -1017 repository's tokenizer, and the
/// tokenizer under `IG_PARITY_DEEPSEEK_V41_DIR` is that one: a checkout
/// pointed at the 0731 file fails here instead of skipping.
#[test]
fn deepseek_v41_uses_the_hf_release_tokenizer() {
    let mut pinned = 0;
    for name in [
        "tokenize_deepseek_v41.json",
        "chat_deepseek_v41.json",
        "chat_rf297_deepseek_v41.json",
        "chat_official_deepseek_v41.json",
        "chat_official_deepseek_v41_1214.json",
    ] {
        let sha = fixture(name)["tokenizer_sha256"].as_str().map(str::to_owned);
        assert_eq!(sha.as_deref(), Some(DEEPSEEK_V41_TOKENIZER_SHA256), "{name} was made with another tokenizer.json");
        pinned += 1;
    }
    assert_eq!(pinned, 5);
    let Some(dir) = checkpoint_dir("deepseek_v41", "IG_PARITY_DEEPSEEK_V41_DIR") else { return };
    let bytes = std::fs::read(dir.join("tokenizer.json")).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let json: Value = serde_json::from_slice(&bytes).expect("tokenizer.json is JSON");
    let added: HashMap<u64, (&str, bool)> = json["added_tokens"]
        .as_array()
        .expect("added_tokens")
        .iter()
        .map(|t| (t["id"].as_u64().unwrap(), (t["content"].as_str().unwrap(), t["special"].as_bool().unwrap())))
        .collect();
    let tokenizer = HfTokenizer::from_dir(&dir).expect("tokenizer loads");
    let mut failures = Vec::new();
    for &(id, content, special) in DEEPSEEK_V41_ADDED_TOKENS {
        if added.get(&u64::from(id)) != Some(&(content, special)) {
            failures.push(format!("added token {id}: want {content:?} special={special}, have {:?}", added.get(&u64::from(id))));
        }
        if tokenizer.token_to_id(content) != Some(id) {
            failures.push(format!("token_to_id({content:?}) = {:?}, want {id}", tokenizer.token_to_id(content)));
        }
    }
    for &(id, content, _) in &DEEPSEEK_V41_ADDED_TOKENS[..2] {
        let ids = tokenizer.encode(content, false).expect("encodes");
        if ids != [id] {
            failures.push(format!("encode({content:?}) = {ids:?}, want [{id}]"));
        }
    }
    if sha256_hex(&bytes) != DEEPSEEK_V41_TOKENIZER_SHA256 {
        failures.push(format!("{}/tokenizer.json sha256 {} is not the -1017 repository's", dir.display(), sha256_hex(&bytes)));
    }
    // Two checks per added token, two encodes, the sha.
    let checks = 2 * DEEPSEEK_V41_ADDED_TOKENS.len() + 2 + 1;
    report(&format!("deepseek_v41 tokenizer checks ({})", dir.display()), checks, &failures);
}

/// DeepSeek-V4.1-Flash requests against the checkpoint's own encoder (HF
/// deepseek-ai/DeepSeek-V4.1-Flash-1017 `encoding/encoding.py`,
/// `gen_chat_official_v41.py`): prompt text, tokens and image order. InferGround
/// follows it where it differs from SGLang (tool-result-only turns, image
/// order after sorting tool results).
#[test]
fn chat_matches_the_official_v41_encoder() {
    check_chat_fixture("deepseek_v41", "chat_official_deepseek_v41.json");
}

/// DeepSeek-V4.1-Flash requests against the -1214 encoder (HF
/// deepseek-ai/DeepSeek-V4.1-Flash-1214 `encoding/encoding.py` with its
/// `tokenize_prompt`, `gen_chat_official_v41_1214.py`). The text is the -1017
/// encoder's; the token ids keep only the template's own control tokens:
/// special-token spellings a client writes into user text, a system prompt, a
/// tool result or a tool schema encode as ordinary text, and in assistant
/// content, reasoning and tool-call arguments only the eight grounding markers
/// keep their ids.
#[test]
fn chat_matches_the_v41_1214_encoder() {
    check_chat_fixture("deepseek_v41", "chat_official_deepseek_v41_1214.json");
}

/// V4.1 requests whose client text holds no special-token spelling keep the
/// ids the whole-text encode gives (the tokenization before `tokenize_prompt`),
/// bit for bit; the others, and only they, get other ids. On the -1214
/// fixture "the others" are the cases its generator marks
/// `plain_encode_differs`; on the earlier fixtures, `special_token_text`.
#[test]
fn v41_ordinary_requests_keep_their_token_ids() {
    check_ordinary_ids(
        "deepseek_v41",
        "deepseek-v41",
        &[
            "chat_official_deepseek_v41_1214.json",
            "chat_official_deepseek_v41.json",
            "chat_deepseek_v41.json",
            "chat_rf297_deepseek_v41.json",
        ],
    );
}

/// The same for DeepSeek-V4 (Pro), whose tokenization follows SGLang's
/// token-first deepseek-recipe: the recipe fixture marks its cases
/// `plain_encode_differs`; on the earlier fixtures the others are
/// `special_token_text`.
#[test]
fn v4_ordinary_requests_keep_their_token_ids() {
    check_ordinary_ids(
        "deepseek_v4",
        "deepseek-v4",
        &["chat_recipe_deepseek_v4.json", "chat_deepseek_v4.json", "chat_rf297_deepseek_v4.json"],
    );
}

fn check_ordinary_ids(family: &str, reasoning: &str, names: &[&str]) {
    for &name in names {
        let fx = fixture(name);
        let Some((dir, tok)) = checkpoint(family, &fx) else { return };
        let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let mut formatter = ChatFormatter::new(ChatFormat::from_model_config(&config), &tok, Some(reasoning)).expect("formatter");
        formatter.set_image_token(fx["image_token"].as_str().map(str::to_owned));
        let (mut kept, mut changed, mut failures) = (0, 0, Vec::new());
        for case in fx["cases"].as_array().unwrap() {
            if case.get("error").is_some() {
                continue;
            }
            let case_name = case["name"].as_str().unwrap();
            let prompt = formatter.render(&tok, &case["request"], &HashMap::new()).expect("renders");
            let whole = tok.encode(&prompt.text, true).expect("encodes");
            let may_change = match case.get("plain_encode_differs") {
                Some(flag) => flag.as_bool().unwrap(),
                None => follows_v41_1214_tokens(family, name, case_name),
            };
            match (prompt.token_ids == whole, may_change) {
                (true, false) => kept += 1,
                (false, true) => changed += 1,
                (true, true) => failures.push(format!("{case_name}: expected other ids than the whole-text encode")),
                (false, false) => failures.push(format!("{case_name}: ids changed")),
            }
        }
        report(&format!("{family} ordinary ids {name} ({kept} kept, {changed} changed)"), kept + changed + failures.len(), &failures);
    }
}

/// DeepSeek-V4 (Pro) requests with special-token spellings in every field a
/// client writes, against SGLang 0.5.23's deepseek-recipe (`dsv4`, the encoder
/// of the Pro reference 297e54fd; `gen_chat_pro_recipe.py`): prompt text and
/// token ids. Only the template's control tokens keep their ids; the grounding
/// markers do too in assistant content, reasoning and a continued assistant
/// message, but not in tool-call arguments.
#[test]
fn pro_chat_matches_the_sglang_recipe() {
    let fx = fixture("chat_recipe_deepseek_v4.json");
    let Some((dir, tok)) = checkpoint("deepseek_v4", &fx) else { return };
    let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let formatter = ChatFormatter::new(ChatFormat::from_model_config(&config), &tok, Some("deepseek-v4")).expect("formatter");
    let cases = fx["cases"].as_array().unwrap();
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        match formatter.render(&tok, &case["request"], &HashMap::new()) {
            Err(error) => failures.push(format!("{name}: {error}")),
            Ok(prompt) if prompt.text != case["prompt"].as_str().unwrap() => {
                failures.push(format!("{name}: text\n    got  {:?}\n    want {:?}", prompt.text, case["prompt"]))
            }
            Ok(prompt) => {
                if prompt.token_ids.len() as u64 != case["token_count"].as_u64().unwrap()
                    || ids_sha256(&prompt.token_ids) != case["token_sha256"].as_str().unwrap()
                {
                    failures.push(format!("{name}: token ids differ ({} tokens)", prompt.token_ids.len()));
                }
            }
        }
    }
    report("chat deepseek_v4 (chat_recipe_deepseek_v4.json)", cases.len(), &failures);
}

/// The DeepSeek-V4 json_schema response_format prompt, against the Pro
/// reference (SGLang 297e54fd, `gen_chat_pro297.py`).
#[test]
fn response_format_prompts_match_the_pro_reference() {
    for family in ["deepseek_v4", "deepseek_v41"] {
        check_chat_fixture(family, &format!("chat_rf297_{family}.json"));
    }
}

/// Hy4 requests against its primary reference, SGLang 74c6c8e
/// (`gen_chat_hy4.py`): prompt text, tokens, the reasoning state and the
/// image order. `chat_hy4_vllm.json` records the same requests on vLLM
/// 5790aa8, the secondary reference; it is not a test target.
#[test]
fn hy4_chat_matches_sglang() {
    check_chat_fixture("hy4", "chat_hy4.json");
}

/// MiMo-V2.6-Flash requests against SGLang 0.5.23 (`gen_chat_mimo.py`): the
/// checkpoint's own template, with `--reasoning-parser mimo`.
#[test]
fn mimo_chat_matches_sglang() {
    check_chat_fixture("mimo", "chat_mimo.json");
}

/// A function tool may leave `parameters` out (SGLang: `Optional[object] =
/// None`); it then renders as `"parameters": null` after the fields the
/// client sent (with `"description": null` before it when that is left out
/// too), the place `model_dump` gives it (declaration order in 0.5.22; the
/// client's order, then the rest, where SGLang keeps it). MiMo
/// and Hy4 record such requests on their references; this covers the
/// families whose fixtures do not, on every fixture request with tools.
#[test]
fn missing_tool_parameters_render_as_null() {
    for (family, name) in [
        ("glm", "chat_glm.json"),
        ("deepseek_v4", "chat_deepseek_v4.json"),
        ("deepseek_v41", "chat_deepseek_v41.json"),
        ("deepseek_v41", "chat_official_deepseek_v41.json"),
        ("hy4", "chat_hy4.json"),
        ("mimo", "chat_mimo.json"),
    ] {
        let fx = fixture(name);
        let Some((dir, tok)) = checkpoint(family, &fx) else { continue };
        let config: Value = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_else(|| fx["config"].clone());
        let reasoning = match family {
            "glm" => "glm45",
            "deepseek_v4" => "deepseek-v4",
            "hy4" => "hunyuan",
            "mimo" => "mimo",
            _ => "deepseek-v41",
        };
        let mut formatter = ChatFormatter::new(ChatFormat::from_model_config(&config), &tok, Some(reasoning)).expect("formatter");
        formatter.set_image_token(fx["image_token"].as_str().map(str::to_owned));
        let defaults = HashMap::new();
        let (mut checked, mut failures) = (0, Vec::new());
        for case in fx["cases"].as_array().unwrap() {
            let has_params = case["request"]["tools"]
                .as_array()
                .is_some_and(|t| t.iter().any(|t| t["function"].get("parameters").is_some()));
            if !has_params || case.get("error").is_some() {
                continue;
            }
            let (mut missing, mut null) = (case["request"].clone(), case["request"].clone());
            for (m, n) in missing["tools"].as_array_mut().unwrap().iter_mut().zip(null["tools"].as_array_mut().unwrap()) {
                m["function"].as_object_mut().unwrap().remove("parameters");
                // The fields the client left out follow its own, in
                // declaration order: `description`, then `parameters`.
                let f = n["function"].as_object_mut().unwrap();
                f.remove("parameters");
                f.entry("description").or_insert(Value::Null);
                f.insert("parameters".into(), Value::Null);
            }
            let render = |r: &Value| formatter.render(&tok, r, &defaults).map(|p| (p.text, p.token_ids)).map_err(|e| format!("{e:#}"));
            let case_name = case["name"].as_str().unwrap();
            match (render(&missing), render(&null)) {
                (Ok(a), Ok(b)) if a == b => checked += 1,
                (a, b) => failures.push(format!("{family}/{case_name}: missing {:?}\n    null {:?}", a.map(|x| x.0), b.map(|x| x.0))),
            }
        }
        assert!(checked > 0 || !failures.is_empty(), "{name}: no request with tools");
        report(&format!("missing parameters {name}"), checked + failures.len(), &failures);
    }
}

/// V4.1 and V4 cases of the fixtures recorded with the whole-text encode that
/// write special-token spellings into user text: their text still matches,
/// but their tokens now follow the token-first encode (special-token
/// spellings in user text encode as ordinary text), which
/// `chat_official_deepseek_v41_1214.json` and `chat_recipe_deepseek_v4.json`
/// check on such requests.
fn follows_v41_1214_tokens(family: &str, fixture_name: &str, case: &str) -> bool {
    let token_first_fixture = match family {
        "deepseek_v41" => "chat_official_deepseek_v41_1214.json",
        "deepseek_v4" => "chat_recipe_deepseek_v4.json",
        _ => return false,
    };
    fixture_name != token_first_fixture
        && case.rsplit('/').next().is_some_and(|c| c == "special_token_text" || c.starts_with("special_token_text."))
}

fn check_chat_fixture(family: &str, name: &str) {
    let fixture_name = name;
    {
        let fx = fixture(name);
        let Some((dir, tok)) = checkpoint(family, &fx) else { return };
        let config: Value = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_else(|| fx["config"].clone());
        let format = ChatFormat::from_model_config(&config);
        let reasoning = match family {
            "glm" => "glm45",
            "deepseek_v4" => "deepseek-v4",
            "hy4" => "hunyuan",
            "mimo" => "mimo",
            _ => "deepseek-v41",
        };
        let mut formatter = ChatFormatter::new(format, &tok, Some(reasoning)).expect("formatter");
        // Fixtures with images name the model's image token, as the server
        // sets it from the checkpoint's image token id.
        formatter.set_image_token(fx["image_token"].as_str().map(str::to_owned));
        let defaults = HashMap::new();
        let mut failures = Vec::new();
        let cases = fx["cases"].as_array().unwrap();
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let rendered = formatter.render(&tok, &case["request"], &defaults);
            match (rendered, case.get("error")) {
                (Err(_), Some(_)) => {}
                (Ok(_), Some(error)) => failures.push(format!("{family}/{name}: SGLang rejects it ({error})")),
                (Err(error), None) => failures.push(format!("{family}/{name}: {error}")),
                (Ok(prompt), None) => {
                    let want_text = format!(
                        "{}{}",
                        case["prompt"].as_str().unwrap_or(""),
                        case["prefix"].as_str().unwrap_or("")
                    );
                    if prompt.text != want_text {
                        failures.push(format!("{family}/{name}: text\n    got  {:?}\n    want {want_text:?}", prompt.text));
                    } else if follows_v41_1214_tokens(family, fixture_name, name) {
                        // Recorded with the whole text tokenized at once; the
                        // -1214 fixture holds the same request with its tokens.
                    } else if prompt.token_ids.len() as u64 != case["token_count"].as_u64().unwrap()
                        || ids_sha256(&prompt.token_ids) != case["token_sha256"].as_str().unwrap()
                    {
                        failures.push(format!("{family}/{name}: token ids differ ({} tokens)", prompt.token_ids.len()));
                    } else if prompt.force_reasoning != case["force_reasoning"].as_bool().unwrap() {
                        failures.push(format!("{family}/{name}: force_reasoning {}", prompt.force_reasoning));
                    } else if let Some(want) = case.get("images") {
                        let want: Vec<&str> = want.as_array().unwrap().iter().map(|u| u.as_str().unwrap()).collect();
                        if prompt.images != want {
                            failures.push(format!("{family}/{name}: images\n    got  {:?}\n    want {want:?}", prompt.images));
                        }
                    }
                }
            }
        }
        report(&format!("chat {family} ({name})"), cases.len(), &failures);
    }
}

/// Hy4's image markers, as the chat template spells them, tokenize to one id
/// each (start, pad, end; the newline id never appears in a prompt), and a
/// rendered image request carries exactly start + one pad + end per image:
/// the single pad the model's image preprocessor expands.
#[test]
fn hy4_image_markers_are_single_tokens() {
    let fx = fixture("chat_hy4.json");
    let Some((dir, tok)) = checkpoint("hy4", &fx) else { return };
    let markers = [
        ("<\u{ff5c}hy_image\u{2581}start:opensource\u{ff5c}>", 120118),
        ("<\u{ff5c}hy_image\u{2581}pad:opensource\u{ff5c}>", 120120),
        ("<\u{ff5c}hy_image\u{2581}end:opensource\u{ff5c}>", 120119),
    ];
    for (text, id) in markers {
        assert_eq!(tok.encode(text, false).unwrap(), [id], "{text}");
    }
    let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let formatter = ChatFormatter::new(ChatFormat::from_model_config(&config), &tok, Some("hy4")).expect("formatter");
    let request = serde_json::json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]}]});
    let prompt = formatter.render(&tok, &request, &HashMap::new()).expect("render");
    assert_eq!(prompt.images, ["data:image/png;base64,AAAA"]);
    let at = prompt.token_ids.iter().position(|&t| t == 120118).expect("image start");
    assert_eq!(prompt.token_ids[at..at + 3], [120118, 120120, 120119]);
    for id in [120118, 120119, 120120] {
        assert_eq!(prompt.token_ids.iter().filter(|&&t| t == id).count(), 1, "{id}");
    }
    assert!(!prompt.token_ids.contains(&120121));
}

fn calls_json(calls: &[inferground_hf_tokenizer::parse::ToolCallItem]) -> Value {
    Value::Array(
        calls
            .iter()
            .map(|c| {
                serde_json::json!([
                    c.tool_index,
                    if c.name.is_empty() { Value::Null } else { Value::String(c.name.clone()) },
                    c.parameters
                ])
            })
            .collect(),
    )
}

#[test]
fn tool_and_reasoning_parsers_match_sglang() {
    for (family, _) in FAMILIES.iter().chain(OTHER_FAMILIES) {
        let fx = fixture(&format!("parsers_{family}.json"));
        let tools: Vec<Value> = serde_json::from_value(fx["tools"].clone()).unwrap();
        let tool_parser = fx["tool_parser"].as_str().unwrap();
        let mut failures = Vec::new();
        let tool_cases = fx["tool_cases"].as_array().unwrap();
        let mut total = 0;
        for (i, case) in tool_cases.iter().enumerate() {
            let text = case["text"].as_str().unwrap();
            let parser = ToolCallParser::new(tool_parser, &tools).expect("known tool parser");
            let (normal, calls) = parser.parse_non_stream(text);
            total += 1;
            if serde_json::json!([normal, calls_json(&calls)]) != case["unary"] {
                failures.push(format!("{family} tool#{i} unary {text:?}: {normal:?} {}", calls_json(&calls)));
            }
            for (kind, stream) in case["stream"].as_object().unwrap() {
                total += 1;
                let mut parser = ToolCallParser::new(tool_parser, &tools).unwrap();
                let steps: Vec<Value> = stream["chunks"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|chunk| {
                        let (normal, calls) = parser.parse_stream_chunk(chunk.as_str().unwrap());
                        serde_json::json!([normal, calls_json(&calls)])
                    })
                    .collect();
                let (end_normal, end_calls) = parser.parse_stream_end();
                let unstreamed = parser
                    .unstreamed_arguments()
                    .map_or(Value::Null, |(index, rest)| serde_json::json!([index, rest]));
                let got = serde_json::json!({"steps": steps, "end": [end_normal, calls_json(&end_calls)], "unstreamed": unstreamed});
                let want = serde_json::json!({"steps": stream["steps"], "end": stream["end"], "unstreamed": stream["unstreamed"]});
                if got != want {
                    failures.push(format!("{family} tool#{i} {kind} {text:?}\n    got  {got}\n    want {want}"));
                }
            }
        }
        let reasoning_parser = fx["reasoning_parser"].as_str().unwrap();
        let config = inferground_hf_tokenizer::parse::reasoning_config(reasoning_parser).expect("known reasoning parser");
        for (i, case) in fx["reasoning_cases"].as_array().unwrap().iter().enumerate() {
            let text = case["text"].as_str().unwrap();
            let options = ReasoningOptions {
                force_reasoning: Some(case["force_reasoning"].as_bool().unwrap()),
                ..ReasoningOptions::default()
            };
            total += 1;
            let (reasoning, normal) = ReasoningParser::new(config, &options).parse(text);
            if serde_json::json!([reasoning, normal]) != case["unary"] {
                failures.push(format!("{family} reasoning#{i} unary {text:?}: {reasoning:?} {normal:?}"));
            }
            for (kind, stream) in case["stream"].as_object().unwrap() {
                total += 1;
                let mut parser = ReasoningParser::new(config, &options);
                let steps: Vec<Value> = stream["chunks"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|chunk| {
                        let (r, n) = parser.push(chunk.as_str().unwrap());
                        serde_json::json!([r, n])
                    })
                    .collect();
                let (r, n) = parser.finish();
                let got = serde_json::json!({"steps": steps, "end": [r, n]});
                let want = serde_json::json!({"steps": stream["steps"], "end": stream["end"]});
                if got != want {
                    failures.push(format!("{family} reasoning#{i} {kind} {text:?}\n    got  {got}\n    want {want}"));
                }
            }
        }
        report(&format!("parsers {family}"), total, &failures);
    }
}

/// Forced tool calls written as a JSON array (MiMo's tool_choice required and
/// named), against SGLang 0.5.23 (`gen_parsers_json_array.py`): the whole
/// output through `_process_tool_calls`, and the stream through
/// `JsonArrayParser` with its `finish`. Needs no checkpoint.
#[test]
fn json_array_parser_matches_sglang() {
    use inferground_hf_tokenizer::parse::tool::{parse_forced_output, JsonArrayDetector, ToolDetector};

    let fx = fixture("parsers_json_array.json");
    let tools: Vec<Value> = serde_json::from_value(fx["tools"].clone()).unwrap();
    let mut failures = Vec::new();
    let cases = fx["cases"].as_array().unwrap();
    assert!(cases.len() >= 20);
    for (i, case) in cases.iter().enumerate() {
        let text = case["text"].as_str().unwrap();
        let unary = match parse_forced_output(text) {
            Some(calls) => serde_json::json!({
                "calls": calls.iter().map(|c| serde_json::json!([c.tool_index, c.name, c.parameters])).collect::<Vec<_>>(),
                "text": "",
                "finish": "tool_calls",
            }),
            None => serde_json::json!({"calls": null, "text": text, "finish": "stop"}),
        };
        for key in ["unary_required", "unary_named"] {
            if unary != case[key] {
                failures.push(format!("case#{i} {key} {text:?}\n    got  {unary}\n    want {}", case[key]));
            }
        }
        for (kind, stream) in case["stream"].as_object().unwrap() {
            let mut d = JsonArrayDetector::new(&tools);
            let steps: Vec<Value> = stream["chunks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|chunk| {
                    let (normal, calls) = d.parse_streaming_increment(chunk.as_str().unwrap());
                    serde_json::json!([normal, calls_json(&calls)])
                })
                .collect();
            let (end_normal, end_calls) = d.finish();
            let unstreamed = d
                .unstreamed_arguments()
                .filter(|(_, rest)| !rest.is_empty())
                .map_or(Value::Null, |(index, rest)| serde_json::json!([index, rest]));
            let got = serde_json::json!({"steps": steps, "end": [end_normal, calls_json(&end_calls)], "unstreamed": unstreamed});
            let want = serde_json::json!({"steps": stream["steps"], "end": stream["end"], "unstreamed": stream["unstreamed"]});
            if got != want {
                failures.push(format!("case#{i} {kind} {text:?}\n    got  {got}\n    want {want}"));
            }
        }
    }
    for failure in &failures {
        eprintln!("MISMATCH {failure}");
    }
    assert!(failures.is_empty(), "{} mismatches", failures.len());
}
