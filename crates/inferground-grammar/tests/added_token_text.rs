//! Constraints whose text spells an added token (`<tool_call>`, `<think>`, a
//! special token): the grammar accepts every token its own mask allows, and
//! the output is the text asked for. On a synthetic tokenizer always, and on
//! each checkpoint named by its `IG_PARITY_*_DIR` variable.

use std::path::Path;

use inferground_grammar::{GrammarCompiler, GrammarHandle, GrammarSpec};
use serde_json::{json, Value};

const CHECKPOINTS: &[&str] = &[
    "IG_PARITY_GLM_DIR",
    "IG_PARITY_DEEPSEEK_V4_DIR",
    "IG_PARITY_DEEPSEEK_V41_DIR",
    "IG_PARITY_HY4_DIR",
    "IG_PARITY_MIMO_DIR",
];

struct Added {
    id: u32,
    text: String,
    special: bool,
}

struct Model {
    compiler: GrammarCompiler,
    tokenizer: tokenizers::Tokenizer,
    added: Vec<Added>,
}

impl Model {
    fn new(json: &str, eos: &[u32]) -> Self {
        let value: Value = serde_json::from_str(json).unwrap();
        let added = value["added_tokens"].as_array().unwrap().iter().map(|t| Added {
            id: t["id"].as_u64().unwrap() as u32,
            text: t["content"].as_str().unwrap().to_owned(),
            special: t["special"].as_bool().unwrap(),
        });
        Self {
            added: added.collect(),
            compiler: GrammarCompiler::from_tokenizer_json(json, None, eos).unwrap(),
            tokenizer: tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap(),
        }
    }

    fn eos(&self) -> u32 {
        self.compiler.eos_tokens()[0]
    }

    fn mask(&self, handle: &GrammarHandle) -> Vec<u32> {
        let mut row = vec![0u32; handle.words()];
        handle.fill_mask(0, &mut row).unwrap();
        let allowed = |t: &u32| row[*t as usize / 32] >> (t % 32) & 1 == 1;
        (0..self.compiler.vocab_size() as u32).filter(allowed).collect()
    }

    fn text(&self, tokens: &[u32]) -> String {
        self.tokenizer.decode(tokens, false).unwrap()
    }

    /// Takes the last (or first) token of every mask until the grammar ends.
    fn walk(&self, spec: &GrammarSpec, last: bool) -> Vec<u32> {
        let handle = self.compiler.compile(spec).unwrap();
        let mut tokens = Vec::new();
        for _ in 0..200 {
            if handle.is_stopped() {
                return tokens;
            }
            let mask: Vec<u32> = self.mask(&handle).into_iter().filter(|&t| t != self.eos()).collect();
            let Some(&token) = (if last { mask.last() } else { mask.first() }) else {
                return tokens;
            };
            handle.accept_token(token).unwrap_or_else(|e| panic!("{spec:?}: {:?} then {token}: {e}", self.text(&tokens)));
            tokens.push(token);
        }
        panic!("{spec:?} did not end");
    }
}

fn synthetic() -> Model {
    let mut vocab = serde_json::Map::new();
    for (id, c) in ('!'..='~').enumerate() {
        vocab.insert(c.to_string(), json!(id));
    }
    let n = vocab.len();
    let token = |id: usize, text: &str, special: bool| {
        json!({"id": id, "content": text, "special": special, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false})
    };
    let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true});
    let tokenizer = json!({
        "version": "1.0", "truncation": null, "padding": null, "normalizer": null, "post_processor": null,
        "added_tokens": [token(n, "<tool_call>", false), token(n + 1, "</tool_call>", false), token(n + 2, "<|sep|>", true), token(n + 3, "<eos>", true)],
        "pre_tokenizer": byte_level, "decoder": byte_level,
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "",
            "fuse_unk": false, "vocab": vocab, "merges": []},
    });
    Model::new(&tokenizer.to_string(), &[n as u32 + 3])
}

fn checkpoint(dir: &Path) -> Model {
    let json = std::fs::read_to_string(dir.join("tokenizer.json")).unwrap();
    let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let eos = &config["eos_token_id"];
    let eos = eos.as_u64().or_else(|| eos[0].as_u64()).unwrap_or_else(|| {
        let generation = std::fs::read_to_string(dir.join("generation_config.json")).unwrap();
        let generation: Value = serde_json::from_str(&generation).unwrap();
        generation["eos_token_id"].as_u64().or_else(|| generation["eos_token_id"][0].as_u64()).unwrap()
    });
    Model::new(&json, &[eos as u32])
}

/// Every model with the variable set, after the synthetic one.
fn models() -> Vec<(&'static str, Model)> {
    let mut models = vec![("synthetic", synthetic())];
    for var in CHECKPOINTS {
        match std::env::var_os(var) {
            Some(dir) => models.push((var, checkpoint(Path::new(&dir)))),
            None => eprintln!("SKIP {var}: unset"),
        }
    }
    models
}

fn regex_escape(text: &str) -> String {
    text.chars().map(|c| if c.is_ascii_punctuation() && !"<>_/:".contains(c) { format!("\\{c}") } else { c.to_string() }).collect()
}

fn check_forced(spec: impl Fn(&str) -> GrammarSpec) {
    for (name, m) in models() {
        assert!(m.added.iter().any(|t| !t.special), "{name}: no added token to test");
        // The non-special ones, and a few special ones (reserved tokens come by the hundred).
        let special = m.added.iter().filter(|t| t.special).take(12);
        for t in m.added.iter().filter(|t| !t.special).chain(special) {
            let want = format!("{}ok{}", t.text, t.text);
            let forced = spec(&want);
            // The id stands for its text only when it stays in the output.
            let as_text = !t.special && t.id != m.eos();
            for last in [true, false] {
                let tokens = m.walk(&forced, last);
                assert_eq!(m.text(&tokens), want, "{name}");
                assert_eq!(tokens.contains(&t.id), as_text, "{name} {want}: {tokens:?}");
            }
        }
        eprintln!("{name}: {} added tokens", m.added.len());
    }
}

#[test]
fn a_regex_forcing_an_added_token() {
    check_forced(|text| GrammarSpec::Regex(regex_escape(text)));
}

#[test]
fn an_ebnf_forcing_an_added_token() {
    check_forced(|text| GrammarSpec::Ebnf(format!("root ::= {}", json!(text))));
}

#[test]
fn a_json_schema_forcing_an_added_token() {
    for (name, m) in models() {
        for t in m.added.iter().filter(|t| !t.special) {
            let want = format!("{}ok", t.text);
            let tokens = m.walk(&GrammarSpec::JsonSchema(json!({"const": want}).to_string()), true);
            assert_eq!(m.text(&tokens), json!(want).to_string(), "{name}");
            assert!(!m.compiler.text_tokens().iter().any(|t| tokens.contains(t)), "{name}");
        }
    }
}

/// Where the text is optional, both its spellings are allowed; a special
/// token never is.
#[test]
fn an_unforced_added_token() {
    for (name, m) in models() {
        for spec in [GrammarSpec::Regex("[^x]+".into()), GrammarSpec::Ebnf("root ::= [^x]+".into())] {
            let handle = m.compiler.compile(&spec).unwrap();
            let mask = m.mask(&handle);
            for t in m.added.iter().filter(|t| !t.text.contains('x')) {
                let as_text = !t.special && t.id != m.eos();
                assert_eq!(mask.contains(&t.id), as_text || t.id == m.eos() && handle.is_accepting().unwrap(), "{name} {spec:?} {}", t.text);
            }
            let t = m.added.iter().find(|t| mask.contains(&t.id)).unwrap();
            handle.accept_token(t.id).unwrap();
            handle.rollback(1).unwrap();
            let spelled = m.compiler.text_token("<").unwrap();
            assert!(mask.contains(&spelled), "{name}");
            handle.accept_token(spelled).unwrap();
        }
        let handle = m.compiler.compile(&GrammarSpec::JsonObject).unwrap();
        for t in m.mask(&handle) {
            assert!(!m.added.iter().any(|a| a.id == t), "{name} {t}");
        }
    }
}
