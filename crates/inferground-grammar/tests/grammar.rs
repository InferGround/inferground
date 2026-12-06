//! Grammar engine checks on a synthetic byte-level vocabulary.
//!
//! Covers:
//! 1. regex a+: the first and later masks allow only tokens starting with a; committing a non-a token errors;
//! 2. JSON Schema: generating {"x":1} token by token;
//! 3. no panic along the way, and the constraint reaches stop (after committing eos, compute_mask = Stop);
//! 4. the shape of the DSML tool grammar.

use inferground_grammar::{dsml_tools_lark, GrammarEngine, MaskOutcome, SeqConstraint};

/// Synthetic byte-level vocabulary: single ASCII bytes, a few multi-byte tokens, eos.
fn byte_vocab() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = Vec::new();
    for b in *br#"abcx{}:," -"# {
        v.push(vec![b]);
    }
    for d in 0..10u8 {
        v.push(vec![b'0' + d]);
    }
    // Multi-byte tokens: aa is legal (a+), ab is not (b after a).
    v.push(b"aa".to_vec());
    v.push(b"ab".to_vec());
    // eos goes last.
    v.push(b"<eos>".to_vec());
    v
}

fn id_of(vocab: &[Vec<u8>], tok: &[u8]) -> u32 {
    vocab
        .iter()
        .position(|t| t == tok)
        .unwrap_or_else(|| panic!("token {:?} not in vocab", tok)) as u32
}

fn engine() -> (GrammarEngine, Vec<Vec<u8>>, u32) {
    let vocab = byte_vocab();
    let eos = (vocab.len() - 1) as u32;
    let engine = GrammarEngine::from_vocab(vocab.clone(), eos).expect("build grammar engine");
    (engine, vocab, eos)
}

/// compute_mask must return Mask and allow tok; then tok is committed.
fn step_allowed(c: &mut SeqConstraint, tok: u32) {
    match c.compute_mask().expect("compute_mask") {
        MaskOutcome::Mask(mask) => assert!(mask.is_allowed(tok), "token {tok} not allowed"),
        other => panic!("expected Mask, got {other:?}"),
    }
    c.commit(Some(tok)).expect("commit");
}

#[test]
fn regex_a_plus_mask_only_allows_a_prefix() {
    let (engine, vocab, _eos) = engine();
    let grammar = engine.compile_regex("a+").expect("compile regex");
    let mut c = engine.start(&grammar).expect("start constraint");

    let a = id_of(&vocab, b"a");
    let b = id_of(&vocab, b"b");
    let aa = id_of(&vocab, b"aa");
    let ab = id_of(&vocab, b"ab");

    // First mask: only tokens that start with a.
    match c.compute_mask().expect("initial mask") {
        MaskOutcome::Mask(mask) => {
            assert!(mask.is_allowed(a));
            assert!(mask.is_allowed(aa));
            assert!(!mask.is_allowed(b));
            assert!(!mask.is_allowed(ab));
        }
        other => panic!("expected Mask, got {other:?}"),
    }

    // After committing a, still only tokens that start with a.
    c.commit(Some(a)).expect("commit a");
    match c.compute_mask().expect("mask after a") {
        MaskOutcome::Mask(mask) => {
            assert!(mask.is_allowed(a));
            assert!(mask.is_allowed(aa));
            assert!(!mask.is_allowed(b));
            assert!(!mask.is_allowed(ab));
        }
        other => panic!("expected Mask, got {other:?}"),
    }

    // Committing a non-a token is not allowed and llguidance returns an error.
    assert!(c.commit(Some(b)).is_err(), "committing b must fail");
}

#[test]
fn json_schema_generates_x_1() {
    let (engine, vocab, _eos) = engine();
    let schema = r#"{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}"#;
    let grammar = engine
        .compile_json_schema(schema)
        .expect("compile json schema");
    let mut c = engine.start(&grammar).expect("start constraint");

    // Walk the target character by character: {"x":1}
    let target = *br#"{"x":1}"#;
    let mut out: Vec<u8> = Vec::new();
    for ch in target {
        let tok = id_of(&vocab, &[ch]);
        step_allowed(&mut c, tok);
        out.push(ch);
    }
    assert_eq!(out, br#"{"x":1}"#);

    // After the closing brace the grammar is complete: compute_mask should Stop.
    match c.compute_mask().expect("final mask") {
        MaskOutcome::Stop => {}
        other => panic!("expected Stop after complete object, got {other:?}"),
    }
}

#[test]
fn regex_reaches_stop_after_eos() {
    let (engine, vocab, eos) = engine();
    let grammar = engine.compile_regex("a+").expect("compile regex");
    let mut c = engine.start(&grammar).expect("start constraint");

    let a = id_of(&vocab, b"a");
    step_allowed(&mut c, a);
    step_allowed(&mut c, a);
    // In the accepting state eos must be allowed.
    step_allowed(&mut c, eos);

    match c.compute_mask().expect("stop mask") {
        MaskOutcome::Stop => {}
        other => panic!("expected Stop, got {other:?}"),
    }
    assert!(c.is_stop());
}

#[test]
fn dsml_tools_lark_shape() {
    let names = vec!["get_weather".to_string(), "search".to_string()];
    let schemas = vec![
        (
            "get_weather".to_string(),
            serde_json::json!({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}),
        ),
        ("search".to_string(), serde_json::json!({"type":"object"})),
    ];

    let seq = dsml_tools_lark(&names, &schemas, false);
    assert!(seq.starts_with("start: "));
    assert!(seq.contains("<\u{ff5c}DSML\u{ff5c}tool_calls>"));
    assert!(seq.contains("%json"));
    // Non-parallel must be exactly one invoke (the old `invoke?` shape let the model call repeatedly).
    assert!(
        seq.contains("invoke_list: invoke\n"),
        "non-parallel must be exactly one invoke: {seq}"
    );
    assert!(!seq.contains("invoke_list: invoke+"), "non-parallel must not use invoke+");
    assert!(seq.contains("get_weather"));
    assert!(seq.contains("invoke_0"));
    assert!(seq.contains("invoke_1"));
    assert!(seq.contains("invoke: invoke_0 | invoke_1"));
    // Parameter layer: string values are raw text, other types are JSON.
    assert!(seq.contains("<\u{ff5c}DSML\u{ff5c}parameter"), "must have the parameter layer");
    assert!(seq.contains(r#"string=\"true\""#), "string=true attribute");
    assert!(seq.contains(r#"string=\"false\""#), "string=false attribute");
    assert!(seq.contains("STRVAL"));
    assert!(seq.contains("param_0_0"));
    assert!(seq.contains("param_0_1?"), "a non-required parameter gets ?");
    assert!(seq.contains(r#"%json {"type":"integer"}"#));

    let par = dsml_tools_lark(&names, &schemas, true);
    assert!(par.contains("invoke_list: invoke+"));

    let empty = dsml_tools_lark(&[], &[], false);
    assert!(empty.contains("%json"));
}

/// DSML synthetic vocabulary: the trigger and invoke tags as whole tokens, plus JSON characters.
fn dsml_vocab() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = Vec::new();
    v.push("<\u{ff5c}DSML\u{ff5c}tool_calls>".as_bytes().to_vec());
    v.push("<\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\">".as_bytes().to_vec());
    v.push("</\u{ff5c}DSML\u{ff5c}invoke>".as_bytes().to_vec());
    for b in *br#"{}:," 0123456789"# {
        v.push(vec![b]);
    }
    v.push(b"city".to_vec());
    v.push(b"NYC".to_vec());
    v.push(b"<eos>".to_vec());
    v
}

/// The DSML grammar must really compile against a tokenizer and give a first mask
/// (the shape test only looks at the string and misses %json typos or Lark parse errors).
#[test]
fn dsml_tools_lark_compiles_and_masks() {
    let vocab = dsml_vocab();
    let eos = (vocab.len() - 1) as u32;
    let engine = GrammarEngine::from_vocab(vocab.clone(), eos).expect("engine");
    let names = vec!["get_weather".to_string()];
    let schemas = vec![(
        "get_weather".to_string(),
        serde_json::json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}),
    )];
    let lark = dsml_tools_lark(&names, &schemas, false);
    let g = engine.compile_lark(&lark).expect("compile lark");
    let mut c = engine.start(&g).expect("start dsml constraint");
    let trig = id_of(&vocab, "<\u{ff5c}DSML\u{ff5c}tool_calls>".as_bytes());
    match c.compute_mask().expect("mask") {
        MaskOutcome::Mask(m) => assert!(m.is_allowed(trig), "trigger token must be allowed"),
        other => panic!("expected Mask, got {other:?}"),
    }
}

/// Synthetic vocabulary: the DSML marker (bar, DSML, bar) as one token, `<`/`>`, name pieces, JSON characters, newline.
fn dsml_v4_vocab() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = Vec::new();
    for s in [
        "\u{ff5c}DSML\u{ff5c}",
        "tool_calls",
        "invoke",
        "parameter",
        "get_weather",
        "search",
        "city",
        "days",
        "query",
        "string",
        "true",
        "false",
        "NewYork",
    ] {
        v.push(s.as_bytes().to_vec());
    }
    for b in *br#"<>/="{ }[]:,-"# {
        v.push(vec![b]);
    }
    v.push(vec![b'\n']);
    for d in 0..10u8 {
        v.push(vec![b'0' + d]);
    }
    v.push(b"<eos>".to_vec());
    v
}

/// Full parameter-layer grammar (two tools; get_weather has a string and an integer
/// parameter) must compile_lark, start, and give a first mask that allows the start of
/// tool_calls (`<` or the DSML marker token); the grammar string must contain parameter,
/// string="true", string="false" and both tool names.
#[test]
fn dsml_v4_tools_lark_compiles_and_masks_first_step() {
    let vocab = dsml_v4_vocab();
    let eos = (vocab.len() - 1) as u32;
    let engine = GrammarEngine::from_vocab(vocab.clone(), eos).expect("engine");
    let names = vec!["get_weather".to_string(), "search".to_string()];
    let schemas = vec![
        (
            "get_weather".to_string(),
            serde_json::json!({
                "type":"object",
                "properties":{"city":{"type":"string"},"days":{"type":"integer"}},
                "required":["city","days"]
            }),
        ),
        (
            "search".to_string(),
            serde_json::json!({
                "type":"object",
                "properties":{"query":{"type":"string"}},
                "required":["query"]
            }),
        ),
    ];
    let lark = dsml_tools_lark(&names, &schemas, true);

    // Grammar string: the full parameter layer and both tool names.
    assert!(lark.contains("parameter"));
    assert!(lark.contains(r#"string=\"true\""#));
    assert!(lark.contains(r#"string=\"false\""#));
    assert!(lark.contains("get_weather"));
    assert!(lark.contains("search"));

    let g = engine.compile_lark(&lark).expect("compile v4 lark");
    let mut c = engine.start(&g).expect("start v4 constraint");
    let lt = id_of(&vocab, b"<");
    match c.compute_mask().expect("first mask") {
        MaskOutcome::Mask(m) => {
            let dsml = id_of(&vocab, "\u{ff5c}DSML\u{ff5c}".as_bytes());
            assert!(
                m.is_allowed(lt) || m.is_allowed(dsml),
                "the first mask must allow the start of tool_calls (< or the DSML marker)"
            );
        }
        other => panic!("expected Mask, got {other:?}"),
    }
}
