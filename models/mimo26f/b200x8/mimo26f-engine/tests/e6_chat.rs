//! Chat-template tests, plus the decode-side output
//! split the DoD calls the smoke output.
//!
//! # What runs where
//!
//! The semantics tests run everywhere: they pin the effort ladder, `clear_thinking`, the
//! generation prompt, the embedded-`<think>` split, every refusal, and the decode split
//! against strings this file states literally.
//!
//! The golden gate compares the Rust renderer byte for byte against
//! `tests/fixtures/chat_goldens.json`, which `scripts/mimo26f/chat_goldens.py` produced by
//! rendering `tests/fixtures/chat_corpus.json` with the **real** checkpoint template. It
//! needs that template on disk (`IG_MIMO26F_CHAT_TEMPLATE`, or `IG_MIMO26F_WEIGHTS_DIR` holding a
//! `chat_template.jinja`); without it the test prints a named `mimo26f-e6-chat-goldens SKIP`
//! line, and `IG_MIMO26F_REQUIRE_CHAT=1` turns that SKIP into a failure so a lane that
//! demands the template cannot go green without it. When the template is present its
//! sha256 must equal the one recorded in the goldens, so a stale or different revision is
//! a failure rather than a quiet comparison against the wrong authority.
//!
//! The template is a checkpoint artifact under the GLM-5.3 licence and is deliberately not
//! committed.

// clippy 1.98 added `chunks_exact_to_as_chunks`; these tests predate it, so the new
// lint is allowed here (with `unknown_lints` so an older clippy still passes).
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use mimo26f_engine::chat::{
    self, effective_reasoning_effort, split_generated, ChatMessage, ChatParams,
    GENERATION_PROMPT_SUFFIX, GMASK_SOP_PREFIX, REASONING_EFFORT_MARKER,
};
use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// the golden gate (template-gated, never silently green)
// ---------------------------------------------------------------------------

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn read_json(path: &Path) -> Value {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

fn chat_skip(name: &str, reason: &str) {
    if std::env::var("IG_MIMO26F_REQUIRE_CHAT").as_deref() == Ok("1") {
        panic!(
            "{name} SKIP reason={reason} (IG_MIMO26F_REQUIRE_CHAT=1 demands the checkpoint \
             chat template)"
        );
    }
    eprintln!("{name} SKIP reason={reason}");
}

/// `IG_MIMO26F_CHAT_TEMPLATE`, else `$IG_MIMO26F_WEIGHTS_DIR/chat_template.jinja`, else `None`.
fn chat_template_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("IG_MIMO26F_CHAT_TEMPLATE") {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return Some(path);
        }
        return None;
    }
    if let Ok(dir) = std::env::var("IG_MIMO26F_WEIGHTS_DIR") {
        let path = PathBuf::from(dir).join("chat_template.jinja");
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

#[test]
fn chat_goldens_match_the_checkpoint_template() {
    let name = "mimo26f-e6-chat-goldens";
    let template_path = match chat_template_path() {
        Some(path) => path,
        None => {
            chat_skip(
                name,
                "no chat template (set IG_MIMO26F_CHAT_TEMPLATE or IG_MIMO26F_WEIGHTS_DIR with \
                 chat_template.jinja)",
            );
            return;
        }
    };
    let template_bytes = fs::read(&template_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", template_path.display()));
    let template_sha256 = sha256::hex(&template_bytes);

    let goldens = read_json(&fixture("chat_goldens.json"));
    let want_sha = goldens["template_sha256"]
        .as_str()
        .expect("the goldens must record the template sha256");
    assert_eq!(
        template_sha256, want_sha,
        "the template at {} is not the revision the goldens were rendered against \
         (got {template_sha256}, goldens say {want_sha})",
        template_path.display()
    );

    let corpus = read_json(&fixture("chat_corpus.json"));
    let mut cases: HashMap<String, &Value> = HashMap::new();
    for case in corpus["cases"].as_array().expect("corpus cases") {
        cases.insert(
            case["case_id"].as_str().expect("case_id").to_string(),
            case,
        );
    }

    let golden_cases = goldens["cases"].as_object().expect("golden cases");
    assert_eq!(
        golden_cases.len() as u64,
        goldens["case_count"].as_u64().expect("case_count"),
        "the goldens case count must match the case table"
    );

    let (mut compared, mut refused) = (0usize, 0usize);
    for (case_id, golden) in golden_cases {
        let case = cases
            .get(case_id)
            .unwrap_or_else(|| panic!("golden case {case_id} is not in the corpus"));
        let request = &case["request"];
        let want_output = golden["output"].as_str().expect("golden output");
        assert_eq!(
            golden["expect_error"], false,
            "the corpus must not contain a case the real template cannot render ({case_id})"
        );
        if golden["rust"].as_str() == Some("refuse") {
            let feature = case["refuse_feature"]
                .as_str()
                .unwrap_or_else(|| panic!("refused case {case_id} must name its feature"));
            let err = chat::render_request(request).unwrap_err();
            let text = format!("{err}");
            assert!(
                text.contains(feature),
                "case {case_id} must name {feature:?} in its refusal: {text}"
            );
            assert!(
                !want_output.is_empty(),
                "the golden must document the real shape of the refused case {case_id}"
            );
            refused += 1;
            eprintln!("mimo26f-e6-chat-refuse OK detail=case={case_id} feature={feature}");
        } else {
            let got = chat::render_request(request)
                .unwrap_or_else(|e| panic!("case {case_id} must render: {e}"));
            assert_eq!(
                got, want_output,
                "case {case_id} drifted from the checkpoint template"
            );
            compared += 1;
        }
    }
    assert_eq!(
        compared + refused,
        golden_cases.len(),
        "every golden case must be either compared or refused"
    );
    eprintln!(
        "mimo26f-e6-chat-goldens OK detail=cases={} compared={} refused={} template_bytes={} \
         template_sha256={}",
        golden_cases.len(),
        compared,
        refused,
        template_bytes.len(),
        template_sha256
    );
}

// ---------------------------------------------------------------------------
// semantics pinned without the template
// ---------------------------------------------------------------------------

fn render_ok(request: &Value) -> String {
    chat::render_request(request).unwrap_or_else(|e| panic!("{request}: {e}"))
}

fn render_err(request: &Value) -> String {
    format!(
        "{}",
        chat::render_request(request)
            .err()
            .unwrap_or_else(|| panic!("{request} must be refused"))
    )
}

#[test]
fn effort_ladder_covers_low_high_max_bogus_and_absent() {
    // Template lines 2-3: low/high are distinct; max, an invalid value and an absent
    // value all collapse to Max.
    assert_eq!(effective_reasoning_effort(Some("low")), "Low");
    assert_eq!(effective_reasoning_effort(Some("high")), "High");
    assert_eq!(effective_reasoning_effort(Some("max")), "Max");
    assert_eq!(effective_reasoning_effort(Some("urgent")), "Max");
    assert_eq!(effective_reasoning_effort(Some("LOW")), "Max");
    assert_eq!(effective_reasoning_effort(None), "Max");

    for (effort, want) in [
        (Some("low"), "Low"),
        (Some("high"), "High"),
        (Some("max"), "Max"),
        (Some("urgent"), "Max"),
    ] {
        let mut request = json!({ "messages": [{ "role": "user", "content": "hi" }] });
        if let Some(effort) = effort {
            request["reasoning_effort"] = json!(effort);
        }
        let got = render_ok(&request);
        let prefix = format!("{GMASK_SOP_PREFIX}{REASONING_EFFORT_MARKER}{want}");
        assert!(
            got.starts_with(&prefix),
            "effort {effort:?} must start {prefix:?}, got {got:?}"
        );
    }
    eprintln!("mimo26f-e6-chat-effort OK detail=low=Low high=High max=Max bogus=Max absent=Max");
}

#[test]
fn clear_thinking_keeps_only_reasoning_after_the_last_user_turn() {
    let messages = json!([
        { "role": "user", "content": "Q1" },
        { "role": "assistant", "content": "A1", "reasoning_content": "r1" },
        { "role": "user", "content": "Q2" },
        { "role": "assistant", "content": "A2", "reasoning_content": "r2" }
    ]);
    let base = format!(
        "{GMASK_SOP_PREFIX}{REASONING_EFFORT_MARKER}Max<|user|>Q1<|assistant|>"
    );

    let kept = format!("{base}<think>r1</think>A1<|user|>Q2<|assistant|><think>r2</think>A2");
    let dropped = format!("{base}<think></think>A1<|user|>Q2<|assistant|><think>r2</think>A2");

    for clear in [json!(false), json!(null)] {
        let got = render_ok(&json!({
            "messages": messages.clone(),
            "clear_thinking": clear,
            "add_generation_prompt": false
        }));
        assert_eq!(
            got, kept,
            "clear_thinking {clear} must keep the reasoning at or before the last user turn"
        );
    }
    let got = render_ok(&json!({
        "messages": messages,
        "clear_thinking": true,
        "add_generation_prompt": false
    }));
    assert_eq!(
        got, dropped,
        "clear_thinking true must drop the reasoning before the last user turn and keep the rest"
    );

    // With no user turn the index test is against -1, so everything is kept.
    let got = render_ok(&json!({
        "messages": [{ "role": "assistant", "content": "A1", "reasoning_content": "r1" }],
        "clear_thinking": true,
        "add_generation_prompt": false
    }));
    assert_eq!(
        got,
        format!("{GMASK_SOP_PREFIX}{REASONING_EFFORT_MARKER}Max<|assistant|><think>r1</think>A1")
    );
    eprintln!("mimo26f-e6-chat-clear-thinking OK detail=false=keep true=drop_before_last_user");
}

#[test]
fn add_generation_prompt_appends_the_unclosed_think() {
    let off = render_ok(&json!({
        "messages": [{ "role": "user", "content": "Hello" }],
        "add_generation_prompt": false
    }));
    assert_eq!(off, format!("{GMASK_SOP_PREFIX}{REASONING_EFFORT_MARKER}Max<|user|>Hello"));
    assert!(!off.ends_with(GENERATION_PROMPT_SUFFIX));

    let on = render_ok(&json!({
        "messages": [{ "role": "user", "content": "Hello" }],
        "add_generation_prompt": true
    }));
    assert_eq!(on, format!("{off}{GENERATION_PROMPT_SUFFIX}"));
    assert_eq!(GENERATION_PROMPT_SUFFIX, "<|assistant|><think>");
    eprintln!("mimo26f-e6-chat-generation-prompt OK detail=tail={GENERATION_PROMPT_SUFFIX}");
}

#[test]
fn assistant_content_that_embeds_think_is_split_like_the_template() {
    let got = render_ok(&json!({
        "messages": [
            { "role": "user", "content": "Q" },
            { "role": "assistant", "content": "<think>deep thought</think>the answer" }
        ],
        "add_generation_prompt": false
    }));
    assert_eq!(
        got,
        format!(
            "{GMASK_SOP_PREFIX}{REASONING_EFFORT_MARKER}Max<|user|>Q<|assistant|>\
             <think>deep thought</think>the answer"
        )
    );

    // A separate reasoning_content wins over the embedded-block fallback, and the content
    // is then emitted whole (the template's `elif` is not reached).
    let got = render_ok(&json!({
        "messages": [
            { "role": "assistant", "content": "a</think>b", "reasoning_content": "kept" }
        ],
        "add_generation_prompt": false
    }));
    assert!(
        got.ends_with("<|assistant|><think>kept</think>a</think>b"),
        "reasoning_content must win and leave the content untouched: {got:?}"
    );
    eprintln!("mimo26f-e6-chat-embedded-think OK detail=split=first_close content=after_last_close");
}

#[test]
fn system_messages_use_the_system_marker() {
    let got = render_ok(&json!({
        "messages": [
            { "role": "system", "content": "policy text" },
            { "role": "user", "content": "hi" }
        ],
        "add_generation_prompt": false
    }));
    assert_eq!(
        got,
        format!(
            "{GMASK_SOP_PREFIX}{REASONING_EFFORT_MARKER}Max<|system|>policy text<|user|>hi"
        )
    );
    eprintln!("mimo26f-e6-chat-system OK detail=marker=<|system|>");
}

#[test]
fn unsupported_constructs_are_refused_by_name() {
    let user = || json!({ "role": "user", "content": "hi" });

    let tools = render_err(&json!({
        "messages": [user()],
        "tools": [{ "type": "function", "function": { "name": "f", "parameters": {} } }]
    }));
    assert!(tools.contains("tools"), "{tools}");

    let tool_role = render_err(&json!({
        "messages": [user(), { "role": "tool", "content": "72F", "tool_call_id": "c1" }]
    }));
    assert!(tool_role.contains("role 'tool'"), "{tool_role}");

    let observation = render_err(&json!({
        "messages": [user(), { "role": "observation", "content": "72F" }]
    }));
    assert!(observation.contains("observation"), "{observation}");

    let tool_calls = render_err(&json!({
        "messages": [user(), {
            "role": "assistant",
            "content": null,
            "tool_calls": [{ "id": "c1", "type": "function", "function": { "name": "f" } }]
        }]
    }));
    assert!(tool_calls.contains("tool_calls"), "{tool_calls}");

    let parts = render_err(&json!({
        "messages": [{ "role": "user", "content": [{ "type": "text", "text": "look" }] }]
    }));
    assert!(parts.contains("list of"), "{parts}");

    let unknown_role = render_err(&json!({
        "messages": [{ "role": "developer", "content": "x" }]
    }));
    assert!(unknown_role.contains("developer"), "{unknown_role}");

    let numeric_content = render_err(&json!({
        "messages": [{ "role": "user", "content": 7 }]
    }));
    assert!(numeric_content.contains("content is a number"), "{numeric_content}");

    // The typed entry point refuses the tool role too, not just the wire parser.
    let typed = chat::render(
        &[ChatMessage {
            role: "tool".to_string(),
            content: Some("x".to_string()),
            reasoning_content: None,
        }],
        &ChatParams::default(),
    )
    .expect_err("the typed renderer must also refuse the tool role");
    assert!(format!("{typed}").contains("role 'tool'"), "{typed}");
    eprintln!(
        "mimo26f-e6-chat-refusals OK detail=tools tool_role observation tool_calls parts \
         unknown_role numeric_content typed_tool_role"
    );
}

#[test]
fn empty_or_null_tools_lists_are_allowed() {
    // Template line 5 tests truthiness, so an empty list or a null takes the no-tool path.
    let want = format!("{GMASK_SOP_PREFIX}{REASONING_EFFORT_MARKER}Max<|user|>hi");
    for tools in [json!([]), json!(null), json!({})] {
        let got = render_ok(&json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": tools,
            "add_generation_prompt": false
        }));
        assert_eq!(got, want, "tools {tools} must render the no-tool path");
    }
    eprintln!("mimo26f-e6-chat-empty-tools OK detail=[] null {{}} all render_no_tool_path");
}

#[test]
fn nested_chat_template_kwargs_override_the_top_level() {
    let got = render_ok(&json!({
        "messages": [{ "role": "user", "content": "hi" }],
        "reasoning_effort": "high",
        "chat_template_kwargs": { "reasoning_effort": "low" },
        "add_generation_prompt": false
    }));
    assert!(
        got.starts_with(&format!("{GMASK_SOP_PREFIX}{REASONING_EFFORT_MARKER}Low")),
        "the nested chat_template_kwargs must win: {got:?}"
    );
    let err = chat::render_request(&json!({
        "messages": [],
        "chat_template_kwargs": { "reasoning_effort": "high" },
        "add_generation_prompt": "yes"
    }))
    .expect_err("a non-boolean add_generation_prompt must be refused");
    assert!(format!("{err}").contains("add_generation_prompt"), "{err}");
    eprintln!("mimo26f-e6-chat-kwargs OK detail=nested_overrides_top_level");
}

#[test]
fn decode_split_separates_reasoning_from_content() {
    let split = split_generated(
        "<|assistant|><think>2 + 2 = 4, so the answer is 4.</think>The answer is **4**.",
    );
    assert_eq!(
        split.reasoning_content.as_deref(),
        Some("2 + 2 = 4, so the answer is 4.")
    );
    assert_eq!(split.content, "The answer is **4**.");

    // Still inside the thinking block: everything is reasoning and the content is empty.
    let split = split_generated("Let me work through it");
    assert_eq!(
        split.reasoning_content.as_deref(),
        Some("Let me work through it")
    );
    assert_eq!(split.content, "");

    // The generation prompt closes immediately: no reasoning, all content.
    let split = split_generated("</think>done");
    assert_eq!(split.reasoning_content, None);
    assert_eq!(split.content, "done");

    // Empty stays empty.
    let split = split_generated("");
    assert_eq!(split.reasoning_content, None);
    assert_eq!(split.content, "");

    // The render/split round trip agrees on the embedded-block form.
    let split = split_generated("<think>deep</think>visible");
    assert_eq!(split.reasoning_content.as_deref(), Some("deep"));
    assert_eq!(split.content, "visible");

    let smoke = split_generated("<think>reasoning trace</think>final answer");
    eprintln!(
        "mimo26f-e6-chat-split OK detail=message.reasoning_content={:?} message.content={:?} \
         separated=1",
        smoke.reasoning_content, smoke.content
    );
}

// ---------------------------------------------------------------------------
// test-only SHA-256 (the offline build host cannot add a crate)
// ---------------------------------------------------------------------------

/// A minimal FIPS 180-4 SHA-256, used only to pin the template revision the goldens were
/// rendered against. Pinned by `sha256_matches_published_vectors` below.
mod sha256 {
    const INIT: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    pub fn hex(data: &[u8]) -> String {
        let mut state = INIT;
        let bit_len = (data.len() as u64).wrapping_mul(8);
        let mut padded = data.to_vec();
        padded.push(0x80);
        while padded.len() % 64 != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());

        for chunk in padded.chunks_exact(64) {
            let mut w = [0u32; 64];
            for (i, word) in w.iter_mut().take(16).enumerate() {
                *word = u32::from_be_bytes([
                    chunk[4 * i],
                    chunk[4 * i + 1],
                    chunk[4 * i + 2],
                    chunk[4 * i + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = h
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                h = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            state[0] = state[0].wrapping_add(a);
            state[1] = state[1].wrapping_add(b);
            state[2] = state[2].wrapping_add(c);
            state[3] = state[3].wrapping_add(d);
            state[4] = state[4].wrapping_add(e);
            state[5] = state[5].wrapping_add(f);
            state[6] = state[6].wrapping_add(g);
            state[7] = state[7].wrapping_add(h);
        }
        state.iter().map(|word| format!("{word:08x}")).collect()
    }
}

#[test]
fn sha256_matches_published_vectors() {
    assert_eq!(
        sha256::hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256::hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256::hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    eprintln!("mimo26f-e6-sha256 OK detail=vectors=3");
}
