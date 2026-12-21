use super::golden::{Expected, ERROR_EVENT, ERROR_MESSAGE, GOLDEN, VALIDATION};
use super::*;

#[test]
fn token_and_abort_events_match_the_python_service_bytes() {
    for g in GOLDEN {
        let mut channel = Channel::new(g.rid.map(str::to_owned), g.prompt);
        for (i, (&token, &want)) in g.tokens.iter().zip(g.events).enumerate() {
            let done = i + 1 == g.tokens.len();
            assert_eq!(channel.token(g.rank, token, done), want, "{} event {i}", g.name);
        }
        let mut aborted = Channel::new(g.rid.map(str::to_owned), g.prompt);
        aborted.token(g.rank, g.tokens[0], false);
        assert_eq!(aborted.abort(), g.abort_after_first, "{} abort", g.name);
    }
}

#[test]
fn a_changed_key_order_is_detected() {
    // Known-error state for G-wire: swapping two meta_info keys must not compare equal.
    let g = &GOLDEN[0];
    let mut channel = Channel::new(g.rid.map(str::to_owned), g.prompt);
    let bytes = channel.token(g.rank, g.tokens[0], false);
    let swapped = String::from_utf8(bytes)
        .unwrap()
        .replace("\"completion_tokens\":1,\"prompt_tokens\":3", "\"prompt_tokens\":3,\"completion_tokens\":1");
    assert_ne!(swapped.as_bytes(), g.events[0]);
}

#[test]
fn error_event_matches_the_python_service_bytes() {
    let message = std::str::from_utf8(ERROR_MESSAGE).unwrap();
    assert_eq!(error_event(message), ERROR_EVENT);
}

/// Golden cases whose answer changed on purpose: the Python service took only fixed-length
/// greedy streaming requests (`ignore_eos` true); this one takes EOS-terminated, sampled and
/// non-streaming requests.
const DIVERGED: &[(&str, Expected)] = &[
    (
        "{\"input_ids\": [1, 2], \"stream\": true, \"sampling_params\": {\"max_new_tokens\": 4, \"ignore_eos\": true, \"temperature\": 0.5}}",
        Ok((&[1, 2], 4, None, None)),
    ),
    (
        "{\"input_ids\": [1, 2], \"stream\": true, \"sampling_params\": {\"max_new_tokens\": 4, \"ignore_eos\": true, \"temperature\": true}}",
        Ok((&[1, 2], 4, None, None)),
    ),
    (
        "{\"input_ids\": [1, 2], \"stream\": true, \"sampling_params\": {\"max_new_tokens\": 4, \"ignore_eos\": 1}}",
        Err("ignore_eos must be a boolean"),
    ),
    ("{\"input_ids\": [1], \"stream\": true, \"sampling_params\": []}", Err("sampling_params must be an object")),
    (
        "{\"input_ids\": [1, 2], \"stream\": 1, \"sampling_params\": {\"max_new_tokens\": 4, \"ignore_eos\": true}}",
        Err("stream must be a boolean"),
    ),
    (
        "{\"input_ids\": [], \"stream\": true, \"sampling_params\": {\"max_new_tokens\": 4, \"ignore_eos\": true}}",
        Err("Nonempty input_ids are required"),
    ),
];

#[test]
fn request_validation_matches_request_fields_and_request_id() {
    let diverged: Vec<&str> = DIVERGED.iter().map(|(t, _)| *t).collect();
    for (text, want) in VALIDATION.iter().filter(|(t, _)| !diverged.contains(t)).chain(DIVERGED) {
        let body: Value = serde_json::from_str(text).unwrap();
        let got = parse_generate(&body);
        match (want, got) {
            (Ok((ids, count, rank, rid_chars)), Ok(r)) => {
                assert_eq!(r.input_ids, *ids, "{text}");
                assert_eq!(r.max_new_tokens, *count, "{text}");
                assert_eq!(r.routed_dp_rank, *rank, "{text}");
                assert_eq!(r.rid.map(|s| s.chars().count()), *rid_chars, "{text}");
            }
            (Err(message), Err(got)) => assert_eq!(got, *message, "{text}"),
            (want, got) => panic!("{text}: want {want:?}, got {got:?}"),
        }
    }
}

#[test]
fn every_diverged_case_is_a_golden_case() {
    for (text, _) in DIVERGED {
        assert!(VALIDATION.iter().any(|(t, _)| t == text), "{text}");
    }
}

#[test]
fn eos_terminated_requests_carry_their_stop_fields() {
    let body: Value = serde_json::from_str(
        r#"{"input_ids":[1,2],"stream":true,"sampling_params":{"max_new_tokens":8,"stop_token_ids":[5,6],"min_new_tokens":2}}"#,
    )
    .unwrap();
    let r = parse_generate(&body).unwrap();
    assert_eq!((r.ignore_eos, r.stop_token_ids, r.min_new_tokens), (false, vec![5, 6], 2));
    for bad in [
        r#"{"input_ids":[1],"stream":true,"sampling_params":{"max_new_tokens":8,"stop_token_ids":[154880]}}"#,
        r#"{"input_ids":[1],"stream":true,"sampling_params":{"max_new_tokens":8,"stop_token_ids":5}}"#,
        r#"{"input_ids":[1],"stream":true,"sampling_params":{"max_new_tokens":8,"min_new_tokens":9}}"#,
    ] {
        assert!(parse_generate(&serde_json::from_str(bad).unwrap()).is_err(), "{bad}");
    }
}

#[test]
fn the_cache_salt_is_text_and_empty_means_none() {
    let salt = |s: &str| {
        let text = format!(r#"{{"input_ids":[1],"sampling_params":{{"max_new_tokens":8}}{s}}}"#);
        parse_generate(&serde_json::from_str(&text).unwrap()).map(|r| r.cache_salt)
    };
    assert_eq!(salt(""), Ok(None));
    assert_eq!(salt(r#","cache_salt":null"#), Ok(None));
    assert_eq!(salt(r#","cache_salt":"""#), Ok(None));
    assert_eq!(salt(r#","cache_salt":"run-a""#), Ok(Some("run-a".into())));
    assert_eq!(salt(r#","cache_salt":7"#), Err("cache_salt must be a string"));
}

#[test]
fn a_stop_ends_the_stream_with_the_matched_token() {
    let mut channel = Channel::new(Some("r".into()), 2);
    channel.token(1, 9, false);
    let bytes = String::from_utf8(channel.stop(1, 154820)).unwrap();
    assert_eq!(
        bytes,
        "data: {\"output_ids\":[9],\"meta_info\":{\"dp_rank\":1,\"finish_reason\":{\"type\":\"stop\",\"matched\":154820},\"completion_tokens\":1,\"prompt_tokens\":2,\"id\":\"r\"}}\n\ndata: [DONE]\n\n"
    );
}

fn sampling_of(params: &str) -> Result<Option<Sample>, &'static str> {
    let text = format!("{{\"input_ids\": [1], \"stream\": true, \"sampling_params\": {{\"max_new_tokens\": 4{params}}}}}");
    parse_generate(&serde_json::from_str(&text).unwrap()).map(|r| r.sampling)
}

#[test]
fn sampling_params_follow_sglang_defaults_and_ranges() {
    // SGLang's default temperature is 1.0; below its epsilon a request is greedy.
    let full = Sample { temperature: 1.0, top_p: 1.0, top_k: -1, min_p: 0.0, seed: None };
    assert_eq!(sampling_of(""), Ok(Some(full)));
    assert_eq!(sampling_of(", \"temperature\": 0"), Ok(None));
    assert_eq!(sampling_of(", \"temperature\": false"), Ok(None));
    assert_eq!(sampling_of(", \"temperature\": 1e-7, \"top_k\": 5"), Ok(None));
    assert_eq!(
        sampling_of(", \"temperature\": 0.7, \"top_p\": 0.9, \"top_k\": 40, \"min_p\": 0.05, \"sampling_seed\": 11"),
        Ok(Some(Sample { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.05, seed: Some(11) }))
    );
    for bad in [
        ", \"temperature\": -1",
        ", \"top_p\": 0",
        ", \"top_p\": 1.5",
        ", \"top_k\": 0",
        ", \"top_k\": -2",
        ", \"min_p\": 1.5",
        ", \"sampling_seed\": -1",
        ", \"temperature\": \"hot\"",
    ] {
        assert!(sampling_of(bad).is_err(), "{bad}");
    }
    // Items the device path does not apply yet are refused unless neutral.
    for refused in [", \"regex\": \"a\"", ", \"stop\": [\"x\"]"] {
        assert_eq!(sampling_of(refused), Err(SAMPLING_REFUSED), "{refused}");
    }
}

fn extras_of(params: &str) -> Result<Option<SamplingExtras>, &'static str> {
    let text = format!("{{\"input_ids\": [1], \"stream\": true, \"sampling_params\": {{\"max_new_tokens\": 4{params}}}}}");
    parse_generate(&serde_json::from_str(&text).unwrap()).map(|r| r.extras)
}

#[test]
fn penalties_and_logit_bias_take_sglang_forms_and_ranges() {
    assert_eq!(extras_of(", \"frequency_penalty\": 0.0, \"repetition_penalty\": 1.0"), Ok(None));
    assert_eq!(
        extras_of(", \"temperature\": 0, \"frequency_penalty\": 0.5, \"logit_bias\": {\"9\": -1.5, \"5\": 2}"),
        Ok(Some(SamplingExtras { frequency_penalty: 0.5, logit_bias: vec![(5, 2.0), (9, -1.5)], ..Default::default() }))
    );
    for bad in [
        ", \"presence_penalty\": 2.5",
        ", \"repetition_penalty\": 0",
        ", \"logit_bias\": {\"154880\": 1.0}",
        ", \"logit_bias\": {\"x\": 1.0}",
        ", \"logit_bias\": [[5, 1.0]]",
    ] {
        assert!(extras_of(bad).is_err(), "{bad}");
    }
    // Streaming logprobs stay refused.
    let text = "{\"input_ids\": [1], \"stream\": true, \"return_logprob\": true, \"sampling_params\": {\"max_new_tokens\": 4}}";
    assert_eq!(parse_generate(&serde_json::from_str(text).unwrap()).map(|_| ()), Err(SAMPLING_REFUSED));
}

fn logprobs_of(fields: &str) -> Result<(bool, Option<u8>), &'static str> {
    let text = format!("{{\"input_ids\": [1], \"sampling_params\": {{\"max_new_tokens\": 4}}{fields}}}");
    parse_generate(&serde_json::from_str(&text).unwrap()).map(|r| (r.stream, r.top_logprobs))
}

#[test]
fn non_streaming_requests_take_sglang_output_logprobs() {
    assert_eq!(logprobs_of(""), Ok((false, None)));
    assert_eq!(logprobs_of(", \"stream\": false"), Ok((false, None)));
    assert_eq!(logprobs_of(", \"return_logprob\": true"), Ok((false, Some(0))));
    // The recording client's request: 20 alternatives, no prompt logprobs.
    assert_eq!(
        logprobs_of(", \"return_logprob\": true, \"top_logprobs_num\": 20, \"logprob_start_len\": -1"),
        Ok((false, Some(20)))
    );
    // Without return_logprob the other fields change nothing, as in SGLang.
    assert_eq!(logprobs_of(", \"top_logprobs_num\": 5, \"logprob_start_len\": 0"), Ok((false, None)));
    assert_eq!(logprobs_of(", \"return_logprob\": true, \"top_logprobs_num\": 21"), Err("top_logprobs_num must be between 0 and 20"));
    assert_eq!(logprobs_of(", \"return_logprob\": 1"), Err("return_logprob must be a boolean"));
    for refused in [
        ", \"return_logprob\": true, \"logprob_start_len\": 0",
        ", \"return_logprob\": true, \"stream\": true",
        ", \"token_ids_logprob\": [1]",
    ] {
        assert_eq!(logprobs_of(refused), Err(SAMPLING_REFUSED), "{refused}");
    }
    // MiMo's vocabulary.
    let text = "{\"input_ids\": [152575, 152576], \"sampling_params\": {\"max_new_tokens\": 4}}";
    assert_eq!(parse_generate(&serde_json::from_str(text).unwrap()).map(|_| ()), Err("Input token is outside the vocabulary"));
}
