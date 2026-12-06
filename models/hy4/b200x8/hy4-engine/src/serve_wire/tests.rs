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
/// greedy requests (`ignore_eos` true); this one takes EOS-terminated and sampled requests.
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
}

fn logprobs_of(fields: &str, params: &str) -> Result<(Option<u8>, Option<SamplingExtras>), &'static str> {
    let text = format!("{{\"input_ids\": [1], \"stream\": true{fields}, \"sampling_params\": {{\"max_new_tokens\": 4{params}}}}}");
    parse_generate(&serde_json::from_str(&text).unwrap()).map(|r| (r.logprobs, r.extras))
}

/// SGLang's `return_logprob` and `top_logprobs_num` (at most 20): the worker computes them with the
/// sampling extras; without `return_logprob` the count is ignored, as SGLang does. Input logprobs
/// (another `logprob_start_len`, `token_ids_logprob`) and text in the logprobs are refused.
#[test]
fn return_logprob_takes_sglang_fields_and_reaches_the_extras() {
    let with = |k| Ok((Some(k), Some(SamplingExtras { logprobs: Some(k), ..Default::default() })));
    assert_eq!(logprobs_of("", ""), Ok((None, None)));
    assert_eq!(logprobs_of(", \"return_logprob\": false, \"top_logprobs_num\": 5", ""), Ok((None, None)));
    assert_eq!(logprobs_of(", \"return_logprob\": null", ""), Ok((None, None)));
    assert_eq!(logprobs_of(", \"return_logprob\": true", ""), with(0));
    assert_eq!(logprobs_of(", \"return_logprob\": true, \"top_logprobs_num\": 20", ""), with(20));
    assert_eq!(logprobs_of(", \"return_logprob\": true, \"top_logprobs_num\": null, \"logprob_start_len\": -1", ""), with(0));
    assert_eq!(
        logprobs_of(", \"return_logprob\": true, \"top_logprobs_num\": 3", ", \"temperature\": 0, \"frequency_penalty\": 0.5"),
        Ok((Some(3), Some(SamplingExtras { frequency_penalty: 0.5, logprobs: Some(3), ..Default::default() })))
    );
    for bad in [", \"top_logprobs_num\": 21", ", \"top_logprobs_num\": -1", ", \"top_logprobs_num\": \"5\"", ", \"top_logprobs_num\": 2.5"] {
        assert_eq!(
            logprobs_of(&format!(", \"return_logprob\": true{bad}"), ""),
            Err("top_logprobs_num must be an integer in [0, 20]"),
            "{bad}"
        );
    }
    assert_eq!(logprobs_of(", \"return_logprob\": 1", ""), Err("return_logprob must be a boolean"));
    for refused in [
        ", \"return_logprob\": true, \"logprob_start_len\": 0",
        ", \"return_logprob\": true, \"token_ids_logprob\": [5]",
        ", \"token_ids_logprob\": [5]",
        ", \"return_logprob\": true, \"return_text_in_logprobs\": true",
    ] {
        assert_eq!(logprobs_of(refused, ""), Err(SAMPLING_REFUSED), "{refused}");
    }
}

/// The events of a `return_logprob` stream: SGLang's `meta_info` fields after the others,
/// cumulative like `output_ids`, compact like the rest, floats as Python writes them; the top
/// lists only with `top_logprobs_num` > 0; a token the worker sent no logprob for has nulls.
#[test]
fn a_logprob_stream_carries_sglangs_cumulative_meta_info_fields() {
    let first = TokenLogprob { logprob: -0.1, top: vec![(9, -0.1), (3, -2.5)] };
    // -2^-23: Python writes it in scientific notation, -1.1920928955078125e-07.
    let second = TokenLogprob { logprob: -f32::EPSILON, top: vec![(4, -f32::EPSILON), (8, -16.0)] };
    let mut channel = Channel::with_logprobs(Some("r".into()), 2, Some(2));
    assert_eq!(
        String::from_utf8(channel.token_with_logprob(0, 9, Some(&first), false)).unwrap(),
        "data: {\"output_ids\":[9],\"meta_info\":{\"dp_rank\":0,\"completion_tokens\":1,\"prompt_tokens\":2,\"id\":\"r\",\
         \"input_token_logprobs\":[],\"output_token_logprobs\":[[-0.10000000149011612,9,null]],\"output_token_logprobs_length\":1,\
         \"input_top_logprobs\":[],\"output_top_logprobs\":[[[-0.10000000149011612,9,null],[-2.5,3,null]]]}}\n\n"
    );
    assert_eq!(
        String::from_utf8(channel.token_with_logprob(0, 4, Some(&second), true)).unwrap(),
        "data: {\"output_ids\":[9,4],\"meta_info\":{\"dp_rank\":0,\"completion_tokens\":2,\"prompt_tokens\":2,\"id\":\"r\",\
         \"input_token_logprobs\":[],\"output_token_logprobs\":[[-0.10000000149011612,9,null],[-1.1920928955078125e-07,4,null]],\
         \"output_token_logprobs_length\":2,\"input_top_logprobs\":[],\"output_top_logprobs\":[[[-0.10000000149011612,9,null],\
         [-2.5,3,null]],[[-1.1920928955078125e-07,4,null],[-16.0,8,null]]]}}\n\ndata: [DONE]\n\n"
    );
    // Without top logprobs: no top lists; a missing logprob is written as nulls; stop and abort
    // carry the lists too.
    let mut plain = Channel::with_logprobs(None, 1, Some(0));
    let text = String::from_utf8(plain.token_with_logprob(3, 5, None, false)).unwrap();
    assert!(text.ends_with(",\"input_token_logprobs\":[],\"output_token_logprobs\":[[null,5,null]],\"output_token_logprobs_length\":1}}\n\n"), "{text}");
    assert!(!text.contains("top_logprobs"));
    let stop = String::from_utf8(plain.stop(3, 154820)).unwrap();
    assert!(stop.contains("\"prompt_tokens\":1,\"input_token_logprobs\":[],\"output_token_logprobs\":[[null,5,null]],\"output_token_logprobs_length\":1}}"), "{stop}");
    let abort = String::from_utf8(plain.abort()).unwrap();
    assert!(abort.contains("\"prompt_tokens\":1,\"input_token_logprobs\":[],\"output_token_logprobs\":[[null,5,null]],\"output_token_logprobs_length\":1}}"), "{abort}");
    // A top list longer than top_logprobs_num is cut to it.
    let mut one = Channel::with_logprobs(None, 1, Some(1));
    let text = String::from_utf8(one.token_with_logprob(0, 9, Some(&first), false)).unwrap();
    assert!(text.contains("\"output_top_logprobs\":[[[-0.10000000149011612,9,null]]]"), "{text}");
    // Without return_logprob the bytes are the earlier ones, logprob or not.
    let mut old = Channel::new(Some("r".into()), 2);
    let mut new = Channel::new(Some("r".into()), 2);
    assert_eq!(old.token(0, 9, false), new.token_with_logprob(0, 9, Some(&first), false));
}

/// Python's `repr` of a float: fixed notation for exponents -4..=15, scientific outside with two
/// exponent digits at least; non-finite values (which JSON lacks) as null.
#[test]
fn floats_are_written_as_python_writes_them() {
    let python = |x: f64| {
        let mut out = String::new();
        python_json_float(x, &mut out);
        out
    };
    for (x, want) in [
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (-25.0, "-25.0"),
        (-2.5, "-2.5"),
        (123.456, "123.456"),
        (f64::from(-0.1f32), "-0.10000000149011612"),
        (0.0001, "0.0001"),
        (0.00001, "1e-05"),
        (-1.1920928955078125e-7, "-1.1920928955078125e-07"),
        (1e15, "1000000000000000.0"),
        (1e16, "1e+16"),
        (1.2345678901234568e17, "1.2345678901234568e+17"),
        (f64::from(f32::MIN), "-3.4028234663852886e+38"),
        (5e-324, "5e-324"),
        (f64::NEG_INFINITY, "null"),
        (f64::NAN, "null"),
    ] {
        assert_eq!(python(x), want, "{x:e}");
    }
}
