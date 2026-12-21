//! The device layout of a decode step's parameters and its validation. The
//! capture and replay themselves need a device (the lane's `mimo26f-w6-capture` line), but
//! the layout is exactly what the recorded kernels read, so it is pinned here.

use mimo26f_kernels::decode::{StepParams, DECODE_PARAM_BYTES, DECODE_PARAM_WORDS};

#[test]
fn parameters_are_validated_against_the_context() {
    let max = 1_048_576;
    StepParams { request: 0, position: 0, valid_len: 1 }.validate(max).expect("one token");
    StepParams { request: 3, position: 17, valid_len: 18 }.validate(max).expect("mid context");
    StepParams { request: 0, position: max - 1, valid_len: max }.validate(max).expect("full context");
    assert!(StepParams { request: 0, position: 0, valid_len: 0 }.validate(max).is_err());
    assert!(StepParams { request: 0, position: 0, valid_len: max + 1 }.validate(max).is_err());
    // the step's own token must be inside the visible window
    assert!(StepParams { request: 0, position: 5, valid_len: 5 }.validate(max).is_err());
}

#[test]
fn the_device_layout_is_four_words_with_a_reserved_slot() {
    assert_eq!(DECODE_PARAM_WORDS, 4);
    assert_eq!(DECODE_PARAM_BYTES, 16);
    let p = StepParams { request: 7, position: 1234, valid_len: 4096 };
    let bytes = p.to_le_bytes();
    assert_eq!(bytes.len(), DECODE_PARAM_BYTES);
    let word = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    assert_eq!(word(0), 7, "request in word 0");
    assert_eq!(word(4), 1234, "position in word 1");
    assert_eq!(word(8), 4096, "valid_len in word 2");
    assert_eq!(word(12), 0, "word 3 is reserved and must stay zero");
    // the encoder and a decoder agree, which is what the lane's read-back check does
    let read = StepParams { request: word(0), position: word(4), valid_len: word(8) };
    assert_eq!(read, p);
}

#[test]
fn the_default_is_refused_by_validation() {
    // a zeroed parameter block must never be a valid step (valid_len = 0)
    assert!(StepParams::default().validate(1_048_576).is_err());
}
