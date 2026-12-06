//! Default-off prefill index placement matching the fixed native DI producer.

use std::sync::OnceLock;

const ENV: &str = "DS41F_SWA_INDEX_NATIVE";

fn parse(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("") | Some("0") | Some("off") | Some("false") => Ok(false),
        Some("1") | Some("on") | Some("true") => Ok(true),
        Some(other) => Err(format!("{ENV} must be 0 or 1, got {other:?}")),
    }
}

pub(super) fn requested() -> Result<bool, String> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    VALUE.get_or_init(|| parse(std::env::var(ENV).ok().as_deref())).clone()
}

/// DI expand_swa_index writes its live ascending segment before every -1 pad.
/// The slot positions are operands: equal live keys in different columns do
/// not imply equal finite-precision FlashMLA context or output scale bytes.
pub(super) fn build(n: usize, topk: usize) -> Vec<u8> {
    assert!(n > 0 && topk > 0);
    let padded = super::align_up(topk, 8);
    let mut rows = vec![-1i32; n * padded];
    for t in 0..n {
        let first = t.saturating_sub(topk - 1);
        let count = (t + 1).min(topk);
        for j in 0..count {
            rows[t * padded + j] = (first + j) as i32;
        }
    }
    let mut bytes = Vec::with_capacity(rows.len() * 4);
    for value in rows {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_selector_keeps_every_default_off() {
        for value in [None, Some(""), Some("0"), Some("off"), Some("false")] {
            assert_eq!(parse(value), Ok(false));
        }
        for value in [Some("1"), Some("on"), Some("true")] {
            assert_eq!(parse(value), Ok(true));
        }
        for value in [Some("2"), Some("yes"), Some("TRUE"), Some(" 1"), Some("native")] {
            assert!(parse(value).unwrap_err().contains(ENV));
        }
    }

    #[test]
    fn actual_n512_head_and_tail_fixtures_are_distinct_and_exact() {
        let native = build(512, 128);
        let old = super::super::window_index_table_bytes(512, 128);
        assert_eq!(crate::tapio::sha256_hex(&native),
            "25c57c6069a5ed14dd5366f354a2129dbcb3fe9bb51c148ef15abe8f1bc40259");
        assert_eq!(crate::tapio::sha256_hex(&old),
            "cd399b61d897b9c4a1953a203cc66411de0058a255b77ad5599bf22659339871");
        assert_ne!(native, old, "the wrong actual slot placement must be rejected");
        assert_eq!(&native[127 * 128 * 4..], &old[127 * 128 * 4..]);
    }

    #[test]
    fn edge_lengths_keep_ordered_keys_and_pad_only_after_the_live_segment() {
        for n in [1usize, 2, 3, 16, 32, 127, 128, 129, 511, 512, 513, 1023, 1024, 1025] {
            for width in [1usize, 3, 7, 9, 128] {
                let width = width.min(n);
                let padded = super::super::align_up(width, 8);
                let native = build(n, width);
                let old = super::super::window_index_table_bytes(n, width);
                assert_eq!(native.len(), n * padded * 4);
                for t in 0..n {
                    let decode = |raw: &[u8]| -> Vec<i32> {
                        raw[t * padded * 4..(t + 1) * padded * 4].chunks_exact(4)
                            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
                    };
                    let a = decode(&native);
                    let b = decode(&old);
                    let live: Vec<i32> = b.iter().copied().filter(|value| *value >= 0).collect();
                    assert_eq!(a.iter().copied().filter(|value| *value >= 0).collect::<Vec<_>>(), live);
                    assert_eq!(&a[..live.len()], live.as_slice());
                    assert!(a[live.len()..].iter().all(|value| *value == -1));
                    assert_eq!(live.len(), (t + 1).min(width));
                    assert_eq!(live.last().copied(), Some(t as i32));
                    if t + 1 >= width { assert_eq!(a, b); }
                }
            }
        }
    }
}
