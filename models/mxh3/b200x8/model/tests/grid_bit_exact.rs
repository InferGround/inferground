//! Bit-exactness gate for the fp64 position-grid primitives.
//!
//! Reads `tests/fixtures/grid_reference.txt`, regenerated from the Python host
//! twin by `tests/fixtures/gen_grid_reference.py`. Every numeric field is an
//! f64 IEEE-754 bit pattern in hex, so a match here is a last-ulp match, not a
//! tolerance match -- which is the contract the RoPE position grid needs
//! (frozen P3.0 contract, section C2: the fp64 position grid is bitwise).
//!
//! Coverage: all eight primitives of slice P3.2-c over the shapes and lengths the
//! two L1 builders actually call, plus the pairwise-kernel branch boundaries
//! (`n < 8`, `8 <= n <= 128`, `n > 128`) and the `n = 16` pairwise-vs-sequential
//! divergence.

use std::fs;

use mxh3_engine::pack::grid;

fn bits(token: &str) -> u64 {
    u64::from_str_radix(token, 16).unwrap_or_else(|_| panic!("bad hex bit pattern: {token}"))
}

fn value(token: &str) -> f64 {
    f64::from_bits(bits(token))
}

fn values(tokens: &[&str]) -> Vec<f64> {
    tokens.iter().map(|t| value(t)).collect()
}

fn bit_values(actual: &[f64]) -> Vec<u64> {
    actual.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn grid_primitives_are_bit_exact_against_the_python_twin() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/grid_reference.txt"
    );
    let text = fs::read_to_string(path).expect("grid fixture is committed next to this test");

    let mut records = 0usize;
    let mut seen: Vec<&str> = Vec::new();

    for (line_no, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let tag = tokens[0];
        if !seen.contains(&tag) {
            seen.push(tag);
        }
        let where_ = format!("line {} ({tag})", line_no + 1);
        match tag {
            "linspace" => {
                let start = value(tokens[1]);
                let stop = value(tokens[2]);
                let num: i64 = tokens[3].parse().unwrap();
                let expected = values(&tokens[4..]);
                assert_eq!(
                    bit_values(&grid::linspace_no_endpoint(start, stop, num)),
                    bit_values(&expected),
                    "{where_}"
                );
            }
            "axis" => {
                let dim: i64 = tokens[1].parse().unwrap();
                let patch: i64 = tokens[2].parse().unwrap();
                let sqrt_area = value(tokens[3]);
                let expected = values(&tokens[4..]);
                assert_eq!(
                    bit_values(&grid::axis_from_sqrt_area(dim, patch, sqrt_area)),
                    bit_values(&expected),
                    "{where_}"
                );
            }
            "pairwise" => {
                let n: usize = tokens[1].parse().unwrap();
                assert_eq!(tokens.len(), 3 + n, "{where_}: record length");
                let input: Vec<f64> = values(&tokens[2..2 + n]);
                let expected = value(tokens[2 + n]);
                assert_eq!(
                    grid::pairwise_sum(&input).to_bits(),
                    expected.to_bits(),
                    "{where_}"
                );
            }
            "temporal_span" => {
                let n: i64 = tokens[1].parse().unwrap();
                assert_eq!(
                    grid::temporal_position_span(n).to_bits(),
                    value(tokens[2]).to_bits(),
                    "{where_}"
                );
            }
            "video_span" => {
                let n: i64 = tokens[1].parse().unwrap();
                assert_eq!(
                    grid::video_t_span(n).to_bits(),
                    value(tokens[2]).to_bits(),
                    "{where_}"
                );
            }
            "video_t_grid" => {
                let n: usize = tokens[1].parse().unwrap();
                let origin = value(tokens[2]);
                assert_eq!(tokens.len(), 3 + n, "{where_}: record length");
                let expected = values(&tokens[3..3 + n]);
                assert_eq!(
                    bit_values(&grid::video_t_grid(n as i64, origin)),
                    bit_values(&expected),
                    "{where_}"
                );
            }
            "frame_grid" => {
                let h_count: usize = tokens[1].parse().unwrap();
                let h_grid = values(&tokens[2..2 + h_count]);
                let w_off = 2 + h_count;
                let w_count: usize = tokens[w_off].parse().unwrap();
                let w_grid = values(&tokens[w_off + 1..w_off + 1 + w_count]);
                let expected = values(&tokens[w_off + 1 + w_count..]);
                assert_eq!(
                    bit_values(&grid::frame_grid(&h_grid, &w_grid)),
                    bit_values(&expected),
                    "{where_}"
                );
            }
            "align_up" => {
                let used: i64 = tokens[1].parse().unwrap();
                let expected: i64 = tokens[2].parse().unwrap();
                assert_eq!(grid::align_up(used), expected, "{where_}");
            }
            other => panic!(
                "unknown fixture record tag `{other}` at line {}",
                line_no + 1
            ),
        }
        records += 1;
    }

    // Guard against a truncated fixture silently reducing coverage.
    assert!(
        records >= 60,
        "expected the full fixture, saw {records} records"
    );
    for required in [
        "linspace",
        "axis",
        "pairwise",
        "temporal_span",
        "video_span",
        "video_t_grid",
        "frame_grid",
        "align_up",
    ] {
        assert!(
            seen.contains(&required),
            "fixture never exercises {required}"
        );
    }
}

#[test]
fn pairwise_and_sequential_spans_agree_below_sixteen_and_diverge_at_sixteen() {
    // The invariant the two L1 negative cases exist to protect: a merge of the
    // two strategies is invisible for n < 16 and moves the last ulp from n = 16
    // (`minimax_h3_packing.cpp:9-14`).
    for n in 0..16 {
        assert_eq!(
            grid::temporal_position_span(n).to_bits(),
            grid::video_t_span(n).to_bits(),
            "strategies must agree at n={n}"
        );
    }
    assert_ne!(
        grid::temporal_position_span(16).to_bits(),
        grid::video_t_span(16).to_bits()
    );
}
