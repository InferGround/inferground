//! The q_b permute entry's host oracle against the Rust load-time layout.
//!
//! The device body (`csrc/d41f_permute_qb_vendor.cu`) is a thin launcher over the
//! vendor `permute_q_b_proj` kernel; the oracle in `csrc/permute_qb_ops.cpp`
//! applies the same index expression on host memory. This test drives the oracle
//! and compares the result with `ds41f_weights::layout::q_b_proj_layout` byte for
//! byte, on both tables the pair carries:
//!
//!   * the weight rows (`rows * q_lora` fp8 bytes), and
//!   * the MN-major int32 word table (`words * align_up(rows, 4)` words).
//!
//! It is the CPU half of the byte-identity criterion. The device half is the
//! on-device check: run the compiled launcher on the same fixture and compare its
//! outputs with this oracle's (the report carries the payload plan, not a
//! fabricated result).
//!
//! The fixture is small on purpose - 8 heads x 32 dims x 256-wide K - so the test
//! runs everywhere. The destination 32-row blocks draw from two source blocks at
//! this geometry, which is the property the expanded table exists for.

use std::ffi::c_void;

use ds41f_shim::permute;
use ds41f_sys::abi::{dtype, Tensor};
use ds41f_weights::layout::{q_b_proj_layout, q_b_word_table};

/// The geometry of one fixture: `rows = h_q * d_q`, `words = q_lora / 128`.
struct Fixture {
    h_q: usize,
    d_q: usize,
    q_lora: usize,
    rows: usize,
    words: usize,
    aligned: usize,
    weight: Vec<u8>,
    sf: Vec<u8>,
}

impl Fixture {
    fn new(h_q: usize, d_q: usize, q_lora: usize) -> Fixture {
        let rows = h_q * d_q;
        let words = q_lora / 128;
        let aligned = (rows + 3) / 4 * 4;
        let weight: Vec<u8> =
            (0..rows * q_lora).map(|i| ((i * 29 + i / 16) % 251) as u8).collect();
        // Distinct ue8m0 bytes, so a block scale copied from the wrong source
        // block cannot coincide with the right one.
        let sf: Vec<u8> = (0..(rows / 32) * (q_lora / 32))
            .map(|i| (100 + (i * 7) % 100) as u8)
            .collect();
        Fixture { h_q, d_q, q_lora, rows, words, aligned, weight, sf }
    }

    /// The kernel's scale input: the block table expanded in source row order.
    fn source_words(&self) -> Vec<i32> {
        let bytes = q_b_word_table(&self.sf, self.h_q, self.d_q, self.q_lora)
            .expect("the fixture's word table");
        bytes
            .chunks_exact(4)
            .map(|word| i32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect()
    }
}

fn mn_major(words: &[i32], rows: usize, word_count: usize, aligned: usize) -> Tensor {
    assert_eq!(words.len(), word_count * aligned);
    Tensor {
        data: words.as_ptr() as *mut c_void,
        shape: [rows as i64, word_count as i64, 0, 0],
        stride: [1, aligned as i64, 0, 0],
        ndim: 2,
        dtype: dtype::I32,
    }
}

/// Calls the host oracle on `fixture` and returns the two destination tables in
/// the layout's own byte form: weight bytes and word bytes.
fn oracle(fixture: &Fixture) -> (Vec<u8>, Vec<u8>) {
    let weight = Tensor::contiguous_2d(
        fixture.weight.as_ptr() as *mut c_void,
        fixture.rows as i64,
        fixture.q_lora as i64,
        dtype::FP8_E4M3,
    );
    let source_words = fixture.source_words();
    let scale = mn_major(&source_words, fixture.rows, fixture.words, fixture.aligned);
    let mut weight_out = vec![0u8; fixture.weight.len()];
    let mut weight_out_tensor = Tensor::contiguous_2d(
        weight_out.as_mut_ptr() as *mut c_void,
        fixture.rows as i64,
        fixture.q_lora as i64,
        dtype::FP8_E4M3,
    );
    let mut word_out = vec![0i32; fixture.words * fixture.aligned];
    let mut word_out_tensor = Tensor {
        data: word_out.as_mut_ptr() as *mut c_void,
        shape: [fixture.rows as i64, fixture.words as i64, 0, 0],
        stride: [1, fixture.aligned as i64, 0, 0],
        ndim: 2,
        dtype: dtype::I32,
    };
    permute::permute_q_b_proj_ref(
        &weight,
        &scale,
        &mut weight_out_tensor,
        &mut word_out_tensor,
        fixture.h_q as i32,
        fixture.d_q as i32,
    )
    .expect("the fixture geometry is legal");
    let word_bytes: Vec<u8> = word_out.iter().flat_map(|word| word.to_le_bytes()).collect();
    (weight_out, word_bytes)
}

/// The oracle and the Rust layout produce the same bytes on both tables, for
/// three geometries including one whose destination blocks are split.
#[test]
fn the_host_oracle_reproduces_q_b_proj_layout_byte_for_byte() {
    for (h_q, d_q, q_lora) in [(8usize, 32usize, 256usize), (2, 32, 128), (4, 64, 256)] {
        let fixture = Fixture::new(h_q, d_q, q_lora);
        let (oracle_weight, oracle_words) = oracle(&fixture);
        let (layout_weight, layout_words) =
            q_b_proj_layout(&fixture.weight, &fixture.sf, h_q, d_q, q_lora).expect("the layout");
        assert_eq!(oracle_weight, layout_weight, "weight rows at {h_q}x{d_q}x{q_lora}");
        assert_eq!(oracle_words, layout_words, "word rows at {h_q}x{d_q}x{q_lora}");
        assert_eq!(layout_words.len(), fixture.words * fixture.aligned * 4);
    }
}

/// The oracle refuses the same descriptors the device entry does, and writes
/// nothing when it does. A geometry the kernel's index expression cannot serve
/// (a row count not explained by h_q * d_q) is the representative rejection.
#[test]
fn a_rejected_fixture_leaves_the_destinations_untouched() {
    let fixture = Fixture::new(8, 32, 256);
    let weight = Tensor::contiguous_2d(
        fixture.weight.as_ptr() as *mut c_void,
        fixture.rows as i64,
        fixture.q_lora as i64,
        dtype::FP8_E4M3,
    );
    let source_words = fixture.source_words();
    let scale = mn_major(&source_words, fixture.rows, fixture.words, fixture.aligned);
    let mut weight_out = vec![0xA5u8; fixture.weight.len()];
    let mut weight_out_tensor = Tensor::contiguous_2d(
        weight_out.as_mut_ptr() as *mut c_void,
        fixture.rows as i64,
        fixture.q_lora as i64,
        dtype::FP8_E4M3,
    );
    let mut word_out = vec![i32::MIN; fixture.words * fixture.aligned];
    let mut word_out_tensor = Tensor {
        data: word_out.as_mut_ptr() as *mut c_void,
        shape: [fixture.rows as i64, fixture.words as i64, 0, 0],
        stride: [1, fixture.aligned as i64, 0, 0],
        ndim: 2,
        dtype: dtype::I32,
    };
    let err = permute::permute_q_b_proj_ref(
        &weight,
        &scale,
        &mut weight_out_tensor,
        &mut word_out_tensor,
        3,
        32,
    )
    .expect_err("3 * 32 is not the weight's row count");
    assert!(err.contains("rows"), "{err}");
    assert!(weight_out.iter().all(|byte| *byte == 0xA5), "the weight destination was written");
    assert!(word_out.iter().all(|word| *word == i32::MIN), "the word destination was written");
}
