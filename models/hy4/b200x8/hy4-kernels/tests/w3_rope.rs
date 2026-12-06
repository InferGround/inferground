//! Contract tests: interleaved partial RoPE and the 132-byte indexer K row.
//!
//! The rope expectations come from the Phase 2 oracle twins
//! (the internal `hy4_ref.py`: `rope_cos_sin` / `apply_rope_interleave`),
//! narrowed to the f32 bit patterns the oracle produces. **Caveat:** those bit
//! patterns were generated on the project sandbox's glibc libm; a different libm
//! may differ in the last ulp of `cos`/`sin`. That is why the *hardware* gate
//! (G-W3-7) compares the device against the host twin computed on the same
//! machine, not against these constants.
//!
//! The negative controls matter as much as the positive ones here: the indexer and
//! MLA slice the 64 rotated dims from opposite ends of the head, and getting that
//! backwards produces correct-looking shapes with silently wrong values.

#![cfg(target_os = "linux")]

use hy4_kernels::indexer_k::{
    self, INDEXER_K_DIM, INDEXER_K_ROW_BYTES, INDEXER_K_SCALE_OFFSET,
};
use hy4_kernels::rope::{apply_rope_interleaved_host, RopeLayout, RopeTable, ROPE_DIM, ROPE_THETA};
use hy4_kernels::Fp8Error;

/// Position 1 `cos` (first 8 of 64), oracle `rope_cos_sin(np.array([0,1,...]))`.
/// Regenerated 2026-11-25 for Hy4's theta 1e7 with the same oracle function (`rope_cos_sin`,
/// f32 order); at theta 8e6 that computation reproduces the previous constants within one ulp.
const ORACLE_COS_P1: [u32; 8] = [
    0x3F0A5140, 0x3F0A5140, 0x3F52A9B6, 0x3F52A9B6, 0x3F6F1EA9, 0x3F6F1EA9, 0x3F79CAC5, 0x3F79CAC5,
];
/// Position 1 `sin` (first 8 of 64). Regenerated 2026-09-24 (U-W3-1) when the table's
/// generation order was aligned to the reference's f32 arithmetic: two entries moved by
/// one ulp (`...AA4 -> ...AA5`, `...AA5 -> ...AA6`), matching the updated oracle.
/// Regenerated 2026-11-25 for theta 1e7 as above.
const ORACLE_SIN_P1: [u32; 8] = [
    0x3F576AA5, 0x3F576AA5, 0x3F117474, 0x3F117474, 0x3EB6D760, 0x3EB6D760, 0x3E6023D8, 0x3E6023D8,
];

/// The official `indexer_types` full set (21 layers), read from the checkpoint config.
const FULL_LAYERS: [u16; 21] = [
    0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74,
];

// ---------------------------------------------------------------------------
// table
// ---------------------------------------------------------------------------

#[test]
fn rope_table_contract_is_validated_not_defaulted() {
    assert!(RopeTable::new(ROPE_DIM, ROPE_THETA).is_ok());
    assert!(RopeTable::model().is_ok());
    match RopeTable::new(32, ROPE_THETA) {
        Err(Fp8Error::InvalidArgument(_)) => {}
        other => panic!("dim != 64 must be refused, got {other:?}"),
    }
    match RopeTable::new(ROPE_DIM, 1.0e4) {
        Err(Fp8Error::InvalidArgument(_)) => {}
        other => panic!("theta != 8e6 must be refused, got {other:?}"),
    }
    let table = RopeTable::model().unwrap();
    assert!(table.cos_sin(&[]).is_err(), "empty positions must be refused");
    assert_eq!(RopeTable::chunks_for(0), 1);
    assert_eq!(RopeTable::chunks_for(4097), 2);
}

/// Distance in representable steps between two f32 values.
fn ulp_diff(a: f32, b: f32) -> u32 {
    (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs() as u32
}

#[test]
fn cos_sin_matches_the_oracle_bit_patterns() {
    let table = RopeTable::model().unwrap();
    let (cos, sin) = table.cos_sin(&[0, 1]).unwrap();
    // position 0 is the identity rotation, exactly
    for i in 0..ROPE_DIM as usize {
        assert_eq!(cos[i].to_bits(), 1.0f32.to_bits(), "cos[0][{i}]");
        assert_eq!(sin[i].to_bits(), 0.0f32.to_bits(), "sin[0][{i}]");
    }
    // Position 1, first four frequencies (interleaved: pairs repeat). The comparison is
    // "within one ulp of the oracle", not bit equality: the oracle computes these with
    // numpy's trig while the table uses the platform libm, and the two differ in the last
    // ulp on some arguments. Bit equality is asserted where it is meaningful -- between
    // the host table and the device table, which both consume this same table (G-W3-7).
    for (i, want) in ORACLE_COS_P1.iter().enumerate() {
        let got = cos[ROPE_DIM as usize + i];
        assert!(
            ulp_diff(got, f32::from_bits(*want)) <= 1,
            "cos[p=1][{i}]: {got} vs oracle {} exceeds 1 ulp",
            f32::from_bits(*want)
        );
    }
    for (i, want) in ORACLE_SIN_P1.iter().enumerate() {
        let got = sin[ROPE_DIM as usize + i];
        assert!(
            ulp_diff(got, f32::from_bits(*want)) <= 1,
            "sin[p=1][{i}]: {got} vs oracle {} exceeds 1 ulp",
            f32::from_bits(*want)
        );
    }
    // interleaving: dims 2i and 2i+1 share one frequency
    for i in (0..ROPE_DIM as usize).step_by(2) {
        assert_eq!(cos[i].to_bits(), cos[i + 1].to_bits());
        assert_eq!(sin[i].to_bits(), sin[i + 1].to_bits());
    }
}

#[test]
fn large_positions_stay_finite_and_distinct() {
    let table = RopeTable::model().unwrap();
    let (cos, sin) = table.cos_sin(&[0, 999_999]).unwrap();
    let dim = ROPE_DIM as usize;
    for i in 0..dim {
        assert!(cos[dim + i].is_finite() && sin[dim + i].is_finite());
    }
    assert!(
        (0..dim).any(|i| cos[dim + i] != cos[i] || sin[dim + i] != sin[i]),
        "position 999999 must not look like position 0"
    );
}

// ---------------------------------------------------------------------------
// rotation: the two slice orders
// ---------------------------------------------------------------------------

fn unit_row(len: usize) -> Vec<f32> {
    let mut x = vec![0.0f32; len];
    x[0] = 1.0;
    x
}

#[test]
fn indexer_layout_rotates_the_first_64_dims_only() {
    let table = RopeTable::model().unwrap();
    let (cos, sin) = table.cos_sin(&[1]).unwrap();
    let row_len = 128usize;
    // A 1.0 in the first (rotated) pair and a 1.0 in the pass half.
    let mut x = unit_row(row_len);
    x[64] = 1.0;
    let before = x.clone();
    apply_rope_interleaved_host(&mut x, &cos, &sin, 1, row_len as u32, RopeLayout::IndexerRopeFirst)
        .unwrap();
    // the rotated pair becomes (cos, sin) exactly: x = (1, 0)
    assert_eq!(x[0].to_bits(), cos[0].to_bits());
    assert_eq!(x[1].to_bits(), sin[0].to_bits());
    // the pass half is untouched, bit for bit
    assert_eq!(&x[64..], &before[64..]);
}

#[test]
fn mla_layout_rotates_the_last_64_dims_only() {
    let table = RopeTable::model().unwrap();
    let (cos, sin) = table.cos_sin(&[1]).unwrap();
    let row_len = 256usize;
    let mut x = unit_row(row_len);
    x[row_len - ROPE_DIM as usize] = 1.0;
    let before = x.clone();
    apply_rope_interleaved_host(&mut x, &cos, &sin, 1, row_len as u32, RopeLayout::MlaRopeLast)
        .unwrap();
    let base = row_len - ROPE_DIM as usize;
    assert_eq!(x[base].to_bits(), cos[0].to_bits());
    assert_eq!(x[base + 1].to_bits(), sin[0].to_bits());
    assert_eq!(&x[..base], &before[..base], "the nope half must not move");
}

#[test]
fn swapping_the_layout_changes_the_result_negative_control() {
    // The two layouts are indistinguishable by shape, so the control is that they
    // must produce *different* values on the same input: if this ever passes with
    // equal outputs, the layout parameter is not being honoured.
    let table = RopeTable::model().unwrap();
    let (cos, sin) = table.cos_sin(&[7]).unwrap();
    let row_len = 256usize;
    let mut a = vec![0.25f32; row_len];
    let mut b = a.clone();
    apply_rope_interleaved_host(&mut a, &cos, &sin, 1, row_len as u32, RopeLayout::MlaRopeLast)
        .unwrap();
    apply_rope_interleaved_host(&mut b, &cos, &sin, 1, row_len as u32, RopeLayout::IndexerRopeFirst)
        .unwrap();
    assert_ne!(a, b, "the two layouts must not agree on a constant row");
}

#[test]
fn position_zero_is_an_exact_identity_for_both_layouts() {
    let table = RopeTable::model().unwrap();
    let (cos, sin) = table.cos_sin(&[0]).unwrap();
    for (row_len, layout) in [
        (128usize, RopeLayout::IndexerRopeFirst),
        (256usize, RopeLayout::MlaRopeLast),
    ] {
        let mut x: Vec<f32> = (0..row_len).map(|i| (i as f32) * 0.5 - 3.0).collect();
        let before = x.clone();
        apply_rope_interleaved_host(&mut x, &cos, &sin, 1, row_len as u32, layout).unwrap();
        assert_eq!(x, before, "row_len={row_len} position 0 must be the identity");
    }
}

#[test]
fn rotation_rejects_bad_shapes() {
    let table = RopeTable::model().unwrap();
    let (cos, sin) = table.cos_sin(&[1]).unwrap();
    let mut short = vec![0.0f32; 32];
    assert!(matches!(
        apply_rope_interleaved_host(&mut short, &cos, &sin, 1, 32, RopeLayout::MlaRopeLast),
        Err(Fp8Error::InvalidArgument(_))
    ));
    let mut row = vec![0.0f32; 128];
    assert!(matches!(
        apply_rope_interleaved_host(&mut row, &cos[..10], &sin, 1, 128, RopeLayout::IndexerRopeFirst),
        Err(Fp8Error::InvalidArgument(_))
    ));
    assert!(matches!(
        apply_rope_interleaved_host(&mut row[..64], &cos, &sin, 2, 128, RopeLayout::IndexerRopeFirst),
        Err(Fp8Error::InvalidArgument(_))
    ));
}

// ---------------------------------------------------------------------------
// indexer K row
// ---------------------------------------------------------------------------

fn sample_k(seed: f32) -> Vec<f32> {
    (0..INDEXER_K_DIM as usize)
        .map(|i| (i as f32 * 0.125 - 8.0) * seed)
        .collect()
}

#[test]
fn indexer_row_is_132_bytes_and_round_trips() {
    assert_eq!(INDEXER_K_ROW_BYTES, 132);
    assert_eq!(indexer_k::row_offset(3), 3 * 132);
    let k = sample_k(0.25);
    let mut row = vec![0u8; INDEXER_K_ROW_BYTES];
    let scale = indexer_k::encode_row(&k, &mut row).unwrap();
    // UE8M0: the scale is a power of two and equals what the row stores.
    assert_eq!(scale.to_bits() & 0x007F_FFFF, 0);
    assert_eq!(indexer_k::row_scale(&row).unwrap(), scale);
    // decode gives back e4m3 * scale, i.e. the same shape the activation quantiser produced
    let mut back = vec![0.0f32; INDEXER_K_DIM as usize];
    indexer_k::decode_row(&row, &mut back).unwrap();
    for (i, v) in back.iter().enumerate() {
        let expected = hy4_kernels::dequant::e4m3_to_f32(row[i]) * scale;
        assert_eq!(v.to_bits(), expected.to_bits(), "element {i}");
    }
    // the payload is byte-identical to the FP8 activation quantiser on the same input
    let bf16: Vec<u16> = k
        .iter()
        .map(|&v| hy4_kernels::dequant::f32_to_bf16_rne(v))
        .collect();
    let mut payload = vec![0u8; INDEXER_K_DIM as usize];
    let mut s = [0.0f32; 1];
    hy4_kernels::act_quant::act_quant_dynamic_host(
        &bf16,
        &mut payload,
        &mut s,
        1,
        INDEXER_K_DIM,
        hy4_kernels::Fp8ScaleFmt::Ue8m0,
    )
    .unwrap();
    assert_eq!(&row[..INDEXER_K_DIM as usize], &payload[..]);
    assert_eq!(
        f32::from_le_bytes([
            row[INDEXER_K_SCALE_OFFSET],
            row[INDEXER_K_SCALE_OFFSET + 1],
            row[INDEXER_K_SCALE_OFFSET + 2],
            row[INDEXER_K_SCALE_OFFSET + 3],
        ]),
        s[0]
    );
}

#[test]
fn indexer_row_refuses_bad_shapes_scales_and_inputs() {
    let mut row = vec![0u8; INDEXER_K_ROW_BYTES];
    assert!(matches!(
        indexer_k::encode_row(&sample_k(1.0)[..127], &mut row),
        Err(Fp8Error::InvalidArgument(_))
    ));
    assert!(matches!(
        indexer_k::encode_row(&sample_k(1.0), &mut row[..131]),
        Err(Fp8Error::InvalidArgument(_))
    ));
    // a non-power-of-two scale in the row must be refused on read
    let mut bad = vec![0u8; INDEXER_K_ROW_BYTES];
    bad[INDEXER_K_SCALE_OFFSET..INDEXER_K_SCALE_OFFSET + 4].copy_from_slice(&3.0f32.to_le_bytes());
    assert!(matches!(
        indexer_k::row_scale(&bad),
        Err(Fp8Error::InvalidArgument(_))
    ));
    // a non-finite k must not be silently quantised
    let mut k = sample_k(1.0);
    k[5] = f32::NAN;
    assert!(matches!(
        indexer_k::encode_row(&k, &mut row),
        Err(Fp8Error::InvalidArgument(_))
    ));
}

#[test]
fn indexer_k_exists_only_for_the_21_full_layers() {
    assert_eq!(FULL_LAYERS.len(), indexer_k::FULL_LAYER_COUNT);
    indexer_k::validate_layers(&FULL_LAYERS, &FULL_LAYERS).expect("the full set is valid");
    // layer 3 is shared: it must not be allowed a cache
    let mut with_shared = FULL_LAYERS.to_vec();
    with_shared.push(3);
    match indexer_k::validate_layers(&with_shared, &FULL_LAYERS) {
        Err(Fp8Error::Unsupported(_)) => {}
        other => panic!("a shared layer must be refused, got {other:?}"),
    }
    // a missing full layer is a malformed cache plan, not a silent shrink
    let short = &FULL_LAYERS[..20];
    assert!(matches!(
        indexer_k::validate_layers(short, &FULL_LAYERS),
        Err(Fp8Error::InvalidArgument(_))
    ));
    // an expected set that is not 21 layers is refused outright
    assert!(matches!(
        indexer_k::validate_layers(short, short),
        Err(Fp8Error::InvalidArgument(_))
    ));
}
