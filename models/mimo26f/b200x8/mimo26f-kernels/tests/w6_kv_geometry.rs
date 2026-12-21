//! The KV geometry's offset arithmetic, which is the host twin of the address
//! computation inside cuda/mimo26f_kv.cu. Running it in the sandbox is what keeps the device
//! path honest without a device: the lane then compares the device's bytes against the
//! offsets this file pins (G-W6-9).
//!
//! One MLA slot is the upstream packed row (512 e4m3 NoPE + 16 B scale + 128 B bf16
//! RoPE = 656 B); these tests pin both the row offsets and the segment offsets.

use mimo26f_kernels::kv_dev::KvGeometry;

/// The FP8 arena of the model: 78 layers, 21 full layers, 128-token blocks, 656 B rows.
fn geom(blocks: u32, table_stride: u32) -> KvGeometry {
    KvGeometry {
        blocks,
        table_stride,
        block_bytes: 128 * 78 * 656 + 128 * 21 * 132,
        mla_region_bytes: 128 * 78 * 656,
        per_token_mla: 656,
        pass_bytes: 512,
        scale_bytes: 16,
        rot_bytes: 128,
        row_bytes: 132,
        layers: 78,
        block_tokens: 128,
        full_layers: 21,
    }
}

#[test]
fn offsets_follow_the_declared_layout() {
    let g = geom(8, 8);
    g.validate().expect("valid geometry");
    // block payload: MLA region then indexer region
    assert_eq!(g.mla_region_bytes, 128 * 78 * 656);
    assert_eq!(g.block_bytes, g.mla_region_bytes + 128 * 21 * 132);
    // first token, layer 0 -> the start of block 3
    assert_eq!(g.mla_offset(3, 0, 0).unwrap(), 3 * g.block_bytes);
    // layer-major within a token: layer 77 of token 0 sits one token before token 1
    assert_eq!(g.mla_offset(0, 77, 0).unwrap(), 77 * 656);
    assert_eq!(g.mla_offset(0, 0, 1).unwrap(), 78 * 656);
    // indexer rows start after the whole MLA region
    assert_eq!(g.indexer_offset(0, 0, 0).unwrap(), g.mla_region_bytes);
    assert_eq!(g.indexer_offset(0, 1, 0).unwrap(), g.mla_region_bytes + 132);
    assert_eq!(g.indexer_offset(0, 0, 1).unwrap(), g.mla_region_bytes + 21 * 132);
    // the last byte of the last layer of the last token stays inside the block
    let last = g.mla_offset(1, 77, 127).unwrap() + 656;
    assert_eq!(last, 2 * g.block_bytes - (128 * 21 * 132));
    // out-of-block positions and layers are refused
    assert!(g.mla_offset(0, 0, 128).is_err());
    assert!(g.mla_offset(0, 78, 0).is_err());
    assert!(g.mla_offset(8, 0, 0).is_err());
    assert!(g.indexer_offset(0, 21, 0).is_err());
}

#[test]
fn the_packed_row_segments_are_explicit() {
    let g = geom(4, 4);
    // pass | scale | rot, each derived from the declared widths (never hardcoded)
    assert_eq!(g.mla_segment_offsets(), (0, 512, 528));
    assert_eq!(
        g.per_token_mla,
        g.pass_bytes + g.scale_bytes + g.rot_bytes,
        "the row is exactly its three segments"
    );
    // the scale slot of a token starts 512 B into that token's row
    let row = g.mla_offset(2, 5, 7).unwrap();
    assert_eq!(g.mla_scale_offset(2, 5, 7).unwrap(), row + 512);
    // ... and the scale segment ends where the rope segment starts
    assert_eq!(g.mla_scale_offset(2, 5, 7).unwrap() + 16, row + 528);
    // the scale offset inherits every range check of the row offset
    assert!(g.mla_scale_offset(0, 78, 0).is_err());
    assert!(g.mla_scale_offset(0, 0, 128).is_err());
    // BF16 keeps the same three-segment shape with an empty scale segment
    let bf16 = KvGeometry {
        block_bytes: 128 * 78 * 1152 + 128 * 21 * 260,
        mla_region_bytes: 128 * 78 * 1152,
        per_token_mla: 1152,
        pass_bytes: 1024,
        scale_bytes: 0,
        rot_bytes: 128,
        row_bytes: 260,
        ..g
    };
    bf16.validate().expect("bf16 geometry");
    assert_eq!(bf16.mla_segment_offsets(), (0, 1024, 1024));
}

#[test]
fn a_block_table_is_resolved_with_bounds_checks() {
    let g = geom(4, 2);
    // request 0 -> blocks 3, 1 ; request 1 -> blocks 0, 2
    let table = vec![3u32, 1, 0, 2];
    assert_eq!(g.physical_block(&table, 0, 0).unwrap(), 3);
    assert_eq!(g.physical_block(&table, 0, 127).unwrap(), 3);
    assert_eq!(g.physical_block(&table, 0, 128).unwrap(), 1, "second logical block");
    assert_eq!(g.physical_block(&table, 1, 200).unwrap(), 2);
    let addr = g.resolve(&table, 0, 129).unwrap();
    assert_eq!(addr.physical, 1);
    assert_eq!(addr.mla_base, g.mla_offset(1, 0, 1).unwrap());
    assert_eq!(addr.indexer_base, g.indexer_offset(1, 0, 1).unwrap());
    // a table entry that is not a live block, or a short table, must be refused
    assert!(g.physical_block(&[9u32, 0, 0, 0], 0, 0).is_err());
    // a short table is only wrong when it lacks the logical block the position needs
    assert!(g.physical_block(&[0u32], 0, 0).is_ok(), "logical 0 is present");
    assert!(g.physical_block(&[0u32], 0, 128).is_err(), "logical 1 is missing");
    assert!(g.physical_block(&table, 2, 0).is_err(), "request beyond table_stride");
}

#[test]
fn inconsistent_geometries_are_refused() {
    let mut g = geom(4, 4);
    g.mla_region_bytes -= 656;
    assert!(g.validate().is_err(), "mla_region_bytes must match its formula");
    let mut g = geom(4, 4);
    g.block_bytes -= 132;
    assert!(g.validate().is_err(), "block_bytes must cover both regions");
    let mut g = geom(4, 4);
    g.per_token_mla = 577;
    assert!(g.validate().is_err(), "per_token_mla must be pass + scale + rot");
    let mut g = geom(4, 4);
    g.row_bytes = 0;
    assert!(g.validate().is_err());
    let mut g = geom(4, 4);
    g.blocks = 0;
    assert!(g.validate().is_err());
}

#[test]
fn the_legacy_576_byte_row_is_refused() {
    // The defect the packed row fixes: 512 B of NoPE with no scale slot and a quantized 64 B rope.
    // A caller that widens nothing back to 576 B must fail loudly, not go green.
    let mut g = geom(4, 4);
    g.per_token_mla = 576;
    g.scale_bytes = 0;
    g.rot_bytes = 64;
    g.mla_region_bytes = 128 * 78 * 576;
    g.block_bytes = g.mla_region_bytes + 128 * 21 * 132;
    let err = g.validate().expect_err("the legacy FP8 row must be refused");
    assert!(
        err.to_string().contains("scale"),
        "the refusal must name the missing scale slot: {err}"
    );
    // a bare 512 B NoPE with no scale slot is refused even if the widths are consistent
    let mut g = geom(4, 4);
    g.scale_bytes = 0;
    g.per_token_mla = 512 + 128;
    g.mla_region_bytes = 128 * 78 * (512 + 128);
    g.block_bytes = g.mla_region_bytes + 128 * 21 * 132;
    assert!(g.validate().is_err(), "512 + no scale is not a legal FP8 row");
}
