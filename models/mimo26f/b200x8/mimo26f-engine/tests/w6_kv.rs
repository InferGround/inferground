//! The KV host twin's layout, capacity, paging and byte round trips.
//!
//! These are the host-side halves of G-W6-1 (contract surface) and G-W6-3 (write/read
//! EXACT); the device halves arrive with the device entry points and are judged in the
//! lane. The numbers checked here are the per-token KV budgets:
//! FP8 53940 B/token (the 656 B packed row), BF16 95316 B/token.

use mimo26f_engine::kv::{KvConfig, KvDtype, KvHost};

fn full_layers() -> Vec<u16> {
    vec![0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74]
}

fn cfg(dtype: KvDtype) -> KvConfig {
    KvConfig {
        layers: 78,
        full_layers: full_layers(),
        block_tokens: 128,
        max_tokens: 1024,
        dtype,
    }
}

fn pattern(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
}

#[test]
fn per_token_bytes_match_the_plan() {
    let fp8 = cfg(KvDtype::Fp8E4M3).per_token_bytes();
    assert_eq!(fp8.mla, 78 * 656);
    assert_eq!(fp8.indexer, 21 * 132);
    assert_eq!(fp8.total, 53_940, "FP8 per-token budget drifted");
    assert!((fp8.total as f64 / 1024.0 - 52.68).abs() < 1e-2, "FP8 52.7 KiB");

    let bf16 = cfg(KvDtype::Bf16).per_token_bytes();
    assert_eq!(bf16.mla, 78 * 1152);
    assert_eq!(bf16.indexer, 21 * 260);
    assert_eq!(bf16.total, 95_316, "BF16 per-token budget drifted");
    // BF16 is 93.0 KiB per token
    assert!((bf16.total as f64 / 1024.0 - 93.0).abs() < 0.2);
}

#[test]
fn the_mla_row_is_the_upstream_packed_row() {
    // The packed row: 512 e4m3 NoPE + 16 B (4 x f32) block scales + 128 B (64 x bf16) rope.
    let fp8 = KvDtype::Fp8E4M3;
    assert_eq!(fp8.mla_bytes(), 656);
    assert_eq!((fp8.k_pass_bytes(), fp8.mla_scale_bytes(), fp8.k_rot_bytes()), (512, 16, 128));
    // the row is exactly its three segments, in every dtype
    for d in [KvDtype::Fp8E4M3, KvDtype::Bf16] {
        assert_eq!(
            d.mla_bytes(),
            d.k_pass_bytes() + d.mla_scale_bytes() + d.k_rot_bytes(),
            "{d:?} row does not decompose into pass + scale + rot"
        );
    }
    // the rope slice stays bf16 in both dtypes: 64 elements, 2 bytes each
    assert_eq!(KvDtype::Fp8E4M3.k_rot_bytes(), KvDtype::Bf16.k_rot_bytes());
    let bf16 = KvDtype::Bf16;
    assert_eq!(
        (bf16.mla_bytes(), bf16.k_pass_bytes(), bf16.mla_scale_bytes(), bf16.k_rot_bytes()),
        (1152, 1024, 0, 128),
        "the BF16 layout must not be touched by the FP8 fix"
    );
}

#[test]
fn capacity_and_geometry_are_consistent() {
    let c = cfg(KvDtype::Fp8E4M3);
    assert_eq!(c.blocks_per_request(), 8, "1024 tokens / 128-token blocks");
    let cap = c.capacity(8).expect("capacity");
    assert_eq!(cap.tokens, 1024);
    assert_eq!(cap.bytes, 8 * c.block_bytes());
    // one block holds 128 tokens of every layer plus the full layers' indexer rows
    let expect = 128 * 78 * 656 + 128 * 21 * 132;
    assert_eq!(c.block_bytes(), expect as u64);
    // 1M of context in one FP8 sequence: 53940 B/token
    assert_eq!(c.capacity(8192).unwrap().bytes, 56_560_189_440);
    // too few blocks must be refused, not silently truncated
    assert!(c.capacity(7).is_err());
}

#[test]
fn writes_and_reads_are_exact_byte_for_byte() {
    let c = cfg(KvDtype::Fp8E4M3);
    let mut kv = KvHost::with_blocks(c.clone(), 16).expect("alloc");
    // a deliberately non-contiguous block table: logical 0 -> physical 5, 1 -> 9, 2 -> 2
    let req = kv.attach_request(vec![5, 9, 2]).expect("attach");

    let pass = pattern(c.dtype.k_pass_bytes() as usize, 1);
    let scale = pattern(c.dtype.mla_scale_bytes() as usize, 3);
    let rot = pattern(c.dtype.k_rot_bytes() as usize, 2);
    for layer in [0u32, 3, 77] {
        for pos in [0u32, 1, 127, 128, 129, 255, 256] {
            kv.write_mla(req, layer, pos, &pass, &scale, &rot).expect("write mla");
            let (mut gp, mut gs, mut gr) = (
                vec![0u8; c.dtype.k_pass_bytes() as usize],
                vec![0u8; c.dtype.mla_scale_bytes() as usize],
                vec![0u8; c.dtype.k_rot_bytes() as usize],
            );
            kv.read_mla(req, layer, pos, &mut gp, &mut gs, &mut gr).expect("read mla");
            assert_eq!(gp, pass, "k_pass layer {layer} pos {pos}");
            assert_eq!(gs, scale, "k_scale layer {layer} pos {pos}");
            assert_eq!(gr, rot, "k_rot layer {layer} pos {pos}");
        }
    }
    // indexer rows are per full layer and must not collide across layers or positions
    for layer in [0u16, 2, 6, 74] {
        for pos in [0u32, 127, 128, 300] {
            let row = pattern(c.dtype.indexer_row_bytes() as usize, layer as u8);
            kv.write_indexer_k(req, layer, pos, &row).expect("write indexer");
            let mut got = vec![0u8; c.dtype.indexer_row_bytes() as usize];
            kv.read_indexer_k(req, layer, pos, &mut got).expect("read indexer");
            assert_eq!(got, row, "indexer layer {layer} pos {pos}");
        }
    }
    // a non-full layer has no indexer cache at all
    assert!(kv.write_indexer_k(req, 3, 0, &pattern(132, 0)).is_err());
    // out-of-range positions are refused
    assert!(kv.write_mla(req, 0, 1024, &pass, &scale, &rot).is_err());
    // and the wrong buffer size is refused -- including a missing scale segment, which the
    // legacy 576 B layout could not even express
    assert!(kv.write_mla(req, 0, 0, &pass[..10], &scale, &rot).is_err());
    assert!(kv.write_mla(req, 0, 0, &pass, &scale[..4], &rot).is_err());
    assert!(kv.write_mla(req, 0, 0, &pass, &[], &rot).is_err());
    let (mut gp, mut gr) = (
        vec![0u8; c.dtype.k_pass_bytes() as usize],
        vec![0u8; c.dtype.k_rot_bytes() as usize],
    );
    assert!(kv.read_mla(req, 0, 0, &mut gp, &mut [], &mut gr).is_err());
}

#[test]
fn distinct_layers_and_positions_do_not_alias() {
    let c = cfg(KvDtype::Fp8E4M3);
    let mut kv = KvHost::with_blocks(c.clone(), 4).expect("alloc");
    let req = kv.attach_request(vec![0, 1, 2]).expect("attach");
    let pass = pattern(c.dtype.k_pass_bytes() as usize, 7);
    let scale = pattern(c.dtype.mla_scale_bytes() as usize, 3);
    let rot = pattern(c.dtype.k_rot_bytes() as usize, 8);
    kv.write_mla(req, 10, 200, &pass, &scale, &rot).expect("write");
    // every other (layer, pos) in the same block must still be zero
    for layer in [0u32, 9, 11, 77] {
        for pos in [199u32, 201, 128] {
            let (mut gp, mut gs, mut gr) = (
                vec![0u8; c.dtype.k_pass_bytes() as usize],
                vec![0u8; c.dtype.mla_scale_bytes() as usize],
                vec![0u8; c.dtype.k_rot_bytes() as usize],
            );
            kv.read_mla(req, layer, pos, &mut gp, &mut gs, &mut gr).expect("read");
            assert!(
                gp.iter().all(|&b| b == 0)
                    && gs.iter().all(|&b| b == 0)
                    && gr.iter().all(|&b| b == 0),
                "layer {layer} pos {pos} aliases the written token"
            );
        }
    }
}

#[test]
fn spill_and_fill_restore_every_byte() {
    let c = cfg(KvDtype::Fp8E4M3);
    let mut kv = KvHost::with_blocks(c.clone(), 8).expect("alloc");
    let req = kv.attach_request(vec![3, 1, 7]).expect("attach");
    let pass = pattern(c.dtype.k_pass_bytes() as usize, 9);
    let scale = pattern(c.dtype.mla_scale_bytes() as usize, 3);
    let rot = pattern(c.dtype.k_rot_bytes() as usize, 10);
    let row = pattern(c.dtype.indexer_row_bytes() as usize, 11);
    for pos in 0..256u32 {
        kv.write_mla(req, 6, pos, &pass, &scale, &rot).expect("write");
        kv.write_indexer_k(req, 6, pos, &row).expect("write idx");
    }
    let before: Vec<Vec<u8>> = (0..3)
        .map(|i| kv.block_bytes([3u32, 1, 7][i as usize]).unwrap().to_vec())
        .collect();
    let spilled = kv.spill_blocks(req, &[0, 1, 2]).expect("spill");
    assert_eq!(spilled, before);
    // wipe and restore
    let zeros = vec![0u8; c.block_bytes() as usize];
    kv.fill_blocks(req, &[0, 1, 2], &[zeros.clone(), zeros.clone(), zeros.clone()]).expect("wipe");
    for i in 0..3 {
        assert!(kv.block_bytes([3u32, 1, 7][i as usize]).unwrap().iter().all(|&b| b == 0));
    }
    kv.fill_blocks(req, &[0, 1, 2], &spilled).expect("fill");
    for i in 0..3 {
        assert_eq!(kv.block_bytes([3u32, 1, 7][i]).unwrap(), spilled[i].as_slice());
    }
    // a duplicate physical block in a table is refused (a request must own its blocks)
    let mut bad = cfg(KvDtype::Fp8E4M3);
    bad.max_tokens = 128;
    let mut kv2 = KvHost::with_blocks(bad, 2).expect("alloc");
    assert!(kv2.attach_request(vec![0, 0]).is_err());
    assert!(kv2.attach_request(vec![0, 5]).is_err());
}

#[test]
fn geometry_rejections_are_loud() {
    let mut c = cfg(KvDtype::Bf16);
    c.layers = 0;
    assert!(c.validate().is_err());
    let mut c = cfg(KvDtype::Bf16);
    c.full_layers.push(0); // duplicate of an existing full layer
    assert!(c.validate().is_err());
    let mut c = cfg(KvDtype::Bf16);
    c.full_layers = vec![99];
    assert!(c.validate().is_err());
    let mut c = cfg(KvDtype::Bf16);
    c.block_tokens = 100; // not a multiple of 128
    assert!(c.validate().is_err());
    let mut c = cfg(KvDtype::Bf16);
    c.max_tokens = 64; // smaller than one block
    assert!(c.validate().is_err());
    let c = cfg(KvDtype::Bf16);
    let mut kv = KvHost::new(c).expect("empty pool");
    assert!(kv.attach_request(vec![]).is_err());
    assert!(kv.attach_request(vec![0]).is_err(), "no physical block exists");
}
