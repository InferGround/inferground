//! Batched-prefill tests: the 1M index/mask path and the capacity accounting.
//!
//! These are **arithmetic and vector** gates only: no arena is built and `forward_token_host`
//! is never run to `T = 1M`. The reason is the honest
//! boundary of this work package: a 1M MLA `expand_kv` would materialize `t * heads *
//! qk_head * 4 B` on the host (tens of GiB) and the indexer K decode scratch is `[t, 128]
//! f32` = 512 MB on its own. The tiered KV / host spill (U-W6-1) that makes a real 1M run
//! possible is a Phase 5/6 deliverable; this file proves the mask, the top-k set, the block-table
//! arithmetic and the byte capacity, and says so.
//!
//! It is also a **sandbox** gate: the device legs (G-E3-10/11/12) are node-only and are not
//! claimed here.

mod common;

use common::{loaded, Variant};
use mimo26f_engine::forward;
use mimo26f_engine::kv::{KvConfig, KvDtype, KvHost};
use mimo26f_kernels::indexer::{causal_mask, topk_indices_host, topk_set_verdict, INDEX_TOPK};
use mimo26f_kernels::kv_dev::{KvGeometry, KvTables};

/// The checkpoint's 21 `full` layers (`indexer_types`).
const FULL: [u16; 21] = [
    0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74,
];

const ONE_M: u32 = 1_048_576;
const BLOCK_TOKENS: u32 = 128;

fn fp8_config(max_tokens: u32) -> KvConfig {
    KvConfig {
        layers: 78,
        full_layers: FULL.to_vec(),
        block_tokens: BLOCK_TOKENS,
        max_tokens,
        dtype: KvDtype::Fp8E4M3,
    }
}

fn geom(blocks: u32, stride: u32) -> KvGeometry {
    let cfg = fp8_config(ONE_M);
    KvGeometry {
        blocks,
        table_stride: stride,
        block_bytes: cfg.block_bytes(),
        mla_region_bytes: cfg.mla_region_bytes(),
        per_token_mla: cfg.dtype.mla_bytes(),
        pass_bytes: cfg.dtype.k_pass_bytes(),
        scale_bytes: cfg.dtype.mla_scale_bytes(),
        rot_bytes: cfg.dtype.k_rot_bytes(),
        row_bytes: cfg.dtype.indexer_row_bytes(),
        layers: cfg.layers,
        block_tokens: cfg.block_tokens,
        full_layers: cfg.full_layers.len() as u32,
    }
}

// ---------------------------------------------------------------------------
// G-E3-7 / N-E3-8: capacity accounting
// ---------------------------------------------------------------------------

#[test]
fn fp8_capacity_matches_the_phase0_contract() {
    let cfg = fp8_config(ONE_M);
    let per_token = cfg.per_token_bytes();
    assert_eq!(per_token.mla, 78 * 656, "78 layers x 656 B MLA");
    assert_eq!(per_token.indexer, 21 * 132, "21 full layers x 132 B indexer");
    assert_eq!(
        per_token.total, 53_940,
        "FP8 per-token bytes must be 78 x 656 + 21 x 132 = 53 940"
    );

    // BF16 is the other layout the engine runs; the number is pinned too so a single-layout
    // change cannot silently move it.
    let bf16 = KvConfig {
        dtype: KvDtype::Bf16,
        ..fp8_config(ONE_M)
    };
    assert_eq!(bf16.per_token_bytes().total, 95_316, "BF16 = 78 x 1152 + 21 x 260");

    assert_eq!(cfg.blocks_per_request(), 8192, "1M / 128 tokens per block");
    let cap = cfg.capacity(cfg.blocks_per_request()).expect("1M must fit");
    let one_m_bytes = per_token.total * ONE_M as u64;
    assert_eq!(
        one_m_bytes, 56_560_189_440,
        "53 940 x 1 048 576 must be 56 560 189 440 B"
    );
    assert_eq!(cap.bytes, one_m_bytes, "the block capacity must equal the token product");
    let gib = cap.bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    assert!(
        (52.6..52.7).contains(&gib),
        "1M one sequence is {gib} GiB, the contract says 52.68"
    );
    // ... and that is above one card's ~44 GiB KV budget, which is exactly why U-W6-1
    // tiered KV is necessary rather than optional.
    assert!(
        cap.bytes > 44 * 1024 * 1024 * 1024,
        "52.68 GiB must exceed the ~44 GiB per-card budget"
    );

    // N-E3-8(b): `blocks_per_request` must ceil. With max_tokens = 1048575, 8191 blocks are
    // one short and the refusal must say so; a floor implementation accepts it silently.
    let short = fp8_config(ONE_M - 1);
    assert_eq!(short.blocks_per_request(), 8192, "div_ceil, not floor");
    let err = short
        .capacity(8191)
        .expect_err("8191 blocks cannot cover 1048575 tokens");
    let text = format!("{err}");
    assert!(
        text.contains("8191 blocks cannot cover max_tokens=1048575 (needs 8192)"),
        "the short-capacity refusal must name both numbers: {text}"
    );
    eprintln!(
        "mimo26f-e3-1m-cap OK detail=per_token={} one_m_bytes={one_m_bytes} gib={gib:.2} blocks=8192",
        per_token.total
    );
}

// ---------------------------------------------------------------------------
// G-E3-7 / N-E3-7: KvTables / KvGeometry long-offset addressing
// ---------------------------------------------------------------------------

#[test]
fn kv_tables_address_the_last_block_at_one_million() {
    let table: Vec<u32> = (0..8192).collect();
    let mut tables = KvTables::new(8192, 8192, BLOCK_TOKENS).expect("tables");
    let req = tables.attach(&table).expect("attach");
    // 1048448 = 128 x 8191 is a block boundary; 1048447 and 1048575 are in blocks 8190/8191.
    assert_eq!(
        tables.physical(req, 1_048_448).expect("boundary"),
        8191,
        "physical(0, 1048448) must be block 8191, not 8190"
    );
    assert_eq!(tables.physical(req, 1_048_447).expect("last of block 8190"), 8190);
    assert_eq!(tables.physical(req, 1_048_575).expect("last token"), 8191);

    // The geometry resolves the same way and its within-block offset is 0 at the boundary.
    let g = geom(8192, 8192);
    g.validate().expect("1M geometry");
    let a = g.resolve(&table, req, 1_048_448).expect("resolve boundary");
    assert_eq!(a.physical, 8191);
    assert_eq!(1_048_448 % BLOCK_TOKENS, 0, "the boundary is within-offset 0");
    assert_eq!(a.mla_base, 8191 * g.block_bytes, "block 8191's MLA base");
    assert_eq!(
        a.indexer_base - a.mla_base,
        g.mla_region_bytes,
        "the indexer region follows the MLA region"
    );
    let b = g.resolve(&table, req, 1_048_447).expect("resolve block 8190 tail");
    assert_eq!(b.physical, 8190);
    assert_eq!(1_048_447 % BLOCK_TOKENS, BLOCK_TOKENS - 1);
    eprintln!(
        "mimo26f-e3-1m-addr OK detail=boundary=8191 tail=8190 within_at_boundary=0 block_bytes={}",
        g.block_bytes
    );
}

// ---------------------------------------------------------------------------
// G-E3-7 / N-E3-8(c): the 1M mask and top-k, and the u32 index space
// ---------------------------------------------------------------------------

#[test]
fn one_million_mask_and_topk_are_exact() {
    // D7 EXACT at T = 1M: the boundary between the last visible and the first future key,
    // plus a fully-visible row.
    let mask = causal_mask(2, ONE_M, ONE_M - 2);
    assert_eq!(mask.len(), 2 * ONE_M as usize);
    assert_eq!(mask[(ONE_M - 2) as usize], 1, "row 0 sees its own key");
    assert_eq!(mask[(ONE_M - 1) as usize], 0, "row 0's future key must be 0");
    assert_eq!(mask[ONE_M as usize], 1, "row 1 starts by seeing key 0");
    assert_eq!(
        mask[ONE_M as usize + (ONE_M - 1) as usize],
        1,
        "row 1 sees the last key"
    );

    // D6 EXACT at T = 1M: with score = key index the selected set is the top `index_topk`
    // keys, known by arithmetic without re-running the selector.
    let t = ONE_M;
    let scores: Vec<f32> = (0..t).map(|k| k as f32).collect();
    let full = causal_mask(1, t, t - 1);
    let k_sel = INDEX_TOPK.min(t);
    let got = topk_indices_host(&scores, &full, 1, t, k_sel).expect("1M top-k");
    assert_eq!(got.len(), k_sel as usize, "fixed width min(index_topk, T)");
    let want: Vec<u32> = (t - k_sel..t).collect();
    assert_eq!(got, want, "the 1M selection must be the top index_topk keys");

    // D6b: the boundary verdict records no violation inside eps = 5e-4.
    let verdict = topk_set_verdict(&scores, &got, k_sel, 5e-4).expect("verdict");
    assert!(verdict.pinned_ok, "no candidate below the boundary");
    assert!(verdict.violations.is_empty(), "no violation at 1M");
    eprintln!(
        "mimo26f-e3-1m-index OK detail=T={t} k={k_sel} first={} last={} ambiguous={}",
        got[0],
        got[got.len() - 1],
        verdict.ambiguous.len()
    );
}

#[test]
fn the_mask_index_space_is_a_checked_product() {
    // N-E3-8(c): S x T is checked, not wrapped. 4096 x 1048576 = 2^32.
    assert_eq!(
        forward::check_prefill_mask_space(4095, ONE_M).expect("fits"),
        4_293_918_720,
        "4095 x 1M still fits the u32 mask index space"
    );
    let err = forward::check_prefill_mask_space(4096, ONE_M).expect_err("2^32 must be refused");
    let text = format!("{err}");
    assert!(
        text.contains("S*T = 4294967296 exceeds the u32 mask index space (S=4096, T=1048576)"),
        "the overflow refusal must name the product and both factors: {text}"
    );

    // The engine entrance must apply the same check before any numeric work. A 1M arena is
    // built without materialising a 1M-token cache (one 128-token block), so the check is
    // reachable on the host.
    let (_dir, mut model) = loaded("e3-mask-space", Variant::Ok);
    let cfg = KvConfig {
        layers: 2,
        full_layers: vec![0],
        block_tokens: BLOCK_TOKENS,
        max_tokens: ONE_M,
        dtype: KvDtype::Bf16,
    };
    let kv = KvHost::with_blocks(cfg, 1).expect("one-block 1M arena");
    model.init_decode(kv).expect("decode state");

    let token: u32 = 1;
    let seqs: Vec<forward::PrefillSeq<'_>> = (0..4096u32)
        .map(|i| forward::PrefillSeq {
            request: i + 10,
            tokens: std::slice::from_ref(&token),
            pos: ONE_M - 1,
        })
        .collect();
    let err = model.forward_prefill(&seqs).expect_err("S*T overflow");
    let text = format!("{err}");
    assert!(
        text.contains("S*T = 4294967296") && text.contains("(S=4096, T=1048576)"),
        "the batch entrance must refuse the u32 overflow by name: {text}"
    );
    assert_eq!(
        model.lifecycle_state(),
        mimo26f_engine::LifecycleState::DecodeReady,
        "the refusal must not move the lifecycle state"
    );
    eprintln!("mimo26f-e3-1m-space OK detail=S=4096 T=1048576 product=4294967296 refused=1");
}
