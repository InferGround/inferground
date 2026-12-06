//! Prefill tests: the ragged prefill batch, the per-sequence index/KV addressing, the causal
//! mask and top-k EXACT contracts, the per-sequence 21/57 carry, and the per-(position,
//! head) RoPE scope for **both** legs.
//!
//! # What runs where
//!
//! Everything here runs on the same synthetic but official-shaped checkpoint the host decode tests
//! build (`tests/common`), shrunk to two trunk layers (one dense + full, one sparse +
//! shared), eight experts, `index_topk = 4` and a 16-token vocabulary. That is enough for
//! `S > 1` and `T > index_topk` on every sequence without a real checkpoint.
//!
//! The strongest gate here is structural **and** numeric: a ragged batch must produce, for
//! every sequence, bit-comparable logits to the same sequence run token by token through the
//! host decode step. That one comparison exercises the packed row map, the per-sequence
//! `(req, pos)` KV writes, the per-sequence key axis, the mask, the top-k and both RoPE
//! legs at once.
//!
//! Node-only legs (real-weight prefill drift, device batch numerics, 1M on hardware) are
//! **not** claimed here.

mod common;

use common::{loaded, Variant, H, IDX_DIM, IDX_HEADS, Q_LORA, QK_NOPE, QK_ROPE};
use hy4_engine::forward::{self, ForwardShape, PrefillSeq};
use hy4_engine::graph::{LayerStep, TopkChain};
use hy4_engine::kv::{KvDtype, KvHost};
use hy4_engine::LayerBytes;
use hy4_engine::Model;
use hy4_kernels::indexer::{
    causal_mask, indexer_prepare_host, indexer_scores_only_host, topk_indices_host,
};
use hy4_kernels::indexer_k::decode_row_bf16;
use hy4_kernels::norm::rms_norm_host;
use hy4_kernels::rope::{apply_rope_interleaved_host, RopeLayout, RopeTable, ROPE_DIM};
use hy4_kernels::sparse::SparsePlan;

/// One deterministic value of order 1e-2 (same generator as the host decode tests).
fn small(i: usize, seed: u32) -> f32 {
    let h = (i as u32)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(seed.wrapping_mul(40_503));
    ((h >> 9) % 31) as f32 * 0.006 - 0.09
}

/// Two requests, two blocks each, so a real `B = 2` batch has both attached.
fn boot_two(model: &mut Model, max_tokens: u32) -> (u32, u32) {
    let cfg = model
        .kv_config(KvDtype::Bf16, max_tokens, forward::E2_BLOCK_TOKENS)
        .expect("kv config");
    let kv = KvHost::with_blocks(cfg, 4).expect("arena");
    model.init_decode(kv).expect("decode state");
    let a = model.attach_request(vec![0, 1]).expect("attach a");
    let b = model.attach_request(vec![2, 3]).expect("attach b");
    (a, b)
}

/// The per-row `(h1, q_resid)` for layer 0, computed with the engine's own public helpers
/// (the indexer tests need exactly what `forward_layer_batch_host` feeds the indexer).
fn layer0_rows(
    model: &Model,
    bytes: &LayerBytes,
    tokens: &[u32],
    shape: &ForwardShape,
) -> (Vec<f32>, Vec<f32>) {
    let l = tokens.len() as u32;
    let mut h = vec![0.0f32; l as usize * H as usize];
    for (i, &token) in tokens.iter().enumerate() {
        let e = forward::embedding_row(model, token, shape).expect("embedding");
        h[i * H as usize..(i + 1) * H as usize].copy_from_slice(&e);
    }
    let norm_w =
        forward::bf16_tensor(model, bytes, "model.layers.0.input_layernorm.weight").expect("norm");
    let mut h1 = vec![0.0f32; l as usize * H as usize];
    rms_norm_host(&h, &norm_w, l, H, shape.eps, &mut h1).expect("input norm");
    let qa = forward::fp8_linear_rows(
        model,
        bytes,
        "model.layers.0.self_attn.q_a_proj.weight",
        &h1,
        l,
        Q_LORA,
        H,
    )
    .expect("q_a");
    let norm_qa = forward::bf16_tensor(model, bytes, "model.layers.0.self_attn.q_a_layernorm.weight")
        .expect("q_a norm");
    let mut q_resid = vec![0.0f32; l as usize * Q_LORA as usize];
    rms_norm_host(
        &qa,
        &norm_qa,
        l,
        Q_LORA,
        forward::QKV_A_LAYERNORM_EPS,
        &mut q_resid,
    )
    .expect("q_a layernorm");
    (h1, q_resid)
}

/// The test's **independent** per-(position, head) expansion: row `r` belongs to position
/// `r / heads`. This is deliberately written out here so it cannot drift with the engine's
/// `forward::rope_table_per_head`.
fn expand_per_head(cos: &[f32], sin: &[f32], positions: usize, heads: usize) -> (Vec<f32>, Vec<f32>) {
    let rope = ROPE_DIM as usize;
    let mut ec = Vec::with_capacity(positions * heads * rope);
    let mut es = Vec::with_capacity(positions * heads * rope);
    for r in 0..positions * heads {
        let p = r / heads;
        ec.extend_from_slice(&cos[p * rope..(p + 1) * rope]);
        es.extend_from_slice(&sin[p * rope..(p + 1) * rope]);
    }
    (ec, es)
}

/// The old, wrong scope (`N-E3-6`): every query row of the batch is rotated with the
/// **first row's** position table.
fn single_position_table(cos: &[f32], sin: &[f32], positions: usize, heads: usize) -> (Vec<f32>, Vec<f32>) {
    let rope = ROPE_DIM as usize;
    let mut c = Vec::with_capacity(positions * rope);
    let mut s = Vec::with_capacity(positions * rope);
    for _ in 0..positions {
        c.extend_from_slice(&cos[..rope]);
        s.extend_from_slice(&sin[..rope]);
    }
    expand_per_head(&c, &s, positions, heads)
}

fn assert_logits_close(got: &[f32], want: &[f32], what: &str) -> f32 {
    assert_eq!(got.len(), want.len(), "{what}: logits length");
    let amax = want.iter().fold(1e-9f32, |m, v| m.max(v.abs()));
    let mut worst = 0.0f32;
    let mut worst_rel = 0.0f32;
    for (a, b) in got.iter().zip(want) {
        let d = (a - b).abs();
        worst = worst.max(d);
        worst_rel = worst_rel.max(d / amax);
    }
    let top1 = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, x)| {
                if *x > bv {
                    (i, *x)
                } else {
                    (bi, bv)
                }
            })
            .0
    };
    assert_eq!(
        top1(got),
        top1(want),
        "{what}: top-1 must agree (got {top1:?})",
        top1 = top1(got)
    );
    assert!(
        worst_rel <= 1e-6,
        "{what}: the batch must match the token-by-token decode; max_abs={worst} rel={worst_rel}"
    );
    worst
}

// ---------------------------------------------------------------------------
// G-E3-1 / G-E3-2 / N-E3-4: a ragged batch is the same computation as token-by-token
// decode, with per-(seq, row) KV addresses
// ---------------------------------------------------------------------------

#[test]
fn ragged_batch_matches_token_by_token_decode() {
    let (_dir, mut model) = loaded("e3-batch", Variant::Ok);
    let (_dir2, mut reference) = loaded("e3-batch-ref", Variant::Ok);
    let (a, b) = boot_two(&mut model, 256);
    let (ra, rb) = boot_two(&mut reference, 256);
    assert_eq!((a, b), (ra, rb), "request ids must be deterministic");

    // A ragged prefix per sequence, written through the decode step on both engines.
    let seq0_prefix: [(u32, u32); 3] = [(1, 0), (2, 1), (3, 2)];
    let seq1_prefix: [(u32, u32); 2] = [(4, 0), (5, 1)];
    for (t, p) in seq0_prefix {
        model.forward_decode(a, t, p).expect("prefix a");
        reference.forward_decode(ra, t, p).expect("prefix a ref");
    }
    for (t, p) in seq1_prefix {
        model.forward_decode(b, t, p).expect("prefix b");
        reference.forward_decode(rb, t, p).expect("prefix b ref");
    }

    // The batch: seq0 adds 3 tokens at pos 3 (T0 = 6), seq1 adds 2 at pos 2 (T1 = 4).
    // T0 != T1 and both exceed index_topk = 4, so the ragged key axis and the top-k
    // padding are both exercised.
    let seq0: [u32; 3] = [6, 7, 8];
    let seq1: [u32; 2] = [9, 10];
    let out = model
        .forward_prefill(&[
            PrefillSeq {
                request: a,
                tokens: &seq0,
                pos: 3,
            },
            PrefillSeq {
                request: b,
                tokens: &seq1,
                pos: 2,
            },
        ])
        .expect("the ragged batch must run");
    assert_eq!(out.len(), 2, "one logits vector per sequence");

    // The reference: the very same tokens, one decode step at a time.
    let mut last_a = Vec::new();
    for (i, &t) in seq0.iter().enumerate() {
        last_a = reference
            .forward_decode(ra, t, 3 + i as u32)
            .expect("ref a");
    }
    let mut last_b = Vec::new();
    for (i, &t) in seq1.iter().enumerate() {
        last_b = reference
            .forward_decode(rb, t, 2 + i as u32)
            .expect("ref b");
    }
    let worst_a = assert_logits_close(&out[0], &last_a, "sequence 0");
    let worst_b = assert_logits_close(&out[1], &last_b, "sequence 1");

    // G-E3-2 / N-E3-4: every chunk row reached its own `(req, position)` in both caches.
    let dtype = KvDtype::Bf16;
    let mut kp = vec![0u8; dtype.k_pass_bytes() as usize];
    let mut ks = vec![0u8; dtype.mla_scale_bytes() as usize];
    let mut kr = vec![0u8; dtype.k_rot_bytes() as usize];
    let mut irow = vec![0u8; dtype.indexer_row_bytes() as usize];
    for (req, pos0, len) in [(a, 3u32, 3u32), (b, 2, 2)] {
        for i in 0..len {
            let pos = pos0 + i;
            model
                .decode_state()
                .unwrap()
                .kv()
                .read_mla(req, 0, pos, &mut kp, &mut ks, &mut kr)
                .unwrap_or_else(|e| panic!("requ {req} mla at {pos}: {e}"));
            assert!(
                kp.iter().any(|x| *x != 0) && kr.iter().any(|x| *x != 0),
                "request {req} position {pos} must carry its own MLA row"
            );
            model
                .decode_state()
                .unwrap()
                .kv()
                .read_indexer_k(req, 0, pos, &mut irow)
                .unwrap_or_else(|e| panic!("request {req} indexer at {pos}: {e}"));
            assert!(
                irow.iter().any(|x| *x != 0),
                "request {req} position {pos} must carry its own indexer K row"
            );
        }
    }

    eprintln!(
        "hy4-e3-batch OK detail=B=2 S=5 lens=[3,2] T=[6,4] max_abs=[{worst_a:.3e},{worst_b:.3e}]"
    );
}

// ---------------------------------------------------------------------------
// G-E3-3 / N-E3-1: the causal mask is bit-exact, and a one-position leak would be seen by
// the top-k selector
// ---------------------------------------------------------------------------

#[test]
fn causal_mask_is_bit_exact_and_a_leak_would_select_a_future_key() {
    for &(l, t, pos0) in &[
        (1u32, 1u32, 0u32),
        (1, 8, 7),
        (3, 6, 3),
        (2, 4, 2),
        (4, 4, 0),
        (2, 8, 6),
        (7, 7, 0),
    ] {
        let mask = causal_mask(l, t, pos0);
        assert_eq!(mask.len(), (l * t) as usize, "mask shape [{l}, {t}]");
        for q in 0..l {
            for k in 0..t {
                let want = u8::from((k as u64) <= (q as u64 + pos0 as u64));
                assert_eq!(
                    mask[(q * t + k) as usize],
                    want,
                    "mask row {q} col {k} must be {want} (L={l}, T={t}, pos0={pos0})"
                );
            }
        }
    }

    // D7 EXACT at the 1M key axis (2 rows, long offset): the boundary between the last
    // visible and the first future key is bit-checked, not inferred.
    let t = 1_048_576u32;
    let pos0 = t - 2;
    let mask = causal_mask(2, t, pos0);
    assert_eq!(mask.len(), 2 * t as usize);
    let row0 = 0usize;
    let row1 = t as usize;
    assert_eq!(mask[row0 + (t - 2) as usize], 1, "row 0 sees its own key");
    assert_eq!(mask[row0 + (t - 1) as usize], 0, "row 0 future key must be 0");
    assert_eq!(mask[row1], 1, "row 1 starts by seeing key 0");
    assert_eq!(mask[row1 + (t - 1) as usize], 1, "row 1 sees the last key");

    // Discriminating power (N-E3-1): the future key scores highest, so a mask that let it
    // through would be selected. The exact mask must not select it.
    let (l, t, pos0) = (1u32, 4u32, 1u32);
    let mut scores = vec![0.0f32; t as usize];
    scores[(pos0 + 1) as usize] = 100.0;
    let exact = causal_mask(l, t, pos0);
    let leaked: Vec<u8> = vec![1u8; t as usize];
    let kept = topk_indices_host(&scores, &exact, l, t, 2).expect("exact top-k");
    let leak = topk_indices_host(&scores, &leaked, l, t, 2).expect("leaky top-k");
    assert!(
        !kept.iter().any(|i| *i > pos0),
        "the exact mask must never select a future key: {kept:?}"
    );
    assert!(
        leak.iter().any(|i| *i > pos0),
        "the leak arm must select the future key, otherwise this negative is vacuous: {leak:?}"
    );
    eprintln!(
        "hy4-e3-mask OK detail=bits=exact leak={leak:?} exact={kept:?} long_t={t} pos0={pos0}"
    );
}

// ---------------------------------------------------------------------------
// G-E3-4 / G-E3-5 / N-E3-3: per-sequence key axis and per-sequence 21/57 carry
// ---------------------------------------------------------------------------

/// `N-E3-2`: the sequence's own key axis bounds the selected index set. The engine's
/// published set for a short sequence must stay inside `0..T_b`, and the construct that
/// would violate it (`key_len = T_max`) is shown to be able to.
#[test]
fn per_sequence_key_axis_bounds_the_selected_set() {
    let (_dir, mut model) = loaded("e3-keyaxis", Variant::Ok);
    let (a, b) = boot_two(&mut model, 256);
    // A prefix so both sequences have real cache rows.
    for (t, p) in [(1u32, 0u32), (2, 1), (3, 2)] {
        model.forward_decode(a, t, p).expect("prefix a");
    }
    // Rows 0..6 of request b's own block are **written and readable** (they are part of the
    // request's cache capacity) even though this batch step declares T1 = 3. That is what
    // makes the T_max defect observable rather than an unwritten-row read error.
    for (t, p) in [(4u32, 0u32), (5, 1), (6, 2), (7, 3), (8, 4), (9, 5)] {
        model.forward_decode(b, t, p).expect("prefix b");
    }

    // seq0: 6 new rows at pos 0 (T0 = 6). seq1: 1 new row at pos 2 (T1 = 3 < index_topk).
    let seq0: [u32; 6] = [5, 6, 7, 8, 9, 10];
    let seq1: [u32; 1] = [11];
    model
        .forward_prefill(&[
            PrefillSeq {
                request: a,
                tokens: &seq0,
                pos: 0,
            },
            PrefillSeq {
                request: b,
                tokens: &seq1,
                pos: 2,
            },
        ])
        .expect("batch");

    let t1 = 3u32; // pos0 + len of sequence 1
    let got = model.decode_state().unwrap().live_topk(1).expect("seq 1 set");
    assert_eq!(
        got.len(),
        3,
        "sequence 1's fixed width is min(index_topk, T1) = 3"
    );
    assert!(
        got.iter().all(|i| *i < t1),
        "sequence 1 selected a key outside its own T1={t1}: {got:?}"
    );
    let got0 = model.decode_state().unwrap().live_topk(0).expect("seq 0 set");
    assert!(
        got0.iter().all(|i| *i < 6),
        "sequence 0 selected a key outside its own T0=6: {got0:?}"
    );

    // Discriminating power: with `key_len = T_max = 6` the same short sequence would pad
    // its row with the first masked key (3), i.e. an index outside `0..T1`. A test that
    // only asserted `assert!(got.iter().all(...))` without this arm could be vacuous.
    let mut scores = vec![0.0f32; 6];
    for (k, s) in scores.iter_mut().enumerate() {
        *s = 9.0 - k as f32;
    }
    let mask = causal_mask(1, 6, 2);
    let wrong = topk_indices_host(&scores, &mask, 1, 6, 4).expect("T_max arm");
    assert!(
        wrong.iter().any(|i| *i >= t1),
        "the T_max arm must be able to leak an out-of-sequence index: {wrong:?}"
    );
    eprintln!(
        "hy4-e3-keyaxis OK detail=T=[6,3] seq1={got:?} wrong_arm={wrong:?}"
    );
}

/// `N-E3-3`: the carry is per sequence. Two sequences with different sets keep their own,
/// and a sequence with no live set fails fast even when another sequence has one.
#[test]
fn the_topk_carry_is_per_sequence_and_fails_fast_by_sequence() {
    let plan = SparsePlan::from_full_layers(2, &[0]).expect("plan");
    let mut chain: TopkChain<Vec<u32>> = TopkChain::new(plan);
    chain.publish(0, 0, vec![10, 11]).expect("seq 0 publish");
    chain.publish(0, 1, vec![20, 21]).expect("seq 1 publish");
    assert_eq!(
        chain.carry(0).expect("seq 0 carry").1,
        vec![10, 11],
        "sequence 0 must keep its own set"
    );
    assert_eq!(
        chain.carry(1).expect("seq 1 carry").1,
        vec![20, 21],
        "sequence 1 must keep its own set"
    );
    assert_eq!(chain.begin(1, 0).expect("seq 0 begin"), LayerStep::Reuse { from: 0 });
    assert_eq!(chain.begin(1, 1).expect("seq 1 begin"), LayerStep::Reuse { from: 0 });
    assert_eq!(chain.stats(), (2, 2), "one publish/consume per (layer, sequence)");

    // A shared layer of sequence 2 has no set of its own, even though sequences 0 and 1
    // do: this is the decode step's no-live-set refusal generalized to the batch dimension.
    let err = chain.begin(1, 2).expect_err("seq 2 has no live set");
    let text = format!("{err}");
    assert!(
        text.contains("shared layer 1") && text.contains("sequence 2") && text.contains("reuse_from 0"),
        "the refusal must name the layer, the sequence and the full layer: {text}"
    );

    // A stale set is refused, and the refusal names the sequence too.
    chain.reset_forward();
    chain.publish(0, 1, vec![30]).expect("seq 1 publish");
    let err = chain.begin(1, 0).expect_err("seq 0 has no live set");
    assert!(
        format!("{err}").contains("sequence 0"),
        "the stale/missing refusal must name the sequence: {err}"
    );
    eprintln!("hy4-e3-chain OK detail=per_seq=1 fail_fast_seq=2 stats=(2,2)");
}

// ---------------------------------------------------------------------------
// G-E3-6 / N-E3-6 / N-E3-6b: per-(position, head) RoPE for both legs, T > index_topk and
// S > 1
// ---------------------------------------------------------------------------

#[test]
fn indexer_query_rope_uses_each_row_position_above_topk() {
    let (_dir, mut model) = loaded("e3-rope-indexer", Variant::Ok);
    let (req, _b) = boot_two(&mut model, 256);
    let bytes = model.read_layer(0).expect("layer 0");
    let shape = ForwardShape::resolve(&model).expect("shape");
    let heads = shape.index_heads as usize;
    let dim = shape.index_dim as usize;
    assert_eq!(heads, IDX_HEADS as usize);
    assert_eq!(dim, IDX_DIM as usize);

    // Positions 0..=3 in the cache, then the batch chunk at 4..8: T = 8 > index_topk = 4
    // and the query rows span four distinct positions.
    for (t, p) in [(1u32, 0u32), (2, 1), (3, 2), (4, 3)] {
        model.forward_decode(req, t, p).expect("prefix");
    }
    let tokens: [u32; 4] = [5, 6, 7, 8];
    let (h1, q_resid) = layer0_rows(&model, &bytes, &tokens, &shape);

    let engine = model
        .indexer_prefill_topk(0, req, 4, 4, &h1, &q_resid, true)
        .expect("engine indexer prefill");
    assert_eq!(engine.len(), 4 * 4, "four rows of width min(4, 8) = 4");

    // The reference: the same kernel inputs, rotated with the test's own expansion. This test
    // pins the per-row positions only: its weights are read back through the loader, which
    // serves each indexer head with its RoPE half (the checkpoint's dims 64..128) first, so the
    // rope-first rotation below acts on that half. Which half of the checkpoint carries the
    // RoPE is pinned against the stored values in tests/e2_indexer_rope_scope.rs.
    let wk =forward::dequant_weight_f32(&model, &bytes, "model.layers.0.self_attn.indexer.wk.weight")
        .expect("wk");
    let wq_b =
        forward::dequant_weight_f32(&model, &bytes, "model.layers.0.self_attn.indexer.wq_b.weight")
            .expect("wq_b");
    let kn_w = forward::bf16_tensor(&model, &bytes, "model.layers.0.self_attn.indexer.k_norm.weight")
        .expect("k_norm w");
    let kn_b = forward::bf16_tensor(&model, &bytes, "model.layers.0.self_attn.indexer.k_norm.bias")
        .expect("k_norm b");
    let wp =
        forward::bf16_tensor(&model, &bytes, "model.layers.0.self_attn.indexer.weights_proj.weight")
            .expect("weights_proj");
    let (q_pre, _k_pre) = indexer_prepare_host(
        &h1, &q_resid, &wq_b, &wk, &kn_w, &kn_b, 4, 4, H, Q_LORA,
    )
    .expect("prepare");
    let (cos, sin) = RopeTable::model()
        .unwrap()
        .cos_sin(&[4, 5, 6, 7])
        .expect("rope table");

    // The shared helper and the independent test expansion must agree.
    assert_eq!(
        forward::rope_table_per_head(&cos, &sin, 4, heads as u32),
        expand_per_head(&cos, &sin, 4, heads),
        "the engine's shared helper must equal the independent per-(position, head) expansion"
    );

    let row_bytes = KvDtype::Bf16.indexer_row_bytes() as usize;
    let t = 8usize;
    let mut k_scratch = vec![0.0f32; t * dim];
    for p in 0..t {
        let mut cached = vec![0u8; row_bytes];
        model
            .decode_state()
            .unwrap()
            .kv()
            .read_indexer_k(req, 0, p as u32, &mut cached)
            .expect("read indexer k");
        decode_row_bf16(&cached, &mut k_scratch[p * dim..(p + 1) * dim]).expect("decode indexer k");
    }
    let reference = |q_pre: &[f32], cos: &[f32], sin: &[f32]| -> Vec<u32> {
        let (qc, qs) = expand_per_head(cos, sin, 4, heads);
        let mut q = q_pre.to_vec();
        apply_rope_interleaved_host(
            &mut q,
            &qc,
            &qs,
            (4 * heads) as u32,
            dim as u32,
            RopeLayout::IndexerRopeFirst,
        )
        .expect("reference per-head rope");
        let scores =
            indexer_scores_only_host(&h1, &wp, &q, &k_scratch, 4, t as u32, H).expect("scores");
        let mask = causal_mask(4, t as u32, 4);
        topk_indices_host(&scores, &mask, 4, t as u32, shape.index_topk.min(t as u32))
            .expect("reference top-k")
    };
    let ref_topk = reference(&q_pre, &cos, &sin);
    assert_eq!(
        engine, ref_topk,
        "the engine's indexer q-RoPE must use each query row's position (positions 4..8)"
    );

    // The scope bug: one position's table broadcast over all four rows. It must give a
    // different set, otherwise this gate cannot detect the E-R10 class.
    let (wrong_cos, wrong_sin) = single_position_table(&cos, &sin, 4, heads);
    let wrong_topk = reference(&q_pre, &wrong_cos, &wrong_sin);
    assert_ne!(
        wrong_topk, ref_topk,
        "positions 4..8 must tell the single-position scope from the per-row scope"
    );
    eprintln!(
        "hy4-e3-rope-scope OK detail=positions=4 heads={heads} leg=indexer T=8 topk={}",
        shape.index_topk
    );
}

#[test]
fn mla_query_rope_uses_each_row_position() {
    let rows = 4usize;
    let heads = 2usize;
    let qk = (QK_NOPE + QK_ROPE) as usize;
    let base: Vec<f32> = (0..rows * heads * qk).map(|i| small(i, 7)).collect();
    let (cos, sin) = RopeTable::model()
        .unwrap()
        .cos_sin(&[8, 9, 10, 11])
        .expect("rope table");

    let mut q = base.clone();
    forward::apply_mla_query_rope_host(&mut q, &cos, &sin, rows as u32, heads as u32, qk as u32)
        .expect("engine mla q rope");

    let (ec, es) = expand_per_head(&cos, &sin, rows, heads);
    let mut q_ref = base.clone();
    apply_rope_interleaved_host(
        &mut q_ref,
        &ec,
        &es,
        (rows * heads) as u32,
        qk as u32,
        RopeLayout::MlaRopeLast,
    )
    .expect("reference mla q rope");
    assert_eq!(q, q_ref, "MLA q row 3 (position 11) must use its own table");
    assert_eq!(
        forward::rope_table_per_head(&cos, &sin, rows as u32, heads as u32),
        (ec.clone(), es.clone()),
        "the shared helper must equal the independent expansion"
    );

    // The single-position scope must be observably different on row 3.
    let (wc, ws) = single_position_table(&cos, &sin, rows, heads);
    let mut q_wrong = base.clone();
    apply_rope_interleaved_host(
        &mut q_wrong,
        &wc,
        &ws,
        (rows * heads) as u32,
        qk as u32,
        RopeLayout::MlaRopeLast,
    )
    .expect("wrong-scope mla q rope");
    let row3 = 3 * heads * qk;
    assert_ne!(
        &q[row3..row3 + qk],
        &q_wrong[row3..row3 + qk],
        "MLA q row 3 (position 11, head 0) matched the single-position table, not its own"
    );
    assert_ne!(
        q, q_wrong,
        "the single-position MLA q scope must differ from the per-position one"
    );
    eprintln!("hy4-e3-rope-scope OK detail=positions=4 heads={heads} leg=mla");
}

// ---------------------------------------------------------------------------
// N-E3-5 / G-E3-8: the batch entrance's named refusals
// ---------------------------------------------------------------------------

#[test]
fn prefill_validates_every_row_and_every_request() {
    let (_dir, mut model) = loaded("e3-refuse", Variant::Ok);
    let (a, _b) = boot_two(&mut model, 256);

    // N-E3-5: the second row of a chunk would land at max_tokens; the refusal names the
    // sequence, the row and the arena limit (a check of `pos0` alone would miss it).
    let err = model
        .forward_prefill(&[PrefillSeq {
            request: a,
            tokens: &[7, 8],
            pos: 255,
        }])
        .expect_err("row 1 is outside the arena");
    let text = format!("{err}");
    assert!(
        text.contains("sequence 0 row 1") && text.contains("position 256") && text.contains("max_tokens=256"),
        "N-E3-5 must name the sequence, the row and the arena: {text}"
    );

    // O4(a): one sequence per request.
    let err = model
        .forward_prefill(&[
            PrefillSeq {
                request: a,
                tokens: &[7],
                pos: 0,
            },
            PrefillSeq {
                request: a,
                tokens: &[8],
                pos: 1,
            },
        ])
        .expect_err("two sequences on one request");
    assert!(
        format!("{err}").contains(&format!("request {a} appears in two sequences")),
        "the duplicate-request refusal must name the request: {err}"
    );

    // A token outside the vocabulary is named with its sequence and row.
    let err = model
        .forward_prefill(&[PrefillSeq {
            request: a,
            tokens: &[1_000_000],
            pos: 0,
        }])
        .expect_err("token id outside the vocabulary");
    assert!(
        format!("{err}").contains("outside the vocabulary"),
        "the vocabulary refusal must be named: {err}"
    );
    eprintln!("hy4-e3-refuse OK detail=row-arena duplicate-request vocabulary");
}
