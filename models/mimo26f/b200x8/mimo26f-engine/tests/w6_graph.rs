//! The layer table, the same-forward top-k chain and the `T` buckets
//! of the graph plan. This is the host half of G-W6-1 and G-W6-4, including the negative that gives
//! the chaining rule its power: dropping a full layer's publish must fail the shared layer
//! that follows it, not silently fall back.

use mimo26f_engine::graph::{
    bucket_for, candidate_width, layer_plan, DecodeParams, LayerStep, TopkChain,
};
use mimo26f_kernels::sparse::{LayerKind, SparsePlan};

/// The checkpoint's full set (`indexer_types`, 21 layers).
const FULL: [u16; 21] = [
    0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74,
];

fn plan() -> SparsePlan {
    SparsePlan::from_full_layers(78, &FULL).expect("plan")
}

#[test]
fn the_layer_table_matches_the_checkpoint() {
    let table = layer_plan(78, 3, &FULL).expect("table");
    assert_eq!(table.len(), 78, "the trunk is 78 layers; layer 78 is MTP");
    // three dense layers, 75 sparse
    assert_eq!(table.iter().filter(|l| l.dense).count(), 3);
    assert!(table[..3].iter().all(|l| l.dense));
    assert!(table[3..].iter().all(|l| !l.dense));
    // 21 full, 57 shared
    let full = table.iter().filter(|l| l.kind == LayerKind::Full).count();
    assert_eq!(full, 21);
    // every shared layer reuses the nearest preceding full layer
    let mut last_full: Option<u16> = None;
    for (i, l) in table.iter().enumerate() {
        match l.kind {
            LayerKind::Full => last_full = Some(i as u16),
            LayerKind::Shared { reuse_from } => {
                assert_eq!(Some(reuse_from), last_full, "layer {i} reuses the wrong full layer");
                assert!(reuse_from < i as u16, "a shared layer must look backwards");
            }
        }
    }
    // a plan whose first layer is shared has no index set to reuse and must be refused
    assert!(layer_plan(78, 3, &[3, 7]).is_err());
    // out-of-range and duplicate full layers are refused by the classifier
    assert!(layer_plan(78, 3, &[0, 78]).is_err());
    assert!(layer_plan(78, 3, &[0, 0]).is_err());
    // a dense count beyond the trunk is refused here rather than silently clamped
    assert!(layer_plan(78, 99, &FULL).is_err());
}

#[test]
fn the_chain_carries_the_latest_full_layer_indices() {
    let table = layer_plan(78, 3, &FULL).expect("table");
    let mut chain: TopkChain<u32> = TopkChain::new(plan());
    let mut expected_full = 0u32;
    for (i, l) in table.iter().enumerate() {
        let step = chain.begin(i as u16, 0).expect("begin");
        match l.kind {
            LayerKind::Full => {
                assert_eq!(step, LayerStep::Compute, "layer {i} owns an indexer");
                expected_full += 1;
                chain.publish(i as u16, 0, expected_full).expect("publish");
            }
            LayerKind::Shared { reuse_from } => {
                assert_eq!(step, LayerStep::Reuse { from: reuse_from });
                // the live handle is the one published by `reuse_from`, i.e. the latest
                let (from, handle) = *chain.carry(0).expect("carry");
                assert_eq!(from, reuse_from);
                assert_eq!(handle, expected_full);
            }
        }
    }
    let (published, consumed) = chain.stats();
    assert_eq!(published, 21);
    assert_eq!(consumed, 57);
}

#[test]
fn a_shared_layer_without_a_live_set_fails_loudly() {
    let mut chain: TopkChain<u32> = TopkChain::new(plan());
    // layer 3 is shared and nothing has been published yet in this forward
    let err = chain.begin(3, 0).expect_err("must fail fast");
    assert!(err.message().contains("no index set"), "got {err}");
    // the same holds after a forward was started but its full layer skipped
    chain.reset_forward();
    assert!(chain.begin(4, 0).is_err(), "layer 4 is shared as well");
    // and a shared layer may never publish
    assert!(chain.publish(3, 0, 7).is_err());
    // publishing a full layer makes the following shared layer legal again
    chain.publish(2, 0, 1).expect("layer 2 is full");
    assert_eq!(chain.begin(3, 0).expect("begin"), LayerStep::Reuse { from: 2 });
}

#[test]
fn resetting_a_forward_drops_the_carry() {
    let mut chain: TopkChain<u32> = TopkChain::new(plan());
    chain.publish(2, 0, 1).expect("layer 2 is full");
    assert_eq!(chain.begin(3, 0).expect("begin"), LayerStep::Reuse { from: 2 });
    chain.reset_forward();
    assert!(chain.carry(0).is_none());
    assert!(chain.begin(3, 0).is_err(), "a new forward starts with no index set");
}

/// The chain also refuses a *stale* carry: layer 3 must reuse layer 2, so advancing from a
/// set published by layer 0 must fail rather than quietly feed the wrong indices forward.
#[test]
fn a_stale_carry_is_refused_not_reused() {
    let mut chain: TopkChain<u32> = TopkChain::new(plan());
    chain.publish(0, 0, 1).expect("publish at 0");
    let err = chain.begin(3, 0).expect_err("layer 3 reuses layer 2, not layer 0");
    assert!(err.message().contains("must reuse layer 2"), "got {err}");
    // the layers between 0 and 3 are full (1 and 2), so publishing at 2 restores order
    chain.publish(2, 0, 2).expect("publish at 2");
    assert_eq!(chain.begin(3, 0).expect("begin"), LayerStep::Reuse { from: 2 });
}

#[test]
fn candidate_width_and_buckets_are_power_of_two_arithmetic() {
    assert_eq!(candidate_width(1), 1);
    assert_eq!(candidate_width(2), 2);
    assert_eq!(candidate_width(3), 4);
    assert_eq!(candidate_width(2048), 2048);
    assert_eq!(candidate_width(1_048_576), 1_048_576);
    assert_eq!(candidate_width(1_048_577), 2_097_152, "next power of two above 1M");
    // buckets: ceil(log2(valid_len)) so that every length in a bucket shares a shape
    assert_eq!(bucket_for(1, 1_048_576).unwrap(), 0);
    assert_eq!(bucket_for(2, 1_048_576).unwrap(), 1);
    assert_eq!(bucket_for(3, 1_048_576).unwrap(), 2);
    assert_eq!(bucket_for(4, 1_048_576).unwrap(), 2);
    assert_eq!(bucket_for(5, 1_048_576).unwrap(), 3);
    // The bucket is ceil(log2(valid_len)), so valid_len in (2^(b-1), 2^b] runs in bucket b
    // and the graph only switches between 2^k and 2^k + 1. These are the three points
    // G-W6-6 replays at.
    for k in [1u32, 10, 20] {
        let (below, at, above): (u32, u32, u32) = ((1u32 << k) - 1, 1u32 << k, (1u32 << k) + 1);
        if below > 0 {
            // 2^k - 1 = 2^(k-1) is its own power of two and therefore still bucket k-1;
            // every larger k keeps 2^k - 1 inside bucket k
            let want: u32 = if below.is_power_of_two() { k - 1 } else { k };
            assert_eq!(bucket_for(below, 1 << 21).unwrap(), want, "2^{k}-1 bucket");
        }
        assert_eq!(bucket_for(at, 1 << 21).unwrap(), k);
        assert_eq!(bucket_for(above, 1 << 21).unwrap(), k + 1, "the switch is after 2^{k}");
    }
    assert!(bucket_for(0, 1024).is_err());
    assert!(bucket_for(1025, 1024).is_err());
}

#[test]
fn decode_parameters_are_validated() {
    let max_tokens = 1_048_576;
    let ok = DecodeParams { request: 0, position: 5, valid_len: 6 };
    ok.validate(max_tokens).expect("valid");
    assert_eq!(ok.bucket(max_tokens).unwrap(), 3);
    assert!(DecodeParams { request: 0, position: 0, valid_len: 0 }.validate(max_tokens).is_err());
    assert!(DecodeParams { request: 0, position: 0, valid_len: max_tokens + 1 }
        .validate(max_tokens)
        .is_err());
    // the new token's position must be addressable: position < valid_len
    assert!(DecodeParams { request: 0, position: 6, valid_len: 6 }.validate(max_tokens).is_err());
}
