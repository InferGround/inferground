//! InferGround property test: two tree copies fed the same operation sequence
//! stay identical.
//!
//! Ranks that each hold a tree copy (one per worker) must make the same
//! decisions. Every std `HashMap`/`RandomState` instance gets its own random
//! keys, so two trees built in one process already disagree on hash-map
//! iteration order, exactly like trees in two processes. Any decision that
//! leaks that order shows up here as a trace mismatch.

use std::collections::HashMap;

use crate::radix::components::{ComponentType, FULL, SWA};
use crate::radix::tensor::Tensor;
use crate::radix::test_utils::{accumulate_step, action_kinds, matched_device_indices};
use crate::radix::unified_tree_core::{
    CacheAction, CacheInitParams, InsertParams, MatchPrefixParams, UnifiedTreeCore,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[derive(Clone)]
enum Op {
    Insert(Vec<i64>),
    Match(Vec<i64>),
    Evict(usize),
}

/// Prompts drawn from a few shared prefixes so inserts split and branch.
fn gen_ops(seed: u64, page_size: usize, n: usize) -> Vec<Op> {
    let mut rng = SplitMix64(seed);
    let prefixes: Vec<Vec<i64>> = (0..4)
        .map(|p| (0..(page_size * (2 + p))).map(|i| (p * 1000 + i) as i64).collect())
        .collect();
    (0..n)
        .map(|_| {
            let mut key = prefixes[rng.below(4) as usize].clone();
            key.truncate(page_size * (1 + rng.below(key.len() as u64 / page_size as u64) as usize));
            let tail_pages = rng.below(3) as usize;
            for _ in 0..tail_pages * page_size {
                key.push(10_000 + rng.below(6) as i64);
            }
            match rng.below(10) {
                0..=4 => Op::Insert(key),
                5..=7 => Op::Match(key),
                _ => Op::Evict(1 + rng.below(4 * page_size as u64) as usize),
            }
        })
        .collect()
}

fn insert_params<'k>(key: &'k Vec<i64>, value: Tensor) -> InsertParams<'k, Vec<i64>> {
    InsertParams {
        rotation_base: None,
        key,
        namespace: Default::default(),
        value,
        mamba_value: None,
        prev_prefix_len: 0,
        swa_evicted_seqlen: 0,
        swa_branching_seqlen: None,
        inserted_len: 0,
        priority: 0,
        session_id: None,
        track_adopted_ranges: false,
    }
}

fn freed(actions: &[CacheAction]) -> Vec<Vec<u32>> {
    actions
        .iter()
        .flat_map(|a| match a {
            CacheAction::FreeDeviceKV(v) | CacheAction::FreeDeviceKVFullOnly(v) => {
                v.iter().map(Tensor::to_vec).collect()
            }
            _ => Vec::new(),
        })
        .collect()
}

/// Run `ops` and return an observable trace of every result.
fn run(params: CacheInitParams, components: Vec<ComponentType>, ops: &[Op]) -> Vec<String> {
    let page_size = params.page_size;
    let mut tc: UnifiedTreeCore<Vec<i64>> = UnifiedTreeCore::new(params, components.clone());
    let mut next_slot: u32 = 0;
    let mut trace = Vec::new();
    for op in ops {
        match op {
            Op::Insert(key) => {
                let len = key.len() / page_size * page_size;
                let value: Vec<u32> = (next_slot..next_slot + len as u32).collect();
                next_slot += len as u32;
                let r = tc.insert(&insert_params(key, Tensor::from_slice(&value)));
                trace.push(format!(
                    "insert prefix={} total={} actions={:?} freed={:?}",
                    r.prefix_len,
                    r.total_len,
                    action_kinds(&r.cache_actions),
                    freed(&r.cache_actions)
                ));
            }
            Op::Match(key) => {
                let r = tc.match_prefix(&MatchPrefixParams {
                    key,
                    namespace: Default::default(),
                });
                trace.push(format!(
                    "match device={} host={} full={} idx={:?} actions={:?}",
                    r.device_prefix_len,
                    r.host_hit_length,
                    r.full_kv_hit_length,
                    matched_device_indices(&tc, &r).to_vec(),
                    action_kinds(&r.cache_actions)
                ));
            }
            Op::Evict(tokens) => {
                let mut tracker = HashMap::from([(FULL, 0)]);
                let (mut device_frees, mut host_frees) = (HashMap::new(), HashMap::new());
                tc.evict_device_start(FULL, *tokens);
                loop {
                    let (node, step) = tc.evict_device_next_node(FULL, &tracker);
                    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
                    let Some(node) = node else { break };
                    let (_, step) = tc.evict_device_leaf(node, false).expect("live node");
                    accumulate_step(step, &mut tracker, &mut device_frees, &mut host_frees);
                }
                tc.evict_device_end(FULL);
                // Per component, the order of freed slots is part of the
                // decision: it feeds the device allocator's free list.
                let mut per_component: Vec<(usize, Vec<Vec<u32>>)> = device_frees
                    .into_iter()
                    .map(|(ct, v)| (ct.idx(), v.iter().map(Tensor::to_vec).collect()))
                    .collect();
                per_component.sort_by_key(|(idx, _)| *idx);
                let mut tracked: Vec<(usize, usize)> =
                    tracker.into_iter().map(|(ct, n)| (ct.idx(), n)).collect();
                tracked.sort();
                trace.push(format!("evict {tokens} tracker={tracked:?} frees={per_component:?}"));
            }
        }
        tc.sanity_check(&[], &[]);
    }
    let mut all = tc.all_values_flatten().to_vec();
    all.sort_unstable();
    trace.push(format!("final values={all:?}"));
    trace
}

fn assert_copies_agree(params: impl Fn() -> CacheInitParams, components: Vec<ComponentType>) {
    for seed in 0..8 {
        let page_size = params().page_size;
        let ops = gen_ops(seed, page_size, 300);
        let a = run(params(), components.clone(), &ops);
        let b = run(params(), components.clone(), &ops);
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x, y, "seed {seed}, page {page_size}: copies diverge at step {i}");
        }
        assert_eq!(a.len(), b.len());
    }
}

#[test]
fn full_tree_copies_agree_under_the_same_operations() {
    for page_size in [1, 4] {
        assert_copies_agree(
            || CacheInitParams {
                page_size,
                ..Default::default()
            },
            vec![FULL],
        );
    }
}

#[test]
fn swa_tree_copies_agree_under_the_same_operations() {
    for page_size in [1, 4] {
        assert_copies_agree(
            || CacheInitParams {
                page_size,
                swa_sliding_window_size: Some(2 * page_size),
                ..Default::default()
            },
            vec![FULL, SWA],
        );
    }
}
