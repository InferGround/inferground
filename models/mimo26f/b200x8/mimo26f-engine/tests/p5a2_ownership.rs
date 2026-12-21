//! Sandbox gates for per-request block ownership.
//!
//! | gate | test |
//! | -- | -- |
//! | G-P5A2-0 two requests never share a live block (set + bytes) | `p5a2_two_requests_never_share_a_live_block` |
//! | G-P5A2-1 the pool refuses an exhausted allocation by name | `p5a2_alloc_refuses_when_the_pool_is_exhausted` |
//! | G-P5A2-2 a block returns to the pool only at ref_cnt zero | `p5a2_a_block_returns_to_the_pool_only_at_ref_count_zero` |
//! | G-P5A2-3 a reused block does not leak the previous request | `p5a2_a_reused_block_does_not_leak_the_previous_request` |
//! | G-P5A2-4 a stale request handle is refused by name (all four entries) | `p5a2_a_stale_request_handle_is_refused_by_name` |
//! | G-P5A2-5 the ownership line is the single source of truth (three-way) | `p5a2_the_ownership_line_is_the_single_source_of_truth` |
//! | G-P5A2-6 the block table grid matches the geometry | `p5a2_block_table_grid_matches_the_geometry` |
//!
//! Every gate carries an executable in-test negative: a cross-request overlap handed
//! to `attach_owned`, a held block that `alloc` must not hand out again, a byte
//! overwrite that the byte-level non-overwrite judgement detects, an "unconditional
//! return to the pool" that the ref-count guard refuses, a read reach extended into
//! the previous request's stale tail, the same four entrances called with the
//! *current* generation, a hand-written ownership line that disagrees with the pool,
//! and the old one-row table sizing plus a same-request duplicate physical block.
//!
//! A later step adds the `KvTables` row-reuse behaviour change
//! to the grid gate: a detached row is the next reuse candidate, a full row set has
//! no request id left, `attach_owned` registers at the pool's slot and refuses a busy
//! row, and the pool's slot is the table row the pool's decision is written into.
//!
//! The byte-level gates use the real host twin arena ([`KvHost`]), whose block table is
//! filled from the pool's owned sets, so "the bytes of one request are intact" is
//! judged on the same arena the pool's block ids index.

use mimo26f_engine::kv::{KvConfig, KvDtype, KvHost};
use mimo26f_engine::ownership::{
    check_ownership_ingredients, BlockPool, BlockSet, OwnershipIngredients, OwnershipLine,
};
use mimo26f_kernels::kv_dev::{KvGeometry, KvTables};

const LAYERS: u32 = 4;
const FULL_LAYERS: [u16; 2] = [1, 3];
const BLOCK_TOKENS: u32 = 128;
const MAX_TOKENS: u32 = 512;
/// `blocks_per_request() == ceil(512 / 128) == 4`, so the table stride is 4.
const STRIDE: u32 = 4;
/// The arena's physical block count for the disjointness gate.
const BLOCKS: u32 = 8;

fn kv_cfg() -> KvConfig {
    KvConfig {
        layers: LAYERS,
        full_layers: FULL_LAYERS.to_vec(),
        block_tokens: BLOCK_TOKENS,
        max_tokens: MAX_TOKENS,
        dtype: KvDtype::Fp8E4M3,
    }
}

fn geom() -> KvGeometry {
    kv_cfg()
        .geometry(BLOCKS, STRIDE)
        .expect("the pool geometry is well formed")
}

fn new_pool(blocks: u32, stride: u32) -> BlockPool {
    let g = kv_cfg()
        .geometry(blocks, stride)
        .expect("the pool geometry is well formed");
    BlockPool::new(&g).expect("the pool accepts the geometry")
}

/// Write `byte` over every byte of the physical blocks the request owns, by writing
/// every layer of every position and every full layer's indexer row inside `seq_len`.
fn fill_request(host: &mut KvHost, req: u32, seq_len: u32, byte: u8) {
    let dtype = KvDtype::Fp8E4M3;
    let pass = vec![byte; dtype.k_pass_bytes() as usize];
    let scale = vec![byte; dtype.mla_scale_bytes() as usize];
    let rot = vec![byte; dtype.k_rot_bytes() as usize];
    let row = vec![byte; dtype.indexer_row_bytes() as usize];
    for pos in 0..seq_len {
        for layer in 0..LAYERS {
            host.write_mla(req, layer, pos, &pass, &scale, &rot)
                .expect("mla write");
        }
        for &layer in &FULL_LAYERS {
            host.write_indexer_k(req, layer, pos, &row)
                .expect("indexer write");
        }
    }
}

/// Read layer 0's packed MLA row at a request position.
fn read_layer0(host: &KvHost, req: u32, pos: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let dtype = KvDtype::Fp8E4M3;
    let mut pass = vec![0u8; dtype.k_pass_bytes() as usize];
    let mut scale = vec![0u8; dtype.mla_scale_bytes() as usize];
    let mut rot = vec![0u8; dtype.k_rot_bytes() as usize];
    host.read_mla(req, 0, pos, &mut pass, &mut scale, &mut rot)
        .expect("mla read");
    (pass, scale, rot)
}

fn is_pattern(bytes: &[u8], byte: u8) -> bool {
    bytes.iter().all(|&b| b == byte)
}

fn block_is(host: &KvHost, physical: u32, byte: u8) -> bool {
    host.block_bytes(physical)
        .expect("the block is allocated")
        .iter()
        .all(|&b| b == byte)
}

fn row_is(host: &KvHost, req: u32, pos: u32, byte: u8) -> bool {
    let (pass, scale, rot) = read_layer0(host, req, pos);
    is_pattern(&pass, byte) && is_pattern(&scale, byte) && is_pattern(&rot, byte)
}

// ---------------------------------------------------------------------------
// G-P5A2-0
// ---------------------------------------------------------------------------

#[test]
fn p5a2_two_requests_never_share_a_live_block() {
    let g = geom();
    let mut pool = BlockPool::new(&g).expect("pool");
    let b0 = pool.alloc(2).expect("alloc req0");
    let b1 = pool.alloc(2).expect("alloc req1");
    assert_eq!(b0, vec![0, 1], "req0 literal block vector");
    assert_eq!(b1, vec![2, 3], "req1 literal block vector");
    let set0 = BlockSet {
        req_slot: 0,
        epoch: pool.slot_epoch(0),
        blocks: b0.clone(),
    };
    let set1 = BlockSet {
        req_slot: 1,
        epoch: pool.slot_epoch(1),
        blocks: b1.clone(),
    };
    pool.attach_owned(&set0).expect("attach req0");
    pool.attach_owned(&set1).expect("attach req1");

    let intersection = b0.iter().filter(|p| b1.contains(p)).count();
    assert_eq!(intersection, 0, "intersection cardinality must be 0");
    let mut union: Vec<u32> = b0.iter().chain(b1.iter()).copied().collect();
    union.sort_unstable();
    union.dedup();
    assert_eq!(union.len(), 4, "union cardinality must be 4");
    assert_eq!(pool.owned(0).expect("req0 owned").blocks, vec![0, 1]);
    assert_eq!(pool.owned(1).expect("req1 owned").blocks, vec![2, 3]);

    // The byte-level non-overwrite judgement on the real arena: the pool's owned sets
    // are the block tables, so the arena cannot be told a different story.
    let mut host = KvHost::with_blocks(kv_cfg(), BLOCKS).expect("arena");
    let r0 = host.attach_request(b0.clone()).expect("attach req0 bytes");
    let r1 = host.attach_request(b1.clone()).expect("attach req1 bytes");
    assert_eq!((r0, r1), (0, 1));
    fill_request(&mut host, r0, 256, 0xA5);
    for &p in &b0 {
        assert!(block_is(&host, p, 0xA5), "req0 block {p} must be all 0xA5");
    }
    fill_request(&mut host, r1, 256, 0x5A);
    for &p in &b0 {
        assert!(
            block_is(&host, p, 0xA5),
            "req0 block {p} was overwritten by req1"
        );
    }
    for &p in &b1 {
        assert!(block_is(&host, p, 0x5A), "req1 block {p} must be all 0x5A");
    }
    for pos in [0u32, 127, 128, 255] {
        assert!(row_is(&host, r0, pos, 0xA5), "req0 reads back 0xA5 at {pos}");
        assert!(row_is(&host, r1, pos, 0x5A), "req1 reads back 0x5A at {pos}");
    }

    // Constructive negative 1: a cross-request overlap handed to the pool entry must
    // be refused on `owned[slot].blocks` (not on `ref_cnt`, which cannot name the
    // holder). Slot 2 has not allocated anything; block 0 is held by slot 0.
    let overlap = BlockSet {
        req_slot: 2,
        epoch: pool.slot_epoch(2),
        blocks: vec![0],
    };
    let err = pool
        .attach_owned(&overlap)
        .expect_err("cross-request overlap must be refused");
    assert!(
        err.message().contains(
            "ownership: physical block 0 is already held by request slot 0 (epoch 0)"
        ),
        "unexpected refusal: {}",
        err.message()
    );
    assert_eq!(pool.refused(), 1, "the overlap refusal is observable");

    // Constructive negative 2: `alloc` must never hand out a block that is held
    // (`ref_cnt > 0`); if its precondition were "any block" this would return [0,1].
    let b2 = pool.alloc(2).expect("alloc a third pair");
    assert_eq!(b2, vec![4, 5]);
    assert!(
        b2.iter().all(|p| !b0.contains(p) && !b1.contains(p)),
        "alloc handed out a block that is already held: {b2:?}"
    );

    // Constructive negative 3: the byte-level judgement can go red. `KvTables::attach`
    // cannot see cross-request identity (by design), so a bypass request writing
    // through the same blocks does overwrite them -- and the check above detects it.
    let r2 = host
        .attach_request(b0.clone())
        .expect("KvTables::attach has no cross-request guard, by design");
    fill_request(&mut host, r2, 256, 0x5A);
    assert!(
        !b0.iter().all(|&p| block_is(&host, p, 0xA5)),
        "the byte-level non-overwrite judgement must be able to go red"
    );

    // Constructive negative 4 / the pool's entry: the pool's slot names the table row.
    // `KvHost::attach_owned(slot, blocks)` is where the pool's decision is registered,
    // and it refuses a row that is not free -- so a pool slot can never silently address
    // another request's row. Cross-request overlap was judged on `owned[slot].blocks`
    // before this call; this layer never judges it (it has no request identity).
    let freed = host.detach_request(r2).expect("the bypass request is done");
    assert_eq!(freed, b0, "the bypass request had borrowed req0's blocks");
    assert_eq!(
        host.attach_owned(2, &b1)
            .expect("pool slot 2 registers in row 2"),
        2
    );
    let busy = host
        .attach_owned(2, &b1)
        .expect_err("a row that still holds a table must be refused");
    assert!(
        busy.to_string().contains("the request row is not free"),
        "unexpected refusal: {busy}"
    );

    println!(
        "p5a2-ownership OK two_requests_never_share_a_live_block \
         req0=0,1 req1=2,3 intersection=0 union=4 bytes=exact"
    );
    println!(
        "p5a2-attach-owned OK pool_slot_names_the_row=2 busy_row=Err overlap_judged_by_the_pool=yes"
    );
}

// ---------------------------------------------------------------------------
// G-P5A2-1
// ---------------------------------------------------------------------------

#[test]
fn p5a2_alloc_refuses_when_the_pool_is_exhausted() {
    let mut pool = new_pool(4, STRIDE);
    assert_eq!(pool.alloc(4).expect("alloc(4)"), vec![0, 1, 2, 3]);
    let err = pool.alloc(1).expect_err("an exhausted pool must refuse");
    assert!(
        err.message()
            .contains("ownership: cannot get 1 free blocks from the pool (free=0)"),
        "unexpected refusal: {}",
        err.message()
    );
    assert_eq!(pool.free_count(), 0, "no partial set was taken");
    assert_eq!(pool.exhausted(), 1);
    assert_eq!(pool.refused(), 1);

    // Fixture B: the `free=<f>` number must follow the state, not be a constant.
    let mut pool_b = new_pool(4, STRIDE);
    assert_eq!(pool_b.alloc(3).expect("alloc(3)"), vec![0, 1, 2]);
    assert_eq!(pool_b.free_count(), 1);
    let err_b = pool_b.alloc(2).expect_err("one free block cannot serve two");
    assert!(
        err_b
            .message()
            .contains("ownership: cannot get 2 free blocks from the pool (free=1)"),
        "unexpected refusal: {}",
        err_b.message()
    );
    assert_eq!(pool_b.free_count(), 1, "no partial set was taken");
    assert_eq!(pool_b.exhausted(), 1);
    assert_eq!(pool_b.refused(), 1);

    println!("p5a2-ownership OK alloc_refuses_when_the_pool_is_exhausted free=0/1 refused=1");
}

// ---------------------------------------------------------------------------
// G-P5A2-2
// ---------------------------------------------------------------------------

#[test]
fn p5a2_a_block_returns_to_the_pool_only_at_ref_count_zero() {
    let mut pool = new_pool(4, STRIDE);
    assert_eq!(pool.free_chain(), vec![0, 1, 2, 3], "initial free chain");
    let first = pool.alloc(2).expect("first alloc(2)");
    assert_eq!(first, vec![0, 1], "first alloc literal");
    assert_eq!(pool.free_chain(), vec![2, 3]);
    assert_eq!((pool.ref_count(0), pool.ref_count(1)), (1, 1));
    assert!(
        pool.is_block_writable(0) && pool.is_block_writable(1),
        "ref_cnt == 1 is the write-protection predicate (block_hash is always None)"
    );

    let set0 = BlockSet {
        req_slot: 0,
        epoch: 0,
        blocks: first.clone(),
    };
    pool.attach_owned(&set0).expect("attach req0");
    let old = pool.detach(0, 0).expect("detach req0");
    assert_eq!(old.blocks, vec![0, 1]);
    assert_eq!(old.epoch, 0);
    assert_eq!(pool.slot_epoch(0), 1, "detach bumps the generation");
    assert_eq!((pool.ref_count(0), pool.ref_count(1)), (1, 1), "detach does not free");
    assert_eq!(pool.free_chain(), vec![2, 3], "detach alone returns nothing");

    pool.free(&BlockSet {
        req_slot: 0,
        epoch: 1,
        blocks: old.blocks.clone(),
    })
    .expect("free at the current generation");
    assert_eq!(
        pool.free_chain(),
        vec![0, 1, 2, 3],
        "the group is front-inserted, preserving its logical order"
    );
    assert_eq!((pool.ref_count(0), pool.ref_count(1)), (0, 0));
    assert!(
        !pool.is_block_writable(0) && !pool.is_block_writable(1),
        "a freed block is no longer writable by anyone"
    );

    let second = pool.alloc(2).expect("second alloc(2)");
    assert_eq!(second, vec![0, 1], "same literal vector as the first alloc");
    assert_eq!((pool.ref_count(0), pool.ref_count(1)), (1, 1));
    assert_eq!(pool.reused(), 2, "both blocks were handed out before");

    // The second literal state of the same rule.
    let mut pool2 = new_pool(4, STRIDE);
    assert_eq!(pool2.alloc(1).expect("alloc(1)"), vec![0]);
    assert_eq!(pool2.alloc(1).expect("alloc(1)"), vec![1]);
    assert_eq!(pool2.free_chain(), vec![2, 3]);
    pool2
        .attach_owned(&BlockSet {
            req_slot: 1,
            epoch: 0,
            blocks: vec![1],
        })
        .expect("attach [1] to slot 1");
    let old1 = pool2.detach(1, 0).expect("detach slot 1");
    pool2
        .free(&BlockSet {
            req_slot: 1,
            epoch: 1,
            blocks: old1.blocks.clone(),
        })
        .expect("free [1]");
    assert_eq!(pool2.alloc(1).expect("alloc(1)"), vec![1]);

    // Constructive negative 1: "return to the pool unconditionally" -- a set that is
    // still owned by its slot must not be released; the guard keeps `owned` and the
    // free chain from disagreeing.
    let held = BlockSet {
        req_slot: 0,
        epoch: pool.slot_epoch(0),
        blocks: vec![0, 1],
    };
    pool.attach_owned(&held).expect("attach for the negative");
    let err = pool
        .free(&held)
        .expect_err("freeing a still-owned set must be refused");
    assert!(
        err.message()
            .contains("ownership: request slot 0 still owns physical block 0 (detach before free)"),
        "unexpected refusal: {}",
        err.message()
    );
    assert_eq!(pool.free_chain(), vec![2, 3], "the chain must not have moved");

    // Constructive negative 2: a block at `ref_cnt == 0` cannot be released again.
    let err2 = pool
        .free(&BlockSet {
            req_slot: 2,
            epoch: 0,
            blocks: vec![2],
        })
        .expect_err("an unallocated block cannot be freed");
    assert!(
        err2.message()
            .contains("ownership: physical block 2 is not allocated (ref_cnt is 0)"),
        "unexpected refusal: {}",
        err2.message()
    );
    assert_eq!(pool.free_chain(), vec![2, 3], "the chain must not have moved");

    println!(
        "p5a2-ownership OK a_block_returns_to_the_pool_only_at_ref_count_zero \
         chain=[0,1,2,3]->[0,1]->[0,1,2,3]->[0,1]"
    );
}

// ---------------------------------------------------------------------------
// G-P5A2-3
// ---------------------------------------------------------------------------

#[test]
fn p5a2_a_reused_block_does_not_leak_the_previous_request() {
    let mut pool = new_pool(4, STRIDE);
    let a_blocks = pool.alloc(2).expect("alloc A");
    assert_eq!(a_blocks, vec![0, 1]);
    pool.attach_owned(&BlockSet {
        req_slot: 0,
        epoch: 0,
        blocks: a_blocks.clone(),
    })
    .expect("attach A");

    let mut host = KvHost::with_blocks(kv_cfg(), 4).expect("arena");
    let req_a = host
        .attach_request(a_blocks.clone())
        .expect("attach A bytes");
    let seq_len_a = 256u32;
    fill_request(&mut host, req_a, seq_len_a, 0xA5);

    let a_old = pool.detach(0, 0).expect("detach A");
    pool.free(&BlockSet {
        req_slot: 0,
        epoch: 1,
        blocks: a_old.blocks.clone(),
    })
    .expect("free A");

    let b_blocks = pool.alloc(2).expect("alloc B");
    assert_eq!(
        b_blocks, a_blocks,
        "B must reuse A's physical blocks (the group was front-inserted)"
    );
    assert_ne!(b_blocks, vec![2, 3], "reuse, not a fresh pair");
    let b_set = BlockSet {
        req_slot: 1,
        epoch: pool.slot_epoch(1),
        blocks: b_blocks.clone(),
    };
    pool.attach_owned(&b_set).expect("attach B");
    let req_b = host
        .attach_request(b_blocks.clone())
        .expect("attach B bytes");
    let seq_len_b = 64u32;
    let window = 64u32;
    fill_request(&mut host, req_b, seq_len_b, 0x5A);

    // (a) B reads back its own bytes over its own seq_len, byte for byte.
    let b_written: Vec<u32> = (0..seq_len_b).collect();
    for &pos in &b_written {
        assert!(
            row_is(&host, req_b, pos, 0x5A),
            "B must read its own 0x5A at position {pos}"
        );
    }

    // (b) seq_len-bounded reachability, judged by the position bound and never by a
    // byte sentinel: what B may read as past KV is exactly what B wrote, and the
    // previous request's stale tail (positions A wrote that B will not write) is
    // outside that read reach. The candidate window may write there -- that is how
    // the new request claims the positions -- so the bound is on the read reach.
    let stale_tail: Vec<u32> = (seq_len_b..seq_len_a).collect();
    let read_reach: Vec<u32> = (0..seq_len_b).collect();
    let write_reach: Vec<u32> = (0..seq_len_b + window).collect();
    assert!(
        read_reach.iter().all(|p| !stale_tail.contains(p)),
        "the past-KV read reach must not enter A's stale tail"
    );
    assert!(
        read_reach.iter().all(|p| b_written.contains(p)),
        "every position B may read as past KV was written by B"
    );
    assert!(
        read_reach.iter().all(|p| write_reach.contains(p)),
        "the read reach must be inside the writable reach"
    );
    for &pos in &read_reach {
        pool.check_valid_kv(&b_set, pos, seq_len_b)
            .expect("a written position is valid KV for B");
    }

    // Constructive negative 1: extending the read reach by one stale position makes
    // the intersection non-empty -- the `seq_len` judgement goes red.
    let mut over_reach = read_reach.clone();
    over_reach.push(seq_len_b);
    assert!(
        over_reach.iter().any(|p| stale_tail.contains(p)),
        "a read reach extended past seq_len enters the stale tail"
    );
    let err = pool
        .check_valid_kv(&b_set, seq_len_b, seq_len_b)
        .expect_err("a position outside B's seq_len is not valid KV");
    assert!(
        err.message().contains(
            "ownership: request slot 1 has no valid KV at position 64 (outside seq_len 64)"
        ),
        "unexpected refusal: {}",
        err.message()
    );

    // (c) A's old handle is refused by name.
    let err_stale = pool.detach(0, 0).expect_err("A's handle is stale");
    assert!(
        err_stale
            .message()
            .contains("ownership: request slot 0 epoch 0 is stale (current epoch 1)"),
        "unexpected refusal: {}",
        err_stale.message()
    );

    // There is deliberately no zeroing assertion: `free` may or may not erase A's
    // bytes, and no gate may judge either choice.

    println!(
        "p5a2-ownership OK a_reused_block_does_not_leak_the_previous_request \
         blocks=0,1 seq_len_b=64 stale_tail=[64,256) read_reach_inside_seq_len=yes"
    );
}

// ---------------------------------------------------------------------------
// G-P5A2-4
// ---------------------------------------------------------------------------

#[test]
fn p5a2_a_stale_request_handle_is_refused_by_name() {
    let mut pool = new_pool(4, STRIDE);
    let blocks = pool.alloc(2).expect("alloc");
    pool.attach_owned(&BlockSet {
        req_slot: 0,
        epoch: 0,
        blocks: blocks.clone(),
    })
    .expect("attach");
    let old = pool.detach(0, 0).expect("detach");
    assert_eq!(old.epoch, 0);
    assert_eq!(pool.slot_epoch(0), 1, "epoch 0 -> 1, the literal transition");

    let stale = "ownership: request slot 0 epoch 0 is stale (current epoch 1)";

    // Entry 1: attach_owned.
    let e1 = pool
        .attach_owned(&BlockSet {
            req_slot: 0,
            epoch: 0,
            blocks: vec![2, 3],
        })
        .expect_err("attach_owned must refuse the stale handle");
    assert!(e1.message().contains(stale), "attach_owned: {}", e1.message());

    // Entry 2: detach.
    let e2 = pool.detach(0, 0).expect_err("detach must refuse the stale handle");
    assert!(e2.message().contains(stale), "detach: {}", e2.message());

    // Entry 3: free.
    let e3 = pool
        .free(&BlockSet {
            req_slot: 0,
            epoch: 0,
            blocks: old.blocks.clone(),
        })
        .expect_err("free must refuse the stale handle");
    assert!(e3.message().contains(stale), "free: {}", e3.message());

    // Entry 4: the named line render.
    let e4 = pool
        .render_ownership_line(
            &BlockSet {
                req_slot: 0,
                epoch: 0,
                blocks: Vec::new(),
            },
            &BlockSet {
                req_slot: 1,
                epoch: 0,
                blocks: Vec::new(),
            },
        )
        .expect_err("the render entry must refuse the stale handle");
    assert!(e4.message().contains(stale), "render: {}", e4.message());

    // Constructive negative: the same entries at the *current* generation are not
    // refused for staleness, so the guard above is a generation check and not a
    // blanket refusal (removing the check makes all four asserts fail).
    pool.free(&BlockSet {
        req_slot: 0,
        epoch: 1,
        blocks: old.blocks.clone(),
    })
    .expect("the current generation may release the blocks");
    assert_eq!(pool.free_chain(), vec![0, 1, 2, 3]);
    let fresh = pool.alloc(2).expect("alloc at the current generation");
    assert_eq!(fresh, vec![0, 1]);
    pool.attach_owned(&BlockSet {
        req_slot: 0,
        epoch: 1,
        blocks: fresh.clone(),
    })
    .expect("the current generation may attach");
    let line = pool
        .render_ownership_line(
            &BlockSet {
                req_slot: 0,
                epoch: 1,
                blocks: fresh,
            },
            &BlockSet {
                req_slot: 1,
                epoch: 0,
                blocks: Vec::new(),
            },
        )
        .expect("the current generation may render");
    assert!(
        line.contains("req0_epoch=1"),
        "the line carries the current generation: {line}"
    );

    println!(
        "p5a2-ownership OK a_stale_request_handle_is_refused_by_name \
         entries=attach_owned,detach,free,render epoch_0_to_1=yes"
    );
}

// ---------------------------------------------------------------------------
// G-P5A2-5
// ---------------------------------------------------------------------------

#[test]
fn p5a2_the_ownership_line_is_the_single_source_of_truth() {
    let mut pool = new_pool(8, STRIDE);
    let b0 = pool.alloc(2).expect("alloc req0");
    let b1 = pool.alloc(2).expect("alloc req1");
    let set0 = BlockSet {
        req_slot: 0,
        epoch: 0,
        blocks: b0,
    };
    let set1 = BlockSet {
        req_slot: 1,
        epoch: 0,
        blocks: b1,
    };
    pool.attach_owned(&set0).expect("attach req0");
    pool.attach_owned(&set1).expect("attach req1");

    let line = pool
        .render_ownership_line(&set0, &set1)
        .expect("render the named line");
    assert_eq!(
        line,
        "mimo26f-p5a2-ownership detail pool_blocks=8 free=4 reqs=2 req0_slot=0 \
         req0_epoch=0 req0_blocks=0,1 req1_slot=1 req1_epoch=0 req1_blocks=2,3 \
         overlap=0 exhausted=0 reused=0 refused=0",
        "the exact field set and literals"
    );

    // The three-way check on the pool's own line: owned <-> line <-> ref_cnt.
    pool.check_ownership_line(&line)
        .expect("the pool's own line must pass the three-way check");
    // Two renders are byte-identical (the line is derived, not accumulated).
    assert_eq!(
        pool.render_ownership_line(&set0, &set1).expect("render"),
        line,
        "two renders must be byte-identical"
    );

    // Constructive negative 1: a hand-written line that claims req1 holds req0's
    // blocks (a bypass around the pool) must be refused, at the pool's block.
    let bad_overlap = line.replace("req1_blocks=2,3", "req1_blocks=0,1");
    let err1 = pool
        .check_ownership_line(&bad_overlap)
        .expect_err("a hand-written overlap must be refused");
    assert!(
        err1
            .message()
            .contains("ownership: named line disagrees with the pool at block 2"),
        "unexpected refusal: {}",
        err1.message()
    );

    // Constructive negative 2: a line that drops one of req0's blocks must be refused
    // (the check is element-wise in both directions, not a subset test).
    let bad_short = line.replace("req0_blocks=0,1", "req0_blocks=0");
    let err2 = pool
        .check_ownership_line(&bad_short)
        .expect_err("a line that skips a block must be refused");
    assert!(
        err2
            .message()
            .contains("ownership: named line disagrees with the pool at block 1"),
        "unexpected refusal: {}",
        err2.message()
    );

    // Constructive negative 3: a `ref_cnt` that double-counts a block disagrees with
    // `owned`, and the check is over the ingredients (not a re-print of the line).
    let parsed = OwnershipLine::parse(&line).expect("parse the line");
    let mut corrupt = pool.ref_counts().to_vec();
    corrupt[3] = 2;
    let ingredients = OwnershipIngredients {
        blocks: pool.blocks(),
        free: pool.free_queue(),
        ref_cnt: &corrupt,
        owned: pool.owned_slots(),
        line: &parsed,
        exhausted: 0,
        reused: 0,
        refused: 0,
    };
    let err3 = check_ownership_ingredients(&ingredients)
        .expect_err("a double-counted ref_cnt must be refused");
    assert!(
        err3
            .message()
            .contains("ownership: named line disagrees with the pool at block 3"),
        "unexpected refusal: {}",
        err3.message()
    );
    // The true ingredients pass the same check.
    let honest = OwnershipIngredients {
        blocks: pool.blocks(),
        free: pool.free_queue(),
        ref_cnt: pool.ref_counts(),
        owned: pool.owned_slots(),
        line: &parsed,
        exhausted: pool.exhausted(),
        reused: pool.reused(),
        refused: pool.refused(),
    };
    check_ownership_ingredients(&honest).expect("the true ingredients must pass");

    println!(
        "p5a2-ownership OK the_ownership_line_is_the_single_source_of_truth \
         owned_vs_line=exact ref_cnt_vs_owned=exact overlap=0 renders=identical"
    );
}

// ---------------------------------------------------------------------------
// G-P5A2-6
// ---------------------------------------------------------------------------

#[test]
fn p5a2_block_table_grid_matches_the_geometry() {
    let cfg = kv_cfg();
    let g = cfg.geometry(BLOCKS, STRIDE).expect("geometry");
    assert_eq!(
        g.table_bytes(),
        (STRIDE as u64) * (STRIDE as u64) * 4,
        "table_bytes() == stride * stride * 4"
    );
    assert_eq!(g.table_bytes(), 64);
    assert!(
        cfg.blocks_per_request() <= g.table_stride,
        "the request table must fit the stride"
    );
    g.check_table_allocation(g.table_bytes() as usize)
        .expect("the stride-square table holds every request row");

    let mut pool = BlockPool::new(&g).expect("pool");
    let blocks = pool.alloc(3).expect("alloc");
    let set = BlockSet {
        req_slot: 0,
        epoch: 0,
        blocks,
    };
    pool.attach_owned(&set).expect("attach");
    for &p in &set.blocks {
        assert!(p < g.blocks, "block {p} is outside the pool of {}", g.blocks);
    }

    // Constructive negative 1: the old one-row sizing (`table_stride * 4`) cannot hold
    // request 1's row and must be refused (the one-row table sizing regression class).
    let one_row = g.table_stride as usize * 4;
    let err = g
        .check_table_allocation(one_row)
        .expect_err("the old one-row sizing must be refused");
    assert!(
        err.to_string().contains("cannot hold every request's row"),
        "unexpected refusal: {err}"
    );

    // Constructive negative 2: a block id at or above `geom.blocks` is not a live block.
    let mut kvt = KvTables::new(g.blocks, g.table_stride, g.block_tokens).expect("KvTables");
    let oob = kvt
        .attach(&[g.blocks])
        .expect_err("an out-of-range block must be refused");
    assert!(
        oob.to_string().contains("kv: block table entry is not a live block"),
        "unexpected refusal: {oob}"
    );
    let mut pool_oob = BlockPool::new(&g).expect("pool");
    let pool_oob_err = pool_oob
        .attach_owned(&BlockSet {
            req_slot: 0,
            epoch: 0,
            blocks: vec![g.blocks],
        })
        .expect_err("the pool must refuse an out-of-range block");
    assert!(
        pool_oob_err
            .message()
            .contains("kv: block table entry is not a live block"),
        "unexpected refusal: {}",
        pool_oob_err.message()
    );

    // The positive guard the review asked for: the same-request duplicate physical
    // block is refused by the existing kernel-side guard, at `KvTables::attach`.
    kvt.attach(&[3, 1, 7, 2])
        .expect("four distinct physical blocks attach");
    let dup = kvt
        .attach(&[3, 1, 7, 3])
        .expect_err("one physical block twice in one request must be refused");
    assert!(
        dup.to_string()
            .contains("kv: a request may not map one physical block twice"),
        "unexpected refusal: {dup}"
    );
    let mut pool_dup = BlockPool::new(&g).expect("pool");
    pool_dup.alloc(4).expect("alloc four blocks");
    let dup_err = pool_dup
        .attach_owned(&BlockSet {
            req_slot: 0,
            epoch: 0,
            blocks: vec![3, 1, 0, 3],
        })
        .expect_err("the pool must refuse the same duplicate");
    assert!(
        dup_err
            .message()
            .contains("kv: a request may not map one physical block twice"),
        "unexpected refusal: {}",
        dup_err.message()
    );

    // Row reuse (the behaviour change this step lands):
    // a request id is a table row, and `detach` makes its row the next reuse candidate.
    // The device block table only holds `table_stride` request rows, so this is what
    // keeps the ids inside the grid instead of growing a monotonic counter.
    let mut rows = KvTables::new(g.blocks, g.table_stride, g.block_tokens).expect("rows");
    let ids: Vec<u32> = (0..g.table_stride)
        .map(|i| rows.attach(&[i]).expect("a fresh row per request"))
        .collect();
    assert_eq!(ids, vec![0, 1, 2, 3], "fresh rows come in order");
    // Constructive negative 3: with every row taken there is no request id left, and the
    // refusal is the device grid's own contract -- push-only allocation would have handed
    // out row 4, whose window the geometry refuses (the one-row sizing class, one level up).
    assert!(
        g.table_row_window(g.table_stride).is_err(),
        "row {stride} is outside the device table",
        stride = g.table_stride
    );
    let full = rows
        .attach(&[0])
        .expect_err("with every row taken, attach must refuse instead of pushing row 4");
    assert!(
        full.to_string()
            .contains("kv: no request row left in the block table"),
        "unexpected refusal: {full}"
    );
    assert_eq!(rows.table(g.table_stride), None, "no row beyond the grid exists");
    // Detached rows are reused smallest first, and the reused row resolves through the
    // table it just received (not through the previous request's mapping).
    assert_eq!(rows.detach(1).expect("detach row 1"), vec![1]);
    assert_eq!(rows.detach(2).expect("detach row 2"), vec![2]);
    assert_eq!(
        rows.attach(&[2]).expect("reuse the smallest empty row"),
        1
    );
    assert_eq!(rows.attach(&[3]).expect("reuse the next empty row"), 2);
    assert_eq!(rows.physical(1, 0).expect("row 1 resolves"), 2);
    assert_eq!(rows.physical(2, 0).expect("row 2 resolves"), 3);
    // The pool's entry: `attach_owned(slot, blocks)` registers at the pool's slot, which
    // is the table row -- so a pool slot can never silently address another request's
    // row. Cross-request overlap is not judged here (the block-table layer has no request
    // identity); the pool judged it before calling this.
    assert_eq!(rows.detach(1).expect("detach row 1 again"), vec![2]);
    assert_eq!(
        rows.attach_owned(1, &[2]).expect("pool slot 1 registers in row 1"),
        1
    );
    let busy = rows
        .attach_owned(1, &[2])
        .expect_err("a busy row must be refused before the pool's next slot is used");
    assert!(
        busy.to_string()
            .contains("kv: the request row is not free (detach before attach_owned)"),
        "unexpected refusal: {busy}"
    );
    let oob_row = rows
        .attach_owned(g.table_stride, &[0])
        .expect_err("a slot beyond table_stride has no row");
    assert!(
        oob_row.to_string().contains("kv: request out of table range"),
        "unexpected refusal: {oob_row}"
    );
    assert_eq!(rows.detach(3).expect("detach row 3"), vec![3]);
    let dup_owned = rows
        .attach_owned(3, &[3, 3])
        .expect_err("attach_owned keeps the same-request duplicate guard");
    assert!(
        dup_owned
            .to_string()
            .contains("kv: a request may not map one physical block twice"),
        "unexpected refusal: {dup_owned}"
    );

    println!(
        "p5a2-ownership OK block_table_grid_matches_the_geometry \
         table_bytes=64==stride*stride*4 blocks_lt_geom_blocks=yes duplicate=Err"
    );
    println!(
        "p5a2-kvtables-row-reuse OK rows=0,1,2,3 reuse_smallest_first=1,2 \
         no_row_left=Err busy_row=Err oob_row=Err duplicate=Err"
    );
}
