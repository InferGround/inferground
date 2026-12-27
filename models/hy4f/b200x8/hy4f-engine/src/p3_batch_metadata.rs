//! The fixed batches F1, F32 and FX of the batch-invariance design through the capacity
//! path's own builders with `batch_invariant` on: the service's `Ledger` admits (request id,
//! admission sequence, reservation), the request owner's `plan` packs the step
//! (`PackedBatch::build_rank`) in the collective mode `step_mode` picks (every step extends), and
//! `DsaMetadata::build` with the served score budget derives the indexer's view, as
//! `serving_dsa::Runtime::begin` does. A committed prefix advances only through the forward's
//! receipt; here each step's CPU receipt (every sequence's rows written), as the request owner's own
//! tests mint it. No device work.
//!
//! Pinned per step: the byte length and sha256 of the canonical serialization below, plus explicit
//! invariants (rows, positions, causal lengths, selections, page counts). A Python harness or an
//! offline judge that rebuilds these batches must produce the same bytes.
//!
//! Setup: the served `B200X8` defaults with DFly2 off, the configuration these batches were pinned
//! on (rank 0; 32 requests per rank; 4,096 rows per step; a pool of 1,048,576 tokens, 8,192 pages
//! of 128 tokens; a 512 MiB score budget) and the contract's config
//! fixture (context 1,048,576, top-k 2,048, vocabulary 120,832). Requests are admitted in the listed
//! order: the ledger gives the n-th admission on rank 0 the lowest free slot as its request id (so
//! n), the admission sequence 8n, and reserves `serve_scheduler::reservation(prompt, 32)` positions
//! (32 new tokens, no MTP drafts); the pool hands out pages in admission order. A long prompt is
//! prefilled in chunks of 4,096 rows, one request per step, before the pinned step.
//!
//! Batches (P = 2,040: a prompt below top-k whose decode steps cross it):
//! - `f1_prefill`: one request, its prompt of P tokens in one chunk;
//! - `f1_decode_1`, `f1_decode_8`, `f1_decode_32`: its decode row at context P + 1, P + 8 and
//!   P + 32 (positions P, P + 7 and P + 31), each after the decode steps before it;
//! - `f32`: 32 decode requests, request i at context [2,304, 8,192, 32,768, 65,536][i / 8] (its
//!   prompt of context - 1 tokens prefilled first);
//! - `fx_chunk_1`, `fx_chunk_2`: one prompt of 8,192 tokens in two chunks of 4,096 rows;
//! - `fx_mixed`: 16 decode requests (request i at context [2,304, 8,192, 32,768, 65,536][i / 4],
//!   admitted and prefilled first) and the first chunk of an 8,192-token prompt admitted after them:
//!   4,096 - 16 = 4,080 rows (the scheduler packs the decode rows first and fills the step's row
//!   budget with the chunk).
//!
//! Canonical serialization `hy4f-p3-batch-metadata-1` of one step on one rank. Every integer is
//! little-endian; an array is its element count (u32) followed by its elements.
//! 1. The 24 bytes `hy4f-p3-batch-metadata-1` and a newline (0x0a).
//! 2. The collective mode (u8: 0 decode, 1 extend), the rank's decode bucket (u32) and the attention
//!    context bound `decode_context(mode, longest causal length)` (u32; the packed decoder's
//!    `maximum`, 0 for an idle rank).
//! 3. The rank's rows in plan order: their count (u32), then per row the request id, slot,
//!    generation, position, causal length, rank-local token location and arena token location (u32
//!    each) and the selection (u8: 0 all selected, 1 requires the indexer). The MLA owner uploads
//!    the rank-local locations and the positions as i64. Token ids are left out: no metadata
//!    depends on them.
//! 4. The rank's sequences: their count (u32), then per sequence the request id, slot, generation
//!    and prefix length (u32 each), the phase (u8: 0 decode, 1 extend, 2 verify, 3 draft), its first
//!    and end row (u32 each, rank-local) and its draft offset (u32).
//! 5. The indexer's metadata: the i32 arrays cu_query, cu_key, row_starts, row_ends,
//!    causal_lengths, token_to_sequence, page_table_64, sequence_of_row and sequence_pages_64 (all
//!    but cu_query are the uploads of `serving_dsa::Runtime::begin`, in its order), then the page
//!    table stride (u32), the logits stride (u32), the logits chunks (their count u32, then each
//!    chunk's start and end row, u32 each) and the logits storage bytes (their count u32, then u64
//!    each).
use super::{step_mode, Ledger};
use crate::config::Hy4fConfig;
use crate::forward_device::capacity_requests::{Chunk, Commit, PlacementRows, PrefixCommit, Requests};
use crate::serve_launch::{Defaults, B200X8_RESIDENT_TOKENS, CHUNK_ROWS};
/// `serve_launch::B200X8` with DFly2 off (`serve_launch::with_dfly`): 4,096 rows per step and the
/// full pool.
const B200X8: Defaults = Defaults {
    chunk_rows: CHUNK_ROWS,
    resident_tokens: B200X8_RESIDENT_TOKENS,
    mtp_drafts: 0,
    dfly: false,
    ..crate::serve_launch::B200X8
};
use crate::serve_scheduler::{reservation, Phase};
use crate::serving_batch::{
    decode_context, BatchLimits, CollectiveMode, DsaMetadata, PackedBatch, RequestPhase, SparseSelection,
    MAX_DECODE_ROWS,
};

const RANK: u8 = 0;
/// The receipts' runtime owner (the forward's runtime id in serving; any nonzero id here).
const OWNER: u64 = 1;
const NEW_TOKENS: u32 = 32;
const F1_PROMPT: u32 = 2040;
const CONTEXTS: [u32; 4] = [2304, 8192, 32768, 65536];
const FX_PROMPT: u32 = 8192;
const FX_DECODES: usize = 16;
const TOP_K: u32 = crate::hy4f_contract::INDEX_TOPK;
const TAG: &[u8; 25] = b"hy4f-p3-batch-metadata-1\n";

/// Per pinned step: its name, the canonical serialization's byte length and its sha256.
const PINNED: [(&str, usize, &str); 8] = [
    ("f1_prefill", 100387, "6ce2d05cc2976b4a4ba6338157e99d6e0c7df2270a057ee95d61619ddd482b81"),
    ("f1_decode_1", 460, "8e43449986b717e0234e81c41848436a72ece679234afe88a3f07085f133ddf8"),
    ("f1_decode_8", 460, "4670bb11589bb57d577f5b6c9ec4a806ac41bdbfc6d825beadad1b9e17e5b946"),
    ("f1_decode_32", 468, "5f7681a528dedc938714e4b1bbbcf3836ed69bdc6df142f200510aa59a63373f"),
    ("f32", 265014, "222893c054dc7aace5876a7ccd7ab6040d9f9ddf7bce57644082b6bbdf777bd1"),
    ("fx_chunk_1", 201419, "5c6cad647521da62ecae5c4cb42142298e0cac6d43a8a65db469667f337d8a90"),
    ("fx_chunk_2", 201931, "4981f6a5f07d1d198fd3b944053c9af65858e5810a9b0004aa066fe9647130c6"),
    ("fx_mixed", 340923, "68617cddd87878786bf5684f90ee735afb450b8ed0de0d84275d64e85049fdce"),
];

type Plan<'a> = PackedBatch<'a, PlacementRows>;
type Dsa<'p, 'a> = DsaMetadata<'p, 'a, PlacementRows>;

/// The token at a prompt position (any id below the vocabulary; `shift` gives another prompt of
/// the same shape).
fn token(key: u64, position: u32, shift: u32) -> u32 {
    let vocab = crate::hy4f_contract::VOCAB as u64;
    ((u64::from(position) * 7919 + key * 104_729 + u64::from(shift)) % vocab) as u32
}

fn prompt(key: u64, len: u32, shift: u32) -> Vec<u32> {
    (0..len).map(|position| token(key, position, shift)).collect()
}

/// One rank's request owner and ledger, as the service holds them, and the receipts' step epoch.
struct Rank {
    requests: Requests,
    ledger: Ledger,
    epoch: u64,
}

impl Rank {
    fn new() -> Self {
        let config = Hy4fConfig::from_json(include_bytes!("../tests/fixtures/hy4f_text_config.json")).unwrap();
        crate::hy4f_contract::check(&config).unwrap();
        let limits = BatchLimits::from_config(&config, B200X8.active_per_rank, B200X8.chunk_rows).unwrap();
        let mut requests = Requests::new(RANK, B200X8.resident_tokens, limits).unwrap();
        requests.bind_runtime(OWNER).unwrap();
        Self { requests, ledger: Ledger::new(RANK, B200X8.active_per_rank), epoch: 0 }
    }

    /// Admit `key` with a prompt of `prompt` tokens as the service does; its request id.
    fn admit(&mut self, key: u64, prompt: u32) -> u32 {
        let reserved = u32::try_from(reservation(prompt as usize, NEW_TOKENS)).unwrap();
        self.ledger.admit(&mut self.requests, key, reserved).unwrap();
        self.ledger.id(key).unwrap()
    }

    /// The step's plan in `step_mode`'s collective mode with `batch_invariant` on (not wide),
    /// and its canonical serialization after `check` saw it.
    fn view(&self, chunks: &[Chunk<'_>], phase: Phase, check: impl FnOnce(&Plan<'_>, &Dsa<'_, '_>)) -> (Vec<u8>, Vec<PrefixCommit>) {
        let plan = self.requests.plan(chunks, step_mode(phase, false, true)).unwrap();
        let dsa = DsaMetadata::build(&plan, RANK, B200X8.score_bytes).unwrap();
        check(&plan, &dsa);
        let receipt = plan
            .sequences()
            .iter()
            .map(|s| PrefixCommit {
                request_id: s.request_id,
                slot: s.slot,
                generation: s.epoch,
                start: s.prefix_len,
                end: s.prefix_len + u32::try_from(s.rows.len()).unwrap(),
            })
            .collect();
        let bytes = canonical(&plan, &dsa);
        assert_eq!(bytes.len(), documented_len(&plan, &dsa), "the bytes follow the documented layout");
        (bytes, receipt)
    }

    /// One step: its canonical bytes, then the forward's receipt (each sequence's rows written).
    fn step(&mut self, chunks: &[Chunk<'_>], phase: Phase, check: impl FnOnce(&Plan<'_>, &Dsa<'_, '_>)) -> Vec<u8> {
        let (bytes, prefixes) = self.view(chunks, phase, check);
        self.epoch += 1;
        let (arena, ownership) = self.requests.identity();
        self.requests.commit(Commit { owner: OWNER, epoch: self.epoch, arena, ownership, prefixes }).unwrap();
        bytes
    }

    /// Prefill request `id`'s prompt of `len` tokens in chunks of the step's row budget.
    fn prefill(&mut self, key: u64, id: u32, len: u32) {
        let tokens = prompt(key, len, 0);
        for chunk in tokens.chunks(B200X8.chunk_rows as usize) {
            self.step(&[Chunk { request_id: id, tokens: chunk, phase: RequestPhase::Extend }], Phase::Extend, |_, _| {});
        }
        assert_eq!(self.requests.prefix(id).unwrap(), len);
    }
}

fn put(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_len(out: &mut Vec<u8>, value: usize) {
    put(out, u32::try_from(value).unwrap());
}

fn put_array(out: &mut Vec<u8>, values: &[i32]) {
    put_len(out, values.len());
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

/// The canonical serialization of rank 0's part of `plan` (the module documentation's format).
fn canonical(plan: &Plan<'_>, dsa: &Dsa<'_, '_>) -> Vec<u8> {
    let rank = usize::from(RANK);
    let local = plan.rank_rows()[rank].clone();
    let rows = &plan.rows()[local.clone()];
    let mut out = TAG.to_vec();
    out.push(match plan.mode() {
        CollectiveMode::Decode => 0,
        CollectiveMode::Extend => 1,
    });
    put(&mut out, plan.decode_buckets()[rank]);
    put(&mut out, decode_context(plan.mode(), rows.iter().map(|row| row.causal_len).max().unwrap_or(0)));
    put_len(&mut out, rows.len());
    for row in rows {
        for value in [
            row.request_id,
            row.slot,
            row.epoch,
            row.position,
            row.causal_len,
            row.local_token_location,
            row.arena_token_location,
        ] {
            put(&mut out, value);
        }
        out.push(match row.selection {
            SparseSelection::AllSelected => 0,
            SparseSelection::RequiresIndexer => 1,
        });
    }
    let sequences = &plan.sequences()[plan.rank_sequences()[rank].clone()];
    put_len(&mut out, sequences.len());
    for sequence in sequences {
        for value in [sequence.request_id, sequence.slot, sequence.epoch, sequence.prefix_len] {
            put(&mut out, value);
        }
        out.push(match sequence.phase {
            RequestPhase::Decode => 0,
            RequestPhase::Extend => 1,
            RequestPhase::Verify => 2,
            RequestPhase::Draft => 3,
            RequestPhase::DraftBlock => 4,
        });
        put_len(&mut out, sequence.rows.start - local.start);
        put_len(&mut out, sequence.rows.end - local.start);
        put(&mut out, sequence.draft_offset);
    }
    for values in [
        dsa.cu_query(),
        dsa.cu_key(),
        dsa.row_starts(),
        dsa.row_ends(),
        dsa.causal_lengths(),
        dsa.token_to_sequence(),
        dsa.page_table_64(),
        dsa.sequence_of_row(),
        dsa.sequence_pages_64(),
    ] {
        put_array(&mut out, values);
    }
    put_len(&mut out, dsa.page_table_stride());
    put(&mut out, dsa.logits_stride());
    put_len(&mut out, dsa.logits_chunks().len());
    for chunk in dsa.logits_chunks() {
        put_len(&mut out, chunk.start);
        put_len(&mut out, chunk.end);
    }
    put_len(&mut out, dsa.logits_storage_bytes().len());
    for bytes in dsa.logits_storage_bytes() {
        out.extend_from_slice(&bytes.to_le_bytes());
    }
    out
}

/// The serialization's length by the documented layout, counted apart from `canonical`: 24 tag
/// bytes, 9 bytes of mode, bucket and bound, 29 bytes per row and per sequence after their counts,
/// the arrays, the two strides, 8 bytes per logits chunk and per storage size after their counts.
fn documented_len(plan: &Plan<'_>, dsa: &Dsa<'_, '_>) -> usize {
    let rank = usize::from(RANK);
    let arrays = [
        dsa.cu_query(),
        dsa.cu_key(),
        dsa.row_starts(),
        dsa.row_ends(),
        dsa.causal_lengths(),
        dsa.token_to_sequence(),
        dsa.page_table_64(),
        dsa.sequence_of_row(),
        dsa.sequence_pages_64(),
    ];
    TAG.len() + 9
        + 4
        + 29 * plan.rank_rows()[rank].len()
        + 4
        + 29 * plan.rank_sequences()[rank].len()
        + arrays.iter().map(|values| 4 + 4 * values.len()).sum::<usize>()
        + 8
        + 4
        + 8 * dsa.logits_chunks().len()
        + 4
        + 8 * dsa.logits_storage_bytes().len()
}

/// The 64-token pages of the indexer's unit `unit`: its row of the page table holds that many
/// physical pages first, then only the padding -1.
fn pages(dsa: &Dsa<'_, '_>, unit: usize) -> usize {
    let stride = dsa.page_table_stride();
    let row = &dsa.page_table_64()[unit * stride..(unit + 1) * stride];
    let valid = row.iter().take_while(|&&page| page >= 0).count();
    assert!(row[valid..].iter().all(|&page| page == -1), "unit {unit}: padding after the pages");
    valid
}

/// A decode chunk of request `id`: its one input token.
fn decode(id: u32, tokens: &[u32; 1]) -> Chunk<'_> {
    Chunk { request_id: id, tokens, phase: RequestPhase::Decode }
}

/// What every pinned step holds: the extend mode (`batch_invariant`), each row's causal length its
/// position plus one and its selection by top-k, the rows within the pool and the context, the
/// sequences tiling the rows, the indexer's offsets the prefix sums of the rows and of each
/// sequence's context, each unit's pages exactly its context's (then the padding -1), and every
/// row's KV slot the page view's address of its own last key.
fn check_common(plan: &Plan<'_>, dsa: &Dsa<'_, '_>) {
    assert_eq!(plan.mode(), CollectiveMode::Extend, "batch_invariant: every step extends");
    assert_eq!(plan.decode_buckets()[usize::from(RANK)], 0);
    let rows = plan.rows();
    assert_eq!(plan.rank_rows()[usize::from(RANK)], 0..rows.len());
    for row in rows {
        assert_eq!(row.causal_len, row.position + 1);
        assert!(row.local_token_location < B200X8.resident_tokens);
        assert!(row.causal_len <= crate::hy4f_contract::MAX_POSITIONS);
        let all = row.causal_len <= TOP_K;
        assert_eq!(row.selection == SparseSelection::AllSelected, all, "position {}", row.position);
    }
    let sequences = plan.sequences();
    let mut cu_query = vec![0];
    let mut cu_key = vec![0];
    let mut stride = 0;
    for (unit, sequence) in sequences.iter().enumerate() {
        assert_eq!(sequence.rows.start, *cu_query.last().unwrap() as usize, "the sequences tile the rows");
        let context = rows[sequence.rows.end - 1].causal_len;
        assert_eq!(context, sequence.prefix_len + u32::try_from(sequence.rows.len()).unwrap());
        cu_query.push(i32::try_from(sequence.rows.end).unwrap());
        cu_key.push(cu_key.last().unwrap() + i32::try_from(context).unwrap());
        assert_eq!(pages(dsa, unit), context.div_ceil(64) as usize, "unit {unit}");
        stride = stride.max(context.div_ceil(64) as usize);
    }
    assert_eq!(*cu_query.last().unwrap() as usize, rows.len());
    assert_eq!((dsa.cu_query(), dsa.cu_key(), dsa.page_table_stride()), (&cu_query[..], &cu_key[..], stride));
    assert!(sequences.len() <= MAX_DECODE_ROWS, "the DSA unit bound");
    assert!(*cu_key.last().unwrap() as u32 <= B200X8.resident_tokens, "an extend step gathers within the pool");
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(dsa.row_ends()[index] - dsa.row_starts()[index], i32::try_from(row.causal_len).unwrap());
        let last = dsa.row_ends()[index] - 1;
        assert_eq!(dsa.local_cache_token_for_ragged_column(index, last).unwrap(), row.local_token_location);
    }
}

/// The plan's rows as (request id, position, causal length).
fn shape(plan: &Plan<'_>) -> Vec<(u32, u32, u32)> {
    plan.rows().iter().map(|row| (row.request_id, row.position, row.causal_len)).collect()
}

#[test]
fn the_p3_fixed_batches_build_the_pinned_metadata() {
    let mut steps: Vec<(String, Vec<u8>)> = Vec::new();

    // F1: the prefill of P tokens, then the decode steps; contexts P + 1, P + 8 and P + 32 pinned.
    let mut rank = Rank::new();
    let id = rank.admit(1, F1_PROMPT);
    assert_eq!(id, 0, "the first admission takes slot 0");
    let tokens = prompt(1, F1_PROMPT, 0);
    let bytes = rank.step(&[Chunk { request_id: id, tokens: &tokens, phase: RequestPhase::Extend }], Phase::Extend, |plan, dsa| {
        check_common(plan, dsa);
        let want: Vec<_> = (0..F1_PROMPT).map(|position| (id, position, position + 1)).collect();
        assert_eq!(shape(plan), want);
        assert_eq!((dsa.page_table_stride(), pages(dsa, 0)), (32, 32), "2,040 keys on 32 pages of 64");
        assert!(plan.rows().iter().all(|row| row.selection == SparseSelection::AllSelected));
    });
    steps.push(("f1_prefill".into(), bytes));
    for k in 1..=NEW_TOKENS {
        let next = [token(1, F1_PROMPT + k - 1, 0)];
        let bytes = rank.step(&[Chunk { request_id: id, tokens: &next, phase: RequestPhase::Decode }], Phase::Decode, |plan, dsa| {
            check_common(plan, dsa);
            let context = F1_PROMPT + k;
            assert_eq!(shape(plan), [(id, context - 1, context)]);
            assert_eq!(pages(dsa, 0), context.div_ceil(64) as usize);
        });
        if matches!(k, 1 | 8 | 32) {
            steps.push((format!("f1_decode_{k}"), bytes));
        }
    }

    // F32: 32 decode rows, eight at each context, in slot order.
    let mut rank = Rank::new();
    let ids: Vec<u32> = (0..32).map(|i| rank.admit(100 + i as u64, CONTEXTS[i / 8] - 1)).collect();
    assert_eq!(ids, (0..32).collect::<Vec<u32>>());
    for (i, &id) in ids.iter().enumerate() {
        rank.prefill(100 + i as u64, id, CONTEXTS[i / 8] - 1);
    }
    let next: Vec<[u32; 1]> = ids.iter().map(|&id| [token(100 + u64::from(id), CONTEXTS[id as usize / 8] - 1, 0)]).collect();
    // The same requests listed in reverse with other tokens: the same metadata.
    let other: Vec<[u32; 1]> = next.iter().map(|&[t]| [(t + 1) % crate::hy4f_contract::VOCAB as u32]).collect();
    let reversed: Vec<Chunk<'_>> = ids.iter().zip(&other).rev().map(|(&id, t)| decode(id, t)).collect();
    let (alternative, _) = rank.view(&reversed, Phase::Decode, |_, _| {});
    let chunks: Vec<Chunk<'_>> = ids.iter().zip(&next).map(|(&id, t)| decode(id, t)).collect();
    let bytes = rank.step(&chunks, Phase::Decode, |plan, dsa| {
        check_common(plan, dsa);
        let want: Vec<_> = ids.iter().map(|&id| (id, CONTEXTS[id as usize / 8] - 1, CONTEXTS[id as usize / 8])).collect();
        assert_eq!(shape(plan), want);
        assert!(plan.rows().iter().all(|row| row.selection == SparseSelection::RequiresIndexer));
        assert_eq!(dsa.page_table_stride(), 1024, "65,536 keys on 1,024 pages of 64");
        for (unit, &id) in ids.iter().enumerate() {
            assert_eq!(pages(dsa, unit), [36, 128, 512, 1024][id as usize / 8]);
        }
        assert_eq!(*dsa.cu_key().last().unwrap(), 8 * (2304 + 8192 + 32768 + 65536));
    });
    assert_eq!(alternative, bytes, "request order and token ids do not change the metadata");
    steps.push(("f32".into(), bytes));

    // FX: an 8K prompt in two chunks of 4,096 rows.
    let mut rank = Rank::new();
    let id = rank.admit(200, FX_PROMPT);
    let tokens = prompt(200, FX_PROMPT, 0);
    let (first, second) = tokens.split_at(B200X8.chunk_rows as usize);
    let other = prompt(200, FX_PROMPT, 1);
    let (alternative, _) = rank.view(&[Chunk { request_id: id, tokens: &other[..first.len()], phase: RequestPhase::Extend }], Phase::Extend, |_, _| {});
    for (index, chunk) in [first, second].into_iter().enumerate() {
        let start = index as u32 * 4096;
        let bytes = rank.step(&[Chunk { request_id: id, tokens: chunk, phase: RequestPhase::Extend }], Phase::Extend, |plan, dsa| {
            check_common(plan, dsa);
            let want: Vec<_> = (start..start + 4096).map(|position| (id, position, position + 1)).collect();
            assert_eq!(shape(plan), want);
            assert_eq!(pages(dsa, 0), (start as usize + 4096) / 64);
            let all = plan.rows().iter().filter(|row| row.selection == SparseSelection::AllSelected).count();
            assert_eq!(all, if index == 0 { 2048 } else { 0 }, "the first 2,048 keys are all selected");
        });
        if index == 0 {
            assert_eq!(alternative, bytes, "token ids do not change the metadata");
        }
        steps.push((format!("fx_chunk_{}", index + 1), bytes));
    }

    // FX mixed: 16 decode rows (slots 0..16) and the first 4,080 rows of a new 8K prompt (slot 16).
    let mut rank = Rank::new();
    let decoders: Vec<u32> = (0..FX_DECODES).map(|i| rank.admit(300 + i as u64, CONTEXTS[i / 4] - 1)).collect();
    for (i, &id) in decoders.iter().enumerate() {
        rank.prefill(300 + i as u64, id, CONTEXTS[i / 4] - 1);
    }
    let id = rank.admit(400, FX_PROMPT);
    assert_eq!(id, FX_DECODES as u32);
    let next: Vec<[u32; 1]> = decoders.iter().map(|&id| [token(300 + u64::from(id), 0, 7)]).collect();
    let tokens = prompt(400, FX_PROMPT, 0);
    let budget = B200X8.chunk_rows as usize - FX_DECODES;
    let mut chunks: Vec<Chunk<'_>> = decoders.iter().zip(&next).map(|(&id, t)| decode(id, t)).collect();
    chunks.push(Chunk { request_id: id, tokens: &tokens[..budget], phase: RequestPhase::Extend });
    let bytes = rank.step(&chunks, Phase::Extend, |plan, dsa| {
        check_common(plan, dsa);
        let mut want: Vec<_> = decoders.iter().map(|&id| (id, CONTEXTS[id as usize / 4] - 1, CONTEXTS[id as usize / 4])).collect();
        want.extend((0..budget as u32).map(|position| (id, position, position + 1)));
        assert_eq!(shape(plan), want);
        assert_eq!(plan.rows().len(), B200X8.chunk_rows as usize);
        assert_eq!(plan.sequences().len(), FX_DECODES + 1);
        assert_eq!(dsa.page_table_stride(), 1024);
        assert_eq!(pages(dsa, FX_DECODES), budget.div_ceil(64));
        assert_eq!(*dsa.cu_key().last().unwrap(), 4 * (2304 + 8192 + 32768 + 65536) + 4080);
    });
    steps.push(("fx_mixed".into(), bytes));

    let got: Vec<(String, usize, String)> =
        steps.iter().map(|(name, bytes)| (name.clone(), bytes.len(), crate::mtp_head::sha256_hex(bytes))).collect();
    let want: Vec<(String, usize, String)> =
        PINNED.iter().map(|&(name, len, sha)| (name.to_string(), len, sha.to_string())).collect();
    if got != want {
        for (name, len, sha) in &got {
            eprintln!("    (\"{name}\", {len}, \"{sha}\"),");
        }
    }
    assert_eq!(got, want, "the canonical serializations changed: the lines above are the new pins");
}
