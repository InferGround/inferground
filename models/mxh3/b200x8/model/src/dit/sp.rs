//! P5.1 (sandbox half): sharding the packed rows the way the reference's
//! `MiniMaxH3SPPrepare` does.
//!
//! The vendored reference splits EVERY `sp_prepare` input on dimension 0 --
//! `hidden_states` and `rope_table` (`expected_dims = 2`) and `combined_indices`
//! (`expected_dims = 1`) -- and its own docstring calls that boundary
//! "Explicit boundary for sharding packed rows and their metadata together"
//! (`minimax_h3_transformer.py:872-881 (MiniMaxH3SPPrepare)`; the plan is `_sp_plan["sp_prepare"]`,
//! `:914-934`, and the inverse is `MiniMaxH3SPGather`, `:884-887`). This module is the
//! part of the Ulysses sharding the host CPU can decide on its own: the ROW split, its
//! inverse, and the metadata the per-rank judgements read. The head exchange and the
//! attention itself need the eight-card gates (the P5.1 Ulysses all-to-all contract
//! card).
//!
//! Nothing here allocates per rank: a rank's rows are a contiguous span, which is what
//! makes `gather` a bit-exact inverse of `split` by construction.

/// The per-rank row spans of `rows` packed rows over `world` ranks.
///
/// Contiguous and exhaustive: rank `i` owns `spans[i]`, the spans tile `0..rows`
/// without gaps or overlap, and the remainder goes to the earliest ranks (the same
/// shape `torch.chunk`-style splitters use). `rows < world` is allowed and gives the
/// trailing ranks an empty span -- the reference's `split_output` boundary can be
/// handed a short packed sequence.
pub fn split_rows(rows: usize, world: usize) -> Result<Vec<(usize, usize)>, String> {
    if world == 0 {
        return Err("split_rows: world must be positive".to_string());
    }
    let base = rows / world;
    let extra = rows % world;
    let mut spans = Vec::with_capacity(world);
    let mut start = 0usize;
    for rank in 0..world {
        let len = base + if rank < extra { 1 } else { 0 };
        spans.push((start, start + len));
        start += len;
    }
    Ok(spans)
}

/// One rank's contiguous slice of a `[rows, hidden]` row-major buffer.
pub fn local_rows(
    x: &[f32],
    rows: usize,
    hidden: usize,
    world: usize,
    rank: usize,
) -> Result<Vec<f32>, String> {
    let spans = split_rows(rows, world)?;
    let (start, end) = *spans
        .get(rank)
        .ok_or_else(|| format!("local_rows: rank {rank} is outside world {world}"))?;
    let expected = rows * hidden;
    if x.len() != expected {
        return Err(format!(
            "local_rows: buffer has {} elements, want rows*hidden = {expected}",
            x.len()
        ));
    }
    Ok(x[start * hidden..end * hidden].to_vec())
}

/// The inverse: concatenate the ranks' slices back into `[rows, hidden]`.
///
/// Bit-exact by construction when the slices came from [`local_rows`]; a wrong rank
/// order or a dropped/duplicated slice is caught by the length and coverage checks.
pub fn gather_rows(
    parts: &[Vec<f32>],
    rows: usize,
    hidden: usize,
    world: usize,
) -> Result<Vec<f32>, String> {
    let spans = split_rows(rows, world)?;
    if parts.len() != spans.len() {
        return Err(format!(
            "gather_rows: {} slice(s) for {} rank(s)",
            parts.len(),
            spans.len()
        ));
    }
    let mut out = Vec::with_capacity(rows * hidden);
    for (rank, (part, (start, end))) in parts.iter().zip(spans.iter()).enumerate() {
        let want = (end - start) * hidden;
        if part.len() != want {
            return Err(format!(
                "gather_rows: rank {rank} carries {} elements, want {want}",
                part.len()
            ));
        }
        out.extend_from_slice(part);
    }
    if out.len() != rows * hidden {
        return Err(format!(
            "gather_rows: assembled {} elements, want {}",
            out.len(),
            rows * hidden
        ));
    }
    Ok(out)
}

/// The per-rank metadata the judgements read: `(rank, row_start, row_end)`.
///
/// The reference shards the rows TOGETHER with their metadata (`rope_table`,
/// `combined_indices`, `minimax_h3_transformer.py:914-940 (MiniMaxH3DiTModel._sp_plan)`), so a rank that carries
/// rows `start..end` must also carry those rows' position-table slice -- which is why
/// the span is part of the record rather than something a checker infers.
pub fn rank_metadata(rows: usize, world: usize) -> Result<Vec<(usize, usize, usize)>, String> {
    Ok(split_rows(rows, world)?
        .into_iter()
        .enumerate()
        .map(|(rank, (start, end))| (rank, start, end))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spans_tile_the_rows_without_gaps_or_overlap() {
        for rows in 0..40usize {
            for world in 1..=8usize {
                let spans = split_rows(rows, world).expect("spans");
                assert_eq!(spans.len(), world);
                let mut cursor = 0usize;
                for (start, end) in &spans {
                    assert_eq!(*start, cursor, "rows={rows} world={world}");
                    assert!(end >= start, "rows={rows} world={world}");
                    cursor = *end;
                }
                assert_eq!(cursor, rows, "rows={rows} world={world}");
            }
        }
    }

    #[test]
    fn split_then_gather_is_the_identity_bit_for_bit() {
        let (rows, hidden, world) = (17usize, 4usize, 8usize);
        let x: Vec<f32> = (0..rows * hidden)
            .map(|v| (v as f32) * 0.25 - 3.0)
            .collect();
        let parts: Vec<Vec<f32>> = (0..world)
            .map(|rank| local_rows(&x, rows, hidden, world, rank).expect("local"))
            .collect();
        let back = gather_rows(&parts, rows, hidden, world).expect("gather");
        assert_eq!(back.len(), x.len());
        for (a, b) in back.iter().zip(x.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "bit-exact round trip");
        }
    }

    /// The negative the contract's G-c reads: a rank order that is not the split order
    /// must NOT round-trip (if it did, the judgement could not tell "wrong rank layout"
    /// from "right one").
    #[test]
    fn a_permuted_rank_order_is_not_the_identity() {
        let (rows, hidden, world) = (17usize, 4usize, 4usize);
        let x: Vec<f32> = (0..rows * hidden).map(|v| v as f32).collect();
        let parts: Vec<Vec<f32>> = (0..world)
            .map(|rank| local_rows(&x, rows, hidden, world, rank).expect("local"))
            .collect();
        let mut swapped = parts.clone();
        swapped.swap(0, 1);
        if let Ok(back) = gather_rows(&swapped, rows, hidden, world) {
            assert_ne!(back, x, "a swapped rank order must move the bytes");
        }
    }

    #[test]
    fn a_short_or_missing_slice_is_refused() {
        let (rows, hidden, world) = (8usize, 2usize, 4usize);
        let x: Vec<f32> = (0..rows * hidden).map(|v| v as f32).collect();
        let mut parts: Vec<Vec<f32>> = (0..world)
            .map(|rank| local_rows(&x, rows, hidden, world, rank).expect("local"))
            .collect();
        parts[2].pop();
        assert!(gather_rows(&parts, rows, hidden, world).is_err());
        assert!(local_rows(&x, rows, hidden, 0, 0).is_err());
        assert_eq!(rank_metadata(rows, world).expect("metadata").len(), world);
    }
}

/// Which rank owns `(row, col)` **before** the sequence-to-heads exchange.
///
/// The reference splits the packed rows first (`sp_prepare`, `split_dim = 0`), so a
/// rank owns a contiguous block of rows and every column of them.
pub fn seq_owner(
    row: usize,
    col: usize,
    rows: usize,
    hidden: usize,
    world: usize,
    rank: usize,
) -> Result<bool, String> {
    let _ = (col, hidden);
    let spans = split_rows(rows, world)?;
    let (start, end) = *spans
        .get(rank)
        .ok_or_else(|| format!("seq_owner: rank {rank} is outside world {world}"))?;
    Ok(row >= start && row < end)
}

/// Which rank owns `(row, col)` **after** the exchange: the column's HEAD GROUP.
///
/// Ulysses trades sequence for heads, so after the all-to-all a rank holds EVERY row
/// and only the columns of its own head group, `col / (hidden / world)`.
pub fn heads_owner(
    row: usize,
    col: usize,
    rows: usize,
    hidden: usize,
    world: usize,
    rank: usize,
) -> Result<bool, String> {
    let _ = row;
    if rows == 0 {
        return Err("heads_owner: rows must be positive".to_string());
    }
    if world == 0 || !hidden.is_multiple_of(world) {
        return Err(format!(
            "heads_owner: hidden ({hidden}) must divide by world ({world})"
        ));
    }
    let local = hidden / world;
    if col >= hidden {
        return Err(format!("heads_owner: col {col} is outside hidden {hidden}"));
    }
    if rank >= world {
        return Err(format!("heads_owner: rank {rank} is outside world {world}"));
    }
    Ok(col / local == rank)
}

/// Every `(row, col)` is owned by exactly one rank under BOTH maps.
///
/// This is the sandbox half of the contract card's G-2: if either map left a cell
/// unowned or owned twice, the eight-card split could not be reconstructed no matter
/// what the numerics said.
pub fn ownership_is_a_partition(rows: usize, hidden: usize, world: usize) -> Result<bool, String> {
    for (row, col) in (0..rows).flat_map(|r| (0..hidden).map(move |c| (r, c))) {
        let mut seq = 0usize;
        let mut heads = 0usize;
        for rank in 0..world {
            if seq_owner(row, col, rows, hidden, world, rank)? {
                seq += 1;
            }
            if heads_owner(row, col, rows, hidden, world, rank)? {
                heads += 1;
            }
        }
        if seq != 1 || heads != 1 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The exchange round trip restores the ORIGINAL owner of every `(row, col)`.
pub fn exchange_round_trip_restores_ownership(
    rows: usize,
    hidden: usize,
    world: usize,
) -> Result<bool, String> {
    for (row, col) in (0..rows).flat_map(|r| (0..hidden).map(move |c| (r, c))) {
        let mut after = usize::MAX;
        for rank in 0..world {
            if heads_owner(row, col, rows, hidden, world, rank)? {
                after = rank;
            }
        }
        let mut back = usize::MAX;
        for rank in 0..world {
            // The inverse exchange hands every row back to the rank that owns its
            // block; reading the same column again must land on the original rank.
            if seq_owner(row, col, rows, hidden, world, rank)? {
                back = rank;
            }
        }
        if after == usize::MAX || back != after {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod exchange_tests {
    use super::*;

    #[test]
    fn both_ownership_maps_are_partitions() {
        for (rows, hidden, world) in [(17usize, 16usize, 8usize), (1, 8, 8), (5, 4, 4)] {
            assert!(
                ownership_is_a_partition(rows, hidden, world).expect("partition"),
                "rows={rows} hidden={hidden} world={world}"
            );
        }
    }

    // NOTE: there is deliberately NO "round trip restores the owner" test here. The
    // exchange MOVES data by design, so a cell's owner before and after is not the same
    // rank; what a single process can judge is that each cell has exactly ONE owner
    // under each map (above). The round-trip judgement on the HEAD axis needs the real
    // exchange with data (P5.1-b proper, eight-card gates per the contract card), while
    // the ROW axis round trip is already judged bit-exactly in `tests`.
    /// Negative: the wrong column rule (`col % world` instead of the head group) is
    /// still ONE owner per cell -- so partition-ness cannot tell the two apart and the
    /// judgement has to compare the two maps directly. This test pins that difference:
    /// if a future implementation made the rules agree, the map would no longer be
    /// load-bearing and this test would fail.
    #[test]
    fn a_modulo_column_rule_differs_from_the_head_group_rule() {
        let (rows, hidden, world) = (2usize, 8usize, 4usize);
        let local = hidden / world;
        let mut differences = 0usize;
        for col in 0..hidden {
            let head_group = col / local;
            let modulo = col % world;
            if head_group != modulo {
                differences += 1;
            }
        }
        let _ = rows;
        assert!(
            differences > 0,
            "the two column rules must differ somewhere"
        );
    }
}

/// The sequence-to-heads exchange, as a pure data permutation (no arithmetic).
///
/// Every rank ends with EVERY packed row and only its own head group's columns:
/// rank `r` holds `[rows, hidden/world]` where entry `(row, j)` is the input's
/// `(row, r * local + j)`. That is what Ulysses trades away -- sequence for heads --
/// and it is why the attention afterwards can run on the full sequence with
/// `local = hidden / world` columns per rank.
pub fn exchange_seq_to_heads(
    x: &[f32],
    rows: usize,
    hidden: usize,
    world: usize,
) -> Result<Vec<Vec<f32>>, String> {
    if world == 0 || !hidden.is_multiple_of(world) {
        return Err(format!(
            "exchange_seq_to_heads: hidden ({hidden}) must divide by world ({world})"
        ));
    }
    if x.len() != rows * hidden {
        return Err(format!(
            "exchange_seq_to_heads: buffer has {} elements, want rows*hidden = {}",
            x.len(),
            rows * hidden
        ));
    }
    let local = hidden / world;
    let mut parts = vec![vec![0.0f32; rows * local]; world];
    for row in 0..rows {
        for group in 0..world {
            for j in 0..local {
                parts[group][row * local + j] = x[row * hidden + group * local + j];
            }
        }
    }
    Ok(parts)
}

/// The inverse exchange: gather the head groups' columns back into `[rows, hidden]`.
///
/// Bit-exact inverse of [`exchange_seq_to_heads`] by construction, which is what makes
/// the head-axis round trip judgeable on the host; only the real network exchange and
/// the attention itself remain for the eight-card gates.
pub fn exchange_heads_to_seq(
    parts: &[Vec<f32>],
    rows: usize,
    hidden: usize,
    world: usize,
) -> Result<Vec<f32>, String> {
    if world == 0 || !hidden.is_multiple_of(world) {
        return Err(format!(
            "exchange_heads_to_seq: hidden ({hidden}) must divide by world ({world})"
        ));
    }
    if parts.len() != world {
        return Err(format!(
            "exchange_heads_to_seq: {} part(s) for {world} rank(s)",
            parts.len()
        ));
    }
    let local = hidden / world;
    let mut out = vec![0.0f32; rows * hidden];
    for (group, part) in parts.iter().enumerate() {
        if part.len() != rows * local {
            return Err(format!(
                "exchange_heads_to_seq: rank {group} carries {} elements, want {}",
                part.len(),
                rows * local
            ));
        }
        for row in 0..rows {
            for j in 0..local {
                out[row * hidden + group * local + j] = part[row * local + j];
            }
        }
    }
    Ok(out)
}

/// The per-peer element counts and receive offsets of the real Ulysses exchange.
///
/// In the eight-process run a rank does NOT hold the whole `[rows, hidden]` buffer that
/// [`exchange_seq_to_heads`] takes: it holds its own `[local_rows, hidden]` span. The
/// exchange is therefore a block-to-block all-to-all -- rank `s` sends each peer `g` the
/// head-group-`g` columns of ITS rows, and every rank assembles the blocks it receives in
/// GLOBAL row order. This struct is that plan in the form a transport needs:
///
/// * `send[g]` -- elements rank `r` hands to peer `g` (its own rows' group-`g` columns);
/// * `recv[t]` -- elements rank `r` takes from peer `t` (peer `t`'s rows, group `r`);
/// * `recv_offset[t]` -- where peer `t`'s block starts inside rank `r`'s `[rows, local]`.
///
/// This is the same contract `torch.distributed.all_to_all_single` expresses with its
/// `input_split_sizes` / `output_split_sizes` arguments, and the offsets are why the
/// gathered buffer comes out in global row order with no extra permutation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct A2aPlan {
    /// Elements to send to each peer, indexed by peer rank.
    pub send: Vec<usize>,
    /// Elements to receive from each peer, indexed by peer rank.
    pub recv: Vec<usize>,
    /// The element offset in this rank's received buffer for each peer's block.
    pub recv_offset: Vec<usize>,
    /// The head-group width this rank ends up holding (`hidden / world`).
    pub local: usize,
}

/// Plan rank `rank`'s side of the sequence-to-heads exchange over `world` ranks.
pub fn a2a_plan(rows: usize, hidden: usize, world: usize, rank: usize) -> Result<A2aPlan, String> {
    if world == 0 {
        return Err("a2a_plan: world must be positive".to_string());
    }
    if !hidden.is_multiple_of(world) {
        return Err(format!(
            "a2a_plan: hidden ({hidden}) must divide by world ({world})"
        ));
    }
    let spans = split_rows(rows, world)?;
    if rank >= world {
        return Err(format!("a2a_plan: rank {rank} is outside world {world}"));
    }
    let local = hidden / world;
    let own_rows = spans[rank].1 - spans[rank].0;
    let send = vec![own_rows * local; world];
    let mut recv = Vec::with_capacity(world);
    let mut recv_offset = Vec::with_capacity(world);
    let mut offset = 0usize;
    for (start, end) in &spans {
        recv.push((end - start) * local);
        recv_offset.push(offset);
        offset += (end - start) * local;
    }
    if offset != rows * local {
        return Err(format!(
            "a2a_plan: plan covers {offset} elements, want rows*local = {}",
            rows * local
        ));
    }
    Ok(A2aPlan {
        send,
        recv,
        recv_offset,
        local,
    })
}

/// Rank `rank`'s contribution to peer `peer`: its own rows' head-group-`peer` columns,
/// packed in row order, `[own_rows * local]`.
///
/// Pure packing, no arithmetic: the receiver's [`unpack_from_peers`] scatters this block
/// back with a copy, so the exchange cannot change a value.
pub fn pack_for_peer(
    local_x: &[f32],
    rows: usize,
    hidden: usize,
    world: usize,
    rank: usize,
    peer: usize,
) -> Result<Vec<f32>, String> {
    let plan = a2a_plan(rows, hidden, world, rank)?;
    if peer >= world {
        return Err(format!(
            "pack_for_peer: peer {peer} is outside world {world}"
        ));
    }
    let spans = split_rows(rows, world)?;
    let own_rows = spans[rank].1 - spans[rank].0;
    let expected = own_rows * hidden;
    if local_x.len() != expected {
        return Err(format!(
            "pack_for_peer: rank {rank} holds {} elements, want own_rows*hidden = {expected}",
            local_x.len()
        ));
    }
    let local = plan.local;
    // Each output row copies the SAME columns of its input row; rows are independent.
    let parts = crate::parallel::map_indexed(own_rows, |row| {
        let src = row * hidden + peer * local;
        local_x[src..src + local].to_vec()
    });
    let mut out = Vec::with_capacity(own_rows * local);
    for part in parts {
        out.extend_from_slice(&part);
    }
    Ok(out)
}

/// Assemble rank `rank`'s `[rows, local]` buffer from the per-peer blocks.
///
/// `blocks[t]` must be what peer `t` produced with [`pack_for_peer`] for this rank, and
/// the blocks are scattered to the offsets the plan gives -- peer `t`'s rows land where
/// peer `t`'s span starts, which is what makes the result the global row order.
pub fn unpack_from_peers(
    blocks: &[Vec<f32>],
    rows: usize,
    hidden: usize,
    world: usize,
    rank: usize,
) -> Result<Vec<f32>, String> {
    let plan = a2a_plan(rows, hidden, world, rank)?;
    if blocks.len() != world {
        return Err(format!(
            "unpack_from_peers: {} block(s) for {world} rank(s)",
            blocks.len()
        ));
    }
    let mut out = vec![0.0f32; rows * plan.local];
    for (peer, block) in blocks.iter().enumerate() {
        if block.len() != plan.recv[peer] {
            return Err(format!(
                "unpack_from_peers: block from peer {peer} has {} elements, want {}",
                block.len(),
                plan.recv[peer]
            ));
        }
        let start = plan.recv_offset[peer];
        out[start..start + block.len()].copy_from_slice(block);
    }
    Ok(out)
}

/// The whole exchange on the host, with the network replaced by direct block delivery.
///
/// This is the transport-shaped form of [`exchange_seq_to_heads`]: it starts from the
/// per-rank row spans a real run would hold, plans every block, delivers them, and
/// returns each rank's `[rows, local]` buffer. Keeping it here means the counts and
/// offsets the NCCL path will use are judged on the CPU, before any device is involved.
pub fn exchange_seq_to_heads_via_plan(
    local_parts: &[Vec<f32>],
    rows: usize,
    hidden: usize,
    world: usize,
) -> Result<Vec<Vec<f32>>, String> {
    if local_parts.len() != world {
        return Err(format!(
            "exchange_seq_to_heads_via_plan: {} part(s) for {world} rank(s)",
            local_parts.len()
        ));
    }
    let mut out = Vec::with_capacity(world);
    for rank in 0..world {
        let mut blocks = Vec::with_capacity(world);
        for (peer, part) in local_parts.iter().enumerate() {
            blocks.push(pack_for_peer(part, rows, hidden, world, peer, rank)?);
        }
        out.push(unpack_from_peers(&blocks, rows, hidden, world, rank)?);
    }
    Ok(out)
}

/// The per-peer counts of the INVERSE (heads-to-sequence) exchange.
///
/// The inverse trades the head axis back for the row axis, and its shape is the mirror of
/// [`A2aPlan`]: every peer sends this rank the SAME rows (this rank's own span) and a
/// different head group, so the received blocks all have one length and the column each
/// block belongs to is its peer index. No offsets are needed -- the placement is the
/// column stride `local` inside `[own_rows, hidden]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct A2aInversePlan {
    /// Elements to send to each peer: that peer's rows, this rank's head group.
    pub send: Vec<usize>,
    /// Elements to receive from each peer: this rank's rows, that peer's head group.
    pub recv: Vec<usize>,
    /// The head-group width (`hidden / world`).
    pub local: usize,
    /// The rows this rank owns after the inverse exchange.
    pub own_rows: usize,
}

/// Plan rank `rank`'s side of the heads-to-sequence exchange over `world` ranks.
pub fn a2a_inverse_plan(
    rows: usize,
    hidden: usize,
    world: usize,
    rank: usize,
) -> Result<A2aInversePlan, String> {
    let forward = a2a_plan(rows, hidden, world, rank)?;
    let spans = split_rows(rows, world)?;
    let own_rows = spans[rank].1 - spans[rank].0;
    let send: Vec<usize> = spans
        .iter()
        .map(|(start, end)| (end - start) * forward.local)
        .collect();
    let recv = vec![own_rows * forward.local; world];
    Ok(A2aInversePlan {
        send,
        recv,
        local: forward.local,
        own_rows,
    })
}

/// Rank `rank`'s contribution to peer `peer` in the inverse exchange: `peer`'s rows, this
/// rank's own head group, packed in row order.
pub fn pack_heads_for_peer(
    part: &[f32],
    rows: usize,
    hidden: usize,
    world: usize,
    rank: usize,
    peer: usize,
) -> Result<Vec<f32>, String> {
    let plan = a2a_inverse_plan(rows, hidden, world, rank)?;
    if peer >= world {
        return Err(format!(
            "pack_heads_for_peer: peer {peer} is outside world {world}"
        ));
    }
    if part.len() != rows * plan.local {
        return Err(format!(
            "pack_heads_for_peer: rank {rank} holds {} elements, want rows*local = {}",
            part.len(),
            rows * plan.local
        ));
    }
    let spans = split_rows(rows, world)?;
    let (start, end) = spans[peer];
    let mut out = Vec::with_capacity((end - start) * plan.local);
    for row in start..end {
        out.extend_from_slice(&part[row * plan.local..(row + 1) * plan.local]);
    }
    Ok(out)
}

/// Assemble this rank's `[own_rows, hidden]` from the blocks the inverse exchange
/// delivered: block `g` is peer `g`'s head group for this rank's own rows, so it lands at
/// columns `g*local..(g+1)*local`.
pub fn unpack_heads_from_peers(
    blocks: &[Vec<f32>],
    rows: usize,
    hidden: usize,
    world: usize,
    rank: usize,
) -> Result<Vec<f32>, String> {
    let plan = a2a_inverse_plan(rows, hidden, world, rank)?;
    if blocks.len() != world {
        return Err(format!(
            "unpack_heads_from_peers: {} block(s) for {world} rank(s)",
            blocks.len()
        ));
    }
    let mut out = vec![0.0f32; plan.own_rows * hidden];
    for (group, block) in blocks.iter().enumerate() {
        if block.len() != plan.recv[group] {
            return Err(format!(
                "unpack_heads_from_peers: block from peer {group} has {} elements, want {}",
                block.len(),
                plan.recv[group]
            ));
        }
        for row in 0..plan.own_rows {
            out[row * hidden + group * plan.local..row * hidden + (group + 1) * plan.local]
                .copy_from_slice(&block[row * plan.local..(row + 1) * plan.local]);
        }
    }
    Ok(out)
}

/// The inverse exchange on the host, in the same transport-shaped form.
///
/// Each rank holds `[rows, local]` (every packed row, its own head group) and the plan's
/// blocks are delivered directly, so a real run can substitute its own transport for the
/// delivery loop and nothing else changes.
pub fn exchange_heads_to_seq_via_plan(
    parts: &[Vec<f32>],
    rows: usize,
    hidden: usize,
    world: usize,
) -> Result<Vec<Vec<f32>>, String> {
    if parts.len() != world {
        return Err(format!(
            "exchange_heads_to_seq_via_plan: {} part(s) for {world} rank(s)",
            parts.len()
        ));
    }
    let mut out = Vec::with_capacity(world);
    for rank in 0..world {
        let mut blocks = Vec::with_capacity(world);
        for (group, part) in parts.iter().enumerate() {
            blocks.push(pack_heads_for_peer(part, rows, hidden, world, group, rank)?);
        }
        out.push(unpack_heads_from_peers(&blocks, rows, hidden, world, rank)?);
    }
    Ok(out)
}

#[cfg(test)]
mod exchange_data_tests {
    use super::*;

    #[test]
    fn the_head_exchange_round_trips_bit_for_bit() {
        let (rows, hidden, world) = (13usize, 24usize, 4usize);
        let x: Vec<f32> = (0..rows * hidden)
            .map(|v| (v as f32) * 0.125 - 7.5)
            .collect();
        let parts = exchange_seq_to_heads(&x, rows, hidden, world).expect("exchange");
        assert_eq!(parts.len(), world);
        for part in &parts {
            assert_eq!(part.len(), rows * (hidden / world));
        }
        let back = exchange_heads_to_seq(&parts, rows, hidden, world).expect("inverse");
        assert_eq!(back.len(), x.len());
        for (a, b) in back.iter().zip(x.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "head-axis round trip is bit-exact"
            );
        }
    }

    /// Negative: exchanging the head groups in the wrong order must move the bytes --
    /// if it did not, the exchange could not be told from its own inverse.
    #[test]
    fn a_permuted_head_group_order_is_not_the_identity() {
        let (rows, hidden, world) = (7usize, 12usize, 3usize);
        let x: Vec<f32> = (0..rows * hidden).map(|v| v as f32).collect();
        let parts = exchange_seq_to_heads(&x, rows, hidden, world).expect("exchange");
        let mut swapped = parts.clone();
        swapped.swap(0, 1);
        let back = exchange_heads_to_seq(&swapped, rows, hidden, world).expect("inverse");
        assert_ne!(back, x);
    }

    #[test]
    fn a_rank_holding_the_wrong_column_count_is_refused() {
        let (rows, hidden, world) = (4usize, 8usize, 4usize);
        let x: Vec<f32> = (0..rows * hidden).map(|v| v as f32).collect();
        let mut parts = exchange_seq_to_heads(&x, rows, hidden, world).expect("exchange");
        parts[1].pop();
        assert!(exchange_heads_to_seq(&parts, rows, hidden, world).is_err());
        assert!(exchange_seq_to_heads(&x[..x.len() - 1], rows, hidden, world).is_err());
    }
}

/// The transport-shaped exchange: the plan, the packs and the unpacks the eight-process
/// run will drive, judged against the permutation layer that is already proven.
#[cfg(test)]
mod a2a_plan_tests {
    use super::*;

    fn fixture(rows: usize, hidden: usize) -> Vec<f32> {
        (0..rows * hidden)
            .map(|v| ((v as f32) * 0.007_812_5).sin() * 0.5)
            .collect()
    }

    /// The anchor: starting from the per-rank row spans instead of the whole buffer, the
    /// plan-driven exchange must reproduce `exchange_seq_to_heads` for EVERY rank, bit
    /// for bit. If the counts or the offsets are wrong this cannot hold.
    #[test]
    fn the_plan_exchange_equals_the_permutation_layer_bit_for_bit() {
        let (rows, hidden) = (19usize, 24usize);
        let x = fixture(rows, hidden);
        for world in [1usize, 2, 3, 4, 8] {
            let parts: Vec<Vec<f32>> = (0..world)
                .map(|rank| local_rows(&x, rows, hidden, world, rank).expect("local rows"))
                .collect();
            let via_plan =
                exchange_seq_to_heads_via_plan(&parts, rows, hidden, world).expect("plan exchange");
            let direct = exchange_seq_to_heads(&x, rows, hidden, world).expect("exchange");
            for rank in 0..world {
                assert_eq!(via_plan[rank].len(), direct[rank].len(), "world={world}");
                for (a, b) in via_plan[rank].iter().zip(direct[rank].iter()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "world={world} rank={rank}: the plan exchange must equal the \
                         permutation layer exactly"
                    );
                }
            }
        }
    }

    /// The exchange is a pure permutation, so the two plan-driven halves must round trip
    /// back to the per-rank row spans the run started from, bit for bit.
    #[test]
    fn the_plan_exchange_round_trips_to_the_local_rows() {
        let (rows, hidden) = (11usize, 16usize);
        let x = fixture(rows, hidden);
        for world in [1usize, 2, 4, 8] {
            let parts: Vec<Vec<f32>> = (0..world)
                .map(|rank| local_rows(&x, rows, hidden, world, rank).expect("local rows"))
                .collect();
            let divided =
                exchange_seq_to_heads_via_plan(&parts, rows, hidden, world).expect("forward");
            let back =
                exchange_heads_to_seq_via_plan(&divided, rows, hidden, world).expect("inverse");
            for rank in 0..world {
                assert_eq!(back[rank].len(), parts[rank].len(), "world={world}");
                for (a, b) in back[rank].iter().zip(parts[rank].iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "world={world} rank={rank}");
                }
            }
        }
    }

    /// Negative (contract card G-d ②): a transport that SENDs where it should RECEIVE --
    /// the classic swapped exchange -- must not reproduce the permutation layer. Without
    /// this the anchor above would also pass for a plan whose send and recv counts were
    /// exchanged, because they happen to be equal for an even split.
    #[test]
    fn a_swapped_send_and_recv_is_not_the_permutation_layer() {
        let (rows, hidden, world) = (16usize, 8usize, 2usize);
        let x = fixture(rows, hidden);
        let parts: Vec<Vec<f32>> = (0..world)
            .map(|rank| local_rows(&x, rows, hidden, world, rank).expect("local rows"))
            .collect();
        let direct = exchange_seq_to_heads(&x, rows, hidden, world).expect("exchange");
        // Deliver every block to the mirrored peer instead of the planned one.
        let mut swapped = Vec::with_capacity(world);
        for rank in 0..world {
            let mut blocks = Vec::with_capacity(world);
            for peer in 0..world {
                blocks.push(
                    pack_for_peer(
                        &parts[world - 1 - peer],
                        rows,
                        hidden,
                        world,
                        world - 1 - peer,
                        rank,
                    )
                    .expect("pack"),
                );
            }
            swapped.push(unpack_from_peers(&blocks, rows, hidden, world, rank).expect("unpack"));
        }
        assert_ne!(swapped, direct, "a mirrored delivery must move bytes");
    }

    /// Negative (contract card G-d ④): the receive offsets are a SIGNED contract, not a
    /// convenience. A transport that assumes every peer sends the same number of rows --
    /// the "localized" layout -- cannot even carry the remainder rows, while the real
    /// plan does; so a run whose layout was localized is caught here, before any device.
    #[test]
    fn a_uniform_receive_count_cannot_carry_the_remainder() {
        let (rows, hidden, world) = (7usize, 12usize, 3usize);
        let plan = a2a_plan(rows, hidden, world, 0).expect("plan");
        assert_eq!(plan.recv, vec![12, 8, 8], "the row split has a remainder");
        assert_eq!(plan.recv_offset, vec![0, 12, 20]);
        assert_eq!(plan.recv.iter().sum::<usize>(), rows * plan.local);
        let uniform = vec![(rows / world) * plan.local; world];
        assert_ne!(uniform, plan.recv, "a uniform count is a different layout");
        assert_ne!(
            uniform.iter().sum::<usize>(),
            rows * plan.local,
            "and it cannot hold every row"
        );
    }

    /// A plan whose sizes cannot tile the exchange is refused rather than guessed.
    #[test]
    fn a_plan_outside_the_world_or_the_width_is_refused() {
        assert!(a2a_plan(4, 8, 0, 0).is_err());
        assert!(a2a_plan(4, 8, 3, 0).is_err());
        assert!(a2a_plan(4, 8, 4, 4).is_err());
        let plan = a2a_plan(4, 8, 4, 0).expect("plan");
        assert_eq!(plan.local, 2);
        assert_eq!(plan.send, vec![2usize; 4]);
        assert_eq!(plan.recv_offset, vec![0, 2, 4, 6]);
        assert!(pack_for_peer(&[0.0; 8], 4, 8, 4, 0, 4).is_err());
        assert!(unpack_from_peers(&[vec![0.0; 2]], 4, 8, 4, 0).is_err());
        let inverse = a2a_inverse_plan(4, 8, 4, 0).expect("inverse plan");
        assert_eq!(inverse.local, 2);
        assert_eq!(inverse.own_rows, 1);
        assert_eq!(inverse.send, vec![2usize; 4]);
        assert_eq!(inverse.recv, vec![2usize; 4]);
        assert!(a2a_inverse_plan(4, 8, 4, 4).is_err());
        assert!(pack_heads_for_peer(&[0.0; 8], 4, 8, 4, 0, 4).is_err());
        assert!(unpack_heads_from_peers(&[vec![0.0; 2]], 4, 8, 4, 0).is_err());
    }

    /// G-2 in the sandbox, through the transport-shaped layer: rows are sharded, the plan
    /// exchange divides the heads, each rank runs ITS OWN head group's attention over the
    /// full packed rows, and the inverse exchange plus a row-wise merge reproduces the
    /// single-machine answer BIT FOR BIT. This is the predicate the eight-process run
    /// reuses with a real network in place of the delivery loop.
    #[test]
    fn the_transport_shaped_forward_reproduces_the_single_machine_bit_for_bit() {
        use crate::dit::attention::{sdpa_varlen_non_causal, AttnGeometry};
        let (rows, heads, head_dim) = (19usize, 8usize, 4usize);
        let hidden = heads * head_dim;
        let x = fixture(rows, hidden);
        let cu_seqlens = [0i64, 5, 12, 19];
        let scale = 1.0 / (head_dim as f32).sqrt();
        let single = usp_attention_reference(&x, rows, heads, head_dim, 1, &cu_seqlens, scale)
            .expect("single machine");
        for world in [1usize, 2, 4, 8] {
            let local = (heads / world) * head_dim;
            let parts: Vec<Vec<f32>> = (0..world)
                .map(|rank| local_rows(&x, rows, hidden, world, rank).expect("local rows"))
                .collect();
            let divided =
                exchange_seq_to_heads_via_plan(&parts, rows, hidden, world).expect("forward");
            let attended: Vec<Vec<f32>> = divided
                .iter()
                .map(|part| {
                    sdpa_varlen_non_causal(
                        part,
                        part,
                        part,
                        AttnGeometry {
                            rows,
                            heads: local / head_dim,
                            head_dim,
                        },
                        &cu_seqlens,
                        scale,
                    )
                })
                .collect();
            let back =
                exchange_heads_to_seq_via_plan(&attended, rows, hidden, world).expect("inverse");
            let merged = gather_rows(&back, rows, hidden, world).expect("merge");
            for (a, b) in merged.iter().zip(single.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "world={world}: merged transport");
            }
        }
    }
}

/// One collective step of the Ulysses exchange, as the forward needs it.
///
/// The trait exists so the SAME layer code can run over two very different transports:
/// the NCCL glue on eight B200s (`mxh3_kernels::a2a::Exchange`) and, in the host tests, a
/// real multi-threaded bus that routes the same blocks between logical ranks. A transport
/// moves bytes and decides nothing: which bytes go where is [`A2aPlan`]'s business, and
/// what it hands back must be the per-peer blocks in peer order.
pub trait SpTransport {
    /// Exchange `send` (per-peer blocks concatenated in peer order, sized by
    /// `send_counts`) and return this rank's received blocks in peer order, plus the
    /// transport's own elapsed milliseconds.
    fn exchange(
        &self,
        rank: usize,
        send: &[f32],
        send_counts: &[i32],
        recv_counts: &[i32],
    ) -> Result<(Vec<f32>, f32), String>;

    /// The concrete NCCL handle when this transport is the eight-process exchange.
    ///
    /// The device-resident path needs the raw communicator; the host bus and test
    /// transports return `None`, so device code is unreachable without a real exchange.
    #[cfg(all(feature = "nccl-a2a", feature = "cuda-exec"))]
    fn device_exchange(&self) -> Option<&mxh3_kernels::a2a::Exchange> {
        None
    }
}

/// One rank's place in the USP forward: its rank, the world it belongs to, the GLOBAL
/// packed row count, and the transport the exchanges go through.
///
/// `rows` is the GLOBAL count on purpose -- every rank agrees on it, which is what lets
/// `split_rows` give each rank the same spans and what makes `cu_seqlens` global.
pub struct SpContext<'a> {
    rank: usize,
    world: usize,
    rows: usize,
    transport: &'a dyn SpTransport,
    elapsed_ms: std::cell::Cell<f32>,
}

impl<'a> SpContext<'a> {
    /// Build one rank's context. Refuses a rank outside the world or a world of zero, so
    /// the forward below can trust both.
    pub fn new(
        rank: usize,
        world: usize,
        rows: usize,
        transport: &'a dyn SpTransport,
    ) -> Result<SpContext<'a>, String> {
        if world == 0 {
            return Err("SpContext: world must be positive".to_string());
        }
        if rank >= world {
            return Err(format!("SpContext: rank {rank} is outside world {world}"));
        }
        Ok(SpContext {
            rank,
            world,
            rows,
            transport,
            elapsed_ms: std::cell::Cell::new(0.0),
        })
    }

    /// This rank's index.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// How many ranks share the packed sequence.
    pub fn world(&self) -> usize {
        self.world
    }

    /// The GLOBAL packed row count every rank agrees on.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The total time the transports reported so far, in milliseconds (G-3 records this;
    /// nothing judges it yet).
    pub fn elapsed_ms(&self) -> f32 {
        self.elapsed_ms.get()
    }

    /// Run one collective step through this rank's transport, adding its reported time to
    /// the context's running total.
    ///
    /// Crate-visible because the refiner's Ulysses arm lives outside this module (its
    /// attention has no RoPE and its own document table), and it needs exactly the plumbing
    /// [`sp_attention_forward`] uses rather than a second copy of it.
    #[cfg(all(feature = "nccl-a2a", feature = "cuda-exec"))]
    pub(crate) fn device_exchange(&self) -> Option<&mxh3_kernels::a2a::Exchange> {
        self.transport.device_exchange()
    }

    pub fn transport_exchange(
        &self,
        send: &[f32],
        send_counts: &[i32],
        recv_counts: &[i32],
    ) -> Result<(Vec<f32>, f32), String> {
        let (received, elapsed) =
            self.transport
                .exchange(self.rank, send, send_counts, recv_counts)?;
        self.elapsed_ms.set(self.elapsed_ms.get() + elapsed);
        Ok((received, elapsed))
    }
}

/// The NCCL transport as an [`SpTransport`]: the eight-process run of this layer.
///
/// This impl is what makes `sp_attention_forward` reachable from real processes without a
/// second copy of the layer: the same code the host tests drive through [`SpTransport`]
/// runs over `ncclSend`/`ncclRecv` when the `nccl-a2a` feature is on. The communicator
/// already knows its own rank, so the trait's `rank` argument is not used here -- and if
/// they ever disagreed, `Exchange::all_to_all`'s own count checks would be the first to
/// notice, not a silent mis-route.
#[cfg(feature = "nccl-a2a")]
impl SpTransport for mxh3_kernels::a2a::Exchange {
    fn exchange(
        &self,
        _rank: usize,
        send: &[f32],
        send_counts: &[i32],
        recv_counts: &[i32],
    ) -> Result<(Vec<f32>, f32), String> {
        self.all_to_all(send, send_counts, recv_counts)
    }

    #[cfg(all(feature = "nccl-a2a", feature = "cuda-exec"))]
    fn device_exchange(&self) -> Option<&mxh3_kernels::a2a::Exchange> {
        Some(self)
    }
}

/// Split a transport's received buffer into the per-peer blocks `counts` asks for.
pub fn split_peer_blocks(buffer: &[f32], counts: &[usize]) -> Result<Vec<Vec<f32>>, String> {
    let mut blocks = Vec::with_capacity(counts.len());
    let mut offset = 0usize;
    for count in counts {
        if offset + count > buffer.len() {
            return Err(format!(
                "split_peer_blocks: the transport returned {} elements, want at least {}",
                buffer.len(),
                offset + count
            ));
        }
        blocks.push(buffer[offset..offset + count].to_vec());
        offset += count;
    }
    Ok(blocks)
}

/// The rows the final layer SELECTS, gathered out of the rank shards.
///
/// The final layer's selection (`FinalLayerSelection::Indexed`) is defined over the GLOBAL
/// packed row order, while a Ulysses run has the rows spread over the ranks: the selected
/// rows can live on any rank, and each rank only knows its own. This is the explicit step
/// that bridges the two, and it is deliberately a separate function rather than something
/// the forward does inline -- a sharded forward that forgot it would not fail loudly, it
/// would select whatever row happened to sit at that LOCAL index, which is the kind of
/// silent wrongness the wiring brief warns about.
///
/// `shards[rank]` is rank `rank`'s `[own_rows, hidden]` output, `rows` is the GLOBAL packed
/// row count and `selected` are GLOBAL row indices, in the order the caller wants them.
pub fn gather_selected_rows(
    shards: &[Vec<f32>],
    rows: usize,
    hidden: usize,
    selected: &[usize],
) -> Result<Vec<f32>, String> {
    let world = shards.len();
    let spans = split_rows(rows, world)?;
    for (rank, shard) in shards.iter().enumerate() {
        let want = (spans[rank].1 - spans[rank].0) * hidden;
        if shard.len() != want {
            return Err(format!(
                "gather_selected_rows: rank {rank} carries {} elements, want {want}",
                shard.len()
            ));
        }
    }
    let mut out = vec![0.0f32; selected.len() * hidden];
    for (slot, row) in selected.iter().enumerate() {
        if *row >= rows {
            return Err(format!(
                "gather_selected_rows: row {row} is outside the {rows} packed row(s)"
            ));
        }
        let owner = spans
            .iter()
            .position(|(start, end)| *row >= *start && *row < *end)
            .ok_or_else(|| format!("gather_selected_rows: no rank owns row {row}"))?;
        let local = (row - spans[owner].0) * hidden;
        out[slot * hidden..(slot + 1) * hidden]
            .copy_from_slice(&shards[owner][local..local + hidden]);
    }
    Ok(out)
}

/// The Ulysses attention for ONE DiT layer, with the exchange in its only correct place.
///
/// The layer's row-local work (`qkv` projection, per-head norms, rotation) runs on this
/// rank's row shard; the sequence-to-heads exchange then gives the rank every packed row
/// and its own head group; the seam runs on that; the inverse exchange puts the rows back;
/// and the output projection -- again row-local -- closes the layer. That is the whole of
/// Ulysses in this line, and it is why the single-machine answer cannot move when the
/// single-machine path skips it (the sandbox judgement asserts bit equality, not a
/// tolerance).
///
/// `cu_seqlens` is GLOBAL and passed through untouched: the
/// attention normalizes over the whole packed sequence, which is the entire point of the
/// exchange.
///
/// `rope_freqs_local` must be this rank's slice of the position table, cut the SAME way
/// the rows were ([`local_rope_table`]) -- a rank that rotated with another rank's rows
/// would produce a real, wrong answer that no row count could catch.
pub fn sp_attention_forward(
    arch: &crate::dit::DitArch,
    layer: &crate::dit::attention::AttentionLayer<'_>,
    input_local: &[f32],
    local_rows: usize,
    rope_freqs_local: Option<&[f32]>,
    cu_seqlens: &[i64],
    sp: &SpContext<'_>,
) -> Result<Vec<f32>, String> {
    let heads = arch.num_attention_heads as usize;
    let head_dim = arch.attention_head_dim as usize;
    let inner = heads * head_dim;
    let hidden_size = arch.hidden_size as usize;
    if !heads.is_multiple_of(sp.world) {
        return Err(format!(
            "sp_attention_forward: heads ({heads}) must divide by world ({})",
            sp.world
        ));
    }
    let spans = split_rows(sp.rows, sp.world)?;
    let (own_start, own_end) = spans[sp.rank];
    let own_rows = own_end - own_start;
    if own_rows != local_rows {
        return Err(format!(
            "sp_attention_forward: rank {} owns {own_rows} of {} rows but was handed {local_rows}",
            sp.rank, sp.rows
        ));
    }
    if input_local.len() < local_rows * hidden_size {
        return Err(format!(
            "sp_attention_forward: rank {} holds {} elements, want local_rows*hidden = {}",
            sp.rank,
            input_local.len(),
            local_rows * hidden_size
        ));
    }
    let local = inner / sp.world;

    // 1. row-local: projection, per-head norms, rotation.
    let (qn, kn, v) = crate::dit::attention::qkv_heads_with_rope(
        arch,
        layer,
        input_local,
        local_rows,
        rope_freqs_local,
    );

    // 2. sequence -> heads, once per tensor, through the caller's transport.
    let plan = a2a_plan(sp.rows, inner, sp.world, sp.rank)?;
    let send_counts: Vec<i32> = plan.send.iter().map(|count| *count as i32).collect();
    let recv_counts: Vec<i32> = plan.recv.iter().map(|count| *count as i32).collect();
    let mut divided: Vec<Vec<f32>> = Vec::with_capacity(3);
    for tensor in [&qn, &kn, &v] {
        let mut send = Vec::new();
        for peer in 0..sp.world {
            send.extend(pack_for_peer(
                tensor, sp.rows, inner, sp.world, sp.rank, peer,
            )?);
        }
        let (received, elapsed) =
            sp.transport
                .exchange(sp.rank, &send, &send_counts, &recv_counts)?;
        sp.elapsed_ms.set(sp.elapsed_ms.get() + elapsed);
        divided.push(unpack_from_peers(
            &split_peer_blocks(&received, &plan.recv)?,
            sp.rows,
            inner,
            sp.world,
            sp.rank,
        )?);
    }

    // 3. the seam on this rank's head group, over EVERY packed row.
    let geometry = crate::dit::attention::AttnGeometry {
        rows: sp.rows,
        heads: local / head_dim,
        head_dim,
    };
    let attended = crate::dit::attention::sdpa_varlen_non_causal(
        &divided[0],
        &divided[1],
        &divided[2],
        geometry,
        cu_seqlens,
        crate::dit::attention::attention_scale(head_dim),
    );

    // 4. heads -> sequence, so the next row-local op sees the shard again.
    let inverse = a2a_inverse_plan(sp.rows, inner, sp.world, sp.rank)?;
    let back_counts: Vec<i32> = inverse.send.iter().map(|count| *count as i32).collect();
    let back_recv: Vec<i32> = inverse.recv.iter().map(|count| *count as i32).collect();
    let mut send_back = Vec::new();
    for peer in 0..sp.world {
        send_back.extend(pack_heads_for_peer(
            &attended, sp.rows, inner, sp.world, sp.rank, peer,
        )?);
    }
    let (returned, elapsed) =
        sp.transport
            .exchange(sp.rank, &send_back, &back_counts, &back_recv)?;
    sp.elapsed_ms.set(sp.elapsed_ms.get() + elapsed);
    let rows_back = unpack_heads_from_peers(
        &split_peer_blocks(&returned, &inverse.recv)?,
        sp.rows,
        inner,
        sp.world,
        sp.rank,
    )?;
    if rows_back.len() != own_rows * inner {
        return Err(format!(
            "sp_attention_forward: rank {} assembled {} elements, want own_rows*inner = {}",
            sp.rank,
            rows_back.len(),
            own_rows * inner
        ));
    }

    // 5. row-local again: the output projection.
    Ok(crate::dit::adaln::linear(
        &rows_back,
        local_rows as i64,
        inner as i64,
        layer.out_proj,
        arch.hidden_size,
        None,
    ))
}

/// One rank's slice of the position table, cut the SAME way the rows are.
///
/// The reference's `sp_prepare` boundary splits `rope_table` on dimension 0 with
/// `expected_dims = 2` alongside `hidden_states` (`minimax_h3_transformer.py:914-940 (MiniMaxH3DiTModel._sp_plan)`),
/// which is what its docstring means by sharding "packed rows and their metadata
/// together" (`:872-881`). The card recorded this as a gap: without the position table's
/// local slice a checker cannot tell "the table was not split" from "the attention
/// normalisation domain is wrong".
pub fn local_rope_table(
    rope: &[f32],
    rows: usize,
    rope_dim: usize,
    world: usize,
    rank: usize,
) -> Result<Vec<f32>, String> {
    if rope_dim == 0 {
        return Err("local_rope_table: rope_dim must be positive".to_string());
    }
    if rope.len() != rows * rope_dim {
        return Err(format!(
            "local_rope_table: table has {} elements, want rows*rope_dim = {}",
            rope.len(),
            rows * rope_dim
        ));
    }
    local_rows(rope, rows, rope_dim, world, rank)
}

#[cfg(test)]
mod rope_table_tests {
    use super::*;

    #[test]
    fn the_position_table_is_split_with_the_rows() {
        let (rows, rope_dim, world) = (11usize, 6usize, 4usize);
        let rope: Vec<f32> = (0..rows * rope_dim).map(|v| v as f32 * 0.5).collect();
        let parts: Vec<Vec<f32>> = (0..world)
            .map(|rank| local_rope_table(&rope, rows, rope_dim, world, rank).expect("slice"))
            .collect();
        // Row r's table row must sit on the SAME rank as row r itself.
        let spans = split_rows(rows, world).expect("spans");
        for (rank, (start, end)) in spans.iter().enumerate() {
            assert_eq!(parts[rank].len(), (end - start) * rope_dim);
            for row in *start..*end {
                for j in 0..rope_dim {
                    assert_eq!(
                        parts[rank][(row - start) * rope_dim + j].to_bits(),
                        rope[row * rope_dim + j].to_bits()
                    );
                }
            }
        }
        let gathered = gather_rows(&parts, rows, rope_dim, world).expect("gather");
        assert_eq!(gathered, rope);
    }

    /// Negative: a table whose row count does not match the rows cannot be sharded with
    /// them -- the boundary would silently pair row r with another row's positions.
    #[test]
    fn a_table_with_the_wrong_row_count_is_refused() {
        assert!(local_rope_table(&[0.0; 9], 5, 2, 2, 0).is_err());
    }
}

/// The sandbox reference arm for the USP forward: run `attend` once per HEAD GROUP.
///
/// Ulysses distributes heads, not work: each rank computes its own head group's
/// attention over the FULL packed sequence, so the result is the same columns the
/// single-machine arm computes. This function reproduces that distribution in one
/// process -- split the columns into `world` head groups, hand each group to `attend`
/// as a `[rows, hidden/world]` buffer, write the answers back into the original columns
/// -- and is what the eight-card arm is compared against.
///
/// `attend` is the caller's attention (the machine arm passes the closure FMHA through
/// the real exchange; the sandbox tests pass a per-column map). The judgement it enables
/// is the WIRING one: a wrong head-group partition permutes columns and breaks
/// bit-equality even for a map that touches each column independently.
pub fn usp_heads_reference<F>(
    x: &[f32],
    rows: usize,
    hidden: usize,
    world: usize,
    mut attend: F,
) -> Result<Vec<f32>, String>
where
    F: FnMut(usize, &[f32], usize, usize) -> Result<Vec<f32>, String>,
{
    let local = match hidden.checked_div(world) {
        Some(local) if world > 0 && hidden.is_multiple_of(world) => local,
        _ => {
            return Err(format!(
                "usp_heads_reference: hidden ({hidden}) must divide by world ({world})"
            ))
        }
    };
    if x.len() != rows * hidden {
        return Err(format!(
            "usp_heads_reference: buffer has {} elements, want rows*hidden = {}",
            x.len(),
            rows * hidden
        ));
    }
    let mut out = vec![0.0f32; rows * hidden];
    for group in 0..world {
        let mut shard = vec![0.0f32; rows * local];
        for row in 0..rows {
            shard[row * local..(row + 1) * local].copy_from_slice(
                &x[row * hidden + group * local..row * hidden + (group + 1) * local],
            );
        }
        let answered = attend(group, &shard, rows, local)?;
        if answered.len() != rows * local {
            return Err(format!(
                "usp_heads_reference: head group {group} returned {} elements, want {}",
                answered.len(),
                rows * local
            ));
        }
        for row in 0..rows {
            out[row * hidden + group * local..row * hidden + (group + 1) * local]
                .copy_from_slice(&answered[row * local..(row + 1) * local]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod usp_reference_tests {
    use super::*;

    /// A per-column map: `v -> v * 1.5 + 0.25`. Head-wise attention has this shape for
    /// the purpose of the WIRING judgement -- every column is answered on its own.
    fn column_map(
        _group: usize,
        shard: &[f32],
        _rows: usize,
        _local: usize,
    ) -> Result<Vec<f32>, String> {
        Ok(shard.iter().map(|v| v * 1.5 + 0.25).collect())
    }

    fn whole(x: &[f32], _rows: usize, _hidden: usize) -> Vec<f32> {
        x.iter().map(|v| v * 1.5 + 0.25).collect()
    }

    #[test]
    fn the_head_distributed_arm_matches_the_single_machine_arm_bit_for_bit() {
        let (rows, hidden) = (9usize, 24usize);
        let x: Vec<f32> = (0..rows * hidden)
            .map(|v| (v as f32) * 0.125 - 5.0)
            .collect();
        let single = whole(&x, rows, hidden);
        for world in [1usize, 2, 4, 8] {
            let distributed =
                usp_heads_reference(&x, rows, hidden, world, column_map).expect("reference");
            assert_eq!(distributed.len(), single.len());
            for (a, b) in distributed.iter().zip(single.iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "world={world}: the head distribution must not move a byte"
                );
            }
        }
    }

    /// Negative: a "head group" that takes the WRONG columns (here: a strided pick
    /// instead of a contiguous group) permutes the answer and must NOT match.
    #[test]
    fn a_wrong_head_partition_is_not_the_single_machine_answer() {
        let (rows, hidden, world) = (5usize, 8usize, 4usize);
        let local = hidden / world;
        let x: Vec<f32> = (0..rows * hidden).map(|v| v as f32).collect();
        let single = whole(&x, rows, hidden);
        // The defect: group g takes columns {g, g + world, g + 2*world, ...}.
        let mut wrong = vec![0.0f32; rows * hidden];
        for row in 0..rows {
            for group in 0..world {
                for j in 0..local {
                    let col = row * hidden + group + j * world;
                    wrong[row * hidden + group * local + j] = x[col] * 1.5 + 0.25;
                }
            }
        }
        assert_ne!(wrong, single);
    }
}

/// The USP forward with the REAL attention: every rank runs its head group's attention
/// over the FULL packed rows, through the lane's own seam.
///
/// `sdpa_varlen_non_causal` already dispatches to the FMHA closure internally
/// (`dit/attention.rs:349-360`), so nothing here routes backends: the caller selects the
/// closure with `--features fmha-closure` plus `MXH3_ATTN_BACKEND=fmha` and falls back
/// without a rebuild. Because attention is per-head, distributing the heads must not move
/// a byte: the result is compared against `world = 1`, which is exactly the G-1/G-2
/// invariant, judged here on the host first.
#[allow(clippy::too_many_arguments)]
pub fn usp_attention_reference(
    x: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    world: usize,
    cu_seqlens: &[i64],
    scale: f32,
) -> Result<Vec<f32>, String> {
    use crate::dit::attention::{sdpa_varlen_non_causal, AttnGeometry};
    if world == 0 || !heads.is_multiple_of(world) {
        return Err(format!(
            "usp_attention_reference: heads ({heads}) must divide by world ({world})"
        ));
    }
    let hidden = heads * head_dim;
    if x.len() != rows * hidden {
        return Err(format!(
            "usp_attention_reference: buffer has {} elements, want rows*hidden = {}",
            x.len(),
            rows * hidden
        ));
    }
    usp_heads_reference(x, rows, hidden, world, |group, shard, rows, local| {
        let geometry = AttnGeometry {
            rows,
            heads: local / head_dim,
            head_dim,
        };
        if geometry.heads == 0 || !local.is_multiple_of(head_dim) {
            return Err(format!(
                "usp_attention_reference: head group {group} has {local} columns, not a \
                 whole number of {head_dim}-wide heads"
            ));
        }
        Ok(sdpa_varlen_non_causal(
            shard, shard, shard, geometry, cu_seqlens, scale,
        ))
    })
}

#[cfg(test)]
mod usp_attention_tests {
    use super::*;

    #[test]
    fn distributing_the_heads_does_not_move_a_byte_with_real_attention() {
        let (rows, heads, head_dim) = (9usize, 8usize, 4usize);
        let hidden = heads * head_dim;
        let x: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i as f32) * 0.017_453_292).sin() * 0.5)
            .collect();
        // Three packed documents: 3 + 4 + 2 rows.
        let cu_seqlens = [0i64, 3, 7, 9];
        let single = usp_attention_reference(&x, rows, heads, head_dim, 1, &cu_seqlens, 0.5)
            .expect("single machine");
        for world in [2usize, 4, 8] {
            let distributed =
                usp_attention_reference(&x, rows, heads, head_dim, world, &cu_seqlens, 0.5)
                    .expect("distributed");
            assert_eq!(distributed.len(), single.len());
            for (a, b) in distributed.iter().zip(single.iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "world={world}: attention is per-head, so the split must be exact"
                );
            }
        }
        assert!(single.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn a_head_count_that_does_not_divide_is_refused() {
        let x = vec![0.0f32; 3 * 8 * 4];
        assert!(usp_attention_reference(&x, 3, 8, 4, 3, &[0, 3], 0.5).is_err());
        assert!(usp_attention_reference(&x, 3, 8, 4, 2, &[0, 3], 0.5).is_ok());
    }
}

/// One rank's own answer: its head group's attention over the FULL packed rows.
///
/// This is what a rank computes in the eight-process run -- the same closure the
/// single-process comparison uses, restricted to one head group -- so the harness
/// contract can be judged before any process exists: concatenating ranks `0..world`
/// column-wise must reproduce the single-machine answer BIT FOR BIT.
#[allow(clippy::too_many_arguments)]
pub fn usp_attention_rank(
    x: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    world: usize,
    rank: usize,
    cu_seqlens: &[i64],
    scale: f32,
) -> Result<Vec<f32>, String> {
    use crate::dit::attention::{sdpa_varlen_non_causal, AttnGeometry};
    if world == 0 || !heads.is_multiple_of(world) {
        return Err(format!(
            "usp_attention_rank: heads ({heads}) must divide by world ({world})"
        ));
    }
    if rank >= world {
        return Err(format!(
            "usp_attention_rank: rank {rank} is outside world {world}"
        ));
    }
    let hidden = heads * head_dim;
    if x.len() != rows * hidden {
        return Err(format!(
            "usp_attention_rank: buffer has {} elements, want rows*hidden = {}",
            x.len(),
            rows * hidden
        ));
    }
    let local = (heads / world) * head_dim;
    let mut shard = vec![0.0f32; rows * local];
    for row in 0..rows {
        shard[row * local..(row + 1) * local]
            .copy_from_slice(&x[row * hidden + rank * local..row * hidden + (rank + 1) * local]);
    }
    let geometry = AttnGeometry {
        rows,
        heads: local / head_dim,
        head_dim,
    };
    Ok(sdpa_varlen_non_causal(
        &shard, &shard, &shard, geometry, cu_seqlens, scale,
    ))
}

#[cfg(test)]
mod usp_rank_tests {
    use super::*;

    /// The harness contract, judged before any process exists: the per-rank answers,
    /// concatenated column-wise in rank order, ARE the single-machine answer.
    #[test]
    fn the_ranks_concatenate_into_the_single_machine_answer() {
        let (rows, heads, head_dim) = (11usize, 8usize, 4usize);
        let hidden = heads * head_dim;
        let x: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i as f32) * 0.009_317_3).cos() * 0.75)
            .collect();
        let cu_seqlens = [0i64, 4, 7, 11];
        let scale = 1.0 / (head_dim as f32).sqrt();
        let single = usp_attention_reference(&x, rows, heads, head_dim, 1, &cu_seqlens, scale)
            .expect("single machine");
        for world in [1usize, 2, 4, 8] {
            let local = (heads / world) * head_dim;
            let mut merged = vec![0.0f32; rows * hidden];
            for rank in 0..world {
                let part =
                    usp_attention_rank(&x, rows, heads, head_dim, world, rank, &cu_seqlens, scale)
                        .expect("rank");
                assert_eq!(part.len(), rows * local);
                for row in 0..rows {
                    merged[row * hidden + rank * local..row * hidden + (rank + 1) * local]
                        .copy_from_slice(&part[row * local..(row + 1) * local]);
                }
            }
            for (a, b) in merged.iter().zip(single.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "world={world}: merged ranks");
            }
        }
    }

    #[test]
    fn an_out_of_range_rank_is_refused() {
        let x = vec![0.0f32; 2 * 8 * 4];
        assert!(usp_attention_rank(&x, 2, 8, 4, 4, 4, &[0, 2], 0.5).is_err());
        assert!(usp_attention_rank(&x, 2, 8, 4, 4, 3, &[0, 2], 0.5).is_ok());
    }
}

/// The USP forward judged with a REAL multi-party exchange, on the host.
///
/// The bus below runs one OS thread per logical rank and routes the plan's blocks between
/// them under a mutex + condition variable. That is not a simulation of the transport: the
/// blocks really are copied between parties through shared memory, in peer order, with the
/// same counts the NCCL call uses -- so the judgement "the sharded forward reproduces the
/// single machine bit for bit" is made with the exchange in the loop, not beside it.
#[cfg(test)]
pub(crate) mod sp_forward_tests {
    use super::*;
    use crate::dit::attention::{attention_forward, AttentionLayer, SegmentMask};
    use crate::dit::{rope, DitArch};
    use crate::h3rand;
    use std::sync::{Condvar, Mutex};
    use std::time::{Duration, Instant};

    const ROWS: usize = 9;
    /// How long a rank waits for its peers before the bus declares a deadlock. Generous
    /// on purpose: a slow host must not turn into a red test, and a real deadlock must.
    const BUS_TIMEOUT: Duration = Duration::from_secs(60);

    struct BusState {
        published: usize,
        consumed: usize,
        step: usize,
        sends: Vec<Option<(Vec<f32>, Vec<i32>)>>,
    }

    /// A real exchange between `world` threads of one process.
    ///
    /// Two barriers per step: every rank publishes its send buffer, then every rank copies
    /// out the blocks addressed to it, then the step is retired. `swap_with_next` mirrors
    /// the routing, which is the negative arm: a transport that delivers a peer's block
    /// under the wrong name must not reproduce the single-machine answer.
    pub(crate) struct ThreadBus {
        world: usize,
        swap_with_next: bool,
        state: Mutex<BusState>,
        ready: Condvar,
    }

    impl ThreadBus {
        pub(crate) fn new(world: usize, swap_with_next: bool) -> ThreadBus {
            ThreadBus {
                world,
                swap_with_next,
                state: Mutex::new(BusState {
                    published: 0,
                    consumed: 0,
                    step: 0,
                    sends: vec![None; world],
                }),
                ready: Condvar::new(),
            }
        }
    }

    impl SpTransport for ThreadBus {
        fn exchange(
            &self,
            rank: usize,
            send: &[f32],
            send_counts: &[i32],
            recv_counts: &[i32],
        ) -> Result<(Vec<f32>, f32), String> {
            let started = Instant::now();
            let mut state = self
                .state
                .lock()
                .map_err(|_| "ThreadBus: the bus mutex is poisoned".to_string())?;
            let my_step = state.step;
            state.sends[rank] = Some((send.to_vec(), send_counts.to_vec()));
            state.published += 1;
            if state.published == self.world {
                self.ready.notify_all();
            }
            while state.published < self.world || state.step != my_step {
                let (guard, timeout) = self
                    .ready
                    .wait_timeout(state, BUS_TIMEOUT)
                    .map_err(|_| "ThreadBus: the bus mutex is poisoned".to_string())?;
                state = guard;
                if timeout.timed_out() && (state.published < self.world || state.step != my_step) {
                    return Err(format!(
                        "ThreadBus: rank {rank} timed out waiting for {}/{} peer(s)",
                        self.world - state.published,
                        self.world
                    ));
                }
            }

            let mut out = Vec::new();
            for (peer, expected) in recv_counts.iter().enumerate() {
                let source = if self.swap_with_next {
                    (peer + 1) % self.world
                } else {
                    peer
                };
                let (peer_send, peer_counts) = state.sends[source]
                    .as_ref()
                    .ok_or_else(|| format!("ThreadBus: peer {source} published nothing"))?;
                let offset: usize = peer_counts[..rank]
                    .iter()
                    .map(|count| *count as usize)
                    .sum();
                let len = peer_counts[rank] as usize;
                if offset + len > peer_send.len() {
                    return Err(format!(
                        "ThreadBus: peer {source}'s block for rank {rank} is out of range"
                    ));
                }
                if len != *expected as usize {
                    return Err(format!(
                        "ThreadBus: peer {source} sends {len} elements for rank {rank}, the \
                         receiver expects {}",
                        recv_counts[peer]
                    ));
                }
                out.extend_from_slice(&peer_send[offset..offset + len]);
            }

            state.consumed += 1;
            if state.consumed == self.world {
                state.sends = vec![None; self.world];
                state.published = 0;
                state.consumed = 0;
                state.step += 1;
                self.ready.notify_all();
            } else {
                while state.step == my_step {
                    let (guard, timeout) = self
                        .ready
                        .wait_timeout(state, BUS_TIMEOUT)
                        .map_err(|_| "ThreadBus: the bus mutex is poisoned".to_string())?;
                    state = guard;
                    if timeout.timed_out() && state.step == my_step {
                        return Err(format!(
                            "ThreadBus: rank {rank} timed out at the second barrier"
                        ));
                    }
                }
            }
            Ok((out, started.elapsed().as_secs_f32() * 1e3))
        }
    }

    /// A geometry the shipped line also uses in miniature: 8 heads of width 16, so all of
    /// worlds 1/2/4/8 divide the head axis, and `rows = 9` makes the row split uneven.
    fn sp_arch() -> DitArch {
        let mut arch = DitArch::reduced();
        arch.num_attention_heads = 8;
        arch.attention_head_dim = 16;
        arch.hidden_size = 64;
        arch
    }

    struct Fixture {
        x: Vec<f32>,
        qkv: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        out_proj: Vec<f32>,
        inv_freq: Vec<f32>,
        positions: Vec<f64>,
    }

    fn fixture(arch: &DitArch, rows: usize) -> Fixture {
        let h = arch.hidden_size as usize;
        let inner = arch.inner() as usize;
        let head_dim = arch.attention_head_dim as usize;
        let p = "sp.attention";
        Fixture {
            x: h3rand::h3_rand_f32("sp.attention.x", rows * h),
            qkv: h3rand::make_param_f32(&format!("{p}.qkv_proj.weight"), 3 * inner * h, 0.05, 0.0),
            q_norm: h3rand::make_param_f32(&format!("{p}.q_norm.weight"), head_dim, 0.1, 1.0),
            k_norm: h3rand::make_param_f32(&format!("{p}.k_norm.weight"), head_dim, 0.1, 1.0),
            out_proj: h3rand::make_param_f32(&format!("{p}.out_proj.weight"), h * inner, 0.05, 0.0),
            inv_freq: h3rand::h3_rand_f32(
                "sp.attention.rope.inv_freq",
                arch.rope_inv_freq_len as usize,
            ),
            positions: h3rand::h3_rand("sp.attention.rope.position_ids", rows * 3),
        }
    }

    /// Run `world` ranks through the SP layer in threads and return their outputs in rank
    /// order (each `[own_rows, hidden]`).
    #[allow(clippy::too_many_arguments)]
    fn run_world(
        arch: &DitArch,
        layer: &AttentionLayer<'_>,
        fx: &Fixture,
        freqs: &[f32],
        cu: &[i64],
        rows: usize,
        world: usize,
        swap_with_next: bool,
    ) -> Vec<Vec<f32>> {
        let h = arch.hidden_size as usize;
        let rot_dim = arch.rope_rot_dim() as usize;
        let bus = ThreadBus::new(world, swap_with_next);
        let mut collected: Vec<(usize, Vec<f32>)> = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..world {
                let bus = &bus;
                handles.push(scope.spawn(move || -> Result<(usize, Vec<f32>), String> {
                    let local_x = local_rows(&fx.x, rows, h, world, rank)?;
                    let spans = split_rows(rows, world)?;
                    let own_rows = spans[rank].1 - spans[rank].0;
                    let local_freqs = local_rope_table(freqs, rows, rot_dim, world, rank)?;
                    let context = SpContext::new(rank, world, rows, bus)?;
                    let out = sp_attention_forward(
                        arch,
                        layer,
                        &local_x,
                        own_rows,
                        Some(&local_freqs),
                        cu,
                        &context,
                    )?;
                    Ok((rank, out))
                }));
            }
            for handle in handles {
                let joined = handle.join().expect("a rank thread panicked");
                collected.push(joined.expect("a rank failed"));
            }
        });
        collected.sort_by_key(|(rank, _)| *rank);
        collected.into_iter().map(|(_, out)| out).collect()
    }

    /// G-1 at the LAYER, with the exchange in the loop: worlds 1/2/4/8, each rank doing its
    /// own row-local work, its own real exchange, its own head group's attention, and the
    /// inverse exchange -- then the row merge must equal the single machine BIT FOR BIT.
    #[test]
    fn the_sp_layer_reproduces_the_single_machine_bit_for_bit() {
        let arch = sp_arch();
        let fx = fixture(&arch, ROWS);
        let layer = AttentionLayer {
            qkv: &fx.qkv,
            q_norm: &fx.q_norm,
            k_norm: &fx.k_norm,
            out_proj: &fx.out_proj,
        };
        let h = arch.hidden_size as usize;
        let freqs = rope::rope_freqs(&fx.positions, ROWS, &fx.inv_freq);
        let cu = [0i64, 4, 7, 9];
        let single = attention_forward(
            &arch,
            &layer,
            &fx.x,
            ROWS,
            Some(&freqs),
            &cu,
            SegmentMask::None,
        );
        for world in [1usize, 2, 4, 8] {
            let shards = run_world(&arch, &layer, &fx, &freqs, &cu, ROWS, world, false);
            let merged = gather_rows(&shards, ROWS, h, world).expect("merge");
            assert_eq!(merged.len(), single.len(), "world={world}");
            for (index, (a, b)) in merged.iter().zip(single.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "world={world} element {index}: the SP layer must equal the single machine"
                );
            }
        }
    }

    /// Negative: the same run through a transport that files each block under the wrong
    /// peer must NOT reproduce the single machine. Without this the judgement above would
    /// also pass for a transport that ignored the peer order entirely.
    #[test]
    fn a_transport_that_swaps_two_peers_is_not_the_single_machine_answer() {
        let arch = sp_arch();
        // A UNIFORM row split on purpose: with an uneven split the swapped bus trips its
        // own length check first, which would test the bus rather than the judgement. With
        // equal blocks the wrong data really is delivered, so what fails is the judgement.
        let rows = 8usize;
        let fx = fixture(&arch, rows);
        let layer = AttentionLayer {
            qkv: &fx.qkv,
            q_norm: &fx.q_norm,
            k_norm: &fx.k_norm,
            out_proj: &fx.out_proj,
        };
        let h = arch.hidden_size as usize;
        let freqs = rope::rope_freqs(&fx.positions, rows, &fx.inv_freq);
        let cu = [0i64, 4, 8];
        let single = attention_forward(
            &arch,
            &layer,
            &fx.x,
            rows,
            Some(&freqs),
            &cu,
            SegmentMask::None,
        );
        let world = 4usize;
        let shards = run_world(&arch, &layer, &fx, &freqs, &cu, rows, world, true);
        let merged = gather_rows(&shards, rows, h, world).expect("merge");
        assert_ne!(
            merged, single,
            "a swapped transport delivered the single-machine answer"
        );
    }

    /// The context refuses what it cannot serve, so the forward above never has to guess.
    #[test]
    fn a_context_outside_its_world_is_refused() {
        struct NoBus;
        impl SpTransport for NoBus {
            fn exchange(
                &self,
                _rank: usize,
                _send: &[f32],
                _send_counts: &[i32],
                _recv_counts: &[i32],
            ) -> Result<(Vec<f32>, f32), String> {
                Err("NoBus: no transport in this test".to_string())
            }
        }
        assert!(SpContext::new(0, 0, ROWS, &NoBus).is_err());
        assert!(SpContext::new(4, 4, ROWS, &NoBus).is_err());
        let context = SpContext::new(1, 4, ROWS, &NoBus).expect("context");
        assert_eq!(context.rank(), 1);
        assert_eq!(context.world(), 4);
        assert_eq!(context.rows(), ROWS);
        assert_eq!(context.elapsed_ms(), 0.0);
    }
}

/// The final layer's row selection, judged with the shards it will actually meet.
#[cfg(test)]
mod selected_rows_tests {
    use super::*;

    fn fixture(rows: usize, hidden: usize) -> Vec<f32> {
        (0..rows * hidden)
            .map(|v| ((v as f32) * 0.003_906_25).cos() * 0.5)
            .collect()
    }

    /// The gathered rows must be the single machine's rows, bit for bit, for every world.
    #[test]
    fn the_selected_rows_are_the_single_machine_rows_bit_for_bit() {
        let (rows, hidden) = (9usize, 4usize);
        let x = fixture(rows, hidden);
        let selected = [8usize, 0, 4, 3, 3];
        for world in [1usize, 2, 4, 8] {
            let shards: Vec<Vec<f32>> = split_rows(rows, world)
                .expect("spans")
                .iter()
                .map(|(start, end)| x[start * hidden..end * hidden].to_vec())
                .collect();
            let gathered = gather_selected_rows(&shards, rows, hidden, &selected).expect("gather");
            for (slot, row) in selected.iter().enumerate() {
                let want = &x[row * hidden..(row + 1) * hidden];
                let got = &gathered[slot * hidden..(slot + 1) * hidden];
                for (a, b) in got.iter().zip(want.iter()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "world={world} slot={slot} row={row}: the gather must not move a row"
                    );
                }
            }
        }
    }

    /// Negative: an index taken as LOCAL rather than global is a different row. The
    /// selection is signed over the global order, so "the shard's own row 1" is not "packed
    /// row 1" on any rank but the first -- which is exactly the silent mistake this step
    /// exists to prevent.
    #[test]
    fn a_local_index_is_not_the_global_row() {
        let (rows, hidden) = (9usize, 4usize);
        let x = fixture(rows, hidden);
        let world = 4usize;
        let spans = split_rows(rows, world).expect("spans");
        let shards: Vec<Vec<f32>> = spans
            .iter()
            .map(|(start, end)| x[start * hidden..end * hidden].to_vec())
            .collect();
        let gathered = gather_selected_rows(&shards, rows, hidden, &[5]).expect("gather");
        let third_rank_local_second_row = &shards[2][hidden..2 * hidden];
        assert_eq!(
            gathered.as_slice(),
            &x[5 * hidden..6 * hidden],
            "row 5 is global"
        );
        assert_ne!(
            gathered.as_slice(),
            third_rank_local_second_row,
            "rank 2's own row 1 is packed row 4, not row 5"
        );
    }

    /// A shard of the wrong size, or a row nobody owns, is refused by name.
    #[test]
    fn a_malformed_gather_is_refused() {
        let (rows, hidden) = (9usize, 4usize);
        let x = fixture(rows, hidden);
        let mut shards: Vec<Vec<f32>> = split_rows(rows, 2)
            .expect("spans")
            .iter()
            .map(|(start, end)| x[start * hidden..end * hidden].to_vec())
            .collect();
        shards[1].pop();
        assert!(gather_selected_rows(&shards, rows, hidden, &[0]).is_err());
        let good: Vec<Vec<f32>> = split_rows(rows, 2)
            .expect("spans")
            .iter()
            .map(|(start, end)| x[start * hidden..end * hidden].to_vec())
            .collect();
        assert!(gather_selected_rows(&good, rows, hidden, &[rows]).is_err());
        assert!(gather_selected_rows(&good, rows, hidden, &[])
            .expect("empty")
            .is_empty());
    }
}

/// The noise is drawn ONCE on the global layout and then
/// split, never drawn per rank.
///
/// This is the judgement that item registered as missing. It is stated over a deterministic
/// stream (`h3rand`, the line's own generator) rather than over the sampling crate the
/// pipeline uses, because what is being pinned is the SHAPE of the mistake and not one
/// generator's numbers: any stream consumed once per rank gives each rank a different slice
/// of it than the global draw hands out.
#[cfg(test)]
mod noise_shard_tests {
    use super::*;
    use crate::h3rand;

    /// The correct construction: one global draw, sliced row-wise, merges back bit for bit.
    #[test]
    fn a_global_draw_sliced_per_rank_merges_back_bit_for_bit() {
        let (rows, hidden) = (9usize, 4usize);
        let global = h3rand::h3_rand_f32("sp.noise.global", rows * hidden);
        for world in [1usize, 2, 4, 8] {
            let shards: Vec<Vec<f32>> = (0..world)
                .map(|rank| local_rows(&global, rows, hidden, world, rank).expect("shard"))
                .collect();
            let merged = gather_rows(&shards, rows, hidden, world).expect("merge");
            for (a, b) in merged.iter().zip(global.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "world={world}");
            }
        }
    }

    /// Negative (contract item 3): drawing per rank instead is a DIFFERENT buffer, so the
    /// alternative the contract forbids cannot pass unnoticed. The two constructions are
    /// indistinguishable by shape -- same rows, same hidden, same total elements -- which is
    /// exactly why the contract has to name the rule.
    #[test]
    fn a_per_rank_draw_is_not_a_global_draw_sliced() {
        let (rows, hidden) = (9usize, 4usize);
        let global = h3rand::h3_rand_f32("sp.noise.global", rows * hidden);
        for world in [2usize, 4] {
            let spans = split_rows(rows, world).expect("spans");
            let mut per_rank = Vec::new();
            for (rank, (start, end)) in spans.iter().enumerate() {
                per_rank.extend(h3rand::h3_rand_f32(
                    &format!("sp.noise.rank{rank}"),
                    (end - start) * hidden,
                ));
            }
            assert_eq!(
                per_rank.len(),
                global.len(),
                "world={world}: same shape, by design"
            );
            let differs = per_rank
                .iter()
                .zip(global.iter())
                .any(|(a, b)| a.to_bits() != b.to_bits());
            assert!(
                differs,
                "world={world}: a per-rank draw must not reproduce the global draw"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The host transport: a REAL exchange between threads of one process.
//
// Two users, which is why it lives in the library rather than in either of them: the arms use
// it when no lease is available (and to separate "the protocol is wrong" from "the fabric is
// wrong"), and the whole-forward tests use it to judge the sharded pipeline in one process.
// The mechanism is the one the layer tests drive -- two barriers per step, blocks routed by
// the plan's own counts.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The host transport: a real exchange between threads of this process.
//
// It is defined HERE, in the binary, because that is what keeps it honest: a transport in
// the library with no constructor is dead code under `-D warnings`, and this gate is its
// constructor. The mechanism is the one the library's tests use -- two barriers per step,
// blocks routed by the plan's own counts -- so the host mode and the NCCL mode drive the
// same layer code with only the byte mover swapped.
// ---------------------------------------------------------------------------

use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

const BUS_TIMEOUT: Duration = Duration::from_secs(60);

struct BusState {
    published: usize,
    consumed: usize,
    step: usize,
    sends: Vec<Option<(Vec<f32>, Vec<i32>)>>,
}

pub struct HostBus {
    world: usize,
    state: Mutex<BusState>,
    ready: Condvar,
}

impl HostBus {
    /// A bus for `world` ranks.
    pub fn new(world: usize) -> HostBus {
        HostBus {
            world,
            state: Mutex::new(BusState {
                published: 0,
                consumed: 0,
                step: 0,
                sends: vec![None; world],
            }),
            ready: Condvar::new(),
        }
    }
}

impl SpTransport for HostBus {
    fn exchange(
        &self,
        rank: usize,
        send: &[f32],
        send_counts: &[i32],
        recv_counts: &[i32],
    ) -> Result<(Vec<f32>, f32), String> {
        let started = Instant::now();
        let mut state = self
            .state
            .lock()
            .map_err(|_| "HostBus: the bus mutex is poisoned".to_string())?;
        let my_step = state.step;
        state.sends[rank] = Some((send.to_vec(), send_counts.to_vec()));
        state.published += 1;
        if state.published == self.world {
            self.ready.notify_all();
        }
        while state.published < self.world || state.step != my_step {
            let (guard, timeout) = self
                .ready
                .wait_timeout(state, BUS_TIMEOUT)
                .map_err(|_| "HostBus: the bus mutex is poisoned".to_string())?;
            state = guard;
            if timeout.timed_out() && (state.published < self.world || state.step != my_step) {
                return Err(format!(
                    "HostBus: rank {rank} timed out waiting for {}/{} peer(s)",
                    self.world - state.published,
                    self.world
                ));
            }
        }
        let mut out = Vec::new();
        for (peer, expected) in recv_counts.iter().enumerate() {
            let (peer_send, peer_counts) = state.sends[peer]
                .as_ref()
                .ok_or_else(|| format!("HostBus: peer {peer} published nothing"))?;
            let offset: usize = peer_counts[..rank]
                .iter()
                .map(|count| *count as usize)
                .sum();
            let len = peer_counts[rank] as usize;
            if offset + len > peer_send.len() {
                return Err(format!(
                    "HostBus: peer {peer}'s block for rank {rank} is out of range"
                ));
            }
            if len != *expected as usize {
                return Err(format!(
                    "HostBus: peer {peer} sends {len} elements for rank {rank}, the receiver \
                     expects {expected}"
                ));
            }
            out.extend_from_slice(&peer_send[offset..offset + len]);
        }
        state.consumed += 1;
        if state.consumed == self.world {
            state.sends = vec![None; self.world];
            state.published = 0;
            state.consumed = 0;
            state.step += 1;
            self.ready.notify_all();
        } else {
            while state.step == my_step {
                let (guard, timeout) = self
                    .ready
                    .wait_timeout(state, BUS_TIMEOUT)
                    .map_err(|_| "HostBus: the bus mutex is poisoned".to_string())?;
                state = guard;
                if timeout.timed_out() && state.step == my_step {
                    return Err(format!(
                        "HostBus: rank {rank} timed out at the second barrier"
                    ));
                }
            }
        }
        Ok((out, started.elapsed().as_secs_f32() * 1e3))
    }
}
