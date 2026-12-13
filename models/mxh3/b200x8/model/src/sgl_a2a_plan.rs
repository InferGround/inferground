//! R4: the attention exchange of one DiT block as an ordered list of operations, with or without head groups.
//!
//! Without groups (`IG_MXH3_A2A_GROUPS` unset) the list is exactly what `attention_core` always ran: pack for the 8
//! ranks, one equal-split all-to-all, the cuDNN SDPA segments (main, pad) over the token-major exchange buffer, one
//! all-to-all back, the head merge.
//!
//! With groups (sizes in head order summing to the local head count, e.g. `7`, `4,3`, `1,1,1,1,1,1,1`) the same
//! bytes move in head groups so the transfers of one group overlap the SDPA of another:
//! - pack for `world * local_heads` virtual peers (one head each): [peer][local head][row][q,k,v][d];
//! - per group, one NCCL group of point-to-point transfers on a second stream: to every peer its rows of the
//!   group's heads, from every peer its rows into a head-major exchange buffer [local head][token][q,k,v][d];
//! - per group, the SDPA segments on that group's heads (head stride seq * 3d, token stride 3d), writing a
//!   head-major output [local head][token][d];
//! - per group, one NCCL group back: to every peer its token range of each head, from every peer its rows into
//!   [peer][local head][row][d];
//! - the head merge for `world * local_heads` virtual peers of one head: the same [row][head][d] as without groups.
//! Packing, transfers and the merge move bytes only; the SDPA reads the same values on other strides.
//!
//! Stream schedule (compute stream s, communication stream c), in host issue order:
//!   s: pack, record P | c: wait P, in 0, record I0, in 1, record I1 |
//!   for each group g: s: wait Ig, SDPA g, record Ag | c: wait Ag, out g, in g+2, record I(g+2) |
//!   c: record O | s: wait O, merge.
//! Every NCCL call of a block is on c and c starts after s reached the pack, so the communicator's operations form
//! one chain (no two of its kernels run at the same time) and every rank issues them in the same order.
//! With `overlap` off (diagnostics) the same list runs on s alone, without events.
//! English-only code.

/// `IG_MXH3_A2A_GROUPS`: the head groups of the attention exchange (unset or empty: one all-to-all each way, as
/// SGLang). Outputs are the same bytes either way when the SDPA plans are (checked by the block gate).
pub const ENV_A2A_GROUPS: &str = "IG_MXH3_A2A_GROUPS";

/// Group sizes from `v` ("7", "4,3", "4+3", "1,1,1,1,1,1,1"): positive, in head order, summing to `local_heads`.
pub fn parse_groups(v: &str, local_heads: usize) -> Result<Vec<usize>, String> {
    let sizes: Vec<usize> = v
        .split([',', '+'])
        .map(|t| t.trim().parse::<usize>().map_err(|_| format!("{ENV_A2A_GROUPS}={v}: bad group size {t:?}")))
        .collect::<Result<_, _>>()?;
    if sizes.iter().any(|&n| n == 0) || sizes.iter().sum::<usize>() != local_heads {
        return Err(format!("{ENV_A2A_GROUPS}={v}: group sizes must be positive and sum to {local_heads}"));
    }
    Ok(sizes)
}

/// `IG_MXH3_A2A_GROUPS` for `local_heads` heads per rank: None when unset or empty.
pub fn groups_from_env(local_heads: usize) -> Result<Option<Vec<usize>>, String> {
    match std::env::var(ENV_A2A_GROUPS) {
        Err(_) => Ok(None),
        Ok(v) if v.trim().is_empty() => Ok(None),
        Ok(v) => parse_groups(&v, local_heads).map(Some),
    }
}

/// One block's attention geometry (elements; `seq` = `world` * `rows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geom {
    pub world: usize,
    pub rows: usize,
    pub seq: usize,
    pub used: usize,
    pub local_heads: usize,
    pub head_dim: usize,
}

/// The block buffers the operations name (element offsets are into these).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Buf {
    Packed,
    Recv,
    Attn,
    MergeRecv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Strm {
    Compute,
    Comm,
}

/// The events of the grouped schedule: P (packed), I(g) (group g received), A(g) (group g attended), O (all sent
/// back).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ev {
    Packed,
    In(usize),
    Attn(usize),
    Out,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    In,
    Out,
}

/// One SDPA call: heads [head0, head0 + heads) of this rank, tokens [start, start + len); q at element `q` of
/// Recv (k at q + d, v at q + 2d), output at element `o` of Attn; dims / strides in [b, h, s, d] order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sdpa {
    pub head0: usize,
    pub heads: usize,
    pub start: usize,
    pub len: usize,
    pub q: usize,
    pub o: usize,
    pub dims: [i64; 4],
    pub qs: [i64; 4],
    pub os: [i64; 4],
}

/// One point-to-point transfer of an NCCL group: `count` elements at element `off` of `buf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Xfer {
    pub recv: bool,
    pub peer: usize,
    pub buf: Buf,
    pub off: usize,
    pub count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    /// pack_qkv of the block's q / k / v into Packed for `world` destinations (compute stream)
    Pack { world: usize },
    /// equal-split all-to-all of `count` elements per peer (compute stream)
    AllToAll { send: Buf, recv: Buf, count: usize },
    /// one cuDNN SDPA call (compute stream)
    Sdpa(Sdpa),
    /// usp_merge_heads from MergeRecv for `world` sources of `local_heads` heads (compute stream)
    Merge { world: usize, local_heads: usize },
    Record { ev: Ev, on: Strm },
    Wait { on: Strm, ev: Ev },
    /// one NCCL group of point-to-point transfers on `on`
    Group { phase: Phase, group: usize, on: Strm, xfers: Vec<Xfer> },
}

/// The SDPA segments (main [0, used), pad [used, seq); an empty one is left out), in that order.
fn segments(g: &Geom) -> Vec<(usize, usize)> {
    [(0, g.used), (g.used, g.seq - g.used)].into_iter().filter(|&(_, len)| len > 0).collect()
}

/// The token-major SDPA call of `attention_core` without groups.
fn sdpa_token_major(g: &Geom, start: usize, len: usize) -> Sdpa {
    let (lh, hd) = (g.local_heads, g.head_dim);
    let (row_qkv, row_o) = (lh * 3 * hd, lh * hd);
    Sdpa {
        head0: 0,
        heads: lh,
        start,
        len,
        q: start * row_qkv,
        o: start * row_o,
        dims: [1, lh as i64, len as i64, hd as i64],
        qs: [(len * row_qkv) as i64, (3 * hd) as i64, row_qkv as i64, 1],
        os: [(len * row_o) as i64, hd as i64, row_o as i64, 1],
    }
}

/// The head-major SDPA call on heads [head0, head0 + heads).
fn sdpa_head_major(g: &Geom, head0: usize, heads: usize, start: usize, len: usize) -> Sdpa {
    let (seq, hd) = (g.seq, g.head_dim);
    Sdpa {
        head0,
        heads,
        start,
        len,
        q: head0 * seq * 3 * hd + start * 3 * hd,
        o: head0 * seq * hd + start * hd,
        dims: [1, heads as i64, len as i64, hd as i64],
        qs: [(heads * seq * 3 * hd) as i64, (seq * 3 * hd) as i64, (3 * hd) as i64, 1],
        os: [(heads * seq * hd) as i64, (seq * hd) as i64, hd as i64, 1],
    }
}

/// The transfers of group `heads` (local head indices) in `phase`: every peer's sends (peer order, head order),
/// then every peer's receives (same order). The list is the same on every rank.
fn xfers(g: &Geom, phase: Phase, heads: std::ops::Range<usize>) -> Vec<Xfer> {
    let (w, lh, rows, seq, hd) = (g.world, g.local_heads, g.rows, g.seq, g.head_dim);
    let mut v = Vec::with_capacity(2 * w * heads.len());
    for recv in [false, true] {
        for peer in 0..w {
            for j in heads.clone() {
                let x = match (phase, recv) {
                    // to `peer`: its rows of head j, [peer][j][row][qkv][d]
                    (Phase::In, false) => Xfer { recv, peer, buf: Buf::Packed, off: (peer * lh + j) * rows * 3 * hd,
                                                 count: rows * 3 * hd },
                    // from `peer`: its tokens of head j, [j][token][qkv][d]
                    (Phase::In, true) => Xfer { recv, peer, buf: Buf::Recv, off: (j * seq + peer * rows) * 3 * hd,
                                                count: rows * 3 * hd },
                    // to `peer`: head j's output over the peer's tokens, [j][token][d]
                    (Phase::Out, false) => Xfer { recv, peer, buf: Buf::Attn, off: (j * seq + peer * rows) * hd,
                                                  count: rows * hd },
                    // from `peer`: the peer's head j over this rank's rows, [peer][j][row][d]
                    (Phase::Out, true) => Xfer { recv, peer, buf: Buf::MergeRecv, off: (peer * lh + j) * rows * hd,
                                                 count: rows * hd },
                };
                v.push(x);
            }
        }
    }
    v
}

/// The operations of one block's attention exchange, from the pack to the merge, in host issue order.
pub fn plan(g: &Geom, groups: Option<&[usize]>, overlap: bool) -> Vec<Op> {
    let (w, lh, hd, rows) = (g.world, g.local_heads, g.head_dim, g.rows);
    let Some(groups) = groups else {
        let mut ops = vec![Op::Pack { world: w },
                           Op::AllToAll { send: Buf::Packed, recv: Buf::Recv, count: rows * lh * 3 * hd }];
        ops.extend(segments(g).into_iter().map(|(start, len)| Op::Sdpa(sdpa_token_major(g, start, len))));
        ops.push(Op::AllToAll { send: Buf::Attn, recv: Buf::MergeRecv, count: rows * lh * hd });
        ops.push(Op::Merge { world: w, local_heads: lh });
        return ops;
    };
    let mut starts = Vec::with_capacity(groups.len());
    let mut h = 0;
    for &n in groups {
        starts.push(h..h + n);
        h += n;
    }
    let c = if overlap { Strm::Comm } else { Strm::Compute };
    let mut ops = vec![Op::Pack { world: w * lh }];
    let sync = |ops: &mut Vec<Op>, op: Op| {
        if overlap {
            ops.push(op);
        }
    };
    let group_in = |gi: usize| Op::Group { phase: Phase::In, group: gi, on: c, xfers: xfers(g, Phase::In, starts[gi].clone()) };
    sync(&mut ops, Op::Record { ev: Ev::Packed, on: Strm::Compute });
    sync(&mut ops, Op::Wait { on: Strm::Comm, ev: Ev::Packed });
    for gi in 0..groups.len().min(2) {
        ops.push(group_in(gi));
        sync(&mut ops, Op::Record { ev: Ev::In(gi), on: Strm::Comm });
    }
    for (gi, heads) in starts.iter().enumerate() {
        sync(&mut ops, Op::Wait { on: Strm::Compute, ev: Ev::In(gi) });
        for (start, len) in segments(g) {
            ops.push(Op::Sdpa(sdpa_head_major(g, heads.start, heads.len(), start, len)));
        }
        sync(&mut ops, Op::Record { ev: Ev::Attn(gi), on: Strm::Compute });
        sync(&mut ops, Op::Wait { on: Strm::Comm, ev: Ev::Attn(gi) });
        ops.push(Op::Group { phase: Phase::Out, group: gi, on: c, xfers: xfers(g, Phase::Out, heads.clone()) });
        if gi + 2 < groups.len() {
            ops.push(group_in(gi + 2));
            sync(&mut ops, Op::Record { ev: Ev::In(gi + 2), on: Strm::Comm });
        }
    }
    sync(&mut ops, Op::Record { ev: Ev::Out, on: Strm::Comm });
    sync(&mut ops, Op::Wait { on: Strm::Compute, ev: Ev::Out });
    ops.push(Op::Merge { world: w * lh, local_heads: 1 });
    ops
}

/// Elements each buffer must hold for `g` (the block allocates these at its capacity).
pub fn capacity(g: &Geom, buf: Buf) -> usize {
    let (lh, hd) = (g.local_heads, g.head_dim);
    match buf {
        Buf::Packed | Buf::Recv => g.seq * lh * 3 * hd,
        Buf::Attn | Buf::MergeRecv => g.seq * lh * hd,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Every composition of `n` (group sizes in order).
    fn compositions(n: usize) -> Vec<Vec<usize>> {
        if n == 0 {
            return vec![vec![]];
        }
        let mut out = Vec::new();
        for first in 1..=n {
            for mut rest in compositions(n - first) {
                rest.insert(0, first);
                out.push(rest);
            }
        }
        out
    }

    fn geom(used: usize) -> Geom {
        // 8 ranks x 7 heads as served; 3 rows per rank and 2 elements per head keep the simulation small
        Geom { world: 8, rows: 3, seq: 24, used, local_heads: 7, head_dim: 2 }
    }

    #[test]
    fn groups_parse_and_check_their_sum() {
        assert_eq!(parse_groups("7", 7).unwrap(), vec![7]);
        assert_eq!(parse_groups("4,3", 7).unwrap(), vec![4, 3]);
        assert_eq!(parse_groups("4+3", 7).unwrap(), vec![4, 3]);
        assert_eq!(parse_groups("1,1,1,1,1,1,1", 7).unwrap(), vec![1; 7]);
        assert_eq!(parse_groups(" 2, 2,2 ,1", 7).unwrap(), vec![2, 2, 2, 1]);
        for bad in ["", "8", "4,4", "0,7", "7,0", "a", "4,,3", "-1,8"] {
            assert!(parse_groups(bad, 7).is_err(), "{bad:?}");
        }
        assert_eq!(compositions(7).len(), 64);
    }

    /// Without groups the list is exactly the calls `attention_core` made before groups existed (the same pack,
    /// collectives, SDPA views and merge, in that order): any change here changes the serving path.
    #[test]
    fn without_groups_the_calls_are_the_original_ones() {
        let (world, lh, hd) = (8usize, 7usize, 128usize);
        for (seq, used) in [(37760usize, 37712usize), (37760, 37760), (38272, 38222), (37760, 37759)] {
            let rows = seq / world;
            let g = Geom { world, rows, seq, used, local_heads: lh, head_dim: hd };
            let (row_qkv, row_o) = (lh * 3 * hd, lh * hd);
            let seg = |start: usize, len: usize| Op::Sdpa(Sdpa {
                head0: 0, heads: lh, start, len, q: start * row_qkv, o: start * row_o,
                dims: [1, lh as i64, len as i64, hd as i64],
                qs: [(len * row_qkv) as i64, (3 * hd) as i64, row_qkv as i64, 1],
                os: [(len * row_o) as i64, hd as i64, row_o as i64, 1],
            });
            let mut want = vec![Op::Pack { world },
                                Op::AllToAll { send: Buf::Packed, recv: Buf::Recv, count: rows * lh * 3 * hd },
                                seg(0, used)];
            if seq > used {
                want.push(seg(used, seq - used));
            }
            want.push(Op::AllToAll { send: Buf::Attn, recv: Buf::MergeRecv, count: rows * lh * hd });
            want.push(Op::Merge { world, local_heads: lh });
            for overlap in [true, false] {
                assert_eq!(plan(&g, None, overlap), want, "seq {seq} used {used}");
            }
        }
    }

    fn tag(kind: u32, token: usize, head: usize, d: usize) -> u32 {
        (kind << 28) | ((token as u32) << 12) | ((head as u32) << 4) | d as u32
    }

    /// Runs `ops` on all ranks of `g` on the CPU (each op as its kernel / collective defines it) and returns
    /// every rank's merged [row][head][d]. Checks every SDPA read against the true q / k / v of its token and head,
    /// that every (head, token) is attended once, and that every access stays inside the buffer capacities.
    fn simulate(g: &Geom, ops: &[Op]) -> Vec<Vec<u32>> {
        let (w, lh, hd, rows, seq) = (g.world, g.local_heads, g.head_dim, g.rows, g.seq);
        let heads = w * lh;
        let mut bufs: Vec<HashMap<Buf, Vec<u32>>> = (0..w)
            .map(|_| [Buf::Packed, Buf::Recv, Buf::Attn, Buf::MergeRecv].into_iter()
                .map(|b| (b, vec![u32::MAX; capacity(g, b)])).collect())
            .collect();
        let mut merged = vec![vec![u32::MAX; rows * heads * hd]; w];
        let mut attended = vec![vec![0u32; lh * seq]; w];
        for op in ops {
            match op {
                Op::Pack { world: pw } => {
                    let plh = heads / pw;
                    for r in 0..w {
                        let out = bufs[r].get_mut(&Buf::Packed).unwrap();
                        for dst in 0..*pw {
                            for row in 0..rows {
                                for l in 0..plh {
                                    for kind in 0..3 {
                                        for d in 0..hd {
                                            let at = ((dst * rows + row) * plh + l) * 3 * hd + kind * hd + d;
                                            out[at] = tag(kind as u32, r * rows + row, dst * plh + l, d);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Op::AllToAll { send, recv, count } => {
                    let before: Vec<Vec<u32>> = (0..w).map(|r| bufs[r][send].clone()).collect();
                    for r in 0..w {
                        let dst = bufs[r].get_mut(recv).unwrap();
                        for q in 0..w {
                            dst[q * count..(q + 1) * count].copy_from_slice(&before[q][r * count..(r + 1) * count]);
                        }
                    }
                }
                Op::Group { xfers, .. } => {
                    // every rank holds the same list: rank r's k-th send to p meets p's k-th receive from r
                    let before: Vec<HashMap<Buf, Vec<u32>>> = bufs.clone();
                    for r in 0..w {
                        for p in 0..w {
                            let sends: Vec<&Xfer> = xfers.iter().filter(|x| !x.recv && x.peer == p).collect();
                            let recvs: Vec<&Xfer> = xfers.iter().filter(|x| x.recv && x.peer == r).collect();
                            assert_eq!(sends.len(), recvs.len(), "rank {r} -> {p}: unmatched transfers");
                            for (s, rv) in sends.iter().zip(&recvs) {
                                assert_eq!(s.count, rv.count, "rank {r} -> {p}: counts differ");
                                assert!(s.off + s.count <= capacity(g, s.buf) && rv.off + rv.count <= capacity(g, rv.buf));
                                let data = before[r][&s.buf][s.off..s.off + s.count].to_vec();
                                bufs[p].get_mut(&rv.buf).unwrap()[rv.off..rv.off + rv.count].copy_from_slice(&data);
                            }
                        }
                    }
                }
                Op::Sdpa(sd) => {
                    let [_, nh, len, d_] = sd.dims;
                    assert_eq!((nh as usize, len as usize, d_ as usize), (sd.heads, sd.len, hd));
                    let at = |base: usize, st: &[i64; 4], h: usize, t: usize, d: usize| {
                        base + h * st[1] as usize + t * st[2] as usize + d * st[3] as usize
                    };
                    for r in 0..w {
                        for h in 0..sd.heads {
                            for t in 0..sd.len {
                                let (token, head) = (sd.start + t, r * lh + sd.head0 + h);
                                for d in 0..hd {
                                    for kind in 0..3usize {
                                        let i = at(sd.q + kind * hd, &sd.qs, h, t, d);
                                        assert!(i < capacity(g, Buf::Recv));
                                        assert_eq!(bufs[r][&Buf::Recv][i], tag(kind as u32, token, head, d),
                                                   "rank {r} head {head} token {token} kind {kind} d {d}");
                                    }
                                    let o = at(sd.o, &sd.os, h, t, d);
                                    assert!(o < capacity(g, Buf::Attn));
                                    bufs[r].get_mut(&Buf::Attn).unwrap()[o] = tag(3, token, head, d);
                                }
                                attended[r][(sd.head0 + h) * seq + token] += 1;
                            }
                        }
                    }
                }
                Op::Merge { world: mw, local_heads: mlh } => {
                    assert_eq!(mw * mlh, heads);
                    for r in 0..w {
                        let x = &bufs[r][&Buf::MergeRecv];
                        for s in 0..rows {
                            for wi in 0..*mw {
                                for h in 0..*mlh {
                                    for d in 0..hd {
                                        merged[r][((s * mw + wi) * mlh + h) * hd + d] = x[((wi * rows + s) * mlh + h) * hd + d];
                                    }
                                }
                            }
                        }
                    }
                }
                Op::Record { .. } | Op::Wait { .. } => {}
            }
        }
        for r in 0..w {
            assert!(attended[r].iter().all(|&n| n == 1), "rank {r}: a (head, token) attended {:?} times",
                    attended[r].iter().find(|&&n| n != 1));
        }
        merged
    }

    /// The grouped exchange delivers to every SDPA call the same q / k / v values (token, head) as the original,
    /// and the merge gives the same bytes, for every grouping, with and without overlap, with and without a pad
    /// segment.
    #[test]
    fn every_grouping_moves_the_same_bytes() {
        for used in [24, 20, 23] {
            let g = geom(used);
            let want = simulate(&g, &plan(&g, None, true));
            for r in 0..g.world {
                for s in 0..g.rows {
                    for head in 0..g.world * g.local_heads {
                        for d in 0..g.head_dim {
                            assert_eq!(want[r][(s * g.world * g.local_heads + head) * g.head_dim + d],
                                       tag(3, r * g.rows + s, head, d));
                        }
                    }
                }
            }
            for groups in compositions(g.local_heads) {
                for overlap in [true, false] {
                    assert_eq!(simulate(&g, &plan(&g, Some(&groups), overlap)), want, "{groups:?} overlap {overlap}");
                }
            }
        }
    }

    /// What an op reads and writes, by (buffer, local head); `None` heads = every head. Qkv and Merged stand for
    /// the block's other buffers around the exchange.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Area {
        Qkv,
        B(Buf, Option<usize>),
        Merged,
    }

    fn overlaps(a: Area, b: Area) -> bool {
        match (a, b) {
            (Area::B(x, hx), Area::B(y, hy)) => x == y && (hx.is_none() || hy.is_none() || hx == hy),
            _ => a == b,
        }
    }

    /// (stream, reads, writes) of an op; Record / Wait access nothing.
    fn access(op: &Op, g: &Geom) -> (Strm, Vec<Area>, Vec<Area>) {
        let all = |b: Buf| vec![Area::B(b, None)];
        let per = |b: Buf, h0: usize, n: usize| (h0..h0 + n).map(|h| Area::B(b, Some(h))).collect::<Vec<_>>();
        match op {
            Op::Pack { .. } => (Strm::Compute, vec![Area::Qkv], all(Buf::Packed)),
            Op::AllToAll { send, recv, .. } => (Strm::Compute, all(*send), all(*recv)),
            Op::Sdpa(sd) => (Strm::Compute, per(Buf::Recv, sd.head0, sd.heads), per(Buf::Attn, sd.head0, sd.heads)),
            Op::Merge { .. } => (Strm::Compute, all(Buf::MergeRecv), vec![Area::Merged]),
            Op::Record { on, .. } | Op::Wait { on, .. } => (*on, vec![], vec![]),
            Op::Group { on, xfers, .. } => {
                let mut r = Vec::new();
                let mut wr = Vec::new();
                for x in xfers {
                    // the local head a transfer carries: [peer][head][rows] (Packed, MergeRecv) or [head][token]
                    // (Recv, Attn), `count` = one peer's rows of one head
                    let h = match x.buf {
                        Buf::Packed | Buf::MergeRecv => (x.off / x.count) % g.local_heads,
                        Buf::Recv | Buf::Attn => x.off / (x.count * g.world),
                    };
                    let a = Area::B(x.buf, Some(h));
                    if x.recv { wr.push(a) } else { r.push(a) }
                }
                (*on, r, wr)
            }
        }
    }

    /// Happens-before over a list of ops issued in order: same-stream order, and record -> wait on the record the
    /// wait sees (the last one issued before it). Returns, per op a, the bit set of the ops b > a it reaches.
    fn happens_before(ops: &[(Strm, &Op)]) -> Vec<u128> {
        let n = ops.len();
        assert!(n <= 128, "{n} ops: the bit sets hold 128");
        let mut edges = vec![Vec::new(); n];
        let mut last_on: HashMap<Strm, usize> = HashMap::new();
        let mut last_record: HashMap<Ev, usize> = HashMap::new();
        for (i, (s, op)) in ops.iter().enumerate() {
            if let Some(&p) = last_on.get(s) {
                edges[p].push(i);
            }
            last_on.insert(*s, i);
            match op {
                Op::Record { ev, .. } => {
                    last_record.insert(*ev, i);
                }
                Op::Wait { ev, .. } => {
                    let &r = last_record.get(ev).expect("a wait before any record of its event");
                    edges[r].push(i);
                }
                _ => {}
            }
        }
        // edges only go forward in issue order: one pass from the end closes them
        let mut reach = vec![0u128; n];
        for a in (0..n).rev() {
            for &b in &edges[a] {
                reach[a] |= reach[b] | (1u128 << b);
            }
        }
        reach
    }

    /// Two consecutive blocks of `one`, with the rest of the block (out_proj ... qkv GEMM, compute stream) before
    /// each: the first pair of conflicting accesses that is not ordered, or two NCCL operations that may run at once.
    fn races(g: &Geom, one: &[Op]) -> Result<(), String> {
        let rest = Op::Merge { world: 0, local_heads: 0 }; // stand-in: its accesses are given here
        let mut seq_ops: Vec<(Strm, &Op, Vec<Area>, Vec<Area>)> = Vec::new();
        for _block in 0..2 {
            seq_ops.push((Strm::Compute, &rest, vec![Area::Merged], vec![Area::Qkv]));
            for op in one {
                let (s, r, w) = access(op, g);
                seq_ops.push((s, op, r, w));
            }
        }
        let hb_in: Vec<(Strm, &Op)> = seq_ops.iter().map(|(s, op, _, _)| (*s, *op)).collect();
        let hb = happens_before(&hb_in);
        let reach = |a: usize, b: usize| hb[a] >> b & 1 == 1;
        for a in 0..seq_ops.len() {
            for b in a + 1..seq_ops.len() {
                let (_, _, ra, wa) = &seq_ops[a];
                let (_, _, rb, wb) = &seq_ops[b];
                let conflict = wa.iter().any(|x| rb.iter().chain(wb).any(|y| overlaps(*x, *y)))
                    || ra.iter().any(|x| wb.iter().any(|y| overlaps(*x, *y)));
                if conflict && !reach(a, b) {
                    return Err(format!("op {a} {:?} and op {b} {:?} race", seq_ops[a].1, seq_ops[b].1));
                }
            }
        }
        let nccl: Vec<usize> = seq_ops.iter().enumerate()
            .filter(|(_, (_, op, _, _))| matches!(op, Op::AllToAll { .. } | Op::Group { .. }))
            .map(|(i, _)| i).collect();
        for pair in nccl.windows(2) {
            if !reach(pair[0], pair[1]) {
                return Err(format!("NCCL ops {pair:?} may run at the same time"));
            }
        }
        Ok(())
    }

    #[test]
    fn the_order_check_finds_a_missing_wait() {
        // the check is not vacuous: drop any one wait of the grouped schedule and it reports a race
        let g = geom(20);
        let one = plan(&g, Some(&[2, 2, 3]), true);
        let waits: Vec<usize> = one.iter().enumerate().filter(|(_, o)| matches!(o, Op::Wait { .. })).map(|(i, _)| i)
            .collect();
        assert!(races(&g, &one).is_ok());
        assert!(!waits.is_empty());
        for i in waits {
            let mut cut = one.clone();
            let w = cut.remove(i);
            assert!(races(&g, &cut).is_err(), "dropping {w:?} went unnoticed");
        }
        // and a group's transfers on the compute stream without the events: still ordered (one stream)
        assert!(races(&g, &plan(&g, Some(&[2, 2, 3]), false)).is_ok());
    }

    /// Two consecutive blocks with the rest of the block (out_proj ... qkv GEMM, compute stream) between them:
    /// every pair of conflicting accesses is ordered, every wait sees a record of its own block, and the NCCL
    /// operations form one chain in the same order on every rank (no two run at once, none can deadlock).
    #[test]
    fn every_grouping_is_ordered_and_its_nccl_calls_form_one_chain() {
        for used in [24, 20] {
            let g = geom(used);
            let mut lists = vec![None];
            lists.extend(compositions(g.local_heads).into_iter().map(Some));
            for groups in lists {
                for overlap in [true, false] {
                    let one = plan(&g, groups.as_deref(), overlap);
                    // each wait is preceded by a record of the same event within the block
                    for (i, op) in one.iter().enumerate() {
                        if let Op::Wait { ev, .. } = op {
                            assert!(one[..i].iter().any(|o| matches!(o, Op::Record { ev: e, .. } if e == ev)),
                                    "{groups:?}: wait on {ev:?} before its record");
                        }
                    }
                    if let Err(e) = races(&g, &one) {
                        panic!("{groups:?} overlap {overlap}: {e}");
                    }
                    // the group sequence: inputs of groups in order, each output after its input
                    let phases: Vec<(Phase, usize)> = one.iter().filter_map(|op| match op {
                        Op::Group { phase, group, .. } => Some((*phase, *group)),
                        _ => None,
                    }).collect();
                    if let Some(gs) = &groups {
                        let ins: Vec<usize> = phases.iter().filter(|p| p.0 == Phase::In).map(|p| p.1).collect();
                        let outs: Vec<usize> = phases.iter().filter(|p| p.0 == Phase::Out).map(|p| p.1).collect();
                        assert_eq!(ins, (0..gs.len()).collect::<Vec<_>>());
                        assert_eq!(outs, (0..gs.len()).collect::<Vec<_>>());
                        // every group's transfers cover every peer once per head, both ways
                        for op in &one {
                            if let Op::Group { group, xfers, .. } = op {
                                assert_eq!(xfers.len(), 2 * g.world * gs[*group]);
                                for p in 0..g.world {
                                    assert_eq!(xfers.iter().filter(|x| x.peer == p && x.recv).count(), gs[*group]);
                                    assert_eq!(xfers.iter().filter(|x| x.peer == p && !x.recv).count(), gs[*group]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn group_transfers_name_their_heads() {
        // the head an access() derives from a transfer's offset is the head the transfer carries
        let g = geom(20);
        for (gi, heads) in [(0usize, 0usize..3), (1, 3..7)] {
            for phase in [Phase::In, Phase::Out] {
                let xs = xfers(&g, phase, heads.clone());
                let op = Op::Group { phase, group: gi, on: Strm::Comm, xfers: xs.clone() };
                let (_, r, w) = access(&op, &g);
                let named: Vec<usize> = r.iter().chain(&w).map(|a| match a {
                    Area::B(_, Some(h)) => *h,
                    _ => unreachable!(),
                }).collect();
                let want: Vec<usize> = (0..2 * g.world).flat_map(|_| heads.clone()).collect();
                assert_eq!(named, want, "{phase:?}");
            }
        }
    }
}
