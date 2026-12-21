//! The memory of one eager step, handed out from chunks kept for the life of the process.
//!
//! A step's scratch is the same few dozen buffers, layer after layer. Taking each from `cudaMalloc` and giving
//! them back with `cudaFree` costs hundreds of driver calls a step; torch's caching allocator, which the
//! competitor runs on, makes none once warm. This one is the same idea without a cache of sizes: first fit over
//! the free ranges of the chunks, neighbouring ranges joined when a block comes back. The launches of a step all
//! run on one stream in order, so a block can be handed out again as soon as the last launch that uses it is
//! issued, exactly as torch does on its current stream. A host copy waits for the stream first.
//!
//! This module is the bookkeeping alone, on addresses: the CUDA device gives it chunks of device memory, the
//! fake device chunks of made-up addresses.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::{Error, Result};

/// Every block starts on this boundary and takes a multiple of it (torch's caching allocator rounds to the same).
pub const ALIGN: usize = 512;
/// The chunk taken when the pool is switched on, and the least a later one holds.
pub const FIRST_CHUNK: usize = 1 << 30;
pub const CHUNK: usize = 256 << 20;

fn err(m: impl Into<String>) -> Error {
    Error::new(format!("step pool: {}", m.into()))
}

#[derive(Clone, Debug)]
struct Chunk {
    base: u64,
    len: usize,
    /// Free ranges by address: none touches another.
    free: BTreeMap<u64, usize>,
}

impl Chunk {
    fn give_back(&mut self, at: u64, len: usize) {
        let (mut at, mut len) = (at, len);
        if let Some((&p, &n)) = self.free.range(..at).next_back() {
            if p + n as u64 == at {
                self.free.remove(&p);
                (at, len) = (p, n + len);
            }
        }
        if let Some(&n) = self.free.get(&(at + len as u64)) {
            self.free.remove(&(at + len as u64));
            len += n;
        }
        self.free.insert(at, len);
    }
}

/// The pool (see the module).
#[derive(Clone, Debug, Default)]
pub struct StepPool {
    chunks: Vec<Chunk>,
    /// The blocks handed out: address, bytes and the hand-out's number.
    live: BTreeMap<u64, (usize, u64)>,
    handed: u64,
    in_use: usize,
    peak: usize,
}

impl StepPool {
    pub fn new() -> StepPool {
        StepPool::default()
    }

    /// The bytes a request for `bytes` takes.
    pub fn rounded(bytes: usize) -> usize {
        bytes.max(1).div_ceil(ALIGN) * ALIGN
    }

    /// Adds the chunk `[base, base + len)`.
    pub fn add_chunk(&mut self, base: u64, len: usize) -> Result<()> {
        if !base.is_multiple_of(ALIGN as u64) || len == 0 || !len.is_multiple_of(ALIGN) {
            return Err(err(format!("a chunk at {base:#x} of {len} bytes is not on {ALIGN}-byte boundaries")));
        }
        if self.chunks.iter().any(|c| base < c.base + c.len as u64 && c.base < base + len as u64) {
            return Err(err(format!("the chunk at {base:#x} overlaps another")));
        }
        self.chunks.push(Chunk { base, len, free: BTreeMap::from([(base, len)]) });
        Ok(())
    }

    /// A block of at least `bytes`; None when no free range of any chunk holds it.
    pub fn take(&mut self, bytes: usize) -> Option<u64> {
        let want = Self::rounded(bytes);
        for c in &mut self.chunks {
            let Some((at, len)) = c.free.iter().find(|(_, &n)| n >= want).map(|(&p, &n)| (p, n)) else { continue };
            c.free.remove(&at);
            if len > want {
                c.free.insert(at + want as u64, len - want);
            }
            self.live.insert(at, (want, self.handed));
            self.handed += 1;
            self.in_use += want;
            self.peak = self.peak.max(self.in_use);
            return Some(at);
        }
        None
    }

    /// [`StepPool::take`], taking another chunk from `grow` (bytes wanted, the chunk's address) when none has
    /// the room.
    pub fn take_or_grow(&mut self, bytes: usize, grow: impl FnOnce(usize) -> Result<u64>) -> Result<u64> {
        if let Some(p) = self.take(bytes) {
            return Ok(p);
        }
        let len = Self::rounded(bytes).max(if self.chunks.is_empty() { FIRST_CHUNK } else { CHUNK });
        let base = grow(len)?;
        self.add_chunk(base, len)?;
        self.take(bytes).ok_or_else(|| err(format!("{bytes} bytes do not fit the chunk taken for them")))
    }

    /// The number of the next hand-out: [`StepPool::release`] of it gives back everything taken from here on.
    pub fn mark(&self) -> u64 {
        self.handed
    }

    /// Takes back every block handed out since `mark` except those at the addresses `keep` (an address that is
    /// no such block is ignored). Returns the blocks taken back.
    pub fn release(&mut self, mark: u64, keep: &[u64]) -> Vec<(u64, usize)> {
        let gone: Vec<(u64, usize)> =
            self.live.iter().filter(|(p, (_, n))| *n >= mark && !keep.contains(p)).map(|(&p, &(len, _))| (p, len)).collect();
        for &(p, len) in &gone {
            self.live.remove(&p);
            self.in_use -= len;
            let c = self.chunks.iter_mut().find(|c| (c.base..c.base + c.len as u64).contains(&p)).expect("a live block lies in a chunk");
            c.give_back(p, len);
        }
        gone
    }

    /// Bytes held from the device.
    pub fn bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.len).sum()
    }

    pub fn report(&self) -> Value {
        json!({"bytes": self.bytes(), "chunks": self.chunks.len(), "peak_bytes": self.peak, "blocks_handed_out": self.handed,
               "in_use_bytes": self.in_use})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x7000_0000_0000;

    fn pool(len: usize) -> StepPool {
        let mut p = StepPool::new();
        p.add_chunk(BASE, len).unwrap();
        p
    }

    #[test]
    fn blocks_are_aligned_apart_and_reused() {
        let mut p = pool(8 * ALIGN);
        let (a, b) = (p.take(1).unwrap(), p.take(ALIGN + 1).unwrap());
        assert_eq!((a, b), (BASE, BASE + ALIGN as u64));
        assert_eq!(p.take(6 * ALIGN), None, "five are left");
        let m = p.mark();
        let c = p.take(5 * ALIGN).unwrap();
        assert_eq!(p.take(1), None);
        assert_eq!(p.release(m, &[]), vec![(c, 5 * ALIGN)]);
        assert_eq!(p.take(1), Some(c), "a block given back is handed out again");
        assert_eq!((p.report()["peak_bytes"].as_u64(), p.report()["blocks_handed_out"].as_u64()), (Some(8 * ALIGN as u64), Some(4)));
    }

    #[test]
    fn a_release_keeps_what_it_is_told_to_and_what_is_older() {
        let mut p = pool(16 * ALIGN);
        let old = p.take(ALIGN).unwrap();
        let m = p.mark();
        let (a, b, c) = (p.take(ALIGN).unwrap(), p.take(2 * ALIGN).unwrap(), p.take(ALIGN).unwrap());
        assert_eq!(p.release(m, &[b, 0x1234]), vec![(a, ALIGN), (c, ALIGN)]);
        assert_eq!(p.take(2 * ALIGN), Some(c), "past the kept one: the hole in front of it is too small");
        assert_eq!(p.release(m, &[]).len(), 2);
        assert_eq!(p.release(0, &[]), vec![(old, ALIGN)]);
        assert_eq!(p.take(16 * ALIGN), Some(BASE), "neighbours joined again");
        assert_eq!(p.report()["in_use_bytes"].as_u64(), Some(16 * ALIGN as u64));
    }

    #[test]
    fn chunks_add_room_and_never_join() {
        let mut p = pool(ALIGN);
        p.add_chunk(BASE + ALIGN as u64, ALIGN).unwrap();
        assert_eq!(p.take(2 * ALIGN), None, "two neighbouring chunks are two allocations");
        assert!(p.add_chunk(BASE, ALIGN).is_err() && p.add_chunk(BASE + 1, ALIGN).is_err() && p.add_chunk(BASE + (1 << 20), ALIGN + 1).is_err());
        let m = p.mark();
        assert_eq!((p.take(1), p.take(1), p.take(1)), (Some(BASE), Some(BASE + ALIGN as u64), None));
        p.release(m, &[]);
        assert_eq!(p.take(2 * ALIGN), None);
        assert_eq!(p.bytes(), 2 * ALIGN);
    }

    #[test]
    fn the_pool_grows_by_chunks() {
        let mut p = StepPool::new();
        let mut asked = Vec::new();
        let mut next = BASE;
        let mut take = |p: &mut StepPool, n: usize| {
            p.take_or_grow(n, |len| {
                asked.push(len);
                let at = next;
                next += len as u64 + (1 << 21);
                Ok(at)
            })
            .unwrap()
        };
        take(&mut p, 1);
        take(&mut p, FIRST_CHUNK);
        take(&mut p, FIRST_CHUNK - ALIGN);
        take(&mut p, 1);
        assert_eq!(asked, vec![FIRST_CHUNK, FIRST_CHUNK, CHUNK]);
        let e = p.take_or_grow(usize::MAX / 4, |_| Err(err("no memory"))).unwrap_err();
        assert!(e.to_string().contains("no memory"), "{e}");
    }

    /// Random takes and releases: no two blocks handed out at once share a byte, none leaves the chunks, and a
    /// release of everything leaves the chunks whole.
    #[test]
    fn no_byte_is_handed_out_twice() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let mut p = pool(64 << 20);
        let mut held: Vec<(u64, usize, u64)> = Vec::new();
        for _ in 0..20_000 {
            if rnd(3) > 0 {
                let want = 1 + rnd(1 << 20) as usize;
                let at_mark = p.mark();
                let Some(at) = p.take(want) else {
                    held.clear();
                    p.release(0, &[]);
                    continue;
                };
                let len = StepPool::rounded(want);
                assert!(at >= BASE && at + len as u64 <= BASE + (64 << 20));
                assert!(held.iter().all(|&(q, n, _)| at + len as u64 <= q || q + n as u64 <= at), "handed out twice");
                held.push((at, len, at_mark));
            } else if let Some(&(_, _, mark)) = held.get(rnd(held.len().max(1) as u64) as usize) {
                let keep = held[rnd(held.len() as u64) as usize].0;
                p.release(mark, &[keep]);
                held.retain(|&(q, _, m)| m < mark || q == keep);
            }
        }
        p.release(0, &[]);
        assert_eq!(p.take(64 << 20), Some(BASE));
    }
}
