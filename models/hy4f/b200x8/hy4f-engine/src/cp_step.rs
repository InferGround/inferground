//! The service side of a pooled step (context-parallel prefill, [`crate::cp_plan`]): what a rank
//! publishes before the step exchange, how every rank reads the same descriptors after it and
//! decides the same plan, and the rank's part of a pooled plan (its own prompts' rows, the rows of
//! other ranks' prompts it computes with their tokens, and the step's transfers).
//!
//! A prompt is described by its request key; its store tag is the key plus one (the store refuses
//! tag 0). Keys come from the front end's one counter, so they are the machine-wide admission
//! order the planner queues by.
use crate::cp_exchange::{transfers, Transfer};
use crate::cp_plan::{plan, Decision, Input, Pooled, PromptDesc, RankDesc, StepModel, CP_MAX_PROMPT};
use crate::cp_sync::{CpRegion, OwnPrompt, StepDescs};
use crate::{Error, Result};
use std::path::Path;

fn error(e: impl std::fmt::Display) -> Error {
    Error::new(format!("cp-step: {e}"))
}

/// The store tag of request `key`.
pub fn tag(key: u64) -> u64 {
    key.wrapping_add(1)
}

/// Whether a prompt may pool: text only and at most [`CP_MAX_PROMPT`] tokens.
pub fn poolable(len: usize, image: bool) -> bool {
    !image && len <= CP_MAX_PROMPT
}

/// A rank's part of a pooled plan, by the step's prompt indices (`descs.prompts`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RankPart {
    /// This rank's prompts in the step: (prompt, rows other ranks compute right after its prefix,
    /// rows it computes after those).
    pub own: Vec<(usize, u32, u32)>,
    /// Rows of other ranks' prompts this rank computes: (prompt, start, rows, scratch region).
    pub foreign: Vec<(usize, u32, u32, u32)>,
    /// Every transfer of the step (the same list on every rank).
    pub transfers: Vec<Transfer>,
}

/// Rank `rank`'s part of `pooled` over `prompts`.
pub fn rank_part(rank: usize, pooled: &Pooled, prompts: &[PromptDesc]) -> RankPart {
    let regions = pooled.regions(prompts);
    let mut part = RankPart { transfers: transfers(pooled, prompts), ..RankPart::default() };
    for (i, p) in prompts.iter().enumerate() {
        let slices = pooled.of_prompt(i);
        if slices.is_empty() {
            continue;
        }
        if usize::from(p.owner) == rank {
            let own = slices.iter().filter(|s| s.rank == rank).map(|s| s.rows).sum();
            let received = slices.iter().filter(|s| s.rank != rank).map(|s| s.rows).sum();
            part.own.push((i, received, own));
        }
    }
    for (s, region) in pooled.slices.iter().zip(&regions) {
        if s.rank == rank && usize::from(prompts[s.prompt].owner) != rank {
            let region = region.expect("a non-owner slice has a region");
            part.foreign.push((s.prompt, s.start, s.rows, region));
        }
    }
    part
}

/// What the planner needs of the step besides the descriptors (the same on every rank).
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub chunk_rows: usize,
    pub machine_rows: usize,
    pub idle_decode_rows: usize,
    pub drafts: bool,
}

/// The step's decision from every rank's descriptors (the same on every rank).
pub fn decide(descs: &StepDescs, shape: Shape) -> Decision {
    let input = Input {
        chunk_rows: shape.chunk_rows,
        machine_rows: shape.machine_rows,
        idle_decode_rows: shape.idle_decode_rows,
        drafts: shape.drafts,
        ranks: &descs.ranks,
        prompts: &descs.prompts,
    };
    plan(&input, &StepModel::default())
}

/// One rank's handle on the pooled plan's side region.
pub struct Pooling {
    region: CpRegion,
    rank: usize,
}

impl Pooling {
    /// Opens the side region next to the step-sync region `sync` (the front end created it).
    pub fn open(sync: &Path, rank: u8) -> Result<Self> {
        let region = CpRegion::open(&crate::cp_sync::region_path(sync), usize::from(rank)).map_err(error)?;
        Ok(Self { region, rank: usize::from(rank) })
    }

    /// Stores an admitted poolable prompt's tokens under its request slot, before the owner's next
    /// step exchange.
    pub fn store(&self, slot: u16, key: u64, prompt: &[u32]) -> Result<()> {
        self.region.store_prompt(slot, tag(key), prompt).map_err(error)
    }

    /// Publishes this rank's descriptors for exchange generation `generation`: its decode rows and
    /// decodes, and its ready prompts (key, slot, prefix, length, poolable).
    pub fn publish(&self, generation: u64, rank: RankDesc, prompts: &[(u64, u16, u32, u32, bool)]) -> Result<()> {
        let own: Vec<OwnPrompt> = prompts
            .iter()
            .map(|&(key, slot, prefix, total, poolable)| OwnPrompt { slot, key: tag(key), order: key, prefix, total, poolable })
            .collect();
        self.region.publish(generation, rank, &own).map_err(error)
    }

    /// Every rank's descriptors of generation `generation`, after its exchange.
    pub fn read(&self, generation: u64) -> Result<StepDescs> {
        self.region.read(generation).map_err(error)
    }

    /// The tokens of `rows` positions from `start` of prompt `prompt` of `descs` (another rank's).
    pub fn tokens(&self, descs: &StepDescs, prompt: usize, start: u32, rows: u32) -> Result<Vec<u32>> {
        let p = descs.prompts.get(prompt).ok_or_else(|| error("no such step prompt"))?;
        if usize::from(p.owner) == self.rank {
            return Err(error("a rank loads only other ranks' prompts"));
        }
        let mut out = Vec::with_capacity(rows as usize);
        self.region.load_tokens(usize::from(p.owner), p.slot, descs.keys[prompt], start, rows, &mut out).map_err(error)?;
        Ok(out)
    }
}

/// The request key of step prompt `prompt` (its store tag less one).
pub fn key_of(descs: &StepDescs, prompt: usize) -> u64 {
    descs.keys[prompt].wrapping_sub(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cp_plan::{pooled, CP_RANKS};

    fn prompt(owner: u8, slot: u16, order: u64, prefix: u32, total: u32) -> PromptDesc {
        PromptDesc { owner, slot, order, prefix, total, poolable: true }
    }

    /// Every prompt's computed rows are its slices, each once: the owner's own rows after the
    /// received ones, the others' as foreign rows at their slice's start.
    #[test]
    fn the_ranks_parts_compute_every_slice_once() {
        let ranks: Vec<RankDesc> = (0..CP_RANKS).map(|r| RankDesc { decode_rows: 16 * (r as u32 % 2), decodes: r as u32 % 2 }).collect();
        let prompts = [prompt(1, 3, 10, 100, 9000), prompt(6, 0, 11, 0, 4000), prompt(1, 4, 12, 2048, 2300)];
        let input = Input { chunk_rows: 2240, machine_rows: 17_920, idle_decode_rows: 192, drafts: true, ranks: &ranks, prompts: &prompts };
        let p = pooled(&input);
        let parts: Vec<RankPart> = (0..CP_RANKS).map(|r| rank_part(r, &p, &prompts)).collect();
        assert!(parts.iter().all(|x| x.transfers == parts[0].transfers));
        for (i, q) in prompts.iter().enumerate() {
            let slices = p.of_prompt(i);
            let total: u32 = slices.iter().map(|s| s.rows).sum();
            let owner = &parts[usize::from(q.owner)];
            match owner.own.iter().find(|o| o.0 == i) {
                Some(&(_, received, own)) => {
                    assert_eq!(received + own, total);
                    // The owner's rows come last.
                    if let Some(s) = slices.iter().find(|s| s.rank == usize::from(q.owner)) {
                        assert_eq!(s.start, q.prefix + received);
                        assert_eq!(s.rows, own);
                    }
                }
                None => assert_eq!(total, 0),
            }
            let mut rows: Vec<(u32, u32)> = parts
                .iter()
                .flat_map(|x| x.foreign.iter().filter(|f| f.0 == i).map(|f| (f.1, f.2)))
                .collect();
            rows.sort_unstable();
            let mut want: Vec<(u32, u32)> =
                slices.iter().filter(|s| s.rank != usize::from(q.owner)).map(|s| (s.start, s.rows)).collect();
            want.sort_unstable();
            assert_eq!(rows, want);
        }
    }

    /// Eight ranks over one side region: each stores its prompts and publishes; after the exchange
    /// every rank reads the same descriptors, decides the same plan, and loads the tokens of its
    /// foreign rows exactly as their owners stored them.
    #[test]
    fn eight_ranks_decide_the_same_plan_and_load_their_foreign_tokens() {
        let dir = std::env::temp_dir().join(format!("hy4f-cp-step-{}-{}", std::process::id(), line!()));
        std::fs::create_dir_all(&dir).unwrap();
        let sync = dir.join("sync");
        crate::cp_sync::create(&crate::cp_sync::region_path(&sync)).unwrap();
        let pools: Vec<Pooling> = (0..CP_RANKS as u8).map(|r| Pooling::open(&sync, r).unwrap()).collect();
        // Rank 2 holds a long prompt (key 7) and rank 5 a short one (key 9); the rest only decode.
        let token = |key: u64, pos: u32| (key as u32) * 100_000 + pos;
        let long: Vec<u32> = (0..9000).map(|p| token(7, p)).collect();
        let short: Vec<u32> = (0..300).map(|p| token(9, p)).collect();
        pools[2].store(4, 7, &long).unwrap();
        pools[5].store(1, 9, &short).unwrap();
        let generation = 1;
        for (r, pool) in pools.iter().enumerate() {
            let prompts: Vec<(u64, u16, u32, u32, bool)> = match r {
                2 => vec![(7, 4, 0, 9000, true)],
                5 => vec![(9, 1, 0, 300, true)],
                _ => vec![],
            };
            pool.publish(generation, RankDesc { decode_rows: 8, decodes: 2 }, &prompts).unwrap();
        }
        let shape = Shape { chunk_rows: 2240, machine_rows: 17_920, idle_decode_rows: 192, drafts: true };
        let descs: Vec<StepDescs> = pools.iter().map(|p| p.read(generation).unwrap()).collect();
        assert!(descs.iter().all(|d| *d == descs[0]));
        let decisions: Vec<Decision> = descs.iter().map(|d| decide(d, shape)).collect();
        assert!(decisions.iter().all(|d| *d == decisions[0]));
        let pooled = decisions[0].pooled.clone().expect("one long prompt on a quiet machine pools");
        let d = &descs[0];
        assert_eq!((key_of(d, 0), key_of(d, 1)), (7, 9));
        for (r, pool) in pools.iter().enumerate() {
            for &(prompt, start, rows, _) in &rank_part(r, &pooled, &d.prompts).foreign {
                let key = key_of(d, prompt);
                let got = pool.tokens(d, prompt, start, rows).unwrap();
                assert_eq!(got, (start..start + rows).map(|p| token(key, p)).collect::<Vec<_>>());
            }
        }
        // A rank never loads its own prompt, and a reused slot refuses the old tag.
        assert!(pools[2].tokens(d, 0, 0, 10).is_err());
        pools[2].store(4, 8, &long).unwrap();
        assert!(pools[3].tokens(d, 0, 0, 10).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
