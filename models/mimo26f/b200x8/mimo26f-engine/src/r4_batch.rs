//! Bounded layer-major token metadata for the prefill migration.
//! This module does not allocate GPU storage or publish KV writes.
use crate::{Error, Result};
use std::ops::Range;

const RANKS: usize = 8;
const MAX_LOCAL_TOKENS: usize = 64;
const MAX_KV_CAPACITY: u32 = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub owner: u8,
    pub request_slot: u32,
    pub start_position: u32,
    pub token_ids: Vec<u32>,
}

/// Limits come from the validated model configuration, never from tensor shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub trunk_layers: u32,
    pub vocabulary: u32,
    pub index_topk: u32,
    pub kv_capacity: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    pub owner: u8,
    pub request_slot: u32,
    pub local_row: u32,
    pub token_id: u32,
    pub position: u32,
    pub causal_length: u32,
    pub selection_length: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    tokens: Vec<Token>,
    owner_rows: [Range<usize>; RANKS],
    limits: Limits,
}

impl Plan {
    /// Preserve the fixed request-slot-to-rank mapping used by the DP8 producer.
    /// The first GPU qualification admits c1/c8, at most 64 new tokens per rank,
    /// and the existing capacity-128 arena. Larger capacities remain explicit.
    pub fn prefill(requests: &[Request], limits: Limits) -> Result<Self> {
        if !matches!(requests.len(), 1 | RANKS) {
            return Err(error("active request count must be one or eight"));
        }
        if limits.trunk_layers == 0 || limits.vocabulary == 0 || limits.index_topk == 0 {
            return Err(error("empty model geometry"));
        }
        if limits.kv_capacity == 0 || limits.kv_capacity > MAX_KV_CAPACITY {
            return Err(error("KV capacity is outside the initial layer-major prefill contract"));
        }
        let mut ordered: Vec<_> = requests.iter().collect();
        ordered.sort_by_key(|request| request.owner);
        let mut seen = [false; RANKS];
        let mut total = 0usize;
        // Validate the entire batch before constructing any output metadata.
        for request in &ordered {
            let owner = request.owner as usize;
            if owner >= RANKS || seen[owner] {
                return Err(error("invalid or duplicate owner"));
            }
            seen[owner] = true;
            if request.request_slot != request.owner as u32 {
                return Err(error("request slot does not match its immutable owner"));
            }
            if request.token_ids.is_empty() || request.token_ids.len() > MAX_LOCAL_TOKENS {
                return Err(error("local prefill must contain one through 64 tokens"));
            }
            let end = request
                .start_position
                .checked_add(request.token_ids.len() as u32)
                .ok_or_else(|| error("position range overflow"))?;
            if end > limits.kv_capacity {
                return Err(error("prefill exceeds the existing KV capacity"));
            }
            if request
                .token_ids
                .iter()
                .any(|&token| token >= limits.vocabulary)
            {
                return Err(error("token ID is outside the checkpoint vocabulary"));
            }
            total = total
                .checked_add(request.token_ids.len())
                .ok_or_else(|| error("global token count overflow"))?;
        }
        let mut tokens = Vec::with_capacity(total);
        let mut owner_rows = std::array::from_fn(|_| 0..0);
        for request in ordered {
            let begin = tokens.len();
            for (local_row, &token_id) in request.token_ids.iter().enumerate() {
                let position = request.start_position + local_row as u32;
                let causal_length = position + 1;
                tokens.push(Token {
                    owner: request.owner,
                    request_slot: request.request_slot,
                    local_row: local_row as u32,
                    token_id,
                    position,
                    causal_length,
                    selection_length: causal_length.min(limits.index_topk),
                });
            }
            owner_rows[request.owner as usize] = begin..tokens.len();
        }
        Ok(Self {
            tokens,
            owner_rows,
            limits,
        })
    }

    pub fn tokens(&self) -> &[Token] {
        &self.tokens
    }

    /// Empty attention ranks still exist in the EP8 worker set.
    pub fn rows_for(&self, owner: u8) -> Result<&[Token]> {
        let range = self
            .owner_rows
            .get(owner as usize)
            .ok_or_else(|| error("owner is outside EP8"))?;
        Ok(&self.tokens[range.clone()])
    }

    pub fn routed_cells(&self) -> usize {
        self.tokens.len() * crate::ROUTED_TOP_K as usize
    }

    /// The execution consumer must use this order instead of repeating a model
    /// forward per token. This iterator alone is not a GPU batch implementation.
    pub fn layer_visits(&self) -> impl Iterator<Item = (u32, &Token)> {
        (0..self.limits.trunk_layers)
            .flat_map(move |layer| self.tokens.iter().map(move |token| (layer, token)))
    }
}

fn error(message: &str) -> Error {
    Error::new(format!("r4-batch: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn limits() -> Limits {
        Limits {
            trunk_layers: 78,
            vocabulary: 154_880,
            index_topk: 2048,
            kv_capacity: 128,
        }
    }

    fn request(owner: u8, start: u32, count: usize) -> Request {
        Request {
            owner,
            request_slot: owner as u32,
            start_position: start,
            token_ids: (0..count)
                .map(|row| owner as u32 * 64 + row as u32)
                .collect(),
        }
    }

    #[test]
    fn layer_major_visits_cover_the_same_token_layer_pairs_as_legacy() {
        for count in [3, 32, 64] {
            let plan = Plan::prefill(&[request(0, 0, count)], limits()).unwrap();
            let visits: Vec<_> = plan
                .layer_visits()
                .map(|(layer, row)| (layer, row.position))
                .collect();
            let legacy: BTreeSet<_> = (0..count as u32)
                .flat_map(|position| (0..78).map(move |layer| (layer, position)))
                .collect();
            assert_eq!(visits.iter().copied().collect::<BTreeSet<_>>(), legacy);
            assert_eq!(
                &visits[..count],
                &(0..count as u32)
                    .map(|position| (0, position))
                    .collect::<Vec<_>>()
            );
            assert_eq!(visits[count], (1, 0));
            assert_eq!(visits.last(), Some(&(77, count as u32 - 1)));
        }
    }

    #[test]
    fn shuffled_eight_rank_batch_has_stable_owner_local_and_global_rows() {
        let requests: Vec<_> = (0..8)
            .rev()
            .map(|owner| request(owner, owner as u32 * 2, 64))
            .collect();
        let plan = Plan::prefill(&requests, limits()).unwrap();
        assert_eq!(plan.tokens().len(), 512);
        assert_eq!(plan.routed_cells(), 4096);
        for owner in 0..8 {
            let rows = plan.rows_for(owner).unwrap();
            assert_eq!(rows.len(), 64);
            for (local, token) in rows.iter().enumerate() {
                assert_eq!(token.owner, owner);
                assert_eq!(token.request_slot, owner as u32);
                assert_eq!(token.local_row, local as u32);
                assert_eq!(token.token_id, owner as u32 * 64 + local as u32);
                assert_eq!(token.position, owner as u32 * 2 + local as u32);
                assert_eq!(plan.tokens()[owner as usize * 64 + local], *token);
            }
        }
    }

    #[test]
    fn tail_prefix_keeps_history_and_causal_selection_lengths() {
        let mut config = limits();
        config.index_topk = 64;
        let plan = Plan::prefill(&[request(7, 125, 3)], config).unwrap();
        assert_eq!(
            plan.tokens()
                .iter()
                .map(|row| row.causal_length)
                .collect::<Vec<_>>(),
            [126, 127, 128]
        );
        assert!(plan.tokens().iter().all(|row| row.selection_length == 64));
        assert_eq!(plan.rows_for(0).unwrap().len(), 0);
        assert_eq!(plan.rows_for(7).unwrap().len(), 3);
        assert!(plan.rows_for(8).is_err());
    }

    #[test]
    fn invalid_owner_geometry_and_positions_are_refused_before_lowering() {
        let mut wrong_slot = request(0, 0, 3);
        wrong_slot.request_slot = 1;
        let mut bad_token = request(0, 0, 3);
        bad_token.token_ids[0] = 154_880;
        let mut duplicate: Vec<_> = (0..8).map(|owner| request(owner, 0, 1)).collect();
        duplicate[7] = request(0, 0, 1);
        for batch in [
            vec![],
            vec![request(0, 0, 1), request(7, 0, 1)],
            duplicate,
            vec![request(8, 0, 1)],
            vec![wrong_slot],
            vec![bad_token],
            vec![request(0, 0, 0)],
            vec![request(0, 0, 65)],
            vec![request(0, 127, 2)],
            vec![request(0, u32::MAX, 1)],
        ] {
            assert!(Plan::prefill(&batch, limits()).is_err());
        }
        for config in [
            Limits {
                trunk_layers: 0,
                ..limits()
            },
            Limits {
                vocabulary: 0,
                ..limits()
            },
            Limits {
                index_topk: 0,
                ..limits()
            },
            Limits {
                kv_capacity: 0,
                ..limits()
            },
            Limits {
                kv_capacity: 129,
                ..limits()
            },
        ] {
            assert!(Plan::prefill(&[request(0, 0, 1)], config).is_err());
        }
    }
}
