//! Three-row transaction metadata following the approved ForwardBatch contract.
//! DSA layer inheritance remains the existing TopkChain and SparsePlan.
use crate::graph::{LayerStep, TopkChain};
use crate::r3_request::RequestLedger;
use crate::{Error, Result};
use mimo26f_kernels::mimo26f::decode::{StepParams, DECODE_PARAM_BYTES};
use mimo26f_kernels::sparse::SparsePlan;

pub(crate) fn mode_rows() -> Result<u32> {
    match std::env::var("IG_MIMO26F_R4_PREFILL") {
        Err(std::env::VarError::NotPresent) => Ok(1),
        Ok(value) if value == "0" => Ok(1),
        Ok(value) if value == "3" => Ok(3),
        Ok(value) if matches!(value.as_str(),"32"|"64") && std::env::var("IG_MIMO26F_R4_PREFILL_WIDE").as_deref()==Ok("1") => value.parse().map_err(|_|Error::new("invalid wide row count")),
        _ => Err(Error::new("IG_MIMO26F_R4_PREFILL must be 0 or 3, or explicit qualified wide mode 32 or 64")),
    }
}

pub const ROWS: usize = 3;
pub const PARAM_BYTES: usize = ROWS * DECODE_PARAM_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameId {
    pub forward_id: u64,
    pub generation: u64,
    pub owner: u8,
    pub request: u32,
    pub local_row: u8,
    pub position: u32,
}

/// Immutable host metadata; it does not submit work or publish KV rows.
#[derive(Clone, Debug)]
pub struct BatchInput<const N: usize = ROWS> {
    tokens: [u32; N],
    frames: [FrameId; N],
    params: [StepParams; N],
}
impl BatchInput<ROWS> {
    /// Validate the entire initial c1 prefix before request or forward mutation.
    pub fn prepare(
        ledger: &RequestLedger,
        current_forward_id: u64,
        owner: u8,
        request: u32,
        tokens: [u32; ROWS],
        vocab: u32,
        capacity: u32,
    ) -> Result<Self> {
        if owner != 0 || request != 0 {
            return Err(Error::new(
                "prefill initial three-row prefix requires c1 owner and request zero",
            ));
        }
        Self::prepare_matrix(
            ledger,
            current_forward_id,
            owner,
            request,
            tokens,
            vocab,
            capacity,
        )
    }
}
impl<const N: usize> BatchInput<N> {
    pub fn prepare_matrix(
        ledger: &RequestLedger,
        current_forward_id: u64,
        owner: u8,
        request: u32,
        tokens: [u32; N],
        vocab: u32,
        capacity: u32,
    ) -> Result<Self> {
        if !matches!(N, 3 | 32 | 64)
            || owner >= 8
            || request != owner as u32
            || capacity != 128
            || vocab == 0
            || tokens.iter().any(|&token| token >= vocab)
        {
            return Err(Error::new("prefill matrix prefix requires qualified rows, matching owner/request, capacity 128 and valid tokens"));
        }
        let generation = ledger.active_generation()?;
        if ledger.next_position()? != 0 {
            return Err(Error::new(
                "prefill initial matrix prefix requires an untouched request prefix",
            ));
        }
        let forward_id = current_forward_id
            .checked_add(1)
            .ok_or_else(|| Error::new("prefill global forward ID overflow"))?;
        let frames = std::array::from_fn(|row| FrameId {
            forward_id,
            generation,
            owner,
            request,
            local_row: row as u8,
            position: row as u32,
        });
        let params = std::array::from_fn(|row| StepParams {
            request,
            position: row as u32,
            valid_len: row as u32 + 1,
        });
        for value in &params {
            value
                .validate(capacity)
                .map_err(|e| Error::new(e.to_string()))?;
        }
        Ok(Self {
            tokens,
            frames,
            params,
        })
    }

    /// Call only after all consumer resources and modes have passed preflight.
    /// A failed commit never advances the global forward ID or a partial prefix.
    pub fn commit(&self, ledger: &mut RequestLedger, current_forward_id: &mut u64) -> Result<()> {
        let generation = match ledger.active_generation() {
            Ok(value) => value,
            Err(error) => {
                ledger.poison();
                return Err(error);
            }
        };
        if generation != self.frames[0].generation
            || current_forward_id.checked_add(1) != Some(self.frames[0].forward_id)
        {
            ledger.poison();
            return Err(Error::new(
                "prefill matrix prefix generation or global forward changed before commit",
            ));
        }
        ledger.stage_range(0, N as u32)?;
        *current_forward_id = self.frames[0].forward_id;
        Ok(())
    }

    pub fn tokens(&self) -> &[u32; N] {
        &self.tokens
    }
    pub fn frame(&self, row: usize) -> Result<FrameId> {
        self.frames
            .get(row)
            .copied()
            .ok_or_else(|| Error::new("prefill local row exceeds the prepared prefix"))
    }
    pub fn params_bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0; N * DECODE_PARAM_BYTES];
        for (chunk, value) in bytes.chunks_exact_mut(DECODE_PARAM_BYTES).zip(self.params) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }
    fn row(&self, frame: FrameId) -> Result<u32> {
        if self.frame(frame.local_row as usize)? != frame {
            return Err(Error::new(
                "prefill DSA frame differs in row, position, owner, request, generation or forward",
            ));
        }
        Ok(frame.local_row as u32)
    }
}

struct Stamped<T> {
    frame: FrameId,
    value: T,
}

/// One independent chain per query row, using the original layer source rules.
pub struct RowCarries<T, const N: usize = ROWS> {
    input: BatchInput<N>,
    chain: TopkChain<Stamped<T>>,
}
impl<T, const N: usize> RowCarries<T, N> {
    pub fn new(input: BatchInput<N>, plan: SparsePlan) -> Self {
        Self {
            input,
            chain: TopkChain::new(plan),
        }
    }
    pub fn begin(&mut self, layer: u16, frame: FrameId) -> Result<LayerStep> {
        let row = self.input.row(frame)?;
        if let Some((_, live)) = self.chain.carry(row) {
            if live.frame != frame {
                return Err(Error::new("prefill DSA live carry belongs to another frame"));
            }
        }
        self.chain.begin(layer, row)
    }
    pub fn publish(&mut self, layer: u16, frame: FrameId, value: T) -> Result<()> {
        let row = self.input.row(frame)?;
        self.chain.publish(layer, row, Stamped { frame, value })
    }
    pub fn carry(&self, frame: FrameId) -> Result<Option<(u16, &T)>> {
        let row = self.input.row(frame)?;
        self.chain
            .carry(row)
            .map(|(layer, live)| {
                if live.frame != frame {
                    return Err(Error::new("prefill DSA carry read belongs to another frame"));
                }
                Ok((*layer, &live.value))
            })
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn input(ledger: &RequestLedger, forward: u64) -> BatchInput {
        BatchInput::prepare(ledger, forward, 0, 0, [3, 5, 7], 154880, 128).unwrap()
    }
    #[test]
    fn three_params_keep_distinct_causal_lengths_and_legacy_decode_continues() {
        let mut ledger = RequestLedger::default();
        ledger.begin().unwrap();
        let mut forward = 37;
        let batch = input(&ledger, forward);
        assert_eq!(batch.tokens(), &[3, 5, 7]);
        let bytes = batch.params_bytes();
        assert_eq!(bytes.len(), 48);
        for row in 0..ROWS {
            let expected = StepParams {
                request: 0,
                position: row as u32,
                valid_len: row as u32 + 1,
            }
            .to_le_bytes();
            assert_eq!(&bytes[row * 16..row * 16 + 16], &expected);
            assert_eq!(batch.frame(row).unwrap().forward_id, 38);
        }
        batch.commit(&mut ledger, &mut forward).unwrap();
        assert_eq!(forward, 38);
        ledger.stage(3).unwrap();
        forward += 1;
        ledger.finish().unwrap();
        assert_eq!(ledger.begin().unwrap(), 2);
        let next = input(&ledger, forward);
        assert_eq!(next.frame(0).unwrap().generation, 2);
        assert_eq!(next.frame(2).unwrap().forward_id, 40);
        assert_eq!(bytes, batch.params_bytes());
    }
    #[test]
    fn preflight_refuses_bad_modes_tokens_overflow_and_inactive_requests() {
        let inactive = RequestLedger::default();
        assert!(BatchInput::prepare(&inactive, 0, 0, 0, [3, 5, 7], 154880, 128).is_err());
        for (owner, request, tokens, vocab, capacity, forward) in [
            (1, 0, [3, 5, 7], 154880, 128, 0),
            (0, 1, [3, 5, 7], 154880, 128, 0),
            (0, 0, [3, 5, 154880], 154880, 128, 0),
            (0, 0, [3, 5, 7], 0, 128, 0),
            (0, 0, [3, 5, 7], 154880, 127, 0),
            (0, 0, [3, 5, 7], 154880, 128, u64::MAX),
        ] {
            let mut ledger = RequestLedger::default();
            ledger.begin().unwrap();
            assert!(
                BatchInput::prepare(&ledger, forward, owner, request, tokens, vocab, capacity)
                    .is_err()
            );
            assert_eq!(ledger.active_generation().unwrap(), 1);
            ledger.stage(0).unwrap();
        }
    }
    #[test]
    fn consumed_prefix_is_refused_before_preparation_and_late_commit_poisoned() {
        let mut ledger = RequestLedger::default();
        assert!(ledger.next_position().is_err());
        ledger.begin().unwrap();
        let batch = input(&ledger, 0);
        ledger.stage(0).unwrap();
        assert_eq!(ledger.next_position().unwrap(), 1);
        assert!(BatchInput::prepare(&ledger, 0, 0, 0, [3, 5, 7], 154880, 128).is_err());
        assert_eq!(ledger.next_position().unwrap(), 1);
        let mut forward = 0;
        assert!(batch.commit(&mut ledger, &mut forward).is_err());
        assert_eq!(forward, 0);
        assert!(ledger.next_position().is_err());
        assert!(ledger.begin().is_err());
    }

    #[test]
    fn stale_and_repeated_commits_do_not_advance_global_forward() {
        let mut ledger = RequestLedger::default();
        ledger.begin().unwrap();
        let batch = input(&ledger, 0);
        let mut forward = 1;
        assert!(batch.commit(&mut ledger, &mut forward).is_err());
        assert_eq!(forward, 1);
        assert!(ledger.active_generation().is_err());
        let mut ledger = RequestLedger::default();
        ledger.begin().unwrap();
        let batch = input(&ledger, 0);
        let mut forward = 0;
        batch.commit(&mut ledger, &mut forward).unwrap();
        assert!(batch.commit(&mut ledger, &mut forward).is_err());
        assert_eq!(forward, 1);
        assert!(ledger.active_generation().is_err());
        let mut ledger = RequestLedger::default();
        ledger.begin().unwrap();
        let batch = input(&ledger, 0);
        ledger.stage(0).unwrap();
        ledger.finish().unwrap();
        ledger.begin().unwrap();
        let mut forward = 0;
        assert!(batch.commit(&mut ledger, &mut forward).is_err());
        assert_eq!(forward, 0);
    }
    #[test]
    fn dsa_frames_reject_cross_row_owner_position_request_generation_and_forward() {
        let mut ledger = RequestLedger::default();
        ledger.begin().unwrap();
        let batch = input(&ledger, 0);
        let frame = batch.frame(0).unwrap();
        let mut carries = RowCarries::new(
            batch.clone(),
            SparsePlan::from_full_layers(4, &[0, 2]).unwrap(),
        );
        carries.publish(0, frame, 11u32).unwrap();
        for wrong in [
            FrameId {
                local_row: 1,
                ..frame
            },
            FrameId { owner: 1, ..frame },
            FrameId {
                position: 1,
                ..frame
            },
            FrameId {
                request: 1,
                ..frame
            },
            FrameId {
                generation: 2,
                ..frame
            },
            FrameId {
                forward_id: 2,
                ..frame
            },
            FrameId {
                local_row: 3,
                ..frame
            },
        ] {
            assert!(carries.begin(1, wrong).is_err());
            assert!(carries.publish(0, wrong, 99).is_err());
            assert!(carries.carry(wrong).is_err());
        }
        assert_eq!(
            carries.begin(1, frame).unwrap(),
            LayerStep::Reuse { from: 0 }
        );
        assert_eq!(carries.carry(frame).unwrap(), Some((0, &11)));
        assert!(carries.begin(1, batch.frame(1).unwrap()).is_err());
        carries.publish(2, frame, 22).unwrap();
        assert!(carries.begin(1, frame).is_err());
        assert_eq!(
            carries.begin(3, frame).unwrap(),
            LayerStep::Reuse { from: 2 }
        );
        assert!(carries.publish(3, frame, 33).is_err());
    }
    #[test]
    fn all_rows_follow_the_original_layer_plan_without_sharing_handles() {
        let mut ledger = RequestLedger::default();
        let mut forward = 0;
        for generation in 1..=3 {
            ledger.begin().unwrap();
            let batch = input(&ledger, forward);
            batch.commit(&mut ledger, &mut forward).unwrap();
            let mut carries = RowCarries::new(
                batch.clone(),
                SparsePlan::from_full_layers(4, &[0, 2]).unwrap(),
            );
            for layer in 0..4 {
                for row in 0..ROWS {
                    let frame = batch.frame(row).unwrap();
                    assert_eq!(frame.generation, generation);
                    match carries.begin(layer, frame).unwrap() {
                        LayerStep::Compute => carries
                            .publish(layer, frame, (generation, row, layer))
                            .unwrap(),
                        LayerStep::Reuse { from } => assert_eq!(
                            carries.carry(frame).unwrap(),
                            Some((from, &(generation, row, from)))
                        ),
                    }
                }
            }
            for position in 3..18 {
                ledger.stage(position).unwrap();
                forward += 1;
            }
            ledger.finish().unwrap();
        }
        assert_eq!(forward, 48);
    }
}

#[cfg(test)]
mod matrix_state_tests {
    use super::*;
    fn verify<const N: usize>() {
        for owner in 0..8u8 {
            let mut ledger = RequestLedger::default();
            let mut forward = 0;
            for generation in 1..=3 {
                ledger.begin().unwrap();
                let input = BatchInput::<N>::prepare_matrix(
                    &ledger,
                    forward,
                    owner,
                    owner as u32,
                    std::array::from_fn(|row| 3 + row as u32),
                    154880,
                    128,
                )
                .unwrap();
                let params = input.params_bytes();
                assert_eq!(params.len(), N * DECODE_PARAM_BYTES);
                for (row, chunk) in params.chunks_exact(DECODE_PARAM_BYTES).enumerate() {
                    let expected = StepParams {
                        request: owner as u32,
                        position: row as u32,
                        valid_len: row as u32 + 1,
                    };
                    assert_eq!(chunk, expected.to_le_bytes());
                    assert_eq!(
                        input.frame(row).unwrap(),
                        FrameId {
                            forward_id: forward + 1,
                            generation,
                            owner,
                            request: owner as u32,
                            local_row: row as u8,
                            position: row as u32
                        }
                    );
                }
                assert!(input.frame(N).is_err());
                input.commit(&mut ledger, &mut forward).unwrap();
                assert_eq!(ledger.next_position().unwrap(), N as u32);
                let mut carries = RowCarries::new(
                    input.clone(),
                    SparsePlan::from_full_layers(4, &[0, 2]).unwrap(),
                );
                for layer in 0..4 {
                    for row in 0..N {
                        let frame = input.frame(row).unwrap();
                        match carries.begin(layer, frame).unwrap() {
                            LayerStep::Compute => carries
                                .publish(layer, frame, (generation, owner, row, layer))
                                .unwrap(),
                            LayerStep::Reuse { from } => assert_eq!(
                                carries.carry(frame).unwrap(),
                                Some((from, &(generation, owner, row, from)))
                            ),
                        }
                        let wrong = FrameId {
                            local_row: ((row + 1) % N) as u8,
                            ..frame
                        };
                        assert!(carries.begin(layer, wrong).is_err());
                        assert!(carries.carry(wrong).is_err());
                    }
                }
                ledger.stage(N as u32).unwrap();
                forward += 1;
                ledger.finish().unwrap();
            }
            assert_eq!(forward, 6);
        }
    }
    #[test]
    fn each_qualified_local_batch_retains_all_row_request_and_generation_identities() {
        verify::<3>();
        verify::<32>();
        verify::<64>();
    }
    #[test]
    fn wide_preflight_refuses_foreign_shape_capacity_tokens_and_consumed_prefix() {
        let mut ledger = RequestLedger::default();
        ledger.begin().unwrap();
        for (owner, request, capacity, vocab) in [
            (8, 8, 128, 154880),
            (1, 0, 128, 154880),
            (0, 1, 128, 154880),
            (0, 0, 127, 154880),
            (0, 0, 128, 3),
        ] {
            assert!(BatchInput::<64>::prepare_matrix(
                &ledger, 0, owner, request, [3; 64], vocab, capacity
            )
            .is_err());
            assert_eq!(ledger.next_position().unwrap(), 0);
        }
        assert!(BatchInput::<1>::prepare_matrix(&ledger, 0, 0, 0, [3; 1], 154880, 128).is_err());
        assert!(BatchInput::<4>::prepare_matrix(&ledger, 0, 0, 0, [3; 4], 154880, 128).is_err());
        assert!(
            BatchInput::<64>::prepare_matrix(&ledger, u64::MAX, 0, 0, [3; 64], 154880, 128)
                .is_err()
        );
        ledger.stage(0).unwrap();
        assert!(BatchInput::<32>::prepare_matrix(&ledger, 0, 0, 0, [3; 32], 154880, 128).is_err());
        assert_eq!(ledger.next_position().unwrap(), 1);
    }
}

pub(crate) fn short_indexer_flag(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(Error::new("IG_MIMO26F_R4_INDEXER_SKIP_ALL_SELECTED must be 0 or 1")),
    }
}

pub(crate) fn short_indexer_from_env() -> Result<bool> {
    match std::env::var("IG_MIMO26F_R4_INDEXER_SKIP_ALL_SELECTED") {
        Ok(value) => short_indexer_flag(Some(&value)),
        Err(std::env::VarError::NotPresent) => short_indexer_flag(None),
        Err(_) => Err(Error::new("IG_MIMO26F_R4_INDEXER_SKIP_ALL_SELECTED must be ASCII")),
    }
}

pub(crate) fn short_indexer_admitted(
    enabled: bool,
    ascending: bool,
    pinned: bool,
    key_len: u32,
    topk: u32,
) -> bool {
    enabled && ascending && !pinned && key_len > 0 && topk > 0 && key_len <= topk
}

#[cfg(test)]
mod short_indexer_tests {
    use super::*;

    #[test]
    fn short_indexer_requires_exact_dense_set_and_explicit_opt_in() {
        assert!(!short_indexer_flag(None).unwrap());
        assert!(!short_indexer_flag(Some("0")).unwrap());
        assert!(short_indexer_flag(Some("1")).unwrap());
        for invalid in ["", "true", "2", " 1", "1 "] {
            assert!(short_indexer_flag(Some(invalid)).is_err());
        }
        for length in [1, 3, 18, 96, 2048] {
            assert!(short_indexer_admitted(true, true, false, length, 2048));
            assert!(!short_indexer_admitted(false, true, false, length, 2048));
            assert!(!short_indexer_admitted(true, false, false, length, 2048));
            assert!(!short_indexer_admitted(true, true, true, length, 2048));
        }
        assert!(!short_indexer_admitted(true, true, false, 0, 2048));
        assert!(!short_indexer_admitted(true, true, false, 1, 0));
        assert!(!short_indexer_admitted(true, true, false, 2049, 2048));
    }
}

pub(crate) fn prefix_owner_mode(owned: bool, owner: u8, request: u32) -> Result<()> {
    if if owned { owner >= 8 || request != u32::from(owner) } else { owner != 0 || request != 0 } {
        return Err(Error::new("prefill prefix owner/request does not match the explicit mode"));
    }
    Ok(())
}
#[cfg(test)]
mod owned_prefix_admission_tests {
    use super::*;
    #[test]
    fn all_eight_owned_slots_are_distinct_and_default_c1_is_retained() {
        prefix_owner_mode(false,0,0).unwrap();
        for owner in 0..8 {
            prefix_owner_mode(true,owner,u32::from(owner)).unwrap();
            assert!(prefix_owner_mode(true,owner,u32::from(owner)+1).is_err());
            if owner != 0 { assert!(prefix_owner_mode(false,owner,u32::from(owner)).is_err()); }
        }
        assert!(prefix_owner_mode(true,8,8).is_err());
        assert!(prefix_owner_mode(false,0,1).is_err());
    }
}
