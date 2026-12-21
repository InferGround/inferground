//! Decode graph and scheduling: the layer plan, the same-forward top-k chain, and the
//! `T` bucket arithmetic that keeps decode shapes stable.
//!
//! The layer classification itself is **not** re-derived here: [`SparsePlan`] is the
//! single source of truth for "this layer owns an indexer" versus "this layer reuses the
//! preceding full layer's index set", and it already refuses a plan whose first layer is
//! shared. This module adds what decode scheduling needs on top:
//!
//! * [`layer_plan`] pairs each layer with its MLP branch (`mlp_schedule`, the MoE schedule) so the
//!   scheduler has one table to walk;
//! * [`TopkChain`] is the host twin of the reference runtime's index-set rule (`tf:388,426-428`): a
//!   shared layer that reaches this forward **without** a live index buffer fails loudly,
//!   and only a full layer may publish one. "Silently recomputing" and "silently zeroing"
//!   are both rejected;
//! * [`candidate_width`] / [`bucket_for`] implement the decision that `T` drives the
//!   kernel through `valid_len` and a power-of-two candidate width rather than through the
//!   captured shape.
//!
//! Graph capture itself (`DecodeStep`) belongs to a later step; this file owns the
//! scheduling state it will drive.

use mimo26f_kernels::moe::{mlp_schedule, LayerMlp};
use mimo26f_kernels::sparse::{LayerKind, SparsePlan};

use crate::Error;

/// One layer's schedule entry: which MLP branch it uses and where its index set comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LayerPlan {
    /// True for the first `first_dense` layers (dense MLP, 12288 wide).
    pub dense: bool,
    /// `Full` when the layer owns an indexer, `Shared` when it reuses a preceding one.
    pub kind: LayerKind,
}

/// Build the layer table for `num_layers` layers. The full set comes from the checkpoint
/// config (`indexer_types`), the dense count from `first_k_dense_replace`.
pub fn layer_plan(
    num_layers: u16,
    first_dense: u32,
    full_layers: &[u16],
) -> Result<Vec<LayerPlan>, Error> {
    if first_dense as u16 > num_layers {
        return Err(Error::new(format!(
            "graph: first_dense {first_dense} exceeds {num_layers} layers"
        )));
    }
    let sparse = SparsePlan::from_full_layers(num_layers, full_layers)
        .map_err(|e| Error::new(format!("graph: layer classification refused: {e}")))?;
    let mlp = mlp_schedule(num_layers as u32, first_dense);
    let mut out = Vec::with_capacity(num_layers as usize);
    for layer in 0..num_layers {
        let kind = sparse
            .kind(layer)
            .map_err(|e| Error::new(format!("graph: layer {layer}: {e}")))?;
        let dense = mlp.get(layer as usize).copied() == Some(LayerMlp::Dense);
        out.push(LayerPlan { dense, kind });
    }
    Ok(out)
}

/// What a layer must do with the index set when the forward reaches it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayerStep {
    /// The layer computes and publishes its own index set.
    Compute,
    /// The layer consumes the indices published by `from`.
    Reuse { from: u16 },
}

/// The runtime index-set rule: the index set is produced by full layers and consumed by the
/// shared layers that follow them **within one forward pass**. A shared layer reached with
/// no live set is an error, never a silent recompute or a zero fill.
///
/// Batching makes the carry **per sequence**: a batch packs `B` sequences into one forward, and
/// a single shared carry would let sequence 1's shared layers consume sequence 0's index
/// set. `seq` indexes the sequence inside the packed batch (`0..B`), and every error text
/// names both the layer and the sequence.
///
/// `T` is the buffer handle type: the host twin tests use a plain value, the device path
/// uses its buffer type.
#[derive(Clone, Debug)]
pub struct TopkChain<T> {
    plan: SparsePlan,
    /// One carry slot per sequence of the current forward; grown on demand by `begin` /
    /// `publish` so a caller that starts at sequence 1 still gets a named refusal rather
    /// than a panic.
    carry: Vec<Option<(u16, T)>>,
    published: u32,
    consumed: u32,
}

impl<T> TopkChain<T> {
    pub fn new(plan: SparsePlan) -> Self {
        Self {
            plan,
            carry: Vec::new(),
            published: 0,
            consumed: 0,
        }
    }

    /// Start a forward pass: every sequence's carry must be empty again.
    pub fn reset_forward(&mut self) {
        self.carry.clear();
    }

    /// Make the slot for `seq` exist (without publishing anything into it).
    fn ensure_seq(&mut self, seq: u32) {
        let want = seq as usize + 1;
        if self.carry.len() < want {
            self.carry.resize_with(want, || None);
        }
    }

    /// Announce that the forward reached `layer` of sequence `seq`.
    pub fn begin(&mut self, layer: u16, seq: u32) -> Result<LayerStep, Error> {
        self.ensure_seq(seq);
        match self
            .plan
            .kind(layer)
            .map_err(|e| Error::new(format!("graph: layer {layer}: {e}")))?
        {
            LayerKind::Full => Ok(LayerStep::Compute),
            LayerKind::Shared { reuse_from } => {
                match self.carry[seq as usize].as_ref() {
                    Some((from, _)) if *from == reuse_from => {
                        self.consumed += 1;
                        Ok(LayerStep::Reuse { from: reuse_from })
                    }
                    Some((from, _)) => Err(Error::new(format!(
                        "graph: layer {layer} of sequence {seq} must reuse layer {reuse_from} \
                         but the live set is from layer {from}"
                    ))),
                    None => Err(Error::new(format!(
                        "graph: shared layer {layer} of sequence {seq} has no index set in this \
                         forward (reuse_from {reuse_from}); refusing to recompute or zero it"
                    ))),
                }
            }
        }
    }

    /// Publish the index set a **full** layer just computed for sequence `seq`. Shared
    /// layers may not publish.
    pub fn publish(&mut self, layer: u16, seq: u32, indices: T) -> Result<(), Error> {
        self.ensure_seq(seq);
        match self
            .plan
            .kind(layer)
            .map_err(|e| Error::new(format!("graph: layer {layer}: {e}")))?
        {
            LayerKind::Full => {
                self.carry[seq as usize] = Some((layer, indices));
                self.published += 1;
                Ok(())
            }
            LayerKind::Shared { reuse_from } => Err(Error::new(format!(
                "graph: shared layer {layer} of sequence {seq} cannot publish an index set \
                 (it reuses layer {reuse_from})"
            ))),
        }
    }

    /// The live set of sequence `seq`, if any: `(producing layer, handle)`.
    pub fn carry(&self, seq: u32) -> Option<&(u16, T)> {
        self.carry.get(seq as usize).and_then(Option::as_ref)
    }

    /// How many (full layer, sequence) pairs published and how many (shared layer,
    /// sequence) pairs consumed, for reporting.
    pub fn stats(&self) -> (u32, u32) {
        (self.published, self.consumed)
    }
}

/// The candidate width a decode step must size its top-k buffers to: the next power of two
/// at or above `max_tokens`.
pub fn candidate_width(max_tokens: u32) -> u32 {
    if max_tokens <= 1 {
        return 1;
    }
    max_tokens.next_power_of_two()
}

/// The bucket a given history length falls in, `ceil(log2(valid_len))`. Two lengths in the
/// same bucket run on the same captured graph; the bucket boundary cases are gated by
/// G-W6-6.
pub fn bucket_for(valid_len: u32, max_tokens: u32) -> Result<u32, Error> {
    if valid_len == 0 {
        return Err(Error::new("graph: valid_len must be positive"));
    }
    if valid_len > max_tokens {
        return Err(Error::new(format!(
            "graph: valid_len {valid_len} exceeds max_tokens {max_tokens}"
        )));
    }
    Ok(32 - (valid_len - 1).leading_zeros())
}

/// Parameters of one decode step. `valid_len` drives the mask and the top-k threshold.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DecodeParams {
    pub request: u32,
    pub position: u32,
    pub valid_len: u32,
}

impl DecodeParams {
    pub fn validate(&self, max_tokens: u32) -> Result<(), Error> {
        if self.valid_len == 0 || self.valid_len > max_tokens {
            return Err(Error::new(format!(
                "graph: valid_len {} is outside 1..={max_tokens}",
                self.valid_len
            )));
        }
        if self.position >= self.valid_len {
            return Err(Error::new(format!(
                "graph: position {} must be below valid_len {}",
                self.position, self.valid_len
            )));
        }
        Ok(())
    }

    /// The bucket this step runs in.
    pub fn bucket(&self, max_tokens: u32) -> Result<u32, Error> {
        self.validate(max_tokens)?;
        bucket_for(self.valid_len, max_tokens)
    }
}
