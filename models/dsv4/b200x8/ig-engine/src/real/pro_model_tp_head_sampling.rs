//! Greedy device sampling and event-fenced host delivery after graph replay.
use super::*;
use crate::real::pro_ops::ProOperatorOwner;

pub(in crate::real::pro_model) const RESULT_BYTES: usize = MAX_LOCAL * 8;

/// One in-flight compact readback per TP8 worker.
#[allow(dead_code)]
pub(in crate::real::pro_model) struct B32TailSampler {
    owner: ProOperatorOwner,
    shape: GraphHeadRows,
    pairs: DeviceBuf,
    host: DeviceBuf,
    ready: Option<XEvent>,
}

#[allow(dead_code)]
impl B32TailSampler {
    pub(in crate::real::pro_model) fn new(owner: &ProOperatorOwner, rows: usize) -> Result<Self> {
        let shape = GraphHeadRows::new(rows)?;
        let bytes = rows * 8;
        owner.budget(bytes as u64)?;
        Ok(Self {
            owner: owner.child(),
            shape,
            pairs: DeviceBuf::alloc(bytes)?,
            host: DeviceBuf::alloc_pinned(bytes)?,
            ready: Some(XEvent::new()?),
        })
    }

    pub(in crate::real::pro_model) fn pairs(&self) -> &DeviceBuf {
        &self.pairs
    }

    /// R2 E-21: lane `lane` of a two-lane sampler `merged` (`[lane 0 | lane 1]`
    /// rows): its pairs are a view of that half, which `merged` writes; this
    /// sampler only hands that half to readers and never samples itself.
    pub(in crate::real::pro_model) fn lane_of(merged: &Self, lane: usize) -> Result<Self> {
        let lanes = super::VERIFY_HEAD_ROWS / 32;
        let rows = merged.shape.local / lanes;
        if merged.shape.local % lanes != 0 || lane >= lanes {
            return Err("Pro TP8 sampler lane view needs a two-lane sampler".into());
        }
        Self::part_of(&merged.owner, &merged.pairs, rows, lane)
    }

    /// R3 9.38: a sampler over rows `[index * rows, (index + 1) * rows)` of a
    /// pairs buffer some owner keeps alive: one verify head pass (which samples
    /// into it), or one lane (which only hands its rows to readers).
    pub(in crate::real::pro_model) fn part_of(
        owner: &ProOperatorOwner, pairs: &DeviceBuf, rows: usize, index: usize,
    ) -> Result<Self> {
        let bytes = rows * 8;
        if rows == 0 || (index + 1) * bytes > pairs.bytes() {
            return Err("Pro TP8 sampler part lies outside its pairs buffer".into());
        }
        Ok(Self {
            owner: owner.child(),
            shape: GraphHeadRows::new(rows)?,
            pairs: DeviceBuf::from_dev_ptr(pairs.ptr_at(index * bytes).cast_mut(), bytes),
            host: DeviceBuf::alloc_pinned(bytes)?,
            ready: Some(XEvent::new()?),
        })
    }

    /// # Safety
    /// Keep the sampler and head alive until sampling on the replay origin drains.
    pub(in crate::real::pro_model) unsafe fn enqueue_pairs(
        &mut self, head: &TpHead, rank: ProRank, stream: &SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        if head.gathered_logits.bytes() < self.shape.global * VOCAB * 2 {
            return Err("Pro TP8 sample requires the complete resident bucket logits".into());
        }
        stream.require_outside_capture()?;
        let offset = self.shape.offset(rank);
        // Reuse the eager sampler's rank-major BF16 read and first-token tie rule.
        unsafe {
            ig_kernels::pro_head_argmax_on(
                &mut self.pairs, &head.gathered_logits, self.shape.global as u32, offset as u32,
                self.shape.local as u32, stream,
            )?
        };
        Ok(())
    }

    /// R2 D-3: the same argmax inside a capture, between two head passes of an
    /// MTP verify graph (the second projection overwrites the gathered logits).
    ///
    /// # Safety
    /// The head projection precedes this on the same stream; keep the sampler
    /// and head alive through graph destruction.
    pub(in crate::real::pro_model) unsafe fn enqueue_pairs_on_graph(
        &mut self, head: &TpHead, rank: ProRank, stream: &SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        if head.gathered_logits.bytes() < self.shape.global * VOCAB * 2 {
            return Err("Pro TP8 sample requires the complete resident bucket logits".into());
        }
        let offset = self.shape.offset(rank);
        unsafe {
            ig_kernels::pro_head_argmax_on(
                &mut self.pairs, &head.gathered_logits, self.shape.global as u32, offset as u32,
                self.shape.local as u32, stream,
            )?
        };
        Ok(())
    }

    /// # Safety
    /// The head graph has enqueued replay on this stream. A later projection
    /// must wait for this borrow to end before overwriting its gathered logits.
    pub(in crate::real::pro_model) unsafe fn enqueue_after_replay<'a>(
        &'a mut self, head: &'a TpHead, rank: ProRank, stream: &'a SideStream,
    ) -> Result<PendingB32Tokens<'a>> {
        let enqueued = (|| -> Result<()> {
            unsafe {
                self.enqueue_pairs(head, rank, stream)?;
                ig_kernels::d2h_async_on(&self.host, 0, &self.pairs, 0, self.shape.local * 8, stream)?;
            }
            self.ready.as_ref().expect("resident TP8 event").record_on(stream)?;
            Ok(())
        })();
        if let Err(error) = enqueued {
            if let Err(drain_error) = stream.synchronize() {
                eprintln!("Pro TP8 sampler could not drain its failed submission: {drain_error}");
                std::process::abort();
            }
            return Err(error.into());
        }
        Ok(PendingB32Tokens { state: self, _head: head, stream, drained: false })
    }
}

impl Drop for B32TailSampler {
    fn drop(&mut self) {
        if let Some(event) = self.ready.take() {
            if let Err(error) = event.destroy() {
                eprintln!("Pro TP8 sampler event destruction failed: {error}");
            }
        }
    }
}

#[allow(dead_code)]
pub(in crate::real::pro_model) struct PendingB32Tokens<'a> {
    state: &'a mut B32TailSampler,
    _head: &'a TpHead,
    stream: &'a SideStream,
    drained: bool,
}

#[allow(dead_code)]
impl PendingB32Tokens<'_> {
    pub(in crate::real::pro_model) fn is_ready(&self) -> Result<bool> {
        self.state.owner.check()?;
        Ok(self.state.ready.as_ref().expect("resident TP8 event").query_ready()?)
    }

    pub(in crate::real::pro_model) fn finish(mut self) -> Result<[Option<i32>; MAX_LOCAL]> {
        self.state.owner.check()?;
        self.state.ready.as_ref().expect("resident TP8 event").sync()?;
        self.drained = true;
        let rows = self.state.shape.local;
        let bytes = self.state.host.host_bytes(rows * 8).ok_or("Pro TP8 pinned stage is absent")?;
        let mut tokens = [None; MAX_LOCAL];
        super::super::sampled_head::decode_bucket_pairs(bytes, &mut tokens, rows, rows)?;
        Ok(tokens)
    }
}

impl Drop for PendingB32Tokens<'_> {
    fn drop(&mut self) {
        if !self.drained {
            // The caller can abandon a token response while earlier GPU work
            // still owns these buffers. Drain this stream before their reuse.
            if let Err(error) = self.stream.synchronize() {
                eprintln!("Pro abandoned TP8 sampler could not drain: {error}");
                std::process::abort();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b32_tp_head_readback_is_exact_compact_and_rejects_invalid_tokens() {
        let mut bytes = [0; RESULT_BYTES];
        for (index, pair) in bytes.chunks_exact_mut(8).enumerate() {
            pair[..4].copy_from_slice(&1.25_f32.to_ne_bytes());
            pair[4..].copy_from_slice(&(VOCAB as u32 - 1 - index as u32).to_ne_bytes());
        }
        let mut tokens = [None; MAX_LOCAL];
        super::super::super::sampled_head::decode_pairs(&bytes, &mut tokens).unwrap();
        assert_eq!(tokens[0], Some(VOCAB as i32 - 1));
        assert_eq!(tokens[31], Some(VOCAB as i32 - 32));
        let before = tokens;
        let last = RESULT_BYTES - 4;
        bytes[last..].copy_from_slice(&u32::MAX.to_ne_bytes());
        assert!(super::super::super::sampled_head::decode_pairs(&bytes, &mut tokens).is_err());
        assert_eq!(tokens, before);
    }
}
