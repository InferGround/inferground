//! Resident Pro vocabulary shard and rank-local greedy sampling.
use super::{DeviceBuf, ProBf16Activation, ProCheckpoint, ProModel, ProRank, Result, allocate};
use crate::pro_schedule::{
    DECODE_GRAPH_BUCKETS, DP_OWNERS, MAX_PLANNER_SLOTS_PER_OWNER, MTP_VERIFY_GRAPH_ROWS, RankLocalStepPlan,
};
use ig_kernels::{SideStream, XEvent};

#[path = "pro_model_tp_head_sampling.rs"]
pub(super) mod sampling;
#[path = "pro_model_tp_head_terminal.rs"]
pub(super) mod terminal;

pub(super) const HEAD_BACKEND: &str = "native_bf16_tp8";
const HIDDEN: usize = 7168;
const VOCAB: usize = 129280;
const SHARD: usize = VOCAB / DP_OWNERS;
const MAX_LOCAL: usize = MAX_PLANNER_SLOTS_PER_OWNER;
const MAX_GLOBAL: usize = DP_OWNERS * MAX_LOCAL;
const HC_COLS: usize = HIDDEN * 4;

/// R2 E-21 (`IG_PRO_VERIFY_HEAD_SINGLE_PASS=1`): the MTP verify graph runs its
/// terminal, TP head and argmax once over both 32-row lanes (64 rows, 512
/// global), as SGLang's 64-row verify head does, instead of once per lane.
pub(super) fn verify_head_single_pass() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("IG_PRO_VERIFY_HEAD_SINGLE_PASS").as_deref() == Ok("1"))
}

/// Rows of one verify head pass: the two lanes of R2 E-21. A four-lane verify
/// graph (R3 9.38) runs two such passes over the same resident buffers; one
/// 128-row pass would need 150 MB more per rank for the gathered logits.
pub(super) const VERIFY_HEAD_ROWS: usize = 64;
const _: () = assert!(MTP_VERIFY_GRAPH_ROWS.is_multiple_of(VERIFY_HEAD_ROWS));

/// Global head rows the resident TP8 buffers hold.
fn head_capacity() -> usize {
    if verify_head_single_pass() { DP_OWNERS * VERIFY_HEAD_ROWS } else { MAX_GLOBAL }
}

pub(super) struct TpHead {
    weight: DeviceBuf,
    residual: ProBf16Activation,
    hidden: DeviceBuf,
    shard_logits: DeviceBuf,
    gathered_logits: DeviceBuf,
    /// Device sampling: rows sampled with parameters.
    sampler: super::device_sampling::DeviceSampler,
}

#[derive(Clone, Copy)]
struct GraphHeadRows {
    local: usize,
    global: usize,
}

impl GraphHeadRows {
    fn new(local: usize) -> Result<Self> {
        let verify = verify_head_single_pass() && local == VERIFY_HEAD_ROWS;
        if !DECODE_GRAPH_BUCKETS.contains(&local) && !verify {
            return Err("Pro captured TP8 head requires a pinned physical decode bucket".into());
        }
        Ok(Self { local, global: local * DP_OWNERS })
    }

    fn offset(self, rank: ProRank) -> usize {
        rank.rank() * self.local
    }

    fn gather_counts(self) -> [usize; 2] {
        [self.local * HIDDEN, self.global * SHARD]
    }
}

pub(super) struct HeadRows {
    sizes: [usize; DP_OWNERS],
    local: usize,
    global: usize,
    offset: usize,
}

impl HeadRows {
    pub(super) fn from_plan(plan: &RankLocalStepPlan, rank: ProRank) -> Result<Self> {
        Self::new(
            plan.ranks
                .each_ref()
                .map(|batch| batch.sequences.iter().filter(|span| span.sample).count()),
            rank,
        )
    }

    fn new(sizes: [usize; DP_OWNERS], rank: ProRank) -> Result<Self> {
        if sizes.iter().any(|&size| size > MAX_LOCAL) {
            return Err("Pro head sample count exceeds the rank capacity".into());
        }
        Ok(Self {
            sizes,
            local: sizes[rank.rank()],
            global: sizes.iter().sum(),
            offset: sizes[..rank.rank()].iter().sum(),
        })
    }
}

fn warm(rows: usize) -> Result<()> {
    if rows != 0 {
        ig_kernels::pro_native_ops::pro_head_warm(rows as u32)?;
    }
    Ok(())
}

impl TpHead {
    pub(super) fn load(
        source: &ProCheckpoint,
        rank: ProRank,
        owner: &super::ProOperatorOwner,
    ) -> Result<Self> {
        // The shared cuBLASLt ABI may initialize one 64 MiB workspace.
        owner.budget(crate::real::pro_ops::lt_workspace_budget())?;
        // Check the short and target batch shapes before publishing ready.
        warm(1)?;
        warm(MAX_GLOBAL)?;
        let bytes = source.read_bf16_tp_head(rank)?;
        if bytes.len() != SHARD * HIDDEN * 2
            || bytes
                .as_chunks::<2>()
                .0
                .iter()
                .any(|word| u16::from_le_bytes(*word) & 0x7f80 == 0x7f80)
        {
            return Err("Pro TP8 head weight size or finite-value check failed".into());
        }
        let mut weight = allocate(owner, bytes.len())?;
        weight.write(0, &bytes)?;
        // Its buffers count against the owner budget (`allocate`).
        super::device_sampling::check_kernels()?;
        Ok(Self {
            sampler: super::device_sampling::DeviceSampler::new(owner)?,
            weight,
            residual: ProBf16Activation {
                data: allocate(owner, MAX_LOCAL * HC_COLS * 2)?,
                rows: 0,
                cols: HC_COLS,
                owner: owner.child(),
            },
            hidden: allocate(owner, head_capacity() * HIDDEN * 2)?,
            shard_logits: allocate(owner, head_capacity() * SHARD * 2)?,
            gathered_logits: allocate(owner, head_capacity() * VOCAB * 2)?,
        })
    }

    /// Capture the TP8 projection of the local post-mHC, post-RMS BF16 rows.
    ///
    /// # Safety
    /// All eight ranks have admitted the same physical bucket and launch peers
    /// in the same collective order. Input, TP8 buffers, GEMM workspace and
    /// communicator stay resident and stream-exclusive through graph lifetime.
    #[allow(dead_code)]
    pub(super) unsafe fn enqueue_graph_projection(
        &mut self,
        transport: &super::ProNccl,
        input: &ProBf16Activation,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        let shape = GraphHeadRows::new(input.rows)?;
        let [hidden_count, shard_count] = shape.gather_counts();
        if input.cols != HIDDEN || input.buffer().bytes() != hidden_count * 2 {
            return Err("Pro captured TP8 head requires compact normalized BF16 bucket rows".into());
        }
        if self.hidden.bytes() < shape.global * HIDDEN * 2 || self.gathered_logits.bytes() < shard_count * DP_OWNERS * 2 {
            return Err("Pro captured TP8 head rows exceed its resident buffers".into());
        }
        input.owner.check()?;
        unsafe {
            transport.enqueue_bf16_head_all_gather(
                input.buffer(), &mut self.hidden, hidden_count, stream,
            )?;
            ig_kernels::pro_native_ops::pro_head_gemm_on_stream(
                &mut self.shard_logits, &self.hidden, &self.weight, shape.global as u32, stream,
            )?;
            transport.enqueue_bf16_head_all_gather(
                &self.shard_logits, &mut self.gathered_logits, shard_count, stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn witness_gathered_logits(&self) -> &DeviceBuf {
        &self.gathered_logits
    }

    /// Device sampling: draw `rows` (local head rows, ascending) from the
    /// complete logits of the last projection: `global` rows, this rank's at
    /// `offset .. offset + local`.
    pub(super) fn sample_rows(
        &mut self, global: usize, offset: usize, local: usize, rows: &[super::device_sampling::SampledRow],
    ) -> Result<Vec<super::device_sampling::DrawnRow>> {
        self.sampler.sample(&self.gathered_logits, global, offset, local, rows)
    }

    /// Device sampling from FP32 logits of this rank's `local` head rows (see
    /// [`super::device_sampling::DeviceSampler::sample_f32_rows`]).
    pub(super) fn sample_f32_rows(
        &mut self, logits: &DeviceBuf, local: usize, rows: &[super::device_sampling::SampledRow],
    ) -> Result<Vec<super::device_sampling::DrawnRow>> {
        self.sampler.sample_f32_rows(logits, local, rows)
    }

    /// Check: the rows whose FP32 logits from the last projection and from
    /// `logits` differ (see [`super::device_sampling::DeviceSampler::compare_rows`]).
    pub(super) fn compare_projected_rows(
        &mut self, global: usize, offset: usize, logits: &DeviceBuf, local: usize,
        rows: &[super::device_sampling::SampledRow],
    ) -> Result<Vec<usize>> {
        self.sampler.compare_rows(&self.gathered_logits, global, offset, logits, local, rows)
    }

    pub(super) fn sampled_draws(&self) -> u64 {
        self.sampler.draws
    }

    /// P2.1d: penalty commits made after the draw (see [`super::device_sampling::DeviceSampler::commit_penalties`]).
    pub(super) fn commit_penalties(&mut self, commits: &[(i32, i32, f32, f32, f32)]) -> Result<()> {
        self.sampler.commit_penalties(commits)
    }

    /// P2.1c: the device sampler's penalty state (the verify graph's sampling stage shares it).
    pub(super) fn penalty_state(&mut self) -> &mut super::device_sampling::PenaltyState {
        self.sampler.penalty_state()
    }

    pub(super) fn prepare(rows: &HeadRows) -> Result<()> {
        warm(rows.global)
    }
}

impl ProModel {
    pub(super) fn launch_tp_head(
        &mut self,
        rows: &HeadRows,
        residuals: &[ProBf16Activation],
        sampled: &[usize],
    ) -> Result<()> {
        self.launch_tp_head_for(rows, residuals, sampled, false)
    }

    /// `nextn` selects the NextN block's own mHC head and final norm; the
    /// vocabulary shard and collectives are the shared TP head's.
    pub(super) fn launch_tp_head_for(
        &mut self,
        rows: &HeadRows,
        residuals: &[ProBf16Activation],
        sampled: &[usize],
        nextn: bool,
    ) -> Result<()> {
        if rows.local != sampled.len() {
            return Err("Pro TP8 head local rows differ from the prepared plan".into());
        }
        if rows.global == 0 {
            ig_kernels::sync_per_thread()?;
            return Ok(());
        }
        let head = self
            .tp_head
            .as_mut()
            .ok_or("Pro TP8 head is not resident")?;
        let local_hidden = if rows.local == 0 {
            None
        } else {
            let row_bytes = HC_COLS * 2;
            let copies = sampled
                .iter()
                .enumerate()
                .try_for_each(|(dst, &src)| -> Result<()> {
                    let input = residuals
                        .get(src)
                        .ok_or("Pro TP8 head residual row missing")?;
                    if input.rows == 0 || input.cols != HC_COLS {
                        return Err("Pro TP8 head residual geometry mismatch".into());
                    }
                    ig_kernels::copy_d2d_async(
                        &mut head.residual.data,
                        dst * row_bytes,
                        input.buffer(),
                        (input.rows - 1) * row_bytes,
                        row_bytes,
                    )?;
                    Ok(())
                });
            let drained = ig_kernels::sync_per_thread();
            copies?;
            drained?;
            head.residual.rows = rows.local;
            let (head_hc, head_norm) = if nextn {
                let block = self.nextn.as_ref().ok_or("Pro NextN head is not resident")?;
                (&block.head_hc, &block.head_norm)
            } else {
                (&self.head_hc, &self.head_norm)
            };
            let pre = head_hc.pre_batched_head(&head.residual)?;
            Some(head_norm.apply_bf16(&pre.activation)?)
        };
        // The common plan supplies the same sizes and order to every rank,
        // including ranks with no samples. The dummy send owner is never read.
        let input = local_hidden
            .as_ref()
            .map_or(head.residual.buffer(), ProBf16Activation::buffer);
        self.transport
            .gather_head_hidden(input, &mut head.hidden, rows.sizes)?;
        let gemm = ig_kernels::pro_native_ops::pro_head_gemm(
            &mut head.shard_logits,
            &head.hidden,
            &head.weight,
            rows.global as u32,
        );
        if gemm.is_err() {
            let _ = ig_kernels::sync_per_thread();
        }
        gemm?;
        self.transport.gather_head_logits(
            &head.shard_logits,
            &mut head.gathered_logits,
            rows.global,
        )?;
        Ok(())
    }

    /// Device sampling: draw `picks` (head rows of `rows`) from the logits
    /// [`Self::launch_tp_head`] left. Rank-local: every rank holds the complete
    /// logits of its own rows.
    pub(super) fn sample_tp_head_picks(
        &mut self, rows: &HeadRows, picks: &[super::device_sampling::SampledRow],
    ) -> Result<Vec<super::device_sampling::DrawnRow>> {
        if picks.is_empty() {
            return Ok(Vec::new());
        }
        let head = self.tp_head.as_mut().ok_or("Pro TP8 head is not resident")?;
        head.sample_rows(rows.global, rows.offset, rows.local, picks)
    }

    pub(super) fn summarize_tp_head(
        &self, rows: &HeadRows, target: i32,
    ) -> Result<serde_json::Value> {
        if rows.local != 1 || rows.offset >= rows.global {
            return Err("Pro TP8 quality needs exactly one sampled row per rank".into());
        }
        let head = self.tp_head.as_ref().ok_or("Pro TP8 head is not resident")?;
        let mut logits = vec![0; VOCAB];
        let mut shard = vec![0; SHARD * 2];
        for (rank, output) in logits.chunks_exact_mut(SHARD).enumerate() {
            let offset = (rank * rows.global + rows.offset) * SHARD * 2;
            head.gathered_logits.read(offset, &mut shard)?;
            for (dst, bytes) in output.iter_mut().zip(shard.as_chunks::<2>().0) {
                *dst = (u16::from_le_bytes(*bytes) as u32) << 16;
            }
        }
        let mut evidence = super::super::pro_quality_logits::summarize(&logits, target)?;
        evidence["head_backend"] = serde_json::json!(HEAD_BACKEND);
        Ok(evidence)
    }

    pub(super) fn sample_tp_head(
        &mut self,
        rows: &HeadRows,
        sampled: &[usize],
        sequence_count: usize,
    ) -> Result<Vec<Option<i32>>> {
        let mut pairs = std::mem::replace(
            &mut self.slot_epoch.as_mut().expect("validated slot epoch").sample_pairs,
            DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 0),
        );
        let tokens = self.sample_tp_head_with(&mut pairs, rows, sampled, sequence_count);
        self.slot_epoch.as_mut().expect("validated slot epoch").sample_pairs = pairs;
        tokens
    }

    /// As [`Self::sample_tp_head`] with an explicit pair buffer (R2 D-3: an
    /// MTP verify graph episode holds the slot epoch outside the model).
    pub(super) fn sample_tp_head_with(
        &self,
        pairs: &mut DeviceBuf,
        rows: &HeadRows,
        sampled: &[usize],
        sequence_count: usize,
    ) -> Result<Vec<Option<i32>>> {
        let mut tokens = vec![None; sequence_count];
        if rows.local == 0 {
            return Ok(tokens);
        }
        let head = self
            .tp_head
            .as_ref()
            .ok_or("Pro TP8 head is not resident")?;
        let launch = ig_kernels::pro_head_argmax(
            pairs,
            &head.gathered_logits,
            rows.global as u32,
            rows.offset as u32,
            rows.local as u32,
        );
        let drained = ig_kernels::sync_per_thread();
        launch?;
        drained?;
        for (&row, (value, token)) in sampled
            .iter()
            .zip(ig_kernels::argmax_pairs_read(pairs, rows.local as u32)?)
        {
            if token >= VOCAB as u32 || !value.is_finite() {
                return Err("Pro TP8 head logits extent/nonfinite failure".into());
            }
            tokens[row] = Some(token as i32);
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tp_head_cohort_rows_follow_rank_order_and_keep_idle_ranks() {
        let counts = [2, 0, 5, 0, 0, 1, 32, 0];
        for rank in 0..8 {
            let rows = HeadRows::new(counts, ProRank::new(rank, 8).unwrap()).unwrap();
            assert_eq!(rows.local, counts[rank]);
            assert_eq!(rows.offset, counts[..rank].iter().sum::<usize>());
            assert_eq!(rows.global, 40);
        }
    }

    #[test]
    fn tp_head_global_capacity_and_globally_unsampled_step() {
        let rank = ProRank::new(7, 8).unwrap();
        let full = HeadRows::new([MAX_LOCAL; 8], rank).unwrap();
        assert_eq!((full.local, full.global, full.offset), (32, 256, 224));
        assert_eq!(full.global * VOCAB * 2, 66_191_360);
        assert_eq!(SHARD * HIDDEN * 2, 231_669_760);
        let none = HeadRows::new([0; 8], rank).unwrap();
        assert_eq!((none.local, none.global, none.offset), (0, 0, 0));
        assert!(HeadRows::new([33; 8], rank).is_err());
    }

    #[test]
    fn tp_head_physical_buckets_preserve_tp8_counts_and_ignore_padded_pairs() {
        use super::super::sampled_head::decode_bucket_pairs;

        for (rows, global) in [(1, 8), (2, 16), (4, 32), (8, 64), (12, 96),
                               (16, 128), (24, 192), (32, 256)] {
            let shape = GraphHeadRows::new(rows).unwrap();
            assert_eq!(shape.global, global);
            assert_eq!(shape.gather_counts(), [rows * 7168, global * 16160]);
            for rank in 0..DP_OWNERS {
                assert_eq!(shape.offset(ProRank::new(rank, DP_OWNERS).unwrap()), rank * rows);
            }
            let mut pairs = vec![0xff; rows * 8];
            let mut tokens = [Some(1); MAX_LOCAL];
            // A rank with no real rows publishes none even if every filler is invalid.
            decode_bucket_pairs(&pairs, &mut tokens, rows, 0).unwrap();
            assert_eq!(tokens, [None; MAX_LOCAL]);
            pairs[..4].copy_from_slice(&1.0_f32.to_ne_bytes());
            pairs[4..8].copy_from_slice(&42_u32.to_ne_bytes());
            decode_bucket_pairs(&pairs, &mut tokens, rows, 1).unwrap();
            assert_eq!(tokens[0], Some(42));
            assert!(tokens[1..].iter().all(Option::is_none));
            assert!(decode_bucket_pairs(&pairs[..pairs.len()-1], &mut tokens, rows, 1).is_err());
            assert!(decode_bucket_pairs(&pairs, &mut tokens, rows, rows + 1).is_err());
            assert_eq!(tokens[0], Some(42));
        }
        for bad in [0, 3, 7, 25, 33, 128] {
            assert!(GraphHeadRows::new(bad).is_err());
        }
    }
}
