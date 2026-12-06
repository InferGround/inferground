//! Exact resident B32 head on the packed Pro worker's per-thread stream.

use super::*;
use crate::pro_schedule::SequenceSpan;
use ig_kernels::pro_copy_ops::{copy_row_words_async, ProF32RowCopy};

const ROWS: usize = MAX_PLANNER_SLOTS_PER_OWNER;
const HIDDEN: usize = 7168;
const RESIDUAL: usize = 4 * HIDDEN;
const VOCAB: usize = 129280;
const PAIR_BYTES: usize = 8;

pub(super) fn eligible(spans: &[SequenceSpan], rows: usize) -> bool {
    rows == ROWS
        && spans.len() == ROWS
        && spans.iter().enumerate().all(|(row, span)| {
            span.sample && span.tokens == (row..row + 1) && span.positions.len() == 1
        })
}

pub(super) struct SampledHead {
    owner: ProOperatorOwner,
    residual: DeviceBuf,
    residual_f32: DeviceBuf,
    dot: DeviceBuf,
    padded: DeviceBuf,
    post: DeviceBuf,
    comb: DeviceBuf,
    hc_output: DeviceBuf,
    hc_f32: DeviceBuf,
    norm_f32: DeviceBuf,
    norm_bf16: DeviceBuf,
    head_input: DeviceBuf,
    logits: DeviceBuf,
    pairs: DeviceBuf,
    host: DeviceBuf,
    launches: u64,
    verify: bool,
    verified_steps: u64,
}

impl SampledHead {
    const DEVICE_BYTES: usize = ROWS
        * (RESIDUAL * (2 + 4)
            + (4 + 24 + 4 + 16) * 4
            + HIDDEN * (2 + 4 + 4 + 2 + 4)
            + VOCAB * 4
            + PAIR_BYTES);

    fn new(owner: &ProOperatorOwner, verify: bool) -> Result<Self> {
        owner.budget(Self::DEVICE_BYTES as u64)?;
        let alloc = |row_bytes| allocate(owner, ROWS * row_bytes);
        Ok(Self {
            owner: owner.child(),
            residual: alloc(RESIDUAL * 2)?,
            residual_f32: alloc(RESIDUAL * 4)?,
            dot: alloc(4 * 4)?,
            padded: alloc(24 * 4)?,
            post: alloc(4 * 4)?,
            comb: alloc(16 * 4)?,
            hc_output: alloc(HIDDEN * 2)?,
            hc_f32: alloc(HIDDEN * 4)?,
            norm_f32: alloc(HIDDEN * 4)?,
            norm_bf16: alloc(HIDDEN * 2)?,
            head_input: alloc(HIDDEN * 4)?,
            logits: alloc(VOCAB * 4)?,
            pairs: alloc(PAIR_BYTES)?,
            host: DeviceBuf::alloc_pinned(ROWS * PAIR_BYTES)?,
            launches: 0,
            verify,
            verified_steps: 0,
        })
    }

    pub(super) fn descriptor(&self) -> Value {
        json!({"mode":if self.verify { "verify" } else { "resident_f32" },
               "rows":ROWS, "launches":self.launches, "verified_steps":self.verified_steps,
               "device_bytes":Self::DEVICE_BYTES, "pinned_bytes":ROWS * PAIR_BYTES})
    }

    pub(super) fn verify_enabled(&self) -> bool {
        self.verify
    }

    pub(super) fn verify_logits(
        &mut self,
        tokens: &[Option<i32>],
        residual: &[ProBf16Activation],
        scalar: impl Fn(&ProBf16Activation) -> Result<ProF32Activation>,
    ) -> Result<Value> {
        if !self.verify || tokens.len() != ROWS || residual.len() != ROWS {
            return Err("Pro B32 head proof requires every resident row".into());
        }
        let mut row_bytes = vec![0; VOCAB * 4];
        for (index, input) in residual.iter().enumerate() {
            self.logits.read(index * VOCAB * 4, &mut row_bytes)?;
            let reference = scalar(input)?.read_bits()?;
            if reference.len() != VOCAB
                || row_bytes
                    .chunks_exact(4)
                    .zip(&reference)
                    .any(|(bytes, &value)| {
                        u32::from_ne_bytes(bytes.try_into().expect("four-byte logit")) != value
                    })
            {
                return Err(
                    format!("Pro B32 head logits differ from scalar at row {index}").into(),
                );
            }
            if tokens[index] != Some(scalar_token(&reference)?) {
                return Err(
                    format!("Pro B32 sampled ID differs from scalar at row {index}").into(),
                );
            }
        }
        self.verified_steps += 1;
        Ok(
            json!({"mode":"verify", "rows":ROWS, "compared_logits":ROWS * VOCAB,
                  "exact_logits":true, "exact_tokens":true}),
        )
    }

    pub(super) fn enqueue(
        &mut self,
        hc: &ProHcContext,
        norm: &ProRmsNorm,
        head: &ProF32Matrix,
        residual: &[ProBf16Activation],
    ) -> Result<()> {
        self.owner.check()?;
        for row in residual {
            row.owner.check()?;
        }
        if residual.len() != ROWS
            || residual.iter().any(|row| {
                row.rows != 1
                    || row.cols != RESIDUAL
                    || row.buffer().bytes() != RESIDUAL * 2
                    || row.buffer().device() != self.owner.device
                    || row.buffer().is_pinned()
            })
        {
            return Err("Pro B32 sampled head requires 32 exact resident HC4 rows".into());
        }
        let launch = (|| -> Result<()> {
            for (row, input) in residual.iter().enumerate() {
                ig_kernels::copy_d2d_async(
                    &mut self.residual,
                    row * RESIDUAL * 2,
                    input.buffer(),
                    0,
                    RESIDUAL * 2,
                )?;
            }
            self.enqueue_contiguous(hc, norm, head)?;
            self.enqueue_argmax()
        })();
        if let Err(error) = launch {
            ig_kernels::sync_per_thread()?;
            return Err(error);
        }
        Ok(())
    }

    // All buffers, source matrices and the stream are rank-owned. This
    // fixed-shape suffix contains no allocation, readback or host drain.
    fn enqueue_contiguous(
        &mut self,
        hc: &ProHcContext,
        norm: &ProRmsNorm,
        head: &ProF32Matrix,
    ) -> Result<()> {
        let function = hc.function();
        if hc.role() != ProHcRole::Head
            || norm.dim() != HIDDEN
            || head.n() != VOCAB
            || head.k() != HIDDEN
            || function.n() != 4
            || function.k() != RESIDUAL
        {
            return Err("Pro B32 resident head weights differ".into());
        }
        let rows = ROWS as u32;
        let hidden = HIDDEN as u32;
        let residual = RESIDUAL as u32;
        let vocab = VOCAB as u32;
        ig_kernels::unpack_bf16(&mut self.residual_f32, &self.residual, rows * residual)?;
        ig_kernels::matmul_f32(
            &mut self.dot,
            function.buffer(),
            &self.residual_f32,
            residual,
            4,
            rows,
        )?;
        let padded_bytes = self.padded.bytes();
        ig_kernels::zero_async(&mut self.padded, padded_bytes)?;
        copy_row_words_async(
            &mut self.padded,
            0,
            &self.dot,
            ProF32RowCopy {
                rows: ROWS,
                width: 4,
                src_pitch: 4,
                dst_pitch: 24,
                src_column: 0,
            },
        )?;
        let params = hc.params();
        ig_kernels::mhc_pre_prenorm(
            &mut self.post,
            &mut self.comb,
            &mut self.hc_output,
            &self.padded,
            &self.residual,
            hc.scale_buffer(),
            hc.base_buffer(),
            rows,
            hidden,
            params.norm_eps,
            params.hc_eps,
            params.hc_eps,
            2.0,
            params.hc_iters,
        )?;
        ig_kernels::unpack_bf16(&mut self.hc_f32, &self.hc_output, rows * hidden)?;
        ig_kernels::rms_norm(
            &mut self.norm_f32,
            &self.hc_f32,
            norm.buffer(),
            hidden,
            rows,
            norm.epsilon(),
        )?;
        ig_kernels::pack_bf16(&mut self.norm_bf16, &self.norm_f32, rows * hidden)?;
        ig_kernels::unpack_bf16(&mut self.head_input, &self.norm_bf16, rows * hidden)?;
        ig_kernels::matmul_f32(
            &mut self.logits,
            head.buffer(),
            &self.head_input,
            hidden,
            vocab,
            rows,
        )?;
        Ok(())
    }

    // The finite guard and first-index tie rule are identical to the scalar
    // CUDA sampler, and the contiguous argmax can join the device capture.
    fn enqueue_argmax(&mut self) -> Result<()> {
        ig_kernels::argmax_finite_rows_into(
            &mut self.pairs,
            &self.logits,
            VOCAB as u32,
            ROWS as u32,
        )?;
        Ok(())
    }

    // The compact D2H transfer is outside capture and follows replay.
    pub(super) fn read(&mut self, tokens: &mut [Option<i32>]) -> Result<()> {
        let queued = ig_kernels::d2h_async(&self.host, 0, &self.pairs, 0, ROWS * PAIR_BYTES);
        let drained = ig_kernels::sync_per_thread();
        queued?;
        drained?;
        let bytes = self
            .host
            .host_bytes(ROWS * PAIR_BYTES)
            .ok_or("Pro sampled head host stage is absent")?;
        decode_pairs(bytes, tokens)?;
        self.launches += 1;
        Ok(())
    }
}

fn scalar_token(bits: &[u32]) -> Result<i32> {
    let mut best = f32::NEG_INFINITY;
    let mut token = 0;
    for (index, &bits) in bits.iter().enumerate() {
        let value = f32::from_bits(bits);
        if !value.is_finite() {
            return Err("Pro scalar head proof found a nonfinite logit".into());
        }
        if value > best {
            best = value;
            token = index;
        }
    }
    Ok(i32::try_from(token)?)
}

pub(super) fn decode_pairs(bytes: &[u8], tokens: &mut [Option<i32>]) -> Result<()> {
    decode_pairs_real(bytes, tokens, ROWS)
}

pub(super) fn decode_pairs_real(bytes: &[u8], tokens: &mut [Option<i32>], real_rows: usize) -> Result<()> {
    decode_bucket_pairs(bytes, tokens, ROWS, real_rows)
}

pub(super) fn decode_bucket_pairs(
    bytes: &[u8], tokens: &mut [Option<i32>], physical_rows: usize, real_rows: usize,
) -> Result<()> {
    if !(1..=ROWS).contains(&physical_rows) || bytes.len() != physical_rows * PAIR_BYTES
        || tokens.len() != ROWS || real_rows > physical_rows
    {
        return Err("Pro sampled head result extent differs".into());
    }
    let mut result = [None; ROWS];
    for (index, pair) in bytes.chunks_exact(PAIR_BYTES).take(real_rows).enumerate() {
        let value = f32::from_ne_bytes(pair[..4].try_into()?);
        let token = u32::from_ne_bytes(pair[4..].try_into()?);
        if !value.is_finite() || token >= VOCAB as u32 {
            return Err("Pro full-model logits extent/nonfinite failure".into());
        }
        result[index] = Some(i32::try_from(token)?);
    }
    tokens.copy_from_slice(&result);
    Ok(())
}

impl ProModel {
    pub fn enable_b32_sampled_head(&mut self, verify: bool) -> Result<()> {
        self.owner.check()?;
        if !self.healthy
            || self.slot_epoch.is_some()
            || self.packed_experts.is_none()
            || self.slot_capacity() != ROWS
            || self.b32_sampled_head.is_some()
            || super::super::pro_parity_trace::requested()?
        {
            return Err("Pro resident B32 sampled head requires packed MegaMoE without the frozen parity trace".into());
        }
        self.b32_sampled_head = Some(SampledHead::new(&self.owner, verify)?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro_schedule::{RequestId, SlotId};

    #[test]
    fn resident_head_only_selects_exact_b32_decode_with_all_rows_sampled() {
        let mut spans = (0..ROWS)
            .map(|row| SequenceSpan {
                request: RequestId {
                    epoch: 1,
                    ordinal: row as u64 + 1,
                },
                slot: SlotId {
                    owner: 0,
                    index: row,
                    generation: 1,
                },
                tokens: row..row + 1,
                positions: 8192..8193,
                sample: true,
            })
            .collect::<Vec<_>>();
        assert!(eligible(&spans, ROWS));
        assert!(!eligible(&spans[..31], 31));
        spans[12].sample = false;
        assert!(!eligible(&spans, ROWS));
        spans[12].sample = true;
        spans.swap(12, 13);
        assert!(!eligible(&spans, ROWS));
    }

    #[test]
    fn scalar_proof_preserves_first_index_for_signed_zero_and_equal_values() {
        assert_eq!(
            scalar_token(&[(-0.0f32).to_bits(), 0, (-1.0f32).to_bits()]).unwrap(),
            0
        );
        assert_eq!(
            scalar_token(&[0, 5.0f32.to_bits(), 5.0f32.to_bits()]).unwrap(),
            1
        );
        assert!(scalar_token(&[0, f32::NAN.to_bits()]).is_err());
    }

    #[test]
    fn sampled_pairs_keep_row_order_and_reject_partial_publication() {
        let mut bytes = Vec::new();
        for row in 0..ROWS {
            bytes.extend_from_slice(&(-0.0f32).to_ne_bytes());
            bytes.extend_from_slice(&(row as u32 * 17).to_ne_bytes());
        }
        let mut tokens = [None; ROWS];
        decode_pairs(&bytes, &mut tokens).unwrap();
        assert_eq!(tokens, std::array::from_fn(|row| Some(row as i32 * 17)));
        for (offset, invalid) in [
            (bytes.len() - 4, u32::MAX),
            (bytes.len() - 8, f32::NAN.to_bits()),
        ] {
            let mut corrupt = bytes.clone();
            corrupt[offset..offset + 4].copy_from_slice(&invalid.to_ne_bytes());
            let mut unpublished = [None; ROWS];
            assert!(decode_pairs(&corrupt, &mut unpublished).is_err());
            assert_eq!(unpublished, [None; ROWS]);
        }
    }
}
