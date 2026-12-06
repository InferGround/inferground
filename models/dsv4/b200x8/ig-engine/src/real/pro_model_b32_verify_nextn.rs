//! R2 D-3d: the NextN draft inside the MTP verify graph.
//!
//! After both lanes' heads the graph runs the device accept, the NextN input
//! combine `e_proj(enorm(embed(t))) + h_proj(hnorm(h))` per mHC lane (h is the
//! main model's 64-row pre-head residual, t each row's target argmax), the
//! NextN layer as one more verify layer (both attention lanes, 64-row FFN),
//! the per-span row select and the NextN terminal, TP head and argmax. The
//! per-row arithmetic is that of the eager draft-extend
//! (`ProModel::nextn_decode_drafts`): the same norm, quantization, GEMM and
//! combine kernels on fixed buffers and the capture stream.
//!
//! Rows are in lane order: rows 0..32 are lane A (span i's bonus row), rows
//! 32..64 lane B (the j-th verify span's draft row), and so on for further
//! draft lanes (R3 9.38). Every span runs all its rows; a rejected draft row's
//! NextN SWA write is positional and the next step rewrites it, as in the main
//! layers.
use super::*;
use crate::real::ProFp8Activation;
use ig_kernels::pro_nextn_ops as ops;

/// `IG_PRO_NEXTN_GRAPH=1` (with MTP): capture the NextN draft into the
/// verify graph instead of the eager draft-extend after every replay.
pub(in crate::real::pro_model) fn nextn_graph_enabled() -> bool {
    std::env::var("IG_PRO_NEXTN_GRAPH").as_deref() == Ok("1")
}

const ROWS: usize = LANES * LANE_ROWS;
const LANE_ROWS_HC: usize = ROWS * 4;
const HC_ROW_BYTES: usize = 4 * HIDDEN * 2;
const H_CHUNK: usize = 128;
/// h_proj chunks of the `[rows, 4]` lane residual.
const H_CHUNKS: usize = LANE_ROWS_HC / H_CHUNK;
/// Staged per step: each draft lane's row of every span, then the lane row counts.
const MAP_BYTES: usize = (LANES - 1) * LANE_ROWS * 4;
const STAGE_BYTES: usize = MAP_BYTES + LANES * 4;

fn fp8(owner: &ProOperatorOwner, rows: usize) -> Result<ProFp8Activation> {
    let (values, scales, _) = ig_kernels::pro_fp8_quant::ProFp8QuantGeometry {
        groups: 1, rows: rows as u32, cols: HIDDEN as u32,
    }.bytes()?;
    Ok(ProFp8Activation {
        data: allocate(owner, values)?, scales: allocate(owner, scales)?, groups: 1, rows, cols: HIDDEN,
        owner: owner.child(),
    })
}

fn view(buffer: &DeviceBuf, offset: usize, bytes: usize) -> DeviceBuf {
    DeviceBuf::from_dev_ptr(buffer.ptr_at(offset).cast_mut(), bytes)
}

/// Fixed buffers of the NextN input combine, the device accept and the select.
pub(in crate::real::pro_model) struct NextnGlue {
    owner: ProOperatorOwner,
    /// NextN input residual `[64, 4, 7168]`; its halves are the lanes' inputs.
    input: DeviceBuf,
    widened: DeviceBuf,
    normalized_f32: DeviceBuf,
    normalized: DeviceBuf,
    h_fp8: Vec<ProFp8Activation>,
    e_fp8: ProFp8Activation,
    /// One per h_proj chunk, then e_proj's.
    quant_invalid: Vec<DeviceBuf>,
    embedded: DeviceBuf,
    embedded_hc4: [DeviceBuf; LANES],
    /// The NextN lanes' input tokens, written by the accept kernel.
    tokens: [DeviceBuf; LANES],
    embed_invalid: [DeviceBuf; LANES],
    projected: DeviceBuf,
    selected: ProBf16Activation,
    /// `[LANES - 1][32]`: span i's row in each draft lane, or -1.
    lane_of: DeviceBuf,
    counts: DeviceBuf,
    stage: DeviceBuf,
    accept: DeviceBuf,
    next_bonus: DeviceBuf,
    select: DeviceBuf,
    status: DeviceBuf,
}

impl NextnGlue {
    pub(in crate::real::pro_model) fn allocate(owner: &ProOperatorOwner) -> Result<Self> {
        owner.check()?;
        let lane = || allocate(owner, LANE_ROWS * 4);
        Ok(Self {
            owner: owner.child(),
            input: allocate(owner, ROWS * HC_ROW_BYTES)?,
            widened: allocate(owner, LANE_ROWS_HC * HIDDEN * 4)?,
            normalized_f32: allocate(owner, LANE_ROWS_HC * HIDDEN * 4)?,
            normalized: allocate(owner, LANE_ROWS_HC * HIDDEN * 2)?,
            h_fp8: (0..H_CHUNKS).map(|_| fp8(owner, H_CHUNK)).collect::<Result<_>>()?,
            e_fp8: fp8(owner, ROWS)?,
            quant_invalid: (0..H_CHUNKS + 1).map(|_| allocate(owner, 4)).collect::<Result<_>>()?,
            embedded: allocate(owner, ROWS * HIDDEN * 2)?,
            embedded_hc4: array_of(|| allocate(owner, LANE_ROWS * HC_ROW_BYTES))?,
            tokens: array_of(|| zero(owner, LANE_ROWS * 4))?,
            embed_invalid: array_of(|| allocate(owner, 4))?,
            projected: allocate(owner, ROWS * HIDDEN * 2)?,
            selected: ProBf16Activation {
                data: allocate(owner, LANE_ROWS * HC_ROW_BYTES)?, rows: LANE_ROWS, cols: HIDDEN * 4,
                owner: owner.child(),
            },
            lane_of: allocate(owner, MAP_BYTES)?,
            counts: zero(owner, LANES * 4)?,
            stage: DeviceBuf::alloc_pinned(STAGE_BYTES)?,
            accept: lane()?,
            next_bonus: lane()?,
            select: lane()?,
            status: zero(owner, 4)?,
        })
    }

    /// The NextN layer's 32-row lane inputs (views of `input`).
    pub(in crate::real::pro_model) fn lane_inputs(&self) -> [ProBf16Activation; LANES] {
        let lane = |index: usize| ProBf16Activation {
            data: view(&self.input, index * LANE_ROWS * HC_ROW_BYTES, LANE_ROWS * HC_ROW_BYTES),
            rows: LANE_ROWS, cols: HIDDEN * 4, owner: self.owner.child(),
        };
        std::array::from_fn(lane)
    }

    /// R2 D-4a-3: the whole 64-row NextN input, for the single-pass layer.
    pub(in crate::real::pro_model) fn input_rows(&self) -> ProBf16Activation {
        ProBf16Activation {
            data: view(&self.input, 0, LANES * LANE_ROWS * HC_ROW_BYTES),
            rows: LANES * LANE_ROWS, cols: HIDDEN * 4, owner: self.owner.child(),
        }
    }

    pub(in crate::real::pro_model) fn tokens(&self) -> [&DeviceBuf; LANES] {
        std::array::from_fn(|lane| &self.tokens[lane])
    }

    /// Stage this step's lane maps (`maps[k - 1][i]` = span i's row in draft
    /// lane k, or -1) and the row count of every lane.
    ///
    /// # Safety
    /// The previous replay has drained; stage on the replay stream.
    pub(in crate::real::pro_model) unsafe fn stage(
        &mut self, maps: &[Vec<i32>], counts: [usize; LANES], stream: &SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        stream.require_outside_capture()?;
        // Lanes nest: a span with a row in draft lane k has one in every earlier lane.
        let nested = maps.len() == LANES - 1 && counts[0] <= LANE_ROWS
            && maps.iter().enumerate().all(|(index, map)| {
                map.len() == counts[0] && counts[index + 1] <= counts[index]
                    && map.iter().filter(|&&row| row >= 0).count() == counts[index + 1]
                    && (index == 0 || map.iter().zip(&maps[index - 1]).all(|(&row, &before)| row < 0 || before >= 0))
            });
        if !nested {
            return Err("Pro NextN graph lane map differs from its row counts".into());
        }
        let mut bytes = [0u8; STAGE_BYTES];
        for (lane, map) in maps.iter().enumerate() {
            let words = bytes[lane * LANE_ROWS * 4..(lane + 1) * LANE_ROWS * 4].chunks_exact_mut(4);
            for (word, row) in words.zip(map.iter().copied().chain(std::iter::repeat(-1))) {
                word.copy_from_slice(&row.to_le_bytes());
            }
        }
        for (word, count) in bytes[MAP_BYTES..].chunks_exact_mut(4).zip(counts) {
            word.copy_from_slice(&(count as i32).to_le_bytes());
        }
        unsafe {
            ig_kernels::h2d_async_on(&mut self.lane_of, 0, &bytes[..MAP_BYTES], &self.stage, 0, stream)?;
            ig_kernels::h2d_async_on(&mut self.counts, 0, &bytes[MAP_BYTES..], &self.stage, MAP_BYTES, stream)?;
        }
        Ok(())
    }

    /// Device accept from every lane's argmax pairs and the staged drafts
    /// (`drafts[k - 1]`: draft lane k's input tokens); it also writes the NextN
    /// lanes' input tokens.
    ///
    /// # Safety
    /// Same-stream producers; keep every owner through graph destruction.
    pub(in crate::real::pro_model) unsafe fn enqueue_accept(
        &mut self, pairs: [&DeviceBuf; LANES], drafts: &[&DeviceBuf], stream: &SideStream,
    ) -> Result<()> {
        if drafts.len() != LANES - 1 {
            return Err("Pro NextN graph accept needs every draft lane's tokens".into());
        }
        unsafe {
            if let ([pairs_a, pairs_b], [drafts], [tokens_a, tokens_b]) = (&pairs[..], drafts, &mut self.tokens[..]) {
                // Two lanes: the EAGLE 1-1-2 kernel of R2 D-3d.
                ops::mtp_accept_on(ops::MtpAccept {
                    pairs_a, pairs_b, drafts, b_of_a: &self.lane_of, counts: &self.counts,
                    accept: &mut self.accept, next_bonus: &mut self.next_bonus, select: &mut self.select,
                    tokens_a, tokens_b, status: &mut self.status,
                }, stream)?;
            } else {
                ops::mtp_accept_lanes_on(ops::MtpAcceptLanes {
                    pairs: &pairs, drafts, lane_of: &self.lane_of, counts: &self.counts,
                    accept: &mut self.accept, next_bonus: &mut self.next_bonus, select: &mut self.select,
                    tokens: &mut self.tokens, status: &mut self.status,
                }, stream)?;
            }
        }
        Ok(())
    }

    /// `input = h_proj(hnorm(residual lanes)) + e_proj(enorm(embed(tokens)))`.
    ///
    /// # Safety
    /// As [`Self::enqueue_accept`]; `residual` is the main model's 64-row output.
    pub(in crate::real::pro_model) unsafe fn enqueue_input(
        &mut self, nextn: &ProNextn, context: &ProDeepGemmContext, embedding: &ProEmbedding,
        residual: &ProBf16Activation, stream: &SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        if residual.rows != ROWS || residual.buffer().bytes() != ROWS * HC_ROW_BYTES {
            return Err("Pro NextN graph input requires the whole verify residual".into());
        }
        let (h_weight, h_eps) = nextn.hnorm.nextn_graph_operands()?;
        let (e_weight, e_eps) = nextn.enorm.nextn_graph_operands()?;
        let values = LANE_ROWS_HC * HIDDEN;
        unsafe {
            // hnorm per mHC lane row, then h_proj in M128 chunks into the input.
            ops::unpack_bf16_on(&mut self.widened, residual.buffer(), values, stream)?;
            ops::rms_norm_on(&mut self.normalized_f32, &self.widened, h_weight, HIDDEN, LANE_ROWS_HC, h_eps, stream)?;
            ops::pack_bf16_on(&mut self.normalized, &self.normalized_f32, values, stream)?;
            for chunk in 0..H_CHUNKS {
                let bytes = H_CHUNK * HIDDEN * 2;
                let rows = view(&self.normalized, chunk * bytes, bytes);
                let fp8 = &mut self.h_fp8[chunk];
                ig_kernels::pro_fp8_quant::enqueue_rows(&mut fp8.data, &mut fp8.scales, &rows,
                    &mut self.quant_invalid[chunk], H_CHUNK as u32, HIDDEN as u32, stream.raw())?;
                let mut output = view(&self.input, chunk * bytes, bytes);
                nextn.h_proj.enqueue_nextn(context, fp8, &mut output, stream.raw())?;
            }
            // embed per lane, enorm, e_proj (M64), then the four-lane combine.
            for lane in 0..LANES {
                let bytes = LANE_ROWS * HIDDEN * 2;
                let mut bf16 = view(&self.embedded, lane * bytes, bytes);
                embedding.enqueue_decode_residual(&mut self.embedded_hc4[lane], &mut bf16, &self.tokens[lane],
                    &mut self.embed_invalid[lane], LANE_ROWS, stream)?;
            }
            let values = ROWS * HIDDEN;
            ops::unpack_bf16_on(&mut self.widened, &self.embedded, values, stream)?;
            ops::rms_norm_on(&mut self.normalized_f32, &self.widened, e_weight, HIDDEN, ROWS, e_eps, stream)?;
            ops::pack_bf16_on(&mut self.normalized, &self.normalized_f32, values, stream)?;
            let rows = view(&self.normalized, 0, values * 2);
            ig_kernels::pro_fp8_quant::enqueue_rows(&mut self.e_fp8.data, &mut self.e_fp8.scales, &rows,
                &mut self.quant_invalid[H_CHUNKS], ROWS as u32, HIDDEN as u32, stream.raw())?;
            nextn.e_proj.enqueue_nextn(context, &self.e_fp8, &mut self.projected, stream.raw())?;
            ops::hc4_broadcast_add_on(&mut self.input, &self.projected, ROWS, stream)?;
        }
        Ok(())
    }

    /// `selected[i] = output[select[i]]`: each span's drafting NextN row.
    ///
    /// # Safety
    /// As [`Self::enqueue_accept`]; `output` is the NextN layer's 64-row output.
    pub(in crate::real::pro_model) unsafe fn enqueue_select(
        &mut self, output: &ProBf16Activation, stream: &SideStream,
    ) -> Result<&ProBf16Activation> {
        if output.rows != ROWS || output.buffer().bytes() != ROWS * HC_ROW_BYTES {
            return Err("Pro NextN graph select requires the whole NextN output".into());
        }
        unsafe {
            ops::select_rows_on(output.buffer(), ROWS, &mut self.selected.data, &self.select, LANE_ROWS,
                HC_ROW_BYTES, stream)?;
        }
        Ok(&self.selected)
    }

    /// Readback spans after the NextN pairs: accept and next bonus (32 i32
    /// each), then every status word.
    pub(in crate::real::pro_model) fn outputs(&self) -> [&DeviceBuf; 2] {
        [&self.accept, &self.next_bonus]
    }

    /// 1 + (h_proj chunks + 1) + LANES status words.
    pub(in crate::real::pro_model) fn statuses(&self) -> Vec<&DeviceBuf> {
        std::iter::once(&self.status).chain(&self.quant_invalid).chain(&self.embed_invalid).collect()
    }
}

/// Status words [`NextnGlue::statuses`] reads back.
pub(in crate::real::pro_model) const STATUS_WORDS: usize = 1 + H_CHUNKS + 1 + LANES;

fn array_of<T>(mut make: impl FnMut() -> Result<T>) -> Result<[T; LANES]> {
    let mut values = Vec::with_capacity(LANES);
    for _ in 0..LANES {
        values.push(make()?);
    }
    values.try_into().map_err(|_| "Pro NextN graph lane array differs".into())
}

/// The device results of one verify replay with the NextN draft.
pub(in crate::real::pro_model) struct NextnReplay {
    pub(in crate::real::pro_model) drafts: [Option<i32>; LANE_ROWS],
    /// Drafts each span accepted, up to `LANES - 1`.
    pub(in crate::real::pro_model) accept: [u8; LANE_ROWS],
    pub(in crate::real::pro_model) next_bonus: [i32; LANE_ROWS],
}

impl NextnReplay {
    /// Parse the accept outputs for `rows` real lane-A rows.
    pub(in crate::real::pro_model) fn parse(
        drafts: [Option<i32>; LANE_ROWS], outputs: &[u8], rows: usize,
    ) -> Result<Self> {
        if outputs.len() != 2 * LANE_ROWS * 4 || rows > LANE_ROWS {
            return Err("Pro NextN graph accept payload is truncated".into());
        }
        let word = |base: usize, index: usize| i32::from_ne_bytes(
            outputs[base + index * 4..base + index * 4 + 4].try_into().expect("four-byte word"));
        let mut accept = [0; LANE_ROWS];
        let mut next_bonus = [0; LANE_ROWS];
        for index in 0..rows {
            accept[index] = match usize::try_from(word(0, index)) {
                Ok(count) if count < LANES => count as u8,
                _ => return Err("Pro NextN graph accept count exceeds the draft lanes".into()),
            };
            next_bonus[index] = word(LANE_ROWS * 4, index);
        }
        Ok(Self { drafts, accept, next_bonus })
    }
}

/// The host form of the device accept for one owner's spans: `(accepted
/// drafts, next bonus)` per span from the lanes' argmax and the staged drafts.
/// Row k's argmax verifies the draft of row k + 1; the span accepts drafts
/// until the first mismatch and its next bonus is the last accepted row's
/// argmax.
pub(in crate::real::pro_model) fn host_accept(
    batch: &crate::pro_schedule::RankBatch, lanes: &[[Option<i32>; LANE_ROWS]; LANES],
) -> Result<Vec<(usize, i32)>> {
    let mut lane_rows = [0; LANES];
    batch.sequences.iter().map(|span| {
        if span.tokens.len() > LANES {
            return Err("Pro MTP verify span exceeds the verify lanes".into());
        }
        let mut sample = |lane: usize, lane_rows: &mut [usize; LANES]| {
            let value = lanes[lane][lane_rows[lane]];
            lane_rows[lane] += 1;
            value
        };
        let mut next = sample(0, &mut lane_rows).ok_or("Pro MTP verify bonus sample was absent")?;
        let mut accepted = 0;
        let mut matching = true;
        // Every row of the span ran; rows after the first mismatch are discarded.
        for row in 1..span.tokens.len() {
            let sampled = sample(row, &mut lane_rows).ok_or("Pro MTP verify draft sample was absent")?;
            if matching && next == batch.tokens[span.tokens.start + row] {
                accepted = row;
                next = sampled;
            } else {
                matching = false;
            }
        }
        Ok((accepted, next))
    }).collect()
}

/// The lane maps of a staged verify step (`maps[k - 1][i]`: span i's row in
/// draft lane k, or -1) and the row count of every lane.
pub(in crate::real::pro_model) fn lane_map(rows: &super::super::super::verify::VerifyRows) -> (Vec<Vec<i32>>, [usize; LANES]) {
    let mut counts = [0; LANES];
    counts[0] = rows.spans.len();
    let maps = (1..LANES).map(|lane| {
        rows.spans.iter().map(|&(_, width)| {
            if width > lane {
                counts[lane] += 1;
                counts[lane] as i32 - 1
            } else {
                -1
            }
        }).collect()
    }).collect();
    (maps, counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accept_payload_parses_flags_and_bonus() {
        let mut bytes = vec![0u8; 2 * LANE_ROWS * 4];
        bytes[0..4].copy_from_slice(&1i32.to_ne_bytes());
        bytes[LANE_ROWS * 4..LANE_ROWS * 4 + 4].copy_from_slice(&77i32.to_ne_bytes());
        bytes[LANE_ROWS * 4 + 4..LANE_ROWS * 4 + 8].copy_from_slice(&5i32.to_ne_bytes());
        let replay = NextnReplay::parse([None; LANE_ROWS], &bytes, 2).unwrap();
        assert_eq!((replay.accept[0], replay.accept[1]), (1, 0));
        assert_eq!((replay.next_bonus[0], replay.next_bonus[1]), (77, 5));
        bytes[4..8].copy_from_slice(&(LANES as i32).to_ne_bytes());
        assert!(NextnReplay::parse([None; LANE_ROWS], &bytes, 2).is_err());
    }

    fn batch(spans: &[&[i32]]) -> crate::pro_schedule::RankBatch {
        use crate::pro_schedule::{RankBatch, RequestId, SequenceSpan, SlotId};
        let mut batch = RankBatch::default();
        for (index, tokens) in spans.iter().enumerate() {
            let offset = batch.tokens.len();
            batch.tokens.extend_from_slice(tokens);
            batch.sequences.push(SequenceSpan {
                request: RequestId { epoch: 1, ordinal: index as u64 + 1 },
                slot: SlotId { owner: 0, index, generation: 1 },
                tokens: offset..offset + tokens.len(),
                positions: 100..100 + tokens.len(),
                sample: true,
            });
        }
        batch
    }

    #[test]
    fn two_row_spans_accept_as_eagle_1_1_2() {
        // Span 0 [10, 11]: the bonus row predicts 11 (accepted), its draft row predicts 12.
        // Span 1 [20]: one row. Span 2 [30, 31]: the bonus row predicts 39 (rejected).
        let batch = batch(&[&[10, 11], &[20], &[30, 31]]);
        let mut lanes = [[None; LANE_ROWS]; LANES];
        lanes[0][..3].copy_from_slice(&[Some(11), Some(21), Some(39)]);
        lanes[1][..2].copy_from_slice(&[Some(12), Some(32)]);
        assert_eq!(host_accept(&batch, &lanes).unwrap(), [(1, 12), (0, 21), (0, 39)]);
        let rows = super::super::super::super::verify::VerifyRows::new(&batch, Some(crate::pro_schedule::Phase::Decode)).unwrap();
        let (maps, counts) = lane_map(&rows);
        assert_eq!(maps[0], [0, -1, 1]);
        assert_eq!(counts[..2], [3, 2]);
    }

    #[cfg(ig_verify_lanes4)]
    #[test]
    fn wide_spans_accept_until_the_first_mismatch() {
        // Span 0 [10, 11, 12, 13]: all three drafts match, the last row predicts 14.
        // Span 1 [20, 21]: accepted, next 22. Span 2 [30, 31, 32]: draft 1 matches, draft 2 does
        // not (the row predicts 77). Span 3 [40, 41, 42, 43]: draft 1 is wrong, so the matching
        // later drafts are not accepted.
        let batch = batch(&[&[10, 11, 12, 13], &[20, 21], &[30, 31, 32], &[40, 41, 42, 43]]);
        let mut lanes = [[None; LANE_ROWS]; LANES];
        lanes[0][..4].copy_from_slice(&[Some(11), Some(21), Some(31), Some(49)]);
        lanes[1][..4].copy_from_slice(&[Some(12), Some(22), Some(77), Some(42)]);
        lanes[2][..3].copy_from_slice(&[Some(13), Some(33), Some(43)]);
        lanes[3][..2].copy_from_slice(&[Some(14), Some(44)]);
        assert_eq!(host_accept(&batch, &lanes).unwrap(), [(3, 14), (1, 22), (1, 77), (0, 49)]);
        let rows = super::super::super::super::verify::VerifyRows::new(&batch, Some(crate::pro_schedule::Phase::Decode)).unwrap();
        let (maps, counts) = lane_map(&rows);
        assert_eq!(maps, [vec![0, 1, 2, 3], vec![0, -1, 1, 2], vec![0, -1, -1, 1]]);
        assert_eq!(counts, [4, 4, 3, 2]);
        // A missing sample is an error, not a rejection.
        lanes[2][2] = None;
        assert!(host_accept(&batch, &lanes).is_err());
    }
}
