//! R2 D-1b: NextN (MTP) side pass after an all-owner full M8192 prefill.
//!
//! Input (SGLang deepseek_v4_nextn): `e_proj(enorm(embed(t[1..] + [s])))`
//! broadcast over the four mHC lanes plus `h_proj(hnorm(h))` per lane, where h
//! is the main model's pre-head residual and s the token sampled from it. The
//! NextN layer runs through the same full prefill layer path as the main
//! layers (pure SWA, MegaMoE, mHC); its own mHC head and norm feed the shared
//! TP head. The pass reads the main model's state and writes only the NextN
//! layer's SWA cache, so the step's sampled tokens are unchanged. The first
//! draft (NextN argmax at the last prompt row) is logged with the request key
//! for offline acceptance against the second generated token.
use super::packed_slots::PackedSlotBackend;
use super::tp_head::HeadRows;
use super::*;
use crate::pro_schedule::{Phase, RankLocalMode, RankLocalStepPlan, StepId, FULL_PREFILL_PROMPT};

const ROWS: usize = 8192;
const HIDDEN: usize = 7168;
const LANES: usize = 4;
/// Input norms and projections run in M1024 chunks, so each temporary stays
/// as small as a main layer's and the residual is rewritten in place.
const CHUNK: usize = 1024;
const CHUNK_BYTES: usize = CHUNK * HIDDEN * 2;

/// `IG_PRO_NEXTN_PREFILL=1` (requires `IG_PRO_NEXTN=1`) runs the side pass.
pub(super) fn prefill_enabled() -> bool {
    std::env::var("IG_PRO_NEXTN_PREFILL").as_deref() == Ok("1") || mtp_enabled()
}

/// `IG_PRO_NEXTN_MTP=1` (EAGLE 1-1-2): decode verifies `[bonus, draft]` and
/// the NextN layer extends the next draft. Implies the prefill side pass.
pub(super) fn mtp_enabled() -> bool {
    std::env::var("IG_PRO_NEXTN_MTP").as_deref() == Ok("1")
}

/// Every owner runs one sampled full M8192 prompt from position 0: the NextN
/// MegaMoE layer and the TP head are collectives, so all owners must agree
/// from the common plan alone.
pub(super) fn all_owner_full_prefill(plan: &RankLocalStepPlan) -> bool {
    plan.mode == RankLocalMode::Prefill
        && plan.ranks.iter().zip(&plan.rank_modes).all(|(rank, mode)| {
            *mode == Some(Phase::Prefill)
                && rank.tokens.len() == FULL_PREFILL_PROMPT
                && matches!(rank.sequences.as_slice(),
                    [span] if span.sample && span.positions == (0..FULL_PREFILL_PROMPT))
        })
}

/// Python `json.dumps(list)` SHA-256 prefix, the key of `r2-tokens.jsonl`.
fn input_key(tokens: &[i32]) -> String {
    let mut dump = String::with_capacity(tokens.len() * 7 + 2);
    dump.push('[');
    for (index, token) in tokens.iter().enumerate() {
        if index > 0 {
            dump.push_str(", ");
        }
        dump.push_str(&token.to_string());
    }
    dump.push(']');
    ring::digest::digest(&ring::digest::SHA256, dump.as_bytes()).as_ref()[..16]
        .iter().map(|byte| format!("{byte:02x}")).collect()
}

impl ProModel {
    /// Allocate the NextN packed SWA layer and its full prefill controls.
    pub(super) fn attach_nextn_full_prefill(
        nextn: &mut ProNextn,
        backend: &mut PackedSlotBackend,
        pages: &crate::pro_paged_kv::PagedKv,
    ) -> Result<()> {
        let full = backend.full_prefill.as_mut().ok_or("NextN prefill requires full prefill assets")?;
        let (norm, _) = nextn.block.attention.packed_swa_norm_source();
        let layer = backend.runtime.allocate_layer(crate::real::pro_native::PRO_NEXTN_LAYER, pages, norm)?;
        full.attach_nextn(&mut nextn.block)?;
        backend.nextn_layer = Some(layer);
        Ok(())
    }

    /// Reset the NextN attention state of freshly admitted wide packed slots.
    pub(super) fn reset_nextn_slots(&mut self, slots: impl Iterator<Item = usize>) -> Result<()> {
        if let Some(nextn) = self.nextn.as_mut() {
            for slot in slots {
                nextn.block.wide_packed_slot_mut(slot)?.reset()?;
            }
        }
        Ok(())
    }

    /// Run the NextN layer over the prompt and log the first draft. The caller
    /// has sampled `first` from `residual`, which this pass consumes in place.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nextn_full_prefill_draft(
        &mut self,
        id: StepId,
        slot: usize,
        prompt: &[i32],
        first: i32,
        residual: &mut ProBf16Activation,
        rows: &HeadRows,
    ) -> Result<i32> {
        self.owner.check()?;
        if prompt.len() != ROWS || (residual.rows, residual.cols) != (ROWS, LANES * HIDDEN) {
            return Err("Pro NextN prefill requires one M8192 prompt and its HC residual".into());
        }
        let started = Instant::now();
        let mut shifted = prompt[1..].to_vec();
        shifted.push(first);
        let pool = ig_kernels::device_pool::enter();
        let relaxed = ig_kernels::device_pool::relaxed();
        {
            let nextn = self.nextn.as_ref().ok_or("Pro NextN block is not resident")?;
            let chunk = |data| ProBf16Activation { data, rows: CHUNK, cols: HIDDEN, owner: self.owner.child() };
            // h: residual [rows, 4, 7168] is 32768 lane rows; hnorm and h_proj
            // act per lane row, so each M1024 lane chunk is rewritten in place.
            for lane_chunk in 0..ROWS * LANES / CHUNK {
                let offset = lane_chunk * CHUNK_BYTES;
                let mut lanes = chunk(allocate(&self.owner, CHUNK_BYTES)?);
                ig_kernels::copy_d2d_async(&mut lanes.data, 0, residual.buffer(), offset, CHUNK_BYTES)?;
                let lanes = nextn.hnorm.apply_nextn_bf16(&lanes)?;
                let lanes = nextn.h_proj.apply(&self.context, &lanes.quantize_fp8(1, CHUNK)?)?;
                ig_kernels::copy_d2d_async(&mut residual.data, offset, lanes.buffer(), 0, CHUNK_BYTES)?;
            }
            // e: broadcast over the four lanes of the same token rows.
            for (row_chunk, tokens) in shifted.chunks_exact(CHUNK).enumerate() {
                let embed = self.embedding.gather(tokens)?.round_bf16()?;
                let embed = nextn.enorm.apply_nextn_bf16(&embed)?;
                let embed = nextn.e_proj.apply(&self.context, &embed.quantize_fp8(1, CHUNK)?)?;
                ig_kernels::pro_native_ops::pro_hc4_broadcast_add_async(
                    &mut residual.data, row_chunk * CHUNK, embed.buffer(), CHUNK,
                )?;
            }
        }
        let x = residual;
        {
            let experts = self.packed_experts.as_mut().ok_or("Pro NextN prefill requires MegaMoE")?;
            let tokens = experts.upload_full_prefill_tokens(&shifted)?;
            let backend = self.packed_backend.as_mut().ok_or("Pro NextN prefill requires packed attention")?;
            let PackedSlotBackend { runtime, full_prefill, nextn_layer, .. } = backend;
            let full = full_prefill.as_mut().ok_or("Pro NextN prefill requires full prefill assets")?;
            let layer = nextn_layer.as_mut().ok_or("Pro NextN packed layer is absent")?;
            let pages = &self.slot_epoch.as_ref().and_then(|state| state.packed.as_ref())
                .ok_or("Pro NextN prefill pages are absent")?.pages;
            let nextn = self.nextn.as_mut().ok_or("Pro NextN block is not resident")?;
            full.layer(crate::real::pro_native::PRO_NEXTN_LAYER, &mut nextn.block, slot, &self.context,
                runtime, layer, pages, id, experts, &tokens, x, &mut None, None)?;
            relaxed.finish()?;
        }
        drop(pool);
        self.launch_tp_head_for(rows, std::slice::from_ref(x), &[0], true)?;
        let draft = self.sample_tp_head(rows, &[0], 1)?[0].ok_or("Pro NextN head produced no draft")?;
        eprintln!("PRO_NEXTN_DRAFT {}", json!({
            "step": [id.epoch, id.ordinal], "rank": self.rank.rank(), "slot": slot,
            "key": input_key(prompt), "first": first, "draft": draft,
            "seconds": started.elapsed().as_secs_f64(),
        }));
        Ok(draft)
    }
}

impl ProModel {
    /// R2 D-2 draft-extend: the NextN layer over this decode step's rows. Each
    /// row's input is the target argmax at that row and the row's pre-head
    /// residual (consumed in place); positions are the rows' own. The draft
    /// of span i is the NextN argmax at its row `accept[i] - 1`. Every owner
    /// calls this in the same decode steps (MegaMoE and TP head collectives).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nextn_decode_drafts(
        &mut self,
        id: StepId,
        rows: &super::verify::VerifyRows,
        argmax: &[i32],
        residual: &mut Vec<ProBf16Activation>,
        accept: &[usize],
        head: &HeadRows,
        pages: &crate::pro_paged_kv::PagedKv,
        pairs: &mut DeviceBuf,
    ) -> Result<Vec<i32>> {
        self.owner.check()?;
        let count = rows.rows();
        if argmax.len() != count || residual.len() != count || accept.len() != rows.spans.len()
            || count > 64
        {
            return Err("Pro NextN draft-extend rows differ from the decode step".into());
        }
        // A slot whose NextN cursor missed steps starts at this step's rows.
        let mut repositioned = 0;
        {
            let nextn = self.nextn.as_mut().ok_or("Pro NextN block is not resident")?;
            for span in &rows.passes[0] {
                let attention = nextn.block.wide_packed_slot_mut(span.slot.index)?;
                if attention.next_position() != span.positions.start {
                    attention.reposition_swa(span.positions.start)?;
                    repositioned += 1;
                }
            }
        }
        if count > 0 {
            let nextn = self.nextn.as_ref().ok_or("Pro NextN block is not resident")?;
            const LANE_CHUNK: usize = 128;
            let lane_rows = count * LANES;
            let mut packed = allocate(&self.owner, lane_rows.div_ceil(LANE_CHUNK) * LANE_CHUNK * HIDDEN * 2)?;
            let packed_bytes = packed.bytes();
            ig_kernels::zero_async(&mut packed, packed_bytes)?;
            for (row, input) in residual.iter().enumerate() {
                ig_kernels::copy_d2d_async(&mut packed, row * LANES * HIDDEN * 2, input.buffer(), 0, LANES * HIDDEN * 2)?;
            }
            let chunk_bytes = LANE_CHUNK * HIDDEN * 2;
            for chunk in 0..lane_rows.div_ceil(LANE_CHUNK) {
                let mut lanes = ProBf16Activation {
                    data: allocate(&self.owner, chunk_bytes)?, rows: LANE_CHUNK, cols: HIDDEN, owner: self.owner.child(),
                };
                ig_kernels::copy_d2d_async(&mut lanes.data, 0, &packed, chunk * chunk_bytes, chunk_bytes)?;
                let lanes = nextn.hnorm.apply_nextn_bf16(&lanes)?;
                let lanes = nextn.h_proj.apply(&self.context, &lanes.quantize_fp8(1, LANE_CHUNK)?)?;
                ig_kernels::copy_d2d_async(&mut packed, chunk * chunk_bytes, lanes.buffer(), 0, chunk_bytes)?;
            }
            const TOKEN_CHUNK: usize = 64;
            let mut padded = argmax.to_vec();
            padded.resize(TOKEN_CHUNK, 0);
            let embed = self.embedding.gather(&padded)?.round_bf16()?;
            let embed = nextn.enorm.apply_nextn_bf16(&embed)?;
            let embed = nextn.e_proj.apply(&self.context, &embed.quantize_fp8(1, TOKEN_CHUNK)?)?;
            ig_kernels::pro_native_ops::pro_hc4_broadcast_add_async(&mut packed, 0, embed.buffer(), count)?;
            for (row, output) in residual.iter_mut().enumerate() {
                ig_kernels::copy_d2d_async(&mut output.data, 0, &packed, row * LANES * HIDDEN * 2, LANES * HIDDEN * 2)?;
            }
            ig_kernels::sync_per_thread()?;
        }
        {
            let experts = self.packed_experts.as_mut().ok_or("Pro NextN draft-extend requires MegaMoE")?;
            let backend = self.packed_backend.as_mut().ok_or("Pro NextN draft-extend requires packed attention")?;
            let PackedSlotBackend { runtime, nextn_layer, .. } = backend;
            let layer = nextn_layer.as_mut().ok_or("Pro NextN packed layer is absent")?;
            let nextn = self.nextn.as_mut().ok_or("Pro NextN block is not resident")?;
            super::verify::rows_layer(&mut nextn.block, layer, crate::real::pro_native::PRO_NEXTN_LAYER, runtime,
                &self.context, &self.owner, pages, id, experts, rows, argmax, residual)?;
        }
        let picks = rows.spans.iter().zip(accept)
            .map(|(&(first, width), &accepted)| {
                if !(1..=width).contains(&accepted) {
                    return Err("Pro NextN draft row is outside its span".into());
                }
                Ok(first + accepted - 1)
            })
            .collect::<Result<Vec<_>>>()?;
        self.launch_tp_head_for(head, residual, &picks, true)?;
        let tokens = self.sample_tp_head_with(pairs, head, &picks, residual.len())?;
        if repositioned > 0 {
            eprintln!("PRO_NEXTN_REPOSITION {}", json!({"step": [id.epoch, id.ordinal], "slots": repositioned}));
        }
        picks.iter().map(|&row| tokens[row].ok_or("Pro NextN head produced no draft".into())).collect()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn input_key_matches_python_json_dumps() {
        // python3 -c 'import hashlib,json;print(hashlib.sha256(json.dumps([1,22,333]).encode()).hexdigest()[:32])'
        assert_eq!(super::input_key(&[1, 22, 333]), "276d8737d9d5a80805e0731e8d5ae189");
    }
}
