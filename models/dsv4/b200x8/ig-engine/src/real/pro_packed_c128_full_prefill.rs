//! Fresh M8192 C128 writes into the actual rank-local packed layer arenas.

use super::{
    allocate_staging, device_span, drain_prefill_copies, writer_status, Buffer,
    CachePool, Compression, DeviceBuf, PagedKv, Phase, ProOperatorOwner, ProPackedArtifact,
    ProPackedAttentionLayer, ProPackedAttentionRank, ProPackedBf16Prefill,
    Result, SequenceSpan, StepId, SwaWrite, HEAD_DIM, PER_THREAD_STREAM, Q_HEADS,
};
use crate::pro_paged_kv::SpanPages;
use crate::real::{
    pro_flashmla_v4_prefill::FULL_PREFILL_QUERY_ROWS as ROWS,
    pro_megamoe_abi::{verified_elf, Library},
    ProCompressor,
};
use std::ffi::{c_int, c_void};

const CONTEXT: usize = 9472;
const COMPRESSED: usize = ROWS / 128;
const PLAN_BYTES: usize = COMPRESSED * 16;
const LOC_BYTES: usize = ROWS * size_of::<i64>();
const QKV_WIDTH: usize = 2048;
const Q_A_WIDTH: usize = QKV_WIDTH - HEAD_DIM;

#[repr(C)]
struct C128Buffers {
    joined_f32: Buffer,
    ring_f32: Buffer,
    pooled_f32: Buffer,
    ape_f32: Buffer,
    plan_c_u8: Buffer,
    norm_f32: Buffer,
    rotary_f32: Buffer,
    out_loc_i64: Buffer,
    pages_u8: Buffer,
}

const _: () = {
    assert!(size_of::<Buffer>() == 16);
    assert!(size_of::<C128Buffers>() == 144);
    assert!(std::mem::offset_of!(C128Buffers, plan_c_u8) == 64);
    assert!(std::mem::offset_of!(C128Buffers, pages_u8) == 128);
};

type MakePlan =
    unsafe extern "C" fn(u32, *const i32, usize, *mut c_void, usize, *mut i64, usize) -> c_int;
type Enqueue = unsafe extern "C" fn(u32, f32, *const C128Buffers, i32, *mut c_void) -> c_int;

/// Device inputs from the pinned full-prompt projections, on the rank owner stream.
pub struct ProC128FullPrefillInputs<'a> {
    /// Post-RoPE BF16 [8192, 128, 512].
    pub query_bf16: &'a DeviceBuf,
    /// Fused BF16 [8192, 2048], with KV at column 1536.
    pub qkv_a_bf16: &'a DeviceBuf,
    /// One joined F32 [8192, 1024] projection, WKV columns followed by gate.
    pub joined_compressor_f32: &'a DeviceBuf,
}

/// Verified direct C128 reducer and cache store, with single-rank scratch.
pub struct ProC128FullPrefill {
    owner: ProOperatorOwner,
    rank: crate::real::ProRank,
    plan: DeviceBuf,
    locations: DeviceBuf,
    ring: DeviceBuf,
    pooled: DeviceBuf,
    positions: DeviceBuf,
    make_plan: MakePlan,
    enqueue: Enqueue,
    _library: Library,
}

pub(super) fn fresh_span(pages: &PagedKv, step: StepId) -> Result<(&SequenceSpan, SpanPages<'_>)> {
    if pages.config().max_context != CONTEXT
        || pages.config().prefill_tokens_per_owner != ROWS
        || pages.dispatched_phase(step)? != Some(Phase::Prefill)
    {
        return Err("Full C128 requires a dispatched 9472-context prefill".into());
    }
    let mut rows = pages.dispatched_rows(step)?;
    let (span, view) = rows.next().ok_or("Full C128 prefill span is absent")?;
    if rows.len() != 0 || span.positions != (0..ROWS) || span.tokens != (0..ROWS) || !span.sample {
        return Err("Full C128 prefill needs one fresh, complete 8192-token span".into());
    }
    Ok((span, view))
}

impl ProPackedAttentionRank {
    /// Bind only the dedicated, sealed M8192 C128 bridge from the CPU asset build.
    pub fn allocate_c128_full_prefill(
        &self,
        artifact: ProPackedArtifact<'_>,
        flash: ProPackedArtifact<'_>,
        slots: usize,
    ) -> Result<(ProC128FullPrefill, ProPackedBf16Prefill)> {
        self.owner.check()?;
        if self.max_context != CONTEXT {
            return Err("Full C128 writer requires the verified rotary extent".into());
        }
        let library = Library::open(&verified_elf(artifact.path, artifact.sha256)?)?;
        let make_plan: MakePlan = unsafe { library.symbol(c"ds_pro_c128_full_make_plan")? };
        let enqueue: Enqueue = unsafe { library.symbol(c"ds_pro_c128_full_enqueue")? };
        let workspace = self.allocate_bf16_prefill_with_rows(flash, slots, ROWS)?;
        let mut positions = allocate_staging(&self.owner, LOC_BYTES)?;
        let bytes: Vec<_> = (0..ROWS as i64).flat_map(i64::to_le_bytes).collect();
        positions.write(0, &bytes)?;
        let writer = ProC128FullPrefill {
            owner: self.owner.child(),
            rank: self.rank,
            positions,
            make_plan,
            enqueue,
            _library: library,
            plan: allocate_staging(&self.owner, PLAN_BYTES)?,
            locations: allocate_staging(&self.owner, LOC_BYTES)?,
            ring: allocate_staging(&self.owner, 128 * HEAD_DIM * 2 * size_of::<f32>())?,
            pooled: allocate_staging(&self.owner, COMPRESSED * HEAD_DIM * size_of::<f32>())?,
        };
        Ok((writer, workspace))
    }
}

impl ProPackedAttentionLayer {
    /// Run the real fresh C128 cache writers and one boxed FlashMLA call.
    /// The owning slot supplies the same official compressor used by subsequent
    /// decode. Finish the returned full-attention output before committing the slot.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) fn execute_c128_full_prefill<'a>(
        &mut self,
        runtime: &ProPackedAttentionRank,
        pages: &PagedKv,
        step: StepId,
        compressor: &mut ProCompressor,
        writer: &mut ProC128FullPrefill,
        workspace: &'a mut ProPackedBf16Prefill,
        inputs: ProC128FullPrefillInputs<'_>,
        attention_sink: &DeviceBuf,
    ) -> Result<&'a mut DeviceBuf> {
        self.owner.check()?;
        writer.owner.check()?;
        workspace.check(runtime, pages)?;
        if self.poisoned
            || self.compression != Compression::C128
            || self.owner.device != runtime.owner.device
            || writer.rank != runtime.rank
            || self.owner.device != writer.owner.device
            || pages.config().owner != runtime.rank.rank()
            || workspace.query_cap() != ROWS
            || self.swa.layout != pages.layout(CachePool::Swa)
            || self
                .last_step
                .is_some_and(|last| (step.epoch, step.ordinal) <= (last.epoch, last.ordinal))
        {
            return Err("Full C128 layer, scratch, page owner or step differs".into());
        }
        device_span(
            &self.owner,
            inputs.query_bf16,
            ROWS * Q_HEADS * HEAD_DIM * 2,
        )?;
        device_span(&self.owner, inputs.qkv_a_bf16, ROWS * QKV_WIDTH * 2)?;
        device_span(
            &self.owner,
            inputs.joined_compressor_f32,
            ROWS * 2 * HEAD_DIM * 4,
        )?;
        device_span(&self.owner, attention_sink, Q_HEADS * 4)?;
        let pool = self
            .extra
            .as_mut()
            .ok_or("Full C128 layer cache is absent")?;
        if pool.layout != pages.layout(CachePool::C128) {
            return Err("Full C128 compressed page owner differs".into());
        }
        let (swa_slots, physical) = workspace.full_dense_slots(pages, step)?;
        let mut plan = [0u8; PLAN_BYTES];
        let mut locations = vec![-1; ROWS];
        let status = unsafe {
            (writer.make_plan)(
                pool.layout.pages,
                physical.as_ptr(),
                physical.len(),
                plan.as_mut_ptr().cast(),
                plan.len(),
                locations.as_mut_ptr(),
                locations.len(),
            )
        };
        if status != 0 {
            return Err(format!("Pinned C128 full prefill plan failed (CUDA {status})").into());
        }
        writer.plan.write(0, &plan)?;
        writer.locations.write(
            0,
            &locations
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        crate::real::pro_prefill_marks::mark("c128.plan");

        self.poisoned = true;
        let output =
            compressor.write_fresh_c128(&self.source, self.layer, |ape, norm, epsilon| {
                let reduced = C128Buffers {
                    joined_f32: Buffer::read(inputs.joined_compressor_f32),
                    ring_f32: Buffer::write(&mut writer.ring),
                    pooled_f32: Buffer::write(&mut writer.pooled),
                    ape_f32: Buffer::read(ape),
                    norm_f32: Buffer::read(norm),
                    plan_c_u8: Buffer::read(&writer.plan),
                    rotary_f32: Buffer::read(&runtime.compressed_rope),
                    out_loc_i64: Buffer::read(&writer.locations),
                    pages_u8: Buffer::write(&mut pool.bytes),
                };
                let swa = SwaWrite {
                    projection: Buffer {
                        ptr: inputs.qkv_a_bf16.ptr_at(Q_A_WIDTH * 2).cast_mut().cast(),
                        bytes: (inputs.qkv_a_bf16.bytes() - Q_A_WIDTH * 2) as u64,
                    },
                    norm_weight: Buffer::read(&self.norm_bf16),
                    rotary: Buffer::read(&runtime.compressed_rope),
                    positions: Buffer::read(&writer.positions),
                    slots: swa_slots,
                    pages: Buffer::write(&mut self.swa.bytes),
                    rows: ROWS as i64,
                    projection_row_stride: QKV_WIDTH as i64,
                    rotary_rows: CONTEXT as i64,
                    page_count: self.swa.layout.pages as i64,
                };
                let call = || -> Result<()> {
                    let status = unsafe {
                        (writer.enqueue)(
                            pool.layout.pages,
                            epsilon,
                            &reduced,
                            self.owner.device,
                            PER_THREAD_STREAM,
                        )
                    };
                    if status != 0 {
                        return Err(format!(
                            "Pinned C128 full prefill write failed (CUDA {status})"
                        )
                        .into());
                    }
                    let native_swa = &runtime.writers.swa;
                    let status = unsafe {
                        (native_swa.launch)(
                            native_swa.handle.as_ptr(),
                            &swa,
                            self.owner.device,
                            PER_THREAD_STREAM,
                            self.epsilon,
                        )
                    };
                    writer_status(status, runtime.writers.last_error)
                };
                let launched = call();
                drain_prefill_copies();
                crate::real::pro_prefill_marks::mark("c128.write");
                launched?;
                workspace.attend_full_dense(
                    pages, step,
                    &self.swa,
                    Some(pool),
                    inputs.query_bf16,
                    attention_sink,
                )
            })?;
        self.last_step = Some(step);
        self.poisoned = false;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real::pro_packed_attention::{make_bf16_gather, ProPackedSequence};
    use crate::pro_paged_kv::Config as KvConfig;
    use crate::pro_schedule::{Config, ProScheduler, DP_OWNERS, MAX_PLANNER_SLOTS_PER_OWNER};

    #[test]
    fn c128_8192_writer_uses_the_dispatched_production_book() {
        let mut scheduler = ProScheduler::new(
            Config {
                slots_per_owner: MAX_PLANNER_SLOTS_PER_OWNER,
                max_waiting_per_owner: 32,
                max_context: CONTEXT,
                prefill_tokens_per_owner: ROWS,
            },
            4,
        )
        .unwrap();
        let mut book = PagedKv::new(KvConfig {
            owner: 0,
            epoch: 4,
            slots: MAX_PLANNER_SLOTS_PER_OWNER,
            max_context: CONTEXT,
            prefill_tokens_per_owner: ROWS,
        })
        .unwrap();

        scheduler.submit(0, vec![1; ROWS], 3).unwrap();
        let batch = scheduler
            .prepare_rank_local_step([true; DP_OWNERS])
            .unwrap()
            .unwrap();
        book.prepare(&batch).unwrap();
        assert!(fresh_span(&book, batch.id).is_err());
        book.mark_dispatched(batch.id).unwrap();
        let (span, view) = fresh_span(&book, batch.id).unwrap();
        assert_eq!(span.positions, 0..ROWS);
        assert_eq!(book.layout(CachePool::C128).pages, 1184);
        assert_eq!(view.writes(CachePool::C128), 0..64);
        assert_eq!(view.writes(CachePool::Swa), 0..8192);
        let gather = make_bf16_gather(
            &book,
            batch.id,
            Compression::C128,
            &[ProPackedSequence {
                span,
                c4_selection: &[],
            }],
        )
        .unwrap();
        let (swa_rows, compressed_rows, width, lengths) = gather.geometry();
        assert_eq!((swa_rows, compressed_rows, width), (8192, 64, 256));
        assert_eq!(lengths[126..129], [127, 129, 129]);
        assert_eq!(lengths[8191], 192);
        assert!(fresh_span(
            &book,
            StepId {
                epoch: 3,
                ordinal: batch.id.ordinal
            }
        )
        .is_err());
    }

    #[test]
    fn c128_8192_writer_rejects_shorter_and_multi_request_spans() {
        for prompts in [vec![ROWS - 1], vec![ROWS / 2, ROWS / 2]] {
            let mut scheduler = ProScheduler::new(
                Config {
                    slots_per_owner: MAX_PLANNER_SLOTS_PER_OWNER,
                    max_waiting_per_owner: 32,
                    max_context: CONTEXT,
                    prefill_tokens_per_owner: ROWS,
                },
                4,
            )
            .unwrap();
            let mut book = PagedKv::new(KvConfig {
                owner: 0,
                epoch: 4,
                slots: MAX_PLANNER_SLOTS_PER_OWNER,
                max_context: CONTEXT,
                prefill_tokens_per_owner: ROWS,
            })
            .unwrap();
            for prompt in prompts {
                scheduler.submit(0, vec![1; prompt], 3).unwrap();
            }
            let batch = scheduler
                .prepare_rank_local_step([true; DP_OWNERS])
                .unwrap()
                .unwrap();
            book.prepare(&batch).unwrap();
            book.mark_dispatched(batch.id).unwrap();
            assert!(fresh_span(&book, batch.id).is_err());
        }
    }
}
