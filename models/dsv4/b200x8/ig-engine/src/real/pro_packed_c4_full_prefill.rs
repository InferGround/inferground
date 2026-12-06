//! Wires the full C4 indexer to the rank's packed caches and BF16 FlashMLA.

use super::{
    allocate_staging, device_span, drain_prefill_copies, writer_status, Buffer, CachePool,
    Compression, DeviceBuf, PagedKv, Phase, ProOperatorOwner, ProPackedArtifact,
    ProPackedAttentionLayer, ProPackedAttentionRank, ProPackedBf16Prefill, Result, StepId,
    SwaWrite, HEAD_DIM, PER_THREAD_STREAM, Q_HEADS,
};
use crate::real::pro_c4_nonpaged_8192::ProC4Nonpaged8192Metadata;
use crate::real::pro_flashmla_v4_prefill::FULL_PREFILL_QUERY_ROWS as ROWS;
use crate::real::pro_megamoe_abi::{verified_elf, Library};
use crate::{
    pro_paged_kv::SpanPages,
    pro_schedule::{RequestId, SlotId},
    ProC4Nonpaged8192, ProC4Nonpaged8192Query, ProCompressor, ProRank,
};
use std::{
    ffi::{c_int, c_void},
    mem::{offset_of, size_of},
};

const CONTEXT: usize = 9472;
const C4_ROWS: usize = ROWS / 4;
const C4_PAGE_TOKENS: usize = 64;
const C4_PAGES: usize = C4_ROWS / C4_PAGE_TOKENS;
const PLAN_BYTES: usize = C4_ROWS * 16;
const POSITION_BYTES: usize = ROWS * size_of::<i64>();
const QKV_WIDTH: usize = 2048;

#[repr(C)]
struct C4Buffers {
    joined: Buffer,
    dummy_ring: Buffer,
    pooled: Buffer,
    ape: Buffer,
    plan: Buffer,
    norm: Buffer,
    rotary: Buffer,
    locations: Buffer,
    pages: Buffer,
}

const _: () = {
    assert!(size_of::<C4Buffers>() == 144);
    assert!(offset_of!(C4Buffers, plan) == 64);
    assert!(offset_of!(C4Buffers, pages) == 128);
};

type MakePlan =
    unsafe extern "C" fn(u32, *const i32, usize, *mut c_void, usize, *mut i64, usize) -> c_int;
type Enqueue = unsafe extern "C" fn(u32, u32, f32, *const C4Buffers, i32, *mut c_void) -> c_int;

/// Exact same-stream cache writers for both C4 compression roles.
pub struct ProC4FullCache {
    owner: ProOperatorOwner,
    rank: ProRank,
    plan: DeviceBuf,
    locations: DeviceBuf,
    positions: DeviceBuf,
    swa_slots: DeviceBuf,
    extra_slots: DeviceBuf,
    step_metadata: Option<C4StepMetadata>,
    selector_metadata: Option<ProC4Nonpaged8192Metadata>,
    pooled: DeviceBuf,
    ring: DeviceBuf,
    make_plan: MakePlan,
    enqueue: Enqueue,
    _library: Library,
}

/// The WKV columns precede the gate columns in each F32 joined projection.
pub struct ProC4FullCacheInputs<'a> {
    pub qkv_a_bf16: &'a DeviceBuf,
    pub main_joined_f32: &'a DeviceBuf,
    pub index_joined_f32: &'a DeviceBuf,
}

/// The exact fused query kernel and pinned nonpaged scorer/gather pair.
pub struct ProPackedC4FullPrefillArtifacts<'a> {
    pub query: ProPackedArtifact<'a>,
    pub nonpaged: ProPackedArtifact<'a>,
    pub gather: ProPackedArtifact<'a>,
    pub gather_kernel: &'a str,
    pub gather_shared_bytes: u32,
}

/// Producers have finished the packed SWA/C4 writes for this dispatched step.
pub struct ProPackedC4FullPrefillInputs<'a> {
    /// Post-RoPE BF16 [8192,128,512].
    pub query_bf16: &'a DeviceBuf,
    /// C4 indexer BF16 [8192,64,128] before fused RoPE, Hadamard and FP8.
    pub index_query_bf16: &'a DeviceBuf,
    /// C4 indexer BF16 [8192,64] before the fused per-head scaling.
    pub index_weights_bf16: &'a DeviceBuf,
    pub index_weight_stride: usize,
    pub attention_sink_f32: &'a DeviceBuf,
}

pub struct ProPackedC4FullPrefill {
    rank: ProRank,
    query: ProC4Nonpaged8192Query,
    nonpaged: ProC4Nonpaged8192,
}

struct C4FullGather {
    swa: Box<[i32; ROWS]>,
    extra: Box<[i32; C4_ROWS]>,
    index_pages: [u32; C4_PAGES],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct C4StepKey {
    book: *const PagedKv,
    step: StepId,
    request: RequestId,
    slot: SlotId,
}

struct C4StepMetadata {
    key: C4StepKey,
    gather: C4FullGather,
}

pub(super) enum C4GatherIds<'a> {
    Host(&'a [i32; ROWS], &'a [i32; C4_ROWS]),
    Staged(&'a DeviceBuf, &'a DeviceBuf),
}

fn dispatched_span(pages: &PagedKv, step: StepId) -> Result<(C4StepKey, SpanPages<'_>)> {
    if pages.config().max_context != CONTEXT
        || pages.config().prefill_tokens_per_owner != ROWS
        || pages.dispatched_phase(step)? != Some(Phase::Prefill)
    {
        return Err("Full C4 needs a dispatched 9472-context prefill".into());
    }
    let mut rows = pages.dispatched_rows(step)?;
    let (span, view) = rows.next().ok_or("Full C4 prefill span is absent")?;
    if rows.len() != 0 || span.positions != (0..ROWS) || span.tokens != (0..ROWS) || !span.sample {
        return Err("Full C4 prefill needs one fresh complete 8192-token request".into());
    }
    Ok((C4StepKey {
        book: std::ptr::from_ref(pages),
        step,
        request: span.request,
        slot: span.slot,
    }, view))
}

fn full_gather(view: SpanPages<'_>) -> Result<C4FullGather> {
    let mut index_pages = [-1; C4_PAGES];
    if view.copy_c4_index_table(&mut index_pages)? as usize != C4_ROWS {
        return Err("Full C4 index table does not cover its chronological prefix".into());
    }
    let mut index_table = [0; C4_PAGES];
    for (target, value) in index_table.iter_mut().zip(index_pages) {
        *target = u32::try_from(value)?;
    }
    let gather = |pool, len| {
        (0..len)
            .map(|row| view.row_id(pool, row))
            .collect::<std::result::Result<Vec<_>, _>>()
    };
    Ok(C4FullGather {
        swa: gather(CachePool::Swa, ROWS)?
            .into_boxed_slice()
            .try_into()
            .map_err(|_| "Full C4 SWA extent differs")?,
        extra: gather(CachePool::C4, C4_ROWS)?
            .into_boxed_slice()
            .try_into()
            .map_err(|_| "Full C4 extra extent differs")?,
        index_pages: index_table,
    })
}

fn prepare_step_metadata(
    current: &mut Option<C4StepMetadata>,
    pages: &PagedKv,
    step: StepId,
    stage: impl FnOnce(&C4FullGather) -> Result<()>,
) -> Result<()> {
    let (key, span) = dispatched_span(pages, step)?;
    if current.as_ref().is_some_and(|metadata| metadata.key == key) {
        return Ok(());
    }
    // A partial write must not publish a usable device descriptor set.
    *current = None;
    let gather = full_gather(span)?;
    stage(&gather)?;
    *current = Some(C4StepMetadata { key, gather });
    Ok(())
}

fn step_gather<'a>(
    current: &'a Option<C4StepMetadata>,
    pages: &PagedKv,
    step: StepId,
) -> Result<&'a C4FullGather> {
    let (key, _) = dispatched_span(pages, step)?;
    current
        .as_ref()
        .filter(|metadata| metadata.key == key)
        .map(|metadata| &metadata.gather)
        .ok_or_else(|| "Full C4 metadata does not own the dispatched step".into())
}

impl ProPackedAttentionRank {
    pub fn allocate_c4_full_cache(
        &self,
        artifact: ProPackedArtifact<'_>,
    ) -> Result<ProC4FullCache> {
        self.owner.check()?;
        if self.max_context != CONTEXT || self.c4_index.is_none() {
            return Err("Full C4 writer needs existing packed arenas and 9472 rotary rows".into());
        }
        let library = Library::open(&verified_elf(artifact.path, artifact.sha256)?)?;
        let make_plan: MakePlan = unsafe { library.symbol(c"ds_pro_c4_full_make_plan")? };
        let enqueue: Enqueue = unsafe { library.symbol(c"ds_pro_c4_full_enqueue")? };
        let mut positions = allocate_staging(&self.owner, POSITION_BYTES)?;
        let pos: Vec<_> = (0..ROWS as i64).collect();
        positions.write(0, ig_kernels::as_bytes(&pos))?;
        Ok(ProC4FullCache {
            owner: self.owner.child(),
            rank: self.rank,
            plan: allocate_staging(&self.owner, PLAN_BYTES)?,
            locations: allocate_staging(&self.owner, POSITION_BYTES)?,
            positions,
            swa_slots: allocate_staging(&self.owner, ROWS * size_of::<i32>())?,
            extra_slots: allocate_staging(&self.owner, C4_ROWS * size_of::<i32>())?,
            step_metadata: None,
            selector_metadata: None,
            pooled: allocate_staging(&self.owner, C4_ROWS * HEAD_DIM * 4)?,
            ring: allocate_staging(&self.owner, 8 * 4 * HEAD_DIM * 4)?,
            make_plan,
            enqueue,
            _library: library,
        })
    }

    /// Bind the one-call BF16 workspace through the same bridge used by decode.
    pub fn allocate_full_prefill_workspace(
        &self,
        flash: ProPackedArtifact<'_>,
        slots: usize,
    ) -> Result<ProPackedBf16Prefill> {
        self.allocate_bf16_prefill_with_rows(flash, slots, ROWS)
    }

    /// Verify and open the exact dual output and device index-combine symbols.
    pub fn allocate_c4_full_prefill(
        &self,
        artifacts: ProPackedC4FullPrefillArtifacts<'_>,
        reserve: u64,
    ) -> Result<ProPackedC4FullPrefill> {
        self.owner.check()?;
        if self.max_context != CONTEXT || self.c4_index.is_none() {
            return Err("Full C4 requires the resident C4 index arena and 9472 rotary rows".into());
        }
        let device = self.owner.device;
        let query = ProC4Nonpaged8192Query::open(device, reserve, artifacts.query)?;
        let nonpaged = ProC4Nonpaged8192::open_with_shared(
            device,
            reserve,
            artifacts.nonpaged,
            artifacts.gather,
            artifacts.gather_kernel,
            artifacts.gather_shared_bytes,
        )?;
        nonpaged.require_full_prefill()?;
        Ok(ProPackedC4FullPrefill {
            rank: self.rank,
            query,
            nonpaged,
        })
    }
}

impl ProC4FullCache {
    /// Stage the read-only C4 descriptors once for this dispatched rank.
    /// Each layer still owns its pooled outputs, cache writes and selection.
    pub(in crate::real) fn prepare_step(
        &mut self,
        runtime: &ProPackedAttentionRank,
        pages: &PagedKv,
        step: StepId,
        selector: &ProPackedC4FullPrefill,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.owner.check()?;
        if self.owner.device != runtime.owner.device
            || self.rank != runtime.rank
            || selector.rank != runtime.rank
            || pages.config().owner != runtime.rank.rank()
        {
            return Err("Full C4 metadata rank, device or page owner differs".into());
        }
        let count = pages.layout(CachePool::C4).pages;
        let Self {
            step_metadata, selector_metadata, make_plan, plan, locations, swa_slots, extra_slots, ..
        } = self;
        prepare_step_metadata(step_metadata, pages, step, |gather| {
            let mut host_plan = vec![0u8; PLAN_BYTES];
            let mut host_locations = vec![-1i64; ROWS];
            let status = unsafe {
                make_plan(
                    count,
                    gather.extra.as_ptr(),
                    gather.extra.len(),
                    host_plan.as_mut_ptr().cast(),
                    host_plan.len(),
                    host_locations.as_mut_ptr(),
                    host_locations.len(),
                )
            };
            if status != 0 {
                return Err(format!("Pinned C4 full prefill plan failed (CUDA {status})").into());
            }
            plan.write(0, &host_plan)?;
            locations.write(0, ig_kernels::as_bytes(&host_locations))?;
            swa_slots.write(0, ig_kernels::as_bytes(&gather.swa[..]))?;
            extra_slots.write(0, ig_kernels::as_bytes(&gather.extra[..]))?;
            selector.nonpaged.stage_metadata(selector_metadata, count as usize, &gather.index_pages)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn write_role(
        &mut self,
        count: u32,
        head: usize,
        eps: f32,
        joined: &DeviceBuf,
        ape: &DeviceBuf,
        norm: &DeviceBuf,
        rope: &DeviceBuf,
        pages: &mut DeviceBuf,
    ) -> Result<()> {
        let mut pooled = DeviceBuf::from_dev_ptr(self.pooled.ptr_mut(), C4_ROWS * head * 4);
        let mut ring = DeviceBuf::from_dev_ptr(self.ring.ptr_mut(), 8 * 4 * head * 4);
        let args = C4Buffers {
            joined: Buffer::read(joined),
            dummy_ring: Buffer::write(&mut ring),
            pooled: Buffer::write(&mut pooled),
            ape: Buffer::read(ape),
            plan: Buffer::read(&self.plan),
            norm: Buffer::read(norm),
            rotary: Buffer::read(rope),
            locations: Buffer::read(&self.locations),
            pages: Buffer::write(pages),
        };
        let status = unsafe {
            (self.enqueue)(
                count,
                head as u32,
                eps,
                &args,
                self.owner.device,
                PER_THREAD_STREAM,
            )
        };
        drain_prefill_copies();
        if status != 0 {
            return Err(format!("Pinned C4 full cache store failed (CUDA {status})").into());
        }
        Ok(())
    }
}

impl ProPackedAttentionLayer {
    /// Populate all three live arenas before the nonpaged selector runs.
    /// The caller keeps its enclosing attention cursor poisoned until finish.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) fn write_c4_full_prefill(
        &mut self,
        runtime: &ProPackedAttentionRank,
        pages: &PagedKv,
        step: StepId,
        writer: &mut ProC4FullCache,
        main: &mut ProCompressor,
        index: &mut ProCompressor,
        inputs: ProC4FullCacheInputs<'_>,
        keep_index_history: impl FnOnce(&DeviceBuf) -> Result<()>,
    ) -> Result<()> {
        self.owner.check()?;
        writer.owner.check()?;
        if self.poisoned
            || self.compression != Compression::C4
            || self.owner.device != runtime.owner.device
            || self.owner.device != writer.owner.device
            || writer.rank != runtime.rank
            || pages.config().owner != runtime.rank.rank()
            || self.swa.layout != pages.layout(CachePool::Swa)
            || self
                .last_step
                .is_some_and(|last| (step.epoch, step.ordinal) <= (last.epoch, last.ordinal))
        {
            return Err("Full C4 cache writer layer, page owner or step differs".into());
        }
        let gather = step_gather(&writer.step_metadata, pages, step)?;
        self.seed_c4_b32_raw_tail(&gather.swa[..], inputs.main_joined_f32, inputs.index_joined_f32)?;
        let packed_main = self.extra.as_mut().ok_or("Full C4 main arena is absent")?;
        let packed_index = self
            .c4_index
            .as_mut()
            .ok_or("Full C4 index arena is absent")?;
        let count = packed_main.layout.pages;
        if packed_main.layout != pages.layout(CachePool::C4) {
            return Err("Full C4 main arena differs from the dispatched page book".into());
        }
        let index_arena = packed_index.full_prefill_arena(count as usize)?;
        for (buf, expected) in [
            (inputs.qkv_a_bf16, ROWS * QKV_WIDTH * 2),
            (inputs.main_joined_f32, ROWS * 4 * HEAD_DIM * 4),
            (inputs.index_joined_f32, ROWS * 4 * 128 * 4),
        ] {
            device_span(&self.owner, buf, expected)?;
        }
        self.poisoned = true;
        main.write_fresh_c4(
            &self.source,
            self.layer,
            inputs.main_joined_f32,
            |ape, norm, eps| {
                writer.write_role(
                    count,
                    HEAD_DIM,
                    eps,
                    inputs.main_joined_f32,
                    ape,
                    norm,
                    &runtime.compressed_rope,
                    &mut packed_main.bytes,
                )
            },
        )?;
        crate::real::pro_prefill_marks::mark("c4.write_main");
        index.write_fresh_c4(
            &self.source,
            self.layer,
            inputs.index_joined_f32,
            |ape, norm, eps| {
                writer.write_role(
                    count,
                    128,
                    eps,
                    inputs.index_joined_f32,
                    ape,
                    norm,
                    &runtime.compressed_rope,
                    index_arena,
                )?;
                let pooled =
                    DeviceBuf::from_dev_ptr(writer.pooled.ptr().cast_mut(), C4_ROWS * 128 * 4);
                keep_index_history(&pooled)
            },
        )?;
        let kv_offset = (QKV_WIDTH - HEAD_DIM) * 2;
        let swa = SwaWrite {
            projection: Buffer {
                ptr: inputs.qkv_a_bf16.ptr_at(kv_offset).cast_mut(),
                bytes: (inputs.qkv_a_bf16.bytes() - kv_offset) as u64,
            },
            norm_weight: Buffer::read(&self.norm_bf16),
            rotary: Buffer::read(&runtime.compressed_rope),
            positions: Buffer::read(&writer.positions),
            slots: Buffer::read(&writer.swa_slots),
            pages: Buffer::write(&mut self.swa.bytes),
            rows: ROWS as i64,
            projection_row_stride: QKV_WIDTH as i64,
            rotary_rows: CONTEXT as i64,
            page_count: self.swa.layout.pages as i64,
        };
        let native = &runtime.writers.swa;
        let status = unsafe {
            (native.launch)(
                native.handle.as_ptr(),
                &swa,
                self.owner.device,
                PER_THREAD_STREAM,
                self.epsilon,
            )
        };
        drain_prefill_copies();
        writer_status(status, runtime.writers.last_error)?;
        self.poisoned = false;
        Ok(())
    }

    /// Use the resident C4 index and attention arenas after the exact reserved
    /// writes have been made. Returns the full pre-inverse-RoPE attention output.
    ///
    /// # Safety
    /// The caller must have populated both attention arenas and the C4 index
    /// arena for every physical slot in this dispatched span, on this stream.
    /// Complete the owning slot and the enclosing all-rank step separately.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attend_written_c4_full_prefill<'a>(
        &mut self,
        runtime: &ProPackedAttentionRank,
        pages: &PagedKv,
        step: StepId,
        c4: &ProPackedC4FullPrefill,
        workspace: &'a mut ProPackedBf16Prefill,
        inputs: ProPackedC4FullPrefillInputs<'_>,
    ) -> Result<&'a mut DeviceBuf> {
        let (_, span) = dispatched_span(pages, step)?;
        let gather = full_gather(span)?;
        self.attend_c4_full(
            runtime, pages, step, c4, workspace, inputs, &gather.index_pages,
            C4GatherIds::Host(&gather.swa, &gather.extra), None,
        )
    }

    /// The current layer must have populated all three arenas on this stream.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn attend_staged_c4_full_prefill<'a>(
        &mut self,
        runtime: &ProPackedAttentionRank,
        pages: &PagedKv,
        step: StepId,
        c4: &ProPackedC4FullPrefill,
        writer: &ProC4FullCache,
        workspace: &'a mut ProPackedBf16Prefill,
        inputs: ProPackedC4FullPrefillInputs<'_>,
    ) -> Result<&'a mut DeviceBuf> {
        writer.owner.check()?;
        if writer.rank != runtime.rank || writer.owner.device != runtime.owner.device {
            return Err("Full C4 staged gather has a different rank or device".into());
        }
        let gather = step_gather(&writer.step_metadata, pages, step)?;
        let selector_metadata = writer.selector_metadata.as_ref()
            .ok_or("Full C4 staged selector metadata is absent")?;
        self.attend_c4_full(
            runtime, pages, step, c4, workspace, inputs, &gather.index_pages,
            C4GatherIds::Staged(&writer.swa_slots, &writer.extra_slots),
            Some((selector_metadata, &writer.positions)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_c4_full<'a>(
        &mut self,
        runtime: &ProPackedAttentionRank,
        pages: &PagedKv,
        step: StepId,
        c4: &ProPackedC4FullPrefill,
        workspace: &'a mut ProPackedBf16Prefill,
        inputs: ProPackedC4FullPrefillInputs<'_>,
        index_pages: &[u32; C4_PAGES],
        gather: C4GatherIds<'_>,
        staged: Option<(&ProC4Nonpaged8192Metadata, &DeviceBuf)>,
    ) -> Result<&'a mut DeviceBuf> {
        self.owner.check()?;
        runtime.owner.check()?;
        workspace.check(runtime, pages)?;
        if self.poisoned
            || self.compression != Compression::C4
            || self.owner.device != runtime.owner.device
            || c4.rank != runtime.rank
            || pages.config().owner != runtime.rank.rank()
            || workspace.query_cap() != ROWS
            || self.swa.layout != pages.layout(CachePool::Swa)
            || self
                .last_step
                .is_some_and(|last| (step.epoch, step.ordinal) <= (last.epoch, last.ordinal))
        {
            return Err("Full C4 layer, device, page book or step differs".into());
        }
        let extra = self
            .extra
            .as_ref()
            .ok_or("Full C4 attention cache is absent")?;
        if extra.layout != pages.layout(CachePool::C4) {
            return Err("Full C4 attention cache layout differs from the dispatched step".into());
        }
        let index = self
            .c4_index
            .as_ref()
            .ok_or("Full C4 index cache is absent")?;
        device_span(
            &self.owner,
            inputs.query_bf16,
            ROWS * Q_HEADS * HEAD_DIM * 2,
        )?;
        device_span(&self.owner, inputs.attention_sink_f32, Q_HEADS * 4)?;
        self.poisoned = true;
        let query = c4.query.prepare_with_positions(
            inputs.index_query_bf16,
            inputs.index_weights_bf16,
            inputs.index_weight_stride,
            &runtime.compressed_rope,
            CONTEXT,
            staged.map(|(_, positions)| positions),
        )?;
        crate::real::pro_prefill_marks::mark("c4.index_query");
        let selected = if let Some((metadata, _)) = staged {
            index.select_full_prefill_staged(&c4.nonpaged, metadata, &query)?
        } else {
            index.select_full_prefill(&c4.nonpaged, index_pages, &query)?
        };
        crate::real::pro_prefill_marks::mark("c4.index_select");
        let output = workspace.attend_c4_full(
            &self.swa,
            extra,
            gather,
            &c4.nonpaged,
            &selected,
            inputs.query_bf16,
            inputs.attention_sink_f32,
        )?;
        crate::real::pro_prefill_marks::mark("c4.flashmla");
        self.last_step = Some(step);
        self.poisoned = false;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro_paged_kv::Config as KvConfig;
    use crate::pro_schedule::{
        Config, ProScheduler, RankCompletion, SequenceCompletion, DP_OWNERS,
        MAX_PLANNER_SLOTS_PER_OWNER,
    };

    fn state() -> (ProScheduler, PagedKv) {
        let scheduler = ProScheduler::new(
            Config {
                slots_per_owner: MAX_PLANNER_SLOTS_PER_OWNER,
                max_waiting_per_owner: 32,
                max_context: CONTEXT,
                prefill_tokens_per_owner: ROWS,
            },
            5,
        )
        .unwrap();
        let pages = PagedKv::new(KvConfig {
            owner: 0,
            epoch: 5,
            slots: MAX_PLANNER_SLOTS_PER_OWNER,
            max_context: CONTEXT,
            prefill_tokens_per_owner: ROWS,
        })
        .unwrap();
        (scheduler, pages)
    }

    fn gathered_rows(pages: &PagedKv, step: StepId) -> Result<C4FullGather> {
        dispatched_span(pages, step).and_then(|(_, span)| full_gather(span))
    }

    #[test]
    fn c4_8192_full_gather_maps_reused_arena_in_logical_order() {
        let (mut scheduler, mut pages) = state();
        let (_, mut other_pages) = state();
        let mut ready = None;
        let mut uploads = 0;
        scheduler.submit(0, vec![4; ROWS], 1024).unwrap();
        let first = scheduler
            .prepare_rank_local_step([true; DP_OWNERS])
            .unwrap()
            .unwrap();
        pages.prepare(&first).unwrap();
        other_pages.prepare(&first).unwrap();
        assert!(gathered_rows(&pages, first.id).is_err());
        assert!(prepare_step_metadata(&mut ready, &pages, first.id, |_| {
            panic!("A prepared step cannot upload C4 metadata")
        }).is_err());
        pages.mark_dispatched(first.id).unwrap();
        other_pages.mark_dispatched(first.id).unwrap();
        for _ in 0..30 {
            prepare_step_metadata(&mut ready, &pages, first.id, |_| {
                uploads += 1;
                Ok(())
            }).unwrap();
        }
        assert_eq!(uploads, 1);
        assert!(step_gather(&ready, &other_pages, first.id).is_err());
        let gather = step_gather(&ready, &pages, first.id).unwrap();
        let direct = gathered_rows(&pages, first.id).unwrap();
        assert_eq!(gather.index_pages, direct.index_pages);
        assert_eq!(gather.extra, direct.extra);
        assert_eq!(gather.swa, direct.swa);
        assert_eq!(pages.layout(CachePool::C4).pages, 1184);
        assert_eq!(gather.index_pages, std::array::from_fn(|page| page as u32));
        assert!(gather.swa.iter().copied().eq(0..8192));
        let span = &first.ranks[0].sequences[0];
        let completed = std::array::from_fn(|owner| {
            let sequences = if owner == 0 {
                vec![SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                    request: span.request,
                    slot: span.slot,
                    positions: 0..ROWS,
                    sampled_token: Some(8),
                }]
            } else {
                vec![]
            };
            RankCompletion {
                step: first.id,
                owner,
                sequences,
            }
        });
        scheduler.mark_dispatched(first.id).unwrap();
        pages.commit_drained(&completed[0]).unwrap();
        scheduler.complete_step(first.id, &completed).unwrap();

        scheduler.submit(0, vec![5; ROWS], 1024).unwrap();
        let refill = scheduler
            .prepare_rank_local_step([true; DP_OWNERS])
            .unwrap()
            .unwrap();
        pages.prepare(&refill).unwrap();
        pages.mark_dispatched(refill.id).unwrap();
        assert!(step_gather(&ready, &pages, first.id).is_err());
        assert!(step_gather(&ready, &pages, refill.id).is_err());
        assert!(prepare_step_metadata(&mut ready, &pages, refill.id, |_| {
            Err("Synthetic second upload failure".into())
        }).is_err());
        assert!(ready.is_none());
        prepare_step_metadata(&mut ready, &pages, refill.id, |_| {
            uploads += 1;
            Ok(())
        }).unwrap();
        assert_eq!(uploads, 2);
        let gather = step_gather(&ready, &pages, refill.id).unwrap();
        // SWA recycles earlier pages, while the first request's compressed
        // pages remain reserved. Logical chronology drives both flat gathers.
        assert_eq!(gather.swa[0], 30 * 256);
        assert_eq!(gather.swa[30 * 256], 0);
        assert_eq!(gather.swa[31 * 256], 32 * 256);
        assert_eq!(
            gather.index_pages,
            std::array::from_fn(|page| (32 + page) as u32)
        );
        assert!(gather.extra.iter().copied().eq(2048..4096));
        assert!(gather
            .extra
            .chunks_exact(C4_PAGE_TOKENS)
            .zip(gather.index_pages)
            .all(|(chunk, page)| chunk[0] as u32 / C4_PAGE_TOKENS as u32 == page));
        assert!(gathered_rows(&pages, first.id).is_err());
    }

    #[test]
    fn c4_8192_full_gather_rejects_short_and_equal_width_multi_request() {
        for prompts in [vec![8191], vec![4096, 4096]] {
            let (mut scheduler, mut pages) = state();
            for prompt in prompts {
                scheduler.submit(0, vec![4; prompt], 3).unwrap();
            }
            let step = scheduler
                .prepare_rank_local_step([true; DP_OWNERS])
                .unwrap()
                .unwrap();
            pages.prepare(&step).unwrap();
            pages.mark_dispatched(step.id).unwrap();
            assert!(gathered_rows(&pages, step.id).is_err());
            assert!(prepare_step_metadata(&mut None, &pages, step.id, |_| {
                panic!("Only one complete fresh request can upload C4 metadata")
            }).is_err());
        }
    }
}
