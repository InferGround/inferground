//! Device payload glue over the existing broadcast-before-collect actor pool.
use super::card_workers::Fanout;
use super::{CardBufs, MoeShardPlan};
use crate::{Error, Result};
use mimo26f_kernels::{d2d_async, elementwise, finite, set_device, DeviceBuf, Event, Stream};

const CARDS: usize = 8;
const HIDDEN: usize = 6144;
const TOP_K: usize = 8;
type HostCounters=std::sync::Arc<[[std::sync::atomic::AtomicU64;5];CARDS]>;
fn host_elapsed(start:Option<std::time::Instant>)->u64{crate::r4_grouped_moe::expert_graphs::elapsed_ns(start)}

#[derive(Clone, Copy, Debug)]
pub(super) struct CopyRow {
    local: usize,
    destination: usize,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Term {
    local: usize,
    source: usize,
    weight: f64,
}

struct Layout {
    local_counts: [usize; CARDS],
    copies: [Vec<CopyRow>; CARDS],
    terms: [Vec<Term>; CARDS],
}

impl Layout {
    fn build(plan: &MoeShardPlan, local_capacity: usize) -> Result<Self> {
        if plan.cards() != CARDS as u32
            || plan.hidden() as usize != HIDDEN
            || plan.k() as usize != TOP_K
            || plan.n_tok() == 0
            || plan.n_tok() > 512
            || !(1..=64).contains(&local_capacity)
        {
            return Err(error("unsupported device payload geometry"));
        }
        let mut by_owner: [Vec<usize>; CARDS] = std::array::from_fn(|_| Vec::new());
        for (token, &owner) in plan.owners().iter().enumerate() {
            by_owner[owner as usize].push(token);
        }
        let active = by_owner.iter().filter(|rows| !rows.is_empty()).count();
        if !matches!(active, 1 | CARDS) || by_owner.iter().any(|rows| rows.len() > local_capacity) {
            return Err(error(
                "owner set or local rows exceed the device payload contract",
            ));
        }
        let mut layout = Self {
            local_counts: std::array::from_fn(|owner| by_owner[owner].len()),
            copies: std::array::from_fn(|_| Vec::new()),
            terms: std::array::from_fn(|_| Vec::new()),
        };
        for (owner, tokens) in by_owner.iter().enumerate() {
            for (local, &token) in tokens.iter().enumerate() {
                for slot in 0..TOP_K {
                    let destination = usize::try_from(plan.hidden_offset(token as u32, slot as u8))
                        .map_err(|_| error("hidden offset exceeds the host address space"))?;
                    layout.copies[owner].push(CopyRow { local, destination });
                }
            }
            for row in plan.combine_rows(owner as u32) {
                let local = tokens
                    .iter()
                    .position(|&token| token == row.token as usize)
                    .ok_or_else(|| error("combine row names a foreign token"))?;
                let weight = plan.wts[row.token as usize * TOP_K + row.slot as usize];
                if !weight.is_finite() {
                    return Err(error("non-finite route weight"));
                }
                layout.terms[owner].push(Term {
                    local,
                    source: row.dst_row as usize,
                    weight: weight as f64,
                });
            }
            if layout.terms[owner].len() != tokens.len() * TOP_K {
                return Err(error("incomplete ordered combine rows"));
            }
            for (index, row) in plan.combine_rows(owner as u32).iter().enumerate() {
                if layout.terms[owner][index].local != index / TOP_K
                    || row.slot as usize != index % TOP_K
                {
                    return Err(error(
                        "combine rows are outside the original token-slot order",
                    ));
                }
            }
        }
        Ok(layout)
    }
}

pub(super) enum Work {
    StageRecord{input:Option<usize>,hidden:usize,epoch:u64,ordinal:u32,layer:u32},
    FinishRecord{source:usize,weights:usize},
    Idle,
    Stage {
        input: usize,
        input_bytes: usize,
        hidden: usize,
        copies: Vec<CopyRow>,
    },
    Finish {
        source: usize,
        source_bytes: usize,
        rows: usize,
        terms: Vec<Term>,
    },
}


pub(super) type PayloadHandler = Box<dyn FnMut(Work) -> Result<Option<DeviceBuf>>>;
type FrameRegistry = std::sync::Arc<std::sync::Mutex<Vec<Option<mimo26f_kernels::host::ReturnFramePool>>>>;
type ThreadRegistry = std::sync::Arc<std::sync::Mutex<Vec<Option<String>>>>;

#[derive(Clone)]
pub(super) struct PayloadFactory {
    local_capacity: usize,
    host_counters: Option<HostCounters>,
    route_directory: Option<std::path::PathBuf>,
    return_frames: bool,
    setup: Option<FrameRegistry>,
    owners: Option<ThreadRegistry>,
}

impl PayloadFactory {
    pub(super) fn new(local_capacity: usize, unified: bool) -> Result<Self> {
        if !(1..=64).contains(&local_capacity) {
            return Err(error("local capacity must be one through 64"));
        }
        if mimo26f_kernels::is_stub_build() {
            return Err(error("device payload workers require a CUDA build"));
        }
        let host_counters=crate::r4_grouped_moe::expert_graphs::host_profile_requested()?.then(||std::sync::Arc::new(std::array::from_fn(|_|std::array::from_fn(|_|std::sync::atomic::AtomicU64::new(0)))));
        let route_directory=crate::r4_device_ops::route_directory()?;
        let return_frames=crate::r4_grouped_moe::return_frames::requested()?;
        crate::r4_grouped_moe::return_frames::admit(return_frames,true,true,local_capacity,route_directory.is_some())?;
        let setup=return_frames.then(||std::sync::Arc::new(std::sync::Mutex::new(vec![None;CARDS])));
        let owners=unified.then(||std::sync::Arc::new(std::sync::Mutex::new(vec![None;CARDS])));
        Ok(Self {local_capacity,host_counters,route_directory,return_frames,setup,owners})
    }

    pub(super) fn handler(&self, owner: usize) -> Result<PayloadHandler> {
        self.handler_with_stream(owner,None)
    }

    #[allow(dead_code)]
    pub(super) fn handler_on(&self,owner:usize,actual:crate::r4_grouped_moe::OwnerStream)->Result<PayloadHandler> {
        let stream=actual.into_actual(owner)?;
        self.handler_with_stream(owner,Some(stream))
    }

    fn handler_with_stream(&self,owner:usize,actual:Option<std::rc::Rc<Stream>>)->Result<PayloadHandler> {
        if owner>=CARDS {return Err(error("payload factory owner outside eight cards"));}
        if let Some(owners)=&self.owners {
            let mut owners=owners.lock().map_err(|_|error("cold payload owner registry poisoned"))?;
            if owners[owner].is_some(){return Err(error("payload state constructed twice on one owner"));}
            owners[owner]=Some(format!("{:?}",std::thread::current().id()));
        }
        let local_capacity=self.local_capacity;let factory_counters=&self.host_counters;
        let route_directory=&self.route_directory;let return_frames=self.return_frames;let factory_setup=&self.setup;
            set_device(owner as i32)?;
            let stream = match actual {Some(stream)=>stream,None=>std::rc::Rc::new(Stream::new_nonblocking()?)};
            let host_counters=factory_counters.clone();
            let operand=match &route_directory {
                Some(directory)=>{
                    mimo26f_kernels::mimo26f::r4_device_record::cold_load()?;
                    Some(crate::r4_device_ops::WeightOperand::new(directory,owner as u8)?)
                },None=>None,
            };
            let complete = Event::new_disable_timing()?;
            let mut flag = DeviceBuf::alloc(4)?;
            let acc = DeviceBuf::alloc(local_capacity * HIDDEN * 8)?;
            let return_pool=if return_frames {
                let pool=mimo26f_kernels::host::ReturnFramePool::new(owner as u8,&stream)?;
                factory_setup.as_ref().expect("cold return frame registry").lock()
                    .map_err(|_|error("cold return frame registry poisoned"))?[owner]=Some(pool.clone());
                Some(pool)
            }else{None};
            let mut record_scope=None;
            // Keep a new output outside the unwind scope until the final fence.
            let mut pending: Option<DeviceBuf> = None;
            Ok(Box::new(move |work: Work| {
                let fixed_finish=matches!(&work,Work::FinishRecord{..});let profiling=host_counters.is_some()&&fixed_finish;let mut phases=[0u64;4];
                let result =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
                        set_device(owner as i32)?;
                        if pending.is_some() {
                            return Err(error("unreturned output storage"));
                        }
                        match work {
                            Work::Idle => (),
                            Work::StageRecord{input,hidden,epoch,ordinal,layer}=>{
                                let mut target=DeviceBuf::from_dev_ptr(hidden as *mut _,HIDDEN*4+96);
                                if operand.is_none(){return Err(error("fixed record reached an unprepared payload actor"));}
                                if let Some(input)=input {
                                    let source=DeviceBuf::from_dev_ptr(input as *mut _,HIDDEN*4+96);
                                    finite::check_f32(&stream,&source,HIDDEN,&mut flag,&complete).map_err(|e|error(&e.to_string()))?;
                                    unsafe{d2d_async(&stream,target.ptr_mut(),source.ptr(),HIDDEN*4+96)}?;
                                } else {
                                    unsafe{mimo26f_kernels::mimo26f::r4_device_record::inactive(&stream,&mut target,epoch,ordinal,layer)}?;
                                }
                                if return_pool.is_some(){record_scope=Some((epoch,ordinal,layer));}
                            }
                            Work::FinishRecord{source,weights}=>{
                                let operand=operand.as_ref().ok_or_else(||error("fixed reduction reached an unprepared payload actor"))?;
                                let start=profiling.then(std::time::Instant::now);
                                pending=Some(if let Some(pool)=&return_pool {
                                    let (epoch,ordinal,layer)=record_scope.take().ok_or_else(||error("fixed output has no actual staged record scope"))?;
                                    pool.checkout(&stream,epoch,ordinal,layer)?
                                }else{DeviceBuf::alloc(HIDDEN*4)?});phases[0]=host_elapsed(start);
                                let math_start=profiling.then(std::time::Instant::now);
                                let mut target=DeviceBuf::from_dev_ptr(acc.ptr() as *mut _,HIDDEN*8);
                                let weights=DeviceBuf::from_dev_ptr(weights as *mut _,32);
                                elementwise::fill_f32_device(&stream,&mut target,0.0,HIDDEN*2).map_err(|e|error(&e.to_string()))?;
                                for slot in 0..8 {
                                    let value=DeviceBuf::from_dev_ptr((source+slot*HIDDEN*4) as *mut _,HIDDEN*4);
                                    // The original slot order and source-only FTZ are
                                    // retained; no CPU reads or uploads of weights.
                                    unsafe{operand.accumulate(&stream,&mut target,&value,&weights,slot as u32)}?;
                                }
                                let output=pending.as_mut().expect("installed fixed owned output");
                                elementwise::narrow_f64_f32_device(&stream,&target,output,HIDDEN).map_err(|e|error(&e.to_string()))?;
                                phases[1]=host_elapsed(math_start);let finite_start=profiling.then(std::time::Instant::now);
                                finite::check_f32(&stream,output,HIDDEN,&mut flag,&complete).map_err(|e|error(&e.to_string()))?;phases[2]=host_elapsed(finite_start);
                            }
                            Work::Stage {
                                input,
                                input_bytes,
                                hidden,
                                copies,
                            } => {
                                // The synchronous parent retains both owning allocations
                                // until every issued worker reply has been drained.
                                let input = DeviceBuf::from_dev_ptr(input as *mut _, input_bytes);
                                finite::check_f32(
                                    &stream,
                                    &input,
                                    input_bytes / 4,
                                    &mut flag,
                                    &complete,
                                )
                                .map_err(|e| error(&e.to_string()))?;
                                for row in copies {
                                    // SAFETY: stage validates both complete byte extents;
                                    // all copies use disjoint destination cell rows.
                                    unsafe {
                                        d2d_async(
                                            &stream,
                                            (hidden + row.destination) as *mut _,
                                            (input.ptr() as usize + row.local * HIDDEN * 4)
                                                as *const _,
                                            HIDDEN * 4,
                                        )?;
                                    }
                                }
                            }
                            Work::Finish {
                                source,
                                source_bytes,
                                rows,
                                terms,
                            } => {
                                pending = Some(DeviceBuf::alloc(rows * HIDDEN * 4)?);
                                let mut used_acc =
                                    DeviceBuf::from_dev_ptr(acc.ptr() as *mut _, rows * HIDDEN * 8);
                                // Positive zero has all-zero bits in both F32 and F64.
                                // Writing both 32-bit halves changes no arithmetic order.
                                elementwise::fill_f32_device(
                                    &stream,
                                    &mut used_acc,
                                    0.,
                                    rows * HIDDEN * 2,
                                )
                                .map_err(|e| error(&e.to_string()))?;
                                for term in terms {
                                    let mut target = DeviceBuf::from_dev_ptr(
                                        (acc.ptr() as usize + term.local * HIDDEN * 8) as *mut _,
                                        HIDDEN * 8,
                                    );
                                    let value = DeviceBuf::from_dev_ptr(
                                        (source + term.source * HIDDEN * 4) as *mut _,
                                        HIDDEN * 4,
                                    );
                                    debug_assert!((term.source + 1) * HIDDEN * 4 <= source_bytes);
                                    elementwise::accumulate_scaled_device(
                                        &stream,
                                        &mut target,
                                        &value,
                                        term.weight,
                                        HIDDEN,
                                    )
                                    .map_err(|e| error(&e.to_string()))?;
                                }
                                let output = pending.as_mut().expect("installed owned output");
                                elementwise::narrow_f64_f32_device(
                                    &stream,
                                    &used_acc,
                                    output,
                                    rows * HIDDEN,
                                )
                                .map_err(|e| error(&e.to_string()))?;
                                finite::check_f32(
                                    &stream,
                                    output,
                                    rows * HIDDEN,
                                    &mut flag,
                                    &complete,
                                )
                                .map_err(|e| error(&e.to_string()))?;
                            }
                        }
                        Ok(())
                    }))
                    .unwrap_or_else(|_| Err(error("payload actor panicked")));
                let drain_start=profiling.then(std::time::Instant::now);
                let drained = set_device(owner as i32)
                    .and_then(|_| complete.record(&stream))
                    .and_then(|_| complete.sync());
                if let Err(failure) = drained {
                    eprintln!("r4-payload: owner {owner} final fence failed: {failure}; aborting with live storage");
                    std::process::abort();
                }
                // Publication is legal only after the original final event completed.
                // A prior mathematical failure remains the first returned error.
                let published=match pending.as_ref(){Some(output)=>unsafe{output.publish_return_frame_after_drain()}.map_err(|e|error(&e.to_string())),None=>Ok(())};
                let result=result.and(published);
                phases[3]=host_elapsed(drain_start);
                if profiling&&result.is_ok(){if let Some(counters)=&host_counters{
                    counters[owner][0].fetch_add(1,std::sync::atomic::Ordering::Relaxed);
                    for (index,value) in phases.iter().enumerate(){counters[owner][index+1].fetch_add(*value,std::sync::atomic::Ordering::Relaxed);}
                }}
                match result {
                    Ok(()) => Ok(pending.take()),
                    Err(error) => {
                        drop(pending.take());
                        Err(error)
                    }
                }
            })
                as Box<dyn FnMut(Work) -> Result<Option<DeviceBuf>>>)
    }

    pub(super) fn owner_line(&self) -> Result<String> {
        let owners=self.owners.as_ref().ok_or_else(||error("separate payload factory has no unified owners"))?
            .lock().map_err(|_|error("cold payload owner registry poisoned"))?;
        let ids=owners.iter().map(|id|id.as_ref().ok_or_else(||error("missing actual unified card thread"))).collect::<Result<Vec<_>>>()?;
        if ids.iter().copied().collect::<std::collections::BTreeSet<_>>().len()!=CARDS {return Err(error("unified card thread identities are not distinct"));}
        Ok(format!("r4_card_owners=8 r4_card_payload_owners=shared r4_card_owner_threads={} r4_card_owner_gpu_bytes_added=0 r4_card_owner_pinned_bytes_added=0 r4_card_owner_phase_barriers=3",ids.into_iter().cloned().collect::<Vec<_>>().join(",")))
    }
}

const FIXED_FRAME_OUTPUT_ALLOCATIONS:&str="0,0,0,0,0,0,0,0";
fn return_frame_resource_line(line:Option<String>,host_profile:bool)->Option<String>{
    line.map(|line|if host_profile{line}else{format!("{line} r4_payload_output_allocations={FIXED_FRAME_OUTPUT_ALLOCATIONS}")})
}

#[cfg(test)]
mod allocation_resource_tests {
    use super::*;
    #[test]fn fixed_frame_allocation_resource_has_one_publisher_without_enabling_profile(){
        for profiling in [false,true] {
            assert_eq!(return_frame_resource_line(None,profiling),None);
            let original="r4_return_frames=1 r4_return_frame_cold_allocations=1,1,1,1,1,1,1,1";
            let frame=return_frame_resource_line(Some(original.to_owned()),profiling).unwrap();
            let published=if profiling{format!("{frame} r4_payload_output_allocations={FIXED_FRAME_OUTPUT_ALLOCATIONS}")}else{frame.clone()};
            assert!(published.starts_with(original));
            assert_eq!(published.matches("r4_payload_output_allocations=").count(),1);
            assert!(published.ends_with("r4_payload_output_allocations=0,0,0,0,0,0,0,0"));
            if profiling{assert_eq!(frame,original);}else{assert!(!frame.contains("wall_ns"));}
        }
    }
}

enum PayloadPool {
    Separate(Fanout<Work, Result<Option<DeviceBuf>>>),
    Unified(super::card_workers::PayloadProxy),
}
impl PayloadPool {
    fn run(&mut self,jobs:Vec<(usize,Work)>)->Result<Vec<(usize,Result<Option<DeviceBuf>>)>> {
        match self {Self::Separate(pool)=>pool.run(jobs),Self::Unified(proxy)=>proxy.run(jobs)}
    }
}

/// Persistent rank-local staging and exact ordered reduction. No expert bank is copied.
pub struct DevicePayloadWorkers {
    pool: PayloadPool,
    local_capacity: usize,
    poisoned: bool,
    host_counters:Option<HostCounters>,
    return_pools:Vec<mimo26f_kernels::host::ReturnFramePool>,
}

impl DevicePayloadWorkers {
    pub fn new(local_capacity: usize) -> Result<Self> {
        if super::r4_card_owners::requested()?{return Err(error("unified card owners require the explicit combined factory"));}
        let factory=PayloadFactory::new(local_capacity,false)?;let worker_factory=factory.clone();
        let pool=PayloadPool::Separate(Fanout::new(CARDS,move |owner|worker_factory.handler(owner))?);
        Self::from_factory(factory,pool)
    }

    pub(super) fn unified(factory:PayloadFactory,proxy:super::card_workers::PayloadProxy)->Result<Self>{
        Self::from_factory(factory,PayloadPool::Unified(proxy))
    }

    fn from_factory(factory:PayloadFactory,pool:PayloadPool)->Result<Self>{
        let PayloadFactory{local_capacity,host_counters,setup,..}=factory;
        let return_pools=match setup {
            Some(setup)=>{
                let mut slots=setup.lock().map_err(|_|error("cold return frame registry poisoned"))?;
                slots.iter_mut().map(|slot|slot.take().ok_or_else(||error("missing actual return frame owner"))).collect::<Result<Vec<_>>>()?
            },
            None=>Vec::new(),
        };
        Ok(Self {
            pool,return_pools,
            local_capacity,
            poisoned: false,host_counters,
        })
    }

    pub(crate) fn return_frame_line(&self)->Option<String>{return_frame_resource_line(crate::r4_grouped_moe::return_frames::resource_line(&self.return_pools),self.host_counters.is_some())}
    pub(crate) fn host_phase_line(&self)->Option<String>{self.host_counters.as_ref().map(|counters|{
        let csv=|index:usize|counters.iter().map(|row|row[index].load(std::sync::atomic::Ordering::Relaxed).to_string()).collect::<Vec<_>>().join(",");
        format!("r4_payload_fixed_finishes={} r4_payload_output_allocations={} r4_payload_alloc_wall_ns={} r4_payload_math_submit_wall_ns={} r4_payload_finite_wall_ns={} r4_payload_drain_wall_ns={} r4_payload_gpu_api_calls_added=0 r4_payload_includes_gpu_wait=1 r4_payload_counter_bytes={}",
            csv(0),if self.return_pools.is_empty(){csv(0)}else{FIXED_FRAME_OUTPUT_ALLOCATIONS.to_owned()},csv(1),csv(2),csv(3),csv(4),std::mem::size_of::<[[std::sync::atomic::AtomicU64;5];CARDS]>())
    })}
    pub(super) fn poison(&mut self) {
        self.poisoned = true;
    }

    fn run(&mut self, jobs: Vec<(usize, Work)>) -> Result<Vec<(u8, DeviceBuf)>> {
        if self.poisoned {
            return Err(error("failed payload workers cannot be reused"));
        }
        self.poisoned = true;
        let replies = self.pool.run(jobs)?;
        let mut outputs = Vec::new();
        let mut failure = None;
        for (owner, reply) in replies {
            match reply {
                Ok(Some(output)) => outputs.push((owner as u8, output)),
                Ok(None) => (),
                Err(error) => {
                    if failure.is_none() {
                        failure = Some(error);
                    }
                }
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        self.poisoned = false;
        Ok(outputs)
    }

    pub(super) fn stage(
        &mut self,
        plan: &MoeShardPlan,
        slots: &mut [CardBufs],
        inputs: &[(u8, DeviceBuf)],
    ) -> Result<()> {
        let layout = Layout::build(plan, self.local_capacity)?;
        let mut seen = [false; CARDS];
        let mut jobs: Vec<_> = (0..CARDS).map(|owner| (owner, Work::Idle)).collect();
        for (owner, input) in inputs {
            let owner = *owner as usize;
            if owner >= CARDS
                || seen[owner]
                || layout.local_counts[owner] == 0
                || !input.owns_device_storage()
                || input.device() != owner as i32
                || input.bytes() != layout.local_counts[owner] * HIDDEN * 4
            {
                return Err(error("invalid, duplicate, or foreign input storage"));
            }
            seen[owner] = true;
            let copies = layout.copies[owner].clone();
            if copies.iter().any(|row| {
                row.destination
                    .checked_add(HIDDEN * 4)
                    .is_none_or(|end| end > slots[owner].hidden.bytes())
            }) {
                return Err(error("staging destination exceeds its owned slot"));
            }
            jobs[owner].1 = Work::Stage {
                input: input.ptr() as usize,
                input_bytes: input.bytes(),
                hidden: slots[owner].hidden.ptr() as usize,
                copies,
            };
        }
        if seen
            .iter()
            .enumerate()
            .any(|(owner, seen)| *seen != (layout.local_counts[owner] != 0))
        {
            return Err(error(
                "input storage does not cover the exact active owner set",
            ));
        }
        let outputs = self.run(jobs)?;
        if !outputs.is_empty() {
            return Err(error("staging returned unexpected owned outputs"));
        }
        Ok(())
    }

    pub(super) fn finish(
        &mut self,
        plan: &MoeShardPlan,
        slots: &[CardBufs],
    ) -> Result<Vec<(u8, DeviceBuf)>> {
        let layout = Layout::build(plan, self.local_capacity)?;
        let mut jobs = Vec::with_capacity(CARDS);
        for (owner, slot) in slots.iter().enumerate() {
            let rows = layout.local_counts[owner];
            let work = if rows == 0 {
                Work::Idle
            } else {
                let terms = layout.terms[owner].clone();
                if slot.comb.device() != owner as i32
                    || terms.iter().any(|term| {
                        term.source
                            .checked_add(1)
                            .and_then(|n| n.checked_mul(HIDDEN * 4))
                            .is_none_or(|end| end > slot.comb.bytes())
                    })
                {
                    return Err(error("combine source exceeds its owned slot"));
                }
                Work::Finish {
                    source: slot.comb.ptr() as usize,
                    source_bytes: slot.comb.bytes(),
                    rows,
                    terms,
                }
            };
            jobs.push((owner, work));
        }
        self.run(jobs)
    }
}

fn error(message: &str) -> Error {
    Error::new(format!("r4-payload: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_preserves_interleaved_owner_rows_and_ordered_combine_weights() {
        let owners = [7, 0, 7, 0];
        // The initial contract admits one or eight active owners, so test a
        // one-owner multi-row shape and a shuffled eight-owner shape separately.
        assert!(Layout::build(
            &MoeShardPlan::build(
                8,
                0,
                4,
                &(0..32).map(|i| (i % 8) as u32).collect::<Vec<_>>(),
                &[1.; 32],
                &owners
            )
            .unwrap(),
            64
        )
        .is_err());
        for owners in [vec![7; 64], vec![7, 0, 6, 1, 5, 2, 4, 3]] {
            let n = owners.len();
            let picked: Vec<_> = (0..n)
                .flat_map(|token| (0..8).map(move |slot| ((token * 8 + slot) % 256) as u32))
                .collect();
            let weights: Vec<_> = (0..n * 8).map(|cell| (cell as f32 + 1.) / 4096.).collect();
            let plan = MoeShardPlan::build(8, 0, n as u32, &picked, &weights, &owners).unwrap();
            let layout = Layout::build(&plan, 64).unwrap();
            for owner in 0..8 {
                let tokens: Vec<_> = owners
                    .iter()
                    .enumerate()
                    .filter_map(|(t, &o)| (o == owner).then_some(t))
                    .collect();
                assert_eq!(layout.local_counts[owner as usize], tokens.len());
                for (index, term) in layout.terms[owner as usize].iter().enumerate() {
                    assert_eq!(term.local, index / 8);
                    let token = tokens[term.local];
                    assert_eq!(term.weight, weights[token * 8 + index % 8] as f64);
                    assert_eq!(
                        term.source,
                        plan.combine_rows(owner as u32)[index].dst_row as usize
                    );
                }
                for (index, row) in layout.copies[owner as usize].iter().enumerate() {
                    assert_eq!(row.local, index / 8);
                    assert_eq!(
                        row.destination,
                        plan.hidden_offset(tokens[row.local] as u32, (index % 8) as u8) as usize
                    );
                }
            }
        }
    }

    #[test]
    fn local_and_global_capacity_are_refused_before_device_work() {
        let make = |count| {
            MoeShardPlan::build(
                8,
                0,
                count,
                &(0..count as usize * 8)
                    .map(|i| (i % 8) as u32)
                    .collect::<Vec<_>>(),
                &vec![1.; count as usize * 8],
                &vec![0; count as usize],
            )
            .unwrap()
        };
        assert!(Layout::build(&make(65), 64).is_err());
        assert!(Layout::build(&make(1), 0).is_err());
        assert!(Layout::build(&make(1), 65).is_err());
        assert!(Layout::build(&make(513), 64).is_err());
        assert!(DevicePayloadWorkers::new(0).is_err());
        assert!(DevicePayloadWorkers::new(65).is_err());
    }
}

#[cfg(all(test, mimo26f_internal))]
#[path = "r4_payload_device_tests.rs"]
mod device_tests;

impl DevicePayloadWorkers {
    pub(super) fn stage_records(&mut self,slots:&mut [CardBufs],inputs:&[(u8,crate::r4_route_producer::RecordLease)],
        epoch:u64,ordinal:u32,layer:u32)->Result<()> {
        if slots.len()!=8||!matches!(inputs.len(),1|8)||inputs.len()==1&&inputs[0].0!=0 {
            return Err(error("fixed record source set refused"));
        }
        let mut seen=[false;8];let mut sources=[None;8];
        // All physical owners stay borrowed by the synchronous coordinator until
        // every actor reply and every following P2P reader have completed.
        for (owner,lease) in inputs {
            let owner=*owner as usize;
            if owner>=8||seen[owner]{return Err(error("duplicate fixed record owner"));}
            let input=lease.lock().map_err(|_|error("fixed record owner poisoned"))?;
            if !input.owns_device_storage()||input.device()!=owner as i32||input.bytes()!=HIDDEN*4+96 {
                return Err(error("fixed source lacks physical ownership or complete extent"));
            }
            seen[owner]=true;sources[owner]=Some(input.ptr() as usize);
        }
        let mut jobs=Vec::with_capacity(8);
        for (owner,slot) in slots.iter().enumerate() {
            if slot.hidden.device()!=owner as i32||slot.hidden.bytes()<HIDDEN*4+96{return Err(error("fixed stage exceeds physical hidden slot"));}
            jobs.push((owner,Work::StageRecord{input:sources[owner],hidden:slot.hidden.ptr() as usize,epoch,ordinal,layer}));
        }
        if !self.run(jobs)?.is_empty(){return Err(error("fixed source staging returned an output"));}Ok(())
    }
    pub(super) fn finish_records(&mut self,slots:&[CardBufs],owners:&[u8])->Result<Vec<(u8,DeviceBuf)>> {
        let mut jobs=Vec::with_capacity(owners.len());let mut seen=[false;8];
        for &owner in owners {
            let index=owner as usize;
            if index>=8||seen[index]||slots.len()!=8{return Err(error("fixed reduction owner set refused"));}
            seen[index]=true;let slot=&slots[index];
            if slot.comb.device()!=i32::from(owner)||slot.hidden.device()!=i32::from(owner)
                ||slot.comb.bytes()<8*HIDDEN*4||slot.hidden.bytes()<HIDDEN*4+96 {
                return Err(error("fixed reduction exceeds physical slots"));
            }
            jobs.push((index,Work::FinishRecord{source:slot.comb.ptr() as usize,weights:slot.hidden.ptr_at(HIDDEN*4+32) as usize}));
        }
        self.run(jobs)
    }
}

#[path="r4_local_payload.rs"]
pub(crate) mod local;
impl PayloadFactory {
    pub(super) fn local_state_on(&self,owner:usize,actual:crate::r4_grouped_moe::OwnerStream)->Result<local::State>{
        local::State::new(self,owner,actual.into_actual(owner)?)
    }
}
