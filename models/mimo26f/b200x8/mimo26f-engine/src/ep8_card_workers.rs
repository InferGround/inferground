//! Persistent, disjoint card execution with broadcast-before-collect semantics.
use super::weight_cache::CacheStats;
use super::{CardExpertCompute, CardRound, ExpertTensorSource, OwnedExpertCompute};
use crate::{Error, Result};
use super::r4_card_owners::{OwnerPool,OwnerProxy};
use super::r4_payload_workers::{PayloadFactory,PayloadHandler,Work as PayloadWork};
use mimo26f_kernels::{set_device, DeviceBuf, Event};
use std::collections::BTreeSet;
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

type Handler<J, R> = Box<dyn FnMut(J) -> R>;

struct Lane<J, R> {
    request: Option<mpsc::SyncSender<J>>,
    reply: mpsc::Receiver<R>,
    thread: Option<JoinHandle<()>>,
}

pub(super) struct Fanout<J, R> {
    lanes: Vec<Lane<J, R>>,
    poisoned: bool,
}

impl<J: Send + 'static, R: Send + 'static> Fanout<J, R> {
    pub(super) fn new<F>(cards: usize, factory: F) -> Result<Self>
    where
        F: Fn(usize) -> Result<Handler<J, R>> + Send + Sync + 'static,
    {
        let factory = Arc::new(factory);
        let mut pool = Self {
            lanes: Vec::new(),
            poisoned: false,
        };
        let mut ready = Vec::new();
        for card in 0..cards {
            let (tx, rx) = mpsc::sync_channel(1);
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            let (ready_tx, ready_rx) = mpsc::sync_channel(1);
            let factory = Arc::clone(&factory);
            let worker = thread::Builder::new()
                .name(format!("mimo26f-card-{card}"))
                .spawn(move || {
                    let mut handler = match factory(card) {
                        Ok(handler) => handler,
                        Err(error) => {
                            let _ = ready_tx.send(Err(error));
                            return;
                        }
                    };
                    if ready_tx.send(Ok(())).is_err() {
                        return;
                    }
                    while let Ok(job) = rx.recv() {
                        if reply_tx.send(handler(job)).is_err() {
                            break;
                        }
                    }
                })
                .map_err(|e| Error::new(format!("ep8-workers: card {card} spawn failed: {e}")))?;
            pool.lanes.push(Lane {
                request: Some(tx),
                reply: reply_rx,
                thread: Some(worker),
            });
            ready.push(ready_rx);
        }
        let mut first = None;
        for (card, ack) in ready.into_iter().enumerate() {
            let result = ack
                .recv()
                .map_err(|_| Error::new(format!("ep8-workers: card {card} exited before ready")))
                .and_then(|r| r);
            if let Err(error) = result {
                if first.is_none() {
                    first = Some(error);
                }
            }
        }
        if let Some(error) = first {
            return Err(error);
        }
        Ok(pool)
    }

    /// Send every request before collecting replies; always drain issued requests.
    pub(super) fn run(&mut self, jobs: Vec<(usize, J)>) -> Result<Vec<(usize, R)>> {
        if self.poisoned {
            return Err(Error::new("ep8-workers: failed pool cannot be reused"));
        }
        let mut seen = BTreeSet::new();
        for (card, _) in &jobs {
            if *card >= self.lanes.len() || !seen.insert(*card) {
                return Err(Error::new("ep8-workers: invalid or duplicate card request"));
            }
        }
        self.poisoned = true;
        let mut issued = Vec::new();
        let mut first = None;
        for (card, job) in jobs {
            if self.lanes[card]
                .request
                .as_ref()
                .expect("live request queue")
                .send(job)
                .is_ok()
            {
                issued.push(card);
            } else if first.is_none() {
                first = Some(Error::new(format!(
                    "ep8-workers: card {card} request channel closed"
                )));
            }
        }
        let mut replies = Vec::with_capacity(issued.len());
        for card in issued {
            match self.lanes[card].reply.recv() {
                Ok(reply) => replies.push((card, reply)),
                Err(_) if first.is_none() => {
                    first = Some(Error::new(format!(
                        "ep8-workers: card {card} reply channel closed"
                    )))
                }
                Err(_) => (),
            }
        }
        if let Some(error) = first {
            return Err(error);
        }
        self.poisoned = false;
        Ok(replies)
    }
}

impl<J, R> Drop for Fanout<J, R> {
    fn drop(&mut self) {
        for lane in &mut self.lanes {
            lane.request.take();
        }
        for lane in &mut self.lanes {
            if let Some(worker) = lane.thread.take() {
                let _ = worker.join();
            }
        }
    }
}

struct SharedSource(Arc<dyn ExpertTensorSource + Send + Sync>);
impl ExpertTensorSource for SharedSource {
    fn tensor(&self, layer: u32, expert: u32, name: &str) -> Result<Vec<u8>> {
        self.0.tensor(layer, expert, name)
    }
}

struct Work {
    fixed_ticket:Option<(u64,u32,usize)>,
    r4_round: Option<(u32,u32)>,
    card: u8,
    layer: u32,
    cells: Vec<super::Cell>,
    hidden: u32,
    recv: usize,
    recv_bytes: usize,
    output: usize,
    output_bytes: usize,
}

enum Job {
    Local(local::LocalJob),
    Payload(PayloadWork),
    PrepareGraphs,
    CaptureSegments{global:crate::r4_device_scope::Shared,rows:usize,recv:usize,recv_bytes:usize,output:usize,output_bytes:usize},
    ReleaseSegments,FinishSegment,PhysicalMemory,
    Run(Work),
}
pub(crate) struct SegmentSnapshot {
    pub children:Vec<(mimo26f_kernels::r4_segment_graph::Child,[usize;4])>,
    pub scope_cold_bytes:u64,pub capture_memory:[u64;3],pub actor_thread:String,
}

#[allow(clippy::large_enum_variant)]
enum Reply {
    Local(Result<local::LocalReply>),
    Expert(ExpertReply),
    Payload(Result<Option<DeviceBuf>>),
}
fn expert_replies(rows:Vec<(usize,Reply)>)->Result<Vec<(usize,ExpertReply)>> {
    rows.into_iter().map(|(owner,reply)|match reply {
        Reply::Expert(reply)=>Ok((owner,reply)),
        Reply::Payload(_)=>Err(Error::new("expert transaction received a payload reply")),
        Reply::Local(Err(e))=>Err(e),Reply::Local(Ok(_))=>Err(Error::new("expert transaction received a local control reply")),
    }).collect()
}
struct ExpertReply {
    result: Result<()>,
    segment:Option<SegmentSnapshot>,physical_memory:Option<(u64,u64)>,
    started: Instant,
    finished: Instant,
    active: bool,
    calls: u64,
    quantisers: u64,
    cache: CacheStats,
    resident: (bool, u64, u64),
    legacy: (bool,u64),
    grouped: Option<crate::r4_grouped_moe::Stats>,
}


pub(super) struct PayloadProxy {proxy:OwnerProxy<Job,Reply>}
impl PayloadProxy {
    pub(super) fn run(&mut self,jobs:Vec<(usize,PayloadWork)>)->Result<Vec<(usize,Result<Option<DeviceBuf>>)>> {
        self.proxy.run(jobs.into_iter().map(|(owner,work)|(owner,Job::Payload(work))).collect())?
            .into_iter().map(|(owner,reply)|match reply {
                Reply::Payload(value)=>Ok((owner,value)),
                Reply::Expert(_)=>Err(Error::new("unified payload received an expert reply")),
                Reply::Local(Err(e))=>Err(e),Reply::Local(Ok(_))=>Err(Error::new("unified payload received a local control reply")),
            }).collect()
    }
}

/// Independent persistent execution units over the existing per-card compute.
pub struct OwnedExpertWorkers {
    pool: OwnerPool<Job, Reply>,
    local:Option<local::Coordinator>,
    owner_witness:Option<String>,
    last: Vec<Option<ExpertReply>>,
    cards: u32,
    budget: usize,
    budget_partition: crate::r4_router_budget::Partition,
    arm: super::ExpertGemmArm,
    poisoned: bool,
    rounds: u64,
    overlap_rounds: u64,
    r4_enabled: bool,
    r4_reserve: usize,
    r4_round: Option<(u32,u32)>,
    r4_capacity: Option<u32>,
}

impl OwnedExpertWorkers {
    pub fn new(
        cards: u32,
        hidden: u32,
        inter: u32,
        source: Box<dyn ExpertTensorSource + Send + Sync>,
    ) -> Result<Self> {
        Self::new_impl(cards,hidden,inter,source,None,None)
    }

    /// Explicit capacity API; production DP8 admission is intentionally separate.
    #[allow(dead_code)]
    pub fn new_bounded(cards:u32,hidden:u32,inter:u32,source:Box<dyn ExpertTensorSource+Send+Sync>,capacity:u32)->Result<Self> {
        crate::r4_grouped_moe::geometry(cards,hidden,inter)?;
        crate::r4_grouped_moe::bounded_reservation(capacity)?;
        Self::new_impl(cards,hidden,inter,source,Some(capacity),None)
    }

    pub(crate) fn new_unified(cards:u32,hidden:u32,inter:u32,source:Box<dyn ExpertTensorSource+Send+Sync>,capacity:Option<u32>,local_capacity:usize)->Result<(Self,super::DevicePayloadWorkers)>{
        let factory=PayloadFactory::new(local_capacity,true)?;
        let mut compute=Self::new_impl(cards,hidden,inter,source,capacity,Some(factory.clone()))?;
        compute.owner_witness=Some(factory.owner_line()?);
        let proxy=PayloadProxy{proxy:compute.pool.proxy()?};
        let payload=super::DevicePayloadWorkers::unified(factory,proxy)?;
        Ok((compute,payload))
    }

    fn new_impl(cards:u32,hidden:u32,inter:u32,source:Box<dyn ExpertTensorSource+Send+Sync>,r4_capacity:Option<u32>,payload_factory:Option<PayloadFactory>)->Result<Self> {
        if super::r4_card_owners::requested()? != payload_factory.is_some(){return Err(Error::new("unified card owners require the explicit combined payload factory"));}
        let shared_failure=payload_factory.as_ref().map(|_|Arc::new(std::sync::atomic::AtomicBool::new(false)));
        let factory_failure=shared_failure.clone();

        let source: Arc<dyn ExpertTensorSource + Send + Sync> = Arc::from(source);
        let total_budget = super::weight_cache::cache_budget(
            std::env::var("IG_MIMO26F_EP8_WEIGHT_CACHE_MIB").ok().as_deref(),
        )?;
        let r4_config=crate::r4_grouped_moe::Config::from_env()?;
        let route_directory=crate::r4_device_ops::route_directory()?;
        let r4_enabled=r4_config.is_some();
        let graphs=crate::r4_grouped_moe::expert_graphs::requested()?;
        let local=crate::r4_local_mode::requested()?;
        if local&&(cards!=8||!graphs||payload_factory.is_none()){return Err(Error::new("local MoE root requires eight unified owners and actual expert graph sources"));}
        let segment=crate::r4_device_scope::requested()?;
        if graphs&&segment{return Err(Error::new("MoE segment and standalone expert graph modes are mutually exclusive"));}
        if (graphs||segment) && (route_directory.is_none()||r4_config.is_none()) {
            return Err(Error::new("expert graphs require the actual prepared device route"));
        }
        if r4_enabled {crate::r4_grouped_moe::geometry(cards,hidden,inter)?;}
        if r4_capacity.is_some() && !r4_enabled {return Err(Error::new("explicit wide capacity requires the prepared grouped backend"));}
        let r4_reserve=if r4_enabled {match r4_capacity {
            Some(capacity)=>crate::r4_grouped_moe::bounded_reservation(capacity)?,
            None=>crate::r4_grouped_moe::reservation(crate::r4_prefill_state::mode_rows()?)?,
        }} else {0};
        let r4_reserve=crate::r4_grouped_moe::expert_graphs::combined_reservation(r4_reserve,graphs||segment)?;
        let return_frames=crate::r4_grouped_moe::return_frames::requested()?;
        if return_frames && (route_directory.is_none() || !r4_enabled) {
            return Err(Error::new("fixed output frames require the actual qualified device route"));
        }
        let r4_reserve=crate::r4_grouped_moe::return_frames::reservation(r4_reserve,return_frames)?;
        let original_weights=crate::r4_grouped_moe::weight_budget_with_reservation(total_budget,r4_reserve)?;
        let router=crate::r4_router::Config::from_env()?.is_some();
        let budget_partition=crate::r4_router_budget::Partition::new(total_budget,r4_reserve,original_weights,router).map_err(Error::new)?;
        let budget=budget_partition.weights();
        let arm = super::expert_gemm_arm(crate::w8a8::switches()?)?;
        let (arena_mode,legacy_mode) = crate::r3_resident::flags(
            std::env::var("IG_MIMO26F_R3_EXPERT_RESIDENT").ok().as_deref(),
            std::env::var("IG_MIMO26F_R3_LEGACY_PRELOAD").ok().as_deref())?;
        if return_frames && (!arena_mode || legacy_mode) {
            return Err(Error::new("fixed output frames require the qualified resident arena factory"));
        }
        let resident = if arena_mode || legacy_mode {
            Some(source.resident_spec()?.ok_or_else(|| Error::new("resident expert source has no immutable sparse trunk inventory"))?)
        } else { None };

        let mut pool = Fanout::new(cards as usize, move |card| {
            let mut compute = OwnedExpertCompute::new_with_partition(
                cards,
                hidden,
                inter,
                Box::new(SharedSource(Arc::clone(&source))),
                budget_partition,
            )?;
            set_device(card as i32)?;
            if let Some(spec) = &resident {
                if arena_mode { compute.preload_card(card as u8,spec)?; }
                else { compute.preload_legacy_card(card as u8,spec)?; }
            }
            // Construct and destroy these non-Send handles on this worker only.
            let mut grouped=match &r4_config {
                Some(config)=>Some(crate::r4_grouped_moe::Backend::new(card as u8,config)?),None=>None,
            };
            if let Some(directory)=&route_directory {
                let backend=grouped.as_mut().ok_or_else(||Error::new("device route requires grouped expert actors"))?;
                backend.enable_device_route(directory,compute.resident_bank(card as u8)?)?;
            }
            let failure_fence = Event::new_disable_timing()?;
            if local {
                return local::handler(compute,grouped.take().ok_or_else(||Error::new("local MoE root lost its actual Backend"))?,
                    payload_factory.as_ref().ok_or_else(||Error::new("local MoE root lost its actual payload factory"))?,
                    route_directory.as_deref().ok_or_else(||Error::new("local MoE root lost its actual route directory"))?,
                    card,r4_capacity,failure_fence,factory_failure.as_ref().expect("explicit unified failure owner").clone());
            }
            let mut payload:Option<PayloadHandler>=payload_factory.as_ref().map(|factory|factory.handler(card)).transpose()?;
            let shared_failure=factory_failure.clone();
            Ok(Box::new(move |job: Job| {
                let started = Instant::now();
                let job=match job {
                    Job::Payload(work)=>{
                        let result=payload.as_mut().ok_or_else(||Error::new("payload job reached a separate expert owner")).and_then(|handler|handler(work));
                        if result.is_err(){if let Some(failed)=&shared_failure{failed.store(true,std::sync::atomic::Ordering::Release);}}
                        return Reply::Payload(result);
                    },other=>other,
                };
                let active=match &job {Job::Run(work)=>work.fixed_ticket.is_some()||!work.cells.is_empty(),_=>false};
                let mut segment_snapshot=None;let mut physical_memory=None;
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let work=match &job {
                        Job::PrepareGraphs=>{
                            set_device(card as i32)?;
                            return grouped.as_mut().ok_or_else(||Error::new("graph preparation lost its grouped owner"))?.prepare_device_graphs();
                        },
                        Job::CaptureSegments{global,rows,recv,recv_bytes,output,output_bytes}=>{
                            set_device(card as i32)?;
                            let input=DeviceBuf::from_dev_ptr(*recv as *mut _,*recv_bytes);
                            let mut output=DeviceBuf::from_dev_ptr(*output as *mut _,*output_bytes);
                            let backend=grouped.as_mut().ok_or_else(||Error::new("segment capture lost its actual Backend"))?;
                            let children=backend.capture_moe_segments(&input,&mut output,global,*rows)?;
                            let (scope_cold_bytes,capture_memory)=backend.moe_segment_memory()?;
                            segment_snapshot=Some(SegmentSnapshot{children,scope_cold_bytes,capture_memory,actor_thread:format!("{:?}",std::thread::current().id())});
                            return Ok(());
                        },
                        Job::ReleaseSegments=>{
                            set_device(card as i32)?;
                            return grouped.as_mut().ok_or_else(||Error::new("segment retirement lost its actual Backend"))?.release_moe_segment_sources();
                        },
                        Job::FinishSegment=>{
                            set_device(card as i32)?;
                            return grouped.as_mut().ok_or_else(||Error::new("segment status collection lost its actual Backend"))?.finish_moe_segment();
                        },
                        Job::PhysicalMemory=>{
                            set_device(card as i32)?;physical_memory=Some(mimo26f_kernels::host::device_memory_info()?);return Ok(());
                        },
                        Job::Local(_)=>return Err(Error::new("local control job reached a legacy owner")),
                        Job::Payload(_)=>unreachable!("payload was dispatched before expert matching"),
                        Job::Run(work)=>work,
                    };
                    if work.card as usize != card {
                        return Err(Error::new(
                            "ep8-workers: request reached the wrong card worker",
                        ));
                    }
                    set_device(card as i32)?;
                    // The coordinator holds both slot borrows until ALL replies have
                    // arrived. These views never escape this handler or own storage.
                    let recv = DeviceBuf::from_dev_ptr(
                        work.recv as *mut std::ffi::c_void,
                        work.recv_bytes,
                    );
                    let mut output = DeviceBuf::from_dev_ptr(
                        work.output as *mut std::ffi::c_void,
                        work.output_bytes,
                    );
                    if let Some((epoch,ordinal,rows))=work.fixed_ticket {
                        grouped.as_mut().ok_or_else(||Error::new("fixed record reached an unprepared expert actor"))?
                            .run_device_record(&recv,&mut output,epoch,ordinal,work.layer,rows)
                    } else if let Some(backend)=grouped.as_mut() {
                        let (layer,tokens)=work.r4_round.ok_or_else(||Error::new("r4-grouped: real plan round context missing"))?;
                        if layer!=work.layer {return Err(Error::new("r4-grouped: checkpoint layer context mismatch"));}
                        match r4_capacity {
                            Some(capacity)=>compute.compute_grouped_tiled(backend,work.card,work.layer,tokens,&work.cells,&recv,&mut output,work.hidden,capacity),
                            None=>compute.compute_grouped(backend,work.card,work.layer,tokens,&work.cells,&recv,&mut output,work.hidden),
                        }
                    } else {
                        compute.compute(work.card,work.layer,&work.cells,&recv,&mut output,work.hidden)
                    }
                }))
                .unwrap_or_else(|_| {
                    Err(Error::new(format!(
                        "ep8-workers: card {card} compute panicked"
                    )))
                });
                if result.is_err() {
                    // A failed or panicking kernel path may have queued work. Never
                    // return borrowed slot pointers until that stream is quiescent.
                    let drained = set_device(card as i32)
                        .and_then(|_| failure_fence.record(&compute.streams[card]))
                        .and_then(|_| failure_fence.sync());
                    if let Err(error) = drained {
                        eprintln!("ep8-workers: card {card} failure fence failed: {error}; aborting to protect borrowed GPU storage");
                        std::process::abort();
                    }
                }
                if result.is_err(){if let Some(failed)=&shared_failure{failed.store(true,std::sync::atomic::Ordering::Release);}}
                Reply::Expert(ExpertReply {
                    result,
                    segment:segment_snapshot,physical_memory,
                    started,
                    finished: Instant::now(),
                    active,
                    calls: compute.gemm_calls,
                    quantisers: compute.quantiser_runs,
                    cache: compute.cache.snapshot(),
                    resident: compute.resident_metrics(),
                    legacy: compute.legacy_preload_metrics(),
                    grouped: grouped.as_ref().map(|backend|backend.stats()),
                })
            }) as Handler<Job, Reply>)
        })?;
        let local=if local{Some(local::prepare(&mut pool)?)}else{None};
        if graphs && local.is_none() {
            // All eight actual owner constructions finish before this cold preparation broadcast.
            let replies=pool.run((0..cards as usize).map(|card|(card,Job::PrepareGraphs)).collect()).and_then(expert_replies)?;
            for (_,reply) in replies {reply.result?;}
        }
        let pool=OwnerPool::new(pool,shared_failure);
        Ok(Self {
            pool,local,owner_witness:None,
            last: (0..cards).map(|_| None).collect(),
            cards,
            budget,
            budget_partition,
            arm,
            poisoned: false,
            rounds: 0,
            overlap_rounds: 0,
            r4_enabled,
            r4_reserve,
            r4_round: None,
            r4_capacity,
        })
    }

    pub(crate) fn prepare_r4_round(&mut self,plan:&super::MoeShardPlan)->Result<()> {
        if !self.r4_enabled {return Ok(());}
        if self.poisoned || self.r4_round.is_some() {return Err(Error::new("r4-grouped: failed or unconsumed round context"));}
        match self.r4_capacity {
            Some(capacity)=>crate::r4_grouped_moe::round_bounded(plan.tensor_layer(),plan.n_tok(),capacity)?,
            None=>crate::r4_grouped_moe::round(plan.tensor_layer(),plan.n_tok())?,
        }
        self.r4_round=Some((plan.tensor_layer(),plan.n_tok()));Ok(())
    }

    pub fn witness_line(&self) -> String {
        let mut cache = CacheStats::empty(self.cards, self.budget);
        let (mut calls, mut quantisers) = (0, 0);
        let (mut resident_cards, mut arena_allocations, mut arena_bytes) = (0u64, 0u64, 0u64);
        let (mut legacy_cards,mut legacy_allocations) = (0u64,0u64);
        let mut grouped=crate::r4_grouped_moe::Stats::default();let mut ready=0u64;
        let mut device_bytes=vec![0usize;self.cards as usize];let mut pinned_bytes=device_bytes.clone();
        let mut graph_captures=vec![0usize;self.cards as usize];let mut graph_replays=graph_captures.clone();
        let mut graph_nodes=graph_captures.clone();let mut graph_kernels=graph_captures.clone();let mut graph_memsets=graph_captures.clone();
        let mut graph_checks=graph_captures.clone();let mut graph_device=graph_captures.clone();let mut graph_host=graph_captures.clone();
        let mut submit_ns=vec![0u64;self.cards as usize];let mut finish_ns=submit_ns.clone();
        for (card, reply) in self.last.iter().enumerate() {
            if let Some(reply) = reply {
                calls += reply.calls;
                quantisers += reply.quantisers;
                if let Some(stats)=reply.grouped {
                    ready+=1;device_bytes[card]=stats.device_bytes;pinned_bytes[card]=stats.pinned_bytes;
                    graph_captures[card]=stats.graph_captures as usize;graph_replays[card]=stats.graph_replays as usize;
                    graph_checks[card]=stats.graph_key_checks as usize;graph_device[card]=stats.graph_device_bytes;graph_host[card]=stats.graph_host_bytes;graph_nodes[card]=stats.graph_topology[0];graph_kernels[card]=stats.graph_topology[1];graph_memsets[card]=stats.graph_topology[2];
                    submit_ns[card]=stats.host_submit_ns;finish_ns[card]=stats.host_finish_ns;
                    grouped.rounds+=stats.rounds;grouped.grouped_launches+=stats.grouped_launches;
                    grouped.logical_projections+=stats.logical_projections;grouped.quantisers+=stats.quantisers;
                }
                legacy_cards += u64::from(reply.legacy.0);
                legacy_allocations += reply.legacy.1;
                resident_cards += u64::from(reply.resident.0);
                arena_allocations += reply.resident.1;
                arena_bytes += reply.resident.2;
                cache.hits += reply.cache.hits;
                cache.misses += reply.cache.misses;
                cache.uploads += reply.cache.uploads;
                cache.evictions += reply.cache.evictions;
                cache.resident[card] = reply.cache.resident[card];
                cache.peak[card] = reply.cache.peak[card];
            }
        }
        let (arm, kernel) = if self.r4_enabled {("cutlass_sg_fp8","sglang_sm100_blockwise")}else{match self.arm {
            super::ExpertGemmArm::Mma => ("s4", "mimo26f_w8a8_gemm_kernel"),
            super::ExpertGemmArm::F32 => ("f32", "grouped_gemm_plain"),
        }};
        let base=format!("mimo26f-p5b-expert-arm detail=arm={arm} kernel={kernel} calls={calls} quantiser_runs={quantisers} {} card_workers={} worker_rounds={} host_overlapped_rounds={} r3_resident_cards={resident_cards} r3_arena_allocations={arena_allocations} r3_arena_bytes={arena_bytes} r3_legacy_preloaded_cards={legacy_cards} r3_legacy_tensor_allocations={legacy_allocations}",
            cache.fields(), self.cards, self.rounds, self.overlap_rounds);
        let base=match &self.owner_witness{Some(line)=>{
            let line=if self.local.as_ref().is_some_and(|v|v.last_was_local){line.replace("r4_card_owner_phase_barriers=3","r4_card_owner_phase_barriers=1")}else{line.clone()};
            format!("{base} {line}")
        },None=>base};
        let base=if let Some(local)=&self.local{format!("{base} {}",local.line())}else{base};
        let base=if self.budget_partition.router_reserved()!=0 {
            format!("{base} r4_router_reserve_bytes={} r4_router_expert_weight_budget_bytes={} r4_router_original_total_bytes={}",
                self.budget_partition.router_reserved(),self.budget_partition.weights(),self.budget_partition.total())
        }else{base};
        if !self.r4_enabled {return base;}
        let csv=|v:&[usize]|v.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
        let result=format!("{base} r4_ready_cards={ready} r4_grouped_launches={} r4_logical_projections={} r4_quantiser_launches={} r4_active_card_rounds={} r4_device_bytes={} r4_pinned_bytes={} r4_reserve_bytes={} r4_combined_budget_bytes={}",
            grouped.grouped_launches,grouped.logical_projections,grouped.quantisers,grouped.rounds,csv(&device_bytes),csv(&pinned_bytes),self.r4_reserve,self.budget+self.r4_reserve+self.budget_partition.router_reserved());
        let result=if submit_ns.iter().any(|&n|n!=0)||finish_ns.iter().any(|&n|n!=0) {
            let csv64=|values:&[u64]|values.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
            format!("{result} r4_expert_submit_wall_ns={} r4_expert_finish_wall_ns={} r4_host_profile_gpu_api_calls_added=0 r4_host_profile_includes_gpu_wait=1",csv64(&submit_ns),csv64(&finish_ns))
        }else{result};
        if graph_captures.iter().all(|&count|count==0) {return result;}
        format!("{result} r4_graph_captures={} r4_graph_replays={} r4_graph_key_checks={} r4_graph_device_bytes={} r4_graph_explicit_host_bytes={} r4_graph_explicit_pinned_bytes=0 r4_graph_deducted_reserve_bytes={} r4_graph_mode=static_75_layers r4_graph_nodes={} r4_graph_kernel_nodes={} r4_graph_memset_nodes={} r4_graph_topology=actual_native_single_chain",
            csv(&graph_captures),csv(&graph_replays),csv(&graph_checks),csv(&graph_device),csv(&graph_host),crate::r4_grouped_moe::expert_graphs::GRAPH_RESERVE,csv(&graph_nodes),csv(&graph_kernels),csv(&graph_memsets))
    }
}

impl CardExpertCompute for OwnedExpertWorkers {
    fn compute(
        &mut self,
        card: u8,
        layer: u32,
        cells: &[super::Cell],
        recv: &DeviceBuf,
        output: &mut DeviceBuf,
        hidden: u32,
    ) -> Result<()> {
        self.compute_all(
            layer,
            &mut [CardRound {
                card,
                cells,
                recv,
                output,
            }],
            hidden,
        )
    }

    fn compute_all(&mut self, layer: u32, rounds: &mut [CardRound<'_>], hidden: u32) -> Result<()> {
        if self.poisoned {
            return Err(Error::new(
                "ep8-workers: failed expert executor cannot be reused",
            ));
        }
        self.poisoned = true;
        for round in rounds.iter() {
            if round.card as u32 >= self.cards
                || round.recv.device() != round.card as i32
                || round.output.device() != round.card as i32
            {
                return Err(Error::new(
                    "ep8-workers: card request has foreign device storage",
                ));
            }
        }
        if let Some(local)=self.local.as_mut(){local.last_was_local=false;}
        let r4_round=if self.r4_enabled {
            let context=self.r4_round.take().ok_or_else(||Error::new("r4-grouped: no real global token count for this round"))?;
            if context.0!=layer {return Err(Error::new("r4-grouped: plan layer changed before broadcast"));}
            Some(context)
        }else{None};
        let jobs = rounds
            .iter()
            .map(|r| {
                (
                    r.card as usize,
                    Job::Run(Work {
                        fixed_ticket:None,
                        r4_round,
                        card: r.card,
                        layer,
                        cells: r.cells.to_vec(),
                        hidden,
                        recv: r.recv.ptr() as usize,
                        recv_bytes: r.recv.bytes(),
                        output: r.output.ptr() as usize,
                        output_bytes: r.output.bytes(),
                    }),
                )
            })
            .collect();
        let replies = self.pool.run(jobs).and_then(expert_replies)?;
        let mut overlap = false;
        for (ca, a) in &replies {
            for (cb, b) in &replies {
                if a.active
                    && b.active
                    && ca != cb
                    && a.started < b.finished
                    && b.started < a.finished
                {
                    overlap = true;
                }
            }
        }
        let mut first = None;
        for (card, mut reply) in replies {
            let result = std::mem::replace(&mut reply.result, Ok(()));
            if let Err(error) = result {
                if first.is_none() {
                    first = Some(error);
                }
            }
            self.last[card] = Some(reply);
        }
        if let Some(error) = first {
            return Err(error);
        }
        self.rounds += 1;
        self.overlap_rounds += u64::from(overlap);
        self.poisoned = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Condvar, Mutex,
    };
    use std::time::Duration;

    #[test]
    fn lane_local_non_send_state_stays_inside_its_factory_thread() {
        let mut pool=Fanout::new(2,|card| {
            let state=std::rc::Rc::new(std::cell::Cell::new(card));
            Ok(Box::new(move |value:usize| {state.set(state.get()+value);state.get()}) as Handler<usize,usize>)
        }).unwrap();
        assert_eq!(pool.run(vec![(0,2),(1,3)]).unwrap(),vec![(0,2),(1,4)]);
        assert_eq!(pool.run(vec![(0,5),(1,7)]).unwrap(),vec![(0,7),(1,11)]);
    }

    #[test]
    fn all_workers_start_before_any_reply_is_collected() {
        let barrier = Arc::new((Mutex::new(0usize), Condvar::new()));
        let mut pool = Fanout::new(8, move |card| {
            let barrier = Arc::clone(&barrier);
            Ok(Box::new(move |_: ()| {
                let (lock, ready) = &*barrier;
                let mut count = lock.lock().unwrap();
                *count += 1;
                ready.notify_all();
                let (count, _) = ready
                    .wait_timeout_while(count, Duration::from_secs(3), |n| *n < 8)
                    .unwrap();
                assert_eq!(*count, 8, "requests were serialized before collection");
                card
            }) as Handler<(), usize>)
        })
        .unwrap();
        let replies = pool.run((0..8).map(|card| (card, ())).collect()).unwrap();
        assert_eq!(replies, (0..8).map(|card| (card, card)).collect::<Vec<_>>());
        assert!(pool.run(vec![(0, ()), (0, ())]).is_err());
        assert!(pool.run(vec![(8, ())]).is_err());
    }

    #[test]
    fn panic_drains_other_replies_and_poison_refuses_reuse() {
        let done = Arc::new(AtomicUsize::new(0));
        let witness = Arc::clone(&done);
        let mut pool = Fanout::new(3, move |card| {
            let done = Arc::clone(&done);
            Ok(Box::new(move |_: ()| {
                if card == 0 {
                    panic!("constructive worker failure");
                }
                done.fetch_add(1, Ordering::SeqCst);
                card
            }) as Handler<(), usize>)
        })
        .unwrap();
        assert!(pool.run((0..3).map(|card| (card, ())).collect()).is_err());
        assert_eq!(witness.load(Ordering::SeqCst), 2);
        assert!(pool
            .run(vec![])
            .unwrap_err()
            .to_string()
            .contains("cannot be reused"));
    }

    #[test]
    fn startup_failure_joins_every_successful_worker() {
        struct OnDrop(Arc<AtomicUsize>);
        impl Drop for OnDrop {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let witness = Arc::clone(&dropped);
        let result: Result<Fanout<(), usize>> = Fanout::new(3, move |card| {
            if card == 1 {
                return Err(Error::new("constructive startup failure"));
            }
            let owned = OnDrop(Arc::clone(&dropped));
            Ok(Box::new(move |_| {
                let _ = &owned;
                card
            }))
        });
        assert!(result.is_err());
        assert_eq!(witness.load(Ordering::SeqCst), 2);
    }
}

impl OwnedExpertWorkers {
    pub(super) fn compute_fixed_records(&mut self,epoch:u64,ordinal:u32,layer:u32,rows:usize,slots:&mut [super::CardBufs])->Result<()> {
        if self.poisoned||self.r4_round.is_some()||self.cards!=8||slots.len()!=8||!matches!(rows,8|64) {
            return Err(Error::new("fixed record expert fanout refused"));
        }
        self.poisoned=true;
        let mut jobs=Vec::with_capacity(8);
        for (card,slot) in slots.iter().enumerate() {
            if slot.recv.device()!=card as i32||slot.oh.device()!=card as i32 {
                return Err(Error::new("fixed expert fanout has foreign slot owners"));
            }
            jobs.push((card,Job::Run(Work{fixed_ticket:Some((epoch,ordinal,rows)),r4_round:None,card:card as u8,layer,
                cells:Vec::new(),hidden:6144,recv:slot.recv.ptr() as usize,recv_bytes:slot.recv.bytes(),
                output:slot.oh.ptr() as usize,output_bytes:slot.oh.bytes()})));
        }
        let replies=self.pool.run(jobs).and_then(expert_replies)?;
        let mut overlap = false;
        for (ca, a) in &replies {
            for (cb, b) in &replies {
                if a.active
                    && b.active
                    && ca != cb
                    && a.started < b.finished
                    && b.started < a.finished
                {
                    overlap = true;
                }
            }
        }
        let mut first = None;
        for (card, mut reply) in replies {
            let result = std::mem::replace(&mut reply.result, Ok(()));
            if let Err(error) = result {
                if first.is_none() {
                    first = Some(error);
                }
            }
            self.last[card] = Some(reply);
        }
        if let Some(error) = first {
            return Err(error);
        }
        self.rounds += 1;
        self.overlap_rounds += u64::from(overlap);
        self.poisoned = false;
        Ok(())
    }
}

impl OwnedExpertWorkers {
    pub(super) fn capture_moe_segment_sources(&mut self,slots:&mut [super::CardBufs],global:&crate::r4_device_scope::Shared,rows:usize)->Result<Vec<SegmentSnapshot>> {
        if self.poisoned||self.r4_round.is_some()||self.cards!=8||slots.len()!=8||!matches!(rows,8|64){
            return Err(Error::new("segment capture requires all eight healthy actual actor/slot owners"));
        }
        self.poisoned=true;let mut jobs=Vec::with_capacity(8);
        for (card,slot)in slots.iter().enumerate(){
            if slot.recv.device()!=card as i32||slot.oh.device()!=card as i32{return Err(Error::new("segment capture has foreign actual round slots"));}
            jobs.push((card,Job::CaptureSegments{global:global.clone(),rows,recv:slot.recv.ptr()as usize,recv_bytes:slot.recv.bytes(),output:slot.oh.ptr()as usize,output_bytes:slot.oh.bytes()}));
        }
        let replies=self.pool.run(jobs).and_then(expert_replies)?;let mut snapshots=Vec::with_capacity(8);
        for (card,reply)in replies{
            if card!=snapshots.len(){return Err(Error::new("segment capture replies lost actual owner order"));}
            reply.result?;let snapshot=reply.segment.ok_or_else(||Error::new("actor returned no actual segment handles"))?;
            if snapshot.children.len()!=75{return Err(Error::new("actor did not retain all 75 original layer children"));}snapshots.push(snapshot);
        }
        if snapshots.len()!=8||snapshots.iter().map(|s|s.actor_thread.as_str()).collect::<std::collections::BTreeSet<_>>().len()!=8{
            return Err(Error::new("segment capture did not use eight independent actual actors"));
        }
        self.poisoned=false;Ok(snapshots)
    }
    pub(crate) fn release_moe_segment_sources(&mut self)->Result<()> {
        if self.poisoned||self.r4_round.is_some()||self.cards!=8{return Err(Error::new("segment source retirement refused on a failed or active actor set"));}
        self.poisoned=true;let replies=self.pool.run((0..8).map(|card|(card,Job::ReleaseSegments)).collect()).and_then(expert_replies)?;
        if replies.len()!=8{return Err(Error::new("segment source retirement did not drain all actual actors"));}
        for (_,reply)in replies{reply.result?;}self.poisoned=false;Ok(())
    }
    pub(crate) fn finish_moe_segment(&mut self)->Result<()> {
        if self.poisoned||self.r4_round.is_some()||self.cards!=8{return Err(Error::new("segment original status collection refused"));}
        self.poisoned=true;let replies=self.pool.run((0..8).map(|card|(card,Job::FinishSegment)).collect()).and_then(expert_replies)?;
        if replies.len()!=8{return Err(Error::new("segment status collection did not drain all actual actors"));}
        for (card,mut reply)in replies{
            std::mem::replace(&mut reply.result,Ok(()))?;self.last[card]=Some(reply);
        }
        // GPU execution came from the actual parent DAG. Do not fabricate an
        // old CPU submission-overlap observation from status-collector timings.
        self.rounds+=1;self.poisoned=false;Ok(())
    }
    pub(crate) fn segment_physical_memory(&mut self)->Result<[(u64,u64);8]> {
        if self.poisoned||self.r4_round.is_some()||self.cards!=8{return Err(Error::new("segment physical memory snapshot refused"));}
        self.poisoned=true;let replies=self.pool.run((0..8).map(|card|(card,Job::PhysicalMemory)).collect()).and_then(expert_replies)?;
        let mut observed=[(0,0);8];let mut seen=[false;8];
        for (card,reply)in replies{
            reply.result?;
            if card>=8||std::mem::replace(&mut seen[card],true){return Err(Error::new("segment memory snapshot has a missing or duplicated actual owner"));}
            observed[card]=reply.physical_memory.ok_or_else(||Error::new("segment memory was not observed from the actual device"))?;
        }
        if seen!=[true;8]{return Err(Error::new("segment memory snapshot did not cover all eight actual devices"));}
        self.poisoned=false;Ok(observed)
    }
}

#[path="r4_local_worker.rs"]
mod local;
impl OwnedExpertWorkers {
    pub(crate) fn run_local_records(&mut self,round:&mut super::MoeShardDevice,
        inputs:&[(u8,crate::r4_route_producer::RecordLease)],epoch:u64,ordinal:u32,layer:u32)->Result<Vec<(u8,DeviceBuf)>>{
        if self.poisoned{return Err(Error::new("local MoE expert pool is permanently poisoned"));}
        let expected=crate::r4_device_scope::Expected::new(epoch,ordinal,layer,inputs.len()*8)?;
        self.poisoned=true;
        let local=self.local.as_mut().ok_or_else(||Error::new("local MoE control was not cold-admitted"))?;
        let output=local.run(&mut self.pool,round,inputs,expected,&mut self.last)?;
        let replies:Vec<_>=self.last.iter().flatten().collect();
        if replies.iter().enumerate().any(|(a,x)|replies.iter().enumerate().any(|(b,y)|a!=b&&x.active&&y.active&&x.started<y.finished&&y.started<x.finished)){self.overlap_rounds+=1;}
        self.rounds+=1;self.poisoned=false;Ok(output)
    }
}
