//! Actual actor-local resources for one broadcast, completion vote and frame publication.
use super::*;
use crate::r4_device_scope::{Buffer,Expected,Kernel,Shared};
use crate::r4_grouped_moe::{Backend,PreparedLocalExpert};
use crate::r4_local_control::{Control,Root,Sources,StatusBindings,StatusGetter};
use crate::r4_local_phase::{Cold,Library,PeerPart,Peers,Program};
use crate::r4_local_transaction::{Failure,Kind,Ticket};
use crate::ep8_moe::r4_local_slots::{Field,LocalSlots};
use mimo26f_kernels::host::RetainedGraph;
use std::path::{Path,PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool,Ordering};

pub(super) enum LocalJob{
    EnablePeers,Preload,Phase,Core,Memory,
    BindPeers{peers:Peers,global:Shared},
    Attach{slots:LocalSlots,rows:usize,baseline:(u64,u64)},
    Run{input:Option<crate::r4_route_producer::RecordLease>,expected:Expected,phase_after:u32,ticket:Ticket},
}
pub(super) enum LocalReply{
    Unit,Preloaded{global:Option<Shared>},Phase(PeerPart),Memory((u64,u64)),
    Core{memory:[u64;3],host:usize},
    Attached{identity:[u64;9],before:(u64,u64),minimum:u64,after:(u64,u64),completion_pinned:usize,test_completion_pinned:usize},
    Executed{output:Option<DeviceBuf>,expert:ExpertReply,identity:[u64;9]},
}
struct Preloaded{control:Control,getter:StatusGetter,scope:Kernel,local:Buffer,transport:Option<super::super::DeviceRouteTransport>}
struct Pending{loaded:Preloaded,phase:Program,global:Shared}
struct Resources{
    prepared:PreparedLocalExpert,payload:super::super::r4_payload_workers::local::State,
    phase:Program,getter:StatusGetter,scope:Kernel,local:Buffer,global:Shared,
    transport:Option<super::super::DeviceRouteTransport>,slots:LocalSlots,
    record:DeviceBuf,receive:DeviceBuf,expert:DeviceBuf,combined:DeviceBuf,weights:DeviceBuf,
    compute:OwnedExpertCompute,completion:Option<crate::r4_local_snapshot::Snapshot>,
}
struct Actor{
    // The actual root must retire before any unconsumed original owner.
    root:Option<Root<Resources>>,pending:Option<Pending>,cold:Option<Cold>,loaded:Option<Preloaded>,
    own_global:Option<Shared>,prepared:Option<PreparedLocalExpert>,backend:Option<Backend>,
    payload:Option<super::super::r4_payload_workers::local::State>,compute:Option<OwnedExpertCompute>,
    stream:Rc<mimo26f_kernels::Stream>,directory:PathBuf,card:usize,capacity:Option<u32>,
    failure_fence:Event,failed:Arc<AtomicBool>,poisoned:bool,
    #[cfg(test)]
    _retirement:Option<crate::r4_local_s5_measurement::Retirement>,
}
fn error(text:impl AsRef<str>)->Error{Error::new(format!("local MoE actor: {}",text.as_ref()))}
fn graph_error(value:Error)->mimo26f_kernels::Error{mimo26f_kernels::Error(Box::leak(value.to_string().into_boxed_str()))}
fn abort(text:&str)->!{eprintln!("local MoE actor: {text}; abort with all actual owners live");std::process::abort()}
fn memory()->Result<(u64,u64)>{Ok(mimo26f_kernels::host::device_memory_info()?)}
fn empty(stream:&Rc<mimo26f_kernels::Stream>)->Result<RetainedGraph>{
    // SAFETY: no operand is captured; the actual source stream remains retained.
    Ok(unsafe{RetainedGraph::capture_on(Rc::clone(stream),||Ok(()))}?)
}
fn bind(resources:&Resources)->Result<StatusBindings<'_>>{
    resources.prepared.local_status_bindings(&resources.getter,resources.phase.status(),
        resources.transport.as_ref().map(|v|v.local_status()),resources.payload.flag())
}
fn finish(resources:&mut Resources,expected:Expected,phase_after:u32)->Result<()>{
    // Observe all original cells even if one fails; preserve native causes ahead
    // of a derived peer timeout, and retain every owner through the final drain.
    let(expert,returned,finite,phase)=if let Some(snapshot)=&resources.completion{
        // SAFETY: Root invokes this callback only after its actual accepted launch drained.
        let words=unsafe{snapshot.read_after_root_drain()}?;
        #[cfg(test)]
        snapshot.note_test_observation(expected,words);
        let expert=unsafe{resources.prepared.finish_local_snapshot(snapshot,words)};
        let returned=resources.transport.as_ref().map_or(Ok(()),|v|v.check_completed_segment_status(words.returned()));
        let finite=resources.payload.observe_completed_control(words.finite());
        let phase=unsafe{resources.phase.observe_completed_snapshot(phase_after,words.phase(),words.epoch())};
        (expert,returned,finite,phase)
    }else{
    let expert=resources.prepared.finish_local_control();
    let returned=resources.transport.as_ref().map_or(Ok(()),|v|v.check_segment_status());
    let finite=unsafe{resources.payload.observe_after_drain()};
    let phase=unsafe{resources.phase.observe_after_drain(phase_after)};
        (expert,returned,finite,phase)
    };
    let _=expected;
    if expert.is_err()||returned.is_err()||finite.is_err()||phase.is_err(){
        eprintln!("LOCAL_MOE_ORIGINAL_OBSERVATIONS expert={:?} returned={:?} finite={:?} phase={:?}",
            expert.as_ref().err().map(|e|e.to_string()),returned.as_ref().err().map(|e|e.to_string()),finite.as_ref().err().map(|e|e.to_string()),phase.as_ref().err().map(|e|e.to_string()));
    }
    expert.and(returned).and(finite).and(phase)
}
fn snapshot(compute:&OwnedExpertCompute,stats:crate::r4_grouped_moe::Stats,started:Instant,active:bool,result:Result<()>)->ExpertReply{
    ExpertReply{result,segment:None,physical_memory:None,started,finished:Instant::now(),active,
        calls:compute.gemm_calls,quantisers:compute.quantiser_runs,cache:compute.cache.snapshot(),
        resident:compute.resident_metrics(),legacy:compute.legacy_preload_metrics(),grouped:Some(stats)}
}
fn prefix(compute:&mut OwnedExpertCompute,prepared:&mut PreparedLocalExpert,work:&Work,capacity:Option<u32>,failure_fence:&Event)->Result<()>{
    if work.fixed_ticket.is_some(){return Err(error("old fixed-record entry cannot run on a local conditional root"));}
    let(layer,tokens)=work.r4_round.ok_or_else(||error("original matrix prefill lost its actual round context"))?;
    if layer!=work.layer{return Err(error("original matrix prefill layer mismatch"));}
    let recv=DeviceBuf::from_dev_ptr(work.recv as *mut _,work.recv_bytes);
    let mut output=DeviceBuf::from_dev_ptr(work.output as *mut _,work.output_bytes);
    prepared.with_backend_completed(work.layer,|backend|{
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||match capacity{
            Some(capacity)=>compute.compute_grouped_tiled(backend,work.card,work.layer,tokens,&work.cells,&recv,&mut output,work.hidden,capacity),
            None=>compute.compute_grouped(backend,work.card,work.layer,tokens,&work.cells,&recv,&mut output,work.hidden),
        }));
        if set_device(i32::from(work.card)).and_then(|_|failure_fence.record(&compute.streams[work.card as usize])).and_then(|_|failure_fence.sync()).is_err(){abort("original prefill compute stream completion unknown");}
        result.unwrap_or_else(|_|Err(error("original matrix prefill panicked after actual compute completion")))
    })
}
impl Actor{
    fn local(&mut self,job:LocalJob)->Result<LocalReply>{
        if self.poisoned{return Err(error("permanently poisoned owner"));}
        if mimo26f_kernels::current_device_index()!=self.card as i32{return Err(error("job reached a foreign actual device"));}
        match job{
            LocalJob::EnablePeers=>{
                for peer in 0..8{if peer!=self.card{
                    if !mimo26f_kernels::can_access_peer(self.card as i32,peer as i32)?{return Err(error("actual all-pairs peer access required"));}
                    mimo26f_kernels::enable_peer_access(peer as i32)?;
                }}Ok(LocalReply::Unit)
            },
            LocalJob::Preload=>{
                if self.loaded.is_some()||self.cold.is_some()||self.pending.is_some()||self.root.is_some(){return Err(error("cold modules can be constructed only once"));}
                let control=Control::new(&self.directory)?;let getter=StatusGetter::new(&self.directory)?;
                let scope=Kernel::new(&self.directory,self.card as u8,&self.stream)?;
                let local=Buffer::new(self.card as u8)?;
                let transport=if self.card==0{Some(super::super::DeviceRouteTransport::new_local_cold(&self.directory)?)}else{None};
                let global=if self.card==0{Some(Arc::new(std::sync::Mutex::new(Buffer::new(0)?)))}else{None};
                self.own_global=global.clone();self.loaded=Some(Preloaded{control,getter,scope,local,transport});Ok(LocalReply::Preloaded{global})
            },
            LocalJob::Phase=>{
                if self.loaded.is_none()||self.cold.is_some()||self.pending.is_some(){return Err(error("phase construction ordering mismatch"));}
                let library=Library::new(&self.directory,Rc::clone(&self.stream))?;let(cold,part)=Cold::new(library)?;
                self.cold=Some(cold);Ok(LocalReply::Phase(part))
            },
            LocalJob::BindPeers{peers,global}=>{
                if self.pending.is_some(){return Err(error("phase peer owners already attached"));}
                let cold=self.cold.take().ok_or_else(||error("actual phase arena absent"))?;
                let loaded=self.loaded.take().ok_or_else(||error("actual cold modules absent"))?;
                self.pending=Some(Pending{loaded,phase:cold.attach(peers)?,global});drop(self.own_global.take());Ok(LocalReply::Unit)
            },
            LocalJob::Core=>{
                if self.pending.is_none()||self.prepared.is_some(){return Err(error("core preparation ordering mismatch"));}
                let mut backend=self.backend.take().ok_or_else(||error("actual unused Backend absent"))?;
                backend.initialize_local_control_flags()?;let prepared=backend.prepare_retained_local_sources_without_execs()?;
                let(observed,topology,host)=prepared.observation()?;
                if topology!=[16,14,2]{return Err(error("actual original core topology changed"));}
                self.prepared=Some(prepared);Ok(LocalReply::Core{memory:observed,host})
            },
            LocalJob::Memory=>Ok(LocalReply::Memory(memory()?)),
            LocalJob::Attach{slots,rows,baseline}=>self.attach(slots,rows,baseline),
            LocalJob::Run{input,expected,phase_after,ticket}=>self.run(input,expected,phase_after,ticket),
        }
    }
    fn attach(&mut self,slots:LocalSlots,rows:usize,before:(u64,u64))->Result<LocalReply>{
        if self.root.is_some()||!matches!(rows,8|64){return Err(error("root can attach only once to original fixed slots"));}
        let actual=memory()?;delta(before,actual)?;let mut minimum=actual.0;
        let pending=self.pending.take().ok_or_else(||error("actual complete phase owners absent"))?;
        let Pending{loaded,phase,global}=pending;let Preloaded{control,getter,scope,local,transport}=loaded;
        let mut resources=Resources{prepared:self.prepared.take().ok_or_else(||error("actual retained core bank absent"))?,
            payload:self.payload.take().ok_or_else(||error("actual typed payload absent"))?,phase,getter,scope,local,global,transport,
            record:unsafe{slots.view(self.card,Field::Record)}?,receive:unsafe{slots.view(self.card,Field::Receive)}?,
            expert:unsafe{slots.view(self.card,Field::Expert)}?,combined:unsafe{slots.view(self.card,Field::Combined)}?,weights:unsafe{slots.weights(self.card)}?,
            slots,compute:self.compute.take().ok_or_else(||error("original actual compute owner absent"))?,completion:None};
        if crate::r4_local_completion::requested_for(true)?{
            let context=mimo26f_kernels::host::driver_context_identity()?;
            let bindings=bind(&resources)?.snapshot_bindings(resources.phase.epoch(),&self.stream,self.card as i32,context)?;
            // SAFETY: the actual Resources moves into Root and retains every original source.
            resources.completion=Some(unsafe{crate::r4_local_snapshot::Snapshot::new(&self.directory,Rc::clone(&self.stream),bindings)}?);
            minimum=minimum.min(memory()?.0);
        }
        let boundary=if let Some(snapshot)=&resources.completion{unsafe{resources.phase.capture_boundaries_with_snapshot(snapshot)}}else{unsafe{resources.phase.capture_boundaries()}}?;minimum=minimum.min(memory()?.0);
        let(pre,post)=unsafe{resources.prepared.capture_local_io(&resources.scope,&mut resources.local,&resources.global,&resources.receive,&mut resources.expert,rows)}?;
        minimum=minimum.min(memory()?.0);
        let[dispatch,returned]=if let Some(transport)=resources.transport.as_mut(){
            transport.bind_local(&resources.slots,rows)?;
            unsafe{transport.capture_local_sources(Rc::clone(&self.stream),&resources.scope,&resources.global,&resources.receive)}?
        }else{[empty(&self.stream)?,empty(&self.stream)?]};minimum=minimum.min(memory()?.0);
        let finish_graph=if rows==64||self.card==0{
            unsafe{RetainedGraph::capture_on(Rc::clone(&self.stream),||{
                resources.payload.capture_finish(&resources.combined,&resources.weights,resources.phase.result_mut()).map_err(graph_error)
            })}?
        }else{empty(&self.stream)?};minimum=minimum.min(memory()?.0);
        let cores=resources.prepared.take_local_sources()?;
        let sources=Sources{boundary,dispatch,pre,cores,post,returned,finish:finish_graph};
        // SAFETY: Resources owns every original actual bank, scratch, stream
        // operand, DLL and all eight true peer allocations through retirement.
        let completion_pinned=resources.completion.as_ref().map_or(0,|v|v.pinned_bytes());
        let test_completion_pinned=resources.completion.as_ref().map_or(0,|v|v.test_pinned_bytes());
        let mut root=unsafe{Root::new(resources,Rc::clone(&self.stream),sources,control,bind,finish)}?;
        if completion_pinned!=0{
            // SAFETY: the selected finish only reads the validated captured snapshot.
            unsafe{root.enable_completed_observation()}?;
        }
        let identity=root.identity()?;let after=memory()?;minimum=minimum.min(after.0);self.root=Some(root);
        Ok(LocalReply::Attached{identity,before,minimum,after,completion_pinned,test_completion_pinned})
    }
    fn run(&mut self,input:Option<crate::r4_route_producer::RecordLease>,expected:Expected,phase_after:u32,ticket:Ticket)->Result<LocalReply>{
        let started=Instant::now();
        if ticket.rank()!=self.card as u8{abort("coordinator assigned a foreign actual completion ticket");}
        // The actual producer allocation remains strongly owned until this
        // entire worker task, including peer completion and publication, ends.
        let mut failure_kind=Kind::Input;
        let completed=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            let root=self.root.as_mut().ok_or_else(||error("actual conditional root absent"))?;
            #[cfg(test)]
            {
                if root.observes_completed_snapshot(){unsafe{root.s5_with_known_idle(|r|r.completion.as_mut().expect("actual selected snapshot").arm_test_status(expected))}?;}
                crate::r4_local_s5_measurement::before_stage(root,self.card,expected,&self.stream,&self.directory)?;
            }
            let stage=|r:&mut Resources|{
                let raw=expected.bytes();let epoch=u64::from_le_bytes(raw[..8].try_into().expect("scope epoch"));
                let ordinal=u32::from_le_bytes(raw[8..12].try_into().expect("scope ordinal"));
                let address=match input.as_ref(){Some(lease)=>{
                    let source=lease.lock().map_err(|_|error("original actual input owner poisoned"))?;
                    if !source.owns_device_storage()||source.device()!=self.card as i32||source.bytes()!=24672{return Err(error("original actual input ownership or complete extent changed"));}
                    Some(source.ptr()as usize)
                },None=>None};
                if r.payload.legacy(PayloadWork::StageRecord{input:address,hidden:r.record.ptr()as usize,epoch,ordinal,layer:expected.layer()})?.is_some(){return Err(error("original staging unexpectedly published output"));}
                if self.card==0{unsafe{r.global.lock().map_err(|_|error("global actual scope owner poisoned"))?.upload_after_actual_drain(expected)}?;}Ok(())
            };
            // SAFETY: staging retains the actual input lease and uses the original Root stream.
            unsafe{if root.observes_completed_snapshot(){root.stage_completed(stage)}else{root.with_idle(stage)}}?;
            failure_kind=Kind::Compute;root.launch(expected,phase_after)?;
            #[cfg(test)]
            s5_after_launch(root,self.card,expected,&self.stream)?;
            root.complete()
        })).unwrap_or_else(|_|Err(error("actual local transaction panicked")));
        let vote=match completed{
            Ok(proof)=>Ok(proof),Err(e)=>{
                self.poisoned=true;
                if let Some(root)=self.root.as_mut(){root.poison_after_peer_failure();}
                let text=e.to_string();let kind=if failure_kind==Kind::Input{Kind::Input}else if text.contains("local original statuses record=")&&!text.contains("local original statuses record=0 route=0"){Kind::Record}else if text.contains("original phase status="){Kind::Timeout}else if text.contains("original header rejected"){Kind::Return}else if text.contains("non-finite"){Kind::Finite}else{Kind::Compute};
                Err(Failure::new(kind,text))
            },
        };
        let permit=match ticket.vote(vote){Ok(value)=>value,Err(e)=>{
            #[cfg(test)]
            crate::r4_local_s5_measurement::trace(self.card,"actual_completion_vote_failed",serde_json::json!({"missing":e.missing,"kind":format!("{:?}",e.kind),"first_rank":e.rank,"message":e.message}));
            if e.missing!=0{abort("completion vote ended with an actual peer still uncompleted");}
            self.poisoned=true;if let Some(root)=self.root.as_mut(){root.poison_after_peer_failure();}return Err(e.into_error());
        }};
        let root=self.root.as_mut().ok_or_else(||error("actual completed root absent"))?;
        let publish=|r:&mut Resources|{
            let output=r.payload.publish(permit,r.phase.result())?;
            let expert=snapshot(&r.compute,r.prepared.local_stats()?,started,true,Ok(()));Ok((output,expert))
        };
        // SAFETY: payload publication consumes the all-owner Permit and completes its real event.
        let(output,expert)=unsafe{if root.observes_completed_snapshot(){root.publish_completed(publish)}else{root.with_idle(publish)}}?;
        let identity=root.identity()?;Ok(LocalReply::Executed{output,expert,identity})
    }
    fn ordinary(&mut self,job:Job)->Reply{
        let started=Instant::now();
        match job{
            Job::Payload(work)=>{
                let result=if let Some(root)=self.root.as_mut(){unsafe{root.with_idle(|r|r.payload.legacy(work))}}
                    else{self.payload.as_mut().ok_or_else(||error("original typed payload absent")).and_then(|p|p.legacy(work))};
                if result.is_err(){self.poisoned=true;self.failed.store(true,Ordering::Release);}Reply::Payload(result)
            },
            Job::Run(work)=>{
                let active=!work.cells.is_empty();
                let result=(||{
                    if self.poisoned||work.card as usize!=self.card{return Err(error("failed or foreign original matrix prefill"));}
                    if let Some(root)=self.root.as_mut(){
                        unsafe{root.with_idle(|r|prefix(&mut r.compute,&mut r.prepared,&work,self.capacity,&self.failure_fence))}
                    }else{prefix(self.compute.as_mut().ok_or_else(||error("actual compute absent"))?,self.prepared.as_mut().ok_or_else(||error("actual prepared bank absent"))?,&work,self.capacity,&self.failure_fence)}
                })();
                if result.is_err(){self.poisoned=true;self.failed.store(true,Ordering::Release);}
                let value=if let Some(root)=self.root.as_mut(){
                    if result.is_err(){root.poison_after_peer_failure();return Reply::Local(Err(result.err().expect("original prefill error")));}
                    unsafe{root.with_idle(|r|Ok(snapshot(&r.compute,r.prepared.local_stats()?,started,active,result)))}
                }else{
                    let prepared=self.prepared.as_ref().expect("prepared original prefill owner");
                    prepared.local_stats().map(|stats|snapshot(self.compute.as_ref().expect("original compute"),stats,started,active,result))
                };
                match value{Ok(reply)=>Reply::Expert(reply),Err(e)=>Reply::Local(Err(e))}
            },
            _=>Reply::Local(Err(error("legacy graph or segment command reached the explicit local root owner"))),
        }
    }
}
pub(super) fn handler(compute:OwnedExpertCompute,backend:Backend,factory:&PayloadFactory,directory:&Path,
    card:usize,capacity:Option<u32>,failure_fence:Event,failed:Arc<AtomicBool>)->Result<Handler<Job,Reply>>{
    let payload=factory.local_state_on(card,backend.owner_stream()?)?;let stream=Rc::clone(payload.stream());
    #[cfg(test)]
    let retirement=crate::r4_local_s5_measurement::Retirement::cold(card,&stream);
    let mut actor=Actor{root:None,pending:None,cold:None,loaded:None,own_global:None,prepared:None,backend:Some(backend),payload:Some(payload),
        compute:Some(compute),stream,directory:directory.to_path_buf(),card,capacity,failure_fence,failed,poisoned:false,
        #[cfg(test)]
        _retirement:retirement};
    Ok(Box::new(move|job|{
        // LocalJob::Run catches its own work while the actual ticket is still
        // live, then votes a completed failure. A panic elsewhere has no newly
        // accepted peer launch; all original per-stream guards finish first.
        let reply=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||match job{
            Job::Local(job)=>{let result=actor.local(job);if result.is_err(){actor.poisoned=true;actor.failed.store(true,Ordering::Release);}Reply::Local(result)},
            other=>actor.ordinary(other),
        }));
        match reply{Ok(reply)=>reply,Err(_)=>{
            actor.poisoned=true;actor.failed.store(true,Ordering::Release);
            if let Some(root)=actor.root.as_mut(){root.poison_after_peer_failure();}
            Reply::Local(Err(error("actual actor panicked after its original completion guards")))
        }}
    }))
}

/// Only real per-device observations enter the unchanged graph/phase partitions.
pub(super) struct Coordinator{
    slots:Option<LocalSlots>,clock:crate::r4_local_transaction::PhaseClock,
    phase_bytes:[u64;8],module_bytes:[u64;8],core_bytes:[u64;8],root_bytes:[u64;8],
    core_host:[usize;8],identities:[[u64;9];8],completion_pinned:[u64;8],test_completion_pinned:[u64;8],pub(super) last_was_local:bool,rounds:u64,poisoned:bool,
}
fn delta(before:(u64,u64),after:(u64,u64))->Result<u64>{
    if before.1!=after.1{return Err(error("cold physical memory total changed"));}
    before.0.checked_sub(after.0).ok_or_else(||error("cold physical memory isolation is unproven"))
}
fn replies(pool:&mut Fanout<Job,Reply>,jobs:Vec<(usize,LocalJob)>)->Result<Vec<(usize,LocalReply)>>{
    pool.run(jobs.into_iter().map(|(rank,job)|(rank,Job::Local(job))).collect())?.into_iter().map(|(rank,value)|match value{
        Reply::Local(value)=>value.map(|v|(rank,v)),_=>Err(error("cold local request received a legacy reply")),
    }).collect()
}
fn broadcast(pool:&mut Fanout<Job,Reply>,factory:impl Fn(usize)->LocalJob)->Result<Vec<(usize,LocalReply)>>{
    replies(pool,(0..8).map(|rank|(rank,factory(rank))).collect())
}
fn memories(pool:&mut Fanout<Job,Reply>)->Result<[(u64,u64);8]>{
    let mut result=[(0,0);8];for(rank,value)in broadcast(pool,|_|LocalJob::Memory)?{
        match value{LocalReply::Memory(value)=>result[rank]=value,_=>return Err(error("actual memory observation reply changed"))}
    }Ok(result)
}
pub(super) fn prepare(pool:&mut Fanout<Job,Reply>)->Result<Coordinator>{
    broadcast(pool,|_|LocalJob::EnablePeers)?;
    let before=memories(pool)?;let mut global=None;
    for(rank,value)in broadcast(pool,|_|LocalJob::Preload)?{match value{
        LocalReply::Preloaded{global:actual}=>{
            if actual.is_some()!=(rank==0){return Err(error("global scope has no unique actual GPU0 owner"));}
            if rank==0{global=actual;}
        },_=>return Err(error("actual module preload reply changed")),
    }}
    let loaded=memories(pool)?;let mut parts=Vec::new();
    for(_,value)in broadcast(pool,|_|LocalJob::Phase)?{match value{LocalReply::Phase(part)=>parts.push(part),_=>return Err(error("actual phase allocation reply changed"))}}
    let phased=memories(pool)?;let peers=Peers::new(parts)?;let global=global.ok_or_else(||error("actual GPU0 global scope absent"))?;
    broadcast(pool,|_|LocalJob::BindPeers{peers:peers.clone(),global:global.clone()})?;
    let mut state=Coordinator{slots:None,clock:crate::r4_local_transaction::PhaseClock::new(),phase_bytes:[0;8],module_bytes:[0;8],core_bytes:[0;8],root_bytes:[0;8],
        core_host:[0;8],identities:[[0;9];8],completion_pinned:[0;8],test_completion_pinned:[0;8],last_was_local:false,rounds:0,poisoned:false};
    for rank in 0..8{
        state.module_bytes[rank]=delta(before[rank],loaded[rank])?;state.phase_bytes[rank]=delta(loaded[rank],phased[rank])?;
        if state.phase_bytes[rank]>(4<<20){return Err(error(format!("actual phase DLL/arena exceeds original four MiB partition on rank {rank}")));}
    }
    // No actor enters fallible capture until all eight true cold owners exist.
    for(rank,value)in broadcast(pool,|_|LocalJob::Core)?{match value{
        LocalReply::Core{memory,host}=>{state.core_bytes[rank]=memory[0].checked_sub(memory[1]).ok_or_else(||error("actual core capture memory isolation changed"))?;state.core_host[rank]=host;},
        _=>return Err(error("actual original core preparation reply changed")),
    }}
    let completed=memories(pool)?;
    for rank in 0..8{state.core_bytes[rank]=state.core_bytes[rank].max(delta(phased[rank],completed[rank])?);}
    state.check_budget()?;Ok(state)
}
impl Coordinator{
    fn check_budget(&self)->Result<()>{
        for rank in 0..8{
            let graph=self.module_bytes[rank].checked_add(self.core_bytes[rank]).and_then(|n|n.checked_add(self.root_bytes[rank])).ok_or_else(||error("actual graph partition ledger overflow"))?;
            if graph>(12<<20)||self.phase_bytes[rank]>(4<<20){return Err(error(format!("actual original local graph/phase partition exceeded on rank {rank}: graph={graph} phase={}",self.phase_bytes[rank])));}
        }Ok(())
    }
    pub(super) fn run(&mut self,pool:&mut OwnerPool<Job,Reply>,round:&mut super::super::MoeShardDevice,
        inputs:&[(u8,crate::r4_route_producer::RecordLease)],expected:Expected,last:&mut[Option<ExpertReply>])->Result<Vec<(u8,DeviceBuf)>>{
        if self.poisoned||round.poisoned{return Err(error("failed local round cannot be reused"));}
        let owners:Vec<_>=inputs.iter().map(|v|v.0).collect();let rows=inputs.len()*8;
        let required:Vec<u8>=if rows==8{vec![0]}else{(0..8).collect()};
        if !matches!(rows,8|64)||owners!=required||expected.bytes()[16..20]!=(rows as u32).to_le_bytes(){return Err(error("fixed local active owner set or complete scope changed"));}
        for(owner,source)in inputs{let input=source.lock().map_err(|_|error("actual input owner poisoned"))?;
            if !input.owns_device_storage()||input.device()!=i32::from(*owner)||input.bytes()!=24672{return Err(error("actual record source extent or ownership changed"));}}
        self.poisoned=true;round.poisoned=true;
        if self.slots.is_none(){
            // The synchronous original prefill drained every actual worker and
            // peer copy before this ownership move; no future launch exists yet.
            round.poisoned=false;let slots=unsafe{LocalSlots::bind(round,rows)}?;round.poisoned=true;
            let mut baseline=[(0,0);8];
            for(rank,value)in pool.run((0..8).map(|rank|(rank,Job::Local(LocalJob::Memory))).collect())?{
                match value{Reply::Local(Ok(LocalReply::Memory(value)))=>baseline[rank]=value,Reply::Local(Err(e))=>return Err(e),_=>return Err(error("root baseline reply changed"))}
            }
            let replies=pool.run((0..8).map(|rank|(rank,Job::Local(LocalJob::Attach{slots:slots.clone(),rows,baseline:baseline[rank]}))).collect())?;
            for(rank,value)in replies{match value{
                Reply::Local(Ok(LocalReply::Attached{identity,before,minimum,after,completion_pinned,test_completion_pinned}))=>{
                let required=if crate::r4_local_completion::requested_for(true)?{32}else{0};
                if completion_pinned!=required||!matches!(test_completion_pinned,0|8|20){return Err(error("actual completion pinned allocation differs from its selected source contract"));}
                self.completion_pinned[rank]=completion_pinned as u64;self.test_completion_pinned[rank]=test_completion_pinned as u64;
                    delta(before,after)?;self.root_bytes[rank]=before.0.checked_sub(minimum).ok_or_else(||error("actual root capture memory isolation changed"))?;
                    eprintln!("LOCAL_MOE_COLD_ATTACHED rank={rank} module={} core={} root={} phase={} before_free={} before_total={} minimum_free={minimum} after_free={} after_total={}",
                        self.module_bytes[rank],self.core_bytes[rank],self.root_bytes[rank],self.phase_bytes[rank],before.0,before.1,after.0,after.1);
                    self.identities[rank]=identity;
                },Reply::Local(Err(e))=>return Err(e),_=>return Err(error("actual root attach reply changed")),
            }}self.slots=Some(slots);self.check_budget()?;
        }
        self.slots.as_ref().expect("actual retained slots").check(round,rows)?;
        let(_,phase_after)=self.clock.begin()?;
        let(mut transaction,tickets)=crate::r4_local_transaction::Round::new(expected,phase_after,std::time::Duration::from_secs(30))?;
        let jobs=tickets.into_iter().enumerate().map(|(rank,ticket)|{
            let input=inputs.iter().find(|v|v.0 as usize==rank).map(|v|Arc::clone(&v.1));
            (rank,Job::Local(LocalJob::Run{input,expected,phase_after,ticket}))
        }).collect();
        let replies=pool.run(jobs)?;let mut output=Vec::new();let mut first=None;
        for(rank,value)in replies{match value{
            Reply::Local(Ok(LocalReply::Executed{output:actual,expert,identity}))=>{
                self.identities[rank]=identity;last[rank]=Some(expert);if let Some(actual)=actual{output.push((rank as u8,actual));}
            },Reply::Local(Err(e))=>{if first.is_none(){first=Some(e);}},_=>{if first.is_none(){first=Some(error("actual local transaction reply changed"));}},
        }}
        let committed=transaction.finish();if let Some(e)=first{self.clock.poison();return Err(e);}committed?;
        if output.iter().map(|v|v.0).ne(owners)||output.iter().any(|(rank,b)|!b.owns_device_storage()||b.device()!=i32::from(*rank)||b.bytes()!=24576){self.clock.poison();return Err(error("actual published local frames differ from the original complete active owner set"));}
        self.clock.commit(phase_after)?;self.rounds+=1;self.last_was_local=true;self.poisoned=false;round.poisoned=false;Ok(output)
    }
    pub(super) fn line(&self)->String{
        let csv=|values:&[u64]|values.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
        let field=|index:usize|csv(&self.identities.map(|v|v[index]));
        format!("r4_local_moe_root=1 r4_local_moe_rounds={} r4_local_host_transactions_per_moe=1 r4_local_gpu_phase_boundaries=6 r4_local_phase_requested_bytes_per_card=663624 r4_local_phase_observed_bytes={} r4_local_module_observed_bytes={} r4_local_core_peak_bytes={} r4_local_root_peak_bytes={} r4_local_core_sources_per_card=75 r4_local_native_identity0={} r4_local_native_identity1={} r4_local_native_identity2={} r4_local_native_identity3={} r4_local_native_identity4={} r4_local_native_identity5={} r4_local_native_identity6={} r4_local_native_identity7={} r4_local_native_identity8={} r4_local_private_transient_bound_proven=0 r4_local_production_qualified=0",
            self.rounds,csv(&self.phase_bytes),csv(&self.module_bytes),csv(&self.core_bytes),csv(&self.root_bytes),field(0),field(1),field(2),field(3),field(4),field(5),field(6),field(7),field(8))+&format!(" r4_local_completion_snapshot={} r4_local_completion_pinned_bytes={} r4_local_completion_test_pinned_bytes={} r4_local_completion_extra_device_bytes=0",u8::from(self.completion_pinned.iter().all(|v|*v==32)),csv(&self.completion_pinned),csv(&self.test_completion_pinned))
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    fn ledger()->Coordinator{Coordinator{slots:None,clock:crate::r4_local_transaction::PhaseClock::new(),phase_bytes:[4<<20;8],module_bytes:[2<<20;8],core_bytes:[8<<20;8],root_bytes:[2<<20;8],core_host:[0;8],identities:[[0;9];8],completion_pinned:[0;8],test_completion_pinned:[0;8],last_was_local:false,rounds:0,poisoned:false}}
    #[test]
    fn original_partitions_include_modules_core_capture_and_root_without_borrowing_phase_slack(){
        ledger().check_budget().unwrap();
        for rank in 0..8{for field in 0..4{let mut state=ledger();match field{0=>state.phase_bytes[rank]+=1,1=>state.module_bytes[rank]+=1,2=>state.core_bytes[rank]+=1,_=>state.root_bytes[rank]+=1};assert!(state.check_budget().is_err());}}
        let mut state=ledger();state.phase_bytes=[0;8];state.root_bytes[0]+=1;assert!(state.check_budget().is_err());
        assert_eq!(delta((100,200),(99,200)).unwrap(),1);assert!(delta((100,200),(101,200)).is_err());assert!(delta((100,200),(99,201)).is_err());
    }
    #[test]
    fn local_actor_and_actual_root_resources_cannot_escape_to_another_thread(){
        trait AmbiguousIfSend<A>{fn marker(){}}impl<T:?Sized>AmbiguousIfSend<()>for T{}impl<T:?Sized+Send>AmbiguousIfSend<u8>for T{}
        let _=<Actor as AmbiguousIfSend<_>>::marker;let _=<Resources as AmbiguousIfSend<_>>::marker;
    }
}

#[cfg(test)]
fn s5_after_launch(root:&mut Root<Resources>,rank:usize,expected:Expected,stream:&Rc<mimo26f_kernels::Stream>)->Result<()>{
    use crate::r4_local_s5_measurement::{self as measure,Mode};
    let Some(mode)=measure::selected(rank,expected)else{return Ok(());};
    if !matches!(mode,Mode::Gate|Mode::Down|Mode::Finite){return Ok(());}
    let identity=root.identity()?;
    if root.observes_completed_snapshot(){
        measure::trace(rank,"snapshot_status_injection_scheduled",serde_json::json!({"mode":format!("{mode:?}"),"identity":identity,"observed_by_captured_original_status_copies":true}));return Ok(());
    }
    let observation=unsafe{root.s5_with_completed_pending(|resources|{
        let bindings=bind(resources)?;
        match mode{
            Mode::Gate=>bindings.gate.s5_change_after_actual_drain(stream,19),
            Mode::Down=>bindings.down.s5_change_after_actual_drain(stream,19),
            Mode::Finite=>{
                let flag=bindings.finite;
                if !flag.owns_device_storage()||flag.device()!=rank as i32||flag.bytes()!=4||flag.ptr().is_null(){return Err(error("actual finite-status flag owner changed"));}
                Ok(measure::change_completed_word(flag.ptr().cast_mut(),4,1,stream))
            },_=>unreachable!("only explicit status observation modes"),
        }
    })}?;
    measure::trace(rank,"completed_status_injected",serde_json::json!({"mode":format!("{mode:?}"),"identity":identity,"observation":observation,"original_finish_not_yet_called":true}));Ok(())
}
