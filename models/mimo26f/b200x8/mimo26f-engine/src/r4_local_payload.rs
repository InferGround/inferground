//! Typed original payload state for one actual expert/payload stream.
//! All legacy Work arithmetic is mechanically retained; the default closure is unchanged.
#![allow(dead_code)]
use super::*;
use std::rc::Rc;
pub(crate) struct State {
    owner:usize,stream:Rc<Stream>,host_counters:Option<HostCounters>,
    operand:Option<crate::r4_device_ops::WeightOperand>,complete:Event,flag:DeviceBuf,acc:DeviceBuf,
    return_pool:Option<mimo26f_kernels::host::ReturnFramePool>,record_scope:Option<(u64,u32,u32)>,pending:Option<DeviceBuf>,poisoned:bool,
}
impl State {
    pub(super) fn new(factory:&PayloadFactory,owner:usize,actual:Rc<Stream>)->Result<Self>{
        if mimo26f_kernels::is_stub_build()||mimo26f_kernels::CaptureGuard::active()||actual.is_capturing()?||!factory.return_frames||factory.owners.is_none()||factory.route_directory.is_none(){return Err(error("typed local payload requires the actual cold unified fixed-route return-frame owner"));}
        let actual=Some(actual);
        if owner>=CARDS {return Err(error("payload factory owner outside eight cards"));}
        if let Some(owners)=&factory.owners {
            let mut owners=owners.lock().map_err(|_|error("cold payload owner registry poisoned"))?;
            if owners[owner].is_some(){return Err(error("payload state constructed twice on one owner"));}
            owners[owner]=Some(format!("{:?}",std::thread::current().id()));
        }
        let local_capacity=factory.local_capacity;let factory_counters=&factory.host_counters;
        let route_directory=&factory.route_directory;let return_frames=factory.return_frames;let factory_setup=&factory.setup;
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
            let record_scope=None;
            // Keep a new output outside the unwind scope until the final fence.
            let pending: Option<DeviceBuf> = None;

        // Inactive c1 ranks have no finish kernel; their flag must be defined
        // before the root's unconditional metadata observation can read it.
        let zero=0u32.to_le_bytes();if flag.write(0,&zero).is_err(){eprintln!("local-payload: cold flag upload unknown; abort with actual owners live");std::process::abort();}
        Ok(Self{owner,stream,host_counters,operand,complete,flag,acc,return_pool,record_scope,pending,poisoned:false})
    }
    pub(crate) fn legacy(&mut self,work:Work)->Result<Option<DeviceBuf>>{
        if self.poisoned{return Err(error("typed local payload is permanently poisoned"));}
        let owner=self.owner;let stream=Rc::clone(&self.stream);let host_counters=&self.host_counters;
        let operand=&self.operand;let complete=&self.complete;let acc=&self.acc;let return_pool=&self.return_pool;
                let fixed_finish=matches!(&work,Work::FinishRecord{..});let profiling=host_counters.is_some()&&fixed_finish;let mut phases=[0u64;4];
                let result =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
                        set_device(owner as i32)?;
                        if self.pending.is_some() {
                            return Err(error("unreturned output storage"));
                        }
                        match work {
                            Work::Idle => (),
                            Work::StageRecord{input,hidden,epoch,ordinal,layer}=>{
                                let mut target=DeviceBuf::from_dev_ptr(hidden as *mut _,HIDDEN*4+96);
                                if operand.is_none(){return Err(error("fixed record reached an unprepared payload actor"));}
                                if let Some(input)=input {
                                    let source=DeviceBuf::from_dev_ptr(input as *mut _,HIDDEN*4+96);
                                    finite::check_f32(&stream,&source,HIDDEN,&mut self.flag,&complete).map_err(|e|error(&e.to_string()))?;
                                    unsafe{d2d_async(&stream,target.ptr_mut(),source.ptr(),HIDDEN*4+96)}?;
                                } else {
                                    unsafe{mimo26f_kernels::mimo26f::r4_device_record::inactive(&stream,&mut target,epoch,ordinal,layer)}?;
                                }
                                if return_pool.is_some(){self.record_scope=Some((epoch,ordinal,layer));}
                            }
                            Work::FinishRecord{source,weights}=>{
                                let operand=operand.as_ref().ok_or_else(||error("fixed reduction reached an unprepared payload actor"))?;
                                let start=profiling.then(std::time::Instant::now);
                                self.pending=Some(if let Some(pool)=&return_pool {
                                    let (epoch,ordinal,layer)=self.record_scope.take().ok_or_else(||error("fixed output has no actual staged record scope"))?;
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
                                let output=self.pending.as_mut().expect("installed fixed owned output");
                                elementwise::narrow_f64_f32_device(&stream,&target,output,HIDDEN).map_err(|e|error(&e.to_string()))?;
                                phases[1]=host_elapsed(math_start);let finite_start=profiling.then(std::time::Instant::now);
                                finite::check_f32(&stream,output,HIDDEN,&mut self.flag,&complete).map_err(|e|error(&e.to_string()))?;phases[2]=host_elapsed(finite_start);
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
                                    &mut self.flag,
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
                                self.pending = Some(DeviceBuf::alloc(rows * HIDDEN * 4)?);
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
                                let output = self.pending.as_mut().expect("installed owned output");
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
                                    &mut self.flag,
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
                let published=match self.pending.as_ref(){Some(output)=>unsafe{output.publish_return_frame_after_drain()}.map_err(|e|error(&e.to_string())),None=>Ok(())};
                let result=result.and(published);
                phases[3]=host_elapsed(drain_start);
                if profiling&&result.is_ok(){if let Some(counters)=&host_counters{
                    counters[owner][0].fetch_add(1,std::sync::atomic::Ordering::Relaxed);
                    for (index,value) in phases.iter().enumerate(){counters[owner][index+1].fetch_add(*value,std::sync::atomic::Ordering::Relaxed);}
                }}
                match result {
                    Ok(()) => Ok(self.pending.take()),
                    Err(error) => {
                        self.poisoned=true;drop(self.pending.take());
                        Err(error)
                    }
                }
    }
    pub(crate) fn flag(&self)->&DeviceBuf{&self.flag}
    pub(crate) fn stream(&self)->&Rc<Stream>{&self.stream}
    pub(crate) fn poison(&mut self){self.poisoned=true;}
}

impl State {
    /// Capture exactly the original zero, eight ordered FP64 terms and narrow.
    ///
    /// # Safety
    /// The actual Root R owns all complete source/weight/result spans and this
    /// real payload state until every source and root reader has retired.
    pub(crate) unsafe fn capture_finish(&mut self,source:&DeviceBuf,weights:&DeviceBuf,output:&mut DeviceBuf)->Result<()> {
        if self.poisoned||self.pending.is_some()||!mimo26f_kernels::CaptureGuard::active()
            ||source.device()!=self.owner as i32||weights.device()!=self.owner as i32||output.device()!=self.owner as i32
            ||source.bytes()<8*HIDDEN*4||weights.bytes()<32||output.bytes()!=HIDDEN*4
            ||!source.owns_device_storage()||!weights.owns_device_storage()||!output.owns_device_storage(){return Err(error("captured local finish lost a real fixed source owner or scope"));}
        let stream=Rc::clone(&self.stream);let acc=&self.acc;let source=source.ptr()as usize;let weights=weights.ptr()as usize;
        let operand=self.operand.as_ref().ok_or_else(||error("captured finish has no original GPU weight operand"))?;
                                let mut target=DeviceBuf::from_dev_ptr(acc.ptr() as *mut _,HIDDEN*8);
                                let weights=DeviceBuf::from_dev_ptr(weights as *mut _,32);
                                elementwise::fill_f32_device(&stream,&mut target,0.0,HIDDEN*2).map_err(|e|error(&e.to_string()))?;
                                for slot in 0..8 {
                                    let value=DeviceBuf::from_dev_ptr((source+slot*HIDDEN*4) as *mut _,HIDDEN*4);
                                    // The original slot order and source-only FTZ are
                                    // retained; no CPU reads or uploads of weights.
                                    unsafe{operand.accumulate(&stream,&mut target,&value,&weights,slot as u32)}?;
                                }
                                elementwise::narrow_f64_f32_device(&stream,&target,output,HIDDEN).map_err(|e|error(&e.to_string()))?;

        unsafe{finite::enqueue_f32(&stream,output,HIDDEN,&mut self.flag)}.map_err(|e|error(&e.to_string()))?;Ok(())
    }
    /// # Safety
    /// All original graph statuses have completed and this caller owns the
    /// original real stream; the enclosing Root drains again on Err and panic.
    pub(crate) unsafe fn observe_after_drain(&self)->Result<()> {
        unsafe{finite::observe_f32_after_drain(&self.flag)}.map_err(|e|error(&e.to_string()))
    }
    /// Publish only after all eight actual actors voted completion in this Work.
    pub(crate) fn publish(&mut self,permit:crate::r4_local_transaction::Permit,source:&DeviceBuf)->Result<Option<DeviceBuf>>{
        let proof=permit.completed();
        if self.poisoned||self.pending.is_some()||proof.rank()!=self.owner as u8||!proof.on_original_thread()
            ||!Rc::ptr_eq(proof.stream(),&self.stream)||mimo26f_kernels::current_device_index()!=self.owner as i32
            ||mimo26f_kernels::host::driver_context_identity()?!=proof.context(){return Err(error("local publication lacks its original actual producer completion"));}
        let raw=proof.scope().bytes();let expected=(u64::from_le_bytes(raw[..8].try_into().expect("scope epoch")),u32::from_le_bytes(raw[8..12].try_into().expect("scope ordinal")),proof.scope().layer());
        if self.record_scope!=Some(expected){return Err(error("local output has no matching actual staged record scope"));}
        if !permit.active(){self.record_scope=None;return Ok(None);}
        if !source.owns_device_storage()||source.device()!=self.owner as i32||source.bytes()!=HIDDEN*4{return Err(error("local fixed result has no actual owning arena span"));}
        let pool=self.return_pool.as_ref().ok_or_else(||error("local output requires its original actual return pool"))?;
        self.pending=Some(pool.checkout(&self.stream,expected.0,expected.1,expected.2)?);self.record_scope=None;
        let result=(||->Result<()>{
            let output=self.pending.as_mut().expect("actual pending return frame");
            unsafe{d2d_async(&self.stream,output.ptr_mut(),source.ptr(),HIDDEN*4)}?;Ok(())
        })();
        if self.complete.record(&self.stream).and_then(|_|self.complete.sync()).is_err(){eprintln!("local-payload: final real frame copy completion unknown; abort with all actual owners live");std::process::abort();}
        let result=result.and_then(|_|unsafe{self.pending.as_ref().expect("retained actual output").publish_return_frame_after_drain()}.map_err(Error::from));
        match result{Ok(())=>Ok(self.pending.take()),Err(e)=>{self.poisoned=true;drop(self.pending.take());Err(e)}}
    }
}

impl State{
    pub(crate) fn observe_completed_control(&self,value:u32)->Result<()>{
        finite::observe_completed_control(value).map_err(|e|error(&e.to_string()))
    }
}
