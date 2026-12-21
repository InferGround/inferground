//! Test-only observation of real Root faults and retirement, never a release path.
use crate::{Error,Result};
use crate::r4_device_scope::Expected;
use crate::r4_local_control::Root;
use crate::r4_qualified_library::{Identity,Module};
use mimo26f_kernels::{DeviceBuf,Event,Stream};
use serde_json::{json,Value};
use std::ffi::c_void;
use std::io::Write;
use std::path::{Path,PathBuf};
use std::rc::{Rc,Weak};
use std::thread::{self,ThreadId};
use std::time::{Duration,Instant};
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) enum Mode{Gate,Down,Finite,PendingErr,PendingPanic,Missing}
impl Mode{
    pub(crate) fn parse(raw:&str)->Option<Self>{match raw{
        "gate-status"=>Some(Self::Gate),"down-status"=>Some(Self::Down),"post-finite"=>Some(Self::Finite),
        "pending-err"=>Some(Self::PendingErr),"pending-panic"=>Some(Self::PendingPanic),"missing-owner"=>Some(Self::Missing),_=>None,
    }}
}
fn enabled()->bool{std::env::var("IG_MIMO26F_R4_LOCAL_S5_GATE").as_deref()==Ok("2")}
pub(crate) fn integrated() -> bool {
    enabled() && std::env::var("IG_MIMO26F_R4_INTEGRATED_S5").as_deref() == Ok("1")
}

fn matches_scope(scope: Expected, graph: bool) -> bool {
    let raw = scope.bytes();
    let epoch = u64::from_le_bytes(raw[..8].try_into().expect("scope epoch"));
    let ordinal = u32::from_le_bytes(raw[8..12].try_into().expect("scope ordinal"));
    let expected = if graph { (18, 1, 4) } else { (3, 0, 3) };
    (epoch, ordinal, scope.layer()) == expected
}

pub(crate) fn selected(rank:usize,scope:Expected)->Option<Mode>{
    if !enabled() || !matches_scope(scope, integrated()) { return None; }
    let mode=Mode::parse(&std::env::var("IG_MIMO26F_R4_LOCAL_S5_MODE").expect("explicit test-only fault mode")).expect("named test-only fault mode");
    if rank==if mode==Mode::Missing{7}else{0}{Some(mode)}else{None}
}
fn abort(message:&str)->!{eprintln!("LOCAL_S5_MEASUREMENT_UNKNOWN {message}; abort with actual owners live");std::process::abort()}
fn completed<T>(value:mimo26f_kernels::Result<T>)->T{value.unwrap_or_else(|_|abort("actual measured CUDA operation failed"))}
fn directory()->PathBuf{
    assert!(enabled()&&!mimo26f_kernels::is_stub_build());assert!(std::env::var("IG_MIMO26F_RUN_ID").is_ok());
    let path=PathBuf::from(std::env::var("IG_MIMO26F_R4_OUTPUT").expect("actual output directory"));assert!(path.is_absolute()&&path.is_dir());path
}
pub(crate) fn trace(rank:usize,stage:&str,value:Value){
    if !enabled(){return;}
    assert!(rank<8);let line=json!({"rank":rank,"stage":stage,"thread":format!("{:?}",thread::current().id()),"device":mimo26f_kernels::current_device_index(),"context":completed(mimo26f_kernels::host::driver_context_identity()),"value":value});
    write_trace(&format!("actual-owner-{rank}-lifetime.jsonl"), &line);
}

pub(crate) fn trace_attention(rank: i32, stage: &str, value: Value) {
    if !integrated() { return; }
    assert!((0..8).contains(&rank));
    let line = json!({
        "rank": rank, "stage": stage, "thread": format!("{:?}", thread::current().id()),
        "device": mimo26f_kernels::current_device_index(),
        "context": completed(mimo26f_kernels::host::driver_context_identity()),
        "value": value,
    });
    write_trace(&format!("actual-attention-{rank}-lifetime.jsonl"), &line);
}

fn write_trace(name: &str, line: &Value) {
    let path = directory().join(name);
    let mut file=std::fs::OpenOptions::new().append(true).create(true).open(path).expect("actual trace file");
    serde_json::to_writer(&mut file,line).expect("actual trace JSON");file.write_all(b"\n").expect("actual trace line");file.flush().expect("actual trace flush");
}
/// The last Actor field keeps one real strong stream until every earlier field retires.
pub(crate) struct Retirement{rank:usize,stream:Option<Rc<Stream>>,weak:Weak<Stream>,thread:ThreadId,context:usize}
impl Retirement{
    pub(crate) fn cold(rank:usize,stream:&Rc<Stream>)->Option<Self>{
        if !enabled(){return None;}
        let context=completed(mimo26f_kernels::host::driver_context_identity());trace(rank,"actor_registered",json!({"stream":stream.as_raw()as usize,"strong":Rc::strong_count(stream)}));
        Some(Self{rank,stream:Some(Rc::clone(stream)),weak:Rc::downgrade(stream),thread:thread::current().id(),context})
    }
}
impl Drop for Retirement{
    fn drop(&mut self){
        if self.thread!=thread::current().id()||self.rank as i32!=mimo26f_kernels::current_device_index()||self.context!=completed(mimo26f_kernels::host::driver_context_identity()){abort("stream retirement reached a foreign actual owner");}
        let before=self.weak.strong_count();trace(self.rank,"actor_last_stream_owner",json!({"strong":before,"stream":self.stream.as_ref().expect("real stream").as_raw()as usize}));
        if before!=1{abort("actual stream still has an unretired strong owner");}
        drop(self.stream.take());let after=self.weak.strong_count();trace(self.rank,"actor_stream_retired",json!({"strong":after}));
        if after!=0{abort("actual stream remained live after its last measured owner");}
    }
}
const DELAY:Identity=Identity{file:"r4lt-delay-7ec7011ed391528159ed416adc9c54efa8bc8f018636bd753d9916dc17cbf6e3.so",bytes:988344,fnv1a64:0x5d1a21c8cb9239f3};
type DelayCall=unsafe extern "C" fn(*mut c_void,u64)->i32;
struct Pending{module:Module,event:Event,stream:Rc<Stream>,call:DelayCall}
impl Pending{
    fn cold(directory:&Path,stream:&Rc<Stream>)->Result<Self>{
        let module=Module::open(directory,DELAY)?;let call=unsafe{std::mem::transmute::<*mut c_void,DelayCall>(module.symbol(b"mimo26f_r4_probe_delay\0")?)};
        let result=Self{module,event:completed(Event::new_disable_timing()),stream:Rc::clone(stream),call};
        if unsafe{(result.call)(stream.as_raw(),1)}!=0{abort("qualified delay cold load failed");}
        completed(result.event.record(stream));completed(result.event.sync());Ok(result)
    }
    fn enqueue(&self){
        self.module.check_owner().unwrap_or_else(|_|abort("foreign delay module owner"));
        if unsafe{(self.call)(self.stream.as_raw(),750000000)}!=0{abort("qualified delay enqueue failed");}
        completed(self.event.record(&self.stream));if self.event.query_raw()!=600{abort("measured delay was not actually pending");}
    }
    fn require_complete(&self){if !completed(self.event.query()){abort("Root returned before its actual pending event completed");}}
}
#[derive(Debug)]
pub(crate) struct TypedPanic;
pub(crate) fn expected_panic(payload:&(dyn std::any::Any+Send))->bool{payload.is::<TypedPanic>()}
/// Use the ORIGINAL with_idle path and retain delay, event and stream over its unwind.
pub(crate) fn before_stage<R>(root:&mut Root<R>,rank:usize,scope:Expected,stream:&Rc<Stream>,directory:&Path)->Result<()>{
    let raw=scope.bytes();
    if enabled() && matches_scope(scope, integrated()) {
        trace(rank,"fault_transaction_entered",json!({"identity":root.identity()?,"stream":stream.as_raw()as usize,"scope":raw}));
    }
    let Some(mode)=selected(rank,scope)else{return Ok(());};
    if !matches!(mode,Mode::PendingErr|Mode::PendingPanic|Mode::Missing){return Ok(());}
    let pending=Pending::cold(directory,stream)?;let identity=root.identity()?;let started=Instant::now();
    if mode==Mode::Missing{
        pending.enqueue();trace(rank,"missing_owner_held",json!({"identity":identity,"stream":stream.as_raw()as usize,"pending_code":600,"ticket_live":true,"hold_limit_s":90}));
        // The original seven-owner bounded vote must abort first. This is failure only.
        thread::sleep(Duration::from_secs(90));abort("missing-owner injection outlived the original completion deadline");
    }
    let observed=root.observes_completed_snapshot();
    let callback=|_:&mut R|{
        pending.enqueue();trace(rank,"callback_pending",json!({"identity":identity,"pending_code":600,"stream":stream.as_raw()as usize,"mode":format!("{mode:?}")}));
        if mode==Mode::PendingPanic{std::panic::panic_any(TypedPanic);}
        Err::<(),_>(Error::new("explicit test-only Err with actual delay pending"))
    };
    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||unsafe{if observed{root.stage_completed(callback)}else{root.with_idle(callback)}}));
    pending.require_complete();let same_typed=match&result{Err(p)=>expected_panic(&**p),_=>false};
    assert_eq!(same_typed,mode==Mode::PendingPanic);let identity_refused=root.identity().is_err();let launch_refused=root.launch(scope,13).is_err();assert!(identity_refused&&launch_refused);
    trace(rank,"callback_drained_and_poisoned",json!({"pending_complete":true,"typed_panic_preserved":same_typed,"identity_refused":identity_refused,"launch_refused":launch_refused,"elapsed_ns":started.elapsed().as_nanos()as u64,"original_identity":identity}));
    drop(pending);trace(rank,"delay_owners_retired_after_drain",json!({"known_complete":true}));
    match result{Ok(v)=>v,Err(payload)=>std::panic::resume_unwind(payload)}
}
/// # Safety
/// The caller holds the actual owned or Context-borrowed allocation after real drain.
pub(crate) unsafe fn change_completed_word(pointer:*mut c_void,bytes:usize,value:u32,stream:&Rc<Stream>)->Value{
    assert!(enabled()&&!mimo26f_kernels::is_stub_build()&&!mimo26f_kernels::CaptureGuard::active());
    assert!(matches!(bytes,4|16)&&!pointer.is_null()&&pointer as usize%4==0&&!completed(stream.is_capturing()));
    let mut view=DeviceBuf::from_dev_ptr(pointer,bytes);let stage=completed(DeviceBuf::alloc_pinned(bytes));let event=completed(Event::new_disable_timing());
    let read=||{
        completed(mimo26f_kernels::host::d2h_async(&stage,0,&view,0,bytes,stream));completed(event.record(stream));completed(event.sync());stage.host_bytes().expect("pinned actual bytes").to_vec()
    };
    let before=read();assert!(before.iter().all(|b|*b==0));
    completed(mimo26f_kernels::host::h2d_async(&mut view,0,&value.to_le_bytes(),&stage,0,stream));completed(event.record(stream));completed(event.sync());
    completed(mimo26f_kernels::host::d2h_async(&stage,0,&view,0,bytes,stream));completed(event.record(stream));completed(event.sync());let after=stage.host_bytes().expect("pinned actual bytes").to_vec();
    assert_eq!(&after[..4],&value.to_le_bytes());assert_eq!(&after[4..],&before[4..]);
    json!({"pointer":pointer as usize,"bytes":bytes,"before":before,"after":after,"stream":stream.as_raw()as usize,"known_complete":true})
}
#[test]
fn only_explicit_measurement_modes_are_admitted(){
    for name in ["gate-status","down-status","post-finite","pending-err","pending-panic","missing-owner"]{assert!(Mode::parse(name).is_some());}
    for name in ["","reason6","input-nan","all","true","Gate","pending-err "]{assert!(Mode::parse(name).is_none());}
    assert!(expected_panic(&TypedPanic));assert!(!expected_panic(&"unrelated panic"));
}

/// Cold test-only declaration. Actual activation still requires the exact fault scope.
pub(crate) fn snapshot_target(rank:usize)->Option<usize>{
    if !enabled()||rank!=0{return None;}
    match Mode::parse(&std::env::var("IG_MIMO26F_R4_LOCAL_S5_MODE").expect("explicit test-only fault mode")){
        Some(Mode::Gate)=>Some(2),Some(Mode::Down)=>Some(3),Some(Mode::Finite)=>Some(5),_=>None,
    }
}


#[test]
fn integrated_scope_requires_the_first_graph_layer_after_the_healthy_request() {
    for (epoch, ordinal, layer, component, integrated) in [
        (3, 0, 3, true, false),
        (18, 1, 4, false, true),
        (17, 1, 4, false, false),
        (18, 0, 3, false, false),
        (18, 2, 5, false, false),
    ] {
        let scope = Expected::new(epoch, ordinal, layer, 8).unwrap();
        assert_eq!(matches_scope(scope, false), component);
        assert_eq!(matches_scope(scope, true), integrated);
    }
}
