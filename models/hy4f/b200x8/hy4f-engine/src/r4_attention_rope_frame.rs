//! TRT named byte backing and reserved typed views, with actual Rust reader leases.
use crate::{Error,Result};
use crate::r3_workspace::{ReservedRole,Workspace};
use hy4f_kernels::{DeviceBuf,Stream};
use std::sync::{Arc,Mutex,Weak};

pub(crate) const SOURCE_BYTES:usize=8<<20;
const GUARD:usize=256;
const ROW:usize=64*4;
const STEP_ROW:usize=64*ROW;
const SIZES:[usize;8]=[128*STEP_ROW,128*STEP_ROW,STEP_ROW,STEP_ROW,6144*4,6144*4,crate::hy4f_contract::VOCAB*4,128*4];
const FLAG:&str="HY4F_R4_ATTENTION_ROPE_FRAME";

fn error(what:&str)->Error {Error::new(format!("attention RoPE frame: {what}"))}
fn kernel(e:hy4f_kernels::Error)->Error {error(&e.to_string())}
fn fatal(what:&str)->! {eprintln!("attention RoPE frame {what}; abort with actual owners alive");std::process::abort()}
fn mode(value:Option<&str>)->Result<bool> {match value {None|Some("0")=>Ok(false),Some("1")=>Ok(true),_=>Err(error("flag must be 0 or 1"))}}
pub(crate) fn requested()->Result<bool> {match std::env::var(FLAG) {Ok(s)=>mode(Some(&s)),Err(std::env::VarError::NotPresent)=>mode(None),Err(_)=>Err(error("flag must be Unicode 0 or 1"))}}

pub(crate) struct Admission {
    pub params:bool,pub frames:bool,pub events:bool,pub history:bool,pub route:bool,pub short:bool,pub trunk:bool,
    pub rows:u32,pub max_tokens:u32,pub hidden:u32,pub heads:u32,pub qk:u32,pub rope:u32,pub index_topk:u32,
}
pub(crate) fn admit(c:&Admission)->Result<()> {
    if !(c.params&&c.frames&&c.events&&c.history&&c.route&&c.short&&c.trunk)
        || !matches!(c.rows,3|32|64) || (c.max_tokens,c.hidden,c.heads,c.qk,c.rope)!=(128,6144,64,256,64)
        || c.index_topk<128 {return Err(error("qualified fixed-owner metadata geometry required"));}
    Ok(())
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Layout {offsets:[usize;8],total:usize}
impl Layout {
    fn new(source:usize)->Result<Self> {
        if source!=SOURCE_BYTES {return Err(error("original keys allocation extent changed"));}
        let mut offsets=[0;8];let mut end=0usize;
        for (i,size) in SIZES.into_iter().enumerate() {
            offsets[i]=end.checked_add(GUARD).ok_or_else(||error("layout overflow"))?;
            end=offsets[i].checked_add(size).and_then(|n|n.checked_add(GUARD)).ok_or_else(||error("layout overflow"))?;
        }
        if end>source || offsets.iter().any(|n|n%256!=0) {return Err(error("layout does not fit actual reserved backing"));}
        Ok(Self{offsets,total:end})
    }
    fn source_row(&self,field:usize,position:u32)->Result<usize> {
        if field>1 || position>=128 {return Err(error("cold table field or position refused"));}
        Ok(self.offsets[field]+position as usize*STEP_ROW)
    }
    fn cold_image(&self,cos:&[u8],sin:&[u8])->Result<Vec<u8>> {
        if cos.len()!=128*ROW || sin.len()!=128*ROW {return Err(error("original complete RoPE table extent refused"));}
        let mut image=vec![0xa5;SOURCE_BYTES];
        for (field,source) in [cos,sin].into_iter().enumerate() {
            for position in 0..128 {
                let start=self.source_row(field,position as u32)?;
                for head in 0..64 {image[start+head*ROW..start+(head+1)*ROW].copy_from_slice(&source[position*ROW..(position+1)*ROW]);}
            }
        }
        Ok(image)
    }
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Scope {owner:i32,forward:u64,position:u32,layer:u16}
#[derive(Clone,Debug,Default,PartialEq,Eq)]
struct State {
    forward:u64,position:u32,last_layer:Option<u16>,borrow_id:u64,reader_id:u64,borrowed:u8,
    pending:bool,poisoned:bool,stages:u64,waits:u64,calls:u64,records:u64,drops:u64,
}
impl State {
    fn plan(&self,owner:i32,s:Scope)->Result<(u64,bool)> {
        if self.poisoned || self.borrowed!=0 || s.owner!=owner || !(0..8).contains(&owner)
            || s.forward==0 || s.position>=128 || s.layer>=78 {return Err(error("foreign, invalid or still-borrowed scope"));}
        if self.records==u64::MAX || self.calls==u64::MAX || self.stages==u64::MAX
            || self.waits==u64::MAX || self.drops>u64::MAX-2 {return Err(error("scope counters would overflow"));}
        let stage=s.forward!=self.forward;
        if stage {
            if s.forward<=self.forward || s.layer!=0 || (self.forward!=0&&self.last_layer!=Some(77)) {
                return Err(error("new forward must follow all actual layers of the prior step"));
            }
        } else if s.position!=self.position || self.last_layer.and_then(|n|n.checked_add(1))!=Some(s.layer) {
            return Err(error("duplicate, skipped or foreign layer/position"));
        }
        Ok((self.borrow_id.checked_add(1).ok_or_else(||error("borrow generation overflow"))?,stage))
    }
    fn accept(&mut self,s:Scope,id:u64,stage:bool) {
        self.forward=s.forward;self.position=s.position;self.last_layer=Some(s.layer);self.borrow_id=id;self.borrowed=2;
        if stage {self.stages+=1;}
    }
    fn recorded(&mut self,id:u64)->Result<()> {
        if id!=self.borrow_id || self.borrowed!=2 || self.reader_id==id {return Err(error("reader record does not bind the actual two views"));}
        self.reader_id=id;self.pending=true;self.records+=1;Ok(())
    }
    fn release(&mut self,id:u64)->Result<()> {
        if id!=self.borrow_id || self.reader_id!=id || self.borrowed==0 {return Err(error("stale or unrecorded actual view Drop"));}
        self.borrowed-=1;self.drops+=1;Ok(())
    }
}

struct Root {role:ReservedRole,layout:Layout,state:Mutex<State>,source_fingerprints:[u64;2],index:Mutex<static_index::State>,head:Mutex<fixed_head::State>}
struct Reader {root:Arc<Root>,id:u64}
impl Drop for Reader {
    fn drop(&mut self) {
        if !self.root.role.on_owner_thread() {fatal("physical view dropped on a foreign thread");}
        let mut state=self.root.state.lock().unwrap_or_else(|_|fatal("reader state poisoned"));
        if state.release(self.id).is_err() {fatal("stale/unrecorded physical view returned credit");}
    }
}
impl Drop for Root {
    fn drop(&mut self) {
        if self.state.lock().unwrap_or_else(|_|fatal("retirement state poisoned")).borrowed!=0 {fatal("retirement with actual views alive");}
        if self.index.lock().unwrap_or_else(|_|fatal("static index retirement state poisoned")).live()!=0 {fatal("retirement with actual immutable index views alive");}
        if self.head.lock().unwrap_or_else(|_|fatal("fixed head retirement state poisoned")).live()!=0 {fatal("retirement with actual fixed head views alive");}
        // ReservedRole performs the final actual stream drain before returning the Slot.
    }
}
// Only the actual DeviceBuf parents keep Root alive. This weak control reference
// cannot mask a missing retained allocation or stream owner in qualification.
struct Pair {cos:DeviceBuf,sin:DeviceBuf,root:Weak<Root>,id:u64}
impl Pair {
    fn record(&self,stream:&Stream,success:bool) {
        let root=self.root.upgrade().unwrap_or_else(||fatal("physical view lost its real root"));
        if root.role.record(stream).is_err() {fatal("actual final-reader record failed");}
        let mut state=root.state.lock().unwrap_or_else(|_|fatal("record state poisoned"));
        if state.recorded(self.id).is_err() {fatal("actual reader record scope mismatch");}
        if success {state.calls+=1;}else{state.poisoned=true;}
        if state.borrowed!=2 {fatal("record returned credit before actual view Drop");}
    }
    fn finish(self) {
        let root=self.root.upgrade().unwrap_or_else(||fatal("physical pair lost its real root"));
        drop(self.cos);
        if root.state.lock().unwrap_or_else(|_|fatal("first Drop state poisoned")).borrowed!=1 {fatal("first physical Drop did not retain the other view");}
        drop(self.sin);
        if root.state.lock().unwrap_or_else(|_|fatal("final Drop state poisoned")).borrowed!=0 {fatal("last physical Drop failed to return credit");}
    }
}
pub(crate) struct Frame {root:Arc<Root>}
fn fingerprint(raw:&[u8])->u64 {raw.iter().fold(0xcbf29ce484222325u64,|h,b|(h^u64::from(*b)).wrapping_mul(0x100000001b3))}

impl Frame {
    pub(crate) fn new(pool:&Workspace,stream:Arc<Mutex<Stream>>,cos:&DeviceBuf,sin:&DeviceBuf)->Result<Self> {
        if hy4f_kernels::is_stub_build() {return Err(error("real GPU backing required"));}
        for source in [cos,sin] {
            if source.bytes()<128*ROW || source.is_pinned() || !source.owns_device_storage() {
                return Err(error("actual original device RoPE table owner required"));
            }
        }
        let role=pool.claim_attention_keys(stream)?;
        if cos.device()!=role.device() || sin.device()!=role.device() {return Err(error("cold source has a foreign device"));}
        let layout=Layout::new(role.bytes())?;
        let mut c=vec![0;128*ROW];let mut s=vec![0;128*ROW];
        if cos.read(0,&mut c).is_err() || sin.read(0,&mut s).is_err() {fatal("cold source read completion unknown");}
        let index=static_index::State::new(static_index::requested()?);
        let head=fixed_head::State::new(fixed_head::requested()?);
        if head.enabled&&!index.enabled {return Err(error("fixed head requires immutable index backing"));}
        let mut image=layout.cold_image(&c,&s)?;static_index::initialize(&mut image,layout.offsets[7],index.enabled)?;role.write_cold(&image)?;
        Ok(Self{root:Arc::new(Root{role,layout,state:Mutex::new(State::default()),source_fingerprints:[fingerprint(&c),fingerprint(&s)],index:Mutex::new(index),head:Mutex::new(head)})})
    }

    fn lease_pair(&self,stream:&Stream,scope:Scope)->Result<Pair> {
        let root=&self.root;let owner=scope.owner;let position=scope.position;
        if owner!=root.role.device() {return Err(error("foreign view owner"));}
        root.role.check(stream)?;
        let cos_pointer=root.role.span(root.layout.offsets[2],STEP_ROW)?;
        let sin_pointer=root.role.span(root.layout.offsets[3],STEP_ROW)?;
        let id={
            let mut state=root.state.lock().map_err(|_|error("scope state poisoned"))?;
            let (id,stage)=state.plan(root.role.device(),scope)?;
            if stage {
                if state.pending {root.role.wait(stream)?;state.waits+=1;}
                for field in 0..2 {
                    let source=root.role.span(root.layout.source_row(field,position)?,STEP_ROW)?;
                    let target=root.role.span(root.layout.offsets[field+2],STEP_ROW)?;
                    // The actual reserved parent and stream remain retained by Root.
                    if let Err(e)=unsafe{hy4f_kernels::d2d_async(stream,target,source,STEP_ROW)} {
                        state.poisoned=true;return Err(kernel(e));
                    }
                }
            }
            state.accept(scope,id,stage);id
        };
        let cos_owner=Arc::new(Reader{root:Arc::clone(root),id});
        let sin_owner=Arc::new(Reader{root:Arc::clone(root),id});
        // Both exact disjoint spans retain real Slot/Stream owners through their tokens.
        let cos=unsafe{DeviceBuf::from_retained_owner(cos_pointer,STEP_ROW,owner,cos_owner)};
        let sin=unsafe{DeviceBuf::from_retained_owner(sin_pointer,STEP_ROW,owner,sin_owner)};
        Ok(Pair{cos,sin,root:Arc::downgrade(root),id})
    }

    /// # Safety
    /// Queue every callback reader on this actual retained stream, keep all other
    /// GPU owners outside the callback, and never retain the provided raw pointers.
    pub(crate) unsafe fn with_rope<T>(&self,stream:&Stream,owner:i32,forward:u64,position:u32,layer:u16,
        callback:impl FnOnce(&DeviceBuf,&DeviceBuf)->Result<T>)->Result<T> {
        let pair=self.lease_pair(stream,Scope{owner,forward,position,layer})?;
        let body=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||callback(&pair.cos,&pair.sin)));
        pair.record(stream,matches!(&body,Ok(Ok(_))));
        pair.finish();
        match body {Ok(result)=>result,Err(payload)=>std::panic::resume_unwind(payload)}
    }

    pub(crate) fn metrics(&self)->serde_json::Value {
        let s=self.root.state.lock().unwrap_or_else(|_|fatal("metrics state poisoned"));
        serde_json::json!({"enabled":true,"phase":if self.fixed_head_enabled(){"rope, immutable all-selected index, and fixed head regions"}else if self.static_index_enabled(){"rope and immutable all-selected index; head regions inactive"}else{"rope-only; head/index regions inactive"},
            "source":self.root.role.metrics(),"layout_bytes":self.root.layout.total,
            "new_standalone_device_bytes":0,"new_pinned_bytes":0,"stages":s.stages,"d2d_copies":2*s.stages,
            "d2d_bytes":2*STEP_ROW as u64*s.stages,"calls":s.calls,"reader_records":s.records,
            "actual_view_drops":s.drops,"live_views":s.borrowed,"producer_gpu_waits":s.waits,
            "reader_event_recorded":s.pending,"poisoned":s.poisoned,"last_forward":s.forward,
            "last_position":s.position,"last_layer":s.last_layer,"source_fnv64":self.root.source_fingerprints,
            "explicit_frame_host_bytes":std::mem::size_of::<Root>()+std::mem::size_of::<Self>()+2*std::mem::size_of::<Reader>(),
            "retained_parent_field_bytes_per_device_buffer":std::mem::size_of::<Option<Arc<dyn std::any::Any+Send+Sync+std::panic::RefUnwindSafe>>>()})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn admission()->Admission {Admission{params:true,frames:true,events:true,history:true,route:true,short:true,trunk:true,rows:3,max_tokens:128,hidden:6144,heads:64,qk:256,rope:64,index_topk:2048}}
    #[test]
    fn flag_and_exact_original_geometry_are_closed() {
        assert!(!mode(None).unwrap());assert!(!mode(Some("0")).unwrap());assert!(mode(Some("1")).unwrap());
        for value in ["","true","2"," 1","+1"] {assert!(mode(Some(value)).is_err());}
        for rows in [3,32,64] {let mut a=admission();a.rows=rows;admit(&a).unwrap();}
        for i in 0..15 {let mut a=admission();match i {0=>a.params=false,1=>a.frames=false,2=>a.events=false,3=>a.history=false,4=>a.route=false,5=>a.short=false,6=>a.trunk=false,7=>a.rows=1,8=>a.max_tokens=129,9=>a.hidden=6143,10=>a.heads=63,11=>a.qk=192,12=>a.rope=63,13=>a.index_topk=127,_=>a.rows=128};assert!(admit(&a).is_err());}
    }
    #[test]
    fn eight_fields_and_all_guards_fit_the_original_allocation_without_aliasing() {
        // 4,764,160 bytes with Hy4f's 120,832-row vocabulary (the source line's 154,880 rows needed 4,900,352).
        let l=Layout::new(SOURCE_BYTES).unwrap();assert_eq!(l.total,4764160);
        for i in 0..8 {assert_eq!(l.offsets[i]%256,0);assert!(l.offsets[i]>=GUARD);assert!(l.offsets[i]+SIZES[i]+GUARD<=SOURCE_BYTES);if i>0{assert!(l.offsets[i]>=l.offsets[i-1]+SIZES[i-1]+2*GUARD);}}
        for n in [0,SOURCE_BYTES-1,SOURCE_BYTES+1,usize::MAX] {assert!(Layout::new(n).is_err());}
        for (f,p) in [(2,0),(0,128),(1,u32::MAX)] {assert!(l.source_row(f,p).is_err());}
    }
    #[test]
    fn complete_cold_bytes_preserve_all_positions_heads_guards_and_inactive_regions() {
        let l=Layout::new(SOURCE_BYTES).unwrap();let c:Vec<u8>=(0..128*ROW).map(|i|(i.wrapping_mul(97)^i>>3) as u8).collect();let s:Vec<u8>=c.iter().map(|b|b^0x96).collect();
        let image=l.cold_image(&c,&s).unwrap();assert_eq!(image.len(),SOURCE_BYTES);
        for (field,source) in [&c,&s].into_iter().enumerate() {for p in 0..128 {let start=l.source_row(field,p as u32).unwrap();for h in 0..64 {assert_eq!(&image[start+h*ROW..start+(h+1)*ROW],&source[p*ROW..(p+1)*ROW]);}}}
        for i in 0..8 {assert!(image[l.offsets[i]-GUARD..l.offsets[i]].iter().all(|b|*b==0xa5));assert!(image[l.offsets[i]+SIZES[i]..l.offsets[i]+SIZES[i]+GUARD].iter().all(|b|*b==0xa5));}
        for i in 2..8 {assert!(image[l.offsets[i]..l.offsets[i]+SIZES[i]].iter().all(|b|*b==0xa5));}
        assert!(image[l.total..].iter().all(|b|*b==0xa5));assert!(l.cold_image(&c[..c.len()-1],&s).is_err());
    }
    #[test]
    fn every_actual_layer_requires_record_and_both_real_drops_before_reuse() {
        for owner in 0..8 {for rows in [3,32,64] {
            let mut state=State::default();
            for request in 0..3 {for step in 1..16 {for layer in 0..78 {
                let scope=Scope{owner,forward:request*16+1+step,position:rows+step as u32-1,layer};
                let (id,stage)=state.plan(owner,scope).unwrap();assert_eq!(stage,layer==0);state.accept(scope,id,stage);
                let old=state.clone();assert!(state.plan(owner,scope).is_err());assert_eq!(state,old);
                state.recorded(id).unwrap();assert_eq!(state.borrowed,2);
                state.release(id).unwrap();assert_eq!(state.borrowed,1);assert!(state.plan(owner,scope).is_err());
                state.release(id).unwrap();assert_eq!(state.borrowed,0);assert!(state.pending);state.calls+=1;
            }}}
            assert_eq!(state.stages,45);assert_eq!(state.records,3510);assert_eq!(state.drops,7020);
        }}
    }
    #[test]
    fn malformed_scope_overflow_and_unrecorded_or_duplicate_release_are_refused() {
        let mut state=State::default();let good=Scope{owner:0,forward:2,position:3,layer:0};
        for bad in [Scope{owner:1,..good},Scope{forward:0,..good},Scope{position:128,..good},Scope{layer:1,..good}] {assert!(state.plan(0,bad).is_err());assert_eq!(state,State::default());}
        let (id,stage)=state.plan(0,good).unwrap();state.accept(good,id,stage);let old=state.clone();assert!(state.release(id).is_err());assert_eq!(state,old);
        state.recorded(id).unwrap();assert!(state.recorded(id).is_err());assert!(state.release(id+1).is_err());state.release(id).unwrap();state.release(id).unwrap();assert!(state.release(id).is_err());
        for bad in [good,Scope{position:4,layer:1,..good},Scope{layer:2,..good},Scope{forward:3,..good}] {assert!(state.plan(0,bad).is_err());}
        state.poisoned=true;assert!(state.plan(0,Scope{layer:1,..good}).is_err());
        let overflow=State{borrow_id:u64::MAX,..State::default()};assert!(overflow.plan(0,good).is_err());
    }
}

#[cfg(all(test, target_os = "linux", hy4f_internal))]
#[path="r4_attention_rope_frame_device_tests.rs"]
mod device_tests;

#[path="r4_attention_static_index.rs"]
pub(crate) mod static_index;

#[path="r4_fixed_head_frame.rs"]
pub(crate) mod fixed_head;

/// Physical graph parents retain the actual reserved Slot and compute stream.
/// They do not issue, return or replace any original logical reader credit.
pub(crate) struct LayerGraphBacking {
    pub cos:DeviceBuf,pub sin:DeviceBuf,pub indices:DeviceBuf,pub hidden:DeviceBuf,
}
impl Frame {
    /// # Safety
    /// Retire every native graph before dropping these physical parents. Continue
    /// calling the original RoPE/index/head scope APIs for every actual replay.
    pub(crate) unsafe fn layer_graph_backing(&self,stream:&Stream)->Result<LayerGraphBacking> {
        self.root.role.check(stream)?;
        if !self.static_index_enabled() || !self.fixed_head_enabled()
            || self.root.state.lock().map_err(|_|error("cold graph parent state poisoned"))?.borrowed!=0 {
            return Err(error("cold graph parents require the original idle immutable index and fixed head owners"));
        }
        let view=|field:usize,bytes:usize|->Result<DeviceBuf>{
            let pointer=self.root.role.span(self.root.layout.offsets[field],bytes)?;
            Ok(unsafe{DeviceBuf::from_retained_owner(pointer,bytes,self.root.role.device(),Arc::clone(&self.root))})
        };
        Ok(LayerGraphBacking{cos:view(2,STEP_ROW)?,sin:view(3,STEP_ROW)?,indices:view(7,512)?,hidden:view(4,6144*4)?})
    }
}
