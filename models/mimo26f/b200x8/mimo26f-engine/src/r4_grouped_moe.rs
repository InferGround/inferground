//! Qualified SGLang grouped FP8 adapter, local to one persistent expert actor.
//! The original weight budget contains the reserve; the attention pool is untouched.
use crate::r4_group_plan::{Plan, Projection};
use crate::{Error, Result};
use mimo26f_kernels::{set_device, DeviceBuf, Event, Stream, Fp8ScaleFmt};
use mimo26f_kernels::mimo26f::{act_quant, moe, r4_group_rows};
use std::collections::BTreeSet;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::rc::Rc;

pub(crate) const RESERVE: usize = 8 * 1024 * 1024;
pub(crate) const MATRIX_RESERVE: usize = 16 * 1024 * 1024;
pub(crate) fn reservation(rows: u32) -> Result<usize> {
    match rows {1=>Ok(RESERVE),3=>Ok(MATRIX_RESERVE),_=>Err(error("unqualified matrix reservation"))}
}
pub(crate) fn weight_budget_with_reservation(total: usize, reserve: usize) -> Result<usize> {
    if !expert_graphs::valid_reservation(reserve) {return Err(error("unrecognized expert reservation"));}
    if reserve==0 {return Ok(total);}
    if reserve==RESERVE {return weight_budget(total,true);}
    total.checked_sub(reserve).filter(|&bytes|bytes>0).ok_or_else(|| error("expert budget cannot contain its explicit reserve"))
}
pub(crate) const WIDE_MATRIX_RESERVE:usize=640<<20;
pub(crate) fn bounded_reservation(capacity:u32)->Result<usize> {
    if !(9..=512).contains(&capacity) {return Err(error("explicit wide global capacity must be nine through five hundred twelve tokens"));}
    Ok(WIDE_MATRIX_RESERVE)
}
pub(crate) fn round_bounded(layer:u32,tokens:u32,capacity:u32)->Result<()> {
    bounded_reservation(capacity)?;
    if !(3..78).contains(&layer) || tokens==0 || tokens>capacity {
        return Err(error("bounded grouped round exceeds its fixed global capacity or sparse layer schedule"));
    }
    Ok(())
}
pub(crate) const MAX_ROWS: usize = 64;
const H: usize = 6144;
const I: usize = 2048;
pub(crate) const LIBRARY: &str = "r4hh-grouped-persistent-91c388c367f19e20b1816f56d79419bd1695ef186201edabd3084e41b0a8fc76.so";

fn error(message: impl AsRef<str>) -> Error {Error::new(format!("r4-grouped: {}",message.as_ref()))}
fn kernel<T,E: std::fmt::Display>(value: std::result::Result<T,E>) -> Result<T> {value.map_err(|e|error(e.to_string()))}

pub(crate) fn enabled(value: Option<&str>) -> Result<bool> {
    match value {None|Some("0")=>Ok(false),Some("1")=>Ok(true),_=>Err(error("IG_MIMO26F_R4_CUTLASS_MOE must be 0 or 1"))}
}
pub(crate) fn weight_budget(total: usize, active: bool) -> Result<usize> {
    if !active {return Ok(total);}
    total.checked_sub(RESERVE).filter(|&bytes|bytes>0).ok_or_else(||error("original expert budget cannot contain the grouped reserve"))
}
pub(crate) fn geometry(cards: u32,hidden: u32,inter: u32) -> Result<()> {
    if (cards,hidden,inter)!=(8,H as u32,I as u32) {return Err(error("only fixed EP8 MIMO26F geometry is qualified"));}
    Ok(())
}
pub(crate) fn round(layer: u32,tokens: u32) -> Result<()> {
    if !(3..78).contains(&layer) || !(1..=8).contains(&tokens) {return Err(error("initial grouped path requires a sparse trunk layer and one through eight global tokens"));}
    Ok(())
}

#[derive(Clone, Debug)]
pub(crate) struct Config {pub library: PathBuf}
impl Config {
    pub fn from_env() -> Result<Option<Self>> {
        if !enabled(std::env::var("IG_MIMO26F_R4_CUTLASS_MOE").ok().as_deref())? {return Ok(None);}
        for (key,want) in [("IG_MIMO26F_R3_EXPERT_RESIDENT","1"),("IG_MIMO26F_EP8_CARD_WORKERS","1"),
            ("IG_MIMO26F_R4_DEVICE_MOE","1"),("IG_MIMO26F_EP8_SHARD_COMPARE","0"),
            ("IG_MIMO26F_EP8_BATCHED_GEMM","0"),("IG_MIMO26F_W8A8","1"),("IG_MIMO26F_W8A8_GEMM","1")] {
            if std::env::var(key).as_deref()!=Ok(want) {return Err(error(format!("explicit {key}={want} required")));}
        }
        if !matches!(std::env::var("IG_MIMO26F_R3_LEGACY_PRELOAD").ok().as_deref(),None|Some("0")) {
            return Err(error("legacy preload is incompatible with the unique resident bank"));
        }
        let path=PathBuf::from(std::env::var_os("IG_MIMO26F_R4_CUTLASS_LIBRARY").ok_or_else(||error("qualified library path required"))?);
        Self::path(&path)?;Ok(Some(Self{library:path}))
    }
    fn path(path: &Path) -> Result<()> {
        if !path.is_absolute() || path.file_name().and_then(|s|s.to_str())!=Some(LIBRARY)
            || path.components().any(|c|matches!(c,std::path::Component::ParentDir)) {
            return Err(error("absolute path of the qualified library identity required"));
        }
        Ok(())
    }
}

type Create=unsafe extern "C" fn(i32,i32,i32,*mut c_void,*mut *mut c_void)->i32;
type Prepare=unsafe extern "C" fn(*mut c_void,i32,*const i32,*const *const c_void,*const *const c_void,*const *const f32,*const *const f32,*const *mut c_void)->i32;
type Call=unsafe extern "C" fn(*mut c_void)->i32;
type Bytes=unsafe extern "C" fn(*mut c_void)->usize;
type LastError=unsafe extern "C" fn()->*const c_char;

#[cfg(target_os="linux")]
#[link(name="dl")]
extern "C" {
    fn dlopen(path:*const c_char,flags:i32)->*mut c_void;
    fn dlsym(handle:*mut c_void,name:*const c_char)->*mut c_void;
    fn dlclose(handle:*mut c_void)->i32;
    fn dlerror()->*const c_char;
}
struct Module(NonNull<c_void>);
impl Module {
    #[cfg(target_os="linux")]
    fn open(path:&Path)->Result<Self> {
        Config::path(path)?;
        let metadata=std::fs::symlink_metadata(path).map_err(|e|error(e.to_string()))?;
        if !metadata.file_type().is_file() || metadata.len()!=1465040 {return Err(error("qualified library extent or file type mismatch"));}
        let path=CString::new(path.to_str().ok_or_else(||error("library path must be UTF-8"))?).map_err(|_|error("NUL in library path"))?;
        // RTLD_NOW | RTLD_LOCAL: model-local C ABI, no global CUTLASS symbols.
        NonNull::new(unsafe{dlopen(path.as_ptr(),2)}).map(Self).ok_or_else(||error(Self::diagnostic()))
    }
    #[cfg(not(target_os="linux"))]
    fn open(_path:&Path)->Result<Self> {Err(error("qualified backend requires Linux"))}
    #[cfg(target_os="linux")]
    fn diagnostic()->String {
        let raw=unsafe{dlerror()};if raw.is_null(){"dynamic library operation failed".into()}else{unsafe{CStr::from_ptr(raw)}.to_string_lossy().into_owned()}
    }
    #[cfg(target_os="linux")]
    fn symbol(&self,name:&'static [u8])->Result<*mut c_void> {
        let name=CStr::from_bytes_with_nul(name).map_err(|_|error("invalid static symbol name"))?;
        unsafe{dlerror();}
        NonNull::new(unsafe{dlsym(self.0.as_ptr(),name.as_ptr())}).map(NonNull::as_ptr).ok_or_else(||error(Self::diagnostic()))
    }
    #[cfg(not(target_os="linux"))]
    fn symbol(&self,_name:&'static [u8])->Result<*mut c_void> {Err(error("dynamic symbols require Linux"))}
}
impl Drop for Module {
    fn drop(&mut self) {
        #[cfg(target_os="linux")]
        if unsafe{dlclose(self.0.as_ptr())}!=0 {eprintln!("r4-grouped: drained module could not be unloaded");}
    }
}
struct Library {
    _module:Module,create:Create,prepare:Prepare,enqueue:Call,finish:Call,destroy:Call,
    device_bytes:Bytes,pinned_bytes:Bytes,last_error:LastError,
}
impl Library {
    fn open(path:&Path)->Result<Rc<Self>> {
        let module=Module::open(path)?;
        macro_rules! symbol {($name:literal,$ty:ty)=>{unsafe{std::mem::transmute::<*mut c_void,$ty>(module.symbol(concat!($name,"\0").as_bytes())?)}}}
        let create=symbol!("mimo26f_r4_persistent_create",Create);
        let prepare=symbol!("mimo26f_r4_persistent_prepare",Prepare);
        let enqueue=symbol!("mimo26f_r4_persistent_enqueue",Call);
        let finish=symbol!("mimo26f_r4_persistent_finish",Call);
        let destroy=symbol!("mimo26f_r4_persistent_destroy",Call);
        let device_bytes=symbol!("mimo26f_r4_persistent_device_bytes",Bytes);
        let pinned_bytes=symbol!("mimo26f_r4_persistent_pinned_bytes",Bytes);
        let last_error=symbol!("mimo26f_r4_error",LastError);
        Ok(Rc::new(Self{_module:module,create,prepare,enqueue,finish,destroy,device_bytes,pinned_bytes,last_error}))
    }
    fn failure(&self)->Error {
        let raw=unsafe{(self.last_error)()};
        error(if raw.is_null(){"qualified C ABI returned an error".into()}else{unsafe{CStr::from_ptr(raw)}.to_string_lossy().into_owned()})
    }
    fn check(&self,status:i32)->Result<()> {if status==0{Ok(())}else{Err(self.failure())}}
}

struct Problem {rows:i32,a:*const c_void,b:*const c_void,sa:*const f32,sb:*const f32,d:*mut c_void}
struct Context {raw:NonNull<c_void>,library:Rc<Library>,_stream:Rc<Stream>,owner:i32}
impl Context {
    fn new(library:Rc<Library>,stream:Rc<Stream>,owner:i32,groups:i32,n:i32,k:i32)->Result<Self> {
        let mut raw=std::ptr::null_mut();library.check(unsafe{(library.create)(groups,n,k,stream.as_raw(),&mut raw)})?;
        let raw=NonNull::new(raw).ok_or_else(||error("qualified create returned a null context"))?;
        Ok(Self{raw,library,_stream:stream,owner})
    }
    // The actor-local round guard keeps every referenced allocation live and
    // drains the bound stream on all exits. C++ copies host tables into its own
    // persistent pinned slots before enqueue; these temporary arrays may leave.
    unsafe fn enqueue(&mut self,problems:&[Problem])->Result<()> {
        let rows:Vec<_>=problems.iter().map(|p|p.rows).collect();
        let a:Vec<_>=problems.iter().map(|p|p.a).collect();let b:Vec<_>=problems.iter().map(|p|p.b).collect();
        let sa:Vec<_>=problems.iter().map(|p|p.sa).collect();let sb:Vec<_>=problems.iter().map(|p|p.sb).collect();
        let d:Vec<_>=problems.iter().map(|p|p.d).collect();
        self.library.check(unsafe{(self.library.prepare)(self.raw.as_ptr(),problems.len() as i32,rows.as_ptr(),a.as_ptr(),b.as_ptr(),sa.as_ptr(),sb.as_ptr(),d.as_ptr())})?;
        self.library.check(unsafe{(self.library.enqueue)(self.raw.as_ptr())})
    }
    fn finish(&mut self) {
        if unsafe{(self.library.finish)(self.raw.as_ptr())}!=0 {
            eprintln!("r4-grouped: context fence failed: {}; aborting with live storage",self.library.failure());std::process::abort();
        }
    }
    fn bytes(&self)->(usize,usize) {unsafe{((self.library.device_bytes)(self.raw.as_ptr()),(self.library.pinned_bytes)(self.raw.as_ptr()))}}
}
impl Drop for Context {
    fn drop(&mut self) {
        if set_device(self.owner).is_err() || unsafe{(self.library.destroy)(self.raw.as_ptr())}!=0 {
            eprintln!("r4-grouped: context destruction could not prove a complete drain");std::process::abort();
        }
    }
}

pub(crate) struct ExpertWeights {pub expert:u16,pub tensors:[DeviceBuf;6]}
struct Scratch {packed:DeviceBuf,gu:DeviceBuf,act:DeviceBuf,down:DeviceBuf,gu_bf16:DeviceBuf,down_bf16:DeviceBuf,q:DeviceBuf,scale:DeviceBuf,aq:DeviceBuf,ascale:DeviceBuf}
impl Scratch {
    fn sizes()->[usize;10] {[MAX_ROWS*H*4,MAX_ROWS*I*8,MAX_ROWS*I*4,MAX_ROWS*H*4,MAX_ROWS*I*4,MAX_ROWS*H*2,MAX_ROWS*H,MAX_ROWS*(H/128)*4,MAX_ROWS*I,MAX_ROWS*(I/128)*4]}
    fn new()->Result<Self> {
        let s=Self::sizes();Ok(Self{packed:kernel(DeviceBuf::alloc(s[0]))?,gu:kernel(DeviceBuf::alloc(s[1]))?,act:kernel(DeviceBuf::alloc(s[2]))?,down:kernel(DeviceBuf::alloc(s[3]))?,gu_bf16:kernel(DeviceBuf::alloc(s[4]))?,down_bf16:kernel(DeviceBuf::alloc(s[5]))?,q:kernel(DeviceBuf::alloc(s[6]))?,scale:kernel(DeviceBuf::alloc(s[7]))?,aq:kernel(DeviceBuf::alloc(s[8]))?,ascale:kernel(DeviceBuf::alloc(s[9]))?})
    }
}
#[derive(Clone,Copy,Debug,Default)]
pub(crate) struct Stats {pub device_bytes:usize,pub pinned_bytes:usize,pub rounds:u64,pub grouped_launches:u64,pub logical_projections:u64,pub quantisers:u64,pub graph_captures:u64,pub graph_replays:u64,pub graph_key_checks:u64,pub graph_device_bytes:usize,pub graph_host_bytes:usize,pub graph_topology:[usize;3],pub host_submit_ns:u64,pub host_finish_ns:u64}
struct RoundGuard<'a> {stream:&'a Stream,done:&'a Event,owner:i32,armed:bool}
impl Drop for RoundGuard<'_> {
    fn drop(&mut self) {
        if self.armed && set_device(self.owner).and_then(|_|self.done.record(self.stream)).and_then(|_|self.done.sync()).is_err() {
            eprintln!("r4-grouped: failure round drain failed; aborting to protect borrowed GPU storage");std::process::abort();
        }
    }
}
pub(crate) struct Backend {device_route:Option<device_expert::DeviceRoute>,gu:Context,down:Context,map:r4_group_rows::RowMap,scratch:Scratch,done:Event,stream:Rc<Stream>,owner:i32,stats:Stats,poisoned:bool,host_profile:bool}
fn view(buffer:&DeviceBuf,offset:usize,bytes:usize)->DeviceBuf {DeviceBuf::from_dev_ptr(buffer.ptr_at(offset) as *mut c_void,bytes)}
impl Backend {
    pub fn new(owner:u8,config:&Config)->Result<Self> {
        if mimo26f_kernels::is_stub_build(){return Err(error("CUDA build required"));}
        kernel(set_device(owner as i32))?;
        let library=Library::open(&config.library)?;let stream=Rc::new(kernel(Stream::new_nonblocking())?);
        let gu=Context::new(Rc::clone(&library),Rc::clone(&stream),owner as i32,64,I as i32,H as i32)?;
        let down=Context::new(library,Rc::clone(&stream),owner as i32,32,H as i32,I as i32)?;
        let map=kernel(r4_group_rows::RowMap::new(MAX_ROWS))?;let scratch=Scratch::new()?;let done=kernel(Event::new_disable_timing())?;
        let (gd,gp)=gu.bytes();let (dd,dp)=down.bytes();
        let device_bytes=[map.bytes(),gd,dd].into_iter().try_fold(Scratch::sizes().iter().sum::<usize>(),|sum,bytes|sum.checked_add(bytes)).ok_or_else(||error("device byte ledger overflow"))?;let pinned_bytes=gp.checked_add(dp).ok_or_else(||error("pinned byte ledger overflow"))?;
        let dense = crate::r4_dense::enabled(std::env::var("IG_MIMO26F_R4_CUTLASS_DENSE").ok().as_deref())?;
        let limit = if dense {crate::r4_dense::GROUPED_LIMIT} else {RESERVE};
        if device_bytes.checked_add(pinned_bytes).is_none_or(|n|n>limit) {return Err(error(if dense {"queried buffers exceed the original-budget partition"} else {"queried buffers exceed the original-budget reserve"}));}
        Ok(Self{device_route:None,gu,down,map,scratch,done,stream,owner:owner as i32,stats:Stats{device_bytes,pinned_bytes,..Stats::default()},poisoned:false,host_profile:expert_graphs::host_profile_requested()?})
    }
    pub fn stats(&self)->Stats {
        let mut stats=self.stats;
        if let Some(route)=&self.device_route {if let Some(metrics)=route.graph_metrics() {
            stats.graph_captures=metrics.captures;stats.graph_replays=metrics.replays;
            stats.graph_key_checks=metrics.key_checks;stats.graph_device_bytes=metrics.device_bytes;
            stats.graph_host_bytes=metrics.explicit_host_bytes;stats.graph_topology=metrics.topology;
        }}stats
    }
    pub fn run(&mut self,plan:&Plan,weights:&[ExpertWeights],input:&DeviceBuf,output:&mut DeviceBuf)->Result<()> {
        if self.poisoned {return Err(error("failed grouped actor cannot be reused"));}
        if mimo26f_kernels::CaptureGuard::active(){return Err(error("CPU grouped metadata is illegal during capture"));}
        round(plan.tensor_layer(),plan.global_tokens())?;
        let rows=plan.physical_rows();
        if plan.owner() as i32!=self.owner || rows>MAX_ROWS || input.device()!=self.owner || output.device()!=self.owner || mimo26f_kernels::host::current_device_index()!=self.owner {
            return Err(error("round identity, capacity or buffer device mismatch"));
        }
        let bytes=rows*H*4;
        if input.bytes()<bytes || output.bytes()<bytes {return Err(error("actual round storage is too small"));}
        let a=input.ptr() as usize;let b=output.ptr() as usize;
        let ae=a.checked_add(bytes).ok_or_else(||error("input pointer extent overflow"))?;let be=b.checked_add(bytes).ok_or_else(||error("output pointer extent overflow"))?;
        if a==0 || b==0 || a%16!=0 || b%16!=0 || (a<be && b<ae) {return Err(error("round input/output alignment or alias mismatch"));}
        let expected:BTreeSet<_>=plan.counts().iter().enumerate().filter(|(_,n)|**n>0).map(|(local,_)|self.owner as u16+8*local as u16).collect();
        let actual:BTreeSet<_>=weights.iter().map(|w|w.expert).collect();
        if actual!=expected || actual.len()!=weights.len(){return Err(error("resident expert identity table does not match the round"));}
        for weight in weights {for (index,buffer) in weight.tensors.iter().enumerate() {
            let expected=if index%2==0 {H*I}else{(H/128)*(I/128)*4};
            if buffer.device()!=self.owner || buffer.bytes()!=expected {return Err(error("resident tensor shape or device mismatch"));}
        }}
        if rows==0{return Ok(());}
        self.poisoned=true;
        let mut guard=RoundGuard{stream:&self.stream,done:&self.done,owner:self.owner,armed:true};
        let gather:Vec<u32>=plan.packed_to_cell().iter().map(|&v|v as u32).collect();
        kernel(self.map.copy(&self.stream,input,&mut self.scratch.packed,&gather,H))?;
        kernel(act_quant::act_quant_dynamic_f32(&self.stream,&self.scratch.packed,&mut self.scratch.q,&mut self.scratch.scale,rows as u32,H as u32,Fp8ScaleFmt::F32))?;
        let gu=problems(plan,weights,&self.scratch,true)?;
        // SAFETY: the guard covers all borrowed rows and bank views on every exit;
        // both contexts own their independent pinned metadata until finish.
        unsafe{self.gu.enqueue(&gu)}?;
        kernel(r4_group_rows::widen(&self.stream,&self.scratch.gu_bf16,&mut self.scratch.gu,rows*I*2))?;
        let gate=view(&self.scratch.gu,0,rows*I*4);let up=view(&self.scratch.gu,rows*I*4,rows*I*4);
        kernel(moe::swiglu_mul(&self.stream,&gate,&up,&mut self.scratch.act,rows*I))?;
        kernel(act_quant::act_quant_dynamic_f32(&self.stream,&self.scratch.act,&mut self.scratch.aq,&mut self.scratch.ascale,rows as u32,I as u32,Fp8ScaleFmt::F32))?;
        let down=problems(plan,weights,&self.scratch,false)?;
        unsafe{self.down.enqueue(&down)}?;
        kernel(r4_group_rows::widen(&self.stream,&self.scratch.down_bf16,&mut self.scratch.down,rows*H))?;
        let inverse:Vec<u32>=plan.cell_to_packed().iter().map(|&v|v as u32).collect();
        kernel(self.map.copy(&self.stream,&self.scratch.down,output,&inverse,H))?;
        self.gu.finish();self.down.finish();guard.armed=false;
        self.stats.rounds+=1;self.stats.grouped_launches+=2;self.stats.logical_projections+=(rows*3) as u64;self.stats.quantisers+=2;
        self.poisoned=false;Ok(())
    }

    /// Explicit future consumer; the production dispatcher still uses run.
    #[allow(dead_code)]
    pub fn run_tiled(&mut self,plan:&Plan,weights:&[ExpertWeights],input:&DeviceBuf,output:&mut DeviceBuf)->Result<()> {
        if self.poisoned {return Err(error("failed grouped actor cannot be reused"));}
        kernel(r4_group_rows::validate_eager_stream(&self.stream))?;
        if !(3..78).contains(&plan.tensor_layer()) || !(1..=512).contains(&plan.global_tokens()) {
            return Err(error("tiled grouped path requires a sparse trunk layer and bounded global tokens"));
        }
        let full_rows=plan.physical_rows();
        if plan.owner() as i32!=self.owner || full_rows>4096 || input.device()!=self.owner || output.device()!=self.owner || mimo26f_kernels::host::current_device_index()!=self.owner {
            return Err(error("tiled round identity, capacity or buffer device mismatch"));
        }
        let expected:BTreeSet<_>=plan.counts().iter().enumerate().filter(|(_,n)|**n>0).map(|(local,_)|self.owner as u16+8*local as u16).collect();
        let actual:BTreeSet<_>=weights.iter().map(|w|w.expert).collect();
        if actual!=expected || actual.len()!=weights.len(){return Err(error("resident expert identity table does not match the complete tiled round"));}
        for weight in weights {for (index,buffer) in weight.tensors.iter().enumerate() {
            let expected=if index%2==0 {H*I}else{(H/128)*(I/128)*4};
            if buffer.device()!=self.owner || buffer.bytes()!=expected {return Err(error("resident tiled tensor shape or device mismatch"));}
        }}
        if full_rows==0{return Ok(());}
        let bytes=full_rows*H*4;
        if input.bytes()<bytes || output.bytes()<bytes {return Err(error("actual complete tiled round storage is too small"));}
        let a=input.ptr() as usize;let b=output.ptr() as usize;
        let ae=a.checked_add(bytes).ok_or_else(||error("tiled input extent overflow"))?;
        let be=b.checked_add(bytes).ok_or_else(||error("tiled output extent overflow"))?;
        if a==0 || b==0 || a%16!=0 || b%16!=0 || (a<be && b<ae) {return Err(error("complete tiled round alignment or alias mismatch"));}
        let tiles=plan.tiles(MAX_ROWS)?;
        self.poisoned=true;
        let mut guard=RoundGuard{stream:&self.stream,done:&self.done,owner:self.owner,armed:true};
        for tile in &tiles {
            let rows=tile.rows();
            let cells:Vec<u32>=tile.packed_to_cell().iter().map(|&cell|cell as u32).collect();
            kernel(self.map.gather(&self.stream,input,&mut self.scratch.packed,&cells,full_rows,H))?;
        kernel(act_quant::act_quant_dynamic_f32(&self.stream,&self.scratch.packed,&mut self.scratch.q,&mut self.scratch.scale,rows as u32,H as u32,Fp8ScaleFmt::F32))?;
        let gu=packed_problems(rows,tile.gate_up_problems().collect(),weights,&self.scratch)?;
        // SAFETY: the guard covers all borrowed rows and bank views on every exit;
        // both contexts own their independent pinned metadata until finish.
        unsafe{self.gu.enqueue(&gu)}?;
        kernel(r4_group_rows::widen(&self.stream,&self.scratch.gu_bf16,&mut self.scratch.gu,rows*I*2))?;
        let gate=view(&self.scratch.gu,0,rows*I*4);let up=view(&self.scratch.gu,rows*I*4,rows*I*4);
        kernel(moe::swiglu_mul(&self.stream,&gate,&up,&mut self.scratch.act,rows*I))?;
        kernel(act_quant::act_quant_dynamic_f32(&self.stream,&self.scratch.act,&mut self.scratch.aq,&mut self.scratch.ascale,rows as u32,I as u32,Fp8ScaleFmt::F32))?;
        let down=packed_problems(rows,tile.down_problems().collect(),weights,&self.scratch)?;
        unsafe{self.down.enqueue(&down)}?;
        kernel(r4_group_rows::widen(&self.stream,&self.scratch.down_bf16,&mut self.scratch.down,rows*H))?;
            kernel(self.map.scatter(&self.stream,&self.scratch.down,output,&cells,full_rows,H))?;
            self.gu.finish();self.down.finish();
            self.stats.grouped_launches+=2;
            self.stats.logical_projections+=(rows*3) as u64;
            self.stats.quantisers+=2;
        }
        guard.armed=false;
        self.stats.rounds+=1;
        self.poisoned=false;
        Ok(())
    }

}
impl Drop for Backend {
    fn drop(&mut self) {
        if set_device(self.owner).and_then(|_|self.done.record(&self.stream)).and_then(|_|self.done.sync()).is_err(){eprintln!("r4-grouped: final actor drain failed");std::process::abort();}
    }
}
fn problems(plan:&Plan,weights:&[ExpertWeights],scratch:&Scratch,gu:bool)->Result<Vec<Problem>> {
    let list:Vec<_>=if gu {plan.gate_up_problems().collect()}else{plan.down_problems().collect()};
    packed_problems(plan.physical_rows(),list,weights,scratch)
}
fn packed_problems(physical_rows:usize,list:Vec<crate::r4_group_plan::Problem>,weights:&[ExpertWeights],scratch:&Scratch)->Result<Vec<Problem>> {
    list.into_iter().map(|problem| {
        let rows=problem.input_rows.len();
        if rows==0 {return Ok(Problem{rows:0,a:std::ptr::null(),b:std::ptr::null(),sa:std::ptr::null(),sb:std::ptr::null(),d:std::ptr::null_mut()});}
        let w=weights.iter().find(|w|w.expert==problem.expert).ok_or_else(||error("resident expert view missing"))?;
        let (a,sa,d,index)=match problem.projection {
            Projection::Gate|Projection::Up=>{
                let up=problem.projection==Projection::Up;
                let offset=(problem.input_rows.start+if up{physical_rows}else{0})*I*2;
                (scratch.q.ptr_at(problem.input_rows.start*H),scratch.scale.ptr_at(problem.input_rows.start*(H/128)*4),scratch.gu_bf16.ptr_at(offset) as *mut c_void,if up{2}else{0})
            }
            Projection::Down=>(scratch.aq.ptr_at(problem.input_rows.start*I),scratch.ascale.ptr_at(problem.input_rows.start*(I/128)*4),scratch.down_bf16.ptr_at(problem.input_rows.start*H*2) as *mut c_void,4),
        };
        Ok(Problem{rows:rows as i32,a,b:w.tensors[index].ptr(),sa:sa.cast(),sb:w.tensors[index+1].ptr().cast(),d})
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matrix_capacity_is_deducted_without_enlarging_the_original_total() {
        let total=96usize<<30;
        assert_eq!(weight_budget_with_reservation(0,0).unwrap(),0);
        assert_eq!(reservation(1).unwrap(),8<<20);
        assert_eq!(reservation(3).unwrap(),16<<20);
        assert_eq!(weight_budget_with_reservation(total,MATRIX_RESERVE).unwrap()+MATRIX_RESERVE,total);
        assert_eq!((7+1+4+1+1+2)<<20,MATRIX_RESERVE);
        assert!(24*6144*4*6 < 4<<20);
        assert!(3*6144*8 < 1<<20);
        for value in [0,2,4,64] {assert!(reservation(value).is_err());}
        assert!(weight_budget_with_reservation(total,12<<20).is_err());
        assert!(weight_budget_with_reservation(MATRIX_RESERVE,MATRIX_RESERVE).is_err());
    }

    #[test]
    fn opt_in_identity_and_original_budget_partition_refuse_bad_inputs() {
        assert!(!enabled(None).unwrap());assert!(!enabled(Some("0")).unwrap());assert!(enabled(Some("1")).unwrap());assert!(enabled(Some("true")).is_err());
        let total=96usize<<30;assert_eq!(weight_budget(total,false).unwrap(),total);assert_eq!(weight_budget(total,true).unwrap()+RESERVE,total);
        assert!(weight_budget(0,true).is_err());assert!(weight_budget(RESERVE,true).is_err());
        assert!(Scratch::sizes().iter().sum::<usize>()+MAX_ROWS*4<RESERVE);
        geometry(8,6144,2048).unwrap();assert!(geometry(4,6144,2048).is_err());
        round(3,1).unwrap();round(77,8).unwrap();for pair in [(2,8),(78,8),(3,0),(3,9)]{assert!(round(pair.0,pair.1).is_err());}
        Config::path(&PathBuf::from("/opt/inferground").join(LIBRARY)).unwrap();
        assert!(Config::path(Path::new(LIBRARY)).is_err());assert!(Config::path(Path::new("/tmp/other.so")).is_err());
    }
}

#[cfg(test)]
mod explicit_global_capacity_tests {
    use super::*;
    #[test]
    fn wide_global_capacity_is_bounded_and_deducted_from_the_original_total() {
        for capacity in [9,24,32,64,256,512] {
            assert_eq!(bounded_reservation(capacity).unwrap(),640<<20);
            let total=96usize<<30;
            let weights=weight_budget_with_reservation(total,bounded_reservation(capacity).unwrap()).unwrap();
            assert_eq!(weights+(640<<20),total);
            for tokens in [1,3,8,capacity] {assert!(round_bounded(3,tokens,capacity).is_ok());}
            assert!(round_bounded(77,capacity,capacity).is_ok());
            assert!(round_bounded(3,capacity+1,capacity).is_err());
            assert!(round_bounded(3,0,capacity).is_err());
            assert!(round_bounded(2,1,capacity).is_err());
            assert!(round_bounded(78,1,capacity).is_err());
        }
        for capacity in [0,1,3,8,513,u32::MAX] {assert!(bounded_reservation(capacity).is_err());}
        assert_eq!(reservation(1).unwrap(),8<<20);assert_eq!(reservation(3).unwrap(),16<<20);
        assert!(reservation(32).is_err());assert!(round(3,9).is_err());
        assert!(weight_budget_with_reservation(640<<20,WIDE_MATRIX_RESERVE).is_err());
    }
}

#[cfg(all(test, target_os = "linux", mimo26f_internal))]
#[path="r4_real_expert_tile_device_tests.rs"]
mod real_expert_tile_device_tests;

#[path="r4_device_expert.rs"]
mod device_expert;
pub(crate) use device_expert::PreparedLocalExpert;

#[path="r4_expert_graphs.rs"]
pub(crate) mod expert_graphs;
#[path = "r4_return_frames.rs"]
pub(crate) mod return_frames;

/// Sealed proof of the Backend's actual owned stream, never a raw-handle owner.
pub(crate) struct OwnerStream {
    stream: Rc<Stream>,
    owner: i32,
    context: usize,
    thread: std::thread::ThreadId,
}
impl Backend {
    pub(crate) fn owner_stream(&self)->Result<OwnerStream> {
        if mimo26f_kernels::is_stub_build() || self.poisoned || mimo26f_kernels::CaptureGuard::active()
            || mimo26f_kernels::current_device_index()!=self.owner || kernel(self.stream.is_capturing())?
        {
            return Err(error("actual owner stream requires the healthy native Backend on its actor"));
        }
        Ok(OwnerStream{stream:Rc::clone(&self.stream),owner:self.owner,
            context:kernel(mimo26f_kernels::host::driver_context_identity())?,thread:std::thread::current().id()})
    }
}
impl OwnerStream {
    pub(crate) fn into_actual(self,owner:usize)->Result<Rc<Stream>> {
        if mimo26f_kernels::is_stub_build() || owner>=8 || owner as i32!=self.owner
            || self.thread!=std::thread::current().id() || mimo26f_kernels::current_device_index()!=self.owner
            || mimo26f_kernels::CaptureGuard::active()
            || kernel(mimo26f_kernels::host::driver_context_identity())?!=self.context
            || kernel(self.stream.is_capturing())?
        {
            return Err(error("actual shared stream witness reached a foreign owner/context or capture"));
        }
        Ok(self.stream)
    }
}

#[cfg(test)]
mod actual_owner_stream_tests {
    use super::*;
    #[test]
    fn sealed_stream_witness_is_affine_and_stub_never_claims_actual_cuda_ownership() {
        trait AmbiguousIfSend<A>{fn marker(){}}
        impl<T:?Sized> AmbiguousIfSend<()> for T{}
        impl<T:?Sized+Send> AmbiguousIfSend<u8> for T{}
        let _=<OwnerStream as AmbiguousIfSend<_>>::marker;
        trait AmbiguousIfSync<A>{fn marker(){}}
        impl<T:?Sized> AmbiguousIfSync<()> for T{}
        impl<T:?Sized+Sync> AmbiguousIfSync<u8> for T{}
        let _=<OwnerStream as AmbiguousIfSync<_>>::marker;
        if mimo26f_kernels::is_stub_build() {
            let stream=Rc::new(Stream::new_nonblocking().unwrap());
            let witness=OwnerStream{stream:Rc::clone(&stream),owner:0,context:1,thread:std::thread::current().id()};
            assert!(witness.into_actual(0).is_err());assert_eq!(Rc::strong_count(&stream),1);
        }
    }
}
