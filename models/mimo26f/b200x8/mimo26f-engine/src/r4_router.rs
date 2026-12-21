//! Model-local owner for the independently qualified persistent FP32 router ABI.
use crate::{Error, Result};
use mimo26f_kernels::{current_device_index, set_device, CaptureGuard, DeviceBuf, Stream};
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

const LIBRARY: &str = "r337b-router-prototype-f85bf9501369bf43a7a8dffcd7ba20915aa6db1ea98ac0de73bb87e8a2f014a2.so";
const PROVIDER: &str = "/usr/local/cuda-13.0/targets/x86_64-linux/lib/libcublas.so.13.1.1.3";
fn error(message: impl AsRef<str>) -> Error { Error::new(format!("r4-router: {}", message.as_ref())) }
pub(crate) fn enabled(value: Option<&str>) -> Result<bool> {
    match value { None | Some("0") => Ok(false), Some("1") => Ok(true),
        _ => Err(error("IG_MIMO26F_R4_MATURE_ROUTER must be Unicode 0 or 1")) }
}
pub(crate) fn requested() -> Result<bool> {
    match std::env::var("IG_MIMO26F_R4_MATURE_ROUTER") {
        Ok(v) => enabled(Some(&v)), Err(std::env::VarError::NotPresent) => enabled(None),
        Err(_) => Err(error("IG_MIMO26F_R4_MATURE_ROUTER must be Unicode 0 or 1")),
    }
}
/// Cold preparation precedes the first logical request and requires its real pool.
pub(crate) fn cold_admission(forward:u64,poisoned:bool,capturing:bool,workspace_ready:bool,request_begun:bool,already_prepared:bool)->Result<()> {
    if forward!=0 || poisoned || capturing || !workspace_ready || request_begun || already_prepared {
        return Err(error("fresh prepared workspace before the first request is required"));
    }
    Ok(())
}
fn geometry(rows: u32, hidden: u32, experts: u32, top: u32, normalized: bool, scale: f32) -> Result<()> {
    if !matches!(rows,1|3|32|64) || (hidden,experts,top)!=(6144,256,8) || !normalized || scale.to_bits()!=2.5f32.to_bits() {
        return Err(error("only qualified FP32 hidden6144 experts256 normalized top8 scale2.5 geometry is admitted"));
    }
    Ok(())
}
fn cold_memory_admission(points:&[(u64,u64);3])->Result<u64> {
    let total=points[0].1;
    if total==0 || points.iter().any(|&(free,t)|t!=total || free>t) {
        return Err(error("actual cold device memory observations are inconsistent"));
    }
    let observed=points[0].0-points.iter().map(|p|p.0).min().expect("three actual observations");
    if observed>crate::r4_router_budget::ROUTER_RESERVE as u64 {
        return Err(error("observed cold router increment exceeds its original-budget reserve"));
    }
    Ok(observed)
}
#[derive(Clone, Debug)]
pub(crate) struct Config { library: PathBuf }
impl Config {
    pub(crate) fn from_env() -> Result<Option<Self>> {
        if !requested()? { return Ok(None); }
        for (key,value) in [
            ("IG_MIMO26F_R3_EXPERT_RESIDENT","1"),("IG_MIMO26F_R3_LEGACY_PRELOAD","0"),
            ("IG_MIMO26F_EP8_CARD_WORKERS","1"),("IG_MIMO26F_EP8_WEIGHT_CACHE_MIB","98304"),
            ("IG_MIMO26F_R3_WORKSPACE_MIB","32"),("IG_MIMO26F_R2_WEIGHT_VIEWS_MIB","2048"),("IG_MIMO26F_R2_HISTORY_KV_MIB","2048"),
            ("IG_MIMO26F_R4_CARD_OWNERS","1"),("IG_MIMO26F_R4_RETURN_FRAMES","1"),
            ("IG_MIMO26F_R4_DEVICE_ROUTE","1"),("IG_MIMO26F_R4_DEVICE_MOE","1"),
            ("IG_MIMO26F_R4_EXPERT_GRAPHS","1"),("IG_MIMO26F_R4_MOE_SEGMENT_GRAPH","0"),
            ("IG_MIMO26F_R4_WORKSPACE_EVENTS","1"),("IG_MIMO26F_R4_DEVICE_HISTORY","1"),
            ("IG_MIMO26F_W8A8","1"),("IG_MIMO26F_W8A8_GEMM","1"),("CUBLAS_WORKSPACE_CONFIG",":16:8"),
        ] {
            if std::env::var(key).as_deref()!=Ok(value) { return Err(error(format!("explicit {key}={value} required before library creation"))); }
        }
        if !matches!(std::env::var("IG_MIMO26F_R4_PREFILL").ok().as_deref(),Some("3"|"32"|"64")) {
            return Err(error("qualified native matrix prefill is required"));
        }
        if matches!(std::env::var("IG_MIMO26F_R4_PREFILL").ok().as_deref(),Some("32"|"64")) && std::env::var("IG_MIMO26F_R4_PREFILL_WIDE").as_deref()!=Ok("1") {
            return Err(error("wide router requires explicit qualified wide prefill"));
        }
        let library=PathBuf::from(std::env::var_os("IG_MIMO26F_R4_ROUTER_LIBRARY").ok_or_else(||error("qualified absolute router library required"))?);
        Self::path(&library)?;Ok(Some(Self { library }))
    }
    fn path(path: &Path) -> Result<()> {
        if !path.is_absolute() || path.file_name().and_then(|s|s.to_str())!=Some(LIBRARY)
            || path.components().any(|c|matches!(c,std::path::Component::ParentDir)) {
            return Err(error("absolute immutable router library identity required"));
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Handle { address: *mut c_void, generation: u64 }
#[repr(C)]
#[derive(Default)]
struct Failure { stage: u32, cuda: i32, blas: i32, poisoned: u32 }
#[repr(C)]
#[derive(Default)]
pub(crate) struct Resources { pub workspace_bytes: u64, pub scratch_bytes: u64, pub calls: u64, pub caller_streams: u32, pub poisoned: u32 }
type Create=unsafe extern "C" fn(i32,*const c_char,*mut Handle,*mut Failure)->i32;
type Route=unsafe extern "C" fn(Handle,*mut c_void,*const f32,*const f32,*const f32,*mut f32,*mut u32,u32,*mut Failure)->i32;
type Query=unsafe extern "C" fn(Handle,*mut Resources,*mut Failure)->i32;
type Destroy=unsafe extern "C" fn(Handle,*mut Failure)->i32;
type ErrorName=unsafe extern "C" fn(u32)->*const c_char;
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
        if !metadata.file_type().is_file() || metadata.len()!=89496 {return Err(error("qualified router library type or extent mismatch"));}
        let path=CString::new(path.to_str().ok_or_else(||error("UTF-8 router path required"))?).map_err(|_|error("router path contains NUL"))?;
        NonNull::new(unsafe{dlopen(path.as_ptr(),2)}).map(Self).ok_or_else(||error(Self::diagnostic()))
    }
    #[cfg(not(target_os="linux"))]
    fn open(_path:&Path)->Result<Self> {Err(error("qualified router library requires Linux"))}
    #[cfg(target_os="linux")]
    fn diagnostic()->String {
        let raw=unsafe{dlerror()};if raw.is_null(){"dynamic router library operation failed".into()}
        else{unsafe{CStr::from_ptr(raw)}.to_string_lossy().into_owned()}
    }
    #[cfg(target_os="linux")]
    fn symbol(&self,name:&'static [u8])->Result<*mut c_void> {
        let name=CStr::from_bytes_with_nul(name).map_err(|_|error("invalid static symbol name"))?;
        unsafe{dlerror();}
        let raw=unsafe{dlsym(self.0.as_ptr(),name.as_ptr())};
        if raw.is_null() || !unsafe{dlerror()}.is_null() {return Err(error("required router ABI symbol is absent"));}
        Ok(raw)
    }
    #[cfg(not(target_os="linux"))]
    fn symbol(&self,_name:&'static [u8])->Result<*mut c_void>{Err(error("router dynamic symbols require Linux"))}
}
impl Drop for Module {
    fn drop(&mut self) {
        #[cfg(target_os="linux")]
        if unsafe{dlclose(self.0.as_ptr())}!=0 {
            eprintln!("r4-router: drained router module retirement failed");std::process::abort();
        }
    }
}
struct Library { _module:Module, create:Create, route:Route, query:Query, destroy:Destroy, name:ErrorName }
impl Library {
    fn open(path:&Path)->Result<Rc<Self>> {
        let module=Module::open(path)?;
        macro_rules! symbol {($name:literal,$ty:ty)=>{unsafe{std::mem::transmute::<*mut c_void,$ty>(module.symbol(concat!($name,"\0").as_bytes())?)}}}
        let create=symbol!("router_context_create",Create);let route=symbol!("router_context_route",Route);
        let query=symbol!("router_context_resources",Query);let destroy=symbol!("router_context_destroy",Destroy);
        let name=symbol!("router_context_error_name",ErrorName);
        Ok(Rc::new(Self{_module:module,create,route,query,destroy,name}))
    }
    fn check(&self,rc:i32,failure:&Failure)->Result<()> {
        if rc==0 && failure.stage==0 && failure.poisoned==0 {return Ok(());}
        let name=unsafe{(self.name)(failure.stage)};
        let text=if name.is_null(){"missing_stage_name".into()}else{unsafe{CStr::from_ptr(name)}.to_string_lossy()};
        Err(error(format!("{text} rc={rc} stage={} cuda={} blas={} poisoned={}",failure.stage,failure.cuda,failure.blas,failure.poisoned)))
    }
}
struct Context { handle:Handle, library:Rc<Library>, device:i32, thread:ThreadId }
impl Drop for Context {
    fn drop(&mut self) {
        // Backend's strong caller owners and all forward fields are still live.
        if std::thread::current().id()!=self.thread || set_device(self.device).is_err() {
            eprintln!("r4-router: actual owner/device retirement unknown; abort with caller owners live");std::process::abort();
        }
        let mut failure=Failure::default();let rc=unsafe{(self.library.destroy)(self.handle,&mut failure)};
        if self.library.check(rc,&failure).is_err() {
            eprintln!("r4-router: actual context drain/retirement failed; abort with caller owners live");std::process::abort();
        }
    }
}
// This owns the actual caller objects. Raw handles are admission identities only.
struct Callers<T> { _compute:Arc<Mutex<T>>, _prefill:Rc<T> }
pub(crate) struct Backend {
    // Rust drops this field before either real caller strong reference.
    context:Context,
    _callers:Callers<Stream>,
    admitted:[*mut c_void;2],
    cold_memory:[(u64,u64);3],
}
impl Backend {
    pub(crate) fn new(config:&Config,device:i32,compute:Arc<Mutex<Stream>>,prefill:Rc<Stream>)->Result<Self> {
        if mimo26f_kernels::is_stub_build() || !(0..8).contains(&device) || current_device_index()!=device || CaptureGuard::active() {
            return Err(error("actual cold CUDA owner outside capture required"));
        }
        let compute_raw={let stream=compute.lock().map_err(|_|error("cold compute stream owner poisoned"))?;
            if stream.is_capturing().map_err(|e|error(e.to_string()))? {return Err(error("cold compute caller is capturing"));}stream.as_raw()};
        if prefill.is_capturing().map_err(|e|error(e.to_string()))? {return Err(error("cold prefill caller is capturing"));}
        let admitted=[compute_raw,prefill.as_raw()];
        if admitted.iter().any(|p|p.is_null()) || admitted[0]==admitted[1] {return Err(error("two distinct actual persistent caller streams required"));}
        let before=mimo26f_kernels::device_memory_info().map_err(|e|error(e.to_string()))?;
        let library=Library::open(&config.library)?;
        let loaded=mimo26f_kernels::device_memory_info().map_err(|e|error(e.to_string()))?;
        let provider=CString::new(PROVIDER).expect("fixed provider has no NUL");
        let mut handle=Handle::default();let mut failure=Failure::default();
        let rc=unsafe{(library.create)(device,provider.as_ptr(),&mut handle,&mut failure)};library.check(rc,&failure)?;
        if handle.address.is_null() || handle.generation==0 {
            eprintln!("r4-router: successful creation returned an unretirable handle; abort with callers live");std::process::abort();
        }
        let mut backend=Self{context:Context{handle,library,device,thread:std::thread::current().id()},_callers:Callers{_compute:compute,_prefill:prefill},admitted,cold_memory:[before,loaded,(0,0)]};
        let resources=backend.resources()?;
        if resources.workspace_bytes!=16384 || resources.scratch_bytes!=65536 || resources.calls!=0 || resources.caller_streams!=0 || resources.poisoned!=0 {
            return Err(error("actual cold router resources do not match the qualified ABI"));
        }
        backend.cold_memory[2]=mimo26f_kernels::device_memory_info().map_err(|e|error(e.to_string()))?;
        cold_memory_admission(&backend.cold_memory)?;
        Ok(backend)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn route(&mut self,stream:&Stream,input:&DeviceBuf,gate:&DeviceBuf,bias:&DeviceBuf,weights:&mut DeviceBuf,ids:&mut DeviceBuf,
                       rows:u32,hidden:u32,experts:u32,top:u32,normalized:bool,scale:f32)->Result<()> {
        geometry(rows,hidden,experts,top,normalized,scale)?;
        if !self.admitted.contains(&stream.as_raw()) {return Err(error("caller has no retained actual stream owner"));}
        for (buffer,bytes) in [(input,rows as usize*6144*4),(gate,256*6144*4),(bias,256*4),(&*weights,rows as usize*8*4),(&*ids,rows as usize*8*4)] {
            if buffer.bytes()<bytes || buffer.ptr().is_null() {return Err(error("router buffer does not cover its original FP32 extent"));}
        }
        let mut failure=Failure::default();
        // A nonzero submitted status is returned only after native drain while
        // these actual input/output borrows and both caller owners are live.
        let rc=unsafe{(self.context.library.route)(self.context.handle,stream.as_raw(),input.ptr().cast(),gate.ptr().cast(),bias.ptr().cast(),
                                                  weights.ptr().cast_mut().cast(),ids.ptr().cast_mut().cast(),rows,&mut failure)};
        self.context.library.check(rc,&failure)
    }
    pub(crate) fn resources(&self)->Result<Resources> {
        let mut value=Resources::default();let mut failure=Failure::default();
        let rc=unsafe{(self.context.library.query)(self.context.handle,&mut value,&mut failure)};
        self.context.library.check(rc,&failure)?;Ok(value)
    }
    pub(crate) fn cold_memory(&self)->&[(u64,u64);3] {&self.cold_memory}
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flag_and_geometry_are_strict_and_old_default_is_off() {
        assert!(!enabled(None).unwrap());assert!(!enabled(Some("0")).unwrap());assert!(enabled(Some("1")).unwrap());
        for value in ["", "true", "01", " 1", "2"] {assert!(enabled(Some(value)).is_err());}
        for rows in [1,3,32,64] {geometry(rows,6144,256,8,true,2.5).unwrap();}
        for rows in [0,2,8,31,65] {assert!(geometry(rows,6144,256,8,true,2.5).is_err());}
        for (h,e,k,n,s) in [(6143,256,8,true,2.5),(6144,255,8,true,2.5),(6144,256,7,true,2.5),(6144,256,8,false,2.5),(6144,256,8,true,f32::NAN)] {
            assert!(geometry(1,h,e,k,n,s).is_err());
        }
    }
    #[test]
    fn actual_rust_abi_matches_the_qualified_cpp_layout() {
        use std::mem::{size_of,offset_of};
        assert_eq!(size_of::<Handle>(),16);assert_eq!(offset_of!(Handle,generation),8);
        assert_eq!(size_of::<Failure>(),16);assert_eq!(offset_of!(Failure,poisoned),12);
        assert_eq!(size_of::<Resources>(),32);assert_eq!(offset_of!(Resources,calls),16);assert_eq!(offset_of!(Resources,poisoned),28);
    }
    #[test]
    fn retained_prefill_survives_actual_prepared_take_and_unwind() {
        use std::sync::atomic::{AtomicUsize,Ordering};
        struct Probe(Arc<AtomicUsize>);
        impl Drop for Probe {fn drop(&mut self){self.0.fetch_add(1,Ordering::SeqCst);}}
        let drops=Arc::new(AtomicUsize::new(0));let prefill=Rc::new(Probe(drops.clone()));let weak=Rc::downgrade(&prefill);
        let compute=Arc::new(Mutex::new(Probe(drops.clone())));
        let callers=Callers{_compute:compute.clone(),_prefill:prefill.clone()};
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(move||{let _prepared=prefill;panic!("synthetic prepared unwind");})).is_err());
        assert!(weak.upgrade().is_some());assert_eq!(drops.load(Ordering::SeqCst),0);
        assert!(Arc::ptr_eq(&callers._compute,&compute));assert!(Rc::ptr_eq(&callers._prefill,&weak.upgrade().unwrap()));
        drop(callers);assert!(weak.upgrade().is_none());assert_eq!(drops.load(Ordering::SeqCst),1);
        drop(compute);assert_eq!(drops.load(Ordering::SeqCst),2);
    }
    #[test]
    fn immutable_library_identity_refuses_other_paths() {
        Config::path(&Path::new("/immutable/router").join(LIBRARY)).unwrap();
        for path in [PathBuf::from(LIBRARY),PathBuf::from("/other/router.so"),PathBuf::from("/immutable/../router").join(LIBRARY)] {
            assert!(Config::path(&path).is_err());
        }
    }
    #[test]
    fn cold_preparation_admits_only_the_fresh_workspace_before_request_creation() {
        let mut accepted=0;
        for forward in [0,1,u64::MAX] {
            for bits in 0..32u8 {
                let result=cold_admission(forward,bits&1!=0,bits&2!=0,bits&4!=0,bits&8!=0,bits&16!=0);
                let expected=forward==0 && bits==4;
                assert_eq!(result.is_ok(),expected,"incorrect cold window forward={forward} state={bits}");
                accepted+=usize::from(result.is_ok());
            }
        }
        assert_eq!(accepted,1);
    }
    #[test]
    fn actual_cold_observation_gate_preserves_the_original_reserve() {
        let total=180u64<<30;let free=80u64<<30;let limit=320u64<<20;
        assert_eq!(cold_memory_admission(&[(free,total),(free-limit,total),(free-100,total)]).unwrap(),limit);
        assert_eq!(cold_memory_admission(&[(free,total),(free+100,total),(free+200,total)]).unwrap(),0);
        for points in [[(free,total),(free-limit-1,total),(free,total)],[(free,total),(free,total-1),(free,total)],
                       [(free,total),(total+1,total),(free,total)],[(0,0);3]] {
            assert!(cold_memory_admission(&points).is_err());
        }
    }
}
