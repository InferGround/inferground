//! Fixed-input layer graph host adapter; original mathematical kernels are external.
use crate::{Error,Result};
use hy4f_kernels::{DeviceBuf,Stream};
use std::ffi::{c_char,c_void,CStr,CString};
use std::path::{Path,PathBuf};
use std::ptr::NonNull;
use std::sync::{Arc,Mutex};
use std::thread::ThreadId;
#[path="r4_layer_graph_abi.rs"]
mod abi;
pub(crate) use abi::*;
const FLAG:&str="HY4F_R4_LAYER_GRAPH";
fn error(message:impl AsRef<str>)->Error {Error::new(format!("layer graph: {}",message.as_ref()))}
fn mode(value:Option<&str>)->Result<bool>{match value {None|Some("0")=>Ok(false),Some("1")=>Ok(true),_=>Err(error("flag must be Unicode 0 or 1"))}}
pub(crate) fn requested()->Result<bool>{match std::env::var(FLAG){Ok(value)=>mode(Some(&value)),Err(std::env::VarError::NotPresent)=>mode(None),Err(_)=>Err(error("flag must be Unicode 0 or 1"))}}
pub(crate) fn span(buffer:&DeviceBuf)->Span {Span{pointer:buffer.ptr().cast_mut(),bytes:buffer.bytes()}}
#[derive(Clone)]
pub(crate) struct Config {pub library:PathBuf,pub dense_image:PathBuf}
impl Config {
    pub(crate) fn from_env()->Result<Option<Self>> {
        if !requested()? {return Ok(None);}
        let library=PathBuf::from(std::env::var_os("HY4F_R4_LAYER_GRAPH_LIBRARY").ok_or_else(||error("frozen layer graph library required"))?);
        let dense_image=PathBuf::from(std::env::var_os("HY4F_R4_LAYER_GRAPH_DENSE_IMAGE").ok_or_else(||error("complete original Dense image required"))?);
        Self::path(&library,LIBRARY,LIBRARY_BYTES)?;
        Self::path(&dense_image,"r551a-original-dense-9b13f9d93b2110c239ffaa99ac049e2284e69203f8016d43ee45ea817b41c7c0.cubin",125824)?;
        Ok(Some(Self{library,dense_image}))
    }
    fn path(path:&Path,name:&str,bytes:u64)->Result<()> {
        if !path.is_absolute() || path.file_name().and_then(|s|s.to_str())!=Some(name)
            || path.components().any(|c|matches!(c,std::path::Component::ParentDir)) {
            return Err(error("absolute frozen artifact path required"));
        }
        let metadata=std::fs::symlink_metadata(path).map_err(|e|error(e.to_string()))?;
        if !metadata.file_type().is_file() || metadata.len()!=bytes {return Err(error("frozen artifact type or extent mismatch"));}
        Ok(())
    }
}
type Create=unsafe extern "C" fn(*const CreateDescriptor,*mut *mut c_void)->i32;
type Add=unsafe extern "C" fn(*mut c_void,*const LayerDescriptor)->i32;
type Call=unsafe extern "C" fn(*mut c_void)->i32;
type Begin=unsafe extern "C" fn(*mut c_void,u32,Span)->i32;
type Launch=unsafe extern "C" fn(*mut c_void,u32)->i32;
type Count=unsafe extern "C" fn(*mut c_void)->u64;
type LastError=unsafe extern "C" fn()->*const c_char;
#[cfg(target_os="linux")]
#[link(name="dl")]
extern "C" {fn dlopen(path:*const c_char,flags:i32)->*mut c_void;fn dlsym(handle:*mut c_void,name:*const c_char)->*mut c_void;fn dlclose(handle:*mut c_void)->i32;fn dlerror()->*const c_char;}
struct Module(NonNull<c_void>);
impl Module {
    #[cfg(target_os="linux")]
    fn new(path:&Path)->Result<Self>{
        Config::path(path,LIBRARY,LIBRARY_BYTES)?;
        let text=CString::new(path.to_str().ok_or_else(||error("library path must be UTF-8"))?).map_err(|_|error("NUL in artifact path"))?;
        NonNull::new(unsafe{dlopen(text.as_ptr(),2)}).map(Self).ok_or_else(||error(Self::diagnostic()))
    }
    #[cfg(not(target_os="linux"))]
    fn new(_path:&Path)->Result<Self>{Err(error("native layer graphs require Linux"))}
    #[cfg(target_os="linux")]
    fn diagnostic()->String{let value=unsafe{dlerror()};if value.is_null(){"dynamic library operation failed".into()}else{unsafe{CStr::from_ptr(value)}.to_string_lossy().into_owned()}}
    #[cfg(target_os="linux")]
    fn symbol(&self,name:&'static [u8])->Result<*mut c_void>{let text=CStr::from_bytes_with_nul(name).map_err(|_|error("invalid static symbol name"))?;unsafe{dlerror();}NonNull::new(unsafe{dlsym(self.0.as_ptr(),text.as_ptr())}).map(NonNull::as_ptr).ok_or_else(||error(Self::diagnostic()))}
    #[cfg(not(target_os="linux"))]
    fn symbol(&self,_name:&'static [u8])->Result<*mut c_void>{Err(error("dynamic symbols require Linux"))}
}
impl Drop for Module {fn drop(&mut self){#[cfg(target_os="linux")]if unsafe{dlclose(self.0.as_ptr())}!=0 {eprintln!("layer graph drained module unload failed");std::process::abort();}}}
struct Library {_module:Module,create:Create,add:Add,seal:Call,begin:Begin,launch:Launch,end:Call,drain:Call,destroy:Call,launches:Count,updates:Count,steps:Count,last_error:LastError}
impl Library {
    fn new(path:&Path)->Result<Self>{
        let module=Module::new(path)?;
        macro_rules! symbol {($name:literal,$ty:ty)=>{unsafe{std::mem::transmute::<*mut c_void,$ty>(module.symbol(concat!($name,"\0").as_bytes())?)}};}
        let create=symbol!("hy4f_r4_layer_create",Create);let add=symbol!("hy4f_r4_layer_add",Add);let seal=symbol!("hy4f_r4_layer_seal",Call);let begin=symbol!("hy4f_r4_layer_begin",Begin);let launch=symbol!("hy4f_r4_layer_launch",Launch);let end=symbol!("hy4f_r4_layer_end",Call);let drain=symbol!("hy4f_r4_layer_drain",Call);let destroy=symbol!("hy4f_r4_layer_destroy",Call);let launches=symbol!("hy4f_r4_layer_launches",Count);let updates=symbol!("hy4f_r4_layer_updates",Count);let steps=symbol!("hy4f_r4_layer_steps",Count);let last_error=symbol!("hy4f_r4_layer_error",LastError);
        Ok(Self{_module:module,create,add,seal,begin,launch,end,drain,destroy,launches,updates,steps,last_error})
    }
    fn check(&self,value:i32)->Result<()>{if value==0 {return Ok(());}let text=unsafe{(self.last_error)()};Err(error(if text.is_null(){"native layer operation failed".into()}else{unsafe{CStr::from_ptr(text)}.to_string_lossy().into_owned()}))}
}
/// The model's resident arenas and converted-weight caches must outlive Backend.
/// Actual mutable/history/metadata physical parents are retained explicitly here.
pub(crate) struct Parents {
    pub scratch:DeviceBuf,pub rope:crate::r4_attention_rope_frame::LayerGraphBacking,
    pub params:Arc<Mutex<DeviceBuf>>,pub retained:Vec<DeviceBuf>,
}
pub(crate) struct Backend {
    raw:NonNull<c_void>,library:Library,parents:Parents,
    stream:Arc<Mutex<Stream>>,stream_pointer:usize,owner:i32,thread:ThreadId,
    observed:bool,sources:u32,sealed:bool,kv_identity:[(usize,usize);3],cold_memory:[(u64,u64);2],
}
impl Backend {
    /// # Safety
    /// Install this owner before the first source preparation. Keep it before all
    /// actual resident arenas and caches in engine drop order, including on errors.
    pub(crate) unsafe fn new(config:&Config,mut descriptor:CreateDescriptor,parents:Parents,stream:Arc<Mutex<Stream>>)->Result<Self> {
        if hy4f_kernels::is_stub_build(){return Err(error("actual CUDA build required"));}
        let image=CString::new(config.dense_image.to_str().ok_or_else(||error("Dense image path must be UTF-8"))?).map_err(|_|error("NUL in Dense image path"))?;
        let before=hy4f_kernels::device_memory_info().map_err(|e|error(e.to_string()))?;
        descriptor.original_dense_image=image.as_ptr();let library=Library::new(&config.library)?;let mut raw=std::ptr::null_mut();library.check(unsafe{(library.create)(&descriptor,&mut raw)})?;
        let raw=NonNull::new(raw).ok_or_else(||error("native create returned null"))?;
        Ok(Self{raw,library,parents,stream,stream_pointer:descriptor.stream as usize,owner:descriptor.owner,thread:std::thread::current().id(),observed:descriptor.observed!=0,sources:0,sealed:false,kv_identity:[descriptor.kv.blocks,descriptor.kv.table,descriptor.kv.params].map(|span|(span.pointer as usize,span.bytes)),cold_memory:[before,(0,0)]})
    }
    pub(crate) fn check(&self,stream:&Stream)->Result<()> {
        if self.thread!=std::thread::current().id() || hy4f_kernels::host::current_device_index()!=self.owner
            || stream.as_raw()as usize!=self.stream_pointer || hy4f_kernels::CaptureGuard::active() {
            return Err(error("foreign or captured graph host scope"));
        }
        Ok(())
    }
    pub(crate) fn add(&mut self,stream:&Stream,descriptor:&LayerDescriptor,parents:Vec<DeviceBuf>)->Result<()> {
        self.check(stream)?;
        // Retain all physical parents before preparation can enqueue any warm work.
        self.parents.retained.extend(parents);
        self.library.check(unsafe{(self.library.add)(self.raw.as_ptr(),descriptor)})?;self.sources+=1;Ok(())
    }
    pub(crate) fn seal(&mut self,stream:&Stream)->Result<()> {self.check(stream)?;self.library.check(unsafe{(self.library.seal)(self.raw.as_ptr())})?;let after=hy4f_kernels::device_memory_info().map_err(|e|error(e.to_string()))?;
        self.cold_memory[1]=after;
        if after.1!=self.cold_memory[0].1 || after.0>self.cold_memory[0].0 {return Err(error("native cold device memory measurement is not comparable"));}
        self.sealed=true;Ok(())}
    pub(crate) fn check_kv_parents(&self,blocks:&DeviceBuf,table:&DeviceBuf,params:&DeviceBuf)->Result<()> {
        let actual=[blocks,table,params].map(|buffer|(buffer.ptr()as usize,buffer.bytes()));
        if actual!=self.kv_identity {return Err(error("actual gated KV device differs from the captured physical parents"));}
        Ok(())
    }
    pub(crate) fn begin(&self,stream:&Stream,position:u32,h3:&DeviceBuf)->Result<()> {self.check(stream)?;self.library.check(unsafe{(self.library.begin)(self.raw.as_ptr(),position,span(h3))})}
    pub(crate) fn launch(&self,stream:&Stream,layer:u16,cos:&DeviceBuf,sin:&DeviceBuf,valid:&DeviceBuf)->Result<()> {
        self.check(stream)?;
        if cos.ptr()!=self.parents.rope.cos.ptr() || sin.ptr()!=self.parents.rope.sin.ptr()
            || cos.bytes()!=16384 || sin.bytes()!=16384 || valid.ptr()!=self.parents.params.lock().map_err(|_|error("actual parameter parent poisoned"))?.ptr_at(crate::r4_decode_param_view::OFFSET) || valid.bytes()!=4 {
            return Err(error("actual replay views differ from retained physical graph parents"));
        }
        self.library.check(unsafe{(self.library.launch)(self.raw.as_ptr(),u32::from(layer))})
    }
    pub(crate) fn drain(&self,stream:&Stream)->Result<()> {self.check(stream)?;self.library.check(unsafe{(self.library.drain)(self.raw.as_ptr())})}
    pub(crate) fn end(&self,stream:&Stream)->Result<()> {self.check(stream)?;self.library.check(unsafe{(self.library.end)(self.raw.as_ptr())})}
    pub(crate) fn hidden_matches(&self,hidden:&DeviceBuf)->bool {hidden.ptr()==self.parents.rope.hidden.ptr()&&hidden.bytes()==24576}
    pub(crate) fn observed(&self)->bool{self.observed}
    pub(crate) fn metrics(&self)->serde_json::Value{serde_json::json!({"enabled":true,"sources":self.sources,"sealed":self.sealed,"hot_execs":if self.sealed{2}else{0},"launches":unsafe{(self.library.launches)(self.raw.as_ptr())},"source_updates":unsafe{(self.library.updates)(self.raw.as_ptr())},"steps":unsafe{(self.library.steps)(self.raw.as_ptr())},"retained_physical_views":self.parents.retained.len(),"scratch_parent_bytes":self.parents.scratch.bytes(),"cold_device_memory":self.cold_memory,"native_graph_and_module_device_bytes":if self.sealed{Some(self.cold_memory[0].0-self.cold_memory[1].0)}else{None},"combined_original_graph_phase_budget_qualified":false,"standalone_device_bytes":0,"new_native_module_builder_events":1,"frame_reader_event_borrowed":true,"observed":self.observed})}
}
impl Drop for Backend {
    fn drop(&mut self){
        let stream=self.stream.lock().unwrap_or_else(|_|{eprintln!("layer graph final stream owner poisoned");std::process::abort()});
        #[cfg(test)]
        if crate::r4_local_s5_measurement::integrated() {
            crate::r4_local_s5_measurement::trace_attention(self.owner, "graph_before_native_drain",
                serde_json::json!({"native": self.raw.as_ptr() as usize, "stream": self.stream_pointer,
                    "metrics": self.metrics(), "retained_parents": self.parents.retained.len()}));
        }
        if self.check(&stream).is_err() || unsafe{(self.library.drain)(self.raw.as_ptr())}!=0 || unsafe{(self.library.destroy)(self.raw.as_ptr())}!=0 {
            eprintln!("layer graph final drain failed; abort with actual parents alive");std::process::abort();
        }
        drop(stream);
        #[cfg(test)]
        if crate::r4_local_s5_measurement::integrated() {
            crate::r4_local_s5_measurement::trace_attention(self.owner, "graph_native_drained_and_destroyed",
                serde_json::json!({"native": self.raw.as_ptr() as usize, "stream": self.stream_pointer,
                    "retained_parents": self.parents.retained.len()}));
        }
        // Field drops unload the drained native module before releasing actual parents.
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opt_in_never_changes_default_and_invalid_values_refuse(){assert!(!mode(None).unwrap());assert!(!mode(Some("0")).unwrap());assert!(mode(Some("1")).unwrap());for value in ["","true","2","-1","+1"," 1","1 "]{assert!(mode(Some(value)).is_err());}}
    #[test]
    fn explicit_native_abi_extents_and_named_fields_match(){use std::mem::{align_of,offset_of,size_of};assert_eq!((size_of::<Span>(),align_of::<Span>()),(16,8));assert_eq!(size_of::<Matrix>(),32);assert_eq!(size_of::<KvView>(),104);assert_eq!(size_of::<LayerDescriptor>(),408);assert_eq!(size_of::<CreateDescriptor>(),248);assert_eq!(offset_of!(LayerDescriptor,matrices),152);assert_eq!(offset_of!(CreateDescriptor,kv),128);assert_eq!(offset_of!(CreateDescriptor,rms_epsilon),240);}
}

const LIBRARY:&str="r4-layer-graph-9a07c9d3c28a843c3f357dcec0c8a95b36e3798f6934e7f0593b15162fac72f0.so";
const LIBRARY_BYTES:u64=1861208;

/// Preserve the original mutable DeviceBuf API while retaining its real allocation.
/// The mutex parent follows the existing actual Workspace Slot ownership pattern.
pub(crate) fn retain_storage(buffer:DeviceBuf)->Result<(DeviceBuf,Option<Arc<Mutex<DeviceBuf>>>)> {
    if !requested()? {return Ok((buffer,None));}
    if hy4f_kernels::is_stub_build() || !buffer.owns_device_storage() || buffer.is_pinned()
        || buffer.device()!=hy4f_kernels::host::current_device_index() || hy4f_kernels::CaptureGuard::active() {
        return Err(error("graph storage requires an actual eager device allocation"));
    }
    let pointer=buffer.ptr().cast_mut();let bytes=buffer.bytes();let owner=buffer.device();
    let parent=Arc::new(Mutex::new(buffer));
    let view=unsafe{DeviceBuf::from_retained_owner(pointer,bytes,owner,Arc::clone(&parent))};
    Ok((view,Some(parent)))
}

pub(crate) struct Admission {
    pub events:bool,pub frames:bool,pub params:bool,pub parameter_parent:bool,
    pub rope:bool,pub index:bool,pub head:bool,pub dense:bool,pub completion:bool,
    pub history:bool,pub short:bool,pub ascending:bool,pub route:bool,pub trunk:bool,
    pub rows:u32,pub max_tokens:u32,pub output_events:bool,
}
pub(crate) fn admit(c:&Admission)->Result<()> {
    if !(c.events&&c.frames&&c.params&&c.parameter_parent&&c.rope&&c.index&&c.head&&c.dense&&c.completion
        &&c.history&&c.short&&c.ascending&&c.route&&c.trunk) || c.output_events
        || !matches!(c.rows,3|32|64) || c.max_tokens!=128 {
        return Err(error("complete original fixed-owner graph dependencies and exact topology required"));
    }
    Ok(())
}
#[cfg(test)]
mod admission_tests {
    use super::*;
    fn cold()->Admission {Admission{events:true,frames:true,params:true,parameter_parent:true,rope:true,index:true,head:true,dense:true,completion:true,history:true,short:true,ascending:true,route:true,trunk:true,rows:3,max_tokens:128,output_events:false}}
    #[test]
    fn every_cold_dependency_and_original_capacity_are_mandatory(){
        for rows in [3,32,64]{let mut c=cold();c.rows=rows;admit(&c).unwrap();}
        for i in 0..17 {let mut c=cold();match i {0=>c.events=false,1=>c.frames=false,2=>c.params=false,3=>c.parameter_parent=false,4=>c.rope=false,5=>c.index=false,6=>c.head=false,7=>c.dense=false,8=>c.completion=false,9=>c.history=false,10=>c.short=false,11=>c.ascending=false,12=>c.route=false,13=>c.trunk=false,14=>c.rows=1,15=>c.max_tokens=129,_=>c.output_events=true};assert!(admit(&c).is_err());}
    }
}

/// Bind the captured view to the original fixed owner's actual minimal arena.
pub(crate) fn check_rank_kv_geometry(g:&hy4f_kernels::kv_dev::KvGeometry,owner:u8,request:u32,owned:&[u32],full_layers:&[u16])->Result<()> {
    if owner>=8 || request!=u32::from(owner) || owned!=[u32::from(owner)] || g.layers!=78 || full_layers.len()!=21 {
        return Err(error("actual fixed-owner KV placement or checkpoint scope changed"));
    }
    let cfg=crate::kv::KvConfig{layers:78,full_layers:full_layers.to_vec(),block_tokens:128,max_tokens:128,dtype:crate::kv::KvDtype::Bf16};
    let expected=crate::rank_arena::RankGeometry::derive(owner,8,1,1,8).map_err(|e|error(e.to_string()))?
        .device_geometry(&cfg).map_err(|e|error(e.to_string()))?;
    if *g!=expected {return Err(error(format!("actual minimal rank KV geometry changed: owner={owner} blocks={} stride={}",g.blocks,g.table_stride)));}
    Ok(())
}

/// The frozen Dense image's kernel symbol, as `native/r4_layer_graph/original_entry.hpp` spells it for
/// `cuModuleGetFunction` (`dense_host.hpp`). The image is pinned by file name, size and FNV-1a, and was built by
/// the line this tree was derived from, so its symbol keeps that line's namespace. A rename of the tree must not
/// rewrite it: a length-prefixed source name whose identifier changes length no longer parses, and a consistent
/// rename names a symbol the image does not have.
#[cfg(test)]
mod frozen_entry_name {
    const HEADER:&str=include_str!("../native/r4_layer_graph/original_entry.hpp");
    const NAMESPACE:&str="glm53_r4";
    const LEAD:&str="kernel_name[]=\"";

    fn kernel_name()->&'static str {
        let start=HEADER.find(LEAD).expect("kernel_name in the header")+LEAD.len();
        let len=HEADER[start..].find('"').expect("the closing quote");
        &HEADER[start..start+len]
    }

    /// A structural check of the Itanium C++ ABI mangling for the productions this symbol uses: nested names,
    /// source names, substitutions, template parameters, template arguments, packs, literals and builtin types.
    /// Collects the source names in order.
    struct Parser<'a> {s:&'a [u8],i:usize,names:Vec<&'a str>}
    impl<'a> Parser<'a> {
        fn peek(&self)->Option<u8> {self.s.get(self.i).copied()}
        fn eat(&mut self,c:u8)->Result<(),String> {
            if self.peek()==Some(c) {self.i+=1;Ok(())} else {Err(format!("expected '{}' at {}",c as char,self.i))}
        }
        fn number(&mut self)->Option<usize> {
            let start=self.i;
            while matches!(self.peek(),Some(b'0'..=b'9')) {self.i+=1;}
            std::str::from_utf8(&self.s[start..self.i]).ok()?.parse().ok()
        }
        fn source_name(&mut self)->Result<(),String> {
            let n=self.number().ok_or_else(||format!("a length at {}",self.i))?;
            let id=self.s.get(self.i..self.i+n).ok_or_else(||format!("an identifier past the end at {}",self.i))?;
            if n==0 || id[0].is_ascii_digit() || !id.iter().all(|c|c.is_ascii_alphanumeric()||*c==b'_') {
                return Err(format!("a malformed identifier at {}",self.i));
            }
            self.names.push(std::str::from_utf8(id).expect("ASCII"));
            self.i+=n;
            Ok(())
        }
        /// `S_`, `S<seq-id>_`, `T_`, `T<n>_`.
        fn reference(&mut self,lead:u8)->Result<(),String> {
            self.eat(lead)?;
            while matches!(self.peek(),Some(b'0'..=b'9'|b'A'..=b'Z')) {self.i+=1;}
            self.eat(b'_')
        }
        fn nested(&mut self)->Result<(),String> {
            self.eat(b'N')?;
            let mut parts=0;
            loop {
                match self.peek() {
                    Some(b'E') if parts>0 => {self.i+=1;return Ok(());}
                    Some(b'0'..=b'9') => self.source_name()?,
                    Some(c@(b'S'|b'T')) => self.reference(c)?,
                    Some(b'I') if parts>0 => self.template_args()?,
                    other => return Err(format!("{:?} in a nested name at {}",other.map(char::from),self.i)),
                }
                parts+=1;
            }
        }
        fn template_args(&mut self)->Result<(),String> {
            self.eat(b'I')?;
            while self.peek()!=Some(b'E') {self.template_arg()?;}
            self.eat(b'E')
        }
        fn template_arg(&mut self)->Result<(),String> {
            match self.peek() {
                Some(b'L') => {
                    self.i+=1;
                    self.ty()?;
                    if self.peek()==Some(b'n') {self.i+=1;}
                    self.number().ok_or_else(||format!("a literal value at {}",self.i))?;
                    self.eat(b'E')
                }
                Some(b'J') => {
                    self.i+=1;
                    while self.peek()!=Some(b'E') {self.template_arg()?;}
                    self.eat(b'E')
                }
                _ => self.ty(),
            }
        }
        fn ty(&mut self)->Result<(),String> {
            match self.peek() {
                Some(b'N') => self.nested(),
                Some(b'0'..=b'9') => {self.source_name()?;if self.peek()==Some(b'I') {self.template_args()?;}Ok(())}
                Some(c@(b'S'|b'T')) => {self.reference(c)?;if self.peek()==Some(b'I') {self.template_args()?;}Ok(())}
                Some(c) if b"vbcahstijlmxynofdegz".contains(&c) => {self.i+=1;Ok(())}
                other => Err(format!("{:?} for a type at {}",other.map(char::from),self.i)),
            }
        }
        /// `_Z`, the function template's nested name, then its bare function type (return type, parameters).
        fn encoding(&mut self)->Result<(),String> {
            self.eat(b'_')?;
            self.eat(b'Z')?;
            self.nested()?;
            while self.i<self.s.len() {self.ty()?;}
            Ok(())
        }
    }

    fn parse(name:&str)->Result<Vec<&str>,String> {
        let mut parser=Parser{s:name.as_bytes(),i:0,names:Vec::new()};
        parser.encoding()?;
        Ok(parser.names)
    }

    #[test]
    fn the_frozen_image_kernel_name_is_well_formed_and_keeps_its_build_namespace(){
        let names=parse(kernel_name()).expect("a well-formed mangled name");
        assert_eq!(names[..4],["cutlass","device_kernel",NAMESPACE,"cutlass_3x_gemm_fp8_blockwise"]);
        assert_eq!(names.last(),Some(&"Params"));
    }

    #[test]
    fn a_namespace_renamed_without_its_length_does_not_parse(){
        let renamed=kernel_name().replacen(&format!("8{NAMESPACE}"),"8hy4_r4",1);
        assert_ne!(renamed,kernel_name());
        assert!(parse(&renamed).is_err());
        // A consistent rename parses; the namespace assertion above is what ties the name to the image.
        assert!(parse(&kernel_name().replacen(&format!("8{NAMESPACE}"),"6hy4_r4",1)).is_ok());
    }
}
