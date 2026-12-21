//! Owner-local child updates; source graphs and every actual resource retire last.
//! Lifecycle follows the existing SGLang-derived model-private segment family.
//! CUDA 13 performs the final child topology/insertion compatibility admission.
#![cfg_attr(mimo26f_no_cuda, allow(dead_code, unused_imports))]
use crate::{Error, Result, Stream};
use crate::host::RetainedGraph;
use std::ffi::c_void;
use std::rc::Rc;
use std::thread::{self, ThreadId};

pub struct Layer { pub layer: u32, pub graph: RetainedGraph }

/// A same-context parent whose real resource and source owners are held by value.
/// This owner cannot cross actor threads because it holds the actual Rc stream.
pub struct Parent<R> {
    resources: Option<R>,
    pre: Option<RetainedGraph>,
    cores: Vec<Layer>,
    post: Option<RetainedGraph>,
    stream: Rc<Stream>,
    parent: *mut c_void,
    executable: *mut c_void,
    core_node: *mut c_void,
    thread: ThreadId,
    device: i32,
    context: usize,
    poisoned: bool,
    cold_updates: u64,
    hot_updates: u64,
    launches: u64,
}

fn layers(values: impl Iterator<Item=u32>, count: usize) -> Result {
    if count != 75 || !values.eq(3..78) {
        return Err(Error("local parent requires all 75 original sparse layer sources in order"));
    }
    Ok(())
}

fn abort(message: &str) -> ! {
    eprintln!("local-parent: {message}; aborting with all actual graph/resource owners live");
    std::process::abort()
}

impl<R> Parent<R> {
    /// Construct and admit all actual child updates cold, then restore layer 3.
    ///
    /// # Safety
    /// `resources` must own every allocation, peer dependency, bank, CUDA context
    /// and loaded module referenced by these captures, including on Err/panic.
    /// No external actor may enqueue work against these owners. Every source
    /// must have been captured in the same insertion sequence on this exact
    /// actual stream. Original source graphs and parent nodes stay alive here.
    pub unsafe fn new(resources: R, stream: Rc<Stream>, pre: RetainedGraph,
        cores: Vec<Layer>, post: RetainedGraph) -> Result<Self>
    {
        if crate::is_stub_build() {
            return Err(Error("local parent construction requires actual CUDA"));
        }
        #[cfg(mimo26f_no_cuda)]
        { let _=(resources, stream, pre, cores, post); Err(Error("local parent requires actual CUDA")) }
        #[cfg(not(mimo26f_no_cuda))]
        {
            let context=crate::host::driver_context_identity()?;
            let mut state=Self { resources:Some(resources), pre:Some(pre), cores,
                post:Some(post), stream, parent:std::ptr::null_mut(), executable:std::ptr::null_mut(),
                core_node:std::ptr::null_mut(), thread:thread::current().id(),
                device:crate::current_device_index(), context, poisoned:false,
                cold_updates:0, hot_updates:0, launches:0 };
            state.admit()?;
            layers(state.cores.iter().map(|v|v.layer),state.cores.len())?;
            for graph in state.pre.iter().chain(state.cores.iter().map(|v|&v.graph)).chain(state.post.iter()) {
                let source=graph.source()?;
                if source.device()!=state.device || source.context()!=state.context
                    || !std::ptr::eq(source.stream(), &*state.stream) {
                    return Err(Error("local parent source is not on its actual shared owner stream/context"));
                }
            }
            let pre_source=unsafe { state.pre.as_ref().expect("owned pre").source()?.as_raw() };
            let core_source=unsafe { state.cores[0].graph.source()?.as_raw() };
            let post_source=unsafe { state.post.as_ref().expect("owned post").source()?.as_raw() };
            let made=crate::check_rt(unsafe { cudaGraphCreate(&mut state.parent,0) },"local cudaGraphCreate");
            if made.is_err() && !state.parent.is_null() {abort("failed GraphCreate returned an unknown parent");}
            made?;
            if state.parent.is_null() { return Err(Error("local GraphCreate returned a null parent")); }
            let mut nodes=[std::ptr::null_mut();3];
            for (i,child) in [pre_source,core_source,post_source].into_iter().enumerate() {
                let added=crate::check_rt(unsafe { cudaGraphAddChildGraphNode(&mut nodes[i],state.parent,
                    if i==0 {std::ptr::null()} else {&nodes[i-1]},usize::from(i!=0),child) },
                    "local cudaGraphAddChildGraphNode");
                if added.is_err() && !nodes[i].is_null() {abort("failed child creation returned an unknown node");}
                added?;
                if nodes[i].is_null() { return Err(Error("local child creation returned a null node")); }
            }
            state.core_node=nodes[1];
            unsafe {inspect_parent(state.parent,&nodes)}?;
            let made=crate::check_rt(unsafe { cudaGraphInstantiateWithFlags(&mut state.executable,state.parent,0) },
                "local cudaGraphInstantiateWithFlags");
            if made.is_err() && !state.executable.is_null() {abort("failed instantiate returned an unknown executable");}
            made?;
            if state.executable.is_null() { return Err(Error("local instantiate returned a null executable")); }
            // Every actual original source is submitted to CUDA's compatibility
            // validator, not inferred from matching node counts or fake IDs.
            for i in 0..state.cores.len() { state.update(i,true)?; }
            state.update(0,true)?;
            crate::check_rt(unsafe { cudaGraphUpload(state.executable,state.stream.as_raw()) },"local cudaGraphUpload")?;
            state.drain();
            Ok(state)
        }
    }

    fn admit(&self) -> Result {
        if self.poisoned || self.thread!=thread::current().id()
            || !(0..8).contains(&self.device)
            || crate::current_device_index()!=self.device
            || crate::host::driver_context_identity()?!=self.context {
            return Err(Error("local parent is poisoned or accessed by a foreign physical owner"));
        }
        if crate::CaptureGuard::active() || self.stream.is_capturing()? {
            return Err(Error("local child updates require the actual uncaptured owner stream"));
        }
        Ok(())
    }

    #[cfg(not(mimo26f_no_cuda))]
    fn update(&mut self, index: usize, cold: bool) -> Result {
        self.admit()?;
        let source=unsafe { self.cores[index].graph.source()?.as_raw() };
        let rc=unsafe { cudaGraphExecChildGraphNodeSetParams(self.executable,self.core_node,source) };
        if let Err(error)=crate::check_rt(rc,"local cudaGraphExecChildGraphNodeSetParams") {
            self.poisoned=true;
            return Err(error);
        }
        if cold {self.cold_updates+=1;} else {self.hot_updates+=1;}
        Ok(())
    }

    /// Select an original source for a future launch, then enqueue on its real stream.
    /// The caller must drain all eight replies before updating inputs or retiring peers.
    pub fn launch(&mut self, layer: u32) -> Result {
        self.admit()?;
        let index=layer.checked_sub(3).filter(|&v|v<75).ok_or(Error("local parent layer outside original sparse bank"))? as usize;
        #[cfg(mimo26f_no_cuda)]
        { let _=index; Err(Error("local graph launch requires actual CUDA")) }
        #[cfg(not(mimo26f_no_cuda))]
        {
            self.update(index,false)?;
            if let Err(error)=crate::check_rt(unsafe {cudaGraphLaunch(self.executable,self.stream.as_raw())},"local cudaGraphLaunch") {
                self.poisoned=true;
                return Err(error);
            }
            self.launches+=1;
            Ok(())
        }
    }

    /// Observe or update already completed real resources without changing any
    /// captured address, bank binding, module, context or actual stream owner.
    ///
    /// # Safety
    /// The callback must preserve every captured owner and physical binding.
    /// It must not replace, resize, move out or retire any referenced resource.
    /// Any newly queued work must remain on the retained actual owner stream.
    /// Every new GPU operand must also remain owned by these resources through
    /// actual completion, including callback failure or panic.
    pub unsafe fn with_completed_resources<T>(&mut self, callback:impl FnOnce(&mut R)->Result<T>)->Result<T> {
        self.admit()?;self.drain();
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
            callback(self.resources.as_mut().ok_or(Error("local parent lost its actual resource owner"))?)
        }));
        self.drain();
        match result {
            Ok(value)=>{if value.is_err(){self.poisoned=true;}value},
            Err(payload)=>{self.poisoned=true;std::panic::resume_unwind(payload)},
        }
    }

    pub fn counts(&self) -> [u64;3] { [self.cold_updates,self.hot_updates,self.launches] }

    /// Actual immutable identities for a bound raw-artifact qualification record.
    pub fn native_identity(&self) -> Result<[usize;6]> {
        self.admit()?;
        Ok([self.device as usize,self.context,self.stream.as_raw() as usize,
            self.parent as usize,self.executable as usize,self.core_node as usize])
    }

    /// Completion errors never unwind through any referenced owner.
    pub fn drain(&self) {
        if self.thread!=thread::current().id() || crate::current_device_index()!=self.device
            || crate::host::driver_context_identity().ok()!=Some(self.context) {
            abort("final completion reached a foreign physical owner");
        }
        #[cfg(not(mimo26f_no_cuda))]
        if unsafe {cudaStreamSynchronize(self.stream.as_raw())}!=0 {abort("actual final stream completion failed");}
    }
}

#[cfg(not(mimo26f_no_cuda))]
unsafe fn inspect_parent(parent:*mut c_void, expected:&[*mut c_void;3])->Result {
    let mut count=0;
    crate::check_rt(unsafe {cudaGraphGetNodes(parent,std::ptr::null_mut(),&mut count)},"local graph node count")?;
    if count!=3 {return Err(Error("local parent must contain three actual child nodes"));}
    let mut nodes=[std::ptr::null_mut();3];
    crate::check_rt(unsafe {cudaGraphGetNodes(parent,nodes.as_mut_ptr(),&mut count)},"local graph node inventory")?;
    if count!=3 || nodes.iter().any(|v|v.is_null())
        || nodes.iter().enumerate().any(|(i,n)|nodes[..i].contains(n))
        || expected.iter().any(|v|!nodes.contains(v)) {return Err(Error("local parent node inventory changed"));}
    for node in nodes {
        let mut kind=-1;
        crate::check_rt(unsafe {cudaGraphNodeGetType(node,&mut kind)},"local graph child type")?;
        if kind!=4 {return Err(Error("local parent contains a non-child operation"));}
    }
    let mut count=0;
    crate::check_rt(unsafe {cudaGraphGetEdges(parent,std::ptr::null_mut(),std::ptr::null_mut(),std::ptr::null_mut(),&mut count)},"local graph edge count")?;
    if count!=2 {return Err(Error("local parent must contain exactly two dependency edges"));}
    let mut from=[std::ptr::null_mut();2];let mut to=from;let mut data=[[0u8;8];2];
    crate::check_rt(unsafe {cudaGraphGetEdges(parent,from.as_mut_ptr(),to.as_mut_ptr(),data.as_mut_ptr().cast(),&mut count)},"local graph actual edges")?;
    let edges=[(from[0],to[0]),(from[1],to[1])];
    if count!=2 || data!=[[0;8];2] || !edges.contains(&(expected[0],expected[1]))
        || !edges.contains(&(expected[1],expected[2])) {return Err(Error("local parent is not the actual pre/core/post chain"));}
    Ok(())
}

impl<R> Drop for Parent<R> {
    fn drop(&mut self) {
        self.drain();
        #[cfg(not(mimo26f_no_cuda))]
        unsafe {
            if !self.executable.is_null() && cudaGraphExecDestroy(self.executable)!=0 {abort("parent executable retirement failed");}
            if !self.parent.is_null() && cudaGraphDestroy(self.parent)!=0 {abort("parent source retirement failed");}
        }
        self.executable=std::ptr::null_mut();self.parent=std::ptr::null_mut();
        drop(self.pre.take());self.cores.clear();drop(self.post.take());
        drop(self.resources.take());
    }
}

#[cfg(not(mimo26f_no_cuda))]
extern "C" {
    fn cudaGraphCreate(graph:*mut *mut c_void,flags:u32)->i32;
    fn cudaGraphAddChildGraphNode(node:*mut *mut c_void,graph:*mut c_void,dependencies:*const *mut c_void,count:usize,child:*mut c_void)->i32;
    fn cudaGraphInstantiateWithFlags(exec:*mut *mut c_void,graph:*mut c_void,flags:u64)->i32;
    fn cudaGraphExecChildGraphNodeSetParams(exec:*mut c_void,node:*mut c_void,child:*mut c_void)->i32;
    fn cudaGraphUpload(exec:*mut c_void,stream:*mut c_void)->i32;
    fn cudaGraphLaunch(exec:*mut c_void,stream:*mut c_void)->i32;
    fn cudaStreamSynchronize(stream:*mut c_void)->i32;
    fn cudaGraphExecDestroy(exec:*mut c_void)->i32;
    fn cudaGraphDestroy(graph:*mut c_void)->i32;
    fn cudaGraphGetNodes(graph:*mut c_void,nodes:*mut *mut c_void,count:*mut usize)->i32;
    fn cudaGraphNodeGetType(node:*mut c_void,kind:*mut i32)->i32;
    fn cudaGraphGetEdges(graph:*mut c_void,from:*mut *mut c_void,to:*mut *mut c_void,data:*mut c_void,count:*mut usize)->i32;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_sparse_bank_refuses_missing_duplicate_reordered_and_dense_layers() {
        layers(3..78,75).unwrap();
        for bad in [vec![],(3..77).collect(),(2..77).collect(),(3..79).collect()] {
            assert!(layers(bad.iter().copied(),bad.len()).is_err());
        }
        let mut bad:Vec<_>=(3..78).collect();bad[7]=bad[6];assert!(layers(bad.into_iter(),75).is_err());
        let mut bad:Vec<_>=(3..78).collect();bad.swap(5,6);assert!(layers(bad.into_iter(),75).is_err());
    }
    #[test]
    fn parent_retains_actual_affine_stream_and_cannot_be_sent_or_shared() {
        trait AmbiguousIfSend<A> {fn marker(){}}
        impl<T:?Sized> AmbiguousIfSend<()> for T {}
        impl<T:?Sized+Send> AmbiguousIfSend<u8> for T {}
        let _=<Parent<()> as AmbiguousIfSend<_>>::marker;
        trait AmbiguousIfSync<A> {fn marker(){}}
        impl<T:?Sized> AmbiguousIfSync<()> for T {}
        impl<T:?Sized+Sync> AmbiguousIfSync<u8> for T {}
        let _=<Parent<()> as AmbiguousIfSync<_>>::marker;
    }
}
