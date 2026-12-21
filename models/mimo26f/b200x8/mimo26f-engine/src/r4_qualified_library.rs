//! Actor-local loader for the exact prequalified model-local C ABI libraries.
//! The dlopen/dlsym sequence is the existing r4_grouped_moe loader's sequence.
use crate::{Error, Result};
use std::ffi::{c_char, c_void, CStr, CString};
use std::marker::PhantomData;
use std::path::{Component, Path};
use std::ptr::NonNull;
use std::rc::Rc;
use std::thread::{self, ThreadId};

#[derive(Clone, Copy)]
pub(crate) struct Identity {pub file: &'static str, pub bytes: usize, pub fnv1a64: u64}
fn error(message: impl AsRef<str>) -> Error {Error::new(format!("r4-qualified-library: {}",message.as_ref()))}

fn validate(directory: &Path, identity: Identity) -> Result<std::path::PathBuf> {
    if !directory.is_absolute() || directory.components().any(|c| matches!(c,Component::ParentDir))
        || Path::new(identity.file).file_name().and_then(|s|s.to_str())!=Some(identity.file) {
        return Err(error("absolute library directory and fixed leaf identity required"));
    }
    let path=directory.join(identity.file);
    let metadata=std::fs::symlink_metadata(&path).map_err(|e|error(e.to_string()))?;
    if !metadata.file_type().is_file() || metadata.len()!=identity.bytes as u64 {return Err(error("qualified library file type or extent mismatch"));}
    let raw=std::fs::read(&path).map_err(|e|error(e.to_string()))?;
    if raw.len()!=identity.bytes || crate::forward_device::fnv1a64_bytes(&raw)!=identity.fnv1a64 {
        return Err(error("qualified library byte identity mismatch"));
    }
    Ok(path)
}

#[cfg(target_os="linux")]
#[link(name="dl")]
extern "C" {
    fn dlopen(path:*const c_char,flags:i32)->*mut c_void;
    fn dlsym(handle:*mut c_void,name:*const c_char)->*mut c_void;
    fn dlclose(handle:*mut c_void)->i32;
    fn dlerror()->*const c_char;
}

#[allow(dead_code)]
pub(crate) struct Module {handle:NonNull<c_void>,owner:ThreadId,_actor:PhantomData<Rc<()>>}
#[allow(dead_code)]
impl Module {
    pub(crate) fn open(directory:&Path,identity:Identity)->Result<Self> {
        let path=validate(directory,identity)?;
        #[cfg(target_os="linux")]
        {
            let path=CString::new(path.to_str().ok_or_else(||error("library path must be UTF-8"))?).map_err(|_|error("NUL in library path"))?;
            NonNull::new(unsafe{dlopen(path.as_ptr(),2)}).map(|handle|Self{handle,owner:thread::current().id(),_actor:PhantomData}).ok_or_else(||error(Self::diagnostic()))
        }
        #[cfg(not(target_os="linux"))]
        {let _=path;Err(error("qualified runtime requires Linux"))}
    }
    pub(crate) fn check_owner(&self)->Result<()> {
        if self.owner!=thread::current().id(){return Err(error("foreign actor accessed a qualified module"));}Ok(())
    }
    #[cfg(target_os="linux")]
    fn diagnostic()->String {
        let raw=unsafe{dlerror()};if raw.is_null(){"dynamic library operation failed".into()}else{unsafe{CStr::from_ptr(raw)}.to_string_lossy().into_owned()}
    }
    pub(crate) fn process_symbol(name: &'static [u8]) -> Result<*mut c_void> {
        #[cfg(target_os = "linux")]
        {
            let name = CStr::from_bytes_with_nul(name).map_err(|_| error("invalid static C ABI symbol"))?;
            unsafe { dlerror(); }
            NonNull::new(unsafe { dlsym(std::ptr::null_mut(), name.as_ptr()) })
                .map(NonNull::as_ptr)
                .ok_or_else(|| error(Self::diagnostic()))
        }
        #[cfg(not(target_os = "linux"))]
        { let _ = name; Err(error("dynamic symbols require Linux")) }
    }
    pub(crate) fn symbol(&self,name:&'static [u8])->Result<*mut c_void> {
        self.check_owner()?;
        #[cfg(target_os="linux")]
        {
            let name=CStr::from_bytes_with_nul(name).map_err(|_|error("invalid static C ABI symbol"))?;
            unsafe{dlerror();}
            NonNull::new(unsafe{dlsym(self.handle.as_ptr(),name.as_ptr())}).map(NonNull::as_ptr).ok_or_else(||error(Self::diagnostic()))
        }
        #[cfg(not(target_os="linux"))]
        {let _=name;Err(error("dynamic symbols require Linux"))}
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        if self.check_owner().is_err(){std::process::abort();}
        #[cfg(target_os="linux")]
        if unsafe{dlclose(self.handle.as_ptr())}!=0 {eprintln!("r4-qualified-library: drained module unload failed");std::process::abort();}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn library_identity_refuses_corruption_wrong_extent_and_symlink_before_dlopen() {
        let unique=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let directory=std::env::temp_dir().join(format!("mimo26f-qualified-{}-{unique}",std::process::id()));std::fs::create_dir(&directory).unwrap();
        let path=directory.join("fixture.so");let raw=b"identity fixture, never executable";std::fs::write(&path,raw).unwrap();
        let identity=Identity{file:"fixture.so",bytes:raw.len(),fnv1a64:crate::forward_device::fnv1a64_bytes(raw)};
        assert!(validate(&directory,identity).is_ok());
        assert!(validate(&directory,Identity{bytes:raw.len()+1,..identity}).is_err());
        assert!(validate(&directory,Identity{fnv1a64:identity.fnv1a64^1,..identity}).is_err());
        assert!(validate(Path::new("relative"),identity).is_err());
        #[cfg(target_os="linux")]
        {
            let link=directory.join("linked.so");std::os::unix::fs::symlink(&path,&link).unwrap();
            assert!(validate(&directory,Identity{file:"linked.so",..identity}).is_err());std::fs::remove_file(link).unwrap();
        }
        std::fs::remove_file(path).unwrap();std::fs::remove_dir(directory).unwrap();
    }
}
