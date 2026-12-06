//! Native MegaMoE bridge ABI and pinned Linux artifact loader.
use super::Result;
use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    fs::{self, File, Metadata},
    os::unix::{ffi::OsStrExt, fs::MetadataExt},
    path::Path,
    process::{Command, Stdio},
    ptr::NonNull,
};

pub(super) const EP_RANKS: usize = 8;
pub(super) const INPUT_VIEWS: usize = 5;
pub(super) const W4A8: i32 = 0;
pub(super) const W4A4: i32 = 1;
pub(super) const I8: i32 = 1;
pub(super) const I32: i32 = 3;
pub(super) const I64: i32 = 4;
pub(super) const BF16: i32 = 5;
pub(super) const F32: i32 = 6;
pub(super) const FP8_E4M3: i32 = 7;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Tensor {
    pub data: *mut c_void,
    pub bytes: u64,
    pub sizes: [i64; 3],
    pub strides: [i64; 3],
    pub ndim: i32,
    pub dtype: i32,
}
impl Tensor {
    pub(super) const fn empty() -> Self {
        Self {
            data: std::ptr::null_mut(),
            bytes: 0,
            sizes: [0; 3],
            strides: [0; 3],
            ndim: 0,
            dtype: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Plan {
    pub workspace_bytes: u64,
    pub requested_tokens: i32,
    pub aligned_tokens: i32,
    pub device: i32,
    pub mode: i32,
    pub num_sms: i32,
    pub num_shared: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct PeerMap {
    pub addresses: [u64; EP_RANKS],
    pub mapped_bytes: u64,
    pub ep_rank: i32,
    pub device: i32,
}

#[repr(C)]
pub(super) struct Weights {
    pub l1: Tensor,
    pub l1_scale: Tensor,
    pub l2: Tensor,
    pub l2_scale: Tensor,
    pub shared_l1: Tensor,
    pub shared_l1_scale: Tensor,
    pub shared_l2: Tensor,
    pub shared_l2_scale: Tensor,
}

pub(super) enum Session {}
pub(super) enum Vmm {}
pub(super) enum Producer {}

pub(super) type ErrorFn = unsafe extern "C" fn() -> *const c_char;

pub(super) fn checked(status: c_int, error: ErrorFn, operation: &str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let message = unsafe { error() };
    let detail = if message.is_null() {
        "missing C bridge diagnostic".into()
    } else {
        unsafe { CStr::from_ptr(message) }.to_string_lossy()
    };
    Err(format!("MegaMoE {operation} failed ({status}): {detail}").into())
}

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

fn dl_error(operation: &str) -> Box<dyn std::error::Error> {
    let pointer = unsafe { dlerror() };
    let detail = if pointer.is_null() {
        "missing dlerror".into()
    } else {
        unsafe { CStr::from_ptr(pointer) }.to_string_lossy()
    };
    format!("MegaMoE {operation}: {detail}").into()
}

pub(super) struct Library(NonNull<c_void>);

impl Library {
    pub(super) fn open(path: &CStr) -> Result<Self> {
        const RTLD_NOW: c_int = 2;
        const RTLD_NODELETE: c_int = 0x1000;
        NonNull::new(unsafe { dlopen(path.as_ptr(), RTLD_NOW | RTLD_NODELETE) })
            .map(Self)
            .ok_or_else(|| dl_error("dlopen"))
    }

    /// Safety: T must be the exact function pointer type exported by this name.
    pub(super) unsafe fn symbol<T: Copy>(&self, name: &CStr) -> Result<T> {
        if std::mem::size_of::<T>() != std::mem::size_of::<*mut c_void>() {
            return Err("MegaMoE function pointer size differs".into());
        }
        unsafe { dlerror() };
        let pointer = unsafe { dlsym(self.0.as_ptr(), name.as_ptr()) };
        if pointer.is_null() {
            return Err(dl_error(&format!("dlsym {}", name.to_string_lossy())));
        }
        Ok(unsafe { std::mem::transmute_copy(&pointer) })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { dlclose(self.0.as_ptr()) };
    }
}

pub(super) fn path_cstring(path: &Path) -> Result<CString> {
    if !path.is_absolute() || path.canonicalize()? != path {
        return Err(format!(
            "MegaMoE requires a canonical absolute path: {}",
            path.display()
        )
        .into());
    }
    Ok(CString::new(path.as_os_str().as_bytes())?)
}

fn identity(info: &Metadata) -> (u64, u64, u64, i64, i64) {
    (
        info.dev(),
        info.ino(),
        info.len(),
        info.mtime(),
        info.mtime_nsec(),
    )
}

pub(super) fn verified_elf(path: &Path, expected_sha: &str) -> Result<CString> {
    let name = path_cstring(path)?;
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file()
        || expected_sha.len() != 64
        || !expected_sha
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err("Invalid MegaMoE ELF identity".into());
    }
    let result = Command::new("/usr/bin/sha256sum")
        .stdin(Stdio::from(file))
        .output()?;
    let hash = std::str::from_utf8(&result.stdout)?
        .split_ascii_whitespace()
        .next();
    if !result.status.success()
        || hash != Some(expected_sha)
        || identity(&metadata) != identity(&fs::metadata(path)?)
    {
        return Err(format!("MegaMoE ELF digest or identity differs: {}", path.display()).into());
    }
    Ok(name)
}

pub(super) const fn pt_stream() -> *mut c_void {
    // CUDA's cudaStreamPerThread sentinel, matching DeviceBuf and the native FFN.
    std::ptr::without_provenance_mut(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_native_bridge_c_abi() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!((size_of::<Tensor>(), align_of::<Tensor>()), (72, 8));
        assert_eq!(offset_of!(Tensor, strides), 40);
        assert_eq!(offset_of!(Tensor, dtype), 68);
        assert_eq!(size_of::<Plan>(), 32);
        assert_eq!(size_of::<PeerMap>(), 80);
        assert_eq!(size_of::<Weights>(), 576);
        assert_eq!(pt_stream().addr(), 2);
    }
}
