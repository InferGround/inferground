//! `libhy4f_vit.so` opened at run time (dlopen), its C ABI as function pointers.
//!
//! The library (built on the host by hy4f-serve/tools/build-vit.py) links the CUDA runtime, cuBLASLt and the driver; it is
//! the only way this crate reaches CUDA. Opening it is the first CUDA-related action of a
//! process, so [`crate::guard::refuse_hidden_gpus`] must run before [`Lib::open`].
//! The structs mirror the headers in `models/hy4f/b200x8/native/p6_vit/` (vit_rt.h, vit_gemm.h,
//! vit_fmha.h, vit_norm_act.h) field for field; `layout_matches_the_headers` pins their sizes.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DeviceInfo {
    pub device: i32,
    pub sm_count: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub runtime_version: i32,
    pub driver_version: i32,
    pub total_bytes: u64,
    pub shared_optin_bytes: u64,
    pub name: [c_char; 256],
    pub pci_bus_id: [c_char; 32],
}

impl Default for DeviceInfo {
    fn default() -> Self {
        Self {
            device: 0,
            sm_count: 0,
            cc_major: 0,
            cc_minor: 0,
            runtime_version: 0,
            driver_version: 0,
            total_bytes: 0,
            shared_optin_bytes: 0,
            name: [0; 256],
            pci_bus_id: [0; 32],
        }
    }
}

/// `struct hy4f_vit_gemm_desc` (row-major contract of vit_gemm.h).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct GemmDesc {
    pub rows: i32,
    pub n: i32,
    pub cols_k: i32,
    pub batch: i32,
    pub ldx: i64,
    pub ldw: i64,
    pub ldc: i64,
    pub ldd: i64,
    pub stride_x: i64,
    pub stride_w: i64,
    pub stride_c: i64,
    pub stride_d: i64,
    pub beta_one: i32,
    pub bias: i32,
}

/// `struct hy4f_vit_gemm_algo_info`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GemmAlgoInfo {
    pub algo_id: i32,
    pub tile_id: i32,
    pub splitk_num: i32,
    pub reduction_scheme: i32,
    pub cta_swizzling: i32,
    pub custom_option: i32,
    pub stages_id: i32,
    pub inner_shape_id: i32,
    pub cluster_shape_id: i32,
    pub heuristic_results: i32,
    pub workspace_bytes: u64,
    pub waves_count: f32,
}

/// `struct hy4f_vit_fmha_problem`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FmhaProblem {
    pub qkv: *const c_void,
    pub o: *mut c_void,
    pub cu_seqlens_q: *const i32,
    pub cu_seqlens_kv: *const i32,
    pub seq_lens_kv: *const i32,
    pub batch: i32,
    pub max_seq_len: i32,
    pub sum_seq_len: i32,
    pub heads_q: i32,
    pub heads_kv: i32,
    pub softmax_scale: f64,
    pub sm_count: i32,
    pub enable_pdl: i32,
    pub scratch: *mut c_void,
}

/// `struct hy4f_vit_fmha_info`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FmhaInfo {
    pub kernel: *const c_char,
    pub cubin_sha256: *const c_char,
    pub shared_bytes: u32,
    pub threads: u32,
    pub step_q: u32,
    pub params_bytes: u32,
}

/// `struct hy4f_vit_fmha_func_attrs`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FmhaFuncAttrs {
    pub num_regs: i32,
    pub max_threads_per_block: i32,
    pub static_shared_bytes: i32,
    pub max_dynamic_shared_bytes: i32,
    pub ptx_version: i32,
    pub binary_version: i32,
    pub param_bytes: i32,
}

type Ptr = *mut c_void;
type CPtr = *const c_void;

macro_rules! table {
    ($( $field:ident : $sym:literal => fn($($arg:ty),*) $(-> $ret:ty)? ;)*) => {
        /// The entries of `libhy4f_vit.so`.
        pub struct Lib {
            _handle: Ptr,
            $( pub $field: unsafe extern "C" fn($($arg),*) $(-> $ret)?, )*
        }

        impl Lib {
            fn resolve(handle: Ptr) -> Result<Self> {
                Ok(Self {
                    _handle: handle,
                    $( $field: unsafe {
                        let p = sym(handle, $sym)?;
                        std::mem::transmute::<Ptr, unsafe extern "C" fn($($arg),*) $(-> $ret)?>(p)
                    }, )*
                })
            }
        }
    };
}

table! {
    rt_init: "hy4f_vit_rt_init" => fn(i32, *mut DeviceInfo) -> i32;
    rt_stream_create: "hy4f_vit_rt_stream_create" => fn(*mut Ptr) -> i32;
    rt_stream_destroy: "hy4f_vit_rt_stream_destroy" => fn(Ptr) -> i32;
    rt_stream_sync: "hy4f_vit_rt_stream_sync" => fn(Ptr) -> i32;
    rt_malloc: "hy4f_vit_rt_malloc" => fn(usize, *mut Ptr) -> i32;
    rt_free: "hy4f_vit_rt_free" => fn(Ptr) -> i32;
    rt_mem_info: "hy4f_vit_rt_mem_info" => fn(*mut usize, *mut usize) -> i32;
    rt_h2d: "hy4f_vit_rt_h2d" => fn(Ptr, CPtr, usize, Ptr) -> i32;
    rt_d2h: "hy4f_vit_rt_d2h" => fn(Ptr, CPtr, usize, Ptr) -> i32;
    rt_d2h_2d: "hy4f_vit_rt_d2h_2d" => fn(Ptr, usize, CPtr, usize, usize, usize, Ptr) -> i32;
    rt_d2d_2d: "hy4f_vit_rt_d2d_2d" => fn(Ptr, usize, CPtr, usize, usize, usize, Ptr) -> i32;
    rt_memset: "hy4f_vit_rt_memset" => fn(Ptr, i32, usize, Ptr) -> i32;
    rt_memset_d16_2d: "hy4f_vit_rt_memset_d16_2d" => fn(Ptr, usize, u16, usize, usize, Ptr) -> i32;
    rt_event_create: "hy4f_vit_rt_event_create" => fn(*mut Ptr) -> i32;
    rt_event_destroy: "hy4f_vit_rt_event_destroy" => fn(Ptr) -> i32;
    rt_event_record: "hy4f_vit_rt_event_record" => fn(Ptr, Ptr) -> i32;
    rt_event_sync: "hy4f_vit_rt_event_sync" => fn(Ptr) -> i32;
    rt_event_elapsed: "hy4f_vit_rt_event_elapsed" => fn(*mut f32, Ptr, Ptr) -> i32;
    rt_last_error: "hy4f_vit_rt_last_error" => fn() -> i32;
    rt_error_string: "hy4f_vit_rt_error_string" => fn(i32) -> *const c_char;
    gemm_open: "hy4f_vit_gemm_open" => fn(Ptr, usize, *mut Ptr) -> i32;
    gemm_close: "hy4f_vit_gemm_close" => fn(Ptr) -> i32;
    gemm_plan_create: "hy4f_vit_gemm_plan_create" => fn(Ptr, *const GemmDesc, CPtr, *mut Ptr, *mut GemmAlgoInfo) -> i32;
    gemm_plan_destroy: "hy4f_vit_gemm_plan_destroy" => fn(Ptr);
    gemm_run: "hy4f_vit_gemm_run" => fn(Ptr, Ptr, CPtr, CPtr, CPtr, Ptr, CPtr, Ptr) -> i32;
    gemm_versions: "hy4f_vit_gemm_versions" => fn(*mut u64, *mut u64) -> i32;
    fmha_params_bytes: "hy4f_vit_fmha_params_bytes" => fn() -> usize;
    fmha_describe: "hy4f_vit_fmha_describe" => fn(*mut FmhaInfo);
    fmha_open: "hy4f_vit_fmha_open" => fn(CPtr, usize, i32, *mut Ptr) -> i32;
    fmha_run: "hy4f_vit_fmha_run" => fn(Ptr, *const FmhaProblem, Ptr) -> i32;
    fmha_query: "hy4f_vit_fmha_query" => fn(Ptr, *mut FmhaFuncAttrs) -> i32;
    fmha_close: "hy4f_vit_fmha_close" => fn(Ptr);
    layernorm: "hy4f_vit_layernorm" => fn(CPtr, *const f32, *const f32, Ptr, u32, u32, i64, i64, f64, Ptr) -> i32;
    rmsnorm: "hy4f_vit_rmsnorm" => fn(CPtr, CPtr, Ptr, u32, u32, u32, u32, f64, i32, Ptr) -> i32;
    gelu_and_mul: "hy4f_vit_gelu_and_mul" => fn(Ptr, CPtr, i64, i32, i32, i32, Ptr) -> i32;
    norm_act_identity: "hy4f_vit_norm_act_identity" => fn() -> *const c_char;
}

fn dl_error() -> String {
    // SAFETY: dlerror returns a thread-local message or null.
    let e = unsafe { libc::dlerror() };
    if e.is_null() {
        "unknown dynamic loader error".to_owned()
    } else {
        // SAFETY: a non-null dlerror result is a NUL-terminated string.
        unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
    }
}

fn sym(handle: Ptr, name: &str) -> Result<Ptr> {
    let c = CString::new(name).map_err(|e| anyhow!("{e}"))?;
    // SAFETY: handle is a live dlopen handle and c a NUL-terminated name.
    let p = unsafe { libc::dlsym(handle, c.as_ptr()) };
    if p.is_null() {
        bail!("libhy4f_vit.so has no symbol {name}: {}", dl_error());
    }
    Ok(p)
}

// SAFETY: the library's entries are plain C functions; the handle is never closed.
unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}

impl Lib {
    /// Opens the library (RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE: it and the CUDA libraries it
    /// brings stay mapped until the process exits, so that no CUDA library is finalized while
    /// the primary context lives) and resolves every entry.
    pub fn open(path: &Path) -> Result<Self> {
        let c = CString::new(path.as_os_str().as_encoded_bytes()).context("library path holds a NUL byte")?;
        // SAFETY: c is a NUL-terminated path.
        let handle = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE) };
        if handle.is_null() {
            bail!("cannot open {}: {}", path.display(), dl_error());
        }
        Self::resolve(handle)
    }

    /// The text of a code the runtime entries returned.
    pub fn rt_message(&self, code: i32) -> String {
        // SAFETY: the entry returns a static NUL-terminated string.
        let p = unsafe { (self.rt_error_string)(code) };
        if p.is_null() {
            format!("code {code}")
        } else {
            // SAFETY: as above.
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }

    /// `Ok` for code 0, otherwise an error naming the step and the code's text (for codes of
    /// the runtime entries: cudaError_t, or the driver offset of vit_rt.h).
    pub fn check(&self, code: i32, what: &str) -> Result<()> {
        if code == 0 {
            Ok(())
        } else {
            bail!("{what} failed: code {code} ({})", self.rt_message(code))
        }
    }

    /// `Ok` for code 0, otherwise an error naming the step and the raw code (the attention
    /// entries return a CUresult or a negative HY4F_VIT_FMHA_* code, see vit_fmha.h).
    pub fn check_raw(&self, code: i32, what: &str) -> Result<()> {
        if code == 0 {
            Ok(())
        } else {
            bail!("{what} failed: code {code} (negative: rejected argument, see vit_fmha.h; positive: CUresult)")
        }
    }

    /// FlashInfer's identity compiled into the norm/activation glue.
    pub fn norm_act_identity(&self) -> String {
        // SAFETY: a static NUL-terminated string.
        let p = unsafe { (self.norm_act_identity)() };
        if p.is_null() {
            String::new()
        } else {
            // SAFETY: as above.
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }
}

// No Drop: the handle is opened with RTLD_NODELETE and kept until the process exits.

/// A C string the library returned, as Rust text.
pub(crate) fn c_text(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: the library returns NUL-terminated strings.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// A fixed C char array (NUL-terminated within) as Rust text.
pub fn c_array_text(a: &[c_char]) -> String {
    let bytes: Vec<u8> = a.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_the_headers() {
        // Sizes from the C headers' field lists (LP64): see vit_rt.h, vit_gemm.h, vit_fmha.h.
        assert_eq!(std::mem::size_of::<DeviceInfo>(), 6 * 4 + 2 * 8 + 256 + 32);
        assert_eq!(std::mem::size_of::<GemmDesc>(), 4 * 4 + 8 * 8 + 2 * 4);
        assert_eq!(std::mem::size_of::<GemmAlgoInfo>(), 10 * 4 + 8 + 8);
        assert_eq!(std::mem::size_of::<FmhaProblem>(), 5 * 8 + 5 * 4 + 4 + 8 + 2 * 4 + 8);
        assert_eq!(std::mem::offset_of!(FmhaProblem, softmax_scale), 64);
        assert_eq!(std::mem::offset_of!(FmhaProblem, scratch), 80);
        assert_eq!(std::mem::size_of::<FmhaInfo>(), 2 * 8 + 4 * 4);
        assert_eq!(std::mem::size_of::<FmhaFuncAttrs>(), 7 * 4);
    }

    #[test]
    fn opening_a_missing_library_fails_cleanly() {
        let err = Lib::open(Path::new("/nonexistent-dir/libhy4f_vit.so")).err().unwrap().to_string();
        assert!(err.contains("cannot open"), "{err}");
    }
}
