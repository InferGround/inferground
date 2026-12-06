//! The resident Engram table and its fetch: Rust bindings over
//! `csrc/d41f_abi_engram_table.h`.
//!
//! What this module is
//! -------------------
//! The reference's Engram runtime writes each rank's sharded table rows into a
//! resident buffer once at init and every forward gathers the hashed rows from
//! the device (`engram.py:195-212`, `:214-219`; `vendor/DeepEP/csrc/buffers/
//! engram.hpp:109-155`, `:157-249`). This port had no such buffer: `model40::
//! gather_rows` opened the checkpoint and issued one positioned read per row
//! every forward. This module is the buffer's Rust face. The transport is the
//! one difference, and it is documented at the C header: one POSIX shared
//! mapping pinned for the device instead of DeepEP's NCCL-GIN RDMA, because the
//! port has no DeepEP comm context and deliberately links no NCCL.
//!
//! Two layers, two lifetimes
//! -------------------------
//! `ResidentTable` is the mapping: create/attach, pin, release. The CLI owns one
//! per process and keeps it for the whole run. `fetch` is the per-forward call:
//! it takes the index tensor and the per-layer receive regions and returns
//! nothing, exactly like `EngramBuffer.fetch` returning hooks the layers wait
//! on. A device build launches one kernel for every layer; a host build runs the
//! same addressing and conversion on the CPU, which is the path the boundary
//! tests take.
//!
//! Safety
//! ------
//! Every pointer handed to C is either owned by a live Rust allocation for the
//! call or by the mapping this module owns. The mapping outlives every fetch
//! because `ResidentTable` is not `Copy` and the CLI keeps it alive in `Weights`.
//! A fetch never frees or moves the table.

use core::ffi::{c_char, c_void};

use crate::last_error;

/// Largest rank count the C layout addresses (`D41F_ENGRAM_MAX_RANKS`).
pub const MAX_RANKS: usize = 8;
/// Largest layer count one fetch covers (`D41F_ENGRAM_MAX_LAYERS`).
pub const MAX_LAYERS: usize = 8;

/// `d41f_engram_table`, field for field.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TableHandle {
    pub host: *mut c_void,
    pub device: *mut c_void,
    pub bytes: i64,
    pub pinned: i32,
    pub reserved: i32,
}

/// `d41f_engram_layer`, field for field. The window arrays are passed by value,
/// so the kernel sees the same eight addresses the CPU body indexes; there is no
/// second, device-side array to keep in sync.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FetchLayer {
    pub weight_window: [*const c_void; MAX_RANKS],
    pub scale_window: [*const c_void; MAX_RANKS],
    pub fetched: *mut c_void,
    pub fetched_sf: *mut f32,
    pub rows_per_rank: i64,
    pub master_rows: i64,
}

impl FetchLayer {
    pub fn empty() -> Self {
        Self {
            weight_window: [core::ptr::null(); MAX_RANKS],
            scale_window: [core::ptr::null(); MAX_RANKS],
            fetched: core::ptr::null_mut(),
            fetched_sf: core::ptr::null_mut(),
            rows_per_rank: 0,
            master_rows: 0,
        }
    }
}

/// `d41f_engram_fetch_args`, field for field.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FetchArgs {
    pub indices: *const i32,
    pub num_layers: i32,
    pub num_tokens: i32,
    pub entries_per_token: i32,
    pub row_bytes: i32,
    pub sf_cols: i32,
    pub layers: [FetchLayer; MAX_LAYERS],
}

impl FetchArgs {
    pub fn empty() -> Self {
        Self {
            indices: core::ptr::null(),
            num_layers: 0,
            num_tokens: 0,
            entries_per_token: 0,
            row_bytes: 256,
            sf_cols: 8,
            layers: [FetchLayer::empty(); MAX_LAYERS],
        }
    }
}

#[cfg(not(ds41f_shim_stub))]
extern "C" {
    fn d41f_engram_table_open(
        path: *const c_char,
        bytes: i64,
        out: *mut TableHandle,
    ) -> i32;
    fn d41f_engram_table_pin(table: *mut TableHandle) -> i32;
    fn d41f_engram_table_release(table: *mut TableHandle) -> i32;
    fn d41f_engram_fetch(args: *const FetchArgs, stream: *mut c_void) -> i32;
    fn d41f_engram_fetch_host(args: *const FetchArgs) -> i32;
}

/// A build without a C++ compiler has no archive to link, so the table cannot
/// exist there. The stubs keep the module compiling and make the refusal name
/// the build instead of failing at link time.
#[cfg(ds41f_shim_stub)]
unsafe fn d41f_engram_table_open(
    _path: *const c_char,
    _bytes: i64,
    _out: *mut TableHandle,
) -> i32 {
    -1
}
#[cfg(ds41f_shim_stub)]
unsafe fn d41f_engram_table_pin(_table: *mut TableHandle) -> i32 {
    -1
}
#[cfg(ds41f_shim_stub)]
unsafe fn d41f_engram_table_release(_table: *mut TableHandle) -> i32 {
    0
}
#[cfg(ds41f_shim_stub)]
unsafe fn d41f_engram_fetch(_args: *const FetchArgs, _stream: *mut c_void) -> i32 {
    -1
}
#[cfg(ds41f_shim_stub)]
unsafe fn d41f_engram_fetch_host(_args: *const FetchArgs) -> i32 {
    -1
}

/// One shared table mapping.
///
/// Drop releases it; a release error is reported by `Drop::drop` only as a
/// process-level warning, because a failed unmap at teardown cannot change a
/// measurement and panicking in a destructor is worse than leaking at exit.
pub struct ResidentTable {
    handle: TableHandle,
}

// The handle is a process-wide mapping; the CLI uses one per process and never
// shares it across threads. Sending the pointer value is safe for the same
// reason a raw pointer is: it is not dereferenced on another thread here.
unsafe impl Send for ResidentTable {}

impl ResidentTable {
    /// Creates or attaches `path` with exactly `bytes` bytes.
    pub fn open(path: &std::path::Path, bytes: usize) -> Result<Self, String> {
        let text = path.to_string_lossy().into_owned();
        let path_c = std::ffi::CString::new(text.as_bytes())
            .map_err(|_| format!("engram table path contains a NUL: {text}"))?;
        let mut handle =
            TableHandle { host: core::ptr::null_mut(), device: core::ptr::null_mut(), bytes: 0, pinned: 0, reserved: 0 };
        let status = unsafe {
            d41f_engram_table_open(path_c.as_ptr(), bytes as i64, &mut handle as *mut TableHandle)
        };
        if status != 0 {
            return Err(last_error());
        }
        if handle.host.is_null() || handle.bytes != bytes as i64 {
            return Err(format!(
                "engram table open reported success but returned {} bytes and {} host pointer",
                handle.bytes,
                if handle.host.is_null() { "a null" } else { "a" }
            ));
        }
        Ok(Self { handle })
    }

    /// Makes the mapping device-visible. In a host build this is a no-op that
    /// leaves `pinned == 0`, which the caller records in the manifest.
    pub fn pin(&mut self) -> Result<(), String> {
        let status = unsafe { d41f_engram_table_pin(&mut self.handle as *mut TableHandle) };
        if status != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn host_ptr(&self) -> *mut c_void {
        self.handle.host
    }

    pub fn device_ptr(&self) -> *mut c_void {
        self.handle.device
    }

    pub fn bytes(&self) -> usize {
        self.handle.bytes as usize
    }

    pub fn pinned(&self) -> bool {
        self.handle.pinned != 0
    }

    /// The addresses the fetch should read: device pointers in a device build,
    /// host pointers in a host build. One place decides, so the two paths cannot
    /// disagree about which address space the windows live in.
    pub fn fetch_base(&self) -> *mut c_void {
        if self.pinned() {
            self.device_ptr()
        } else {
            self.host_ptr()
        }
    }
}

impl Drop for ResidentTable {
    fn drop(&mut self) {
        let status = unsafe { d41f_engram_table_release(&mut self.handle as *mut TableHandle) };
        if status != 0 {
            eprintln!("ds41f-shim: engram table release failed: {}", last_error());
        }
    }
}

/// Runs one fetch. The caller owns every pointer in `args` for the call.
///
/// # Safety
///
/// Every pointer in `args` must be valid for the fetch on `stream` (or the host body
/// when `stream` is null), and stay alive until the stream reaches it.
pub unsafe fn fetch(args: &FetchArgs, stream: *mut c_void) -> Result<(), String> {
    let status = unsafe { d41f_engram_fetch(args as *const FetchArgs, stream) };
    if status != 0 {
        return Err(last_error());
    }
    Ok(())
}

/// The CPU body of the fetch, whatever the build. Used by the load-time self
/// check before the mapping is pinned; it never enters CUDA.
pub fn fetch_host(args: &FetchArgs) -> Result<(), String> {
    let status = unsafe { d41f_engram_fetch_host(args as *const FetchArgs) };
    if status != 0 {
        return Err(last_error());
    }
    Ok(())
}
