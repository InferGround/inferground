//! The Ulysses all-to-all: this line's NCCL transport, bound from
//! `cuda/h3-a2a-glue.cpp`.
//!
//! This is the ONE piece of the H3 parallel plan with no upstream implementation to
//! port into Rust. Upstream (vllm-omni, SGLang) reaches it through
//! `torch.distributed.all_to_all_single`, which on the NCCL backend is a grouped
//! `ncclSend`/`ncclRecv` pair loop over the per-peer split sizes; the glue is that
//! mechanism, and this module is its Rust face. The layout arithmetic stays in
//! `mxh3-engine`'s `dit/sp.rs` (`A2aPlan`), which is judged on the CPU without a device
//! -- so a failure here is a transport failure, not a protocol one.
//!
//! # Build modes
//!
//! The dependency is behind the `nccl-a2a` feature and is compiled only when a CUDA
//! toolchain is reachable, exactly like the FMHA closure: a CUDA-free host still builds
//! and tests this crate, and [`Exchange::open`] reports why it cannot run rather than
//! failing to link.
//!
//! # Why the buffers are host buffers
//!
//! The gate this serves is "does the real exchange reproduce the single machine", not
//! "how fast is the fabric" (that is P6). Staging through the device inside the glue
//! keeps the whole exchange to one call per direction and makes the recorded time an
//! honest host-staged time, which is what the G-3 record says it is.

/// The H3-authored glue TU this module binds (`cuda/h3-a2a-glue.cpp`).
///
/// Kept OUT of [`crate::closure::HOST_TUS`], which lists the closure's own host TUs: this
/// file belongs to the Ulysses transport, is added to the same `cc` build only under the
/// `nccl-a2a` feature, and must never be counted as one of the closure's sources.
pub const GLUE_TU: &str = "cuda/h3-a2a-glue.cpp";

#[cfg(feature = "cuda-ops")]
use crate::ops::DeviceSlice;

/// The C ABI of `cuda/h3-a2a-glue.cpp`.
///
/// Declared whenever the feature is on, so `cargo check --features nccl-a2a` type-checks
/// this side of the boundary even on a host whose build could not compile the glue. The
/// definitions are only linked where the glue itself was compiled.
#[cfg(feature = "nccl-a2a")]
#[allow(dead_code)]
mod ffi {
    use std::ffi::c_void;

    extern "C" {
        pub(super) fn mxh3_a2a_create(
            rank: i32,
            world: i32,
            device: i32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> *mut c_void;
        pub(super) fn mxh3_a2a_destroy(handle: *mut c_void);
        pub(super) fn mxh3_a2a_all_to_all(
            handle: *mut c_void,
            sendbuf: *const f32,
            recvbuf: *mut f32,
            send_counts: *const i32,
            recv_counts: *const i32,
            world: i32,
            elapsed_ms: *mut f32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_a2a_barrier(
            handle: *mut c_void,
            world: i32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_a2a_all_gather_bf16_dev(
            handle: *mut c_void,
            sendbuf: *const c_void,
            recvbuf: *mut c_void,
            send_elems: i64,
            world: i32,
            stream: *mut c_void,
            elapsed_ms: *mut f32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_a2a_all_to_all_bf16_dev(
            handle: *mut c_void,
            sendbuf: *const c_void,
            recvbuf: *mut c_void,
            send_counts: *const i32,
            recv_counts: *const i32,
            world: i32,
            stream: *mut c_void,
            elapsed_ms: *mut f32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_a2a_all_to_all_equal_bf16_async(
            handle: *mut c_void,
            sendbuf: *const c_void,
            recvbuf: *mut c_void,
            count: i64,
            stream: *mut c_void,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_a2a_p2p_group_bf16(
            handle: *mut c_void,
            n: i32,
            is_recv: *const i32,
            peers: *const i32,
            ptrs: *const *mut c_void,
            counts: *const i64,
            stream: *mut c_void,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_a2a_all_gather_f32_async(
            handle: *mut c_void,
            sendbuf: *const c_void,
            recvbuf: *mut c_void,
            count: i64,
            stream: *mut c_void,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_a2a_all_reduce_sum_bf16_async(
            handle: *mut c_void,
            sendbuf: *const c_void,
            recvbuf: *mut c_void,
            count: i64,
            stream: *mut c_void,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_a2a_scatter_heads_bf16_dev(
            handle: *mut c_void,
            blocks: *const c_void,
            out: *mut c_void,
            world: i32,
            own_rows: i32,
            local: i32,
            stream: *mut c_void,
            elapsed_ms: *mut f32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
        pub(super) fn mxh3_a2a_pack_qkv_bf16_dev(
            handle: *mut c_void,
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            out: *mut c_void,
            rows: i32,
            local: i32,
            stream: *mut c_void,
            elapsed_ms: *mut f32,
            info: *mut std::os::raw::c_char,
            info_len: i32,
        ) -> i32;
    }
}

/// Read the reason string the glue wrote into its fixed buffer.
///
/// Unused exactly when this host has no NCCL: the declarations still compile (that is the
/// point), but nothing calls them.
#[cfg(feature = "nccl-a2a")]
#[cfg_attr(ig_no_nccl, allow(dead_code))]
fn message(buffer: &[std::os::raw::c_char]) -> String {
    let bytes: Vec<u8> = buffer
        .iter()
        .take_while(|byte| **byte != 0)
        .map(|byte| *byte as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(all(feature = "nccl-a2a", not(ig_no_cuda), not(ig_no_nccl)))]
mod bound {
    use super::ffi::*;
    use super::message;
    #[cfg(feature = "cuda-ops")]
    use crate::ops::DeviceSlice;
    use std::ffi::c_void;

    pub(super) struct Comm {
        handle: *mut c_void,
        pub(super) world: usize,
    }

    // The handle is an opaque pointer owned by this struct alone; the collective calls it
    // guards are the only thing that touches it, and they are issued from one thread.
    unsafe impl Send for Comm {}

    impl Comm {
        pub(super) fn create(rank: usize, world: usize, device: usize) -> Result<Comm, String> {
            let mut info = [0 as std::os::raw::c_char; 512];
            let handle = unsafe {
                mxh3_a2a_create(
                    rank as i32,
                    world as i32,
                    device as i32,
                    info.as_mut_ptr(),
                    info.len() as i32,
                )
            };
            if handle.is_null() {
                return Err(format!("mxh3_a2a_create: {}", message(&info)));
            }
            Ok(Comm { handle, world })
        }

        pub(super) fn all_to_all(
            &self,
            send: &[f32],
            send_counts: &[i32],
            recv_counts: &[i32],
        ) -> Result<(Vec<f32>, f32), String> {
            let recv_elems: usize = recv_counts.iter().map(|count| *count as usize).sum();
            let mut recv = vec![0.0f32; recv_elems];
            let mut info = [0 as std::os::raw::c_char; 512];
            let mut elapsed = 0.0f32;
            let rc = unsafe {
                mxh3_a2a_all_to_all(
                    self.handle,
                    send.as_ptr(),
                    recv.as_mut_ptr(),
                    send_counts.as_ptr(),
                    recv_counts.as_ptr(),
                    self.world as i32,
                    &mut elapsed,
                    info.as_mut_ptr(),
                    info.len() as i32,
                )
            };
            if rc != 0 {
                return Err(format!("mxh3_a2a_all_to_all: {}", message(&info)));
            }
            Ok((recv, elapsed))
        }

        #[cfg(feature = "cuda-ops")]
        pub(super) fn all_gather_bf16_dev(
            &self,
            send: &dyn DeviceSlice,
            recv: &dyn DeviceSlice,
            send_elems: usize,
            stream: *mut c_void,
        ) -> Result<f32, String> {
            if send.bytes() < send_elems * 2 || recv.bytes() < send_elems * self.world * 2 {
                return Err(format!(
                    "mxh3_a2a_all_gather_bf16_dev: buffers too small (send {} recv {} for {} x {} bf16)",
                    send.bytes(),
                    recv.bytes(),
                    send_elems,
                    self.world
                ));
            }
            let mut info = [0 as std::os::raw::c_char; 512];
            let mut elapsed = 0.0f32;
            let rc = unsafe {
                mxh3_a2a_all_gather_bf16_dev(
                    self.handle,
                    send.as_ptr(),
                    recv.as_ptr(),
                    send_elems as i64,
                    self.world as i32,
                    stream,
                    &mut elapsed,
                    info.as_mut_ptr(),
                    info.len() as i32,
                )
            };
            if rc != 0 {
                return Err(format!("mxh3_a2a_all_gather_bf16_dev: {}", message(&info)));
            }
            Ok(elapsed)
        }

        pub(super) fn all_to_all_equal_bf16_async(
            &self,
            send: *const c_void,
            recv: *mut c_void,
            count: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            let mut info = [0 as std::os::raw::c_char; 512];
            let rc = unsafe {
                mxh3_a2a_all_to_all_equal_bf16_async(
                    self.handle,
                    send,
                    recv,
                    count as i64,
                    stream,
                    info.as_mut_ptr(),
                    info.len() as i32,
                )
            };
            if rc != 0 {
                return Err(format!("mxh3_a2a_all_to_all_equal_bf16_async: {}", message(&info)));
            }
            Ok(())
        }

        pub(super) fn p2p_group_bf16(&self, ops: &[super::P2p], stream: *mut c_void) -> Result<(), String> {
            let is_recv: Vec<i32> = ops.iter().map(|o| o.recv as i32).collect();
            let peers: Vec<i32> = ops.iter().map(|o| o.peer as i32).collect();
            let ptrs: Vec<*mut c_void> = ops.iter().map(|o| o.ptr).collect();
            let counts: Vec<i64> = ops.iter().map(|o| o.count as i64).collect();
            let mut info = [0 as std::os::raw::c_char; 512];
            let rc = unsafe {
                mxh3_a2a_p2p_group_bf16(
                    self.handle,
                    ops.len() as i32,
                    is_recv.as_ptr(),
                    peers.as_ptr(),
                    ptrs.as_ptr(),
                    counts.as_ptr(),
                    stream,
                    info.as_mut_ptr(),
                    info.len() as i32,
                )
            };
            if rc != 0 {
                return Err(format!("mxh3_a2a_p2p_group_bf16: {}", message(&info)));
            }
            Ok(())
        }

        pub(super) fn all_gather_f32_async(
            &self,
            send: *const c_void,
            recv: *mut c_void,
            count: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            let mut info = [0 as std::os::raw::c_char; 512];
            let rc = unsafe {
                mxh3_a2a_all_gather_f32_async(
                    self.handle,
                    send,
                    recv,
                    count as i64,
                    stream,
                    info.as_mut_ptr(),
                    info.len() as i32,
                )
            };
            if rc != 0 {
                return Err(format!("mxh3_a2a_all_gather_f32_async: {}", message(&info)));
            }
            Ok(())
        }

        pub(super) fn all_reduce_sum_bf16_async(
            &self,
            send: *const c_void,
            recv: *mut c_void,
            count: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            let mut info = [0 as std::os::raw::c_char; 512];
            let rc = unsafe {
                mxh3_a2a_all_reduce_sum_bf16_async(
                    self.handle,
                    send,
                    recv,
                    count as i64,
                    stream,
                    info.as_mut_ptr(),
                    info.len() as i32,
                )
            };
            if rc != 0 {
                return Err(format!("mxh3_a2a_all_reduce_sum_bf16_async: {}", message(&info)));
            }
            Ok(())
        }

        #[cfg(feature = "cuda-ops")]
        pub(super) fn all_to_all_bf16_dev(
            &self,
            send: &dyn DeviceSlice,
            recv: &dyn DeviceSlice,
            send_counts: &[i32],
            recv_counts: &[i32],
            stream: *mut c_void,
        ) -> Result<f32, String> {
            let send_elems: usize = send_counts.iter().map(|count| *count as usize).sum();
            let recv_elems: usize = recv_counts.iter().map(|count| *count as usize).sum();
            if send.bytes() < send_elems * 2 || recv.bytes() < recv_elems * 2 {
                return Err(format!(
                    "mxh3_a2a_all_to_all_bf16_dev: buffers too small (send {} for {} recv {} for {} bf16)",
                    send.bytes(),
                    send_elems,
                    recv.bytes(),
                    recv_elems
                ));
            }
            let mut info = [0 as std::os::raw::c_char; 512];
            let mut elapsed = 0.0f32;
            let rc = unsafe {
                mxh3_a2a_all_to_all_bf16_dev(
                    self.handle,
                    send.as_ptr(),
                    recv.as_ptr(),
                    send_counts.as_ptr(),
                    recv_counts.as_ptr(),
                    self.world as i32,
                    stream,
                    &mut elapsed,
                    info.as_mut_ptr(),
                    info.len() as i32,
                )
            };
            if rc != 0 {
                return Err(format!("mxh3_a2a_all_to_all_bf16_dev: {}", message(&info)));
            }
            Ok(elapsed)
        }

        #[cfg(feature = "cuda-ops")]
        pub(super) fn pack_qkv_bf16_dev(
            &self,
            q: &dyn DeviceSlice,
            k: &dyn DeviceSlice,
            v: &dyn DeviceSlice,
            out: &dyn DeviceSlice,
            rows: usize,
            local: usize,
            stream: *mut c_void,
        ) -> Result<f32, String> {
            let need_src = rows * local * 2;
            let need_out = rows * local * 3 * 2;
            if q.bytes() < need_src
                || k.bytes() < need_src
                || v.bytes() < need_src
                || out.bytes() < need_out
            {
                return Err(format!(
                    "mxh3_a2a_pack_qkv_bf16_dev: buffers too small (q {} k {} v {} out {} need {} {})",
                    q.bytes(),
                    k.bytes(),
                    v.bytes(),
                    out.bytes(),
                    need_src,
                    need_out
                ));
            }
            let mut info = [0 as std::os::raw::c_char; 512];
            let mut elapsed = 0.0f32;
            let rc = unsafe {
                mxh3_a2a_pack_qkv_bf16_dev(
                    self.handle,
                    q.as_ptr(),
                    k.as_ptr(),
                    v.as_ptr(),
                    out.as_ptr(),
                    rows as i32,
                    local as i32,
                    stream,
                    &mut elapsed,
                    info.as_mut_ptr(),
                    info.len() as i32,
                )
            };
            if rc != 0 {
                return Err(format!("mxh3_a2a_pack_qkv_bf16_dev: {}", message(&info)));
            }
            Ok(elapsed)
        }

        #[cfg(feature = "cuda-ops")]
        pub(super) fn scatter_heads_bf16_dev(
            &self,
            blocks: &dyn DeviceSlice,
            out: &dyn DeviceSlice,
            own_rows: usize,
            local: usize,
            stream: *mut c_void,
        ) -> Result<f32, String> {
            let need_in = self.world * own_rows * local * 2;
            let need_out = own_rows * self.world * local * 2;
            if blocks.bytes() < need_in || out.bytes() < need_out {
                return Err(format!(
                    "mxh3_a2a_scatter_heads_bf16_dev: buffers too small (blocks {} out {} need {} {})",
                    blocks.bytes(),
                    out.bytes(),
                    need_in,
                    need_out
                ));
            }
            let mut info = [0 as std::os::raw::c_char; 512];
            let mut elapsed = 0.0f32;
            let rc = unsafe {
                mxh3_a2a_scatter_heads_bf16_dev(
                    self.handle,
                    blocks.as_ptr(),
                    out.as_ptr(),
                    self.world as i32,
                    own_rows as i32,
                    local as i32,
                    stream,
                    &mut elapsed,
                    info.as_mut_ptr(),
                    info.len() as i32,
                )
            };
            if rc != 0 {
                return Err(format!(
                    "mxh3_a2a_scatter_heads_bf16_dev: {}",
                    message(&info)
                ));
            }
            Ok(elapsed)
        }

        pub(super) fn barrier(&self) -> Result<(), String> {
            let mut info = [0 as std::os::raw::c_char; 512];
            let rc = unsafe {
                mxh3_a2a_barrier(
                    self.handle,
                    self.world as i32,
                    info.as_mut_ptr(),
                    info.len() as i32,
                )
            };
            if rc != 0 {
                return Err(format!("mxh3_a2a_barrier: {}", message(&info)));
            }
            Ok(())
        }
    }

    impl Drop for Comm {
        fn drop(&mut self) {
            unsafe { mxh3_a2a_destroy(self.handle) };
        }
    }
}

#[cfg(not(all(feature = "nccl-a2a", not(ig_no_cuda), not(ig_no_nccl))))]
mod bound {
    #[cfg(feature = "cuda-ops")]
    use crate::ops::DeviceSlice;

    pub(super) struct Comm {
        pub(super) world: usize,
    }

    /// Nothing is linked in this build, so every call names WHICH condition is missing
    /// instead of pretending to have a communicator.
    fn unavailable() -> String {
        if !cfg!(feature = "nccl-a2a") {
            "this build was made without the nccl-a2a feature".to_string()
        } else if cfg!(ig_no_cuda) {
            "this host has no CUDA toolchain, so the Ulysses glue was not compiled".to_string()
        } else {
            "this host has no nccl.h, so the Ulysses glue was compiled out (ig_no_nccl)".to_string()
        }
    }

    impl Comm {
        /// Refuses, unless the fake device is on (`crate::fake`, no-CUDA rehearsals): then a communicator
        /// whose collectives check their ranges and move nothing.
        pub(super) fn create(_rank: usize, world: usize, _device: usize) -> Result<Comm, String> {
            if crate::fake::enabled() {
                return Ok(Comm { world });
            }
            Err(unavailable())
        }

        pub(super) fn all_to_all(
            &self,
            _send: &[f32],
            _send_counts: &[i32],
            _recv_counts: &[i32],
        ) -> Result<(Vec<f32>, f32), String> {
            Err(unavailable())
        }

        #[cfg(feature = "cuda-ops")]
        pub(super) fn all_gather_bf16_dev(
            &self,
            _send: &dyn DeviceSlice,
            _recv: &dyn DeviceSlice,
            _send_elems: usize,
            _stream: *mut std::ffi::c_void,
        ) -> Result<f32, String> {
            Err(unavailable())
        }

        pub(super) fn all_to_all_equal_bf16_async(
            &self,
            send: *const std::ffi::c_void,
            recv: *mut std::ffi::c_void,
            count: usize,
            _stream: *mut std::ffi::c_void,
        ) -> Result<(), String> {
            if crate::fake::enabled() {
                crate::fake::check_collective_args("mxh3_a2a_all_to_all_equal_bf16_async", send, recv, count)?;
                crate::fake::check(send as _, count * 2 * self.world, "all_to_all_equal_bf16 send")?;
                crate::fake::check(recv as _, count * 2 * self.world, "all_to_all_equal_bf16 recv")?;
                crate::fake::count_collective();
                return Ok(());
            }
            Err(unavailable())
        }

        pub(super) fn p2p_group_bf16(&self, ops: &[super::P2p], _stream: *mut std::ffi::c_void) -> Result<(), String> {
            if crate::fake::enabled() {
                if ops.is_empty() {
                    return Err("mxh3_a2a_p2p_group_bf16: bad arguments".into());
                }
                for (i, o) in ops.iter().enumerate() {
                    if o.ptr.is_null() || o.count == 0 || o.peer >= self.world {
                        return Err(format!("mxh3_a2a_p2p_group_bf16: bad transfer {i}"));
                    }
                    crate::fake::check(o.ptr as _, o.count * 2, if o.recv { "p2p recv" } else { "p2p send" })?;
                }
                crate::fake::count_collective();
                return Ok(());
            }
            Err(unavailable())
        }

        pub(super) fn all_gather_f32_async(
            &self,
            send: *const std::ffi::c_void,
            recv: *mut std::ffi::c_void,
            count: usize,
            _stream: *mut std::ffi::c_void,
        ) -> Result<(), String> {
            if crate::fake::enabled() {
                crate::fake::check_collective_args("mxh3_a2a_all_gather_f32_async", send, recv, count)?;
                crate::fake::check(send as _, count * 4, "all_gather_f32 send")?;
                crate::fake::check(recv as _, count * 4 * self.world, "all_gather_f32 recv")?;
                crate::fake::count_collective();
                return Ok(());
            }
            Err(unavailable())
        }

        pub(super) fn all_reduce_sum_bf16_async(
            &self,
            send: *const std::ffi::c_void,
            recv: *mut std::ffi::c_void,
            count: usize,
            _stream: *mut std::ffi::c_void,
        ) -> Result<(), String> {
            if crate::fake::enabled() {
                crate::fake::check_collective_args("mxh3_a2a_all_reduce_sum_bf16_async", send, recv, count)?;
                crate::fake::check(send as _, count * 2, "all_reduce_sum_bf16 send")?;
                crate::fake::check(recv as _, count * 2, "all_reduce_sum_bf16 recv")?;
                crate::fake::count_collective();
                return Ok(());
            }
            Err(unavailable())
        }

        #[cfg(feature = "cuda-ops")]
        pub(super) fn all_to_all_bf16_dev(
            &self,
            _send: &dyn DeviceSlice,
            _recv: &dyn DeviceSlice,
            _send_counts: &[i32],
            _recv_counts: &[i32],
            _stream: *mut std::ffi::c_void,
        ) -> Result<f32, String> {
            Err(unavailable())
        }

        #[cfg(feature = "cuda-ops")]
        pub(super) fn pack_qkv_bf16_dev(
            &self,
            _q: &dyn DeviceSlice,
            _k: &dyn DeviceSlice,
            _v: &dyn DeviceSlice,
            _out: &dyn DeviceSlice,
            _rows: usize,
            _local: usize,
            _stream: *mut std::ffi::c_void,
        ) -> Result<f32, String> {
            Err(unavailable())
        }

        #[cfg(feature = "cuda-ops")]
        pub(super) fn scatter_heads_bf16_dev(
            &self,
            _blocks: &dyn DeviceSlice,
            _out: &dyn DeviceSlice,
            _own_rows: usize,
            _local: usize,
            _stream: *mut std::ffi::c_void,
        ) -> Result<f32, String> {
            Err(unavailable())
        }

        pub(super) fn barrier(&self) -> Result<(), String> {
            if crate::fake::enabled() {
                crate::fake::count_collective();
                return Ok(());
            }
            Err(unavailable())
        }
    }
}

/// R4: one bf16 point-to-point transfer of an NCCL group ([`Exchange::p2p_group_bf16`]).
#[derive(Clone, Copy, Debug)]
pub struct P2p {
    /// A receive (else a send).
    pub recv: bool,
    pub peer: usize,
    pub ptr: *mut std::ffi::c_void,
    /// bf16 elements (> 0).
    pub count: usize,
}

/// This process's end of the exchange.
pub struct Exchange {
    comm: bound::Comm,
}

impl Exchange {
    /// Join the communicator as `rank` of `world`, owning local CUDA device `device`.
    ///
    /// The rendezvous is the file named by `MXH3_NCCL_ID_FILE`: rank 0 publishes the
    /// unique id, every other rank waits for it. Rank 0 must therefore reach this call
    /// first, which the eight-process runner arranges by starting rank 0 before the rest.
    pub fn open(rank: usize, world: usize, device: usize) -> Result<Exchange, String> {
        if world == 0 || rank >= world {
            return Err(format!(
                "Exchange::open: rank {rank} is outside world {world}"
            ));
        }
        Ok(Exchange {
            comm: bound::Comm::create(rank, world, device)?,
        })
    }

    /// The split all-to-all: `send` is the concatenation of the per-peer blocks in peer
    /// order, `recv` comes back the same way. Returns the received elements and the
    /// host-staged elapsed milliseconds.
    pub fn all_to_all(
        &self,
        send: &[f32],
        send_counts: &[i32],
        recv_counts: &[i32],
    ) -> Result<(Vec<f32>, f32), String> {
        if send_counts.len() != self.comm.world || recv_counts.len() != self.comm.world {
            return Err(format!(
                "Exchange::all_to_all: {} send and {} recv counts for world {}",
                send_counts.len(),
                recv_counts.len(),
                self.comm.world
            ));
        }
        if send_counts
            .iter()
            .chain(recv_counts.iter())
            .any(|count| *count < 0)
        {
            return Err("Exchange::all_to_all: negative split size".to_string());
        }
        let want: usize = send_counts.iter().map(|count| *count as usize).sum();
        if send.len() != want {
            return Err(format!(
                "Exchange::all_to_all: send buffer has {} elements, want {want}",
                send.len()
            ));
        }
        self.comm.all_to_all(send, send_counts, recv_counts)
    }

    /// Device-resident all-gather of `send_elems` bf16 elements per rank.
    #[cfg(feature = "cuda-ops")]
    pub fn all_gather_bf16_dev(
        &self,
        send: &dyn DeviceSlice,
        recv: &dyn DeviceSlice,
        send_elems: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<f32, String> {
        self.comm
            .all_gather_bf16_dev(send, recv, send_elems, stream)
    }

    /// Device-resident split all-to-all of bf16 elements.
    #[cfg(feature = "cuda-ops")]
    pub fn all_to_all_bf16_dev(
        &self,
        send: &dyn DeviceSlice,
        recv: &dyn DeviceSlice,
        send_counts: &[i32],
        recv_counts: &[i32],
        stream: *mut std::ffi::c_void,
    ) -> Result<f32, String> {
        if send_counts.len() != self.comm.world || recv_counts.len() != self.comm.world {
            return Err(format!(
                "Exchange::all_to_all_bf16_dev: {} send and {} recv counts for world {}",
                send_counts.len(),
                recv_counts.len(),
                self.comm.world
            ));
        }
        self.comm
            .all_to_all_bf16_dev(send, recv, send_counts, recv_counts, stream)
    }

    /// Equal-split bf16 all-to-all of raw device pointers (`count` elements per peer), enqueued on
    /// `stream` without any host synchronization (R1 S2: SGLang's in-block exchange).
    pub fn all_to_all_equal_bf16_async(
        &self,
        send: *const std::ffi::c_void,
        recv: *mut std::ffi::c_void,
        count: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        self.comm.all_to_all_equal_bf16_async(send, recv, count, stream)
    }

    /// R4: the transfers `ops` as ONE NCCL group on `stream`, in list order, without host synchronization. Every
    /// rank must issue its groups in the same order, and list the transfers to each peer in the order that peer
    /// lists the matching ones.
    pub fn p2p_group_bf16(&self, ops: &[P2p], stream: *mut std::ffi::c_void) -> Result<(), String> {
        self.comm.p2p_group_bf16(ops, stream)
    }

    /// The communicator's size.
    pub fn world(&self) -> usize {
        self.comm.world
    }

    /// fp32 all-gather of raw device pointers (`count` elements from each rank, rank-major into
    /// `recv`), enqueued on `stream` without host synchronization (R1 S3a: the final logits).
    pub fn all_gather_f32_async(
        &self,
        send: *const std::ffi::c_void,
        recv: *mut std::ffi::c_void,
        count: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        self.comm.all_gather_f32_async(send, recv, count, stream)
    }

    /// bf16 sum all-reduce of `count` elements (in place when `send == recv`), enqueued on `stream`
    /// without host synchronization (R1 S4c: the text encoder's row-parallel o_proj / down_proj).
    pub fn all_reduce_sum_bf16_async(
        &self,
        send: *const std::ffi::c_void,
        recv: *mut std::ffi::c_void,
        count: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        self.comm.all_reduce_sum_bf16_async(send, recv, count, stream)
    }

    /// Pack three `[rows, local]` q/k/v sections into `[rows, 3*local]` on device.
    #[cfg(feature = "cuda-ops")]
    pub fn pack_qkv_bf16_dev(
        &self,
        q: &dyn DeviceSlice,
        k: &dyn DeviceSlice,
        v: &dyn DeviceSlice,
        out: &dyn DeviceSlice,
        rows: usize,
        local: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<f32, String> {
        self.comm
            .pack_qkv_bf16_dev(q, k, v, out, rows, local, stream)
    }

    /// Scatter `[world, own_rows, local]` bf16 blocks into `[own_rows, world*local]`.
    #[cfg(feature = "cuda-ops")]
    pub fn scatter_heads_bf16_dev(
        &self,
        blocks: &dyn DeviceSlice,
        out: &dyn DeviceSlice,
        own_rows: usize,
        local: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<f32, String> {
        self.comm
            .scatter_heads_bf16_dev(blocks, out, own_rows, local, stream)
    }

    /// A collective point the ranks hold together, so a caller can attribute time between
    /// the exchanges rather than to whichever rank happened to finish first.
    pub fn barrier(&self) -> Result<(), String> {
        self.comm.barrier()
    }
}
