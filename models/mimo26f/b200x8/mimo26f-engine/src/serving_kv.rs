//! Eager owner bridge from packed batch plans to the qualified MLA KV scatter.
//! This is a leaf seam, not a full-model forward or an asynchronous retirement gate.
use crate::forward_device::sync_kernel_writes;
use crate::r4_qualified_library::{Identity, Module};
use crate::rank_arena::ArenaDevice;
use crate::serving_batch::PackedBatch;
use crate::{Error, Result};
use mimo26f_kernels::host::{current_device_index, DeviceBuf, Event, Stream};
use mimo26f_kernels::CaptureGuard;
use std::ffi::c_void;
use std::path::Path;
use std::thread::{self, ThreadId};

const LATENT: usize = 512;
const ROPE: usize = 64;
const ROW_BYTES: usize = (LATENT + ROPE) * 2;
const MAX_ROWS: usize = 1024;

type Store = unsafe extern "C" fn(
    *mut c_void,
    *const u16,
    usize,
    *const u16,
    usize,
    *const i64,
    usize,
    u32,
    *mut u16,
    u32,
    usize,
    *mut u32,
) -> i32;
type Preload = unsafe extern "C" fn() -> i32;

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("serving-kv: {message}"))
}

fn geometry(rows: usize, latent: usize, rope: usize, cache: usize) -> Result<u32> {
    if rows > MAX_ROWS {
        return Err(error("packed row count exceeds 1024"));
    }
    if latent < rows * LATENT * 2 || rope < rows * ROPE * 2 {
        return Err(error("actual input buffer does not cover the packed rows"));
    }
    if cache == 0 || !cache.is_multiple_of(ROW_BYTES) || cache / ROW_BYTES > i32::MAX as usize {
        return Err(error(
            "cache must contain complete physically addressable BF16 MLA rows",
        ));
    }
    Ok((cache / ROW_BYTES) as u32)
}

/// The identity is supplied by a hash-verified qualification manifest.
#[derive(Clone, Copy, Debug)]
pub struct LibraryIdentity {
    pub bytes: usize,
    pub fnv1a64: u64,
}

pub struct Runtime {
    rank: u8,
    device: i32,
    actor: ThreadId,
    stream: usize,
    capacity: usize,
    locations: DeviceBuf,
    flags: DeviceBuf,
    complete: Event,
    pending: bool,
    poisoned: bool,
    store: Store,
    module: Module,
}

impl Runtime {
    /// Prepare only outside capture, on the eventual caller's rank and actor.
    pub fn open(
        directory: &Path,
        identity: LibraryIdentity,
        stream: &Stream,
        capacity: usize,
        rank: u8,
    ) -> Result<Self> {
        if mimo26f_kernels::is_stub_build() {
            return Err(error(
                "a CUDA build is required; metadata tests cannot qualify GPU writes",
            ));
        }
        if rank >= 8
            || capacity == 0
            || capacity > MAX_ROWS
            || stream.as_raw().is_null()
            || CaptureGuard::active()
            || stream.is_capturing().map_err(error)?
        {
            return Err(error(
                "cold eager preparation requires an explicit stream and 1..=1024 rows",
            ));
        }
        let module = Module::open(
            directory,
            Identity {
                file: "libpacked_kv.so",
                bytes: identity.bytes,
                fnv1a64: identity.fnv1a64,
            },
        )?;
        let (preload, store) = unsafe {
            (
                std::mem::transmute::<*mut c_void, Preload>(
                    module.symbol(b"mimo26f_capacity_kv_preload\0")?,
                ),
                std::mem::transmute::<*mut c_void, Store>(
                    module.symbol(b"mimo26f_capacity_kv_store\0")?,
                ),
            )
        };
        let status = unsafe { preload() };
        if status != 0 {
            return Err(error(format!("cold kernel preparation returned {status}")));
        }
        Ok(Self {
            rank,
            device: current_device_index(),
            actor: thread::current().id(),
            stream: stream.as_raw() as usize,
            capacity,
            locations: DeviceBuf::alloc(capacity * 8).map_err(error)?,
            flags: DeviceBuf::alloc(4).map_err(error)?,
            complete: Event::new_disable_timing().map_err(error)?,
            pending: false,
            poisoned: false,
            store,
            module,
        })
    }

    fn check_owner(&self, stream: &Stream) -> Result<()> {
        self.module.check_owner()?;
        if current_device_index() != self.device
            || thread::current().id() != self.actor
            || stream.as_raw() as usize != self.stream
        {
            return Err(error("device, actor or stream differs from the cold owner"));
        }
        if self.poisoned {
            return Err(error("owner is poisoned after its first failed submission"));
        }
        Ok(())
    }

    fn drain_or_abort(&mut self, stream: &Stream) {
        if sync_kernel_writes(stream, "packed KV owner").is_err() {
            eprintln!("serving-kv: unknown completion; aborting with owners live");
            std::process::abort();
        }
        self.pending = false;
    }

    /// Submit rank-local locations from a validated plan. Host updates are eager only.
    ///
    /// # Safety
    /// The stream, packed plan, input buffers, cache and their complete underlying
    /// allocations must remain alive and unmodified until `finish` succeeds.
    /// DeviceBuf views do not own the allocations they describe. A store event is
    /// not permission to retire a request still consumed by the rest of a forward.
    /// On an error after launch this method drains before returning or aborts.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue<D: ArenaDevice>(
        &mut self,
        stream: &Stream,
        plan: &PackedBatch<'_, D>,
        rank: u8,
        latent: &DeviceBuf,
        rope: &DeviceBuf,
        cache: &mut DeviceBuf,
    ) -> Result<()> {
        self.check_owner(stream)?;
        if rank != self.rank {
            return Err(error("plan rank differs from the bound logical rank"));
        }
        if CaptureGuard::active() || stream.is_capturing().map_err(error)? {
            return Err(error("host metadata updates are forbidden during capture"));
        }
        // A prior reader must finish before either status or locations is overwritten.
        self.finish(stream)?;
        let range = plan
            .rank_rows()
            .get(usize::from(rank))
            .ok_or_else(|| error("rank outside DP8"))?
            .clone();
        let rows = &plan.rows()[range];
        if rows.len() > self.capacity {
            return Err(error("plan exceeds the cold metadata capacity"));
        }
        let tokens = geometry(rows.len(), latent.bytes(), rope.bytes(), cache.bytes())?;
        if [latent, rope, &*cache]
            .iter()
            .any(|b| b.device() != self.device)
        {
            return Err(error("actual buffer belongs to another CUDA device"));
        }
        let mut raw = Vec::with_capacity(rows.len() * 8);
        for row in rows {
            if row.rank != rank || row.local_token_location >= tokens {
                return Err(error(
                    "plan location exceeds this rank's actual cache allocation",
                ));
            }
            raw.extend_from_slice(&i64::from(row.local_token_location).to_le_bytes());
        }
        if rows.is_empty() {
            return Ok(());
        }
        self.locations.write(0, &raw).map_err(error)?;
        self.flags.write(0, &[0; 4]).map_err(error)?;
        self.pending = true;
        let status = unsafe {
            (self.store)(
                stream.as_raw(),
                latent.ptr().cast(),
                rows.len() * LATENT,
                rope.ptr().cast(),
                rows.len() * ROPE,
                self.locations.ptr().cast(),
                rows.len(),
                rows.len() as u32,
                cache.ptr_mut().cast(),
                tokens,
                cache.bytes() / 2,
                self.flags.ptr_mut().cast(),
            )
        };
        if status != 0 {
            self.drain_or_abort(stream);
            self.poisoned = true;
            return Err(error(format!("packed store returned {status}")));
        }
        if let Err(failure) = self.complete.record(stream) {
            self.drain_or_abort(stream);
            self.poisoned = true;
            return Err(error(format!(
                "write completion event could not be recorded: {failure}"
            )));
        }
        Ok(())
    }

    /// Complete this write before reusing its inputs or metadata. This does not
    /// complete later attention readers or the model's request-retirement epoch.
    pub fn finish(&mut self, stream: &Stream) -> Result<()> {
        self.check_owner(stream)?;
        if !self.pending {
            return Ok(());
        }
        if CaptureGuard::active() || stream.is_capturing().map_err(error)? {
            return Err(error(
                "finishing a pending write is forbidden during capture",
            ));
        }
        if self.complete.sync().is_err() {
            self.drain_or_abort(stream);
            self.poisoned = true;
            return Err(error(
                "write event failed; the owner was drained and poisoned",
            ));
        }
        self.pending = false;
        let mut raw = [0; 4];
        if let Err(failure) = self.flags.read(0, &mut raw) {
            self.poisoned = true;
            return Err(error(format!("completed status read failed: {failure}")));
        }
        let status = u32::from_le_bytes(raw);
        if status != 0 {
            self.poisoned = true;
            return Err(error(format!(
                "packed KV device validation failed with flags {status:#x}"
            )));
        }
        Ok(())
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        if self.pending {
            if current_device_index() != self.device || thread::current().id() != self.actor {
                eprintln!("serving-kv: pending owner dropped on a foreign actor or device");
                std::process::abort();
            }
            let stream = Stream::from_raw(self.stream as *mut c_void);
            self.drain_or_abort(&stream);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn physical_pool_capacity_is_separate_from_model_context_and_input_rows() {
        assert_eq!(
            geometry(16, 16 * 512 * 2, 16 * 64 * 2, 1_048_576 * ROW_BYTES).unwrap(),
            1_048_576
        );
        assert_eq!(
            geometry(16, 16 * 512 * 2, 16 * 64 * 2, 2_097_152 * ROW_BYTES).unwrap(),
            2_097_152
        );
        assert!(geometry(1025, usize::MAX, usize::MAX, 128 * ROW_BYTES).is_err());
        assert!(geometry(16, 16 * 512 * 2 - 1, 16 * 64 * 2, 128 * ROW_BYTES).is_err());
        assert!(geometry(16, 16 * 512 * 2, 16 * 64 * 2 - 1, 128 * ROW_BYTES).is_err());
        assert!(geometry(16, 16 * 512 * 2, 16 * 64 * 2, 128 * ROW_BYTES - 1).is_err());
        assert!(geometry(0, 0, 0, 0).is_err());
    }
    #[test]
    fn stub_build_refuses_before_opening_a_library_or_claiming_device_execution() {
        if !mimo26f_kernels::is_stub_build() {
            return;
        }
        let stream = Stream::from_raw(1usize as *mut c_void);
        let result = Runtime::open(
            Path::new("/missing/qualified/library"),
            LibraryIdentity {
                bytes: 1,
                fnv1a64: 0,
            },
            &stream,
            16,
            0,
        );
        assert!(result
            .err()
            .unwrap()
            .to_string()
            .contains("CUDA build is required"));
    }
}
