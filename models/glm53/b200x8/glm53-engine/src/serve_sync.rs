//! Cross-rank step synchronization of the Rust capacity service.
//!
//! Each step, every rank publishes one small `StepWord` (its readiness, epoch and flags)
//! and receives all eight, like SGLang's per-step 7-int all-gather among DP ranks. The
//! words live in one shared-memory file under `/dev/shm`, created by the front end and
//! mapped by every worker:
//!
//! - one 128-byte-aligned slot per rank holds a generation counter and two payload
//!   buffers; generation `g` uses buffer `g % 2`;
//! - a rank writes its payload, then publishes `g` with a release store, then waits
//!   (acquire) until every slot reached `g` and reads the eight payloads;
//! - double buffering is safe: a rank can only publish `g + 2` (reusing buffer `g % 2`)
//!   after every rank published `g + 1`, which each does only after reading round `g`;
//! - a shared `fatal` word ends every wait at once; a wait that exceeds its timeout fails.
//!
//! No external crates: `mmap` / `munmap` are declared directly against the C library.
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_SHARED: i32 = 1;

pub const RANKS: usize = 8;
const MAGIC: u64 = 0x4e59_5333_354d_4c47; // "GLM53SYN" little-endian
const SLOT_BYTES: usize = 128;
const HEADER_BYTES: usize = 128;
pub const REGION_BYTES: usize = HEADER_BYTES + RANKS * SLOT_BYTES;

/// Flag bits of `StepWord::flags`.
pub const DECODE_READY: u32 = 1;
pub const EXTEND_READY: u32 = 1 << 1;
pub const LOCAL_EXTEND: u32 = 1 << 2;
pub const STOP: u32 = 1 << 3;
/// This rank holds a prompt that is partly prefilled (the prefill delay).
pub const PARTIAL_EXTEND: u32 = 1 << 5;
/// This rank's decoding requests need more verify rows than a decode-mode step takes
/// (more than three drafts): a pure verify step runs in the extend collective mode on every rank.
pub const WIDE_DECODE: u32 = 1 << 6;
/// This rank has a ready prompt longer than the prefill-decode interval's long-prompt length
/// (any ready prompt, without that length).
pub const LONG_EXTEND: u32 = 1 << 7;
/// This rank has a ready prompt no longer than the interval's long-prompt length.
pub const SHORT_EXTEND: u32 = 1 << 8;

/// One rank's per-step word (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepWord {
    pub epoch: u64,
    pub flags: u32,
    /// This rank's decoding requests (the prefill-decode interval's decode floor).
    pub decoding: u32,
    pub reserved: [u32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncError {
    /// Some rank declared the group failed (`fail`); carries that rank.
    Fatal(u32),
    /// Not every rank reached this step within the timeout.
    Timeout { generation: u64 },
}
impl std::fmt::Display for SyncError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SyncError::Fatal(rank) => write!(f, "step sync: rank {rank} declared the group failed"),
            SyncError::Timeout { generation } => write!(f, "step sync: generation {generation} timed out"),
        }
    }
}

// Region layout (offsets in bytes):
//   0  magic u64 | 8 ranks u32 | 12 fatal u32 (0 or failing rank + 1)
//   HEADER_BYTES + r * SLOT_BYTES: generation u64 | pad | payload[2] (32 bytes each at +64)
const MAGIC_AT: usize = 0;
const RANKS_AT: usize = 8;
const FATAL_AT: usize = 12;
const PAYLOAD_AT: usize = 64;

/// Create and initialize the region (front end, once per service).
pub fn create(path: &Path) -> std::io::Result<()> {
    let file = OpenOptions::new().read(true).write(true).create_new(true).open(path)?;
    file.set_len(REGION_BYTES as u64)?;
    let map = Mapping::new(&file)?;
    // A fresh file is zero-filled; publish the identity last.
    unsafe {
        (*map.u32_at(RANKS_AT)).store(RANKS as u32, Ordering::Relaxed);
        (*map.u64_at(MAGIC_AT)).store(MAGIC, Ordering::Release);
    }
    Ok(())
}

struct Mapping {
    base: *mut u8,
}
impl Mapping {
    fn new(file: &std::fs::File) -> std::io::Result<Self> {
        let base = unsafe {
            mmap(std::ptr::null_mut(), REGION_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, file.as_raw_fd(), 0)
        };
        if base as isize == -1 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self { base: base.cast() })
    }
    /// # Safety
    /// `at` must be an 8-aligned offset inside the region.
    unsafe fn u64_at(&self, at: usize) -> *const AtomicU64 {
        self.base.add(at).cast()
    }
    /// # Safety
    /// `at` must be a 4-aligned offset inside the region.
    unsafe fn u32_at(&self, at: usize) -> *const AtomicU32 {
        self.base.add(at).cast()
    }
    fn slot(&self, rank: usize) -> usize {
        HEADER_BYTES + rank * SLOT_BYTES
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            munmap(self.base.cast(), REGION_BYTES);
        }
    }
}

/// One rank's handle on the region.
pub struct StepSync {
    map: Mapping,
    rank: usize,
    generation: u64,
    timeout: Duration,
}
// The mapping is process-shared memory accessed only through atomics and fenced copies.
unsafe impl Send for StepSync {}

impl StepSync {
    pub fn open(path: &Path, rank: usize, timeout: Duration) -> std::io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        if rank >= RANKS || file.metadata()?.len() != REGION_BYTES as u64 {
            return Err(std::io::Error::other("step sync region or rank refused"));
        }
        let map = Mapping::new(&file)?;
        let ok = unsafe {
            (*map.u64_at(MAGIC_AT)).load(Ordering::Acquire) == MAGIC
                && (*map.u32_at(RANKS_AT)).load(Ordering::Relaxed) == RANKS as u32
        };
        if !ok {
            return Err(std::io::Error::other("step sync region identity refused"));
        }
        let generation = unsafe { (*map.u64_at(map.slot(rank))).load(Ordering::Acquire) };
        Ok(Self { map, rank, generation, timeout })
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Publish this rank's word for the next generation and return all eight words.
    pub fn exchange(&mut self, word: StepWord) -> Result<[StepWord; RANKS], SyncError> {
        self.exchange_within(word, self.timeout)
    }

    /// `exchange` with its own timeout, for a wait that may be longer than a step's
    /// (the ranks meeting after their startup work).
    pub fn exchange_within(&mut self, word: StepWord, timeout: Duration) -> Result<[StepWord; RANKS], SyncError> {
        let g = self.generation + 1;
        let buffer = (g % 2) as usize * std::mem::size_of::<StepWord>();
        unsafe {
            let own = self.map.slot(self.rank);
            std::ptr::write_volatile(self.map.base.add(own + PAYLOAD_AT + buffer).cast::<StepWord>(), word);
            fence(Ordering::Release);
            (*self.map.u64_at(own)).store(g, Ordering::Release);
        }
        let start = Instant::now();
        let mut spins = 0u32;
        for r in 0..RANKS {
            let at = self.map.slot(r);
            loop {
                if unsafe { (*self.map.u64_at(at)).load(Ordering::Acquire) } >= g {
                    break;
                }
                let fatal = unsafe { (*self.map.u32_at(FATAL_AT)).load(Ordering::Acquire) };
                if fatal != 0 {
                    return Err(SyncError::Fatal(fatal - 1));
                }
                spins = spins.saturating_add(1);
                if spins < 2_000 {
                    std::hint::spin_loop();
                } else if spins < 4_000 {
                    std::thread::yield_now();
                } else {
                    if start.elapsed() > timeout {
                        return Err(SyncError::Timeout { generation: g });
                    }
                    std::thread::sleep(Duration::from_micros(20));
                }
            }
        }
        fence(Ordering::Acquire);
        let mut words = [StepWord::default(); RANKS];
        for (r, word) in words.iter_mut().enumerate() {
            let at = self.map.slot(r) + PAYLOAD_AT + buffer;
            *word = unsafe { std::ptr::read_volatile(self.map.base.add(at).cast::<StepWord>()) };
        }
        self.generation = g;
        Ok(words)
    }

    /// Declare the group failed; every rank's current or next wait returns `Fatal`.
    pub fn fail(&self) {
        unsafe {
            let _ = (*self.map.u32_at(FATAL_AT)).compare_exchange(
                0,
                self.rank as u32 + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }
}

#[cfg(test)]
mod tests;
