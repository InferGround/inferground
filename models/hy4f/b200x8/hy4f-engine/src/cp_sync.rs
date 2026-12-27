//! Shared-memory side region of the pooled prompt plan (context-parallel prefill; only with the switch on).
//!
//! Two parts, in one file under `/dev/shm` next to the step-sync region (created by the front end, mapped
//! by every worker):
//!
//! - the step descriptors: each rank writes what [`crate::cp_plan`] needs of it (its decode rows and its
//!   ready prompts) into its slot before the step exchange, and reads all eight after it. The step
//!   exchange is the fence: generation `g` uses buffer `g % 2`, which a rank rewrites only after every
//!   rank published `g + 1`, which each does only after reading round `g` (the step-sync argument);
//! - the prompt store: a rank that admits a poolable prompt writes the prompt's token ids into its
//!   request slot's store entry, tagged with the request key; a rank computing rows of that prompt
//!   copies the ids it needs and checks the tag before and after the copy. The writes precede the
//!   owner's next step exchange (a release store), the reads follow it (an acquire load).
//!
//! No external crates: `mmap` / `munmap` are declared directly against the C library.
use crate::cp_plan::{PromptDesc, RankDesc, CP_MAX_PROMPT, CP_RANKS};
use crate::serve_scheduler::MAX_ACTIVE_PER_RANK;
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_SHARED: i32 = 1;

const MAGIC: u64 = 0x5043_5f34_5948_4c47; // "GLHY4_CP" little-endian
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 128;
/// Ready prompts a rank describes at most: one per request slot.
pub const DESC_PROMPTS: usize = MAX_ACTIVE_PER_RANK;
const ENTRY_BYTES: usize = 32;
const DESC_HEAD: usize = 16;
const DESC_BYTES: usize = (DESC_HEAD + DESC_PROMPTS * ENTRY_BYTES).div_ceil(64) * 64;
const DESC_AREA: usize = HEADER_BYTES;
const DESC_AREA_BYTES: usize = CP_RANKS * 2 * DESC_BYTES;
const STORE_HEAD: usize = 64;
const STORE_SLOT_BYTES: usize = STORE_HEAD + CP_MAX_PROMPT * 4;
const STORE_AREA: usize = DESC_AREA + DESC_AREA_BYTES;
const STORE_RANK_BYTES: usize = MAX_ACTIVE_PER_RANK * STORE_SLOT_BYTES;
/// The region's size: 128 B of header, 2 x 8 descriptor buffers, and 8 x 32 store slots of 64 KiB.
pub const REGION_BYTES: usize = STORE_AREA + CP_RANKS * STORE_RANK_BYTES;
const _: () = assert!(DESC_BYTES == 1088 && REGION_BYTES == 128 + 17_408 + 16_793_600);

// Header: magic u64 | ranks u32 | version u32.
const MAGIC_AT: usize = 0;
const RANKS_AT: usize = 8;
const VERSION_AT: usize = 12;

/// The side region's path for a step-sync region at `sync`.
pub fn region_path(sync: &Path) -> PathBuf {
    let mut name = sync.as_os_str().to_owned();
    name.push(".cp");
    PathBuf::from(name)
}

/// Create and initialize the region (front end, once per service, with the switch on).
pub fn create(path: &Path) -> std::io::Result<()> {
    let file = OpenOptions::new().read(true).write(true).create_new(true).open(path)?;
    file.set_len(REGION_BYTES as u64)?;
    let map = Mapping::new(&file)?;
    unsafe {
        (*map.u32_at(RANKS_AT)).store(CP_RANKS as u32, Ordering::Relaxed);
        (*map.u32_at(VERSION_AT)).store(VERSION, Ordering::Relaxed);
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
    fn desc(&self, rank: usize, generation: u64) -> usize {
        DESC_AREA + (rank * 2 + (generation % 2) as usize) * DESC_BYTES
    }
    fn store(&self, rank: usize, slot: usize) -> usize {
        STORE_AREA + rank * STORE_RANK_BYTES + slot * STORE_SLOT_BYTES
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            munmap(self.base.cast(), REGION_BYTES);
        }
    }
}

/// One of this rank's ready prompts as it publishes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnPrompt {
    pub slot: u16,
    pub key: u64,
    pub order: u64,
    pub prefix: u32,
    pub total: u32,
    pub poolable: bool,
}

/// Every rank's descriptors of one step: the planner's input, and each prompt's request key.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepDescs {
    pub ranks: Vec<RankDesc>,
    pub prompts: Vec<PromptDesc>,
    pub keys: Vec<u64>,
}

/// One rank's handle on the region.
pub struct CpRegion {
    map: Mapping,
    rank: usize,
}
// The mapping is process-shared memory accessed through atomics and fenced copies only.
unsafe impl Send for CpRegion {}

impl CpRegion {
    pub fn open(path: &Path, rank: usize) -> std::io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        if rank >= CP_RANKS || file.metadata()?.len() != REGION_BYTES as u64 {
            return Err(std::io::Error::other("context-parallel region or rank refused"));
        }
        let map = Mapping::new(&file)?;
        let ok = unsafe {
            (*map.u64_at(MAGIC_AT)).load(Ordering::Acquire) == MAGIC
                && (*map.u32_at(RANKS_AT)).load(Ordering::Relaxed) == CP_RANKS as u32
                && (*map.u32_at(VERSION_AT)).load(Ordering::Relaxed) == VERSION
        };
        if !ok {
            return Err(std::io::Error::other("context-parallel region identity refused"));
        }
        Ok(Self { map, rank })
    }

    /// Write this rank's descriptors for step-exchange generation `generation` (the one the next
    /// exchange publishes: `StepSync::generation() + 1`), before that exchange.
    pub fn publish(&self, generation: u64, rank: RankDesc, prompts: &[OwnPrompt]) -> Result<(), &'static str> {
        if prompts.len() > DESC_PROMPTS {
            return Err("more ready prompts than request slots");
        }
        if prompts.iter().any(|p| usize::from(p.slot) >= MAX_ACTIVE_PER_RANK || p.prefix > p.total) {
            return Err("a ready prompt's slot or prefix is out of range");
        }
        let at = self.map.desc(self.rank, generation);
        unsafe {
            let base = self.map.base.add(at);
            std::ptr::write_volatile(base.cast::<[u32; 4]>(), [rank.decode_rows, rank.decodes, prompts.len() as u32, 0]);
            for (k, p) in prompts.iter().enumerate() {
                let e = base.add(DESC_HEAD + k * ENTRY_BYTES);
                let head = u32::from(p.slot) | (u32::from(p.poolable) << 16);
                std::ptr::write_volatile(e.cast::<[u32; 4]>(), [head, p.prefix, p.total, 0]);
                std::ptr::write_volatile(e.add(16).cast::<[u64; 2]>(), [p.order, p.key]);
            }
        }
        fence(Ordering::Release);
        Ok(())
    }

    /// Every rank's descriptors of generation `generation`, after the step exchange of that generation
    /// returned. Prompts by rank, then in each rank's published order.
    pub fn read(&self, generation: u64) -> Result<StepDescs, &'static str> {
        fence(Ordering::Acquire);
        let mut out = StepDescs::default();
        for r in 0..CP_RANKS {
            let base = unsafe { self.map.base.add(self.map.desc(r, generation)) };
            let head = unsafe { std::ptr::read_volatile(base.cast::<[u32; 4]>()) };
            let count = head[2] as usize;
            if count > DESC_PROMPTS {
                return Err("a rank's descriptor count is out of range");
            }
            out.ranks.push(RankDesc { decode_rows: head[0], decodes: head[1] });
            for k in 0..count {
                let (w, q) = unsafe {
                    let e = base.add(DESC_HEAD + k * ENTRY_BYTES);
                    (std::ptr::read_volatile(e.cast::<[u32; 4]>()), std::ptr::read_volatile(e.add(16).cast::<[u64; 2]>()))
                };
                if w[1] > w[2] || (w[0] & 0xffff) as usize >= MAX_ACTIVE_PER_RANK {
                    return Err("a rank's prompt descriptor is out of range");
                }
                out.prompts.push(PromptDesc {
                    owner: r as u8,
                    slot: (w[0] & 0xffff) as u16,
                    order: q[0],
                    prefix: w[1],
                    total: w[2],
                    poolable: (w[0] >> 16) & 1 == 1,
                });
                out.keys.push(q[1]);
            }
        }
        Ok(out)
    }

    /// Store a poolable prompt's token ids in this rank's store entry for `slot`, tagged with `key`.
    pub fn store_prompt(&self, slot: u16, key: u64, tokens: &[u32]) -> Result<(), &'static str> {
        if usize::from(slot) >= MAX_ACTIVE_PER_RANK || tokens.len() > CP_MAX_PROMPT {
            return Err("a stored prompt's slot or length is out of range");
        }
        let at = self.map.store(self.rank, usize::from(slot));
        unsafe {
            // Untag first, so a reader never pairs the new ids with the old tag.
            (*self.map.u64_at(at)).store(0, Ordering::Release);
            std::ptr::copy_nonoverlapping(tokens.as_ptr(), self.map.base.add(at + STORE_HEAD).cast::<u32>(), tokens.len());
            (*self.map.u32_at(at + 8)).store(tokens.len() as u32, Ordering::Relaxed);
            fence(Ordering::Release);
            (*self.map.u64_at(at)).store(key, Ordering::Release);
        }
        Ok(())
    }

    /// Copy positions `start..start + rows` of the prompt `owner` stored for `slot` under `key` into `out`.
    /// Fails when the entry holds another prompt (before or after the copy) or is shorter.
    pub fn load_tokens(&self, owner: usize, slot: u16, key: u64, start: u32, rows: u32, out: &mut Vec<u32>) -> Result<(), &'static str> {
        if owner >= CP_RANKS || usize::from(slot) >= MAX_ACTIVE_PER_RANK || key == 0 {
            return Err("a prompt load names no store entry");
        }
        let at = self.map.store(owner, usize::from(slot));
        let (start, rows) = (start as usize, rows as usize);
        unsafe {
            if (*self.map.u64_at(at)).load(Ordering::Acquire) != key {
                return Err("the store entry holds another prompt");
            }
            let len = (*self.map.u32_at(at + 8)).load(Ordering::Relaxed) as usize;
            if start + rows > len {
                return Err("the stored prompt is shorter than the slice");
            }
            let base = out.len();
            out.resize(base + rows, 0);
            std::ptr::copy_nonoverlapping(self.map.base.add(at + STORE_HEAD + start * 4).cast::<u32>(), out[base..].as_mut_ptr(), rows);
            fence(Ordering::Acquire);
            if (*self.map.u64_at(at)).load(Ordering::Acquire) != key {
                out.truncate(base);
                return Err("the store entry changed during the copy");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve_sync::{self, StepSync, StepWord};
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn regions() -> (PathBuf, PathBuf) {
        let sync = PathBuf::from(format!("/dev/shm/hy4f-cp-test-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let cp = region_path(&sync);
        let _ = std::fs::remove_file(&sync);
        let _ = std::fs::remove_file(&cp);
        serve_sync::create(&sync).unwrap();
        create(&cp).unwrap();
        (sync, cp)
    }

    fn own(rank: usize, g: u64) -> (RankDesc, Vec<OwnPrompt>) {
        let n = (g as usize + rank) % 5;
        let prompts = (0..n)
            .map(|k| OwnPrompt {
                slot: k as u16,
                key: (rank as u64) << 32 | g << 8 | k as u64 | 1 << 60,
                order: g * 100 + k as u64,
                prefix: (g as u32 * 7 + k as u32) % 100,
                total: 100 + k as u32,
                poolable: k % 2 == 0,
            })
            .collect();
        (RankDesc { decode_rows: (g as u32) * 3 + rank as u32, decodes: rank as u32 }, prompts)
    }

    fn run_rank(sync: &Path, cp: &Path, rank: usize, rounds: u64) -> Result<(), String> {
        let mut s = StepSync::open(sync, rank, Duration::from_secs(60)).map_err(|e| e.to_string())?;
        let region = CpRegion::open(cp, rank).map_err(|e| e.to_string())?;
        for g in 1..=rounds {
            let (desc, prompts) = own(rank, g);
            region.publish(s.generation() + 1, desc, &prompts)?;
            s.exchange(StepWord { epoch: g, ..StepWord::default() }).map_err(|e| e.to_string())?;
            let got = region.read(s.generation())?;
            for r in 0..CP_RANKS {
                let (d, p) = own(r, g);
                if got.ranks[r] != d {
                    return Err(format!("rank {rank} g {g}: rank {r} reads {:?}", got.ranks[r]));
                }
                let mine: Vec<_> = got.prompts.iter().zip(&got.keys).filter(|(x, _)| usize::from(x.owner) == r).collect();
                if mine.len() != p.len()
                    || mine.iter().zip(&p).any(|((x, &key), y)| {
                        (x.slot, key, x.order, x.prefix, x.total, x.poolable) != (y.slot, y.key, y.order, y.prefix, y.total, y.poolable)
                    })
                {
                    return Err(format!("rank {rank} g {g}: rank {r}'s prompts differ"));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn eight_threads_read_every_ranks_descriptors_each_generation() {
        let (sync, cp) = regions();
        let handles: Vec<_> = (0..CP_RANKS)
            .map(|rank| {
                let (sync, cp) = (sync.clone(), cp.clone());
                std::thread::spawn(move || run_rank(&sync, &cp, rank, 20_000))
            })
            .collect();
        for h in handles {
            h.join().unwrap().unwrap();
        }
        std::fs::remove_file(&sync).unwrap();
        std::fs::remove_file(&cp).unwrap();
    }

    #[test]
    fn a_stored_prompt_loads_by_key_and_a_reused_slot_refuses_the_old_key() {
        let (sync, cp) = regions();
        let owner = CpRegion::open(&cp, 3).unwrap();
        let helper = CpRegion::open(&cp, 6).unwrap();
        let tokens: Vec<u32> = (0..9000).map(|t| t * 7 + 1).collect();
        owner.store_prompt(5, 42, &tokens).unwrap();
        let mut out = vec![9];
        helper.load_tokens(3, 5, 42, 4096, 1024, &mut out).unwrap();
        assert_eq!(out[0], 9);
        assert_eq!(&out[1..], &tokens[4096..5120]);
        assert!(helper.load_tokens(3, 5, 42, 8500, 600, &mut out).is_err(), "past the stored length");
        owner.store_prompt(5, 43, &tokens[..10]).unwrap();
        assert!(helper.load_tokens(3, 5, 42, 0, 1, &mut out).is_err(), "the slot holds another prompt");
        assert!(helper.load_tokens(3, 5, 0, 0, 1, &mut out).is_err(), "key 0 names nothing");
        assert!(owner.store_prompt(32, 1, &tokens[..1]).is_err());
        assert!(owner.store_prompt(1, 1, &vec![0; CP_MAX_PROMPT + 1]).is_err());
        std::fs::remove_file(&sync).unwrap();
        std::fs::remove_file(&cp).unwrap();
    }

    #[test]
    fn a_region_of_another_size_or_identity_is_refused() {
        let (sync, cp) = regions();
        assert!(CpRegion::open(&cp, CP_RANKS).is_err());
        assert!(CpRegion::open(&sync, 0).is_err(), "the step-sync region is not a side region");
        assert_eq!(region_path(Path::new("/dev/shm/x/sync")), PathBuf::from("/dev/shm/x/sync.cp"));
        std::fs::remove_file(&sync).unwrap();
        std::fs::remove_file(&cp).unwrap();
    }
}
