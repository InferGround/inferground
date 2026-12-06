// Copyright 2023-2026 SGLang Team
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Ported from sglang `python/sglang/srt/mem_cache/storage/file/lru_file_evictor.py`
// at v0.5.22 (commit baa9befa381511cd4d56f83980951e5a45fffc6d). Python -> Rust;
// configuration comes from `FileStorageConfig` instead of env vars.

//! LRU / size bounds for the file backend's directory.
//!
//! Lifecycle per page file:
//! `touch` (read hit or already on disk), `reserve` (admit a new write,
//! evicting if needed) then `commit` (landed) or `abort` (failed), `clear`.
//! With neither a byte cap nor a free-space floor configured the evictor is
//! inert and every write is admitted.
//!
//! Ranks sharing one directory each run an evictor over it. Each one rescans
//! the directory when a write would pass the cap and after every
//! `resync_bytes` it admitted, at most once per `resync_min_interval`, so the
//! cap bounds the directory's total, not one rank's writes: the total can
//! pass the cap only by what the other ranks wrote since this one last
//! rescanned. The directory listing and the stats run outside the lock; the
//! lock covers only the difference from the previous scan. A file another
//! rank evicted reads as a miss.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use parking_lot::Mutex;

/// Eviction bounds (upstream `max_size`, `min_free_space`, `eviction_ratio`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvictionConfig {
    /// Byte cap on this backend's files; 0 disables.
    pub max_size_bytes: u64,
    /// Keep at least this many bytes free on the filesystem; 0 disables.
    pub min_free_bytes: u64,
    /// After hitting the cap, evict down to `max_size * ratio`.
    pub eviction_ratio: f64,
    /// Bytes admitted between rescans of the directory (picking up files
    /// other ranks wrote or removed); 0 means a 64th of the cap.
    pub resync_bytes: u64,
    /// Shortest time between two rescans.
    pub resync_min_interval: std::time::Duration,
}

impl Default for EvictionConfig {
    fn default() -> Self {
        EvictionConfig {
            max_size_bytes: 0,
            min_free_bytes: 0,
            eviction_ratio: 0.9,
            resync_bytes: 0,
            resync_min_interval: std::time::Duration::from_secs(2),
        }
    }
}

/// Insertion-ordered LRU index: oldest at the front. `VecDeque` plus a map of
/// generations keeps moves O(1) amortized (stale queue entries are skipped).
#[derive(Default)]
struct LruIndex {
    order: VecDeque<(String, u64)>,
    live: HashMap<String, (u64, u64)>, // key -> (size, generation)
    next_gen: u64,
}

impl LruIndex {
    fn insert_mru(&mut self, key: &str, size: u64) -> Option<u64> {
        let generation = self.next_gen;
        self.next_gen += 1;
        let prev = self.live.insert(key.to_string(), (size, generation)).map(|p| p.0);
        self.order.push_back((key.to_string(), generation));
        prev
    }

    fn touch(&mut self, key: &str) -> bool {
        let Some(&(size, _)) = self.live.get(key) else {
            return false;
        };
        self.insert_mru(key, size);
        true
    }

    fn remove(&mut self, key: &str) -> Option<u64> {
        self.live.remove(key).map(|p| p.0)
    }

    /// Oldest live entry, removed from the index.
    fn pop_oldest(&mut self) -> Option<(String, u64)> {
        while let Some((key, generation)) = self.order.pop_front() {
            if let Some(&(size, g)) = self.live.get(&key)
                && g == generation {
                    self.live.remove(&key);
                    return Some((key, size));
                }
        }
        None
    }

    fn push_oldest(&mut self, key: String, size: u64) {
        let generation = self.next_gen;
        self.next_gen += 1;
        self.live.insert(key.clone(), (size, generation));
        self.order.push_front((key, generation));
    }

    fn len(&self) -> usize {
        self.live.len()
    }

    fn clear(&mut self) {
        self.order.clear();
        self.live.clear();
    }
}

struct State {
    lru: LruIndex,
    pending_writes: HashSet<String>,
    total_bytes: u64,
    /// Bytes admitted since the last rescan.
    admitted_since_scan: u64,
}

enum Outcome {
    Evicted(u64),
    Skipped,
    Stop,
}

/// The previous directory scan, which the next one is compared with.
struct Scanner {
    /// Page files and sizes the previous scan found.
    previous: HashMap<String, u64>,
    last: Option<std::time::Instant>,
}

/// Bounds the on-disk size of a file-backend directory by LRU eviction.
pub struct LruFileEvictor {
    dir: PathBuf,
    suffix: String,
    config: EvictionConfig,
    configured: bool,
    state: Mutex<State>,
    scanner: Mutex<Scanner>,
}

impl LruFileEvictor {
    /// `suffix` selects the files this backend owns (`<stem><suffix>.bin`).
    pub fn new(dir: &Path, suffix: &str, mut config: EvictionConfig) -> Self {
        if !(config.eviction_ratio > 0.0 && config.eviction_ratio <= 1.0) {
            config.eviction_ratio = 0.9;
        }
        let configured = config.max_size_bytes > 0 || config.min_free_bytes > 0;
        let evictor = LruFileEvictor {
            dir: dir.to_path_buf(),
            suffix: suffix.to_string(),
            config,
            configured,
            state: Mutex::new(State {
                lru: LruIndex::default(),
                pending_writes: HashSet::new(),
                total_bytes: 0,
                admitted_since_scan: 0,
            }),
            scanner: Mutex::new(Scanner {
                previous: HashMap::new(),
                last: None,
            }),
        };
        if !configured {
            return evictor;
        }
        // Clamp the cap to the filesystem so a too-large cap cannot fill it.
        let mut evictor = evictor;
        if let Some((total, _)) = fs_stats(&evictor.dir)
            && evictor.config.max_size_bytes > 0 {
                let safe = total.saturating_sub(evictor.config.min_free_bytes);
                evictor.config.max_size_bytes = evictor.config.max_size_bytes.min(safe);
            }
        if evictor.config.resync_bytes == 0 {
            evictor.config.resync_bytes = (evictor.config.max_size_bytes / 64).max(1);
        }
        evictor.rescan(true);
        {
            let mut s = evictor.state.lock();
            if evictor.config.max_size_bytes > 0 && s.total_bytes > evictor.config.max_size_bytes {
                evictor.evict_locked(&mut s, 0);
            }
            if evictor.config.min_free_bytes > 0 {
                evictor.enforce_free_space_locked(&mut s, 0);
            }
        }
        evictor
    }

    /// Whether a cap or a free-space floor is set.
    pub fn configured(&self) -> bool {
        self.configured
    }

    /// Bytes of tracked files.
    pub fn total_bytes(&self) -> u64 {
        self.state.lock().total_bytes
    }

    /// Tracked files.
    pub fn len(&self) -> usize {
        self.state.lock().lru.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn path_of(&self, stem: &str) -> PathBuf {
        self.dir.join(format!("{stem}.bin"))
    }

    /// This backend's page files on disk: stem, size and modification time.
    fn scan_dir(&self) -> HashMap<String, (u64, std::time::SystemTime)> {
        let mut found = HashMap::new();
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return found;
        };
        for e in entries.flatten() {
            let name = e.file_name();
            let Some(name) = name.to_str() else { continue };
            let Some(stem) = name.strip_suffix(".bin") else { continue };
            if !stem.ends_with(&self.suffix) {
                continue;
            }
            let Ok(meta) = e.metadata() else { continue };
            let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            found.insert(stem.to_string(), (meta.len(), mtime));
        }
        found
    }

    /// Bring the index up to date with the directory. The listing and the
    /// comparison with the previous scan run outside the state lock; under
    /// it, files gone since the previous scan (another rank evicted them)
    /// drop out and files new since then (another rank wrote them) join at
    /// the MRU end in modification order; files this evictor already knows
    /// keep their place, and in-flight writes stay reserved. One rescan runs
    /// at a time, at most once per `resync_min_interval` unless `force`.
    fn rescan(&self, force: bool) {
        let Some(mut scanner) = self.scanner.try_lock() else {
            return;
        };
        if !force
            && scanner
                .last
                .is_some_and(|last| last.elapsed() < self.config.resync_min_interval)
        {
            return;
        }
        let disk = self.scan_dir();
        let gone: Vec<String> = scanner
            .previous
            .keys()
            .filter(|stem| !disk.contains_key(*stem))
            .cloned()
            .collect();
        let mut new: Vec<(std::time::SystemTime, &String, u64)> = disk
            .iter()
            .filter(|(stem, _)| !scanner.previous.contains_key(*stem))
            .map(|(stem, &(size, mtime))| (mtime, stem, size))
            .collect();
        new.sort();
        {
            let mut s = self.state.lock();
            for stem in &gone {
                if s.pending_writes.contains(stem) {
                    continue;
                }
                if let Some(size) = s.lru.remove(stem) {
                    s.total_bytes -= size;
                }
            }
            for &(_, stem, size) in &new {
                if !s.lru.live.contains_key(stem) {
                    s.lru.insert_mru(stem, size);
                    s.total_bytes += size;
                }
            }
            s.admitted_since_scan = 0;
        }
        scanner.previous = disk.into_iter().map(|(stem, (size, _))| (stem, size)).collect();
        scanner.last = Some(std::time::Instant::now());
    }

    /// Admit a write of `value_bytes` for `stem`, evicting LRU files as
    /// needed. On success the key is reserved at MRU and protected from
    /// eviction until `commit` or `abort`.
    pub fn reserve(&self, stem: &str, value_bytes: u64) -> bool {
        if !self.configured {
            return true;
        }
        let cap = self.config.max_size_bytes;
        if cap > 0 && value_bytes > cap {
            return false;
        }
        let due = cap > 0 && {
            let s = self.state.lock();
            s.total_bytes + value_bytes > cap || s.admitted_since_scan + value_bytes > self.config.resync_bytes
        };
        if due {
            self.rescan(false);
        }
        let mut s = self.state.lock();
        if cap > 0 && s.total_bytes + value_bytes > cap {
            self.evict_locked(&mut s, value_bytes);
            if s.total_bytes + value_bytes > cap {
                return false;
            }
        }
        if self.config.min_free_bytes > 0 && !self.enforce_free_space_locked(&mut s, value_bytes) {
            return false;
        }
        if let Some(prev) = s.lru.remove(stem) {
            s.total_bytes -= prev;
        }
        s.lru.insert_mru(stem, value_bytes);
        s.pending_writes.insert(stem.to_string());
        s.total_bytes += value_bytes;
        s.admitted_since_scan += value_bytes;
        true
    }

    /// A reserved write landed on disk.
    pub fn commit(&self, stem: &str) {
        if !self.configured {
            return;
        }
        self.state.lock().pending_writes.remove(stem);
    }

    /// A reserved write failed: drop it and refund its bytes.
    pub fn abort(&self, stem: &str) {
        if !self.configured {
            return;
        }
        let mut s = self.state.lock();
        if let Some(size) = s.lru.remove(stem) {
            s.total_bytes -= size;
        }
        s.pending_writes.remove(stem);
    }

    /// Mark `stem` most recently used, adopting an untracked file.
    pub fn touch(&self, stem: &str) {
        if !self.configured {
            return;
        }
        if self.state.lock().lru.touch(stem) {
            return;
        }
        let Ok(meta) = std::fs::metadata(self.path_of(stem)) else {
            return;
        };
        let mut s = self.state.lock();
        if !s.lru.touch(stem) {
            s.lru.insert_mru(stem, meta.len());
            s.total_bytes += meta.len();
        }
    }

    /// Forget every entry (the backend removed the files).
    pub fn clear(&self) {
        let mut s = self.state.lock();
        s.lru.clear();
        s.pending_writes.clear();
        s.total_bytes = 0;
    }

    fn evict_one_locked(&self, s: &mut State) -> Outcome {
        let Some((stem, size)) = s.lru.pop_oldest() else {
            return Outcome::Stop;
        };
        if s.pending_writes.contains(&stem) {
            // In-flight write: re-pin at MRU so the writer keeps its slot.
            s.lru.insert_mru(&stem, size);
            return Outcome::Skipped;
        }
        let freed = match std::fs::remove_file(self.path_of(&stem)) {
            Ok(()) => size,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
            Err(_) => {
                s.lru.push_oldest(stem, size);
                return Outcome::Stop;
            }
        };
        s.total_bytes -= size;
        Outcome::Evicted(freed)
    }

    /// Evict oldest non-pending entries while `keep_going(reclaimed)`.
    fn evict_while(&self, s: &mut State, mut keep_going: impl FnMut(&State, u64) -> bool) -> u64 {
        let mut reclaimed = 0;
        let mut attempts_left = s.lru.len();
        while s.lru.len() > 0 && attempts_left > 0 && keep_going(s, reclaimed) {
            match self.evict_one_locked(s) {
                Outcome::Stop => break,
                Outcome::Skipped => attempts_left -= 1,
                Outcome::Evicted(freed) => {
                    reclaimed += freed;
                    attempts_left = s.lru.len();
                }
            }
        }
        reclaimed
    }

    /// Evict until total + needed <= cap * ratio.
    fn evict_locked(&self, s: &mut State, needed: u64) {
        if self.config.max_size_bytes == 0 {
            return;
        }
        let target = ((self.config.max_size_bytes as f64 * self.config.eviction_ratio) as u64)
            .saturating_sub(needed);
        self.evict_while(s, |s, _| s.total_bytes > target);
    }

    /// Evict until writing `value_bytes` still leaves the free-space floor.
    fn enforce_free_space_locked(&self, s: &mut State, value_bytes: u64) -> bool {
        let floor = self.config.min_free_bytes;
        if floor == 0 {
            return true;
        }
        let Some((_, free)) = fs_stats(&self.dir) else {
            return true;
        };
        self.evict_while(s, |_, reclaimed| {
            (free + reclaimed).saturating_sub(value_bytes) < floor
        });
        match fs_stats(&self.dir) {
            Some((_, free)) => free.saturating_sub(value_bytes) >= floor,
            None => true,
        }
    }
}

/// (total, available) bytes of the filesystem holding `dir`.
// The statvfs field types differ across platforms; the casts are portable.
#[allow(clippy::unnecessary_cast)]
fn fs_stats(dir: &Path) -> Option<(u64, u64)> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c = CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut st = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `statvfs` fills `st` on success; `c` is NUL-terminated.
    let rc = unsafe { libc::statvfs(c.as_ptr(), st.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: initialized by the successful call above.
    let st = unsafe { st.assume_init() };
    let frsize = st.f_frsize;
    Some((st.f_blocks * frsize, st.f_bavail * frsize))
}
