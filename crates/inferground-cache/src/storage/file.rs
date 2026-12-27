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
// Ported from sglang `python/sglang/srt/mem_cache/hicache_storage.py`
// (`HiCacheFile`: get/set/exists, component keys, `batch_exists_v2`) at v0.5.22
// (commit baa9befa381511cd4d56f83980951e5a45fffc6d). Python -> Rust; the
// per-rank key suffix is the model's storage format tag.

//! Disk tier: one file per (page hash, pool) holding that page's raw bytes.
//!
//! File names: `<hash><suffix>.bin` for the anchor (Full) pool and
//! `<hash>.<pool label><suffix>.bin` for side pools, where `suffix` is
//! `_<storage format tag>`; a changed tag never matches old files. Writes go
//! to a temporary file renamed into place, so readers never see a torn page.
//! Every rank of a data-parallel deployment computes identical pages for
//! identical prefixes, so ranks share one directory. Ranks may write one page
//! at the same time: each writes its own temporary file (named by process
//! and by a counter shared by every backend in the process) and renames it
//! into place, so the page on disk is always one writer's whole page. A page
//! another rank removed, or one cut short, reads as a miss.
//!
//! Leftovers: a process killed in the middle of a write leaves its temporary
//! file behind. `open` removes such files of its own storage format: those
//! no process holds the lock of (a writer locks its temporary file until the
//! rename) and that are older than [`TMP_MIN_AGE`]. Page files of another
//! storage format are outside the size limit; `open` counts them and says so,
//! and leaves them alone, since another server may be using them.
//!
//! Integration rule: ranks may share a directory only if every pool's page
//! bytes for a prefix are the same on every rank. A pool split across ranks
//! (state sharded by head, for example) needs one directory per rank or the
//! rank in the format tag; otherwise one rank reads another's slice.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use super::evictor::{EvictionConfig, LruFileEvictor};

/// Temporary-file counter shared by every backend of the process, so two
/// backends on one directory never pick the same temporary name.
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
use super::{PoolQuery, StorageBackend, StorageHit};
use crate::spec::PoolHitPolicy;

/// Temporary files younger than this are never removed: the file may belong to
/// a writer that has created it and not locked it yet, or to a release that
/// did not lock.
pub const TMP_MIN_AGE: Duration = Duration::from_secs(600);

/// Hex digits of a page hash, which every page file's name starts with.
const HASH_HEX: usize = 64;

/// What `open` found in the directory besides this format's page files.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Leftovers {
    /// This format's abandoned temporary files, removed.
    pub removed_tmp: usize,
    /// Page files of other storage formats, kept: outside the size limit and
    /// never evicted by this backend.
    pub other_format_files: usize,
    pub other_format_bytes: u64,
}

/// Configuration of the file backend.
#[derive(Clone, Debug)]
pub struct FileStorageConfig {
    /// Directory holding the page files (`--kv-disk-cache-dir`).
    pub dir: PathBuf,
    /// The model's storage format tag (`ModelCacheSpec::storage_format_tag`).
    pub format_tag: String,
    pub eviction: EvictionConfig,
}

pub struct FileBackend {
    dir: PathBuf,
    suffix: String,
    evictor: LruFileEvictor,
    leftovers: Leftovers,
    /// The directory, locked by the backend that reported its leftovers, so the
    /// ranks sharing it report once.
    _reporter: Option<fs::File>,
}

#[derive(Debug, thiserror::Error)]
pub enum FileStorageError {
    #[error("format tag {0:?} must be non-empty [a-z0-9._-]")]
    BadTag(String),
    #[error("cannot create {0}: {1}")]
    Dir(PathBuf, std::io::Error),
}

fn valid_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-".contains(&b))
}

/// Remove `suffix`'s abandoned temporary files and count the page files of
/// other formats (names `<hash>...bin`; anything else in the directory is not
/// a page file and is ignored).
fn sweep(dir: &Path, suffix: &str) -> Leftovers {
    let mut found = Leftovers::default();
    let Ok(entries) = fs::read_dir(dir) else {
        return found;
    };
    for e in entries.flatten() {
        let name = e.file_name();
        let Some(name) = name.to_str() else { continue };
        if let Some(stem) = name.strip_suffix(".tmp") {
            if name.starts_with('.') && stem.ends_with(suffix) && remove_if_abandoned(&e.path()) {
                found.removed_tmp += 1;
            }
        } else if let Some(stem) = name.strip_suffix(".bin")
            && !stem.ends_with(suffix)
            && stem.len() > HASH_HEX
            && stem.as_bytes()[..HASH_HEX].iter().all(u8::is_ascii_hexdigit)
            && let Ok(meta) = e.metadata()
        {
            found.other_format_files += 1;
            found.other_format_bytes += meta.len();
        }
    }
    found
}

/// Remove the temporary file at `path` if it is old enough and no process
/// holds its lock. Any doubt (no lock support, an unreadable time) keeps it.
fn remove_if_abandoned(path: &Path) -> bool {
    let Ok(file) = fs::File::open(path) else {
        return false;
    };
    let old = file
        .metadata()
        .and_then(|m| m.modified())
        .is_ok_and(|t| t.elapsed().is_ok_and(|age| age >= TMP_MIN_AGE));
    old && file.try_lock().is_ok() && fs::remove_file(path).is_ok()
}

/// Print one line about page files of other formats. The backend that prints
/// keeps the directory locked (the returned file), so the other ranks of the
/// server stay quiet.
fn report(dir: &Path, found: &Leftovers) -> Option<fs::File> {
    if found.other_format_files == 0 {
        return None;
    }
    let lock = fs::File::open(dir).ok();
    if let Some(Err(fs::TryLockError::WouldBlock)) = lock.as_ref().map(fs::File::try_lock) {
        return None;
    }
    eprintln!(
        "WARNING: disk cache directory {} holds {} page files ({:.1} GiB) of another storage format (another release, \
         model or KV format). They do not count toward --kv-disk-cache-size and are never evicted. If no other server \
         uses this directory, stop the server and delete them.",
        dir.display(),
        found.other_format_files,
        found.other_format_bytes as f64 / (1u64 << 30) as f64
    );
    lock
}

/// Write `src` to `tmp`, locked until it has its final name, so `sweep` never
/// takes a file being written for an abandoned one.
fn write_page_file(tmp: &Path, path: &Path, src: &[u8]) -> std::io::Result<()> {
    let mut file = fs::File::create(tmp)?;
    // A filesystem without locks: `sweep` cannot lock there either and keeps the file.
    let _ = file.try_lock();
    file.write_all(src)?;
    fs::rename(tmp, path)
}

impl FileBackend {
    pub fn open(config: FileStorageConfig) -> Result<Self, FileStorageError> {
        if !valid_tag(&config.format_tag) {
            return Err(FileStorageError::BadTag(config.format_tag));
        }
        fs::create_dir_all(&config.dir).map_err(|e| FileStorageError::Dir(config.dir.clone(), e))?;
        let suffix = format!("_{}", config.format_tag);
        let leftovers = sweep(&config.dir, &suffix);
        let reporter = report(&config.dir, &leftovers);
        let evictor = LruFileEvictor::new(&config.dir, &suffix, config.eviction);
        Ok(FileBackend {
            dir: config.dir,
            suffix,
            evictor,
            leftovers,
            _reporter: reporter,
        })
    }

    /// Stem (file name without `.bin`) of `hash` in `pool`; `None` is the anchor.
    fn stem(&self, hash: &str, pool: Option<&str>) -> String {
        match pool {
            None => format!("{hash}{}", self.suffix),
            Some(label) => format!("{hash}.{label}{}", self.suffix),
        }
    }

    fn path(&self, stem: &str) -> PathBuf {
        self.dir.join(format!("{stem}.bin"))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// What `open` found besides this format's page files.
    pub fn leftovers(&self) -> Leftovers {
        self.leftovers
    }

    /// Bytes of page files this backend tracks (when eviction is configured).
    pub fn tracked_bytes(&self) -> u64 {
        self.evictor.total_bytes()
    }

    /// Remove every page file of this backend's format.
    pub fn clear(&self) -> std::io::Result<()> {
        for e in fs::read_dir(&self.dir)?.flatten() {
            let name = e.file_name();
            let Some(name) = name.to_str() else { continue };
            if name.strip_suffix(".bin").is_some_and(|s| s.ends_with(&self.suffix)) {
                let _ = fs::remove_file(e.path());
            }
        }
        self.evictor.clear();
        Ok(())
    }
}

impl StorageBackend for FileBackend {
    fn exists(&self, hash: &str, pool: Option<&str>) -> bool {
        self.path(&self.stem(hash, pool)).is_file()
    }

    fn get(&self, hash: &str, pool: Option<&str>, dst: &mut [u8]) -> bool {
        let stem = self.stem(hash, pool);
        let Ok(mut f) = fs::File::open(self.path(&stem)) else {
            return false;
        };
        // A short or long file is not this page (upstream checks readinto's count).
        if f.metadata().map(|m| m.len()).ok() != Some(dst.len() as u64) {
            return false;
        }
        if f.read_exact(dst).is_err() {
            return false;
        }
        self.evictor.touch(&stem);
        true
    }

    fn set(&self, hash: &str, pool: Option<&str>, src: &[u8]) -> bool {
        let stem = self.stem(hash, pool);
        let path = self.path(&stem);
        // Same key already on disk: refresh recency, skip the rewrite.
        if path.is_file() {
            self.evictor.touch(&stem);
            return true;
        }
        if !self.evictor.reserve(&stem, src.len() as u64) {
            return false;
        }
        let tmp = self.dir.join(format!(
            ".{}.{}.{}.tmp",
            std::process::id(),
            TMP_COUNTER.fetch_add(1, Ordering::Relaxed),
            stem
        ));
        match write_page_file(&tmp, &path, src) {
            Ok(()) => {
                self.evictor.commit(&stem);
                true
            }
            Err(_) => {
                self.evictor.abort(&stem);
                let _ = fs::remove_file(&tmp);
                false
            }
        }
    }

    fn exists_prefix(&self, hashes: &[String], pools: &[PoolQuery]) -> StorageHit {
        // Upstream `batch_exists_v2`: the longest contiguous anchor prefix,
        // then each side pool keeps the prefix lengths it can restore. As in
        // SGLang 297e54fd (hicache_storage.py:981-1033), the hit is the
        // longest length every pool can restore; v0.5.22 took the minimum of
        // the pools' own boundaries, which with a trailing pool next to a
        // shorter all-pages pool (or two trailing pools) can land on a length
        // a trailing pool cannot restore and lose the whole prefetch.
        let kv_pages = hashes
            .iter()
            .position(|h| !self.exists(h, None))
            .unwrap_or(hashes.len());
        // restorable[len - 1]: a prefix of `len` pages restores every pool so far.
        let mut restorable = vec![true; kv_pages];
        let mut per_pool = Vec::new();
        for q in pools {
            if !restorable.iter().any(|&r| r) {
                break;
            }
            let present: Vec<bool> = (0..kv_pages).map(|i| self.exists(&hashes[i], Some(q.label))).collect();
            let mut boundary = 0;
            match q.hit {
                PoolHitPolicy::AllPages => {
                    boundary = present.iter().position(|&p| !p).unwrap_or(kv_pages);
                    restorable[boundary..].iter_mut().for_each(|r| *r = false);
                }
                PoolHitPolicy::TrailingPages => {
                    let trailing = q.trailing_pages.max(1);
                    for len in 1..=kv_pages {
                        if present[len.saturating_sub(trailing)..len].iter().all(|&p| p) {
                            boundary = len;
                        } else {
                            restorable[len - 1] = false;
                        }
                    }
                }
            }
            per_pool.push((q.label.to_string(), boundary));
        }
        StorageHit {
            pages: restorable.iter().rposition(|&r| r).map_or(0, |i| i + 1),
            per_pool,
        }
    }
}

#[cfg(test)]
#[path = "tests/file.rs"]
mod tests;
