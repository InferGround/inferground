//! Shared grammar bitmaps between the frontend and the workers.
//!
//! The matchers live in the frontend process; the worker that applies the
//! masks is another process. A rank's masks of one step are up to
//! 32 requests x 6 rows x 4,040 words (about 3.1 MB), so they do not travel in
//! the JSON frames: the frontend writes them into one file-backed `MAP_SHARED`
//! mapping under the launch's session directory, and the `Mask` frame only
//! names the rows. Every worker maps the same file read-only and reads its
//! own region.
//!
//! Layout: `ranks` regions back to back, region `r` at word
//! `r * rows_per_rank * words`, row `i` of a region at word `i * words` inside
//! it (bit `t` of word `t / 32` = token `t` allowed, the `GrammarMatcher`
//! bitmap). One contiguous file (rather than a file per rank) lets the
//! frontend run the masks of every rank of a step in a single
//! `MaskWorkerPool::step` over one slice.
//!
//! Access protocol (no locks): the frontend writes rank `r`'s region only
//! between receiving that rank's `Drafts` of a step and sending its `Mask`;
//! the worker reads it only between receiving that `Mask` and sending its
//! next `Drafts`. The socket round trip orders the two (both ends make system
//! calls on the same stream). A real engine must have finished its host to
//! device copy of the rows before it sends the next `Drafts`.

#![allow(unsafe_code)]

use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::geometry::{MAX_RUNNING_PER_RANK, NEXTN};

/// Bitmap rows per constrained request and step: the draft chain (K = 5)
/// plus the bonus row.
pub const ROWS_PER_REQUEST: usize = NEXTN as usize + 1;
/// Bitmap rows per rank: every running request constrained.
pub const ROWS_PER_RANK: usize = MAX_RUNNING_PER_RANK as usize * ROWS_PER_REQUEST;
/// File name of the buffer inside the session directory.
pub const FILE_NAME: &str = "grammar-masks.bin";

/// Geometry of the shared buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskLayout {
    pub ranks: u16,
    pub rows_per_rank: usize,
    /// `u32` words per row: `ceil(vocab / 32)`.
    pub words: usize,
}

impl MaskLayout {
    /// The serving layout for a model vocabulary (`config.json` `vocab_size`).
    pub fn for_vocab(ranks: u16, vocab: usize) -> Self {
        Self { ranks, rows_per_rank: ROWS_PER_RANK, words: vocab.div_ceil(32) }
    }

    /// Words of one rank's region.
    pub fn region_words(&self) -> usize {
        self.rows_per_rank * self.words
    }

    /// Bytes of one rank's region.
    pub fn region_bytes(&self) -> usize {
        self.region_words() * 4
    }

    /// Bytes of the whole file.
    pub fn file_bytes(&self) -> usize {
        self.region_bytes() * usize::from(self.ranks)
    }

    /// First row of rank `rank`'s region in the whole buffer.
    pub fn first_row(&self, rank: u16) -> usize {
        usize::from(rank) * self.rows_per_rank
    }
}

/// Where the workers find the buffer (part of the worker payload).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskFile {
    pub path: PathBuf,
    pub layout: MaskLayout,
}

/// One `MAP_SHARED` mapping of a whole file.
struct Mapping {
    ptr: *mut u32,
    words: usize,
    _file: File,
}

// SAFETY: the mapping is plain memory owned by this value; who may touch it
// when is the access protocol of the module docs, not thread identity.
unsafe impl Send for Mapping {}

impl Mapping {
    fn map(file: File, bytes: usize, writable: bool) -> io::Result<Self> {
        if bytes == 0 || !bytes.is_multiple_of(4) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "mask buffer size must be a positive multiple of 4"));
        }
        let actual = file.metadata()?.len();
        if actual != bytes as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("mask buffer is {actual} bytes, the layout needs {bytes}"),
            ));
        }
        let prot = if writable { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ };
        // SAFETY: a fresh shared mapping of `bytes` bytes of an open file
        // descriptor whose size was just checked; the result is checked.
        let ptr = unsafe {
            libc::mmap(std::ptr::null_mut(), bytes, prot, libc::MAP_SHARED, std::os::fd::AsRawFd::as_raw_fd(&file), 0)
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { ptr: ptr.cast(), words: bytes / 4, _file: file })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the pointer and length are the ones `mmap` returned.
        unsafe {
            libc::munmap(self.ptr.cast(), self.words * 4);
        }
    }
}

/// The frontend's writable view of the whole buffer.
pub struct FrontendMasks {
    map: Mapping,
    layout: MaskLayout,
}

impl FrontendMasks {
    /// Create (or truncate) the file at `path` sized for `layout`, zeroed.
    pub fn create(path: &Path, layout: MaskLayout) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(path)?;
        file.set_len(layout.file_bytes() as u64)?;
        Ok(Self { map: Mapping::map(file, layout.file_bytes(), true)?, layout })
    }

    pub fn layout(&self) -> MaskLayout {
        self.layout
    }

    /// The whole buffer. Only valid to write within the protocol windows of
    /// the module docs (the caller sequences the ranks it writes).
    pub fn bitmap_mut(&mut self) -> &mut [u32] {
        // Writes of the previous holder of the buffer stay before this point.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        // SAFETY: the mapping is `words` words, readable and writable, and
        // lives as long as `self`; `&mut self` makes this the only view in
        // this process. The workers do not read a region while it is written
        // (access protocol of the module docs).
        unsafe { std::slice::from_raw_parts_mut(self.map.ptr, self.map.words) }
    }
}

/// A worker's read-only view of its rank's region.
pub struct WorkerMasks {
    map: Mapping,
    layout: MaskLayout,
    rank: u16,
}

impl WorkerMasks {
    /// Map the buffer the frontend created.
    pub fn open(file: &MaskFile, rank: u16) -> io::Result<Self> {
        if rank >= file.layout.ranks {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("rank {rank} has no mask region")));
        }
        let handle = File::open(&file.path)?;
        Ok(Self { map: Mapping::map(handle, file.layout.file_bytes(), false)?, layout: file.layout, rank })
    }

    pub fn words(&self) -> usize {
        self.layout.words
    }

    /// This rank's rows. Only valid to call after the `Mask` frame of a step
    /// arrived and to hold until the next `Drafts` is sent (the frontend
    /// does not write the region in that window).
    pub fn region(&self) -> &[u32] {
        let start = usize::from(self.rank) * self.layout.region_words();
        debug_assert!(start + self.layout.region_words() <= self.map.words);
        // Reads of the region stay after the frame that handed it over.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        // SAFETY: the region is inside the mapping (checked size), the mapping
        // lives as long as `self`, and by the access protocol nobody writes it
        // while the returned borrow is in use.
        unsafe { std::slice::from_raw_parts(self.map.ptr.add(start), self.layout.region_words()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_file(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dsv41f-masks-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(FILE_NAME)
    }

    #[test]
    fn serving_layout_matches_the_design_sizes() {
        let layout = MaskLayout::for_vocab(8, 129_280);
        assert_eq!(layout.words, 4040);
        assert_eq!(layout.rows_per_rank, 32 * 6);
        assert_eq!(layout.region_bytes(), 32 * 6 * 4040 * 4);
        assert_eq!(layout.region_bytes(), 3_102_720);
        assert_eq!(layout.file_bytes(), 8 * 3_102_720);
        assert_eq!(layout.first_row(3), 3 * 192);
        // A vocabulary that is not a multiple of 32 rounds the row up.
        assert_eq!(MaskLayout::for_vocab(1, 33).words, 2);
    }

    #[test]
    fn frontend_writes_are_seen_by_the_rank_region_only() {
        let layout = MaskLayout { ranks: 3, rows_per_rank: 4, words: 5 };
        let path = temp_file("regions");
        let mut front = FrontendMasks::create(&path, layout).unwrap();
        let file = MaskFile { path: path.clone(), layout };
        let workers: Vec<_> = (0..3).map(|r| WorkerMasks::open(&file, r).unwrap()).collect();
        assert!(WorkerMasks::open(&file, 3).is_err());
        assert!(workers.iter().all(|w| w.region().iter().all(|&w| w == 0)), "a new buffer is zeroed");
        {
            let bitmap = front.bitmap_mut();
            assert_eq!(bitmap.len(), 3 * 4 * 5);
            // Row 2 of rank 1 and row 0 of rank 2.
            let row = (layout.first_row(1) + 2) * layout.words;
            bitmap[row..row + 5].copy_from_slice(&[1, 2, 3, 4, 5]);
            let row = layout.first_row(2) * layout.words;
            bitmap[row] = 0xFFFF_FFFF;
        }
        assert!(workers[0].region().iter().all(|&w| w == 0));
        assert_eq!(&workers[1].region()[10..15], &[1, 2, 3, 4, 5]);
        assert_eq!(workers[1].region().iter().filter(|&&w| w != 0).count(), 5);
        assert_eq!(workers[2].region()[0], 0xFFFF_FFFF);
        // A file of the wrong size is refused.
        let other = MaskFile { path: path.clone(), layout: MaskLayout { words: 6, ..layout } };
        assert!(WorkerMasks::open(&other, 0).is_err());
        drop(workers);
        drop(front);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
