//! Disk tier (L3): page-keyed storage backends and the background worker
//! that moves pages between the host tier and a backend.
//!
//! A page is keyed by its SHA256 chain hash (`crate::page_key`), so a page's
//! key depends on every token before it and on the request namespace. The
//! host tier owns the bytes in flight; `HostPageIo` (implemented by the
//! model's host pools) reads and writes one page of one pool.

pub mod evictor;
pub mod file;
pub mod worker;

pub use evictor::{EvictionConfig, LruFileEvictor};
pub use file::{FileBackend, FileStorageConfig, FileStorageError};
pub use worker::{PageGroup, PrefetchProgress, QueryPool, StorageWorker};

use crate::spec::{PoolHitPolicy, PoolName};

/// A side pool in an existence query (upstream `PoolTransfer` in
/// `batch_exists_v2`).
#[derive(Clone, Copy, Debug)]
pub struct PoolQuery<'a> {
    /// File-name label of the pool (`PoolDecl::label`).
    pub label: &'a str,
    pub hit: PoolHitPolicy,
    /// Pages that must exist at the end of a `TrailingPages` hit.
    pub trailing_pages: usize,
}

/// Result of an existence query: usable pages, and each side pool's boundary
/// (upstream `PoolTransferResult`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StorageHit {
    pub pages: usize,
    pub per_pool: Vec<(String, usize)>,
}

/// Page storage keyed by (hash, pool). `pool == None` is the anchor pool.
pub trait StorageBackend: Send + Sync {
    fn exists(&self, hash: &str, pool: Option<&str>) -> bool;
    /// Read the page into `dst` (exactly its size); false when absent or a
    /// different size.
    fn get(&self, hash: &str, pool: Option<&str>, dst: &mut [u8]) -> bool;
    /// Store the page; true when it is on storage (written now or already there).
    fn set(&self, hash: &str, pool: Option<&str>, src: &[u8]) -> bool;
    /// Usable prefix of `hashes` across the anchor and `pools`.
    fn exists_prefix(&self, hashes: &[String], pools: &[PoolQuery]) -> StorageHit;
}

/// Byte access to host-tier pages, implemented by the model's host pools.
/// `slot` is the first host token slot of a page (a multiple of the page
/// size). Called from the storage worker thread.
pub trait HostPageIo: Send + Sync {
    /// Bytes one page of `pool` occupies on the host (all its layers).
    fn page_bytes(&self, pool: PoolName) -> usize;
    fn read_page(&self, pool: PoolName, slot: u32, dst: &mut [u8]);
    fn write_page(&self, pool: PoolName, slot: u32, src: &[u8]);
}

/// One pool a storage operation moves: its host-side name and file label.
/// The anchor pool has `label == None`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoragePool {
    pub name: PoolName,
    pub label: Option<String>,
    pub hit: PoolHitPolicy,
}
