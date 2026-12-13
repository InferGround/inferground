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
// Ported from sglang `python/sglang/srt/managers/cache_controller.py` at
// v0.5.22 (commit baa9befa381511cd4d56f83980951e5a45fffc6d):
// `prefetch_thread_func` / `_storage_hit_query` (existence query),
// `_page_transfer` (page reads into host slots, stopping at termination or
// the first missing page), `backup_thread_func` / `_page_backup` (page writes,
// stopping at the first failure); the side-pool reads and writes follow
// `mem_cache/hybrid_cache/hybrid_cache_controller.py` `_page_transfer_sidecar`
// (side pools only once the anchor read completed) and
// `_page_backup_with_stable_layout`. Python threads and queues -> Rust
// threads and channels; batching by STORAGE_BATCH_SIZE is not needed for the
// file backend, which works page by page anyway.

//! Background storage I/O for one rank.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex};

use super::{HostPageIo, PoolQuery, StorageBackend, StoragePool};
use crate::spec::PoolHitPolicy;

/// Pages of pools that share their page keys and host slots: the anchor and
/// the sidecars riding it, or a side pool (SWA, state) and its riders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageGroup {
    pub hashes: Vec<String>,
    /// First host slot of each page, in the slot space of the pool the
    /// group rides on.
    pub slots: Vec<u32>,
    pub pools: Vec<StoragePool>,
}

/// One side pool of an existence query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryPool {
    pub label: String,
    pub hit: PoolHitPolicy,
    /// Pages that must exist at the end of a `TrailingPages` hit.
    pub trailing_pages: usize,
}

/// Shared state of one prefetch (upstream `PrefetchOperation`).
#[derive(Default)]
pub struct PrefetchProgress {
    state: Mutex<ProgressState>,
    changed: Condvar,
    terminate: AtomicBool,
}

#[derive(Default, Clone, Debug, PartialEq, Eq)]
struct ProgressState {
    /// Pages the existence query found; `None` while it runs.
    hit_pages: Option<usize>,
    /// Leading pages read into host slots, per page group (the anchor's first).
    group_completed: Vec<usize>,
    /// The read has stopped (done, failed or terminated).
    read_finished: bool,
}

impl PrefetchProgress {
    pub fn hit_pages(&self) -> Option<usize> {
        self.state.lock().hit_pages
    }

    /// Leading anchor pages read so far.
    pub fn completed_pages(&self) -> usize {
        self.state.lock().group_completed.first().copied().unwrap_or(0)
    }

    pub fn read_finished(&self) -> bool {
        self.state.lock().read_finished
    }

    /// Ask the read to stop after the page in flight (upstream `mark_terminate`).
    pub fn terminate(&self) {
        self.terminate.store(true, Ordering::Release);
    }

    pub fn is_terminated(&self) -> bool {
        self.terminate.load(Ordering::Acquire)
    }

    /// Block until the read stops; returns the leading pages read per page
    /// group. Only call after `terminate` or once a read was submitted.
    pub fn wait_read_finished(&self) -> Vec<usize> {
        let mut s = self.state.lock();
        while !s.read_finished {
            self.changed.wait(&mut s);
        }
        s.group_completed.clone()
    }

    fn update(&self, f: impl FnOnce(&mut ProgressState)) {
        let mut s = self.state.lock();
        f(&mut s);
        self.changed.notify_all();
    }
}

/// A finished backup (upstream `ack_backup_queue` item).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackupAck {
    pub id: u64,
    /// Leading anchor pages written.
    pub completed_pages: usize,
    /// Leading pages written per page group (the anchor's first).
    pub group_completed: Vec<usize>,
}

enum PrefetchJob {
    Query {
        hashes: Vec<String>,
        pools: Vec<QueryPool>,
        progress: Arc<PrefetchProgress>,
    },
    Read {
        /// The anchor's group first.
        groups: Vec<PageGroup>,
        progress: Arc<PrefetchProgress>,
    },
}

struct BackupJob {
    id: u64,
    groups: Vec<PageGroup>,
}

/// Storage I/O threads of one rank: a prefetch thread and a backup thread.
pub struct StorageWorker {
    prefetch_tx: Option<Sender<PrefetchJob>>,
    backup_tx: Option<Sender<BackupJob>>,
    backup_acks: Receiver<BackupAck>,
    threads: Vec<JoinHandle<()>>,
    /// The host pages, held so that the last reference is never an I/O
    /// thread's: they go once the threads are joined, on the thread that
    /// drops the worker (a model's host pages may free device memory, which
    /// targets the dropping thread's device).
    _host: Arc<dyn HostPageIo>,
}

impl StorageWorker {
    pub fn spawn(backend: Arc<dyn StorageBackend>, host: Arc<dyn HostPageIo>) -> Self {
        let (prefetch_tx, prefetch_rx) = mpsc::channel::<PrefetchJob>();
        let (backup_tx, backup_rx) = mpsc::channel::<BackupJob>();
        let (ack_tx, backup_acks) = mpsc::channel::<BackupAck>();
        let (b1, h1, h2) = (Arc::clone(&backend), Arc::clone(&host), Arc::clone(&host));
        let prefetch = thread::Builder::new()
            .name("cache-l3-prefetch".into())
            .spawn(move || {
                for job in prefetch_rx {
                    run_prefetch(&*b1, &*h1, job);
                }
            })
            .expect("spawn the storage prefetch thread");
        let backup = thread::Builder::new()
            .name("cache-l3-backup".into())
            .spawn(move || {
                for job in backup_rx {
                    let group_completed = run_backup(&*backend, &*h2, &job.groups);
                    if ack_tx
                        .send(BackupAck {
                            id: job.id,
                            completed_pages: group_completed.first().copied().unwrap_or(0),
                            group_completed,
                        })
                        .is_err()
                    {
                        return;
                    }
                }
            })
            .expect("spawn the storage backup thread");
        StorageWorker {
            prefetch_tx: Some(prefetch_tx),
            backup_tx: Some(backup_tx),
            backup_acks,
            threads: vec![prefetch, backup],
            _host: host,
        }
    }

    /// Start the existence query of a prefetch (upstream `prefetch`):
    /// `hashes` are the anchor's pages, `pools` the side pools to check.
    pub fn query(&self, hashes: Vec<String>, pools: Vec<QueryPool>) -> Arc<PrefetchProgress> {
        let progress = Arc::new(PrefetchProgress::default());
        self.send_prefetch(PrefetchJob::Query {
            hashes,
            pools,
            progress: Arc::clone(&progress),
        });
        progress
    }

    /// Read the hit pages into host slots (upstream `_page_transfer`, then
    /// `_page_transfer_sidecar`): the anchor's group first, the other
    /// groups only once it read every page.
    pub fn read(&self, groups: Vec<PageGroup>, progress: &Arc<PrefetchProgress>) {
        assert!(!groups.is_empty(), "a read needs the anchor's group");
        for g in &groups {
            assert_eq!(g.hashes.len(), g.slots.len());
        }
        self.send_prefetch(PrefetchJob::Read {
            groups,
            progress: Arc::clone(progress),
        });
    }

    fn send_prefetch(&self, job: PrefetchJob) {
        self.prefetch_tx
            .as_ref()
            .expect("worker running")
            .send(job)
            .expect("storage prefetch thread alive");
    }

    /// Queue a backup of host pages to storage (upstream `write_storage`).
    pub fn backup(&self, id: u64, groups: Vec<PageGroup>) {
        for g in &groups {
            assert_eq!(g.hashes.len(), g.slots.len());
        }
        self.backup_tx
            .as_ref()
            .expect("worker running")
            .send(BackupJob { id, groups })
            .expect("storage backup thread alive");
    }

    /// Finished backups so far, without blocking.
    pub fn take_backup_acks(&self) -> Vec<BackupAck> {
        self.backup_acks.try_iter().collect()
    }

    /// Block for the next backup ack (tests and shutdown).
    pub fn wait_backup_ack(&self) -> Option<BackupAck> {
        self.backup_acks.recv().ok()
    }
}

impl Drop for StorageWorker {
    fn drop(&mut self) {
        self.prefetch_tx.take();
        self.backup_tx.take();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn run_prefetch(backend: &dyn StorageBackend, host: &dyn HostPageIo, job: PrefetchJob) {
    match job {
        PrefetchJob::Query { hashes, pools, progress } => {
            let pages = if progress.is_terminated() {
                0
            } else {
                let queries: Vec<PoolQuery<'_>> = pools
                    .iter()
                    .map(|p| PoolQuery {
                        label: &p.label,
                        hit: p.hit,
                        trailing_pages: p.trailing_pages,
                    })
                    .collect();
                backend.exists_prefix(&hashes, &queries).pages
            };
            progress.update(|s| s.hit_pages = Some(pages));
        }
        PrefetchJob::Read { groups, progress } => {
            progress.update(|s| s.group_completed = vec![0; groups.len()]);
            for (gi, g) in groups.iter().enumerate() {
                // Side pools only after the anchor read every page (upstream
                // `_page_transfer_sidecar`): a short anchor read voids them.
                if gi > 0 && progress.completed_pages() != groups[0].hashes.len() {
                    break;
                }
                read_group(backend, host, g, |done| progress.update(|s| s.group_completed[gi] = done), || {
                    progress.is_terminated()
                });
            }
            progress.update(|s| s.read_finished = true);
        }
    }
}

/// Read a group's pages in order, stopping at the first page any of its
/// pools lacks or at termination.
fn read_group(
    backend: &dyn StorageBackend,
    host: &dyn HostPageIo,
    g: &PageGroup,
    mut done: impl FnMut(usize),
    terminated: impl Fn() -> bool,
) {
    let mut bufs: Vec<Vec<u8>> = g.pools.iter().map(|p| vec![0u8; host.page_bytes(p.name)]).collect();
    'pages: for (i, (hash, &slot)) in g.hashes.iter().zip(&g.slots).enumerate() {
        if terminated() {
            break;
        }
        for (p, buf) in g.pools.iter().zip(bufs.iter_mut()) {
            if !backend.get(hash, p.label.as_deref(), buf) {
                break 'pages;
            }
        }
        for (p, buf) in g.pools.iter().zip(&bufs) {
            host.write_page(p.name, slot, buf);
        }
        done(i + 1);
    }
}

/// Write every group's pages, each stopping at its first failure; returns
/// the leading pages written per group.
fn run_backup(backend: &dyn StorageBackend, host: &dyn HostPageIo, groups: &[PageGroup]) -> Vec<usize> {
    groups
        .iter()
        .map(|g| {
            let mut bufs: Vec<Vec<u8>> = g.pools.iter().map(|p| vec![0u8; host.page_bytes(p.name)]).collect();
            let mut completed = 0;
            for (hash, &slot) in g.hashes.iter().zip(&g.slots) {
                for (p, buf) in g.pools.iter().zip(bufs.iter_mut()) {
                    host.read_page(p.name, slot, buf);
                    if !backend.set(hash, p.label.as_deref(), buf) {
                        return completed;
                    }
                }
                completed += 1;
            }
            completed
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::PoolName;
    use crate::storage::StorageHit;

    struct NoStorage;

    impl StorageBackend for NoStorage {
        fn exists(&self, _hash: &str, _pool: Option<&str>) -> bool {
            false
        }
        fn get(&self, _hash: &str, _pool: Option<&str>, _dst: &mut [u8]) -> bool {
            false
        }
        fn set(&self, _hash: &str, _pool: Option<&str>, _src: &[u8]) -> bool {
            true
        }
        fn exists_prefix(&self, _hashes: &[String], _pools: &[PoolQuery]) -> StorageHit {
            StorageHit::default()
        }
    }

    /// Host pages that report the thread they are dropped on.
    struct Pages(Sender<thread::ThreadId>);

    impl HostPageIo for Pages {
        fn page_bytes(&self, _pool: PoolName) -> usize {
            8
        }
        fn read_page(&self, _pool: PoolName, _slot: u32, _dst: &mut [u8]) {}
        fn write_page(&self, _pool: PoolName, _slot: u32, _src: &[u8]) {}
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            let _ = self.0.send(thread::current().id());
        }
    }

    /// A model's host pages may free device memory when they go, which targets the device of the
    /// thread they go on: that is the owner's thread, never an I/O thread.
    #[test]
    fn the_host_pages_are_released_on_the_thread_that_drops_the_worker() {
        for backup in [false, true] {
            let (tx, dropped_on) = mpsc::channel();
            let worker = StorageWorker::spawn(Arc::new(NoStorage), Arc::new(Pages(tx)));
            if backup {
                let pools = vec![StoragePool {
                    name: PoolName::Kv,
                    label: None,
                    hit: PoolHitPolicy::AllPages,
                }];
                worker.backup(1, vec![PageGroup { hashes: vec!["a".into()], slots: vec![0], pools }]);
            }
            drop(worker);
            assert_eq!(dropped_on.recv().unwrap(), thread::current().id(), "backup={backup}");
        }
    }
}
