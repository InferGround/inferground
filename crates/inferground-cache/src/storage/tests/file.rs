//! File backend tests. Scratch directories live under the workspace
//! `target/` directory.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

static SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) fn scratch_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/inferground-cache-test")
        .join(format!("{name}-{}-{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn backend(dir: &Path, tag: &str, eviction: EvictionConfig) -> FileBackend {
    FileBackend::open(FileStorageConfig {
        dir: dir.to_path_buf(),
        format_tag: tag.into(),
        eviction,
    })
    .unwrap()
}

fn h(i: usize) -> String {
    format!("{i:064x}")
}

#[test]
fn pages_round_trip_under_tagged_names() {
    let dir = scratch_dir("roundtrip");
    let b = backend(&dir, "m-fp8-v1", EvictionConfig::default());
    assert!(b.set(&h(1), None, &[7u8; 64]));
    assert!(b.set(&h(1), Some("idx"), &[9u8; 16]));
    assert!(dir.join(format!("{}_m-fp8-v1.bin", h(1))).is_file());
    assert!(dir.join(format!("{}.idx_m-fp8-v1.bin", h(1))).is_file());
    let mut out = [0u8; 64];
    assert!(b.get(&h(1), None, &mut out));
    assert_eq!(out, [7u8; 64]);
    let mut wrong = [0u8; 63];
    assert!(!b.get(&h(1), None, &mut wrong), "size mismatch is a miss");
    assert!(!b.get(&h(2), None, &mut out));
    // No temporary files are left behind.
    let leftovers = fs::read_dir(&dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".tmp")).count();
    assert_eq!(leftovers, 0);
}

#[test]
fn a_new_format_tag_never_matches_old_files() {
    let dir = scratch_dir("tags");
    let old = backend(&dir, "m-fp8-v1", EvictionConfig::default());
    assert!(old.set(&h(1), None, &[1u8; 8]));
    let new = backend(&dir, "m-fp8-v2", EvictionConfig::default());
    assert!(!new.exists(&h(1), None));
    let mut out = [0u8; 8];
    assert!(!new.get(&h(1), None, &mut out));
}

#[test]
fn prefix_query_follows_the_hit_policies() {
    let dir = scratch_dir("prefix");
    let b = backend(&dir, "t", EvictionConfig::default());
    let hashes: Vec<String> = (0..6).map(h).collect();
    for x in &hashes[..5] {
        assert!(b.set(x, None, &[1u8; 8]));
    }
    // Anchor prefix is 5 pages.
    assert_eq!(b.exists_prefix(&hashes, &[]).pages, 5);
    // An all-pages pool missing page 3 caps the hit at 3.
    for x in [&hashes[0], &hashes[1], &hashes[2], &hashes[4]] {
        assert!(b.set(x, Some("all"), &[2u8; 8]));
    }
    let all = PoolQuery {
        label: "all",
        hit: PoolHitPolicy::AllPages,
        trailing_pages: 1,
    };
    assert_eq!(b.exists_prefix(&hashes, &[all]).pages, 3);
    // A trailing pool needs only the last page of the hit: page 4 -> 5 pages.
    assert!(b.set(&hashes[4], Some("tail"), &[3u8; 8]));
    let tail = PoolQuery {
        label: "tail",
        hit: PoolHitPolicy::TrailingPages,
        trailing_pages: 1,
    };
    let r = b.exists_prefix(&hashes, &[tail]);
    assert_eq!(r.pages, 5);
    assert_eq!(r.per_pool, vec![("tail".to_string(), 5)]);
    // Two trailing pages needed: pages 3 and 4 -> page 3 lacks it, and no
    // shorter prefix ends on two present pages -> 0.
    let tail2 = PoolQuery {
        trailing_pages: 2,
        ..tail
    };
    assert_eq!(b.exists_prefix(&hashes, &[tail2]).pages, 0);
}

#[test]
fn the_hit_is_the_longest_prefix_every_pool_restores() {
    // Anchor pages 0..6; an all-pages pool has pages 0..4 (boundary 4); a
    // one-page trailing pool has pages 2 and 5 only. Each pool's own
    // boundary is 4 and 6, but at 4 pages the trailing pool needs page 3,
    // which it lacks: the longest prefix both restore is 3 (SGLang 297e54fd
    // `batch_exists_v2`; v0.5.22's minimum of boundaries would say 4).
    let dir = scratch_dir("restorable");
    let b = backend(&dir, "t", EvictionConfig::default());
    let hashes: Vec<String> = (0..6).map(h).collect();
    for x in &hashes {
        assert!(b.set(x, None, &[1u8; 8]));
    }
    for x in &hashes[..4] {
        assert!(b.set(x, Some("all"), &[2u8; 8]));
    }
    for i in [2, 5] {
        assert!(b.set(&hashes[i], Some("tail"), &[3u8; 8]));
    }
    let all = PoolQuery {
        label: "all",
        hit: PoolHitPolicy::AllPages,
        trailing_pages: 1,
    };
    let tail = PoolQuery {
        label: "tail",
        hit: PoolHitPolicy::TrailingPages,
        trailing_pages: 1,
    };
    let r = b.exists_prefix(&hashes, &[all, tail]);
    assert_eq!(r.pages, 3);
    assert_eq!(r.per_pool, vec![("all".to_string(), 4), ("tail".to_string(), 6)]);
    // The order of the pools does not matter.
    assert_eq!(b.exists_prefix(&hashes, &[tail, all]).pages, 3);
    // A zero-byte anchor page (a pool whose pages carry no bytes) still counts.
    assert!(b.set(&h(9), None, &[]));
    assert!(b.exists(&h(9), None));
    assert!(b.get(&h(9), None, &mut []));
}

#[test]
fn the_cap_evicts_least_recently_used_files() {
    let dir = scratch_dir("lru");
    let cap = EvictionConfig {
        max_size_bytes: 300,
        min_free_bytes: 0,
        eviction_ratio: 0.9,
        ..EvictionConfig::default()
    };
    let b = backend(&dir, "t", cap);
    for i in 0..3 {
        assert!(b.set(&h(i), None, &[i as u8; 100]));
    }
    // Touch page 0 so page 1 is the oldest.
    let mut out = [0u8; 100];
    assert!(b.get(&h(0), None, &mut out));
    // A fourth page evicts down to 270 - 100 = 170 bytes: one victim, page 1.
    assert!(b.set(&h(3), None, &[3u8; 100]));
    assert!(b.exists(&h(0), None));
    assert!(!b.exists(&h(1), None));
    assert!(b.exists(&h(2), None) || b.exists(&h(3), None));
    assert!(b.tracked_bytes() <= 300);
    // A page larger than the cap is refused.
    assert!(!b.set(&h(9), None, &[0u8; 400]));
}

#[test]
fn reopening_adopts_existing_files_under_the_cap() {
    let dir = scratch_dir("reopen");
    let unbounded = backend(&dir, "t", EvictionConfig::default());
    for i in 0..5 {
        assert!(unbounded.set(&h(i), None, &[1u8; 100]));
    }
    let capped = backend(
        &dir,
        "t",
        EvictionConfig {
            max_size_bytes: 300,
            ..EvictionConfig::default()
        },
    );
    // Existing 500 bytes are trimmed to <= 270 at open.
    assert!(capped.tracked_bytes() <= 270);
    let present = (0..5).filter(|&i| capped.exists(&h(i), None)).count();
    assert_eq!(present as u64 * 100, capped.tracked_bytes());
}

#[test]
fn bad_tags_are_rejected() {
    let dir = scratch_dir("badtag");
    for tag in ["", "Model", "a/b", "x y"] {
        assert!(matches!(
            FileBackend::open(FileStorageConfig {
                dir: dir.clone(),
                format_tag: tag.into(),
                eviction: EvictionConfig::default(),
            }),
            Err(FileStorageError::BadTag(_))
        ));
    }
}

fn dir_bytes(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".bin"))
        .map(|e| e.metadata().unwrap().len())
        .sum()
}

fn tmp_files(dir: &Path) -> usize {
    fs::read_dir(dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".tmp")).count()
}

#[test]
fn ranks_sharing_a_directory_read_each_others_pages() {
    let dir = scratch_dir("shared-read");
    let a = backend(&dir, "t", EvictionConfig::default());
    let b = backend(&dir, "t", EvictionConfig::default());
    assert!(a.set(&h(1), None, &[5u8; 64]));
    assert!(a.set(&h(1), Some("swa"), &[6u8; 32]));
    assert!(b.exists(&h(1), None) && b.exists(&h(1), Some("swa")));
    let (mut kv, mut swa) = ([0u8; 64], [0u8; 32]);
    assert!(b.get(&h(1), None, &mut kv) && b.get(&h(1), Some("swa"), &mut swa));
    assert_eq!((kv, swa), ([5u8; 64], [6u8; 32]));
    // The second writer of a page already on disk skips the rewrite.
    assert!(b.set(&h(1), None, &[7u8; 64]));
    assert!(a.get(&h(1), None, &mut kv));
    assert_eq!(kv, [5u8; 64]);
}

#[test]
fn concurrent_writers_of_one_page_leave_one_whole_page() {
    let dir = scratch_dir("shared-race");
    let backends: Vec<_> = (0..4).map(|_| std::sync::Arc::new(backend(&dir, "t", EvictionConfig::default()))).collect();
    const PAGES: usize = 200;
    const BYTES: usize = 1 << 16;
    std::thread::scope(|scope| {
        for (rank, b) in backends.iter().enumerate() {
            scope.spawn(move || {
                // Every rank writes every page with its own fill byte.
                for i in 0..PAGES {
                    assert!(b.set(&h(i), None, &vec![rank as u8 + 1; BYTES]));
                }
            });
        }
    });
    assert_eq!(tmp_files(&dir), 0, "no temporary file is left behind");
    let mut out = vec![0u8; BYTES];
    for i in 0..PAGES {
        assert!(backends[0].get(&h(i), None, &mut out));
        let first = out[0];
        assert!((1..=4).contains(&first), "page {i} holds a writer's bytes");
        assert!(out.iter().all(|&b| b == first), "page {i} is one writer's whole page");
    }
}

#[test]
fn a_page_removed_or_cut_short_under_a_reader_is_a_miss() {
    let dir = scratch_dir("shared-gone");
    let a = backend(&dir, "t", EvictionConfig::default());
    assert!(a.set(&h(1), None, &[1u8; 64]));
    assert!(a.set(&h(2), None, &[2u8; 64]));
    assert!(a.exists(&h(1), None));
    // Another rank evicts page 1 between the existence query and the read.
    fs::remove_file(dir.join(format!("{}_t.bin", h(1)))).unwrap();
    let mut out = [0u8; 64];
    assert!(!a.get(&h(1), None, &mut out));
    // A torn file (never produced by `set`, which renames whole files) is a miss too.
    fs::write(dir.join(format!("{}_t.bin", h(2))), [2u8; 10]).unwrap();
    assert!(!a.get(&h(2), None, &mut out));
}

#[test]
fn the_cap_bounds_a_shared_directory_not_one_ranks_writes() {
    let dir = scratch_dir("shared-cap");
    const PAGE: u64 = 100;
    const CAP: u64 = 4_000;
    const RESYNC: u64 = 500;
    let eviction = EvictionConfig {
        max_size_bytes: CAP,
        resync_bytes: RESYNC,
        resync_min_interval: std::time::Duration::ZERO,
        ..EvictionConfig::default()
    };
    let ranks: Vec<_> = (0..4).map(|_| backend(&dir, "t", eviction)).collect();
    let mut worst = 0;
    for i in 0..400 {
        let rank = &ranks[i % ranks.len()];
        assert!(rank.set(&h(i), None, &[1u8; PAGE as usize]));
        worst = worst.max(dir_bytes(&dir));
    }
    // Each other rank may have admitted up to RESYNC bytes this rank has not
    // rescanned yet.
    let slack = (ranks.len() as u64 - 1) * (RESYNC + PAGE);
    assert!(worst <= CAP + slack, "directory reached {worst} bytes, cap {CAP} + slack {slack}");
    // Without the rescans the four ranks would hold four caps' worth.
    assert!(dir_bytes(&dir) <= CAP + slack);
    // Recent pages written by any rank are still readable by every rank.
    let mut out = [0u8; PAGE as usize];
    for i in 396..400 {
        for rank in &ranks {
            assert!(rank.get(&h(i), None, &mut out), "page {i}");
        }
    }
}

#[test]
fn a_rank_evicting_another_ranks_page_leaves_the_other_a_miss_not_an_error() {
    let dir = scratch_dir("shared-evict");
    let eviction = EvictionConfig {
        max_size_bytes: 300,
        resync_bytes: 1,
        resync_min_interval: std::time::Duration::ZERO,
        ..EvictionConfig::default()
    };
    let a = backend(&dir, "t", eviction);
    let b = backend(&dir, "t", eviction);
    for i in 0..3 {
        assert!(a.set(&h(i), None, &[1u8; 100]));
    }
    // B rescans, sees A's 300 bytes and evicts the oldest of them.
    assert!(b.set(&h(9), None, &[2u8; 100]));
    assert!(dir_bytes(&dir) <= 300);
    let mut out = [0u8; 100];
    assert!(!a.exists(&h(0), None) && !a.get(&h(0), None, &mut out));
    // A keeps writing: its own index drops the vanished file on rescan.
    assert!(a.set(&h(10), None, &[3u8; 100]));
    assert!(dir_bytes(&dir) <= 300);
    assert!(a.tracked_bytes() <= 300);
}

#[test]
fn rescans_wait_out_the_minimum_interval() {
    let dir = scratch_dir("shared-interval");
    let eviction = |interval| EvictionConfig {
        max_size_bytes: 1 << 20,
        resync_bytes: 1,
        resync_min_interval: interval,
        ..EvictionConfig::default()
    };
    let slow = backend(&dir, "t", eviction(std::time::Duration::from_secs(3600)));
    let other = backend(&dir, "t", EvictionConfig::default());
    assert!(other.set(&h(1), None, &[1u8; 100]));
    // Within the interval a write does not rescan: the other rank's page is unseen.
    assert!(slow.set(&h(2), None, &[2u8; 100]));
    assert_eq!(slow.tracked_bytes(), 100);
    // With no interval the next write picks it up.
    let eager = backend(&dir, "t", eviction(std::time::Duration::ZERO));
    assert!(other.set(&h(3), None, &[3u8; 100]));
    assert_eq!(eager.tracked_bytes(), 200, "the open scan saw pages 1 and 2");
    assert!(eager.set(&h(4), None, &[4u8; 100]));
    assert_eq!(eager.tracked_bytes(), 400, "the rescan found page 3");
}

/// An abandoned temporary file of `tag`, `age` old, as a killed writer leaves it.
fn leave_tmp(dir: &Path, i: usize, tag: &str, age: Duration) -> (PathBuf, fs::File) {
    let path = dir.join(format!(".4242.{i}.{}_{tag}.tmp", h(i)));
    let mut file = fs::File::create(&path).unwrap();
    file.write_all(&[3u8; 40]).unwrap();
    file.set_modified(std::time::SystemTime::now() - age).unwrap();
    (path, file)
}

#[test]
fn opening_removes_abandoned_temporary_files_and_no_others() {
    let dir = scratch_dir("tmp-sweep");
    fs::create_dir_all(&dir).unwrap();
    let old = TMP_MIN_AGE * 2;
    let (abandoned, file) = leave_tmp(&dir, 1, "t", old);
    drop(file);
    // Old, but its writer is alive: it still holds the lock.
    let (writing, writer) = leave_tmp(&dir, 2, "t", old);
    writer.try_lock().unwrap();
    // Too young to tell, and another format's.
    let (young, _) = leave_tmp(&dir, 3, "t", Duration::ZERO);
    let (other, _) = leave_tmp(&dir, 4, "u", old);
    // Not named as this backend names its files.
    let foreign = dir.join("notes_t.tmp");
    fs::write(&foreign, b"x").unwrap();
    fs::File::open(&foreign).unwrap().set_modified(std::time::SystemTime::now() - old).unwrap();

    let b = backend(&dir, "t", EvictionConfig::default());
    assert_eq!(b.leftovers(), Leftovers { removed_tmp: 1, ..Leftovers::default() });
    assert!(!abandoned.exists());
    assert!(writing.exists() && young.exists() && other.exists() && foreign.exists());
    // The writer died: the next start takes its file.
    drop(writer);
    assert_eq!(backend(&dir, "t", EvictionConfig::default()).leftovers().removed_tmp, 1);
    assert!(!writing.exists());
}

#[test]
fn a_page_being_written_is_locked_until_it_has_its_name() {
    let dir = scratch_dir("tmp-lock");
    let b = backend(&dir, "t", EvictionConfig::default());
    assert!(b.set(&h(1), None, &[1u8; 64]));
    // The lock went with the writer's handle, and nothing temporary is left.
    fs::File::open(dir.join(format!("{}_t.bin", h(1)))).unwrap().try_lock().unwrap();
    assert_eq!(tmp_files(&dir), 0);
}

#[test]
fn opening_counts_other_formats_reports_once_and_deletes_nothing() {
    let dir = scratch_dir("other-format");
    let old = backend(&dir, "m-v1", EvictionConfig::default());
    assert!(old.set(&h(1), None, &[1u8; 100]));
    assert!(old.set(&h(1), Some("state"), &[1u8; 20]));
    drop(old);
    fs::write(dir.join("README.bin"), b"not a page").unwrap();
    // A cap smaller than the old files: they are neither counted nor evicted.
    let cap = EvictionConfig { max_size_bytes: 60, ..EvictionConfig::default() };
    let first = backend(&dir, "m-v2", cap);
    let want = Leftovers { removed_tmp: 0, other_format_files: 2, other_format_bytes: 120 };
    assert_eq!(first.leftovers(), want);
    assert!(first.set(&h(2), None, &[2u8; 50]));
    assert_eq!(first.tracked_bytes(), 50);
    assert_eq!(dir_bytes(&dir), 120 + 50 + 10);
    // Another rank finds the same and leaves the report to the first.
    let second = backend(&dir, "m-v2", cap);
    assert_eq!(second.leftovers(), want);
    assert!(first._reporter.is_some() && second._reporter.is_none());
    // Its own format alone: nothing to report.
    let clean = scratch_dir("own-format");
    assert!(backend(&clean, "m-v2", cap).set(&h(1), None, &[1u8; 10]));
    let again = backend(&clean, "m-v2", cap);
    assert_eq!(again.leftovers(), Leftovers::default());
    assert!(again._reporter.is_none());
}
