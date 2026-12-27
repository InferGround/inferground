use super::*;
use std::path::PathBuf;
use std::sync::atomic::AtomicUsize;

static NEXT: AtomicUsize = AtomicUsize::new(0);

fn region() -> PathBuf {
    let path = PathBuf::from(format!(
        "/dev/shm/mimo26f-sync-test-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_file(&path);
    create(&path).unwrap();
    path
}

fn word(g: u64, rank: usize) -> StepWord {
    StepWord { epoch: g, flags: (g % 16) as u32, rows: rank as u32, reserved: [rank as u32; 4] }
}

fn run_rank(path: &Path, rank: usize, rounds: u64) -> Result<(), String> {
    let mut sync = StepSync::open(path, rank, Duration::from_secs(60)).map_err(|e| e.to_string())?;
    for g in 1..=rounds {
        let words = sync.exchange(word(g, rank)).map_err(|e| e.to_string())?;
        for (r, w) in words.iter().enumerate() {
            if *w != word(g, r) {
                return Err(format!("rank {rank} generation {g}: slot {r} holds {w:?}"));
            }
        }
    }
    Ok(())
}

#[test]
fn eight_threads_see_every_generation_of_every_rank() {
    let path = region();
    let handles: Vec<_> = (0..RANKS)
        .map(|rank| {
            let path = path.clone();
            std::thread::spawn(move || run_rank(&path, rank, 100_000))
        })
        .collect();
    for h in handles {
        h.join().unwrap().unwrap();
    }
    std::fs::remove_file(&path).unwrap();
}

/// Child entry for the process test; a no-op unless the parent set the environment.
#[test]
fn child_rank() {
    let (Ok(path), Ok(rank), Ok(rounds)) = (
        std::env::var("IG_MIMO26F_SYNC_CHILD_PATH"),
        std::env::var("IG_MIMO26F_SYNC_CHILD_RANK"),
        std::env::var("IG_MIMO26F_SYNC_CHILD_ROUNDS"),
    ) else {
        return;
    };
    run_rank(Path::new(&path), rank.parse().unwrap(), rounds.parse().unwrap()).unwrap();
}

#[test]
fn eight_processes_complete_a_million_steps() {
    if std::env::var("IG_MIMO26F_SYNC_CHILD_PATH").is_ok() {
        return;
    }
    let path = region();
    let rounds = 1_000_000u64;
    let exe = std::env::current_exe().unwrap();
    let children: Vec<_> = (1..RANKS)
        .map(|rank| {
            std::process::Command::new(&exe)
                .args(["--exact", "serve_sync::tests::child_rank", "--test-threads", "1"])
                .env("IG_MIMO26F_SYNC_CHILD_PATH", &path)
                .env("IG_MIMO26F_SYNC_CHILD_RANK", rank.to_string())
                .env("IG_MIMO26F_SYNC_CHILD_ROUNDS", rounds.to_string())
                .stdout(std::process::Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    let started = Instant::now();
    let own = run_rank(&path, 0, rounds);
    for mut child in children {
        assert!(child.wait().unwrap().success());
    }
    own.unwrap();
    let per_step = started.elapsed().as_secs_f64() / rounds as f64;
    eprintln!("eight processes: {:.2} us per step", per_step * 1e6);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_declared_failure_ends_every_wait() {
    let path = region();
    let handles: Vec<_> = (0..RANKS)
        .map(|rank| {
            let path = path.clone();
            std::thread::spawn(move || {
                let mut sync = StepSync::open(&path, rank, Duration::from_secs(60)).unwrap();
                for g in 1..=1_000u64 {
                    match sync.exchange(word(g, rank)) {
                        Ok(_) => {}
                        // Rank 3 finishes the last step and fails while this rank is between its two loads of
                        // that step's wait: the failure ends this wait too.
                        Err(SyncError::Fatal(3)) if g == 1_000 && rank != 3 => return Ok(Duration::ZERO),
                        Err(e) => return Err(format!("rank {rank} generation {g}: {e}")),
                    }
                }
                if rank == 3 {
                    sync.fail();
                    return Ok(Duration::ZERO);
                }
                let start = Instant::now();
                match sync.exchange(word(1_001, rank)) {
                    Err(SyncError::Fatal(3)) => Ok(start.elapsed()),
                    other => Err(format!("rank {rank}: {other:?}")),
                }
            })
        })
        .collect();
    for h in handles {
        assert!(h.join().unwrap().unwrap() < Duration::from_secs(1));
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_rank_that_skips_a_step_times_the_group_out() {
    // Known-error state for G-sync: one rank stops publishing; the others must fail.
    let path = region();
    let handles: Vec<_> = (0..RANKS)
        .map(|rank| {
            let path = path.clone();
            std::thread::spawn(move || {
                let mut sync = StepSync::open(&path, rank, Duration::from_millis(200)).unwrap();
                for g in 1..=1_000u64 {
                    sync.exchange(word(g, rank)).unwrap();
                }
                if rank == 5 {
                    return true;
                }
                sync.exchange(word(1_001, rank)) == Err(SyncError::Timeout { generation: 1_001 })
            })
        })
        .collect();
    for h in handles {
        assert!(h.join().unwrap());
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_foreign_or_short_region_is_refused() {
    let path = region();
    assert!(StepSync::open(&path, RANKS, Duration::from_secs(1)).is_err());
    std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(64).unwrap();
    assert!(StepSync::open(&path, 0, Duration::from_secs(1)).is_err());
    std::fs::remove_file(&path).unwrap();
    assert!(create(&path).is_ok() && create(&path).is_err());
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_rank_late_past_the_step_timeout_meets_the_others_at_startup() {
    // One rank finishes its startup work after the step timeout: the startup exchange
    // waits for it, and the steps after it keep the short step timeout.
    let path = region();
    let handles: Vec<_> = (0..RANKS)
        .map(|rank| {
            let path = path.clone();
            std::thread::spawn(move || {
                let mut sync = StepSync::open(&path, rank, Duration::from_millis(100)).unwrap();
                if rank == 2 {
                    std::thread::sleep(Duration::from_millis(500));
                }
                sync.exchange_within(word(1, rank), Duration::from_secs(30)).map_err(|e| format!("{e:?}"))?;
                for g in 2..=100u64 {
                    sync.exchange(word(g, rank)).map_err(|e| format!("{e:?}"))?;
                }
                if rank == 6 {
                    return Ok(());
                }
                match sync.exchange(word(101, rank)) {
                    Err(SyncError::Timeout { generation: 101 }) => Ok(()),
                    other => Err(format!("rank {rank}: {other:?}")),
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap().unwrap();
    }
    std::fs::remove_file(&path).unwrap();
}
