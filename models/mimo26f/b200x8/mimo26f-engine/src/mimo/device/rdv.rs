//! The host rendezvous of the 8 rank processes: files in one directory, written whole (temporary name,
//! then rename) and polled until every rank's file is there or the deadline passes.
//!
//! It carries what the competitor exchanges through `torch.distributed` before the first collective: the
//! NCCL unique id (rank 0's), the custom all-reduce workspace handles (every rank's), and barriers. A rank
//! that fails writes `abort.<rank>`; every waiting rank then fails at once instead of at the deadline.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::{Error, Result};

fn err(m: impl Into<String>) -> Error {
    Error::new(format!("rendezvous: {}", m.into()))
}

/// One rank's view of the rendezvous directory.
#[derive(Clone, Debug)]
pub struct Rendezvous {
    dir: PathBuf,
    pub rank: usize,
    pub world: usize,
    deadline: Duration,
}

impl Rendezvous {
    pub fn new(dir: &Path, rank: usize, world: usize, deadline: Duration) -> Result<Rendezvous> {
        if world == 0 || rank >= world {
            return Err(err(format!("rank {rank} of world {world}")));
        }
        std::fs::create_dir_all(dir).map_err(|e| err(format!("create {}: {e}", dir.display())))?;
        Ok(Rendezvous { dir: dir.to_path_buf(), rank, world, deadline })
    }

    /// The rendezvous directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path(&self, name: &str, rank: usize) -> PathBuf {
        self.dir.join(format!("{name}.{rank}"))
    }

    /// Writes this rank's `name` (whole, then visible).
    pub fn publish(&self, name: &str, data: &[u8]) -> Result<()> {
        if name.contains('/') || name.contains('.') {
            return Err(err(format!("bad name {name}")));
        }
        let tmp = self.dir.join(format!(".{name}.{}.tmp", self.rank));
        std::fs::write(&tmp, data).map_err(|e| err(format!("write {}: {e}", tmp.display())))?;
        std::fs::rename(&tmp, self.path(name, self.rank)).map_err(|e| err(format!("publish {name}: {e}")))
    }

    /// The ranks that gave up, with their reasons.
    pub fn aborted(&self) -> Vec<(usize, String)> {
        (0..self.world)
            .filter_map(|r| std::fs::read_to_string(self.path("abort", r)).ok().map(|why| (r, why)))
            .collect()
    }

    /// Tells the other ranks this one gave up.
    pub fn abort(&self, why: &str) {
        let _ = self.publish("abort", why.as_bytes());
    }

    /// Waits for `rank`'s `name`.
    pub fn read(&self, name: &str, rank: usize) -> Result<Vec<u8>> {
        let start = Instant::now();
        let path = self.path(name, rank);
        let mut pause = Duration::from_millis(1);
        loop {
            if let Ok(data) = std::fs::read(&path) {
                return Ok(data);
            }
            let gone = self.aborted();
            if !gone.is_empty() {
                return Err(err(format!("waiting for {name} of rank {rank}: rank(s) {gone:?} aborted")));
            }
            if start.elapsed() > self.deadline {
                return Err(err(format!("{name} of rank {rank} not there after {:?}", self.deadline)));
            }
            std::thread::sleep(pause);
            pause = (pause * 2).min(Duration::from_millis(50));
        }
    }

    /// Every rank's `name`, in rank order.
    pub fn gather(&self, name: &str) -> Result<Vec<Vec<u8>>> {
        (0..self.world).map(|r| self.read(name, r)).collect()
    }

    /// Removes this rank's `name` (after every rank has read it).
    pub fn remove(&self, name: &str) {
        let _ = std::fs::remove_file(self.path(name, self.rank));
    }

    /// Publishes an empty `name` and waits for every rank's.
    pub fn barrier(&self, name: &str) -> Result<()> {
        self.publish(name, b"")?;
        self.gather(name).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(tag: &str) -> PathBuf {
        let base = std::env::var_os("TMPDIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let d = base.join(format!("mimo26f-rdv-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn ranks_meet_and_an_abort_stops_the_wait() {
        let d = dir("meet");
        let handles: Vec<_> = (0..4)
            .map(|r| {
                let d = d.clone();
                std::thread::spawn(move || {
                    let z = Rendezvous::new(&d, r, 4, Duration::from_secs(20)).unwrap();
                    z.publish("id", &[r as u8; 3]).unwrap();
                    let all = z.gather("id").unwrap();
                    z.barrier("b0").unwrap();
                    all
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), (0..4u8).map(|r| vec![r; 3]).collect::<Vec<_>>());
        }
        let z0 = Rendezvous::new(&d, 0, 4, Duration::from_secs(20)).unwrap();
        let z3 = Rendezvous::new(&d, 3, 4, Duration::from_secs(20)).unwrap();
        z3.abort("killed");
        let t = Instant::now();
        assert!(z0.read("never", 1).unwrap_err().to_string().contains("aborted"));
        assert!(t.elapsed() < Duration::from_secs(5));
        let z = Rendezvous::new(&dir("late"), 0, 2, Duration::from_millis(30)).unwrap();
        assert!(z.read("x", 1).unwrap_err().to_string().contains("not there"));
        assert!(Rendezvous::new(&d, 4, 4, Duration::from_secs(1)).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
