//! The job store on disk: one JSON file per job next to its outputs, reloaded at start, expired
//! after a TTL and capped in bytes. CUDA-free so it tests on any host; rank 0 of the server calls it.
//!
//! SGLang 0.5.23 keeps jobs in process memory only (lost on restart), never sets `expires_at`, never
//! removes outputs and has no queue limit. This store is the documented difference:
//! - a finished job (completed or failed) is kept `ttl_s` seconds after it finished, then its record
//!   and files are removed; `expires_at` says when;
//! - finished jobs whose files exceed `max_bytes` in total are removed oldest first;
//! - at start, finished jobs are reloaded; a job that had not finished is recorded as failed with
//!   [`RESTART_ERROR`] (its partial outputs are removed);
//! - when the server starts to stop, rank 0 writes [`shutdown_begun`]'s marker and records every unfinished job
//!   the same way; a job that failed after the marker (a worker error while the ranks were going down) is
//!   rewritten to [`RESTART_ERROR`] at the next start, so the stop's internal errors never reach a client;
//! - a POST beyond `queue_limit` queued jobs gets HTTP 429 with [`queue_full_detail`].
//! English-only code.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The error of a job that was queued or running when the server stopped.
pub const RESTART_ERROR: &str = "server restarted before the job finished";
/// Record files are `<id>` + this suffix.
const RECORD_SUFFIX: &str = ".job.json";
/// Written in the store dir when the server starts to stop: the Unix second it did, read and removed by [`load`].
const SHUTDOWN_MARKER: &str = ".shutdown";

/// The store's limits (`[jobs]` of the service configuration).
#[derive(Clone, Debug, PartialEq)]
pub struct Limits {
    pub dir: PathBuf,
    pub ttl_s: u64,
    pub max_bytes: u64,
    pub queue_limit: usize,
}

/// What is saved per job: the API record (SGLang's VideoResponse fields), plus what a reload needs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Saved {
    pub record: serde_json::Value,
    pub seq: u64,
    pub outputs: Vec<String>,
    /// When the job completed or failed (Unix seconds); None while queued or running.
    pub finished_at: Option<u64>,
}

impl Saved {
    pub fn status(&self) -> &str {
        self.record.get("status").and_then(|s| s.as_str()).unwrap_or("")
    }
    pub fn id(&self) -> &str {
        self.record.get("id").and_then(|s| s.as_str()).unwrap_or("")
    }
    pub fn finished(&self) -> bool {
        matches!(self.status(), "completed" | "failed")
    }
}

/// `expires_at` of a job that finished at `finished_at` (None: not finished, or no TTL).
pub fn expires_at(finished_at: Option<u64>, ttl_s: u64) -> Option<u64> {
    finished_at.filter(|_| ttl_s > 0).map(|f| f.saturating_add(ttl_s))
}

/// The 429 body's detail text.
pub fn queue_full_detail(limit: usize) -> String {
    format!("Too many queued video jobs: the queue holds {limit} (jobs.queue_limit); retry later")
}

pub fn queue_full(queued: usize, limit: usize) -> bool {
    limit > 0 && queued >= limit
}

fn record_path(dir: &Path, id: &str) -> PathBuf {
    dir.join(format!("{id}{RECORD_SUFFIX}"))
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Writes the job's record atomically (temporary file + rename).
pub fn save(dir: &Path, s: &Saved) -> std::io::Result<()> {
    let id = s.id();
    if !valid_id(id) {
        return Err(std::io::Error::other(format!("bad job id {id:?}")));
    }
    let tmp = dir.join(format!(".{id}{RECORD_SUFFIX}.tmp"));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&serde_json::to_vec(s).map_err(std::io::Error::other)?)?;
        f.sync_data()?;
    }
    std::fs::rename(&tmp, record_path(dir, id))
}

/// Removes a job's record and its output files; returns the bytes freed.
pub fn remove(dir: &Path, id: &str, outputs: &[String]) -> u64 {
    let mut freed = 0;
    for o in outputs {
        let p = Path::new(o);
        // only files of this store
        if p.parent() == Some(dir) {
            freed += p.metadata().map(|m| m.len()).unwrap_or(0);
            let _ = std::fs::remove_file(p);
        }
    }
    if valid_id(id) {
        let _ = std::fs::remove_file(record_path(dir, id));
    }
    freed
}

/// Marks the store as stopping at `now` (the first call wins; [`load`] removes the marker).
pub fn shutdown_begun(dir: &Path, now: u64) {
    let p = dir.join(SHUTDOWN_MARKER);
    if !p.exists() {
        let _ = std::fs::write(&p, now.to_string());
    }
}

/// The record of a job the stop cut short: failed with [`RESTART_ERROR`], no outputs.
pub fn cut_record(record: &mut serde_json::Value) {
    record["status"] = "failed".into();
    record["error"] = serde_json::json!({ "message": RESTART_ERROR });
    for k in ["url", "urls", "file_path", "file_paths", "num_outputs"] {
        record[k] = serde_json::Value::Null;
    }
}

/// Total size of a job's output files.
pub fn bytes_of(outputs: &[String]) -> u64 {
    outputs.iter().map(|o| Path::new(o).metadata().map(|m| m.len()).unwrap_or(0)).sum()
}

/// Reloads the store at start. Finished jobs come back as they were (a completed job whose files are
/// gone is dropped); unfinished ones, and failed ones that finished after the shutdown marker, become failed
/// with [`RESTART_ERROR`] and lose their partial files. Unreadable record files are left alone and reported in
/// the second list.
pub fn load(dir: &Path, now: u64) -> (Vec<Saved>, Vec<String>) {
    let mut out = Vec::new();
    let mut bad = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return (out, bad);
    };
    let mut names: Vec<PathBuf> = rd.flatten().map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(RECORD_SUFFIX) && !n.starts_with('.')))
        .collect();
    names.sort();
    let stopped_at = std::fs::read_to_string(dir.join(SHUTDOWN_MARKER)).ok().and_then(|t| t.trim().parse::<u64>().ok());
    for p in names {
        let parsed = std::fs::read(&p).ok().and_then(|b| serde_json::from_slice::<Saved>(&b).ok());
        let Some(mut s) = parsed else {
            bad.push(p.display().to_string());
            continue;
        };
        let failed_in_stop = s.status() == "failed"
            && stopped_at.is_some_and(|t| s.finished_at.is_some_and(|f| f >= t));
        if !s.finished() || failed_in_stop {
            remove(dir, "", &s.outputs);
            cut_record(&mut s.record);
            if !failed_in_stop {
                s.finished_at = Some(now);
            }
            let _ = save(dir, &s);
        } else if s.status() == "completed" && s.outputs.iter().any(|o| !Path::new(o).exists()) {
            remove(dir, s.id(), &s.outputs);
            continue;
        }
        out.push(s);
    }
    if stopped_at.is_some() {
        let _ = std::fs::remove_file(dir.join(SHUTDOWN_MARKER));
    }
    out.sort_by_key(|s| s.seq);
    (out, bad)
}

/// A finished job as the sweep sees it.
#[derive(Clone, Debug)]
pub struct Finished {
    pub id: String,
    pub finished_at: u64,
    pub bytes: u64,
}

/// Why the sweep removes a job (the label of the metric).
pub const SWEEP_TTL: &str = "ttl";
pub const SWEEP_CAPACITY: &str = "capacity";

/// Which finished jobs to remove now, each with its reason: every expired one (`SWEEP_TTL`), then the oldest
/// until the rest fit `max_bytes` (`SWEEP_CAPACITY`).
pub fn sweep_plan(now: u64, ttl_s: u64, max_bytes: u64, jobs: &[Finished]) -> Vec<(String, &'static str)> {
    let mut sorted: Vec<&Finished> = jobs.iter().collect();
    sorted.sort_by(|a, b| a.finished_at.cmp(&b.finished_at).then_with(|| a.id.cmp(&b.id)));
    let mut gone = Vec::new();
    let mut kept: Vec<&Finished> = Vec::new();
    for j in sorted {
        if ttl_s > 0 && now >= j.finished_at.saturating_add(ttl_s) {
            gone.push((j.id.clone(), SWEEP_TTL));
        } else {
            kept.push(j);
        }
    }
    if max_bytes > 0 {
        let mut total: u64 = kept.iter().map(|j| j.bytes).sum();
        for j in kept {
            if total <= max_bytes {
                break;
            }
            total -= j.bytes;
            gone.push((j.id.clone(), SWEEP_CAPACITY));
        }
    }
    gone
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mxh3-jobs-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn saved(dir: &Path, id: &str, status: &str, seq: u64, finished_at: Option<u64>, bytes: usize) -> Saved {
        let out = dir.join(format!("{id}.mp4"));
        std::fs::write(&out, vec![0u8; bytes]).unwrap();
        Saved {
            record: serde_json::json!({ "id": id, "object": "video", "status": status, "file_path": out }),
            seq, outputs: vec![out.to_string_lossy().into_owned()], finished_at,
        }
    }

    #[test]
    fn reload_keeps_finished_and_fails_unfinished() {
        let d = tmpdir("reload");
        let a = saved(&d, "a1", "completed", 1, Some(100), 10);
        let b = saved(&d, "b2", "in_progress", 2, None, 5);
        let c = saved(&d, "c3", "queued", 3, None, 0);
        for s in [&a, &b, &c] {
            save(&d, s).unwrap();
        }
        std::fs::write(d.join("broken.job.json"), b"{").unwrap();
        let (got, bad) = load(&d, 500);
        assert_eq!(bad.len(), 1);
        assert_eq!(got.iter().map(|s| s.id()).collect::<Vec<_>>(), ["a1", "b2", "c3"]);
        assert_eq!(got[0], a);
        assert_eq!(got[1].status(), "failed");
        assert_eq!(got[1].record["error"]["message"], RESTART_ERROR);
        assert_eq!(got[1].record["file_path"], serde_json::Value::Null);
        assert_eq!(got[1].finished_at, Some(500));
        assert!(!Path::new(&b.outputs[0]).exists(), "partial output removed");
        // the fix-up was written back: a second start sees the same
        let (again, _) = load(&d, 900);
        assert_eq!(again[1].finished_at, Some(500));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn failures_after_the_shutdown_marker_become_the_restart_error() {
        let d = tmpdir("stop");
        let before = saved(&d, "a1", "failed", 1, Some(100), 3);
        let mut during = saved(&d, "b2", "failed", 2, Some(200), 4);
        during.record["error"] = serde_json::json!({ "message": "Model generation failed. Error from scheduler: \
            Error executing request b2: a rank closed the control channel" });
        let done = saved(&d, "c3", "completed", 3, Some(201), 5);
        for s in [&before, &during, &done] {
            save(&d, s).unwrap();
        }
        shutdown_begun(&d, 200);
        shutdown_begun(&d, 260); // the first mark stays
        let (got, _) = load(&d, 900);
        assert_eq!(got[0], before, "a failure before the stop keeps its own text");
        assert_eq!(got[1].record["error"]["message"], RESTART_ERROR);
        assert_eq!(got[1].finished_at, Some(200));
        assert!(!Path::new(&during.outputs[0]).exists(), "partial output removed");
        assert_eq!(got[2], done);
        assert!(!d.join(SHUTDOWN_MARKER).exists(), "the marker is consumed");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn completed_job_without_files_is_dropped() {
        let d = tmpdir("nofile");
        let a = saved(&d, "a1", "completed", 1, Some(100), 10);
        save(&d, &a).unwrap();
        std::fs::remove_file(&a.outputs[0]).unwrap();
        assert!(load(&d, 200).0.is_empty());
        assert!(!record_path(&d, "a1").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn sweep_expires_then_caps_oldest_first() {
        let f = |id: &str, t: u64, b: u64| Finished { id: id.into(), finished_at: t, bytes: b };
        let jobs = [f("old", 10, 100), f("mid", 50, 100), f("new", 90, 100)];
        let ids = |v: Vec<(String, &'static str)>| v.into_iter().map(|(i, r)| format!("{i}:{r}")).collect::<Vec<_>>();
        assert_eq!(ids(sweep_plan(100, 60, 0, &jobs)), ["old:ttl"]);
        assert_eq!(ids(sweep_plan(100, 0, 150, &jobs)), ["old:capacity", "mid:capacity"]);
        assert_eq!(ids(sweep_plan(100, 60, 150, &jobs)), ["old:ttl", "mid:capacity"]);
        assert!(sweep_plan(100, 0, 0, &jobs).is_empty());
        assert_eq!(expires_at(Some(10), 60), Some(70));
        assert_eq!(expires_at(Some(10), 0), None);
        assert_eq!(expires_at(None, 60), None);
    }

    #[test]
    fn queue_limit_and_ids() {
        assert!(!queue_full(5, 0));
        assert!(!queue_full(2, 3));
        assert!(queue_full(3, 3));
        assert!(queue_full_detail(3).contains("3"));
        assert!(valid_id("0123abcd-ef"));
        assert!(!valid_id("../x"));
        assert!(!valid_id(""));
        let d = tmpdir("ids");
        let mut s = saved(&d, "ok", "queued", 1, None, 0);
        s.record["id"] = "../evil".into();
        assert!(save(&d, &s).is_err());
        assert_eq!(remove(&d, "x", &["/etc/passwd".into()]), 0, "files outside the store are never removed");
        let _ = std::fs::remove_dir_all(&d);
    }
}
