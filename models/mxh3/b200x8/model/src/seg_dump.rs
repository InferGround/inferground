//! R3 G8a job a: opt-in stage dumps of the ref2va service, to find the first stage where mxh3 and SGLang part
//! Off unless `IG_MXH3_SEGDUMP_DIR` is set; nothing else changes when it is off.
//!
//! `IG_MXH3_SEGDUMP_DIR`  an existing directory; each dumped request gets a new `req<N>/` under it
//! `IG_MXH3_SEGDUMP_REQS` comma-separated request ordinals N to dump (1 = the first job this server serves after
//!                        start; every rank counts the same jobs in the same order)
//!
//! Only rank 0 writes (every tensor dumped here is replicated on all ranks). Each tensor is `<name>.bin` (raw
//! little-endian, row-major) with `<name>.json` ({"dtype", "shape", "bytes", "job"}). The points and their SGLang
//! counterparts are listed in reports/mxh3/r3/g8a/A-DUMP-GATE.md.
//! English-only code.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

static ACTIVE: Mutex<Option<(PathBuf, String)>> = Mutex::new(None);

/// The configured dump root and request ordinals, if dumping is on.
pub fn plan() -> Result<Option<(PathBuf, Vec<usize>)>, String> {
    let Ok(dir) = std::env::var("IG_MXH3_SEGDUMP_DIR") else { return Ok(None) };
    let dir = PathBuf::from(dir);
    if !dir.is_dir() {
        return Err(format!("IG_MXH3_SEGDUMP_DIR {} is not a directory", dir.display()));
    }
    let reqs = std::env::var("IG_MXH3_SEGDUMP_REQS").map_err(|_| "IG_MXH3_SEGDUMP_REQS is required".to_string())?;
    let ords = reqs.split(',').map(|s| s.trim().parse::<usize>().map_err(|e| format!("IG_MXH3_SEGDUMP_REQS {s:?}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some((dir, ords)))
}

/// Marks request `ordinal` (job id `job`) as the one being dumped while the guard lives (rank 0, planned ordinals).
pub struct Guard(bool);

impl Guard {
    pub fn begin(rank: usize, ordinal: usize, job: &str) -> Result<Guard, String> {
        let Some((root, ords)) = plan()? else { return Ok(Guard(false)) };
        if rank != 0 || !ords.contains(&ordinal) {
            return Ok(Guard(false));
        }
        let dir = root.join(format!("req{ordinal}"));
        std::fs::create_dir(&dir).map_err(|e| format!("segdump: {}: {e}", dir.display()))?;
        std::fs::write(dir.join("job.txt"), format!("{job}\n")).map_err(|e| e.to_string())?;
        println!("SEGDUMP begin ordinal={ordinal} job={job} dir={}", dir.display());
        *ACTIVE.lock().unwrap() = Some((dir, job.to_string()));
        Ok(Guard(true))
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        if self.0 {
            *ACTIVE.lock().unwrap() = None;
        }
    }
}

/// Whether the current request is being dumped.
pub fn active() -> bool {
    ACTIVE.lock().unwrap().is_some()
}

/// Writes one tensor of the current request (no-op when nothing is being dumped).
pub fn write(name: &str, bytes: &[u8], dtype: &str, shape: &[usize]) -> Result<(), String> {
    let g = ACTIVE.lock().unwrap();
    let Some((dir, job)) = g.as_ref() else { return Ok(()) };
    let elem = match dtype {
        "bf16" => 2,
        "f32" | "i32" => 4,
        "i64" | "f64" => 8,
        "u8" => 1,
        _ => return Err(format!("segdump: unknown dtype {dtype}")),
    };
    if shape.iter().product::<usize>() * elem != bytes.len() {
        return Err(format!("segdump: {name}: shape {shape:?} x {elem} B != {} bytes", bytes.len()));
    }
    write_file(dir, &format!("{name}.bin"), bytes)?;
    let shape_s: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
    let meta = format!("{{\"dtype\": \"{dtype}\", \"shape\": [{}], \"bytes\": {}, \"job\": \"{job}\"}}\n",
                       shape_s.join(", "), bytes.len());
    write_file(dir, &format!("{name}.json"), meta.as_bytes())?;
    println!("SEGDUMP {name} {dtype} {shape:?}");
    Ok(())
}

fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    let p = dir.join(name);
    if p.exists() {
        return Err(format!("segdump: {} exists", p.display()));
    }
    std::fs::write(&p, bytes).map_err(|e| format!("segdump: {}: {e}", p.display()))
}

/// i64 values as little-endian bytes.
pub fn i64_bytes(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_without_env_and_shape_checked() {
        // the tests never set IG_MXH3_SEGDUMP_DIR: everything is a no-op
        if std::env::var("IG_MXH3_SEGDUMP_DIR").is_err() {
            assert!(plan().unwrap().is_none());
            let g = Guard::begin(0, 1, "j").unwrap();
            assert!(!active());
            write("x", &[0u8; 3], "bf16", &[2]).unwrap(); // inactive: not even checked
            drop(g);
        }
        assert_eq!(i64_bytes(&[1, -1]), [1, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255]);
    }
}
