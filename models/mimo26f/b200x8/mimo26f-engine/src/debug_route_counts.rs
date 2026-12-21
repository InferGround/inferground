//! Debug-only measurement (`IG_MIMO26F_DEBUG_ROUTE_COUNTS=<absolute directory>`): per extend-pass MoE
//! layer, the number of routed rows of each of the 256 experts on this rank's rows, and per
//! extend step the attention work of this rank's rows. Off by default; when on, every extend MoE
//! layer waits for its routing on the host, so a run with it on is not a timing run.
//!
//! Files (little endian, appended, one pair per rank):
//! - `routes-rank<R>.bin`: records of `u32 epoch, u16 layer, u16 reserved, u32 rows,
//!   u32 invalid, u32 counts[256]` (1,040 bytes each); `invalid` counts ids outside 0..256.
//! - `steps-rank<R>.bin`: records of `u32 epoch, u32 rows, u64 causal_sum, u64 clamped_sum,
//!   u64 causal_max` (32 bytes each), over this rank's rows of the step; `clamped_sum` caps each
//!   row's causal length at the sparse top-k (2,048).
use crate::forward_device::sync_kernel_writes;
use crate::{Error, Result};
use mimo26f_kernels::host::{DeviceBuf, Stream};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

const EXPERTS: usize = 256;
const TOP_K: usize = 8;
const SPARSE_TOPK: u64 = 2048;
pub(crate) const ROUTE_RECORD_BYTES: usize = 16 + 4 * EXPERTS;
pub(crate) const STEP_RECORD_BYTES: usize = 32;

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("debug-route-counts: {value}"))
}

/// The output directory, when the switch is on. An unusable value is refused at first use.
fn directory() -> Option<&'static PathBuf> {
    static VALUE: OnceLock<Option<PathBuf>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            let text = std::env::var_os("IG_MIMO26F_DEBUG_ROUTE_COUNTS")?;
            let path = PathBuf::from(text);
            path.is_absolute().then_some(path)
        })
        .as_ref()
}

pub(crate) fn enabled() -> bool {
    directory().is_some()
}

/// The epoch of the extend step the next records belong to (set by the step driver).
static EPOCH: AtomicU32 = AtomicU32::new(0);

struct Files {
    routes: File,
    steps: File,
}

fn files(rank: usize) -> Result<&'static Mutex<Files>> {
    static FILES: OnceLock<std::result::Result<Mutex<Files>, String>> = OnceLock::new();
    FILES
        .get_or_init(|| {
            let dir = directory().ok_or("switch is off")?;
            let open = |name: String| {
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(dir.join(name))
                    .map_err(|e| e.to_string())
            };
            Ok(Mutex::new(Files {
                routes: open(format!("routes-rank{rank}.bin"))?,
                steps: open(format!("steps-rank{rank}.bin"))?,
            }))
        })
        .as_ref()
        .map_err(error)
}

/// One route record from host-side routing ids (`rows x 8` expert ids).
pub(crate) fn route_record(epoch: u32, layer: u16, ids: &[i32]) -> Vec<u8> {
    let mut counts = [0u32; EXPERTS];
    let mut invalid = 0u32;
    for &id in ids {
        match usize::try_from(id) {
            Ok(e) if e < EXPERTS => counts[e] += 1,
            _ => invalid += 1,
        }
    }
    let mut out = Vec::with_capacity(ROUTE_RECORD_BYTES);
    out.extend_from_slice(&epoch.to_le_bytes());
    out.extend_from_slice(&layer.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&((ids.len() / TOP_K) as u32).to_le_bytes());
    out.extend_from_slice(&invalid.to_le_bytes());
    for c in counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out
}

/// One step record from the causal lengths of this rank's rows.
pub(crate) fn step_record(epoch: u32, causal_lens: impl Iterator<Item = u32>) -> Vec<u8> {
    let (mut rows, mut sum, mut clamped, mut max) = (0u32, 0u64, 0u64, 0u64);
    for len in causal_lens {
        let len = u64::from(len);
        rows += 1;
        sum += len;
        clamped += len.min(SPARSE_TOPK);
        max = max.max(len);
    }
    let mut out = Vec::with_capacity(STEP_RECORD_BYTES);
    out.extend_from_slice(&epoch.to_le_bytes());
    out.extend_from_slice(&rows.to_le_bytes());
    out.extend_from_slice(&sum.to_le_bytes());
    out.extend_from_slice(&clamped.to_le_bytes());
    out.extend_from_slice(&max.to_le_bytes());
    out
}

/// Step driver: record an extend step's rows and remember its epoch for the layer records.
pub(crate) fn record_step(rank: usize, epoch: u64, causal_lens: impl Iterator<Item = u32>) -> Result<()> {
    let epoch = epoch as u32;
    EPOCH.store(epoch, Ordering::Relaxed);
    let record = step_record(epoch, causal_lens);
    let mut files = files(rank)?.lock().map_err(error)?;
    files.steps.write_all(&record).map_err(error)
}

/// MoE owner: wait for the layer's routing ids on `stream`, count them and append the record.
pub(crate) fn record_layer(rank: usize, stream: &Stream, layer: u16, ids: &DeviceBuf) -> Result<()> {
    sync_kernel_writes(stream, "routing ids for the route-count measurement")?;
    let mut bytes = vec![0u8; ids.bytes()];
    ids.read(0, &mut bytes).map_err(error)?;
    let ids: Vec<i32> = bytes.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let record = route_record(EPOCH.load(Ordering::Relaxed), layer, &ids);
    let mut files = files(rank)?.lock().map_err(error)?;
    files.routes.write_all(&record).map_err(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_record_counts_and_flags_invalid_ids() {
        let ids = [0, 1, 1, 255, 256, -1, 3, 3, 7, 7, 7, 7, 0, 0, 0, 0];
        let r = route_record(9, 40, &ids);
        assert_eq!(r.len(), ROUTE_RECORD_BYTES);
        let word = |at: usize| u32::from_le_bytes(r[at..at + 4].try_into().unwrap());
        assert_eq!(word(0), 9);
        assert_eq!(u16::from_le_bytes([r[4], r[5]]), 40);
        assert_eq!(word(8), 2, "rows");
        assert_eq!(word(12), 2, "invalid");
        let count = |e: usize| word(16 + 4 * e);
        assert_eq!((count(0), count(1), count(3), count(7), count(255)), (5, 2, 2, 4, 1));
        assert_eq!((0..EXPERTS).map(count).sum::<u32>(), 14);
    }

    #[test]
    fn step_record_clamps_at_the_sparse_topk() {
        let r = step_record(3, [1u32, 2048, 5000].into_iter());
        assert_eq!(r.len(), STEP_RECORD_BYTES);
        let q = |at: usize| u64::from_le_bytes(r[at..at + 8].try_into().unwrap());
        assert_eq!(u32::from_le_bytes(r[4..8].try_into().unwrap()), 3);
        assert_eq!((q(8), q(16), q(24)), (7049, 4097, 5000));
    }
}
