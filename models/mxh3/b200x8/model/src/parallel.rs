//! Host-side parallel map for the stages whose individual items are INDEPENDENT.
//!
//! # Why this exists
//!
//! The composed pipeline is single-threaded by construction: the crate carries no
//! rayon dependency and spawns no thread of its own, so on a 256-core B200 host the
//! host stages -- the checkpoint load above all -- pin exactly one core. The rule
//! this slice follows ("GPU idle + one core pegged is a defect")
//! says that is a defect to locate and fix, not a configuration to tune.
//!
//! # The bit-identity contract
//!
//! Every caller of [`map_indexed`] must partition work that is INDEPENDENT: item
//! `i`'s value may not depend on item `j`'s. Under that contract the function
//! returns exactly the values a serial `(0..len).map(f).collect()` would, in the
//! same order, because each item is still computed by the SAME `f` from the SAME
//! inputs. Nothing here reorders a summation: a matmul's reduction over its
//! `in_features`, a dequantisation's per-element arithmetic and a norm's row
//! reduction all stay inside `f`. That is why the parallel path cannot move a
//! byte -- and why this slice does NOT parallelise reductions that cross items,
//! the text tower's layer chain, or anything else whose accumulation order would
//! change.
//!
//! # The knob
//!
//! `MXH3_HOST_THREADS`:
//!
//! * unset -- `min(available_parallelism, 32)`. The cap is deliberate: one process
//!   per rank, so eight ranks on a 256-core box must not each spawn 256 threads.
//!   32 keeps an eight-rank job inside the machine's core count while still giving
//!   one rank enough width to hide memory latency.
//! * `0` or `1` -- serial, i.e. the pre-parallelism code path, byte for byte.
//! * `N` -- at most `N` worker threads (clamped to the machine's own width).

/// The environment variable that controls [`host_threads`].
pub const THREADS_ENV: &str = "MXH3_HOST_THREADS";

/// In-band fan-out accounting, so a timing line can state for itself whether the
/// parallel path ENGAGED rather than a reader having to infer it from the wall
/// time. The `STAGE_*` pair covers the current stage (drained by
/// `pipeline::stage_timing`); the `TOTAL_*` pair is never reset and backs the
/// `FANOUT` line every driver prints on exit via [`FanoutReport`].
static STAGE_MAPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static STAGE_MAX_WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static TOTAL_MAPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static TOTAL_MAX_WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn record_workers(workers: usize) {
    STAGE_MAPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGE_MAX_WORKERS.fetch_max(workers, std::sync::atomic::Ordering::Relaxed);
    TOTAL_MAPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    TOTAL_MAX_WORKERS.fetch_max(workers, std::sync::atomic::Ordering::Relaxed);
}

/// Drain the current stage's counters: `(parallel calls, widest fan-out)` since
/// the last drain. Both are zero when the serial path ran.
pub fn take_fanout() -> (usize, usize) {
    (
        STAGE_MAPS.swap(0, std::sync::atomic::Ordering::Relaxed),
        STAGE_MAX_WORKERS.swap(0, std::sync::atomic::Ordering::Relaxed),
    )
}

/// The process's fan-out totals: `(parallel calls, widest fan-out, threads used)`.
/// Zero parallel calls means the serial branch ran at every site.
pub fn fanout_totals() -> (usize, usize, usize) {
    (
        TOTAL_MAPS.load(std::sync::atomic::Ordering::Relaxed),
        TOTAL_MAX_WORKERS.load(std::sync::atomic::Ordering::Relaxed),
        host_threads(),
    )
}

/// Prints one `FANOUT parallel_maps=<n> widest=<k> host_threads=<t>` line when it
/// is dropped, so every driver records what its fan-out actually was on every exit
/// path -- including a refused or failed run. Hold one for the whole of `main`.
///
/// This is the evidence that rule asks for: `parallel_maps=0` is
/// the honest statement that the run never left one core, and it cannot come from
/// a wall clock.
pub struct FanoutReport;

impl Drop for FanoutReport {
    fn drop(&mut self) {
        let (maps, widest, threads) = fanout_totals();
        println!("FANOUT parallel_maps={maps} widest={widest} host_threads={threads}");
    }
}

/// The default per-process thread cap (see the module docs for why 32).
pub const DEFAULT_MAX_THREADS: usize = 32;

/// The number of worker threads a host stage may use.
///
/// Read once per call, so a driver can flip it between stages. The value is
/// clamped to `1..=available_parallelism`, and an unparsable value falls back to
/// [`DEFAULT_MAX_THREADS`] rather than to an unbounded width.
pub fn host_threads() -> usize {
    let available = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1);
    let requested = match std::env::var(THREADS_ENV) {
        Ok(text) => text.trim().parse::<usize>().unwrap_or(DEFAULT_MAX_THREADS),
        Err(_) => DEFAULT_MAX_THREADS,
    };
    requested.clamp(1, available.max(1))
}

/// `(0..len).map(f).collect()`, computed on up to [`host_threads`] threads.
///
/// The result is index-ordered and each item is produced by `f` exactly once, so
/// the bytes equal the serial form's whenever `f` is a pure function of its index
/// (plus whatever it captures by shared reference).
///
/// A worker panic is re-raised on the calling thread: the failure is not swallowed
/// and the run does not continue on a partial result.
pub fn map_indexed<T, F>(len: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if len == 0 {
        return Vec::new();
    }
    let threads = host_threads().min(len);
    if threads <= 1 {
        return (0..len).map(f).collect();
    }
    record_workers(threads);
    // Contiguous chunks, so a chunk's items are adjacent in the output and the
    // concatenation below restores index order without any sorting.
    let chunk = len.div_ceil(threads);
    let mut parts: Vec<Vec<T>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|worker| {
                let f = &f;
                scope.spawn(move || {
                    let start = worker * chunk;
                    let end = ((worker + 1) * chunk).min(len);
                    (start..end).map(f).collect::<Vec<T>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| match handle.join() {
                Ok(part) => part,
                Err(payload) => std::panic::resume_unwind(payload),
            })
            .collect()
    });
    // `parts` is index-ordered, so this is the serial sequence, not a reordering.
    let mut out = Vec::with_capacity(len);
    for part in parts.drain(..) {
        out.extend(part);
    }
    out
}

/// Split `0..len` into up to [`host_threads`] contiguous ranges and call
/// `f(start, end)` once per range, concatenating the returned blocks in range
/// order.
///
/// This is the form for work whose items are cheap but numerous (a matmul's
/// output elements, a matrix's rows): the caller keeps its own accumulation loop
/// inside `f`, so the reduction order for any given output is unchanged and the
/// concatenation restores the serial index order. A worker panic is re-raised on
/// the calling thread.
pub fn map_ranges<T, F>(len: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize, usize) -> Vec<T> + Sync,
{
    if len == 0 {
        return f(0, 0);
    }
    let threads = host_threads().min(len);
    if threads <= 1 {
        return f(0, len);
    }
    record_workers(threads);
    let chunk = len.div_ceil(threads);
    let parts: Vec<Vec<T>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|worker| {
                let f = &f;
                scope.spawn(move || {
                    let start = worker * chunk;
                    let end = ((worker + 1) * chunk).min(len);
                    if start >= end {
                        Vec::new()
                    } else {
                        f(start, end)
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| match handle.join() {
                Ok(part) => part,
                Err(payload) => std::panic::resume_unwind(payload),
            })
            .collect()
    });
    // `parts` is range-ordered, so this is the serial sequence, not a reordering.
    let mut out = Vec::with_capacity(len);
    for part in parts {
        out.extend(part);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_map_matches_the_serial_form_in_order() {
        let serial: Vec<u64> = (0..257u64).map(|index| index * index + 3).collect();
        let parallel = map_ranges(257, |start, end| {
            (start..end)
                .map(|index| index as u64 * index as u64 + 3)
                .collect()
        });
        assert_eq!(serial, parallel);
    }

    #[test]
    fn range_map_covers_every_index_exactly_once() {
        for len in 1..70usize {
            let mut seen = vec![0usize; len];
            let values = map_ranges(len, |start, end| (start..end).collect::<Vec<usize>>());
            assert_eq!(values.len(), len, "len={len}");
            for value in values {
                seen[value] += 1;
            }
            assert!(seen.iter().all(|count| *count == 1), "len={len}: {seen:?}");
        }
    }

    #[test]
    fn indexed_map_matches_the_serial_form_in_order() {
        let serial: Vec<usize> = (0..1000).map(|index| index * 7 + 1).collect();
        let parallel = map_indexed(1000, |index| index * 7 + 1);
        assert_eq!(serial, parallel);
    }

    #[test]
    fn indexed_map_handles_lengths_below_the_thread_count() {
        for len in 0..40usize {
            let serial: Vec<usize> = (0..len).map(|index| index * index).collect();
            assert_eq!(serial, map_indexed(len, |index| index * index), "len={len}");
        }
    }

    #[test]
    fn the_knob_is_always_at_least_one_and_never_wider_than_the_machine() {
        let available = std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1);
        let threads = host_threads();
        assert!(threads >= 1, "host_threads must never be zero");
        assert!(
            threads <= available,
            "host_threads must not exceed the machine"
        );
    }
}
