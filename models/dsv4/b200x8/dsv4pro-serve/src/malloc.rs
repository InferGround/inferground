//! Free heap memory of the serving process goes back to the system.
//!
//! glibc gives each of the front end's HTTP threads (one per CPU) an allocation arena of its
//! own. Tokenizing a long prompt grows the arena of the thread it ran on, and the arena keeps
//! the memory once the prompt is done, so under long prompts the process's resident memory
//! climbs towards every thread's largest prompt while what it uses stays flat. A thread
//! returns the free pages every [`TRIM_EVERY`] and samples the heap every [`SAMPLE_EVERY`]
//! for `/metrics`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use inferground_backend::{MetricKind, MetricSample};

/// Time between trims. One holds each arena's lock while it returns that arena's pages, so an
/// allocation there waits for it.
const TRIM_EVERY: Duration = Duration::from_secs(600);
const SAMPLE_EVERY: Duration = Duration::from_secs(60);

#[derive(Default)]
struct Heap {
    in_use: AtomicU64,
    free: AtomicU64,
    trims: AtomicU64,
    trim_ns: AtomicU64,
    trim_max_ns: AtomicU64,
    returned: AtomicU64,
}

/// The process's heap; set once its thread runs.
static HEAP: OnceLock<Heap> = OnceLock::new();

/// Heap bytes in use and free. None without glibc 2.33's `mallinfo2`, which is looked up at run
/// time so that the binary does not need it.
fn usage() -> Option<(u64, u64)> {
    #[cfg(target_env = "gnu")]
    {
        static CALL: OnceLock<Option<unsafe extern "C" fn() -> libc::mallinfo2>> = OnceLock::new();
        let call = CALL.get_or_init(|| {
            // SAFETY: a symbol lookup by a NUL-terminated name.
            let symbol = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"mallinfo2".as_ptr()) };
            // SAFETY: glibc's mallinfo2 has this signature; a null pointer is None.
            unsafe { std::mem::transmute::<*mut libc::c_void, Option<unsafe extern "C" fn() -> libc::mallinfo2>>(symbol) }
        });
        // SAFETY: mallinfo2 only reads the allocator's state, under its locks.
        (*call).map(|call| unsafe { call() }).map(|heap| ((heap.uordblks + heap.hblkhd) as u64, heap.fordblks as u64))
    }
    #[cfg(not(target_env = "gnu"))]
    None
}

fn resident_bytes() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    // SAFETY: sysconf reads a constant.
    let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
    Some(statm.split(' ').nth(1)?.parse::<u64>().ok()? * page)
}

impl Heap {
    fn sample(&self) {
        if let Some((in_use, free)) = usage() {
            self.in_use.store(in_use, Relaxed);
            self.free.store(free, Relaxed);
        }
    }

    /// Return the free pages of every arena to the system.
    fn trim(&self) {
        let before = resident_bytes();
        let started = Instant::now();
        #[cfg(target_env = "gnu")]
        // SAFETY: malloc_trim only returns free memory to the system.
        unsafe {
            libc::malloc_trim(0);
        }
        let took = started.elapsed().as_nanos() as u64;
        if let (Some(before), Some(after)) = (before, resident_bytes()) {
            self.returned.fetch_add(before.saturating_sub(after), Relaxed);
        }
        self.trim_ns.fetch_add(took, Relaxed);
        self.trim_max_ns.fetch_max(took, Relaxed);
        self.trims.fetch_add(1, Relaxed);
    }

    fn samples(&self) -> Vec<MetricSample> {
        [
            ("dsv4pro_malloc_in_use_bytes", "Heap memory the serving process uses, sampled each minute", MetricKind::Gauge, &self.in_use),
            ("dsv4pro_malloc_free_bytes", "Heap memory the serving process has freed and its allocator holds, returned to the system or not, sampled each minute", MetricKind::Gauge, &self.free),
            ("dsv4pro_malloc_trims_total", "Times the serving process gave its free heap memory back to the system", MetricKind::Counter, &self.trims),
            ("dsv4pro_malloc_trim_ns_total", "Time those took (ns); an allocation waits only while its thread's own heap is worked on", MetricKind::Counter, &self.trim_ns),
            ("dsv4pro_malloc_trim_max_ns", "The longest of them (ns)", MetricKind::Gauge, &self.trim_max_ns),
            ("dsv4pro_malloc_trim_returned_bytes_total", "Resident memory they gave back", MetricKind::Counter, &self.returned),
        ].into_iter().map(|(name, help, kind, value)| MetricSample {
            name, help, kind, labels: Vec::new(), value: value.load(Relaxed) as f64,
        }).collect()
    }
}

/// Start the process's trim thread; a second call does nothing.
pub fn start() {
    let mut first = false;
    let heap = HEAP.get_or_init(|| {
        first = true;
        Heap::default()
    });
    if !first {
        return;
    }
    heap.sample();
    let spawned = std::thread::Builder::new().name("malloc-trim".into()).spawn(move || {
        let mut trimmed = Instant::now();
        loop {
            std::thread::sleep(SAMPLE_EVERY);
            if trimmed.elapsed() >= TRIM_EVERY {
                heap.trim();
                trimmed = Instant::now();
            }
            heap.sample();
        }
    });
    if let Err(error) = spawned {
        eprintln!("dsv4pro: no malloc-trim thread ({error}); free heap memory stays with the process");
    }
}

/// The heap's `/metrics` rows; none before [`start`].
pub fn samples() -> Vec<MetricSample> {
    HEAP.get().map(Heap::samples).unwrap_or_default()
}

#[cfg(all(test, target_env = "gnu"))]
mod tests {
    use super::*;

    /// How many of the pages at `blocks` (one each) are in memory.
    fn resident(blocks: &[usize]) -> usize {
        blocks.iter().filter(|&&at| {
            let mut state = 0u8;
            // SAFETY: mincore reads the state of one page of this process into one byte; it
            // fails on an unmapped page, which counts as not in memory.
            unsafe { libc::mincore((at & !4095) as *mut libc::c_void, 1, &mut state) == 0 && state & 1 == 1 }
        }).count()
    }

    #[test]
    fn a_trim_returns_what_another_thread_freed_and_is_counted() {
        // Blocks below the mmap threshold, freed but for the last, which keeps the arena's top
        // from shrinking by itself.
        const BLOCKS: usize = 1024;
        let (send, held) = std::sync::mpsc::channel();
        let (done, wait) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            let mut blocks: Vec<Vec<u8>> = (0..BLOCKS).map(|_| vec![1u8; 65_536]).collect();
            let last = blocks.pop();
            // A page in the middle of each.
            let pages: Vec<usize> = blocks.iter().map(|block| block.as_ptr() as usize + 32_768).collect();
            drop(blocks);
            send.send(pages).unwrap();
            wait.recv().unwrap();
            drop(last);
        });
        let pages = held.recv().unwrap();
        let heap = Heap::default();
        heap.sample();
        if usage().is_some() {
            assert!(heap.in_use.load(Relaxed) > 0 && heap.free.load(Relaxed) >= (BLOCKS as u64 - 1) * 65_536);
        }
        let before = resident(&pages);
        heap.trim();
        assert_eq!((before, resident(&pages)), (BLOCKS - 1, 0));
        assert_eq!(heap.trims.load(Relaxed), 1);
        assert_eq!(heap.trim_max_ns.load(Relaxed), heap.trim_ns.load(Relaxed));
        assert_eq!(heap.samples().len(), 6);
        done.send(()).unwrap();
        worker.join().unwrap();
    }
}
