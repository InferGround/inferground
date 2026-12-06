//! Thread-local, undrained segment marks for opt-in worker phase timing (R2 C1).
//!
//! Active only between `start` and `finish`, which the phase timing of one timed
//! slot step calls; elsewhere `mark` is a thread-local check. All marks share one
//! clock, so the labels partition the time between consecutive marks.
//!
//! R2 E: with `IG_PRO_PREFILL_GPU_MARKS=1` every mark also records a timing event
//! on the per-thread stream, and `finish` charges the GPU time between
//! consecutive events to the later label (work on other streams is charged
//! where the per-thread stream joins it).
use ig_kernels::XTimeEvent;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::Instant;

struct Marks {
    clock: Instant,
    totals: BTreeMap<&'static str, [f64; 3]>,
    /// GPU mode: recorded events in order; `None` labels restart the clock.
    events: Option<Vec<(Option<&'static str>, XTimeEvent)>>,
}

thread_local! {
    static MARKS: RefCell<Option<Marks>> = const { RefCell::new(None) };
    static POOL: RefCell<Vec<XTimeEvent>> = const { RefCell::new(Vec::new()) };
}

fn gpu_requested() -> bool {
    std::env::var("IG_PRO_PREFILL_GPU_MARKS").as_deref() == Ok("1")
}

fn record(events: &mut Vec<(Option<&'static str>, XTimeEvent)>, label: Option<&'static str>) {
    let event = POOL.with(|pool| pool.borrow_mut().pop()).map(Ok).unwrap_or_else(XTimeEvent::new);
    match event.and_then(|event| event.record().map(|()| event)) {
        Ok(event) => events.push((label, event)),
        Err(error) => eprintln!("prefill GPU mark could not record: {error}"),
    }
}

pub(crate) fn start() {
    let mut events = gpu_requested().then(Vec::new);
    if let Some(events) = events.as_mut() {
        record(events, None);
    }
    MARKS.with(|marks| *marks.borrow_mut() = Some(Marks { clock: Instant::now(), totals: BTreeMap::new(), events }));
}

/// Restart the clock without charging the elapsed time to any label.
pub(crate) fn restart() {
    MARKS.with(|marks| {
        if let Some(marks) = marks.borrow_mut().as_mut() {
            marks.clock = Instant::now();
            if let Some(events) = marks.events.as_mut() {
                record(events, None);
            }
        }
    });
}

/// Charge the time since the previous mark to `label` (wall microseconds, count).
pub(crate) fn mark(label: &'static str) {
    MARKS.with(|marks| {
        if let Some(marks) = marks.borrow_mut().as_mut() {
            let now = Instant::now();
            let entry = marks.totals.entry(label).or_insert([0.0; 3]);
            entry[0] += (now - marks.clock).as_secs_f64() * 1e6;
            entry[1] += 1.0;
            marks.clock = now;
            if let Some(events) = marks.events.as_mut() {
                record(events, Some(label));
            }
        }
    });
}

/// Per label: [wall µs, count, GPU µs (0 without GPU marks)].
pub(crate) fn finish() -> BTreeMap<&'static str, [f64; 3]> {
    let Some(mut marks) = MARKS.with(|marks| marks.borrow_mut().take()) else {
        return BTreeMap::new();
    };
    if let Some(events) = marks.events.take() {
        if let Some((_, last)) = events.last() {
            if let Err(error) = last.synchronize() {
                eprintln!("prefill GPU marks could not drain: {error}");
            }
        }
        for pair in events.windows(2) {
            if let (Some(label), Ok(us)) = (pair[1].0, pair[1].1.elapsed(&pair[0].1)) {
                marks.totals.entry(label).or_insert([0.0; 3])[2] += us;
            }
        }
        POOL.with(|pool| pool.borrow_mut().extend(events.into_iter().map(|(_, event)| event)));
    }
    marks.totals
}
