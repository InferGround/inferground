//! The prefill timing harness: warmup, measured repeats, and the arithmetic.
//!
//! Why this is a separate module: the model driver owns *what* a forward is, and
//! this module owns *how often and for how long* it ran. Keeping the timing loop
//! free of checkpoint and device code is what lets a unit test prove the harness
//! reports a positive rate and a finite spread instead of trusting a number that
//! came back from a device run.
//!
//! The measured region of one repeat is one forward pass. Wall time, tap-write
//! time and host/device copies are recorded separately and subtracted here rather
//! than merged: a repeat that wrote taps still reports the compute time without
//! them, and the report carries the raw wall time beside it.
//!
//! Every timing number is taken from `std::time::Instant` on the host around the
//! pass boundary. That is the right clock for "how long did this process take",
//! which is what a serving comparison asks; device-side kernel time is a
//! different measurement and is not claimed here.

use std::time::Instant;

use serde_json::{json, Value};

use crate::cudamem::{self, TransferStats};
use crate::layer0::CacheStats;

/// What one forward pass reported back to the harness.
#[derive(Debug, Clone, Copy, Default)]
pub struct Pass {
    /// Steps the walk completed, so a pass that silently did less work is visible.
    pub steps: usize,
    /// Time the pass spent writing tap files, a subset of its wall time.
    pub tap_write_ns: u128,
    /// Whether this pass replaced the layer loop with the captured graph's launch.
    pub graph_replay: bool,
    /// Whether this pass recorded the layer loop into a graph.
    pub graph_capture: bool,
}

/// One pass, fully measured.
#[derive(Debug, Clone, Copy, Default)]
pub struct PassSample {
    pub wall_ns: u128,
    pub tap_write_ns: u128,
    pub transfer: TransferStats,
    /// Peak device bytes in use, sampled while the pass ran. Zero when the build
    /// has no CUDA runtime and the sampler could not read the device.
    pub device_peak_bytes: u64,
    pub device_total_bytes: u64,
    pub steps: usize,
    /// Whether this pass replayed the captured graph.
    pub graph_replay: bool,
    /// Whether this pass captured the graph. The one-time capture cost is inside
    /// this pass's wall time, which is why it is never mixed into a replay's.
    pub graph_capture: bool,
}

impl PassSample {
    /// The graph step this pass took, in the words the report uses.
    pub fn graph_step(&self) -> &'static str {
        if self.graph_capture {
            "capture"
        } else if self.graph_replay {
            "replay"
        } else {
            "eager"
        }
    }

    /// The measured region: the pass minus the tap-file writes.
    pub fn forward_ns(&self) -> u128 {
        self.wall_ns.saturating_sub(self.tap_write_ns)
    }

    pub fn forward_ms(&self) -> f64 {
        self.forward_ns() as f64 / 1e6
    }

    pub fn wall_ms(&self) -> f64 {
        self.wall_ns as f64 / 1e6
    }

    pub fn tap_write_ms(&self) -> f64 {
        self.tap_write_ns as f64 / 1e6
    }

    pub fn h2d_ms(&self) -> f64 {
        self.transfer.h2d_ns as f64 / 1e6
    }

    pub fn h2d_gib(&self) -> f64 {
        self.transfer.h2d_bytes as f64 / (1u64 << 30) as f64
    }

    pub fn d2h_ms(&self) -> f64 {
        self.transfer.d2h_ns as f64 / 1e6
    }

    pub fn tokens_per_s(&self, n: usize) -> f64 {
        let seconds = self.forward_ns() as f64 / 1e9;
        if seconds > 0.0 {
            n as f64 / seconds
        } else {
            0.0
        }
    }

    pub fn time_per_layer_ms(&self, layers: usize) -> f64 {
        if layers == 0 {
            0.0
        } else {
            self.forward_ms() / layers as f64
        }
    }
}

/// Runs one pass under the clock and the memory sampler.
///
/// The transfer counters are reset first so `h2d_*` describes this pass and not
/// the process's whole life.
pub fn time_one<F>(pass: &mut F) -> Result<PassSample, String>
where
    F: FnMut() -> Result<Pass, String>,
{
    time_one_on(None, pass)
}

/// Runs one pass under the clock and the memory sampler, with the sampler's
/// thread on `device` when one is named.
///
/// `None` is the delivered single-process path: the sampler reads the process's
/// default device, exactly as `time_one` did before this function existed. An EP
/// rank names its own device because CUDA's current device is per-thread, and a
/// sampler left on ordinal 0 would report another rank's card.
pub fn time_one_on<F>(device: Option<i32>, pass: &mut F) -> Result<PassSample, String>
where
    F: FnMut() -> Result<Pass, String>,
{
    cudamem::reset_transfer_stats();
    let sampler = cudamem::MemSampler::start_on(device);
    let started = Instant::now();
    let result = pass();
    let wall_ns = started.elapsed().as_nanos();
    let sample = sampler.finish();
    let (device_peak_bytes, device_total_bytes) =
        sample.map_or((0, 0), |s| (s.peak_used_bytes, s.total_bytes));
    let done = result?;
    Ok(PassSample {
        wall_ns,
        tap_write_ns: done.tap_write_ns,
        transfer: cudamem::transfer_stats(),
        device_peak_bytes,
        device_total_bytes,
        steps: done.steps,
        graph_replay: done.graph_replay,
        graph_capture: done.graph_capture,
    })
}

/// The warmup passes and the measured repeats.
#[derive(Debug, Clone, Default)]
pub struct Timed {
    pub warmup: Vec<PassSample>,
    pub repeats: Vec<PassSample>,
}

/// Explicit warmup, then exactly `repeats` measured passes.
///
/// A zero repeat count is an error: a single timing is an anecdote, and the report
/// format has no way to state a spread over nothing.
pub fn measure<F>(warmup: usize, repeats: usize, pass: F) -> Result<Timed, String>
where
    F: FnMut() -> Result<Pass, String>,
{
    measure_on(warmup, repeats, None, pass)
}

/// `measure`, with the memory sampler's thread on `device` when one is named.
///
/// `None` is the delivered single-process path: `measure` delegates here with
/// `None`, so a bench without `--ep` runs the same calls it always did.
pub fn measure_on<F>(
    warmup: usize,
    repeats: usize,
    device: Option<i32>,
    mut pass: F,
) -> Result<Timed, String>
where
    F: FnMut() -> Result<Pass, String>,
{
    if repeats == 0 {
        return Err("bench needs at least one measured repeat (--repeats)".to_string());
    }
    let mut timed = Timed::default();
    for _ in 0..warmup {
        timed.warmup.push(time_one_on(device, &mut pass)?);
    }
    for _ in 0..repeats {
        timed.repeats.push(time_one_on(device, &mut pass)?);
    }
    Ok(timed)
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    }
}

fn spread(values: &[f64]) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for value in values {
        min = min.min(*value);
        max = max.max(*value);
    }
    (min, max, max - min)
}

fn finite(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

/// The `weight_load` section: index build and payload reads, kept apart.
///
/// The port's load phase is the first pass plus, when the device stages are
/// enabled, the prestages that run before it. The prestages read the expert and
/// non-expert payloads once and the first pass reads whatever they did not, so
/// all of it is outside the measured repeats and counted here. The measured
/// repeats report zero misses because the resident cache supplied every tensor.
pub fn weight_load(index_ns: u128, cache: CacheStats) -> Value {
    json!({
        "index_ms": index_ns as f64 / 1e6,
        "payload_read_ms": cache.read_ns as f64 / 1e6,
        "total_ms": (index_ns + cache.read_ns) as f64 / 1e6,
        "payload_bytes": cache.bytes,
        "payload_gib": cache.bytes as f64 / (1u64 << 30) as f64,
        "items": cache.items,
        "misses": cache.misses,
        "hits": cache.hits,
        "source": "load-time prestages (when enabled) plus the first pass, resident weight cache fill (excluded from every measured repeat)",
        "measured": "checkpoint index build + one read of every tensor the forward uses (the prestages' expert and non-expert reads plus the first pass's remaining reads)",
    })
}

fn repeat_row(n: usize, layers: usize, index: usize, sample: &PassSample) -> Value {
    json!({
        "repeat": index,
        "steps": sample.steps,
        "wall_ms": finite(sample.wall_ms()),
        "tap_write_ms": finite(sample.tap_write_ms()),
        "forward_ms": finite(sample.forward_ms()),
        "tokens_per_s": finite(sample.tokens_per_s(n)),
        "time_per_layer_ms": finite(sample.time_per_layer_ms(layers)),
        "h2d_ms": finite(sample.h2d_ms()),
        "h2d_gib": finite(sample.h2d_gib()),
        "d2h_ms": finite(sample.d2h_ms()),
        "device_peak_mib": sample.device_peak_bytes as f64 / (1u64 << 20) as f64,
        "device_total_mib": sample.device_total_bytes as f64 / (1u64 << 20) as f64,
    })
}

/// The measured section of the report: per-repeat rows and their summary.
///
/// `tokens_per_s` is computed from `forward_ms` (wall minus tap writes), and the
/// median is the headline number; min, max and their difference are beside it so a
/// reader can see whether a comparison is meaningful.
pub fn measured(n: usize, layers: usize, warmup: &[PassSample], repeats: &[PassSample]) -> Value {
    let rows: Vec<Value> = repeats
        .iter()
        .enumerate()
        .map(|(index, sample)| repeat_row(n, layers, index, sample))
        .collect();
    let forward_ms: Vec<f64> = repeats.iter().map(PassSample::forward_ms).collect();
    let tokens_s: Vec<f64> = repeats.iter().map(|sample| finite(sample.tokens_per_s(n))).collect();
    let (fmin, fmax, fspread) = spread(&forward_ms);
    let (tmin, tmax, tspread) = spread(&tokens_s);
    let fmedian = median(&forward_ms);
    let tmedian = median(&tokens_s);
    let layer_median = if layers == 0 { 0.0 } else { fmedian / layers as f64 };
    let tap_total: f64 = repeats.iter().map(|sample| sample.tap_write_ms()).sum();
    let peak = repeats.iter().map(|sample| sample.device_peak_bytes).max().unwrap_or(0);
    let total = repeats.iter().map(|sample| sample.device_total_bytes).max().unwrap_or(0);
    json!({
        "repeats": rows,
        "warmup_ms": warmup.iter().map(|sample| finite(sample.forward_ms())).collect::<Vec<f64>>(),
        "summary": {
            "forward_ms_median": finite(fmedian),
            "forward_ms_min": finite(fmin),
            "forward_ms_max": finite(fmax),
            "forward_ms_spread": finite(fspread),
            "forward_ms_spread_frac": finite(if fmedian > 0.0 { fspread / fmedian } else { 0.0 }),
            "tokens_per_s_median": finite(tmedian),
            "tokens_per_s_min": finite(tmin),
            "tokens_per_s_max": finite(tmax),
            "tokens_per_s_spread": finite(tspread),
            "tokens_per_s_spread_frac": finite(if tmedian > 0.0 { tspread / tmedian } else { 0.0 }),
            "time_per_layer_ms_median": finite(layer_median),
            "tap_write_ms_total": finite(tap_total),
            "device_peak_mib": peak as f64 / (1u64 << 20) as f64,
            "device_total_mib": total as f64 / (1u64 << 20) as f64,
            "repeats": repeats.len(),
            "warmup": warmup.len(),
        },
    })
}

fn opt_ms(value: Option<f64>) -> Value {
    value.map_or(Value::Null, |ms| json!(finite(ms)))
}

/// The three numbers a capture arm has to keep apart.
///
/// The passes of a captured bench are not interchangeable. With
/// `DS41F_PREFILL_GRAPH` armed and `--warmup` at least two, the first warmup pass
/// walks the layer loop eagerly and keeps the reference logits row, the second
/// warmup pass records the graph (its wall contains the one-time capture), and
/// the measured repeats launch the graph. The reference pass also records the
/// upload destinations the capture binds, so its wall is the paired reference,
/// not the clean arm-off eager wall; that one comes from a run with the arm off
/// in the same process shape. The eager wall, the capture pass's wall
/// and the replayed repeat's wall are therefore reported as three separate
/// quantities, with the capture's own ledger (record, end, instantiate, first
/// launch) beside them rather than inside either forward wall. Nothing here is a
/// sum: a reader who adds them has added a warm pass to a measured one.
///
/// The probe arm replays only a bounded number of times and then walks eagerly
/// again, so the measured repeats are split by the step they actually took; an
/// arm whose repeats mixed the two cannot hide that behind one median.
pub fn capture_separation(warmup: &[PassSample], repeats: &[PassSample]) -> Value {
    let eager_warmup: Vec<f64> = warmup
        .iter()
        .filter(|sample| sample.graph_step() == "eager")
        .map(PassSample::forward_ms)
        .collect();
    let capture_warmup: Vec<f64> = warmup
        .iter()
        .filter(|sample| sample.graph_step() == "capture")
        .map(PassSample::forward_ms)
        .collect();
    let replay_repeats: Vec<f64> = repeats
        .iter()
        .filter(|sample| sample.graph_step() == "replay")
        .map(PassSample::forward_ms)
        .collect();
    let eager_repeats: Vec<f64> = repeats
        .iter()
        .filter(|sample| sample.graph_step() == "eager")
        .map(PassSample::forward_ms)
        .collect();
    let (rmin, rmax, rspread) = spread(&replay_repeats);
    let capture_ms = if capture_warmup.is_empty() {
        None
    } else {
        Some(median(&capture_warmup))
    };
    let eager_ms = if eager_warmup.is_empty() {
        None
    } else {
        Some(median(&eager_warmup))
    };
    let replay_ms = if replay_repeats.is_empty() {
        None
    } else {
        Some(median(&replay_repeats))
    };
    let eager_repeat_ms = if eager_repeats.is_empty() {
        None
    } else {
        Some(median(&eager_repeats))
    };
    json!({
        "eager_forward_ms": opt_ms(eager_ms),
        "eager_forward_ms_source": "the warmup pass(es) that walked the layer loop eagerly; with --warmup >= 2 the first warmup pass is the warm reference whose logits row a replay is compared with. It also records the upload destinations the capture binds, so it is the paired reference wall, not a clean arm-off eager wall: the arm-off run in the same process shape is that number",
        "capture_forward_ms": opt_ms(capture_ms),
        "capture_forward_ms_source": "the warmup pass that recorded the graph; its wall contains the one-time capture, whose own cost is reported in capture_cost",
        "replay_forward_ms_median": opt_ms(replay_ms),
        "replay_forward_ms_min": opt_ms(if replay_repeats.is_empty() { None } else { Some(rmin) }),
        "replay_forward_ms_max": opt_ms(if replay_repeats.is_empty() { None } else { Some(rmax) }),
        "replay_forward_ms_spread": opt_ms(if replay_repeats.is_empty() { None } else { Some(rspread) }),
        "eager_repeat_forward_ms": opt_ms(eager_repeat_ms),
        "eager_repeat_forward_ms_source": "the measured repeats that walked eagerly instead of replaying (the probe arm's budget, a fallback, or the arm being off); null when every repeat replayed",
        "counts": {
            "warmup_eager": eager_warmup.len(),
            "warmup_capture": capture_warmup.len(),
            "repeats_replay": replay_repeats.len(),
            "repeats_eager": eager_repeats.len(),
        },
        "separable": !capture_warmup.is_empty() && !replay_repeats.is_empty(),
        "not_summed": "the eager, capture and replay walls are three quantities and are never added; the capture pass's own one-time cost is in capture_cost, reported apart",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn burn(units: u64) -> u64 {
        let mut value = 0u64;
        for i in 0..units {
            value = value.wrapping_add(i.wrapping_mul(2_654_435_761));
        }
        std::hint::black_box(value)
    }

    #[test]
    fn the_median_is_defined_for_an_odd_and_an_even_count() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(median(&[]), 0.0);
        assert_eq!(spread(&[2.0, 5.0, 3.0]), (2.0, 5.0, 3.0));
    }

    /// The harness must be shown to measure something: a positive rate, one row
    /// per measured repeat, and a spread that is finite and not a placeholder zero.
    /// The fake pass deliberately does a different amount of work on every call,
    /// so a harness that returned a constant or a zero fails here.
    #[test]
    fn the_harness_times_every_repeat_and_reports_a_positive_rate_with_a_finite_spread() {
        let mut calls = 0u64;
        let timed = measure(1, 3, || {
            calls += 1;
            burn(calls * 20_000);
            Ok(Pass { steps: 7, tap_write_ns: 0, ..Default::default() })
        })
        .expect("three measured repeats");
        assert_eq!(timed.warmup.len(), 1, "exactly one warmup");
        assert_eq!(timed.repeats.len(), 3, "exactly three measured repeats");
        for sample in &timed.repeats {
            assert!(sample.wall_ns > 0, "a pass cannot take zero nanoseconds: {sample:?}");
            assert_eq!(sample.steps, 7, "the step count came back");
            assert!(sample.forward_ns() > 0);
        }
        let report = measured(16, 1, &timed.warmup, &timed.repeats);
        let summary = &report["summary"];
        let rate = summary["tokens_per_s_median"].as_f64().expect("a rate");
        assert!(rate > 0.0, "the median rate must be positive, got {rate}");
        assert!(rate.is_finite(), "the median rate must be finite, got {rate}");
        let spread = summary["tokens_per_s_spread"].as_f64().expect("a spread");
        assert!(spread.is_finite(), "the spread must be finite, got {spread}");
        assert!(spread > 0.0, "three different workloads cannot have a zero spread");
        let forward = summary["forward_ms_median"].as_f64().expect("a median");
        let min = summary["forward_ms_min"].as_f64().expect("a min");
        let max = summary["forward_ms_max"].as_f64().expect("a max");
        assert!(min <= forward && forward <= max, "median {forward} outside [{min}, {max}]");
        assert_eq!(report["repeats"].as_array().map(Vec::len), Some(3));
        assert_eq!(summary["repeats"].as_u64(), Some(3));
    }

    /// A zero-repeat run is refused rather than reported as a number.
    #[test]
    fn a_measurement_needs_a_repeat() {
        let err = measure(1, 0, || Ok(Pass::default())).unwrap_err();
        assert!(err.contains("at least one measured repeat"), "{err}");
    }

    /// Tap-write time is subtracted from the measured region and stays visible in
    /// the raw wall time, so the two cannot be added together silently.
    #[test]
    fn tap_writes_are_reported_and_removed_from_the_measured_region() {
        let repeats = vec![
            PassSample { wall_ns: 1_000_000_000, tap_write_ns: 200_000_000, ..Default::default() },
            PassSample { wall_ns: 1_000_000_000, tap_write_ns: 200_000_000, ..Default::default() },
        ];
        let report = measured(16, 4, &[], &repeats);
        let row = &report["repeats"][0];
        assert_eq!(row["wall_ms"].as_f64(), Some(1000.0));
        assert_eq!(row["forward_ms"].as_f64(), Some(800.0));
        assert_eq!(row["tokens_per_s"].as_f64(), Some(20.0));
        assert_eq!(row["time_per_layer_ms"].as_f64(), Some(200.0));
        assert_eq!(report["summary"]["tap_write_ms_total"].as_f64(), Some(400.0));
        assert_eq!(report["summary"]["forward_ms_median"].as_f64(), Some(800.0));
    }

    /// The capture's separation: an eager wall, a capture pass's wall and a
    /// replayed repeat's wall are three quantities. The test gives each a
    /// different value, so a block that reported one of them twice, or a sum,
    /// cannot pass.
    #[test]
    fn the_capture_arm_separates_the_eager_capture_and_replay_walls() {
        let warmup = vec![
            PassSample { wall_ns: 100_000_000, ..Default::default() },
            PassSample { wall_ns: 1_000_000_000, graph_capture: true, ..Default::default() },
        ];
        let repeats = vec![
            PassSample { wall_ns: 90_000_000, graph_replay: true, ..Default::default() },
            PassSample { wall_ns: 92_000_000, graph_replay: true, ..Default::default() },
        ];
        let block = capture_separation(&warmup, &repeats);
        assert_eq!(block["eager_forward_ms"].as_f64(), Some(100.0));
        assert_eq!(block["capture_forward_ms"].as_f64(), Some(1000.0));
        assert_eq!(block["replay_forward_ms_median"].as_f64(), Some(91.0));
        assert_eq!(block["replay_forward_ms_min"].as_f64(), Some(90.0));
        assert_eq!(block["replay_forward_ms_max"].as_f64(), Some(92.0));
        assert_eq!(block["eager_repeat_forward_ms"], Value::Null);
        assert_eq!(block["counts"]["warmup_eager"].as_u64(), Some(1));
        assert_eq!(block["counts"]["warmup_capture"].as_u64(), Some(1));
        assert_eq!(block["counts"]["repeats_replay"].as_u64(), Some(2));
        assert_eq!(block["separable"].as_bool(), Some(true));
        assert!(block.get("sum_ms").is_none(), "the walls must not be added into one number");
    }

    /// A probe arm replays a bounded number of times and then walks eagerly again.
    /// The repeats are split by the step each actually took, and the eager repeat
    /// wall is reported beside the replay one instead of being folded into it.
    #[test]
    fn a_probe_arm_reports_the_eager_and_replay_repeats_apart() {
        let warmup = vec![
            PassSample { wall_ns: 80_000_000, ..Default::default() },
            PassSample { wall_ns: 500_000_000, graph_capture: true, ..Default::default() },
        ];
        let repeats = vec![
            PassSample { wall_ns: 70_000_000, graph_replay: true, ..Default::default() },
            PassSample { wall_ns: 120_000_000, ..Default::default() },
        ];
        let block = capture_separation(&warmup, &repeats);
        assert_eq!(block["replay_forward_ms_median"].as_f64(), Some(70.0));
        assert_eq!(block["eager_repeat_forward_ms"].as_f64(), Some(120.0));
        assert_eq!(block["counts"]["repeats_replay"].as_u64(), Some(1));
        assert_eq!(block["counts"]["repeats_eager"].as_u64(), Some(1));
    }

    /// With no capture and no replay the block says so with nulls rather than
    /// zeros, because a zero would read as a measured wall time.
    #[test]
    fn a_run_without_a_capture_reports_nulls_not_zeros() {
        let warmup = vec![PassSample { wall_ns: 100_000_000, ..Default::default() }];
        let repeats = vec![PassSample { wall_ns: 90_000_000, ..Default::default() }];
        let block = capture_separation(&warmup, &repeats);
        assert_eq!(block["capture_forward_ms"], Value::Null);
        assert_eq!(block["replay_forward_ms_median"], Value::Null);
        assert_eq!(block["separable"].as_bool(), Some(false));
    }

    /// The load section is reported beside the measurement, never inside it: a
    /// 25 ms load next to a 2000 ms pass must leave the pass at 2000 ms.
    #[test]
    fn the_load_section_is_not_added_to_the_measured_section() {
        let load = weight_load(
            5_000_000,
            CacheStats {
                items: 3,
                bytes: 1 << 30,
                limit_bytes: usize::MAX,
                hits: 0,
                misses: 3,
                refusals: 0,
                read_ns: 20_000_000,
            },
        );
        assert_eq!(load["index_ms"].as_f64(), Some(5.0));
        assert_eq!(load["payload_read_ms"].as_f64(), Some(20.0));
        assert_eq!(load["total_ms"].as_f64(), Some(25.0));
        assert_eq!(load["payload_gib"].as_f64(), Some(1.0));
        let repeats = vec![PassSample { wall_ns: 2_000_000_000, ..Default::default() }];
        let report = measured(16, 1, &[], &repeats);
        assert_eq!(report["summary"]["forward_ms_median"].as_f64(), Some(2000.0));
        assert!(report.get("weight_load").is_none(), "the measured section must not carry the load");
    }
}
