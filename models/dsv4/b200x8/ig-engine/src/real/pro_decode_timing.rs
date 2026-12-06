//! Opt-in timing for one short packed MegaMoE decode step.
use super::{Result, Value};
use ig_kernels::XTimeEvent;
use serde_json::json;
use std::time::Instant;

/// Calling thread's CPU time in microseconds (separates host work from host waits).
fn thread_cpu_us() -> f64 {
    let mut spec = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: clock_gettime writes into the provided timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut spec) };
    spec.tv_sec as f64 * 1e6 + spec.tv_nsec as f64 * 1e-3
}

#[derive(Clone, Copy)]
pub(super) enum DecodePhase {
    Setup,
    Embedding,
    AttentionPrepare,
    AttentionPlanPack,
    AttentionExecute,
    AttentionFinish,
    FfnPrepare,
    FfnOperator,
    FfnSplit,
    Logits,
    SampleDrain,
    Completion,
}
const PHASES: [&str; 12] = [
    "setup",
    "embedding",
    "attention_prepare",
    "attention_plan_pack",
    "attention_execute",
    "attention_finish",
    "ffn_prepare",
    "ffn_operator",
    "ffn_split",
    "logits",
    "sample_drain",
    "completion",
];

struct EventPair {
    start: Option<XTimeEvent>,
    stop: Option<XTimeEvent>,
    /// R2 E: recorded by the MegaMoE runtime right before the routed-expert
    /// kernel, splitting the interval into predispatch and kernel.
    mid: Option<XTimeEvent>,
}

use crate::real::pro_megamoe_runtime::{arm_launch_mark, take_launch_marked};

impl EventPair {
    fn new() -> Result<Self> {
        let mut pair = Self {
            start: Some(XTimeEvent::new()?),
            stop: None,
            mid: None,
        };
        pair.stop = Some(XTimeEvent::new()?);
        pair.mid = Some(XTimeEvent::new()?);
        Ok(pair)
    }

    fn start(&self) -> &XTimeEvent {
        self.start.as_ref().expect("live decode event pair")
    }

    fn stop(&self) -> &XTimeEvent {
        self.stop.as_ref().expect("live decode event pair")
    }
}

impl Drop for EventPair {
    fn drop(&mut self) {
        for event in [self.mid.take(), self.stop.take(), self.start.take()].into_iter().flatten() {
            let _ = event.destroy();
        }
    }
}

pub(super) struct DecodeTiming {
    events: EventPair,
    start: Instant,
    boundary: Instant,
    boundary_cpu: f64,
    phase_us: [f64; PHASES.len()],
    phase_cpu_us: [f64; PHASES.len()],
    layer: (Instant, f64),
    layer_us: Vec<[f64; 2]>,
    megamoe_submit_us: f64,
    megamoe_stream_us: f64,
    megamoe_intervals: u32,
    /// R2 E: each layer's MegaMoE stream interval, to separate the kernel
    /// from waiting on the slowest rank (minimum over ranks per layer).
    megamoe_layer_us: Vec<f64>,
    /// R2 E: the routed-expert kernel part of each interval (from the launch mark).
    megamoe_kernel_us: Vec<f64>,
    marked: bool,
    /// R2 E-2 (`IG_PRO_MOE_REPEAT=N`): N back-to-back relaunches of the same
    /// layer after the timed one; their mean per launch.
    repeat_events: EventPair,
    repeats: usize,
    megamoe_repeat_us: Vec<f64>,
}

/// R2 E-2 (profiling only): extra back-to-back MegaMoE launches per timed layer.
pub(super) fn moe_repeats() -> usize {
    std::env::var("IG_PRO_MOE_REPEAT").ok().and_then(|value| value.parse().ok()).unwrap_or(0)
}

impl DecodeTiming {
    pub(super) fn new() -> Result<Self> {
        let events = EventPair::new()?;
        crate::real::pro_prefill_marks::start();
        let start = Instant::now();
        let cpu = thread_cpu_us();
        Ok(Self {
            events,
            start,
            boundary: start,
            boundary_cpu: cpu,
            phase_us: [0.0; PHASES.len()],
            phase_cpu_us: [0.0; PHASES.len()],
            layer: (start, cpu),
            layer_us: Vec::new(),
            megamoe_submit_us: 0.0,
            megamoe_stream_us: 0.0,
            megamoe_intervals: 0,
            megamoe_layer_us: Vec::new(),
            megamoe_kernel_us: Vec::new(),
            marked: false,
            repeat_events: EventPair::new()?,
            repeats: 0,
            megamoe_repeat_us: Vec::new(),
        })
    }

    pub(super) fn mark(timing: &mut Option<Self>, phase: DecodePhase) {
        if let Some(timing) = timing.as_mut() {
            let now = Instant::now();
            let cpu = thread_cpu_us();
            timing.phase_us[phase as usize] += (now - timing.boundary).as_secs_f64() * 1e6;
            timing.phase_cpu_us[phase as usize] += cpu - timing.boundary_cpu;
            timing.boundary = now;
            timing.boundary_cpu = cpu;
        }
    }

    /// Restart the undrained segment clock (no stream drain, no phase change).
    pub(super) fn segment_start(timing: &mut Option<Self>) {
        if timing.is_some() {
            crate::real::pro_prefill_marks::restart();
        }
    }

    /// Charge the time since the last segment mark to `label`.
    pub(super) fn segment(timing: &mut Option<Self>, label: &'static str) {
        if timing.is_some() {
            crate::real::pro_prefill_marks::mark(label);
        }
    }

    pub(super) fn layer_start(timing: &mut Option<Self>) {
        if let Some(timing) = timing.as_mut() {
            timing.layer = (Instant::now(), thread_cpu_us());
        }
    }

    /// Record one layer's attention wall and CPU time.
    pub(super) fn layer_end(timing: &mut Option<Self>) {
        if let Some(timing) = timing.as_mut() {
            let now = (Instant::now(), thread_cpu_us());
            timing.layer_us.push([(now.0 - timing.layer.0).as_secs_f64() * 1e6, now.1 - timing.layer.1]);
        }
    }

    /// Bracket only work submitted by the MegaMoE adapter. The caller owns the
    /// same stream and will perform its existing drain before reading events.
    pub(super) fn enqueue(
        timing: &mut Option<Self>,
        launch: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let Some(timing) = timing.as_mut() else {
            return launch();
        };
        timing.events.start().record()?;
        let start = Instant::now();
        let mid = timing.events.mid.as_ref().expect("live decode event pair") as *const XTimeEvent;
        take_launch_marked();
        arm_launch_mark(Some(mid));
        let launched = launch();
        arm_launch_mark(None);
        timing.marked = take_launch_marked();
        launched?;
        timing.megamoe_submit_us += start.elapsed().as_secs_f64() * 1e6;
        timing.events.stop().record()?;
        Ok(())
    }

    /// R2 E-2: relaunch the timed layer `moe_repeats()` times back to back
    /// (every rank does the same) and bracket the relaunches.
    pub(super) fn repeat(timing: &mut Option<Self>, mut launch: impl FnMut() -> Result<()>) -> Result<()> {
        let Some(timing) = timing.as_mut() else { return Ok(()) };
        let count = moe_repeats();
        timing.repeats = count;
        if count == 0 {
            return Ok(());
        }
        timing.repeat_events.start().record()?;
        for _ in 0..count {
            launch()?;
        }
        timing.repeat_events.stop().record()?;
        Ok(())
    }

    pub(super) fn after_ffn_drain(timing: &mut Option<Self>) -> Result<()> {
        if let Some(timing) = timing.as_mut() {
            let elapsed = timing.events.stop().elapsed(timing.events.start())?;
            if !elapsed.is_finite() || elapsed < 0.0 {
                return Err("Invalid packed MegaMoE stream interval".into());
            }
            timing.megamoe_stream_us += elapsed;
            timing.megamoe_intervals += 1;
            timing.megamoe_layer_us.push(elapsed);
            if timing.marked {
                let mid = timing.events.mid.as_ref().expect("live decode event pair");
                timing.megamoe_kernel_us.push(timing.events.stop().elapsed(mid)?);
            }
            if timing.repeats > 0 {
                let total = timing.repeat_events.stop().elapsed(timing.repeat_events.start())?;
                timing.megamoe_repeat_us.push(total / timing.repeats as f64);
                timing.repeats = 0;
            }
        }
        Ok(())
    }

    pub(super) fn receipt(&self, local_rows: usize, global_rows: usize) -> Value {
        let phases: serde_json::Map<_, _> = PHASES
            .into_iter()
            .zip(self.phase_us)
            .map(|(name, us)| (name.to_owned(), json!(us)))
            .collect();
        let phases_cpu: serde_json::Map<_, _> = PHASES
            .into_iter()
            .zip(self.phase_cpu_us)
            .map(|(name, us)| (name.to_owned(), json!(us)))
            .collect();
        let segments: serde_json::Map<_, _> = crate::real::pro_prefill_marks::finish().into_iter()
            .map(|(name, [wall, count, gpu])| (name.to_owned(), json!({"wall_us": wall, "count": count, "gpu_us": gpu})))
            .collect();
        json!({
            "schema": 1,
            "local_rows": local_rows,
            "global_rows": global_rows,
            "worker_wall_us": (self.boundary - self.start).as_secs_f64() * 1e6,
            "phases_wall_us": phases,
            "phases_cpu_us": phases_cpu,
            "segments": segments,
            "layer_attention_us": self.layer_us,
            "megamoe_submit_wall_us": self.megamoe_submit_us,
            "megamoe_stream_interval_us": self.megamoe_stream_us,
            "megamoe_intervals": self.megamoe_intervals,
            "megamoe_layer_us": self.megamoe_layer_us,
            "megamoe_kernel_us": self.megamoe_kernel_us,
            "megamoe_repeat_us": self.megamoe_repeat_us,
        })
    }
}
