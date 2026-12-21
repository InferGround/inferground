//! Host wall segments for actual graph replays. CUDA launches are asynchronous;
//! the final read-back/wait segment includes work still outstanding on the stream.

use serde_json::{json, Value};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Default)]
pub(in crate::decode40) struct ReplayDurations {
    pub metadata: Duration,
    pub engram: Duration,
    pub validate_and_enqueue: Duration,
    pub graph_signature: Duration,
    pub graph_enqueue: Duration,
    pub final_norm_and_head: Duration,
    pub sampler_enqueue: Duration,
    pub sampler_inputs: Duration,
    pub sampler_lse_enqueue: Duration,
    pub sampler_select_enqueue: Duration,
    pub output_wait: Duration,
}

#[derive(Default)]
pub(super) struct ReplayProfile {
    calls: u64,
    // Keep max as well as the mean so staging stalls remain visible.
    segments: [(u128, u128); 11],
}

impl ReplayDurations {
    /// The segments in microseconds, in the receipt's order (`ReplayProfile::receipt`), joined by
    /// commas: the step log's per-replay field.
    pub(in crate::decode40) fn micros(&self) -> String {
        [
            self.metadata, self.engram, self.validate_and_enqueue, self.graph_signature, self.graph_enqueue,
            self.final_norm_and_head, self.sampler_enqueue, self.sampler_inputs, self.sampler_lse_enqueue,
            self.sampler_select_enqueue, self.output_wait,
        ]
        .map(|segment| segment.as_micros().to_string())
        .join(",")
    }
}

impl ReplayProfile {
    pub(super) fn add(&mut self, elapsed: ReplayDurations) {
        self.calls += 1;
        for ((total, max), value) in self.segments.iter_mut().zip([
            elapsed.metadata,
            elapsed.engram,
            elapsed.validate_and_enqueue,
            elapsed.graph_signature,
            elapsed.graph_enqueue,
            elapsed.final_norm_and_head,
            elapsed.sampler_enqueue,
            elapsed.sampler_inputs,
            elapsed.sampler_lse_enqueue,
            elapsed.sampler_select_enqueue,
            elapsed.output_wait,
        ]) {
            let ns = value.as_nanos();
            *total += ns;
            *max = (*max).max(ns);
        }
    }

    pub(super) fn receipt(&self) -> Value {
        let segments = [
            "metadata_and_embedding",
            "engram_hash_gather_upload",
            "graph_validation_and_enqueue",
            "graph_signature_validation",
            "cuda_graph_enqueue",
            "final_norm_and_head_enqueue",
            "sampler_inputs_and_enqueue",
            "sampler_input_staging",
            "sampler_lse_enqueue",
            "sampler_select_enqueue",
            "output_copy_and_wait",
        ]
        .into_iter()
        .zip(self.segments)
        .map(|(key, (total, max))| {
            (key.to_owned(), json!({
                "total_ns": u64::try_from(total).unwrap_or(u64::MAX),
                "max_ns": u64::try_from(max).unwrap_or(u64::MAX),
            }))
        })
        .collect::<serde_json::Map<_, _>>();
        json!({
            "clock": "host_wall",
            "replays": self.calls,
            "segments": segments,
        })
    }
}

#[cfg(feature = "cuda-mem")]
pub(super) struct ReplayEventProfile {
    events: Vec<crate::cudamem::DeviceEventPair>,
    host_enqueue_ns: Vec<u128>,
    native_replay_times: Vec<crate::graphprobe::GraphReplayTimes>,
    active: bool,
}

#[cfg(feature = "cuda-mem")]
impl ReplayEventProfile {
    pub(super) fn new(count: usize) -> Result<Self, String> {
        let events = (0..count)
            .map(|_| crate::cudamem::DeviceEventPair::new())
            .collect::<Result<_, _>>()?;
        Ok(Self {
            events,
            host_enqueue_ns: Vec::with_capacity(count),
            native_replay_times: Vec::with_capacity(count),
            active: true,
        })
    }

    pub(super) fn start(&self) -> Result<Option<Instant>, String> {
        if !self.active {
            return Ok(None);
        }
        self.events.get(self.host_enqueue_ns.len())
            .ok_or("Graph replay exceeded the diagnostic event capacity")?
            .record_start(crate::cudamem::copy_stream())?;
        Ok(Some(Instant::now()))
    }

    pub(super) fn end(
        &mut self, started: Instant, times: crate::graphprobe::GraphReplayTimes,
    ) -> Result<(), String> {
        let host_ns = started.elapsed().as_nanos();
        self.events[self.host_enqueue_ns.len()].record_end(crate::cudamem::copy_stream())?;
        self.host_enqueue_ns.push(host_ns);
        self.native_replay_times.push(times);
        Ok(())
    }

    pub(super) fn stop(&mut self) -> Result<(), String> {
        self.active = false;
        if self.host_enqueue_ns.len() != self.events.len() {
            return Err("Graph replay event coverage differs from the first measured cycle".into());
        }
        Ok(())
    }

    pub(super) fn receipt(&self) -> Result<Value, String> {
        let device_span_ms = self.events.iter()
            .map(crate::cudamem::DeviceEventPair::elapsed_ms)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(json!({
            "cycle": 0, "rank": 0, "replays": device_span_ms.len(),
            "scope": "same_stream_events_surrounding_native_graph_replay",
            "device_span_ms": device_span_ms,
            "host_enqueue_ns": self.host_enqueue_ns,
            "owner_validation_ns": self.native_replay_times.iter().map(|times| times.owner_validation_ns).collect::<Vec<_>>(),
            "device_and_stream_guard_ns": self.native_replay_times.iter().map(|times| times.device_and_stream_guard_ns).collect::<Vec<_>>(),
            "torch_replay_ns": self.native_replay_times.iter().map(|times| times.torch_replay_ns).collect::<Vec<_>>(),
        }))
    }
}

pub(in crate::decode40) fn start_if(profiled: bool) -> Option<Instant> {
    profiled.then(Instant::now)
}

pub(in crate::decode40) fn since(started: Option<Instant>) -> Duration {
    started.map_or(Duration::ZERO, |started| started.elapsed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_retains_total_and_max_of_each_measured_replay() {
        let mut profile = ReplayProfile::default();
        for elapsed in [12, 18] {
            profile.add(ReplayDurations {
                engram: Duration::from_nanos(elapsed),
                ..ReplayDurations::default()
            });
        }
        let report = profile.receipt();
        assert_eq!(report["replays"], 2);
        let engram = &report["segments"]["engram_hash_gather_upload"];
        assert_eq!(engram["total_ns"], 30);
        assert_eq!(engram["max_ns"], 18);
        assert_eq!(report["segments"]["metadata_and_embedding"]["total_ns"], 0);
    }
}
