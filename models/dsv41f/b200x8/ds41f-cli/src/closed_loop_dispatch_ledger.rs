//! Host observations captured at the actual packed-forward and replay calls.

use super::{first_output_since_begin_ns, json, BatchProbeRequest, Plan, Value};
use crate::decode40::{
    batch_decode::GraphLaunchWitness,
    decode_scheduler::{DecodeRow, PrefillRow},
};
use std::time::Instant;

pub(in crate::decode40) struct ClockAnchor {
    instant: Instant,
    before_ns: u64,
    after_ns: u64,
}

impl ClockAnchor {
    pub(in crate::decode40) fn sample() -> Result<Self, String> {
        let before_ns = monotonic_ns()?;
        let instant = Instant::now();
        let after_ns = monotonic_ns()?;
        if after_ns < before_ns {
            return Err("Dispatch ledger monotonic clock moved backwards".into());
        }
        Ok(Self {
            instant,
            before_ns,
            after_ns,
        })
    }

    pub(in crate::decode40) fn absolute(&self, offset_ns: u64) -> Result<u64, String> {
        // Instant samples CLOCK_MONOTONIC on the 64-bit Linux broker. The
        // two direct reads bound the translation into the guard's domain.
        let origin = self.before_ns + (self.after_ns - self.before_ns) / 2;
        origin
            .checked_add(offset_ns)
            .ok_or_else(|| "Dispatch ledger clock overflow".into())
    }

    pub(in crate::decode40) fn origin(&self) -> Instant {
        self.instant
    }

    pub(in crate::decode40) fn at(&self, at: Instant) -> Result<u64, String> {
        self.absolute(first_output_since_begin_ns(self.instant, at)?)
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn monotonic_ns() -> Result<u64, String> {
    #[repr(C)]
    struct Timespec {
        seconds: i64,
        nanoseconds: i64,
    }
    extern "C" {
        fn clock_gettime(clock: i32, time: *mut Timespec) -> i32;
    }
    const CLOCK_MONOTONIC: i32 = 1;
    let mut time = Timespec {
        seconds: 0,
        nanoseconds: 0,
    };
    // SAFETY: on 64-bit Linux, time is the libc timespec out-parameter.
    if unsafe { clock_gettime(CLOCK_MONOTONIC, &mut time) } != 0
        || time.seconds < 0
        || !(0..1_000_000_000).contains(&time.nanoseconds)
    {
        return Err("Dispatch ledger could not read CLOCK_MONOTONIC".into());
    }
    (time.seconds as u64)
        .checked_mul(1_000_000_000)
        .and_then(|seconds| seconds.checked_add(time.nanoseconds as u64))
        .ok_or_else(|| "Dispatch ledger clock overflow".into())
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
fn monotonic_ns() -> Result<u64, String> {
    Err("Dispatch ledger requires 64-bit Linux CLOCK_MONOTONIC".into())
}

enum Rows {
    Prefill(Vec<(usize, usize, usize)>),
    Decode {
        width: usize,
        launch: Option<GraphLaunchWitness>,
        rows: Vec<DecodedRow>,
    },
}

struct DecodedRow {
    request: usize,
    position: usize,
    input_token: usize,
}

struct Dispatch {
    started: Instant,
    returned: Instant,
    rows: Rows,
}

pub(super) struct CycleLedger {
    clock: ClockAnchor,
    dispatches: Vec<Dispatch>,
    refill_of: Vec<Option<usize>>,
}

impl CycleLedger {
    pub(super) fn begin(requests: usize) -> Result<Self, String> {
        let refill_of = vec![None; requests];
        let clock = ClockAnchor::sample()?;
        Ok(Self {
            clock,
            dispatches: Vec::new(),
            refill_of,
        })
    }

    pub(super) fn started(&self) -> Instant {
        self.clock.instant
    }

    pub(super) fn prefill(&mut self, started: Instant, returned: Instant, rows: &[PrefillRow]) {
        let rows = Rows::Prefill(
            rows.iter()
                .map(|row| (row.request, row.tokens.start, row.tokens.end))
                .collect(),
        );
        self.dispatches.push(Dispatch {
            started,
            returned,
            rows,
        });
    }

    pub(super) fn decode(
        &mut self,
        started: Instant,
        returned: Instant,
        width: usize,
        rows: &[DecodeRow],
        requests: &[BatchProbeRequest],
        launch: Option<GraphLaunchWitness>,
    ) -> Result<(), String> {
        if launch
            .as_ref()
            .is_some_and(|witness| witness.width != width)
        {
            return Err("Dispatch ledger actual graph width differs".into());
        }
        let rows = rows
            .iter()
            .map(|row| {
                let input_token = *requests[row.request]
                    .ids
                    .get(row.position)
                    .ok_or("Dispatch ledger decode input is missing")?;
                Ok(DecodedRow {
                    request: row.request,
                    position: row.position,
                    input_token,
                })
            })
            .collect::<Result<_, String>>()?;
        let rows = Rows::Decode {
            width,
            launch,
            rows,
        };
        self.dispatches.push(Dispatch {
            started,
            returned,
            rows,
        });
        Ok(())
    }

    pub(super) fn refill(&mut self, issued: usize, finished: usize) {
        self.refill_of[issued] = Some(finished);
    }

    pub(super) fn report(
        &self,
        cycle: Option<usize>,
        plan: &Plan,
        requests: &[BatchProbeRequest],
        engine_duration_ns: u64,
    ) -> Result<Value, String> {
        let clock = &self.clock;
        // Each request's own prompt length (the plan's when it carries none).
        let prompt_lens: Vec<usize> = plan.requests.iter()
            .map(|planned| planned.prompt_tokens.unwrap_or(plan.prompt_tokens)).collect();
        let requests = requests
            .iter()
            .zip(&self.refill_of)
            .map(|(request, refill_of)| {
                let planned = &plan.requests[request.index];
                let ready = request
                    .token_ready_ns
                    .iter()
                    .map(|&ns| clock.absolute(ns))
                    .collect::<Result<Vec<_>, String>>()?;
                Ok(json!({
                    "index": request.index,
                    "input_sha256": planned.prompt_sha256,
                    "seed": planned.sample_seed.ok_or("Dispatch ledger seed is missing")?,
                    "token_ids": &request.ids[prompt_lens[request.index].min(request.ids.len())..],
                    "ready_ns": ready,
                    "submitted_ns": clock.absolute(request.submitted_ns)?,
                    "refill_of": refill_of,
                }))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let dispatches = self
            .dispatches
            .iter()
            .map(|dispatch| dispatch.report(clock, &prompt_lens))
            .collect::<Result<Vec<_>, String>>()?;
        Ok(json!({
            "cycle": cycle, "start_ns": clock.absolute(0)?,
            "end_ns": clock.absolute(engine_duration_ns)?,
            "clock_anchor": { "clock": "CLOCK_MONOTONIC",
                "before_ns": clock.before_ns, "after_ns": clock.after_ns },
            "preemptions": 0, "requests": requests, "dispatches": dispatches,
        }))
    }
}

impl Dispatch {
    fn report(&self, clock: &ClockAnchor, prompt_lens: &[usize]) -> Result<Value, String> {
        let started = clock.at(self.started)?;
        let returned = clock.at(self.returned)?;
        Ok(match &self.rows {
            Rows::Prefill(rows) => {
                let rows: Vec<_> = rows.iter().map(|&(request, begin, stop)| {
                    json!({ "request": request, "token_range": [begin, stop] })
                }).collect();
                json!({ "phase": "prefill", "path": "eager", "started_ns": started,
                    "returned_ns": returned, "rows": rows })
            }
            Rows::Decode {
                width,
                launch,
                rows,
            } => {
                let rows: Vec<_> = rows
                    .iter()
                    .map(|row| {
                        json!({
                            "request": row.request,
                            "prediction": (row.position + 1).saturating_sub(prompt_lens[row.request]),
                            "context_len": row.position + 1,
                            "input_token": row.input_token,
                        })
                    })
                    .collect();
                let graph_launch = launch.as_ref().map(|witness| {
                    json!({
                        "api": "cudaGraphLaunch", "sequence": witness.sequence,
                        "owner": witness.owner.to_string(), "width": witness.width,
                    })
                });
                let path = if graph_launch.is_some() {
                    "native_graph"
                } else {
                    "eager"
                };
                json!({ "phase": "decode", "path": path, "width": width,
                    "started_ns": started, "returned_ns": returned, "rows": rows,
                    "graph_launch": graph_launch })
            }
        })
    }
}

#[cfg(all(test, target_os = "linux", target_pointer_width = "64"))]
mod tests {
    use super::*;

    #[test]
    fn dispatch_ledger_projects_instant_into_guard_clock() {
        let anchor = ClockAnchor::sample().unwrap();
        assert!(anchor.before_ns <= anchor.absolute(0).unwrap());
        assert!(anchor.absolute(0).unwrap() <= anchor.after_ns);
        let before = monotonic_ns().unwrap();
        let instant = Instant::now();
        let after = monotonic_ns().unwrap();
        let projected = anchor.at(instant).unwrap();
        let error = (anchor.after_ns - anchor.before_ns).div_ceil(2);
        assert!(projected >= before.saturating_sub(error));
        assert!(projected <= after + error);
        assert!(anchor.absolute(u64::MAX).is_err());
    }
}
