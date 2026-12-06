// Copyright 2023-2026 SGLang Team
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Ported from sglang `python/sglang/srt/managers/cache_controller.py`
// (`LayerLoadingEvent`, `LayerDoneCounter`) at v0.5.22
// (commit baa9befa381511cd4d56f83980951e5a45fffc6d). Python -> Rust.

//! Per-layer load-back completion.
//!
//! A load-back records one event per layer on the H2D stream. The forward
//! calls `wait_until(layer)` before it reads layer `layer`'s KV; that makes
//! the forward stream wait on the event on the device, with no host sync.
//! Three event sets rotate so a producer can start the next load-back while
//! the forward still consumes the previous one (overlap scheduling).

use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

use super::backend::L2Backend;

/// The events of one load-back (upstream `LayerLoadingEvent`).
pub struct LayerLoadingEvent<B: L2Backend> {
    backend: Arc<B>,
    load_events: Vec<B::Event>,
    /// Recorded on the controller side when the load-back is issued.
    pub start_event: B::Event,
}

impl<B: L2Backend> LayerLoadingEvent<B> {
    fn new(backend: Arc<B>, num_layers: u32) -> Self {
        let load_events = (0..num_layers).map(|_| backend.new_event(false)).collect();
        let start_event = backend.new_event(false);
        LayerLoadingEvent {
            backend,
            load_events,
            start_event,
        }
    }

    /// Record "layer `layer_index` landed" on `stream`.
    pub fn complete(&self, layer_index: u32, stream: &B::Stream) {
        let event = &self.load_events[layer_index as usize];
        self.backend.record(event, Some(stream));
    }

    /// Make the current (forward) stream wait for layer `layer_index`.
    pub fn wait(&self, layer_index: u32) {
        self.backend
            .wait_event(None, &self.load_events[layer_index as usize]);
    }

    pub fn finish_event(&self) -> &B::Event {
        self.load_events.last().expect("at least one layer")
    }
}

/// Rotating per-layer load-back events (upstream `LayerDoneCounter`).
pub struct LayerDoneCounter<B: L2Backend> {
    num_layers: u32,
    events: Vec<LayerLoadingEvent<B>>,
    producer_index: AtomicI32,
    consumer_index: AtomicI32,
}

/// Extra producer and consumer counters for overlap mode.
pub const NUM_COUNTERS: i32 = 3;

impl<B: L2Backend> LayerDoneCounter<B> {
    pub fn new(backend: Arc<B>, num_layers: u32) -> Self {
        assert!(num_layers > 0, "a layer-done counter needs at least one layer");
        LayerDoneCounter {
            num_layers,
            events: (0..NUM_COUNTERS)
                .map(|_| LayerLoadingEvent::new(Arc::clone(&backend), num_layers))
                .collect(),
            producer_index: AtomicI32::new(-1),
            consumer_index: AtomicI32::new(-1),
        }
    }

    pub fn num_layers(&self) -> u32 {
        self.num_layers
    }

    /// Advance to the next event set for a new load-back and return its index.
    ///
    /// Panics if that set's previous load-back has not finished, as upstream
    /// asserts: three in-flight load-backs is the protocol's limit.
    pub fn update_producer(&self) -> usize {
        let next = (self.producer_index.load(Ordering::Acquire) + 1).rem_euclid(NUM_COUNTERS);
        self.producer_index.store(next, Ordering::Release);
        let set = &self.events[next as usize];
        assert!(
            set.backend.query(set.finish_event()),
            "Producer finish event should be ready before being reused."
        );
        next as usize
    }

    /// Bind the forward to the load-back `index` (from `update_producer`).
    pub fn set_consumer(&self, index: usize) {
        self.consumer_index.store(index as i32, Ordering::Release);
    }

    /// Before reading layer `threshold`, make the forward stream wait for it.
    /// A no-op when no load-back is bound.
    pub fn wait_until(&self, threshold: u32) {
        let consumer = self.consumer_index.load(Ordering::Acquire);
        if consumer < 0 {
            return;
        }
        self.events[consumer as usize].wait(threshold);
    }

    pub fn reset(&self) {
        self.producer_index.store(-1, Ordering::Release);
        self.consumer_index.store(-1, Ordering::Release);
    }

    pub fn event_set(&self, index: usize) -> &LayerLoadingEvent<B> {
        &self.events[index]
    }
}
