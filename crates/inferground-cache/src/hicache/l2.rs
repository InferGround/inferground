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
// Ported from sglang `python/sglang/srt/mem_cache/l2_transfer.py`
// (`L2TransferEngine`, `TransferCompletion`) at v0.5.22
// (commit baa9befa381511cd4d56f83980951e5a45fffc6d). Python -> Rust; device
// work goes through `L2Backend`. See UPSTREAM.md.

//! Device<->host transfer submission on two dedicated streams.

use std::sync::Arc;

use super::backend::{BackendError, L2Backend, L2Transfer};

/// Callback after each transfer layer: `(layer, h2d stream)`.
pub type OnLayerDone<'a, B> = dyn FnMut(u32, &<B as L2Backend>::Stream) + 'a;

/// Events bracketing one submission (upstream `TransferCompletion`).
pub struct TransferCompletion<B: L2Backend> {
    pub start_event: B::Event,
    pub finish_event: B::Event,
    pub timing_enabled: bool,
}

/// Runs resolved transfers without owning cache state.
pub struct L2TransferEngine<B: L2Backend> {
    backend: Arc<B>,
    device_to_host_stream: B::Stream,
    host_to_device_stream: B::Stream,
    /// Whether the backend's events support timing (`load_back_duration`).
    timing: bool,
}

impl<B: L2Backend> L2TransferEngine<B> {
    pub fn new(backend: Arc<B>, timing: bool) -> Self {
        let device_to_host_stream = backend.new_stream();
        let host_to_device_stream = backend.new_stream();
        L2TransferEngine {
            backend,
            device_to_host_stream,
            host_to_device_stream,
            timing,
        }
    }

    pub fn backend(&self) -> &Arc<B> {
        &self.backend
    }

    pub fn host_to_device_stream(&self) -> &B::Stream {
        &self.host_to_device_stream
    }

    pub fn device_to_host_stream(&self) -> &B::Stream {
        &self.device_to_host_stream
    }

    /// Make the H2D stream wait for everything queued so far on the caller's
    /// current (forward) stream (upstream `host_to_device_stream.wait_stream(
    /// load_fence_stream)`): reclaimed pages may still be written by an
    /// in-flight forward.
    pub fn fence_host_to_device_on_current_stream(&self) {
        let fence = self.backend.new_event(false);
        self.backend.record(&fence, None);
        self.backend
            .wait_event(Some(&self.host_to_device_stream), &fence);
    }

    /// Upstream `_submission`: wait for the start event on `stream`, prepare
    /// indices, bracket `body` with the completion events. On error the
    /// stream is drained before returning, as upstream does.
    fn submit(
        &self,
        transfers: Vec<L2Transfer>,
        stream: &B::Stream,
        start_event: Option<&B::Event>,
        body: impl FnOnce(&[L2Transfer]) -> Result<(), BackendError>,
    ) -> Result<(TransferCompletion<B>, Vec<L2Transfer>), BackendError> {
        let owned_start;
        let start_event = match start_event {
            Some(e) => e,
            None => {
                owned_start = self.backend.new_event(false);
                self.backend.record(&owned_start, None);
                &owned_start
            }
        };
        let completion = TransferCompletion {
            start_event: self.backend.new_event(self.timing),
            finish_event: self.backend.new_event(self.timing),
            timing_enabled: self.timing,
        };
        self.backend.wait_event(Some(stream), start_event);
        let prepared: Vec<L2Transfer> = transfers
            .into_iter()
            .map(|t| self.backend.prepare_transfer(stream, t))
            .collect();
        self.backend.record(&completion.start_event, Some(stream));
        if let Err(e) = body(&prepared) {
            self.backend.synchronize(stream);
            return Err(e);
        }
        self.backend.record(&completion.finish_event, Some(stream));
        // The caller keeps `prepared` alive until `finish_event` completes
        // (upstream `record_stream`).
        Ok((completion, prepared))
    }

    /// Copy every layer device -> host.
    pub fn submit_device_to_host(
        &self,
        transfers: Vec<L2Transfer>,
    ) -> Result<(TransferCompletion<B>, Vec<L2Transfer>), BackendError> {
        let stream = &self.device_to_host_stream;
        self.submit(transfers, stream, None, |prepared| {
            for t in prepared {
                // A logical anchor holds no host layers (upstream
                // `LogicalHostPool` copies are no-ops).
                if self.backend.host_layer_num(t.pool) == 0 {
                    continue;
                }
                self.backend.backup_from_device_all_layer(stream, t)?;
            }
            Ok(())
        })
    }

    /// Copy host -> device layer by layer, calling `on_layer_done(layer,
    /// stream)` after each transfer layer so per-layer events can be recorded.
    pub fn submit_host_to_device(
        &self,
        transfers: Vec<L2Transfer>,
        transfer_layer_id_max: u32,
        start_event: Option<&B::Event>,
        mut on_layer_done: Option<&mut OnLayerDone<'_, B>>,
    ) -> Result<(TransferCompletion<B>, Vec<L2Transfer>), BackendError> {
        let stream = &self.host_to_device_stream;
        self.submit(transfers, stream, start_event, |prepared| {
            for layer_id in 0..transfer_layer_id_max {
                for (i, t) in prepared.iter().enumerate() {
                    let is_primary = i == 0;
                    let local = match &t.layer_mapper {
                        Some(map) => map(layer_id),
                        None => Some(layer_id),
                    };
                    let Some(local) = local else { continue };
                    let host_layers = self.backend.host_layer_num(t.pool);
                    if host_layers == 0 {
                        continue;
                    }
                    if !is_primary
                        && t.layer_mapper.is_none()
                        && layer_id >= host_layers
                    {
                        continue;
                    }
                    self.backend.load_to_device_per_layer(stream, t, local)?;
                }
                if let Some(cb) = on_layer_done.as_mut() {
                    cb(layer_id, stream);
                }
            }
            Ok(())
        })
    }
}
