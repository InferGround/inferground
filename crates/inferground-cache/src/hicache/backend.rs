//! The device side of the host tier, supplied by each model engine.
//!
//! `inferground-cache` links no CUDA library. Streams, events and the transfer
//! kernels (`kernels/hicache.cuh`, instantiated per model shape at build time)
//! live in the model engine, which implements `L2Backend`. The ported
//! controller logic only orders work on the two transfer streams and records
//! or waits on events through this trait, so a backend whose forward runs in
//! other processes can implement it as a proxy.

use std::sync::Arc;

use crate::radix::tensor::Tensor;
use crate::spec::PoolName;

/// Maps a transfer layer id to the pool's local layer, or `None` to skip it
/// (pools that own a subset of layers, packed draft layers).
pub type LayerMapper = Arc<dyn Fn(u32) -> Option<u32> + Send + Sync>;

/// One resolved device<->host copy for one pool (upstream `L2Transfer`).
///
/// Indices are token slots of the pool's anchor (the tree's page ids times
/// the page size, plus the offset); the backend maps them to the pool's own
/// rows (for example one row per four tokens for a compressed pool).
#[derive(Clone)]
pub struct L2Transfer {
    pub pool: PoolName,
    pub host_indices: Tensor,
    pub device_indices: Tensor,
    pub layer_mapper: Option<LayerMapper>,
    /// `Some(depth)`: the host side is `pool`, the device side is the packed
    /// draft-model pool at `depth` (upstream `is_draft` plus the draft
    /// device pool object).
    pub draft_depth: Option<u32>,
}

impl std::fmt::Debug for L2Transfer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("L2Transfer")
            .field("pool", &self.pool)
            .field("host_indices", &self.host_indices)
            .field("device_indices", &self.device_indices)
            .field("layer_mapper", &self.layer_mapper.is_some())
            .field("draft_depth", &self.draft_depth)
            .finish()
    }
}

/// A device failure reported by the backend.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct BackendError(pub String);

/// Streams, events and copy kernels of one rank.
///
/// Every method only enqueues device work; none may block the host except
/// `synchronize` (used on error paths, as upstream does).
pub trait L2Backend: Send + Sync + 'static {
    type Stream: Send + Sync;
    type Event: Send + Sync;

    fn new_stream(&self) -> Self::Stream;
    fn new_event(&self, enable_timing: bool) -> Self::Event;

    /// Record `event` on `stream`, or on the caller's current (forward)
    /// stream when `stream` is `None`.
    ///
    /// `None` must be the stream the forward writes KV on, so an event
    /// recorded there at submit time follows every forward already issued.
    /// A device-to-host copy waits on such an event before it reads, which
    /// is SGLang 297e54fd's D2H write fence (`cache_controller.py`
    /// `start_writing`, `write_fence_stream`): with overlap scheduling a
    /// finished request's last token may still be in flight. A backend whose
    /// forward runs on a stream other than the one `None` names must order
    /// it here itself.
    fn record(&self, event: &Self::Event, stream: Option<&Self::Stream>);
    /// Make `stream` (`None`: the current forward stream) wait on `event`.
    /// A device-side wait; no host synchronization.
    fn wait_event(&self, stream: Option<&Self::Stream>, event: &Self::Event);
    /// Whether all work captured by `event` has completed.
    fn query(&self, event: &Self::Event) -> bool;
    /// Block the host until `stream` drains.
    fn synchronize(&self, stream: &Self::Stream);
    /// Block the host until `event` completes.
    fn synchronize_event(&self, event: &Self::Event);
    /// Milliseconds between two completed timing events; `None` when the
    /// backend does not time events.
    fn elapsed_ms(&self, _start: &Self::Event, _finish: &Self::Event) -> Option<f32> {
        None
    }

    /// Per-pool index preparation on the transfer stream, after the start
    /// event (upstream `prepare_transfer_indices` and v2p translation).
    /// The default passes the controller's indices through unchanged.
    fn prepare_transfer(&self, _stream: &Self::Stream, transfer: L2Transfer) -> L2Transfer {
        transfer
    }

    /// Copy every layer of `transfer` from device to host on `stream`.
    fn backup_from_device_all_layer(
        &self,
        stream: &Self::Stream,
        transfer: &L2Transfer,
    ) -> Result<(), BackendError>;

    /// Copy local layer `layer` of `transfer` from host to device on `stream`.
    fn load_to_device_per_layer(
        &self,
        stream: &Self::Stream,
        transfer: &L2Transfer,
        layer: u32,
    ) -> Result<(), BackendError>;

    /// Layers the pool `pool` holds on the host (upstream `host_pool.layer_num`).
    fn host_layer_num(&self, pool: PoolName) -> u32;
}

/// The model's device KV allocator, as the controller needs it.
pub trait DeviceKvAllocator<B: L2Backend>: Send + Sync {
    /// Token slots for `n` tokens (a page multiple), or `None` if exhausted.
    fn alloc(&self, n: usize) -> Option<Tensor>;
    /// Give `indices` back. `available_size` must count them as soon as this
    /// returns, even when the model hands them to its pool later (a queue
    /// applied at its next step): an eviction walk frees node by node and
    /// stops once `available_size` reaches its target, so slots counted only
    /// later make it run on through every unlocked node of the tree.
    fn free(&self, indices: &Tensor);
    /// Token slots the next allocation could use (upstream `available_size`),
    /// including those freed since the model last refreshed its pool (see
    /// [`free`](Self::free)).
    fn available_size(&self) -> usize;
    /// Freed device pages must not be reused by new writes until `finish`
    /// completes (upstream `set_hicache_transfer_done_event`).
    fn set_transfer_done_event(&self, direction: TransferDirection, finish: &B::Event);

    /// The sliding-window side of the allocator, for models with a `Swa`
    /// tree component; `None` otherwise.
    fn swa_ops(&self) -> Option<&dyn SwaKvOps> {
        None
    }

    /// State snapshot slots, for a `State` tree component.
    fn state_ops(&self) -> Option<&dyn StateSlotOps> {
        None
    }
}

/// State snapshot slots (upstream `mamba_allocator` / `MambaPool`): one slot
/// holds one snapshot, across all its layers. The tree owns the slots of the
/// snapshots it caches; the backend copies a matched snapshot into its own
/// per-request state before reading it (upstream copy-on-write).
pub trait StateSlotOps: Send + Sync {
    /// `n` free slots, or `None` when fewer are free.
    fn alloc(&self, n: usize) -> Option<Tensor>;
    /// Give `slots` back; `available_size` counts them at once, as
    /// [`DeviceKvAllocator::free`] says.
    fn free(&self, slots: &Tensor);
    fn available_size(&self) -> usize;
}

/// Sliding-window KV allocation (upstream `SWATokenToKVPoolAllocator`): Full
/// and SWA slots are separate spaces joined by a full -> swa mapping. On an
/// allocator with SWA, `DeviceKvAllocator::free` of Full slots also frees
/// the SWA slots mapped to them (upstream `free_segment`), and
/// `available_size` is the Full side.
///
/// Every tensor here holds token slots in whole pages.
///
/// With a per-request SWA ring (`TreeComponent::Swa { request_ring: true }`)
/// there are no paged SWA slots, as upstream with `swa_req_ring`: the
/// mapping stays unwritten (`translate_full_to_swa` returns placeholder
/// slots of the same length), `set_` / `clear_full_to_swa_mapping` and
/// `free_swa` do nothing, the Full-only calls work on Full slots, and
/// `swa_available_size` is free request slots times the ring cost.
pub trait SwaKvOps: Send + Sync {
    /// SWA slots the next SWA allocation could use, counting the SWA slots
    /// freed so far at once (an SWA eviction walk stops on it, as
    /// [`DeviceKvAllocator::free`] says for the Full side).
    fn swa_available_size(&self) -> usize;
    /// SWA slots mapped to `full`, element for element
    /// (upstream `translate_swa_indices_for_transfer`).
    fn translate_full_to_swa(&self, full: &Tensor) -> Tensor;
    /// Map `full[i]` to `swa[i]`.
    fn set_full_to_swa_mapping(&self, full: &Tensor, swa: &Tensor);
    /// Unmap `full` without freeing either side.
    fn clear_full_to_swa_mapping(&self, full: &Tensor);
    /// Free the SWA peers of the Full slots `full` and clear their mapping;
    /// the Full slots stay allocated (upstream `free_swa` /
    /// `free_swa_segment`, `allocator/swa.py:492-551`). The argument is
    /// Full slots, as the tree passes them (`SwaComponent` device evictions,
    /// upstream `components/swa.py:693`) and as the out-of-window release
    /// does (upstream `common.py:111-118`). A Full slot with no peer is
    /// skipped. SWA slots that are not mapped (a host pool's fresh load-back
    /// destinations) are freed by the pool's own device hook instead.
    fn free_swa(&self, full: &Tensor);
    /// Allocate Full slots with no SWA side (upstream
    /// `full_attn_allocator.alloc`): load-back destinations, whose SWA side,
    /// when the window covers them, is loaded separately and mapped after.
    fn alloc_full_only(&self, n: usize) -> Option<Tensor>;
    /// Free Full slots only, leaving their SWA side alone (upstream
    /// `full_attn_allocator.free_segment`, `components/full.py:529-537`):
    /// the tree's Full device frees, whose SWA side is freed separately as
    /// SWA values, and nodes whose SWA is already a tombstone.
    ///
    /// Must not touch the full -> swa mapping: one eviction may free the
    /// Full side first and then pass the same Full slots to `free_swa`,
    /// which needs the mapping to find the SWA peers (upstream's Full
    /// allocator does not own the mapping either).
    fn free_full_only(&self, full: &Tensor);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransferDirection {
    /// Device to host (write / backup).
    Write,
    /// Host to device (load back).
    Load,
}
