//! Host tier (L2) of the cache: host slot bookkeeping, the device backend
//! abstraction, per-layer load-back events and the transfer controller.

pub mod backend;
pub mod controller;
/// In-memory stand-ins for a model's device backend, allocators and host
/// pages, for CPU tests of a model's cache wiring (feature `testing`).
#[cfg(any(test, feature = "testing"))]
#[path = "tests/fake.rs"]
pub mod fake;
pub mod host_alloc;
pub mod l2;
pub mod layer_done;

pub use backend::{
    BackendError, DeviceKvAllocator, L2Backend, L2Transfer, LayerMapper, StateSlotOps, SwaKvOps,
    TransferDirection,
};
pub use controller::{
    CacheOperation, ControllerError, DevicePoolHooks, HiCacheAck, HiCacheController,
    HostPoolEntry, HostPoolGroup, OpPoolTransfer, WritePolicy,
};
pub use host_alloc::{HostAllocError, HostPoolGeometry, HostSlotAllocator};
pub use l2::{L2TransferEngine, TransferCompletion};
pub use layer_done::{LayerDoneCounter, LayerLoadingEvent};
