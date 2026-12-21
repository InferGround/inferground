//! Owner-exclusive fixed buffers, adapted from SGLang DecodeInputBuffers.
//! Every lease retains the old scope's last-use fence before its slot is reusable.
use crate::{Error, Result};
use mimo26f_kernels::{DeviceBuf, Event, Stream};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Deref, DerefMut};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};

pub const BUDGET: usize = 32 << 20;

pub(crate) fn event_mode(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(Error::new("IG_MIMO26F_R4_WORKSPACE_EVENTS must be 0 or 1")),
    }
}

/// Only the frozen GPU-written roles may defer their scope-end host wait.
pub(crate) fn gpu_only_role(role: &str) -> bool {
    matches!(role, "h1" | "qa" | "q-resid" | "kva" | "kpass" | "q" | "h3"
        | "mlp-gate" | "mlp-up" | "mlp-act")
}

pub(crate) const EXTRA_OUTPUT_ROLES: [&str; 16] = [
    "payload", "scale", "rot-bf16", "kv-bf16", "idx-q", "idx-k", "idx-row", "idx-bf16",
    "idx-scores", "idx-mask", "expanded", "attn", "oa", "mlp-y", "router-weights", "router-indices",
];

fn output_events_mode(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false), Some("1") => Ok(true),
        _ => Err(Error::new("IG_MIMO26F_R4_WORKSPACE_OUTPUT_EVENTS must be 0 or 1")),
    }
}
pub(crate) fn output_events_requested() -> Result<bool> {
    match std::env::var("IG_MIMO26F_R4_WORKSPACE_OUTPUT_EVENTS") {
        Ok(value) => output_events_mode(Some(&value)),
        Err(std::env::VarError::NotPresent) => output_events_mode(None),
        Err(_) => Err(Error::new("IG_MIMO26F_R4_WORKSPACE_OUTPUT_EVENTS must be Unicode 0 or 1")),
    }
}
pub(crate) struct OutputAdmission {
    pub events: bool, pub parameters: bool, pub rope: bool, pub static_index: bool,
    pub fixed_head: bool, pub history: bool, pub short: bool, pub route: bool,
    pub rows: u32, pub max_tokens: u32,
}
pub(crate) fn admit_output_events(c: &OutputAdmission) -> Result<()> {
    if !(c.events && c.parameters && c.rope && c.static_index && c.fixed_head
        && c.history && c.short && c.route) || !matches!(c.rows, 3 | 32 | 64) || c.max_tokens != 128 {
        return Err(Error::new("output events require the complete qualified fixed-owner BF16 decode configuration"));
    }
    Ok(())
}

/// Drain while the engine and stream owners are still alive, including unwind.
pub(crate) fn with_drained_owner<T, R>(
    owner: &mut T,
    work: impl FnOnce(&mut T) -> Result<R>,
    drain: impl FnOnce(&mut T),
) -> Result<R> {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(owner)))
        .unwrap_or_else(|_| Err(Error::new("event-mode eager pass panicked")));
    drain(owner);
    result
}

pub fn budget(value: Option<&str>) -> Result<usize> {
    match value {
        None | Some("0") => Ok(0),
        Some("32") => Ok(BUDGET),
        _ => Err(Error::new("IG_MIMO26F_R3_WORKSPACE_MIB must be 0 or 32")),
    }
}

pub fn admitted_bytes(roles: &[(String, usize)], budget: usize) -> Result<usize> {
    if roles.is_empty() {
        return Err(Error::new("workspace requires named roles"));
    }
    let mut names = BTreeSet::new();
    let mut total = 0usize;
    for (name, bytes) in roles {
        if name.is_empty() || *bytes == 0 || !names.insert(name) {
            return Err(Error::new("workspace roles must be unique and nonempty"));
        }
        total = total
            .checked_add(*bytes)
            .ok_or_else(|| Error::new("workspace accounting overflow"))?;
        if total > budget {
            return Err(Error::new("workspace capacity exceeds its fixed budget"));
        }
    }
    Ok(total)
}

#[derive(Default)]
struct Counters {
    leases: AtomicU64,
    releases: AtomicU64,
    poisoned: AtomicBool,
    deferred_releases: AtomicU64,
    stream_waits: AtomicU64,
    host_reads: AtomicU64,
}

struct Slot {
    timings:Option<FenceTimings>,
    buffer: DeviceBuf,
    fence: Event,
    active: bool,
    pending: bool,
}

pub struct Workspace {
    device: i32,
    reserved: usize,
    budget: usize,
    slots: BTreeMap<String, Arc<Mutex<Slot>>>,
    counters: Arc<Counters>,
    events: bool,
    output_events: bool,
    fence_profile:bool,
    ordered: Option<(Arc<Mutex<Stream>>, usize)>,
    owner_thread: std::thread::ThreadId,
}

impl Workspace {
    pub(crate) fn ordered_enabled(&self) -> bool {
        self.ordered.is_some()
    }

    pub fn new(device: i32, roles: Vec<(String, usize)>) -> Result<Self> {
        Self::new_budgeted(device, roles, BUDGET)
    }

    /// Native roles can be reused after their reader has been submitted on the same stream.
    pub(crate) fn new_ordered(
        device: i32, roles: Vec<(String, usize)>, stream: Arc<Mutex<Stream>>,
    ) -> Result<Self> {
        let pointer = stream.lock().map_err(|_| Error::new("ordered stream lock poisoned"))?.as_raw() as usize;
        if pointer == 0 || mimo26f_kernels::is_stub_build()
            || mimo26f_kernels::host::CaptureGuard::active()
        {
            return Err(Error::new("ordered workspace requires an eager explicit CUDA stream"));
        }
        let mut workspace = Self::new(device, roles)?;
        if workspace.fence_profile {
            return Err(Error::new("ordered workspace refuses the legacy fence profiler"));
        }
        workspace.ordered = Some((stream, pointer));
        Ok(workspace)
    }

    /// Explicit matrix capacity; arbitrary caller budgets are not admitted.
    pub fn new_matrix(device: i32, rows: u32) -> Result<Self> {
        let table = crate::r4_prefill_workspace::RoleTable::matrix_bounded(
            crate::r4_prefill_workspace::Geometry::MIMO26F, rows, 128)?;
        Self::new_budgeted(device, table.roles, crate::r4_prefill_workspace::MATRIX_BUDGET)
    }

    fn new_budgeted(device: i32, roles: Vec<(String, usize)>, budget: usize) -> Result<Self> {
        let fence_profile=fence_profile_mode(std::env::var("IG_MIMO26F_R4_WORKSPACE_FENCE_PROFILE").ok().as_deref())?;
        let reserved = admitted_bytes(&roles, budget)?;
        if mimo26f_kernels::host::current_device_index() != device {
            return Err(Error::new("workspace construction device mismatch"));
        }
        let mut slots = BTreeMap::new();
        for (role, bytes) in roles {
            slots.insert(
                role,
                Arc::new(Mutex::new(Slot {
                    timings:fence_profile.then(FenceTimings::default),
                    buffer: DeviceBuf::alloc(bytes).map_err(|e| Error::new(e.to_string()))?,
                    fence: Event::new_disable_timing().map_err(|e| Error::new(e.to_string()))?,
                    active: false,
                    pending: false,
                })),
            );
        }
        Ok(Self {
            device,
            reserved,
            budget,
            slots,
            counters: Arc::new(Counters::default()),
            events: false,
            output_events: false,
            fence_profile,
            ordered: None,
            owner_thread: std::thread::current().id(),
        })
    }

    /// Called only during fresh fixed-owner construction, before any lease.
    pub fn enable_events(&mut self) -> Result<()> {
        if self.events || self.ordered.is_some() || self.counters.leases.load(Ordering::Relaxed) != 0
            || self.counters.poisoned.load(Ordering::Acquire)
            || self.owner_thread != std::thread::current().id()
            || mimo26f_kernels::host::current_device_index() != self.device
            || mimo26f_kernels::is_stub_build()
            || mimo26f_kernels::host::CaptureGuard::active()
        {
            return Err(Error::new("workspace events require a fresh real-CUDA eager owner"));
        }
        self.events = true;
        Ok(())
    }

    /// Called only after the original event mode, before any physical slot is leased.
    pub(crate) fn enable_output_events(&mut self) -> Result<()> {
        if !self.events || self.output_events || self.counters.leases.load(Ordering::Relaxed) != 0
            || self.counters.poisoned.load(Ordering::Acquire)
            || self.owner_thread != std::thread::current().id()
            || mimo26f_kernels::host::current_device_index() != self.device
            || mimo26f_kernels::is_stub_build() || mimo26f_kernels::host::CaptureGuard::active() {
            return Err(Error::new("output events require a fresh real event-mode owner"));
        }
        self.output_events = true;
        Ok(())
    }
    fn deferred_role(&self, role: &str) -> bool {
        self.events && (gpu_only_role(role) || (self.output_events && EXTRA_OUTPUT_ROLES.contains(&role)))
    }
    pub fn events_enabled(&self) -> bool { self.events }

    pub fn lease<'s>(&self, role: &str, bytes: usize, stream: &'s Stream) -> Result<Buffer<'s>> {
        let result = (|| {
            if self.counters.poisoned.load(Ordering::Acquire)
                || mimo26f_kernels::host::current_device_index() != self.device
            {
                return Err(Error::new("workspace device mismatch or poisoned owner"));
            }
            if self.events && (self.owner_thread != std::thread::current().id()
                || mimo26f_kernels::host::CaptureGuard::active()
                || stream.is_capturing().map_err(|e| Error::new(e.to_string()))?)
            {
                return Err(Error::new("workspace events refuse foreign threads or capture"));
            }
            let owner = self
                .slots
                .get(role)
                .ok_or_else(|| Error::new(format!("unknown workspace role {role}")))?;
            let mut slot = owner
                .lock()
                .map_err(|_| Error::new("workspace slot lock poisoned"))?;
            if slot.active || bytes == 0 || bytes > slot.buffer.bytes() {
                return Err(Error::new(format!(
                    "workspace active lease or extent refused: {role}"
                )));
            }
            let release = if let Some((_, pointer)) = &self.ordered {
                if self.owner_thread != std::thread::current().id() || stream.as_raw() as usize != *pointer {
                    return Err(Error::new("ordered workspace refuses a different thread or stream"));
                }
                Release::Ordered
            } else if self.deferred_role(role) {
                Release::Event
            } else {
                Release::Fence
            };
            if slot.pending {
                if release != Release::Event {
                    return Err(Error::new("pending role lost its GPU-only policy"));
                }
                slot.fence.wait_on(stream).map_err(|e| Error::new(e.to_string()))?;
                self.counters.stream_waits.fetch_add(1, Ordering::Relaxed);
            }
            let view = DeviceBuf::from_dev_ptr(slot.buffer.ptr().cast_mut(), bytes);
            slot.active = true;
            if let Some(timings)=slot.timings.as_mut(){timings.leases+=1;}
            self.counters.leases.fetch_add(1, Ordering::Relaxed);
            Ok(Buffer {
                view,
                lease: Some((
                    Arc::clone(owner),
                    Arc::clone(&self.counters),
                    stream,
                    self.device,
                    release,
                    self.owner_thread,
                )),
            })
        })();
        if result.is_err() {
            self.counters.poisoned.store(true, Ordering::Release);
        }
        result
    }

    pub fn metrics(&self) -> serde_json::Value {
        let mut value = serde_json::json!({"budget_bytes": self.budget, "reserved_bytes": self.reserved,
            "allocations": self.slots.len(), "leases": self.counters.leases.load(Ordering::Relaxed),
            "fenced_releases": self.counters.releases.load(Ordering::Relaxed),
            "poisoned": self.counters.poisoned.load(Ordering::Acquire),
            "device": self.device, "policy": "fixed distinct roles; scope-end compute-stream fence"});
        if self.ordered.is_some() {
            value["policy"] = serde_json::json!("same explicit CUDA stream, drained before owner retirement");
            value["ordered_releases"] = value["fenced_releases"].clone();
            value["fenced_releases"] = serde_json::json!(0);
        }
        if self.events {
            value["policy"] = serde_json::json!("fixed roles; audited GPU-only last-reader events; original host fences elsewhere");
            value["event_reuse"] = serde_json::json!({"enabled": true,
                "deferred_releases": self.counters.deferred_releases.load(Ordering::Relaxed),
                "stream_waits": self.counters.stream_waits.load(Ordering::Relaxed),
                "host_reads": self.counters.host_reads.load(Ordering::Relaxed),
                "extra_device_bytes": 0, "gpu_only_roles": if self.output_events {26} else {10}});
        }
        if self.output_events {
            value["event_reuse"]["extended_output_events"] = serde_json::json!(true);
            value["event_reuse"]["original_gpu_only_roles"] = serde_json::json!(10);
        }
        if self.fence_profile {
            let mut records=Vec::new();
            for (role,owner) in &self.slots {
                let slot=owner.lock().expect("workspace profile slot lock poisoned");
                if let Some(t)=&slot.timings {
                    if t.leases>0 {
                        records.push(serde_json::json!({"role":role,"leases":t.leases,"event_records":t.event_records,
                            "host_waits":t.host_waits,"event_record_ns":t.event_record_ns,"host_wait_ns":t.host_wait_ns,
                            "deferred_policy":self.deferred_role(role),"active":slot.active}));
                    }
                }
            }
            value["host_fence_profile"]=serde_json::json!({"enabled":true,"gpu_api_calls_added":0,
                "wall_time_includes_gpu_work":true,"performance_eligible":false,"roles":records});
        }
        value
    }
}

// Reserved byte backing follows TRT Buffers; this adapter owns the actual workspace Slot.
pub(crate) struct ReservedRole {
    slot: Arc<Mutex<Slot>>,
    stream: Arc<Mutex<Stream>>,
    device: i32,
    context: usize,
    thread: std::thread::ThreadId,
    pointer: usize,
    bytes: usize,
    stream_pointer: usize,
}

fn retained_error(error: mimo26f_kernels::Error) -> Error { Error::new(error.to_string()) }
fn retained_abort(what: &str) -> ! {
    eprintln!("retained role {what}; aborting with actual owners alive");
    std::process::abort()
}

impl Workspace {
    pub(crate) fn claim_attention_keys(&self,stream:Arc<Mutex<Stream>>) -> Result<ReservedRole> {
        if mimo26f_kernels::is_stub_build() || !self.events
            || self.owner_thread!=std::thread::current().id()
            || self.counters.poisoned.load(Ordering::Acquire)
            || self.counters.leases.load(Ordering::Relaxed)!=0
            || mimo26f_kernels::CaptureGuard::active()
            || mimo26f_kernels::host::current_device_index()!=self.device {
            return Err(Error::new("reserved keys require a fresh real event-mode owner"));
        }
        let stream_pointer={
            let guard=stream.lock().map_err(|_|Error::new("reserved stream is poisoned"))?;
            if guard.as_raw().is_null() || guard.is_capturing().map_err(retained_error)? {
                return Err(Error::new("reserved keys require a real eager stream"));
            }
            guard.as_raw() as usize
        };
        let context=mimo26f_kernels::host::driver_context_identity().map_err(retained_error)?;
        let owner=self.slots.get("keys").ok_or_else(||Error::new("original keys role is absent"))?;
        let mut slot=owner.lock().map_err(|_|Error::new("original keys role is poisoned"))?;
        let pointer=slot.buffer.ptr() as usize;
        if slot.active || slot.pending || slot.buffer.device()!=self.device
            || !slot.buffer.owns_device_storage() || slot.buffer.is_pinned()
            || slot.buffer.bytes()!=8<<20 || pointer==0 || pointer%256!=0 || context==0 {
            return Err(Error::new("reserved keys ownership, alignment or exact extent refused"));
        }
        slot.active=true;
        Ok(ReservedRole{slot:Arc::clone(owner),stream,device:self.device,context,
            thread:self.owner_thread,pointer,bytes:8<<20,stream_pointer})
    }
}

impl ReservedRole {
    pub(crate) fn check(&self,stream:&Stream)->Result<()> {
        if self.thread!=std::thread::current().id() {
            return Err(Error::new("retained role refuses a foreign thread"));
        }
        if mimo26f_kernels::CaptureGuard::active() || stream.as_raw() as usize!=self.stream_pointer
            || mimo26f_kernels::host::current_device_index()!=self.device
            || mimo26f_kernels::host::driver_context_identity().map_err(retained_error)?!=self.context
            || stream.is_capturing().map_err(retained_error)? {
            return Err(Error::new("retained role context, device or physical stream changed"));
        }
        Ok(())
    }
    pub(crate) fn device(&self)->i32 {self.device}
    pub(crate) fn bytes(&self)->usize {self.bytes}
    pub(crate) fn on_owner_thread(&self)->bool {self.thread==std::thread::current().id()}
    pub(crate) fn span(&self,offset:usize,bytes:usize)->Result<*mut std::ffi::c_void> {
        if bytes==0 || offset.checked_add(bytes).is_none_or(|n|n>self.bytes) {
            return Err(Error::new("retained role view exceeds its actual allocation"));
        }
        Ok(self.pointer.checked_add(offset).ok_or_else(||Error::new("retained pointer offset overflow"))? as *mut std::ffi::c_void)
    }
    pub(crate) fn wait(&self,stream:&Stream)->Result<()> {
        self.check(stream)?;
        let slot=self.slot.lock().map_err(|_|Error::new("retained reader owner poisoned"))?;
        slot.fence.wait_on(stream).map_err(retained_error)
    }
    pub(crate) fn record(&self,stream:&Stream)->Result<()> {
        self.check(stream)?;
        let slot=self.slot.lock().map_err(|_|Error::new("retained reader owner poisoned"))?;
        slot.fence.record(stream).map_err(retained_error)
    }
    pub(crate) fn write_cold(&self,bytes:&[u8])->Result<()> {
        if bytes.len()!=self.bytes || self.thread!=std::thread::current().id() {
            return Err(Error::new("cold retained bytes require the complete actual owner extent"));
        }
        let mut slot=self.slot.lock().map_err(|_|Error::new("cold retained owner poisoned"))?;
        if !slot.active || slot.buffer.ptr() as usize!=self.pointer || slot.buffer.bytes()!=self.bytes {
            return Err(Error::new("retained physical allocation identity changed"));
        }
        if slot.buffer.write(0,bytes).is_err() {retained_abort("cold upload completion unknown");}
        Ok(())
    }
    #[cfg(all(test,target_os="linux"))]
    pub(crate) fn qualification_pending(&self,stream:&Stream)->Result<bool> {
        self.check(stream)?;
        let slot=self.slot.lock().map_err(|_|Error::new("qualification slot poisoned"))?;
        Ok(!slot.fence.query().map_err(retained_error)?)
    }
    #[cfg(all(test,target_os="linux"))]
    pub(crate) fn qualification_image(&self,stream:&Stream)->Result<Vec<u8>> {
        self.check(stream)?;
        let slot=self.slot.lock().map_err(|_|Error::new("qualification slot poisoned"))?;
        if slot.fence.record(stream).and_then(|_|slot.fence.sync()).is_err() {retained_abort("qualification drain completion unknown");}
        let mut image=vec![0;self.bytes];
        if slot.buffer.read(0,&mut image).is_err() {retained_abort("qualification full read completion unknown");}
        Ok(image)
    }
    pub(crate) fn metrics(&self)->serde_json::Value {
        let slot=self.slot.lock().unwrap_or_else(|_|retained_abort("metadata owner poisoned"));
        serde_json::json!({"role":"keys","bytes":self.bytes,"device":self.device,
            "source_owned":slot.buffer.owns_device_storage(),"active":slot.active,
            "pointer_unchanged":slot.buffer.ptr() as usize==self.pointer,
            "actual_backing_strong_owners":Arc::strong_count(&self.slot),
            "actual_stream_strong_owners":Arc::strong_count(&self.stream),"context_bound":self.context!=0})
    }
}

impl Drop for ReservedRole {
    fn drop(&mut self) {
        if self.thread!=std::thread::current().id() || mimo26f_kernels::CaptureGuard::active()
            || mimo26f_kernels::set_device(self.device).is_err()
            || mimo26f_kernels::host::driver_context_identity().ok()!=Some(self.context) {
            retained_abort("retirement owner/context unknown");
        }
        // A panic may poison this lock after the caller's guard unwinds. The real
        // object is still retained; identity and a successful final drain remain mandatory.
        let stream=self.stream.lock().unwrap_or_else(|poison|poison.into_inner());
        let mut slot=self.slot.lock().unwrap_or_else(|_|retained_abort("retirement slot poisoned"));
        if stream.as_raw() as usize!=self.stream_pointer || !slot.active
            || slot.buffer.ptr() as usize!=self.pointer || slot.buffer.bytes()!=self.bytes
            || !slot.buffer.owns_device_storage() {
            retained_abort("retirement physical allocation changed");
        }
        if slot.fence.record(&stream).and_then(|_|slot.fence.sync()).is_err() {
            retained_abort("final real-stream completion unknown");
        }
        slot.pending=false;slot.active=false;
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        if let Some((owner, pointer)) = &self.ordered {
            let stream = owner.lock().unwrap_or_else(|poison| poison.into_inner());
            if self.owner_thread != std::thread::current().id()
                || mimo26f_kernels::host::current_device_index() != self.device
                || stream.as_raw() as usize != *pointer
                || self.slots.values().any(|slot| slot.lock().map_or(true, |role| role.active))
                || crate::forward_device::sync_kernel_writes(&stream, "ordered workspace retirement").is_err()
            {
                retained_abort("ordered workspace completion or owner is unknown");
            }
            return;
        }
        if !self.events { return; }
        let outcome = (|| {
            if self.owner_thread != std::thread::current().id()
                || mimo26f_kernels::host::current_device_index() != self.device {
                return Err(Error::new("workspace destruction owner mismatch"));
            }
            for owner in self.slots.values() {
                let mut slot = owner.lock().map_err(|_| Error::new("workspace destruction lock poisoned"))?;
                if slot.active { return Err(Error::new("workspace destruction with an active lease")); }
                if slot.pending {
                    slot.fence.sync().map_err(|e| Error::new(e.to_string()))?;
                    slot.pending = false;
                }
            }
            Ok(())
        })();
        if let Err(error) = outcome {
            eprintln!("workspace drain failed: {error}; aborting with all slot owners alive");
            std::process::abort();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Release {
    Fence,
    Event,
    Ordered,
}

type Lease<'s> = (Arc<Mutex<Slot>>, Arc<Counters>, &'s Stream, i32, Release, std::thread::ThreadId);

pub struct Buffer<'s> {
    view: DeviceBuf,
    lease: Option<Lease<'s>>,
}

impl<'s> Buffer<'s> {
    pub fn owned(view: DeviceBuf) -> Self {
        Self { view, lease: None }
    }

    fn drain_for_host(&self) {
        if let Some((_, counters, stream, device, Release::Event | Release::Ordered, thread)) = &self.lease {
            if mimo26f_kernels::host::current_device_index() != *device
                || std::thread::current().id() != *thread
                || crate::forward_device::sync_kernel_writes(stream, "GPU-only role host read").is_err() {
                eprintln!("role host-read completion unknown; aborting with owners alive");
                std::process::abort();
            }
            counters.host_reads.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The audited GPU-only roles never accept a PTDS host write.
    pub fn write(&mut self, off: usize, bytes: &[u8]) -> mimo26f_kernels::Result<()> {
        if matches!(&self.lease, Some((_, _, _, _, Release::Event | Release::Ordered, _))) {
            return Err(mimo26f_kernels::Error("GPU-only workspace role refuses host write"));
        }
        self.view.write(off, bytes)
    }

    pub fn read(&self, off: usize, out: &mut [u8]) -> mimo26f_kernels::Result<()> {
        self.drain_for_host();
        let result = self.view.read(off, out);
        if matches!(&self.lease, Some((_, _, _, _, Release::Event | Release::Ordered, _))) && result.is_err() {
            eprintln!("role host-copy completion unknown; aborting with owners alive");
            std::process::abort();
        }
        result
    }

    pub fn read_f32(&self, count: usize) -> mimo26f_kernels::Result<Vec<f32>> {
        self.read_f32_at(0, count)
    }

    pub fn read_f32_at(&self, offset: usize, count: usize) -> mimo26f_kernels::Result<Vec<f32>> {
        let mut bytes = vec![0u8; count.checked_mul(4).expect("host read extent overflow")];
        self.read(offset.checked_mul(4).expect("host read offset overflow"), &mut bytes)?;
        Ok(bytes.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect())
    }
}

impl Deref for Buffer<'_> {
    type Target = DeviceBuf;
    fn deref(&self) -> &DeviceBuf {
        &self.view
    }
}
impl DerefMut for Buffer<'_> {
    fn deref_mut(&mut self) -> &mut DeviceBuf {
        &mut self.view
    }
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        if let Some((owner, counters, stream, device, release, thread)) = &self.lease {
            let outcome = (|| {
                if mimo26f_kernels::host::current_device_index() != *device {
                    return Err(Error::new("workspace release on foreign device"));
                }
                let mut slot = owner
                    .lock()
                    .map_err(|_| Error::new("workspace release lock poisoned"))?;
                if *release == Release::Event {
                    if std::thread::current().id() != *thread
                        || mimo26f_kernels::host::CaptureGuard::active()
                        || stream.is_capturing().map_err(|e| Error::new(e.to_string()))? {
                        return Err(Error::new("deferred release on foreign thread or capture"));
                    }
                    record_last_reader(&mut slot,stream,true)?;
                    slot.pending = true;
                    counters.deferred_releases.fetch_add(1, Ordering::Relaxed);
                } else if *release == Release::Fence {
                    record_last_reader(&mut slot,stream,false)?;
                } else if std::thread::current().id() != *thread {
                    return Err(Error::new("ordered role released on a different thread"));
                }
                slot.active = false;
                counters.releases.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })();
            if let Err(error) = outcome {
                counters.poisoned.store(true, Ordering::Release);
                eprintln!("workspace last-use fence failed: {error}; aborting to protect live GPU storage");
                std::process::abort();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_policy_is_explicit_and_never_matches_host_written_roles() {
        assert!(!event_mode(None).unwrap());
        assert!(!event_mode(Some("0")).unwrap());
        assert!(event_mode(Some("1")).unwrap());
        for value in ["", "true", "2", "-1", "+1"] { assert!(event_mode(Some(value)).is_err()); }
        for role in ["h1", "qa", "q-resid", "kva", "kpass", "q", "h3", "mlp-gate", "mlp-up", "mlp-act"] {
            assert!(gpu_only_role(role));
        }
        for role in ["", "h10", "batch-hidden", "mlp-y", "router-indices", "router-weights", "idx-rope-cos", "mla-rope-sin", "history-latent-0", "history-roped-1", "indexer-cache-row", "scale", "payload"] {
            assert!(!gpu_only_role(role));
        }
    }

    #[test]
    fn actual_owner_wrapper_drains_success_error_and_panic_before_return() {
        for outcome in 0..3 {
            let mut owner = Vec::new();
            let result = with_drained_owner(&mut owner, |events| {
                events.push("work");
                match outcome {
                    0 => Ok(7),
                    1 => Err(Error::new("original work failure")),
                    _ => panic!("injected work panic"),
                }
            }, |events| { assert_eq!(events.as_slice(), ["work"]); events.push("drain"); });
            owner.push("return");
            assert_eq!(owner, ["work", "drain", "return"]);
            if outcome == 0 { assert_eq!(result.unwrap(), 7); }
            else if outcome == 1 { assert_eq!(result.unwrap_err().message(), "original work failure"); }
            else { assert_eq!(result.unwrap_err().message(), "event-mode eager pass panicked"); }
        }
    }

    #[test]
    fn geometry_refuses_duplicates_overflow_zero_and_budget_excess() {
        let roles = |items: &[(&str, usize)]| {
            items
                .iter()
                .map(|(n, b)| (n.to_string(), *b))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            admitted_bytes(&roles(&[("a", 8), ("b", 16)]), 24).unwrap(),
            24
        );
        for invalid in [
            roles(&[("a", 0)]),
            roles(&[("", 8)]),
            roles(&[("a", 8), ("a", 8)]),
            roles(&[("a", usize::MAX), ("b", 1)]),
        ] {
            assert!(admitted_bytes(&invalid, usize::MAX).is_err());
        }
        assert!(admitted_bytes(&roles(&[("a", 25)]), 24).is_err());
        assert_eq!(budget(None).unwrap(), 0);
        assert_eq!(budget(Some("32")).unwrap(), BUDGET);
        for invalid in ["1", "64", "-1", "+32", "true"] {
            assert!(budget(Some(invalid)).is_err());
        }
    }
}

#[cfg(all(test, target_os = "linux", mimo26f_internal))]
#[path = "r4_workspace_events_qualification.rs"]
mod qualification;

#[derive(Default)]
struct FenceTimings {
    leases:u64,event_records:u64,host_waits:u64,event_record_ns:u64,host_wait_ns:u64,
}
fn fence_profile_mode(value:Option<&str>)->Result<bool> {
    match value {
        None|Some("0")=>Ok(false),Some("1")=>Ok(true),
        _=>Err(Error::new("IG_MIMO26F_R4_WORKSPACE_FENCE_PROFILE must be 0 or 1")),
    }
}
fn record_last_reader(slot:&mut Slot,stream:&Stream,deferred:bool)->Result<()> {
    // Keep the exact original API order and number of calls. Wall time includes
    // GPU completion and scheduling; it is not a predicted removable CPU cost.
    let started=slot.timings.as_ref().map(|_|std::time::Instant::now());
    slot.fence.record(stream).map_err(|e|Error::new(e.to_string()))?;
    if let (Some(started),Some(timings))=(started,slot.timings.as_mut()) {
        timings.event_records+=1;
        timings.event_record_ns=timings.event_record_ns.saturating_add(started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64);
    }
    if !deferred {
        let started=slot.timings.as_ref().map(|_|std::time::Instant::now());
        slot.fence.sync().map_err(|e|Error::new(e.to_string()))?;
        if let (Some(started),Some(timings))=(started,slot.timings.as_mut()) {
            timings.host_waits+=1;
            timings.host_wait_ns=timings.host_wait_ns.saturating_add(started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64);
        }
    }
    Ok(())
}

#[cfg(test)]
mod fence_profile_admission_tests {
    #[test]
    fn observation_flag_is_explicit_and_does_not_enable_event_reuse() {
        assert!(!super::fence_profile_mode(None).unwrap());
        assert!(!super::fence_profile_mode(Some("0")).unwrap());
        assert!(super::fence_profile_mode(Some("1")).unwrap());
        for value in ["", "true", "2", "-1", "+1"] {
            assert!(super::fence_profile_mode(Some(value)).is_err());
        }
        assert!(!super::event_mode(None).unwrap());
    }
}

#[cfg(test)]
mod output_event_tests {
    use super::*;
    fn cold() -> OutputAdmission {OutputAdmission {events:true,parameters:true,rope:true,static_index:true,
        fixed_head:true,history:true,short:true,route:true,rows:3,max_tokens:128}}
    #[test]
    fn opt_in_and_all_cold_dependencies_are_explicit() {
        assert!(!output_events_mode(None).unwrap());assert!(!output_events_mode(Some("0")).unwrap());
        assert!(output_events_mode(Some("1")).unwrap());
        for value in ["", "true", "2", "-1", "+1", " 1", "1 "] {assert!(output_events_mode(Some(value)).is_err());}
        for rows in [3,32,64] {let mut c=cold();c.rows=rows;admit_output_events(&c).unwrap();}
        for i in 0..10 {
            let mut c=cold();match i {0=>c.events=false,1=>c.parameters=false,2=>c.rope=false,
                3=>c.static_index=false,4=>c.fixed_head=false,5=>c.history=false,6=>c.short=false,
                7=>c.route=false,8=>c.rows=1,_=>c.max_tokens=129};
            assert!(admit_output_events(&c).is_err());
        }
    }
    #[test]
    fn the_new_set_is_exact_and_never_matches_host_metadata_or_reserved_frames() {
        let names: BTreeSet<_>=EXTRA_OUTPUT_ROLES.into_iter().collect();assert_eq!(names.len(),16);
        for name in names {assert!(!gpu_only_role(name));}
        for name in ["host-meta","keys","values","indexer-rows","indexer-cache-row",
            "mla-rope-cos","mla-rope-sin","idx-rope-cos","idx-rope-sin","history-pass-0",
            "history-scale-1","history-rot-127","router-weights-extra",""] {
            assert!(!EXTRA_OUTPUT_ROLES.contains(&name));
        }
    }
}
#[cfg(all(test, target_os = "linux", mimo26f_internal))]
#[path = "r4_workspace_output_events_qualification.rs"]
mod output_qualification;

// The new graph family claims the previously unused original values allocation.
// This wrapper owns the actual ReservedRole, Slot, allocation and compute stream.
pub(crate) struct LayerGraphValues { backing: ReservedRole }
impl Workspace {
    pub(crate) fn claim_layer_graph_values(&self,stream:Arc<Mutex<Stream>>,history:bool,capacity:u32) -> Result<LayerGraphValues> {
        if !history || capacity!=128 || mimo26f_kernels::is_stub_build() || !self.events
            || self.owner_thread!=std::thread::current().id()
            || self.counters.poisoned.load(Ordering::Acquire)
            || self.counters.leases.load(Ordering::Relaxed)!=0
            || mimo26f_kernels::CaptureGuard::active()
            || mimo26f_kernels::host::current_device_index()!=self.device {
            return Err(Error::new("reserved values require a fresh real event-mode owner"));
        }
        let stream_pointer={
            let guard=stream.lock().map_err(|_|Error::new("reserved stream is poisoned"))?;
            if guard.as_raw().is_null() || guard.is_capturing().map_err(retained_error)? {
                return Err(Error::new("reserved values require a real eager stream"));
            }
            guard.as_raw() as usize
        };
        let context=mimo26f_kernels::host::driver_context_identity().map_err(retained_error)?;
        let owner=self.slots.get("values").ok_or_else(||Error::new("original values role is absent"))?;
        let mut slot=owner.lock().map_err(|_|Error::new("original values role is poisoned"))?;
        let pointer=slot.buffer.ptr() as usize;
        if slot.active || slot.pending || slot.buffer.device()!=self.device
            || !slot.buffer.owns_device_storage() || slot.buffer.is_pinned()
            || slot.buffer.bytes()!=8<<20 || pointer==0 || pointer%256!=0 || context==0 {
            return Err(Error::new("reserved values ownership, alignment or exact extent refused"));
        }
        slot.active=true;
        Ok(LayerGraphValues{backing:ReservedRole{slot:Arc::clone(owner),stream,device:self.device,context,
            thread:self.owner_thread,pointer,bytes:8<<20,stream_pointer}})
    }
}
impl LayerGraphValues {
    pub(crate) fn check(&self,stream:&Stream)->Result<()> {self.backing.check(stream)}
    pub(crate) fn bytes(&self)->usize {self.backing.bytes()}
    pub(crate) fn device(&self)->i32 {self.backing.device()}
    pub(crate) fn on_owner_thread(&self)->bool {self.backing.on_owner_thread()}
    pub(crate) fn span(&self,offset:usize,bytes:usize)->Result<*mut std::ffi::c_void> {self.backing.span(offset,bytes)}
    pub(crate) fn record(&self,stream:&Stream)->Result<()> {self.backing.record(stream)}
    pub(crate) fn wait(&self,stream:&Stream)->Result<()> {self.backing.wait(stream)}
    pub(crate) fn write_cold(&self,bytes:&[u8])->Result<()> {self.backing.write_cold(bytes)}
    /// The graph family retains this complete actual backing until native users retire.
    pub(crate) fn borrowed_event(&self,stream:&Stream)->Result<*mut std::ffi::c_void> {
        self.check(stream)?;
        let slot=self.backing.slot.lock().map_err(|_|Error::new("layer graph reader owner poisoned"))?;
        if !slot.active || slot.buffer.ptr() as usize!=self.backing.pointer || slot.buffer.bytes()!=self.bytes() {
            return Err(Error::new("layer graph actual event parent changed"));
        }
        Ok(unsafe{slot.fence.as_raw_borrowed()})
    }
    pub(crate) fn metrics(&self)->serde_json::Value {
        let slot=self.backing.slot.lock().unwrap_or_else(|_|retained_abort("layer graph backing poisoned"));
        serde_json::json!({"role":"values","bytes":self.bytes(),"device":self.device(),
            "source_owned":slot.buffer.owns_device_storage(),"active":slot.active,
            "pointer_unchanged":slot.buffer.ptr() as usize==self.backing.pointer,
            "actual_backing_strong_owners":Arc::strong_count(&self.backing.slot),
            "actual_stream_strong_owners":Arc::strong_count(&self.backing.stream),
            "context_bound":self.backing.context!=0,"new_standalone_device_bytes":0,"new_events":0})
    }
    #[cfg(all(test,target_os="linux"))]
    pub(crate) fn qualification_pending(&self,stream:&Stream)->Result<bool> {self.backing.qualification_pending(stream)}
    #[cfg(all(test,target_os="linux"))]
    pub(crate) fn qualification_image(&self,stream:&Stream)->Result<Vec<u8>> {self.backing.qualification_image(stream)}
}
