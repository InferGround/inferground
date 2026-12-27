//! The host-memory (L2) tier of the rank's prefix cache: the cache framework's
//! `L2Backend` over whole cache pages and snapshot slots.
//!
//! The tree has two pools on the host, both sized at start-up from the rank's
//! share of `--kv-host-cache-size`:
//! - `PoolName::Kv`: one host page per 128-token cache page, holding the page's
//!   bytes of both device pools (the KV source layers' main KV and the indexer
//!   layers' index K; they always move together, so one host page carries both);
//! - `PoolName::Mamba`: one host slot per snapshot (the producer layers' SWA rings
//!   and the ratio-2 compressor rows, `cache_spec::swa_snapshot_bytes`).
//!
//! A transfer is a list of `(device, host)` pairs of one pool (pages for `Kv`,
//! slots for `Mamba`); a [`PageCopier`] copies them. The engine's copier
//! ([`EngineCopier`]) issues every copy on the stream the engine's install and
//! capture copies run on, so stream order alone puts a backup after the capture
//! that wrote the page and an install after the load-back that filled it; events
//! only tell when a copy finished. The tests and the CPU mock copy in memory
//! ([`MemoryCopier`]).
//!
//! Every transfer moves whole pages of every layer at once: the host pools have
//! one layer each and the controller runs with one transfer layer, so a
//! load-back completes as one unit and the forward waits for all of it.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use inferground_cache::hicache::{BackendError, L2Backend, L2Transfer};
use inferground_cache::radix::tensor::Tensor;
use inferground_cache::spec::PoolName;

use crate::cache_spec::swa_snapshot_bytes;
use crate::geometry::PAGE_TOKENS;
use crate::prefix_cache::PAGES_PER_STATE_SLOT;

const PAGE: u32 = PAGE_TOKENS;

/// The device side of host-tier copies: streams, events and whole-page copies.
pub trait PageCopier: Send + Sync + 'static {
    type Stream: Send + Sync;
    type Event: Send + Sync;
    fn new_stream(&self) -> Self::Stream;
    fn new_event(&self, enable_timing: bool) -> Self::Event;
    /// `None`: the engine's model stream.
    fn record(&self, event: &Self::Event, stream: Option<&Self::Stream>);
    fn wait_event(&self, stream: Option<&Self::Stream>, event: &Self::Event);
    fn query(&self, event: &Self::Event) -> bool;
    fn synchronize(&self, stream: &Self::Stream);
    fn synchronize_event(&self, event: &Self::Event);
    /// Copy `pairs[i] = (device, host)` on `stream`, device to host when `to_host`:
    /// cache pages for `PoolName::Kv`, snapshot slots for `PoolName::Mamba`.
    fn copy(&self, stream: &Self::Stream, to_host: bool, pool: PoolName, pairs: &[(u32, u32)]) -> Result<(), String>;
}

/// A copier's stream or event behind one type, so the cache has one backend type
/// whatever copies its pages ([`AnyCopier`]).
pub struct Opaque(Box<dyn std::any::Any + Send + Sync>);

impl Opaque {
    fn of<T: Send + Sync + 'static>(value: T) -> Self {
        Self(Box::new(value))
    }
    fn get<T: 'static>(&self) -> &T {
        self.0.downcast_ref::<T>().expect("a stream or event of another page copier")
    }
}

trait ErasedCopier: Send + Sync {
    fn new_stream(&self) -> Opaque;
    fn new_event(&self, enable_timing: bool) -> Opaque;
    fn record(&self, event: &Opaque, stream: Option<&Opaque>);
    fn wait_event(&self, stream: Option<&Opaque>, event: &Opaque);
    fn query(&self, event: &Opaque) -> bool;
    fn synchronize(&self, stream: &Opaque);
    fn synchronize_event(&self, event: &Opaque);
    fn copy(&self, stream: &Opaque, to_host: bool, pool: PoolName, pairs: &[(u32, u32)]) -> Result<(), String>;
}

impl<C: PageCopier> ErasedCopier for C
where
    C::Stream: 'static,
    C::Event: 'static,
{
    fn new_stream(&self) -> Opaque {
        Opaque::of(PageCopier::new_stream(self))
    }
    fn new_event(&self, enable_timing: bool) -> Opaque {
        Opaque::of(PageCopier::new_event(self, enable_timing))
    }
    fn record(&self, event: &Opaque, stream: Option<&Opaque>) {
        PageCopier::record(self, event.get(), stream.map(Opaque::get))
    }
    fn wait_event(&self, stream: Option<&Opaque>, event: &Opaque) {
        PageCopier::wait_event(self, stream.map(Opaque::get), event.get())
    }
    fn query(&self, event: &Opaque) -> bool {
        PageCopier::query(self, event.get())
    }
    fn synchronize(&self, stream: &Opaque) {
        PageCopier::synchronize(self, stream.get())
    }
    fn synchronize_event(&self, event: &Opaque) {
        PageCopier::synchronize_event(self, event.get())
    }
    fn copy(&self, stream: &Opaque, to_host: bool, pool: PoolName, pairs: &[(u32, u32)]) -> Result<(), String> {
        PageCopier::copy(self, stream.get(), to_host, pool, pairs)
    }
}

/// Any [`PageCopier`] as one type.
pub struct AnyCopier(Box<dyn ErasedCopier>);

impl AnyCopier {
    pub fn new<C: PageCopier>(copier: C) -> Self
    where
        C::Stream: 'static,
        C::Event: 'static,
    {
        Self(Box::new(copier))
    }
}

impl PageCopier for AnyCopier {
    type Stream = Opaque;
    type Event = Opaque;
    fn new_stream(&self) -> Opaque {
        self.0.new_stream()
    }
    fn new_event(&self, enable_timing: bool) -> Opaque {
        self.0.new_event(enable_timing)
    }
    fn record(&self, event: &Opaque, stream: Option<&Opaque>) {
        self.0.record(event, stream)
    }
    fn wait_event(&self, stream: Option<&Opaque>, event: &Opaque) {
        self.0.wait_event(stream, event)
    }
    fn query(&self, event: &Opaque) -> bool {
        self.0.query(event)
    }
    fn synchronize(&self, stream: &Opaque) {
        self.0.synchronize(stream)
    }
    fn synchronize_event(&self, event: &Opaque) {
        self.0.synchronize_event(event)
    }
    fn copy(&self, stream: &Opaque, to_host: bool, pool: PoolName, pairs: &[(u32, u32)]) -> Result<(), String> {
        self.0.copy(stream, to_host, pool, pairs)
    }
}

/// A shared copier (the cache owns one handle, a test or the disk tier another).
impl<C: PageCopier> PageCopier for Arc<C> {
    type Stream = C::Stream;
    type Event = C::Event;
    fn new_stream(&self) -> Self::Stream {
        (**self).new_stream()
    }
    fn new_event(&self, enable_timing: bool) -> Self::Event {
        (**self).new_event(enable_timing)
    }
    fn record(&self, event: &Self::Event, stream: Option<&Self::Stream>) {
        (**self).record(event, stream)
    }
    fn wait_event(&self, stream: Option<&Self::Stream>, event: &Self::Event) {
        (**self).wait_event(stream, event)
    }
    fn query(&self, event: &Self::Event) -> bool {
        (**self).query(event)
    }
    fn synchronize(&self, stream: &Self::Stream) {
        (**self).synchronize(stream)
    }
    fn synchronize_event(&self, event: &Self::Event) {
        (**self).synchronize_event(event)
    }
    fn copy(&self, stream: &Self::Stream, to_host: bool, pool: PoolName, pairs: &[(u32, u32)]) -> Result<(), String> {
        (**self).copy(stream, to_host, pool, pairs)
    }
}

/// The copier of a cache with no host tier: there is no controller, so it is never
/// asked to copy (a call is an error, never a silent success).
pub struct NoCopier;

impl PageCopier for NoCopier {
    type Stream = ();
    type Event = ();
    fn new_stream(&self) {}
    fn new_event(&self, _enable_timing: bool) {}
    fn record(&self, _event: &(), _stream: Option<&()>) {}
    fn wait_event(&self, _stream: Option<&()>, _event: &()) {}
    fn query(&self, _event: &()) -> bool {
        true
    }
    fn synchronize(&self, _stream: &()) {}
    fn synchronize_event(&self, _event: &()) {}
    fn copy(&self, _stream: &(), _to_host: bool, pool: PoolName, _pairs: &[(u32, u32)]) -> Result<(), String> {
        Err(format!("the device-only prefix cache has no host tier ({pool:?})"))
    }
}

/// The cache's backend type.
pub type RankL2 = HostTierBackend<AnyCopier>;

/// The rank's [`L2Backend`] over a [`PageCopier`].
pub struct HostTierBackend<C> {
    copier: C,
}

impl<C: PageCopier> HostTierBackend<C> {
    pub fn new(copier: C) -> Self {
        Self { copier }
    }

    pub fn copier(&self) -> &C {
        &self.copier
    }

    /// The transfer's `(device, host)` pairs: whole cache pages for `Kv`, one pair per
    /// slot for `Mamba`.
    fn pairs(transfer: &L2Transfer) -> Result<Vec<(u32, u32)>, BackendError> {
        if transfer.draft_depth.is_some() {
            return Err(BackendError("V4.1-Flash caches no draft pool".into()));
        }
        let device = transfer.device_indices.to_vec();
        let host = transfer.host_indices.to_vec();
        if device.len() != host.len() {
            return Err(BackendError(format!("{:?}: {} device slots against {} host slots", transfer.pool, device.len(), host.len())));
        }
        match transfer.pool {
            PoolName::Kv => {
                if !device.len().is_multiple_of(PAGE as usize) {
                    return Err(BackendError(format!("Kv: {} slots are not whole pages", device.len())));
                }
                let page_of = |slots: &[u32]| -> Option<u32> {
                    let page = slots[0] / PAGE;
                    slots.iter().enumerate().all(|(i, &slot)| slot == page * PAGE + i as u32).then_some(page)
                };
                device
                    .chunks(PAGE as usize)
                    .zip(host.chunks(PAGE as usize))
                    .map(|(d, h)| match (page_of(d), page_of(h)) {
                        (Some(d), Some(h)) => Ok((d, h)),
                        _ => Err(BackendError("Kv: a transfer page is not one pool page".into())),
                    })
                    .collect()
            }
            PoolName::Mamba => Ok(device.into_iter().zip(host).collect()),
            other => Err(BackendError(format!("V4.1-Flash has no {other:?} pool"))),
        }
    }

    fn copy(&self, stream: &C::Stream, to_host: bool, transfer: &L2Transfer) -> Result<(), BackendError> {
        let pairs = Self::pairs(transfer)?;
        if pairs.is_empty() {
            return Ok(());
        }
        self.copier.copy(stream, to_host, transfer.pool, &pairs).map_err(BackendError)
    }
}

impl<C: PageCopier> L2Backend for HostTierBackend<C> {
    type Stream = C::Stream;
    type Event = C::Event;

    fn new_stream(&self) -> Self::Stream {
        self.copier.new_stream()
    }
    fn new_event(&self, enable_timing: bool) -> Self::Event {
        self.copier.new_event(enable_timing)
    }
    fn record(&self, event: &Self::Event, stream: Option<&Self::Stream>) {
        self.copier.record(event, stream)
    }
    fn wait_event(&self, stream: Option<&Self::Stream>, event: &Self::Event) {
        self.copier.wait_event(stream, event)
    }
    fn query(&self, event: &Self::Event) -> bool {
        self.copier.query(event)
    }
    fn synchronize(&self, stream: &Self::Stream) {
        self.copier.synchronize(stream)
    }
    fn synchronize_event(&self, event: &Self::Event) {
        self.copier.synchronize_event(event)
    }
    fn backup_from_device_all_layer(&self, stream: &Self::Stream, transfer: &L2Transfer) -> Result<(), BackendError> {
        self.copy(stream, true, transfer)
    }
    fn load_to_device_per_layer(&self, stream: &Self::Stream, transfer: &L2Transfer, layer: u32) -> Result<(), BackendError> {
        if layer != 0 {
            return Err(BackendError(format!("V4.1-Flash host pools have one layer, not layer {layer}")));
        }
        self.copy(stream, false, transfer)
    }
    fn host_layer_num(&self, pool: PoolName) -> u32 {
        u32::from(matches!(pool, PoolName::Kv | PoolName::Mamba))
    }
}

/// The rank's host tier: what it holds and who copies.
pub struct HostTier {
    /// Host cache pages (128 tokens each) and snapshot slots.
    pub pages: u32,
    pub state_slots: u32,
    /// Bytes of one page (`prefix_cache::page_bytes_of`, the engine's index-K layout).
    pub page_bytes: u64,
    pub copier: AnyCopier,
    /// The disk tier behind it, if any.
    pub disk: Option<DiskTier>,
}

impl HostTier {
    /// Host memory the tier pinned: its pages and snapshot slots.
    pub fn pinned_bytes(&self) -> u64 {
        u64::from(self.pages) * self.page_bytes + u64::from(self.state_slots) * swa_snapshot_bytes()
    }
}

/// The rank's disk tier: a directory shared by every rank, with this rank's cap.
pub struct DiskTier {
    pub dir: std::path::PathBuf,
    pub bytes: u64,
    /// [`storage_format_tag`]: a file written under another tag is never read.
    pub format_tag: String,
    /// Reads and writes host pages for the disk tier (the pinned host pools).
    pub host_io: Arc<dyn inferground_cache::storage::HostPageIo>,
}

/// Version of the cached byte layout: the host page (the KV source layers' main KV then the
/// indexer layers' index K, in the engine's region order) and the snapshot slot (the producer
/// rings in layer order). Bump it with any change to either, or to a region's dtype, so disk
/// files of the old layout are never read back.
pub const CACHE_LAYOUT_VERSION: u32 = 1;

/// The weights files whose bytes the format tag covers (cached KV depends on the weights; the
/// shards are not hashed, the index names them and their sizes, so start-up stays fast).
const TAG_FILES: [&str; 3] = ["config.json", "model.safetensors.index.json", "tokenizer.json"];

/// FNV-1a, 64 bits: a stable fingerprint (not a security hash; files under another tag are
/// only ignored, never trusted).
fn fnv1a64(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// The disk tier's format tag: the layout version, page and slot sizes, the kernel stamp and a
/// fingerprint of the weights' config, index and tokenizer. A file missing from the weights
/// counts as empty. The page size tells the index-K layouts apart, so a file written under one
/// is never read under the other.
pub fn storage_format_tag(kernel_stamp: &str, weights: &std::path::Path, page_bytes: u64) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325;
    for name in TAG_FILES {
        hash = fnv1a64(hash, name.as_bytes());
        hash = fnv1a64(hash, &std::fs::read(weights.join(name)).unwrap_or_default());
    }
    format!(
        "dsv41f-l{CACHE_LAYOUT_VERSION}-p{page_bytes}-s{}-k{}-w{hash:016x}",
        swa_snapshot_bytes(),
        kernel_stamp.to_ascii_lowercase()
    )
}

/// A rank's host byte budget as host pages and snapshot slots, split as the device
/// pool is (`PAGES_PER_STATE_SLOT` pages per slot: a host or disk hit must end on a
/// snapshot, so pages without slots would be unusable), pages of `page_bytes`. `None` below
/// one unit.
pub fn host_split(bytes: u64, page_bytes: u64) -> Option<(u32, u32)> {
    let unit = PAGES_PER_STATE_SLOT * page_bytes + swa_snapshot_bytes();
    let units = (bytes / unit).min(u64::from(u32::MAX) / (PAGES_PER_STATE_SLOT * u64::from(PAGE)));
    (units > 0).then(|| ((units * PAGES_PER_STATE_SLOT) as u32, units as u32))
}

/// What the launcher passes the workers for the host and disk tiers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierPlan {
    /// Host bytes per rank (0: no host tier).
    pub host_bytes_per_rank: u64,
    /// The disk tier's directory, shared by all ranks, and its cap per rank (each rank's
    /// evictor counts every file of the directory, so each gets the whole cap).
    pub disk: Option<(std::path::PathBuf, u64)>,
    /// The start-up log lines.
    pub log: Vec<String>,
}

/// Why a requested disk tier is off when no host tier is built.
const DISK_NEEDS_HOST: &str = "the disk tier needs the host tier (--kv-host-cache-size)";

/// The tiers in effect for `--kv-host-cache-size` (`host_bytes`, the deployment total, split
/// over `ranks`), `--kv-disk-cache-dir` / `--kv-disk-cache-size` and `[scheduler]
/// prefix_cache_mb`. The host and disk tiers sit behind the device tier: with the prefix
/// cache off they are not in effect (logged, not refused, so the default host size never
/// stops a start-up). A disk tier without a host tier is off too ([`DISK_NEEDS_HOST`], logged as a
/// warning, as GLM-5.3 and Hy4 do); its directory must be absolute. Host pages are `page_bytes` each.
pub fn plan_tiers(
    host_bytes: u64,
    disk_dir: Option<&std::path::Path>,
    disk_bytes: u64,
    prefix_cache_mb: u64,
    ranks: u16,
    page_bytes: u64,
) -> Result<TierPlan, String> {
    let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
    let disk = disk_dir.filter(|_| disk_bytes > 0);
    if prefix_cache_mb == 0 {
        let mut log = Vec::new();
        if host_bytes > 0 || disk.is_some() {
            log.push(format!(
                "dsv41f cache tiers: host and disk tiers not in effect (prefix_cache_mb 0: no device prefix cache to back them); \
                 requested host {:.1} GiB, disk {}",
                gib(host_bytes),
                disk.map_or("off".to_string(), |d| d.display().to_string())
            ));
        }
        return Ok(TierPlan { host_bytes_per_rank: 0, disk: None, log });
    }
    if let Some(dir) = disk {
        if !dir.is_absolute() {
            return Err(format!("--kv-disk-cache-dir must be an absolute path, not {}", dir.display()));
        }
    }
    let per_rank = host_bytes / u64::from(ranks.max(1));
    let mut log = vec![match host_split(per_rank, page_bytes) {
        Some((pages, slots)) => format!(
            "dsv41f cache tiers: host {:.1} GiB in total, {:.1} GiB per rank ({pages} pages of {page_bytes} B, {slots} snapshot slots)",
            gib(host_bytes),
            gib(per_rank)
        ),
        None => "dsv41f cache tiers: no host tier (--kv-host-cache-size 0)".to_string(),
    }];
    let per_rank = if host_split(per_rank, page_bytes).is_some() { per_rank } else { 0 };
    let disk = if per_rank > 0 {
        disk
    } else {
        if disk.is_some() {
            log.push(format!("dsv41f: warning: the disk KV tier is off: {DISK_NEEDS_HOST}"));
        }
        None
    };
    if let Some(dir) = disk {
        log.push(format!("dsv41f cache tiers: disk {} with {:.1} GiB per rank, shared by the {ranks} ranks", dir.display(), gib(disk_bytes)));
    }
    Ok(TierPlan { host_bytes_per_rank: per_rank, disk: disk.map(|d| (d.to_path_buf(), disk_bytes)), log })
}

/// `ModelBackend::cache_tiers`: the tiers `launch` builds, by the same rule ([`plan_tiers`]), with
/// the keys every model reports. The host tier is per rank; the engine may still build a smaller
/// one when the driver cannot pin it all (logged at start-up), which no pure function can know.
pub fn cache_tiers_table(
    host_bytes: u64,
    disk_dir: Option<&std::path::Path>,
    disk_bytes: u64,
    prefix_cache_mb: u64,
    ranks: u16,
    page_bytes: u64,
) -> serde_json::Map<String, serde_json::Value> {
    use serde_json::{json, Value};
    let mut t = serde_json::Map::new();
    let prefix_cache = prefix_cache_mb > 0;
    t.insert("prefix_cache".into(), json!(prefix_cache));
    t.insert("prefix_cache_source".into(), json!("sched"));
    t.insert("prefix_cache_basis".into(), json!(format!("[scheduler] prefix_cache_mb = {prefix_cache_mb}")));
    let (host, host_off, disk, disk_off) = match plan_tiers(host_bytes, disk_dir, disk_bytes, prefix_cache_mb, ranks, page_bytes) {
        Ok(plan) => {
            let host_off = if plan.host_bytes_per_rank > 0 {
                None
            } else if !prefix_cache {
                Some("prefix_cache is off".to_string())
            } else if host_bytes == 0 {
                Some("--kv-host-cache-size is 0".to_string())
            } else {
                Some(format!("{host_bytes} B over {ranks} ranks is less than one host page group per rank"))
            };
            let disk_off = match (&plan.disk, disk_dir) {
                (Some(_), _) => None,
                (None, None) => Some("no --kv-disk-cache-dir".to_string()),
                (None, Some(_)) if !prefix_cache => Some("prefix_cache is off".to_string()),
                (None, Some(_)) if disk_bytes == 0 => Some("--kv-disk-cache-size is 0".to_string()),
                (None, Some(_)) => Some(DISK_NEEDS_HOST.to_string()),
            };
            (plan.host_bytes_per_rank, host_off, plan.disk, disk_off)
        }
        // launch refuses this deployment; shown as the reason rather than failing print-config.
        Err(reason) => (0, Some(reason.clone()), None, Some(reason)),
    };
    t.insert("host_bytes_per_rank".into(), json!(host));
    t.insert("host_bytes_per_rank_basis".into(), json!(format!("the host tier size split over {ranks} ranks")));
    t.insert("host_off_reason".into(), host_off.map_or(Value::Null, Value::from));
    t.insert("disk_dir".into(), disk.as_ref().map_or(Value::Null, |(d, _)| Value::from(d.display().to_string())));
    t.insert("disk_bytes".into(), disk.as_ref().map_or(Value::Null, |&(_, b)| Value::from(b)));
    t.insert("disk_bytes_basis".into(), json!("the cap of the shared directory, counted by every rank"));
    t.insert("disk_off_reason".into(), disk_off.map_or(Value::Null, Value::from));
    t
}

/// The rank's host tier over the engine's prefix-cache regions: `bytes` of pinned host memory
/// split into pages and snapshot slots ([`host_split`]), and the disk tier behind it when `disk`
/// names one. When the driver cannot pin that much, the host tier halves until it can or until it
/// is less than one page group. `Err` when it cannot be built: the caller runs the device tier
/// alone. Call on the rank's worker thread (the copies run on that thread's installed stream).
#[cfg(feature = "engine")]
pub fn engine_host_tier(
    engine: &ds41f_cli::serve_rank::ServeRank,
    bytes: u64,
    disk: Option<(std::path::PathBuf, u64, String)>,
) -> Result<HostTier, String> {
    let regions = engine.prefix_cache_regions().ok_or("the engine holds no prefix cache")?;
    let page_bytes = crate::prefix_cache::page_bytes();
    if regions.page_bytes as u64 != page_bytes || regions.state_slot_bytes as u64 != swa_snapshot_bytes() {
        return Err(format!(
            "the engine's page or snapshot bytes ({}, {}) differ from the cache layout ({page_bytes}, {})",
            regions.page_bytes,
            regions.state_slot_bytes,
            swa_snapshot_bytes()
        ));
    }
    let mut want = bytes;
    loop {
        let (pages, state_slots) = host_split(want, page_bytes).ok_or_else(|| format!("{want} B is less than one host page group"))?;
        match EngineCopier::new(regions.clone(), pages, state_slots) {
            Ok(copier) => {
                if want < bytes {
                    eprintln!("dsv41f cache tiers: pinned {want} B of the {bytes} B asked for the host tier");
                }
                let copier = Arc::new(copier);
                let disk = disk.map(|(dir, bytes, format_tag)| DiskTier {
                    dir,
                    bytes,
                    format_tag,
                    host_io: Arc::clone(&copier) as Arc<dyn inferground_cache::storage::HostPageIo>,
                });
                return Ok(HostTier { pages, state_slots, page_bytes, copier: AnyCopier::new(copier), disk });
            }
            Err(reason) => {
                eprintln!("dsv41f cache tiers: cannot pin {want} B for the host tier ({reason}); trying half");
                want /= 2;
            }
        }
    }
}

/// The engine's page copier: pinned host pools and batched copies (`host_tier_io::hd_copy`) on the
/// host tier's load and backup streams, each fenced on both ends against the engine's install and
/// capture stream, so stream order there still puts a backup after the capture that filled its page
/// and an install after the load-back that filled its page.
#[cfg(feature = "engine")]
pub struct EngineCopier {
    regions: ds41f_cli::host_tier_io::PrefixCacheRegions,
    /// Host pages, `regions.page_bytes` each.
    pages: ds41f_cli::host_tier_io::PinnedHost,
    /// Host snapshot slots, `regions.state_slot_bytes` each.
    slots: ds41f_cli::host_tier_io::PinnedHost,
}

#[cfg(feature = "engine")]
impl EngineCopier {
    fn new(regions: ds41f_cli::host_tier_io::PrefixCacheRegions, pages: u32, slots: u32) -> Result<Self, String> {
        use ds41f_cli::host_tier_io::alloc_pinned_host;
        let pages = alloc_pinned_host(pages as usize * regions.page_bytes)?;
        let slots = alloc_pinned_host(slots as usize * regions.state_slot_bytes)?;
        Ok(Self { regions, pages, slots })
    }

    /// The host pool of `pool` and the bytes of one of its items.
    fn pool(&self, pool: PoolName) -> (&ds41f_cli::host_tier_io::PinnedHost, usize) {
        match pool {
            PoolName::Mamba => (&self.slots, self.regions.state_slot_bytes),
            _ => (&self.pages, self.regions.page_bytes),
        }
    }

    /// Host item of a disk-tier page I/O: a token slot of the anchor pool, a slot of the state pool.
    fn item(pool: PoolName, slot: u32) -> usize {
        if pool == PoolName::Mamba { slot as usize } else { (slot / PAGE) as usize }
    }
}

/// A CUDA failure on the copy path is a device failure: the worker stops and the group fails,
/// as for any other failed launch on the rank.
#[cfg(feature = "engine")]
fn device_failure(what: &str, reason: String) -> ! {
    panic!("dsv41f host tier: {what} failed: {reason}")
}

#[cfg(feature = "engine")]
impl PageCopier for EngineCopier {
    type Stream = ds41f_cli::host_tier_io::CudaStream;
    type Event = ds41f_cli::host_tier_io::HostTierEvent;
    /// Every copy is ordered on the engine's install and capture stream (see the type).
    fn new_stream(&self) -> Self::Stream {
        self.regions.stream
    }
    fn new_event(&self, _enable_timing: bool) -> Self::Event {
        ds41f_cli::host_tier_io::HostTierEvent::new().unwrap_or_else(|e| device_failure("event creation", e))
    }
    fn record(&self, event: &Self::Event, stream: Option<&Self::Stream>) {
        event.record(stream.copied().unwrap_or(self.regions.stream)).unwrap_or_else(|e| device_failure("event record", e))
    }
    /// One stream: its own order already holds what a wait would.
    fn wait_event(&self, _stream: Option<&Self::Stream>, _event: &Self::Event) {}
    fn query(&self, event: &Self::Event) -> bool {
        event.query().unwrap_or_else(|e| device_failure("event query", e))
    }
    /// Flush and shutdown only: an event recorded now, waited on.
    fn synchronize(&self, stream: &Self::Stream) {
        let event = PageCopier::new_event(self, false);
        PageCopier::record(self, &event, Some(stream));
        PageCopier::synchronize_event(self, &event);
    }
    fn synchronize_event(&self, event: &Self::Event) {
        event.synchronize().unwrap_or_else(|e| device_failure("event synchronize", e))
    }
    fn copy(&self, stream: &Self::Stream, to_host: bool, pool: PoolName, pairs: &[(u32, u32)]) -> Result<(), String> {
        let (host, item_bytes) = self.pool(pool);
        if let Some(&(_, h)) = pairs.iter().find(|&&(_, h)| (h as usize + 1) * item_bytes > host.len()) {
            return Err(format!("host item {h} of {pool:?} is outside the pinned pool"));
        }
        ds41f_cli::host_tier_io::hd_copy(&self.regions, pairs, pool == PoolName::Mamba, host.base(), to_host, *stream)
    }
}

/// The disk tier's page I/O on the pinned pools. The cache framework reads a host page only
/// after its backup completed and writes one only before its load-back is issued, so these
/// CPU copies never race a device copy of the same page.
#[cfg(feature = "engine")]
impl inferground_cache::storage::HostPageIo for EngineCopier {
    fn page_bytes(&self, pool: PoolName) -> usize {
        self.pool(pool).1
    }
    fn read_page(&self, pool: PoolName, slot: u32, dst: &mut [u8]) {
        let (host, item_bytes) = self.pool(pool);
        let start = Self::item(pool, slot) * item_bytes;
        assert!(dst.len() == item_bytes && start + item_bytes <= host.len(), "a host page read outside the pool");
        // SAFETY: in bounds (checked above); see the type's note on ordering with device copies.
        unsafe { std::ptr::copy_nonoverlapping((host.base() as usize + start) as *const u8, dst.as_mut_ptr(), item_bytes) }
    }
    fn write_page(&self, pool: PoolName, slot: u32, src: &[u8]) {
        let (host, item_bytes) = self.pool(pool);
        let start = Self::item(pool, slot) * item_bytes;
        assert!(src.len() == item_bytes && start + item_bytes <= host.len(), "a host page write outside the pool");
        // SAFETY: as in `read_page`; the pinned block is owned by `self` and written only here
        // and by the device copies the framework orders around it.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), (host.base() as usize + start) as *mut u8, item_bytes) }
    }
}

/// Test and mock copier: every device or host page or slot holds one value; copies
/// complete at once and are logged.
#[derive(Default)]
pub struct MemoryCopier {
    pub device: Mutex<HashMap<(PoolName, u32), u64>>,
    pub host: Mutex<HashMap<(PoolName, u32), u64>>,
    pub log: Mutex<Vec<(bool, PoolName, usize)>>,
}

impl MemoryCopier {
    /// What a device page or slot holds before anything wrote it: a value only it has,
    /// so a load-back into another one shows where its bytes came from.
    pub fn seed(pool: PoolName, index: u32) -> u64 {
        let tag = if pool == PoolName::Kv { 1 } else { 2 };
        (tag << 32) | u64::from(index)
    }

    /// The value a device page or slot holds now.
    pub fn device_value(&self, pool: PoolName, index: u32) -> u64 {
        self.device.lock().unwrap_or_else(|e| e.into_inner()).get(&(pool, index)).copied().unwrap_or_else(|| Self::seed(pool, index))
    }

    /// The engine's install or capture moved a value between device pages or slots
    /// (a hit copies a cache page into a slot; the mock keeps only the cache side).
    pub fn set_device(&self, pool: PoolName, index: u32, value: u64) {
        self.device.lock().unwrap_or_else(|e| e.into_inner()).insert((pool, index), value);
    }
}

impl PageCopier for MemoryCopier {
    type Stream = ();
    type Event = ();
    fn new_stream(&self) {}
    fn new_event(&self, _enable_timing: bool) {}
    fn record(&self, _event: &(), _stream: Option<&()>) {}
    fn wait_event(&self, _stream: Option<&()>, _event: &()) {}
    fn query(&self, _event: &()) -> bool {
        true
    }
    fn synchronize(&self, _stream: &()) {}
    fn synchronize_event(&self, _event: &()) {}
    fn copy(&self, _stream: &(), to_host: bool, pool: PoolName, pairs: &[(u32, u32)]) -> Result<(), String> {
        let mut device = self.device.lock().unwrap_or_else(|e| e.into_inner());
        let mut host = self.host.lock().unwrap_or_else(|e| e.into_inner());
        for &(d, h) in pairs {
            if to_host {
                let value = device.get(&(pool, d)).copied().unwrap_or_else(|| Self::seed(pool, d));
                host.insert((pool, h), value);
            } else {
                let value = *host.get(&(pool, h)).ok_or(format!("load of unbacked {pool:?} host {h}"))?;
                device.insert((pool, d), value);
            }
        }
        self.log.lock().unwrap_or_else(|e| e.into_inner()).push((to_host, pool, pairs.len()));
        Ok(())
    }
}

/// The mock's host pages for the disk tier: one value of 8 bytes per page or slot.
impl inferground_cache::storage::HostPageIo for MemoryCopier {
    fn page_bytes(&self, _pool: PoolName) -> usize {
        8
    }
    fn read_page(&self, pool: PoolName, slot: u32, dst: &mut [u8]) {
        let index = if pool == PoolName::Kv { slot / PAGE } else { slot };
        let value = self.host.lock().unwrap_or_else(|e| e.into_inner()).get(&(pool, index)).copied().unwrap_or(0);
        dst.copy_from_slice(&value.to_le_bytes());
    }
    fn write_page(&self, pool: PoolName, slot: u32, src: &[u8]) {
        let index = if pool == PoolName::Kv { slot / PAGE } else { slot };
        let value = u64::from_le_bytes(src.try_into().expect("an 8-byte mock page"));
        self.host.lock().unwrap_or_else(|e| e.into_inner()).insert((pool, index), value);
    }
}

/// Token slots of whole pages (callers and tests).
pub fn page_slots(pages: &[u32]) -> Tensor {
    let slots: Vec<u32> = pages.iter().flat_map(|&page| (0..PAGE).map(move |i| page * PAGE + i)).collect();
    Tensor::from_slice(&slots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::{PAGE_BYTES_COMPACT, PAGE_BYTES_INTERLEAVED};

    fn transfer(pool: PoolName, device: Tensor, host: Tensor) -> L2Transfer {
        L2Transfer { pool, host_indices: host, device_indices: device, layer_mapper: None, draft_depth: None }
    }

    #[test]
    fn a_backup_and_its_load_back_move_whole_pages_and_slots() {
        let backend = HostTierBackend::new(MemoryCopier::default());
        backend.copier().set_device(PoolName::Kv, 5, 55);
        backend.copier().set_device(PoolName::Kv, 9, 99);
        backend.copier().set_device(PoolName::Mamba, 3, 33);
        backend.backup_from_device_all_layer(&(), &transfer(PoolName::Kv, page_slots(&[5, 9]), page_slots(&[0, 1]))).unwrap();
        backend.backup_from_device_all_layer(&(), &transfer(PoolName::Mamba, Tensor::from_slice(&[3]), Tensor::from_slice(&[7]))).unwrap();
        // Load back into other device pages and slot.
        backend.load_to_device_per_layer(&(), &transfer(PoolName::Kv, page_slots(&[2, 4]), page_slots(&[0, 1])), 0).unwrap();
        backend.load_to_device_per_layer(&(), &transfer(PoolName::Mamba, Tensor::from_slice(&[0]), Tensor::from_slice(&[7])), 0).unwrap();
        let c = backend.copier();
        assert_eq!((c.device_value(PoolName::Kv, 2), c.device_value(PoolName::Kv, 4), c.device_value(PoolName::Mamba, 0)), (55, 99, 33));
        assert_eq!(c.log.lock().unwrap().len(), 4, "one copy per pool per direction");
        assert!(backend.load_to_device_per_layer(&(), &transfer(PoolName::Kv, page_slots(&[2]), page_slots(&[0])), 1).is_err(), "one layer");
    }

    #[test]
    fn partial_pages_and_unknown_pools_are_refused() {
        let backend = HostTierBackend::new(MemoryCopier::default());
        let partial = Tensor::from_slice(&(0..100).collect::<Vec<u32>>());
        assert!(backend.backup_from_device_all_layer(&(), &transfer(PoolName::Kv, partial.shallow_clone(), partial)).is_err());
        assert!(backend.backup_from_device_all_layer(&(), &transfer(PoolName::Swa, page_slots(&[1]), page_slots(&[1]))).is_err());
        assert_eq!((backend.host_layer_num(PoolName::Kv), backend.host_layer_num(PoolName::Mamba), backend.host_layer_num(PoolName::Swa)), (1, 1, 0));
    }

    #[test]
    fn the_format_tag_changes_with_the_weights_and_the_stamp() {
        let dir = std::env::temp_dir().join(format!("dsv41f-tag-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), b"{\"a\":1}").unwrap();
        let tag = |stamp: &str, page_bytes| storage_format_tag(stamp, &dir, page_bytes);
        let a = tag("aba122781180448a", PAGE_BYTES_INTERLEAVED);
        assert!(a.starts_with(&format!("dsv41f-l{CACHE_LAYOUT_VERSION}-p548352-s1415040-kaba122781180448a-w")), "{a}");
        assert!(a.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-".contains(&b)), "a valid file tag");
        assert_eq!(tag("aba122781180448a", PAGE_BYTES_INTERLEAVED), a, "stable");
        assert_ne!(tag("aba122781180448b", PAGE_BYTES_INTERLEAVED), a, "another kernel stamp");
        let compact = tag("aba122781180448a", PAGE_BYTES_COMPACT);
        assert!(compact.starts_with(&format!("dsv41f-l{CACHE_LAYOUT_VERSION}-p113920-s1415040-")), "another index-K layout: {compact}");
        std::fs::write(dir.join("config.json"), b"{\"a\":2}").unwrap();
        assert_ne!(tag("aba122781180448a", PAGE_BYTES_INTERLEAVED), a, "other weights");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn tiers_follow_the_prefix_cache_and_the_disk_needs_the_host_tier() {
        use std::path::Path;
        let off = plan_tiers(512 << 30, Some(Path::new("/data/kv")), 64 << 30, 0, 8, PAGE_BYTES_INTERLEAVED).unwrap();
        assert_eq!((off.host_bytes_per_rank, off.disk.is_none()), (0, true));
        assert!(off.log[0].contains("not in effect"), "{:?}", off.log);
        let on = plan_tiers(512 << 30, Some(Path::new("/data/kv")), 64 << 30, 1024, 8, PAGE_BYTES_INTERLEAVED).unwrap();
        assert_eq!(on.host_bytes_per_rank, 64 << 30);
        assert_eq!(on.disk, Some((Path::new("/data/kv").to_path_buf(), 64 << 30)), "the whole cap per rank");
        let host_only = plan_tiers(64 << 30, None, 0, 1024, 8, PAGE_BYTES_INTERLEAVED).unwrap();
        assert_eq!((host_only.host_bytes_per_rank, host_only.disk), (8 << 30, None));
        // No host tier, by size 0 or by a size below one page group per rank: the disk tier is off
        // with a warning and the server starts.
        for host_bytes in [0, 1 << 20] {
            let no_host = plan_tiers(host_bytes, Some(Path::new("/data/kv")), 64 << 30, 1024, 8, PAGE_BYTES_INTERLEAVED).unwrap();
            assert_eq!((no_host.host_bytes_per_rank, no_host.disk), (0, None), "{host_bytes}");
            assert_eq!(no_host.log.iter().filter(|l| l.contains("warning") && l.contains(DISK_NEEDS_HOST)).count(), 1, "{:?}", no_host.log);
        }
        assert!(!host_only.log.iter().any(|l| l.contains("warning")), "no disk asked for, no warning");
        assert!(plan_tiers(0, Some(Path::new("kv")), 64 << 30, 1024, 8, PAGE_BYTES_INTERLEAVED).is_err(), "relative directory, no host");
        assert!(plan_tiers(64 << 30, Some(Path::new("kv")), 64 << 30, 1024, 8, PAGE_BYTES_INTERLEAVED).is_err(), "relative directory");
        assert_eq!(plan_tiers(0, None, 0, 1024, 8, PAGE_BYTES_INTERLEAVED).unwrap().host_bytes_per_rank, 0);
    }

    #[test]
    fn a_host_budget_splits_sixteen_pages_per_snapshot_slot() {
        for page_bytes in [PAGE_BYTES_INTERLEAVED, PAGE_BYTES_COMPACT] {
            assert_eq!(host_split(0, page_bytes), None);
            let (pages, slots) = host_split(64 << 30, page_bytes).unwrap();
            assert_eq!(pages, slots * 16);
            let used = u64::from(pages) * page_bytes + u64::from(slots) * swa_snapshot_bytes();
            assert!(used <= 64 << 30);
        }
        // 64 GiB per rank: 107,904 pages (13.8M tokens) interleaved, 339,584 (43.5M) compact.
        assert_eq!(host_split(64 << 30, PAGE_BYTES_INTERLEAVED), Some((107_904, 6_744)), "64 GiB / (16 x 548,352 + 1,415,040) B");
        assert_eq!(host_split(64 << 30, PAGE_BYTES_COMPACT), Some((339_584, 21_224)), "64 GiB / (16 x 113,920 + 1,415,040) B");
    }

    #[test]
    fn cache_tiers_report_what_launch_builds_and_why_a_tier_is_off() {
        let dir = std::path::Path::new("/kv");
        let on = cache_tiers_table(64 << 30, Some(dir), 2 << 30, 1024, 8, PAGE_BYTES_INTERLEAVED);
        assert_eq!(on["prefix_cache"], true);
        assert_eq!(on["host_bytes_per_rank"], 8u64 << 30);
        assert_eq!(on["host_off_reason"], serde_json::Value::Null);
        assert_eq!((on["disk_dir"].as_str(), on["disk_bytes"].as_u64()), (Some("/kv"), Some(2 << 30)));
        let off = cache_tiers_table(64 << 30, Some(dir), 2 << 30, 0, 8, PAGE_BYTES_INTERLEAVED);
        assert_eq!((off["prefix_cache"].as_bool(), off["host_bytes_per_rank"].as_u64()), (Some(false), Some(0)));
        assert_eq!(off["host_off_reason"], "prefix_cache is off");
        assert_eq!((off["disk_dir"].is_null(), off["disk_off_reason"].as_str()), (true, Some("prefix_cache is off")));
        for host_bytes in [0, 1 << 20] {
            let no_host = cache_tiers_table(host_bytes, Some(dir), 2 << 30, 1024, 8, PAGE_BYTES_INTERLEAVED);
            assert_eq!(no_host["host_bytes_per_rank"], 0);
            assert!(no_host["disk_dir"].is_null() && no_host["disk_bytes"].is_null());
            assert_eq!(no_host["disk_off_reason"], DISK_NEEDS_HOST);
        }
        let no_size = cache_tiers_table(64 << 30, Some(dir), 0, 1024, 8, PAGE_BYTES_INTERLEAVED);
        assert_eq!(no_size["disk_off_reason"], "--kv-disk-cache-size is 0");
        let no_disk = cache_tiers_table(64 << 30, None, 0, 1024, 8, PAGE_BYTES_INTERLEAVED);
        assert_eq!(no_disk["disk_off_reason"], "no --kv-disk-cache-dir");
    }
}
