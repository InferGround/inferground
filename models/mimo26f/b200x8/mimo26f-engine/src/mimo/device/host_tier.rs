//! The host-memory (L2) tier of the rank's prefix cache: the cache framework's `L2Backend` over whole pages of
//! the rank's two KV pools.
//!
//! The tree has two pools on the host, both sized at start-up from the rank's share of `--kv-host-cache-size`
//! ([`host_split`]):
//! - `PoolName::Kv`: one host page per 128-token full-attention page, holding the page's K and V of the nine
//!   full-attention layers ([`ga_page_bytes`]);
//! - `PoolName::Swa`: one host unit per 128-token sliding-window page, holding the page's K and V of the 39
//!   sliding-window layers and, with MTP, of the three draft heads ([`swa_unit_bytes`]). The draft heads' pools
//!   are indexed by the sliding-window page, so their keys travel with it (SGLang packs its draft pools into
//!   its sliding-window host pool the same way); a hit reads them at the sliding-window page of its last page.
//!
//! A hit needs the sliding-window page of its last page only, so the host keeps far fewer units than pages:
//! one per [`DEFAULT_GA_PAGES_PER_SWA_UNIT`] pages unless `[scheduler] host_swa_ratio` says otherwise.
//!
//! A transfer is a list of `(device page, host page)` pairs of one pool; a [`PageCopier`] copies them. The
//! stream `None` is the engine stream, the one the forward runs on: a backup starts after an event recorded on
//! it, so it reads a page after the step that wrote it, and the forward waits on a load-back's finish event
//! before it reads a loaded page ([`super::prefix::RankCache::start_loading`]). Events only tell when a copy
//! finished. The tests and the fake device copy in memory ([`MemoryCopier`]); the device's copier
//! ([`super::Device::host_copier`]) is [`CudaCopier`].
//!
//! Every transfer moves whole pages of every layer at once: the host pools have one layer each and the
//! controller runs with one transfer layer, so a load-back completes as one unit and the forward waits for all
//! of it. On the device a page of a pool is one region page in each of the pool's KV tensors ([`HostRegions`]:
//! 18 full-attention regions, 78 sliding-window regions and 6 more for the draft heads), and a host item holds
//! those region pages back to back.
//!
//! Derived from another line's host tier (the source is recorded in `scripts/mimo26f/COPIED-FROM.json`): its
//! copier types, its backend shell, its memory copier, and for the device copier its region table and run
//! coalescing (one copy per region and run of consecutive pages); the two pools, the split of a byte budget,
//! the plan, the strided copies on the copier's own side streams are this model's, and there is no disk tier.
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use inferground_cache::hicache::{BackendError, L2Backend, L2Transfer};
use inferground_cache::radix::tensor::Tensor;
use inferground_cache::spec::PoolName;
use mimo26f_kernels::host::{d2h_2d_async, h2d_2d_async, CaptureGuard, Event, PinnedHost, Stream};

use super::mtp::{slot_bytes, MTP_HEADS};
use super::s2::LAYERS;
use super::DevPtr;
use crate::mimo::layer0::{AttnShape, FULL_ATTENTION_LAYERS, QK_DIM, V_DIM};

const PAGE: u32 = super::backend::PAGE as u32;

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
    /// Copy `pairs[i] = (device, host)` on `stream`, device to host when `to_host`: full-attention pages for
    /// `PoolName::Kv`, sliding-window pages (with the draft heads' pages) for `PoolName::Swa`.
    fn copy(&self, stream: &Self::Stream, to_host: bool, pool: PoolName, pairs: &[(u32, u32)]) -> Result<(), String>;
}

/// A copier's stream or event behind one type, so the cache has one backend type whatever copies its pages
/// ([`AnyCopier`]).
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

/// A shared copier (the cache owns one handle, a test another).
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

/// The copier of a cache with no host tier: there is no controller, so it is never asked to copy (a call is an
/// error, never a silent success).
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

/// The cache's backend type (with or without a host tier: a cache without one has no controller and never
/// copies).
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

    /// The transfer's `(device, host)` page pairs: whole 128-slot pages of either pool. The draft heads' pages
    /// are part of the sliding-window unit, never a pool of their own.
    fn pairs(transfer: &L2Transfer) -> Result<Vec<(u32, u32)>, BackendError> {
        if transfer.draft_depth.is_some() {
            return Err(BackendError("MiMo-V2.6-Flash keeps its draft pages in the sliding-window units".into()));
        }
        if !matches!(transfer.pool, PoolName::Kv | PoolName::Swa) {
            return Err(BackendError(format!("MiMo-V2.6-Flash has no {:?} host pool", transfer.pool)));
        }
        let device = transfer.device_indices.to_vec();
        let host = transfer.host_indices.to_vec();
        if device.len() != host.len() {
            return Err(BackendError(format!("{:?}: {} device slots against {} host slots", transfer.pool, device.len(), host.len())));
        }
        if !device.len().is_multiple_of(PAGE as usize) {
            return Err(BackendError(format!("{:?}: {} slots are not whole pages", transfer.pool, device.len())));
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
                _ => Err(BackendError(format!("{:?}: a transfer page is not one pool page", transfer.pool))),
            })
            .collect()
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
            return Err(BackendError(format!("MiMo-V2.6-Flash host pools have one layer, not layer {layer}")));
        }
        self.copy(stream, false, transfer)
    }
    fn host_layer_num(&self, pool: PoolName) -> u32 {
        u32::from(matches!(pool, PoolName::Kv | PoolName::Swa))
    }
}

/// Bytes of one token's K and V on a layer with `kv_heads` heads (bf16: [`QK_DIM`] key and [`V_DIM`] value
/// values a head).
fn layer_token_bytes(kv_heads: usize) -> u64 {
    (kv_heads * (QK_DIM + V_DIM) * 2) as u64
}

/// Bytes of one token on the full-attention host pages: K and V of the nine full-attention layers (23,040).
pub fn ga_token_bytes() -> u64 {
    FULL_ATTENTION_LAYERS.iter().map(|&l| layer_token_bytes(AttnShape::of_layer(l).kv_heads)).sum()
}

/// Bytes of one token on the sliding-window host units: K and V of the 39 sliding-window layers (199,680), and
/// with `mtp` of the three draft heads too (215,040).
pub fn swa_token_bytes(mtp: bool) -> u64 {
    let layers: u64 = (0..LAYERS).filter(|l| !FULL_ATTENTION_LAYERS.contains(l)).map(|l| layer_token_bytes(AttnShape::of_layer(l).kv_heads)).sum();
    let (k, v) = slot_bytes();
    layers + if mtp { (MTP_HEADS * (k + v)) as u64 } else { 0 }
}

/// Bytes of one full-attention host page (2,949,120).
pub fn ga_page_bytes() -> u64 {
    ga_token_bytes() * u64::from(PAGE)
}

/// Bytes of one sliding-window host unit (25,559,040; 27,525,120 with the draft heads' pages).
pub fn swa_unit_bytes(mtp: bool) -> u64 {
    swa_token_bytes(mtp) * u64::from(PAGE)
}

/// Full-attention host pages per sliding-window host unit unless `[scheduler] host_swa_ratio` sets another
/// number: a cached prefix needs the unit of its last page only, so 16 pages (a 2,048-token prefix on average)
/// per unit leaves neither pool idle.
pub const DEFAULT_GA_PAGES_PER_SWA_UNIT: u32 = 16;
/// The largest `[scheduler] host_swa_ratio`.
pub const MAX_GA_PAGES_PER_SWA_UNIT: u32 = 256;

/// A rank's host byte budget as full-attention host pages and sliding-window host units, `ratio` pages per
/// unit (units carry the draft heads' pages with `mtp`). `None` below one unit and its pages.
pub fn host_split(bytes: u64, ratio: u32, mtp: bool) -> Option<(u32, u32)> {
    let ratio = u64::from(ratio.max(1));
    let unit = ratio * ga_page_bytes() + swa_unit_bytes(mtp);
    // The framework's host slots are u32 token slots.
    let units = (bytes / unit).min(u64::from(u32::MAX) / (ratio * u64::from(PAGE)));
    (units > 0).then(|| ((units * ratio) as u32, units as u32))
}

/// What the launcher passes the workers for the host tier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TierPlan {
    /// Full-attention host pages and sliding-window host units per rank (both 0: no host tier).
    pub ga_pages: u32,
    pub swa_units: u32,
    /// Why there is no host tier, when there is none.
    pub off_reason: Option<String>,
    /// The start-up log lines.
    pub log: Vec<String>,
}

impl TierPlan {
    /// Host bytes each rank pins for the plan.
    pub fn bytes_per_rank(&self, mtp: bool) -> u64 {
        u64::from(self.ga_pages) * ga_page_bytes() + u64::from(self.swa_units) * swa_unit_bytes(mtp)
    }
}

/// The host tier for `--kv-host-cache-size` (`host_bytes`, the deployment total, split over `ranks`), `[scheduler]
/// prefix_cache` and `[scheduler] host_swa_ratio` (`ratio`). The host tier sits behind the prefix cache: with the
/// cache off it is not in effect (logged, not refused). Below one unit and its pages per rank it is off too.
pub fn plan_tiers(host_bytes: u64, prefix_cache: bool, ratio: u32, mtp: bool, ranks: u16) -> TierPlan {
    let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
    let off = |reason: String| TierPlan {
        ga_pages: 0,
        swa_units: 0,
        log: if host_bytes > 0 { vec![format!("mimo26f cache tiers: no host tier ({reason})")] } else { Vec::new() },
        off_reason: Some(reason),
    };
    if host_bytes == 0 {
        return off("host tier size is 0".into());
    }
    if !prefix_cache {
        return off(format!(
            "the host tier sits behind the prefix cache, which is off ([scheduler] prefix_cache = false); requested {:.1} GiB",
            gib(host_bytes)
        ));
    }
    let per_rank = host_bytes / u64::from(ranks.max(1));
    match host_split(per_rank, ratio, mtp) {
        Some((ga_pages, swa_units)) => {
            let plan = TierPlan { ga_pages, swa_units, off_reason: None, log: Vec::new() };
            let line = format!(
                "mimo26f cache tiers: host {:.1} GiB in total, {:.1} GiB per rank: {ga_pages} full-attention pages of {} B and {swa_units} \
                 sliding-window units of {} B{}",
                gib(host_bytes),
                gib(plan.bytes_per_rank(mtp)),
                ga_page_bytes(),
                swa_unit_bytes(mtp),
                if mtp { " (with the draft heads' pages)" } else { "" }
            );
            TierPlan { log: vec![line], ..plan }
        }
        None => off(format!(
            "{host_bytes} B over {ranks} ranks is less than one sliding-window unit and its {ratio} full-attention pages ({} B) per rank",
            u64::from(ratio.max(1)) * ga_page_bytes() + swa_unit_bytes(mtp)
        )),
    }
}

/// The rank's host tier: what it holds and who copies.
pub struct HostTier {
    /// Full-attention host pages and sliding-window host units.
    pub ga_pages: u32,
    pub swa_units: u32,
    /// The units carry the draft heads' pages.
    pub mtp: bool,
    pub copier: AnyCopier,
}

impl HostTier {
    /// Host memory the tier pinned.
    pub fn pinned_bytes(&self) -> u64 {
        u64::from(self.ga_pages) * ga_page_bytes() + u64::from(self.swa_units) * swa_unit_bytes(self.mtp)
    }
}

/// Why a device gave no copier for the host tier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CopierError {
    /// The device has no host-tier copies: the rank runs the device tier alone.
    Unsupported(String),
    /// The host pools could not be pinned at this size: a smaller tier may pin.
    Pin(String),
}

impl std::fmt::Display for CopierError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CopierError::Unsupported(why) | CopierError::Pin(why) => f.write_str(why),
        }
    }
}

/// The rank's host tier of `ga_pages` pages and `swa_units` units (with the draft heads' pages when `mtp`),
/// pinned by `pin` (the device's [`super::Device::host_copier`]). A pin that fails is retried at half and at a
/// quarter of the size (the framework's `host_size::pin_attempts`); `Err`, with why, when no attempt pins or the
/// device has no host-tier copies: the rank then runs the device tier alone.
pub fn pin_host_tier(
    ga_pages: u32,
    swa_units: u32,
    mtp: bool,
    mut pin: impl FnMut(u32, u32) -> Result<AnyCopier, CopierError>,
) -> Result<HostTier, String> {
    let mut last = String::from("no host pages asked for");
    for part in [1u32, 2, 4] {
        let (ga, swa) = (ga_pages / part, swa_units / part);
        if ga == 0 || swa == 0 {
            break;
        }
        match pin(ga, swa) {
            Ok(copier) => {
                if part > 1 {
                    eprintln!("mimo26f cache tiers: pinned {ga} pages and {swa} units of the {ga_pages} and {swa_units} asked for the host tier");
                }
                return Ok(HostTier { ga_pages: ga, swa_units: swa, mtp, copier });
            }
            Err(CopierError::Unsupported(why)) => return Err(why),
            Err(CopierError::Pin(why)) => {
                eprintln!("mimo26f cache tiers: cannot pin {ga} pages and {swa} units for the host tier ({why}); trying half");
                last = why;
            }
        }
    }
    Err(format!("pinning host memory failed: {last}"))
}

/// Test and mock copier: every device or host page holds one value; copies complete at once and are logged.
#[derive(Default)]
pub struct MemoryCopier {
    pub device: Mutex<HashMap<(PoolName, u32), u64>>,
    pub host: Mutex<HashMap<(PoolName, u32), u64>>,
    pub log: Mutex<Vec<(bool, PoolName, usize)>>,
}

impl MemoryCopier {
    /// What a device page holds before anything wrote it: a value only it has, so a load-back into another one
    /// shows where its bytes came from.
    pub fn seed(pool: PoolName, index: u32) -> u64 {
        let tag = if pool == PoolName::Kv { 1 } else { 2 };
        (tag << 32) | u64::from(index)
    }

    /// The value a device page holds now.
    pub fn device_value(&self, pool: PoolName, index: u32) -> u64 {
        self.device.lock().unwrap_or_else(|e| e.into_inner()).get(&(pool, index)).copied().unwrap_or_else(|| Self::seed(pool, index))
    }

    /// A step wrote a device page.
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

/// One device KV tensor whose pages the host tier copies: page `p` is `page_bytes` bytes at `base + p *
/// page_bytes` (the pools are `[slot][head][dim]` bf16, so a page is 128 slots of every head).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// The model layer, or [`LAYERS`] + `k` for draft head `k`.
    pub layer: usize,
    /// The values; else the keys.
    pub values: bool,
    /// Device address of page 0.
    pub base: u64,
    pub page_bytes: usize,
    /// Pages the tensor holds.
    pub pages: usize,
}

/// The device side of the two host pools: a full-attention host page holds one page of each of `ga` back to back
/// in this order (the nine full-attention layers, ascending, keys then values), a sliding-window host unit one
/// page of each of `swa` (the 39 sliding-window layers likewise, then with MTP the three draft heads).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostRegions {
    pub ga: Vec<Region>,
    pub swa: Vec<Region>,
}

/// One strided copy between a region and a host pool: `rows` consecutive pages of the region (`width` bytes each,
/// contiguous on the device) and the region's place in `rows` consecutive host items (`host_pitch` bytes apart).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageCopy {
    pub device: u64,
    pub host: u64,
    pub width: usize,
    pub host_pitch: usize,
    pub rows: usize,
}

impl HostRegions {
    /// The regions of a rank's pools: `layer_kv[l] = (k, v)` of every layer (the per-layer pools,
    /// [`super::s2::S2Rank::own_kv_pools`]), the full-attention ones of `ga_pool_pages` pages and the
    /// sliding-window ones of `swa_pool_pages`, and `heads[k] = (k, v)` of every draft head (none without MTP;
    /// their pools have the sliding-window pool's pages).
    pub fn new(layer_kv: &[(DevPtr, DevPtr)], ga_pool_pages: usize, swa_pool_pages: usize, heads: &[(DevPtr, DevPtr)]) -> Result<Self, String> {
        if layer_kv.len() != LAYERS {
            return Err(format!("host tier: {} layer pools, not {LAYERS}", layer_kv.len()));
        }
        if !heads.is_empty() && heads.len() != MTP_HEADS {
            return Err(format!("host tier: {} draft head pools, not {MTP_HEADS}", heads.len()));
        }
        if ga_pool_pages == 0 || swa_pool_pages == 0 {
            return Err("host tier: a pool without pages".into());
        }
        let page = PAGE as usize;
        let mut out = HostRegions { ga: Vec::new(), swa: Vec::new() };
        for (layer, &(k, v)) in layer_kv.iter().enumerate() {
            let kv_heads = AttnShape::of_layer(layer).kv_heads;
            let (list, pages) = if FULL_ATTENTION_LAYERS.contains(&layer) { (&mut out.ga, ga_pool_pages) } else { (&mut out.swa, swa_pool_pages) };
            list.push(Region { layer, values: false, base: k, page_bytes: page * kv_heads * QK_DIM * 2, pages });
            list.push(Region { layer, values: true, base: v, page_bytes: page * kv_heads * V_DIM * 2, pages });
        }
        let (k_slot, v_slot) = slot_bytes();
        for (head, &(k, v)) in heads.iter().enumerate() {
            let layer = LAYERS + head;
            out.swa.push(Region { layer, values: false, base: k, page_bytes: page * k_slot, pages: swa_pool_pages });
            out.swa.push(Region { layer, values: true, base: v, page_bytes: page * v_slot, pages: swa_pool_pages });
        }
        if let Some(r) = out.ga.iter().chain(&out.swa).find(|r| r.base == 0) {
            return Err(format!("host tier: layer {} has no {} pool", r.layer, if r.values { "value" } else { "key" }));
        }
        Ok(out)
    }

    /// Whether the sliding-window units carry the draft heads' pages.
    pub fn mtp(&self) -> bool {
        self.swa.iter().any(|r| r.layer >= LAYERS)
    }

    /// The regions of `pool`'s host items, in host order.
    pub fn of(&self, pool: PoolName) -> Result<&[Region], String> {
        match pool {
            PoolName::Kv => Ok(&self.ga),
            PoolName::Swa => Ok(&self.swa),
            other => Err(format!("MiMo-V2.6-Flash has no {other:?} host pool")),
        }
    }

    /// Bytes of one host item of `pool`: one page of each of its regions.
    pub fn item_bytes(&self, pool: PoolName) -> Result<usize, String> {
        Ok(self.of(pool)?.iter().map(|r| r.page_bytes).sum())
    }

    /// The copies of `pairs[i] = (device page, host item)` of `pool`, its host pool's item 0 at `host_base` and
    /// `host_items` items long: one per region and run of pairs consecutive on both sides, the runs in order and
    /// each run's regions in host order. A pair outside either side is refused before any copy is listed.
    pub fn copies(&self, pool: PoolName, pairs: &[(u32, u32)], host_base: u64, host_items: u32) -> Result<Vec<PageCopy>, String> {
        let regions = self.of(pool)?;
        let item = self.item_bytes(pool)?;
        if let Some(&(d, h)) = pairs.iter().find(|&&(d, h)| h >= host_items || regions.iter().any(|r| d as usize >= r.pages)) {
            return Err(format!("{pool:?}: device page {d} or host item {h} is outside the pools ({host_items} host items)"));
        }
        let mut copies = Vec::new();
        let mut i = 0;
        while i < pairs.len() {
            let (d, h) = (u64::from(pairs[i].0), u64::from(pairs[i].1));
            let mut run = 1;
            while i + run < pairs.len() && (u64::from(pairs[i + run].0), u64::from(pairs[i + run].1)) == (d + run as u64, h + run as u64) {
                run += 1;
            }
            let mut offset = 0u64;
            for r in regions {
                copies.push(PageCopy { device: r.base + d * r.page_bytes as u64, host: host_base + h * item as u64 + offset, width: r.page_bytes, host_pitch: item, rows: run });
                offset += r.page_bytes as u64;
            }
            i += run;
        }
        Ok(copies)
    }
}

/// A CUDA failure on the copy path is a device failure: the worker stops and the group fails, as for any other
/// failed launch on the rank (the trait's stream and event calls have no error to return).
fn device_failure(what: &str, why: impl std::fmt::Display) -> ! {
    panic!("mimo26f host tier: {what} failed: {why}")
}

/// One of a [`CudaCopier`]'s two side streams.
pub struct SideStream(usize);

/// An event of a [`CudaCopier`].
pub struct CopyEvent(Event);

// SAFETY: an opaque driver handle; the runtime's event calls are thread-safe and the cache makes them from the
// rank's worker thread.
unsafe impl Sync for CopyEvent {}

/// The device's page copier ([`super::Device::host_copier`] on CUDA): the two host pools, pinned at start-up, two
/// non-blocking side streams, and runtime-API copies only, no kernel: one `cudaMemcpy2DAsync` per region and run
/// of consecutive pages ([`HostRegions::copies`]).
///
/// The ordering is the cache framework's: a submission records a start event on the engine stream (stream `None`,
/// the one stream every launch of the rank uses), its side stream waits for it, the copies follow on the side
/// stream and a finish event is recorded after them; a load-back's consumer makes the engine stream wait for its
/// finish event (`cudaStreamWaitEvent`, on the device). Nothing here blocks the host except the trait's
/// `synchronize` calls (flush, error paths, shutdown) and the drop.
///
/// The engine stream belongs to the device, which outlives the rank's cache and with it this copier.
pub struct CudaCopier {
    regions: HostRegions,
    /// `ga_pages` full-attention host pages and `swa_units` sliding-window host units.
    ga: PinnedHost,
    swa: PinnedHost,
    ga_pages: u32,
    swa_units: u32,
    /// The engine stream (a view, not owned).
    engine: Stream,
    /// The side streams: the framework's transfer engine asks for its device-to-host stream, then its
    /// host-to-device stream; they are handed out in turn.
    sides: [Stream; 2],
    handed: AtomicUsize,
}

// SAFETY: the streams are opaque driver handles and the pinned pools plain memory; the runtime's calls are
// thread-safe, and the cache calls the copier from the rank's worker thread only.
unsafe impl Sync for CudaCopier {}

impl CudaCopier {
    /// Pins `ga_pages` full-attention host pages and `swa_units` sliding-window host units for the pools of
    /// `regions` (whose units carry the draft heads' pages when `mtp`) and makes the side streams, against the
    /// engine stream `engine` (the device's raw stream). [`CopierError::Pin`] when the driver refuses the pinned
    /// memory (a smaller tier may pin); [`CopierError::Unsupported`] when the regions' pages are not the ones the
    /// cache sizes its host pools by, or the side streams cannot be made.
    pub fn new(regions: HostRegions, engine: *mut c_void, ga_pages: u32, swa_units: u32, mtp: bool) -> Result<Self, CopierError> {
        let ga_item = regions.item_bytes(PoolName::Kv).map_err(CopierError::Unsupported)?;
        let swa_item = regions.item_bytes(PoolName::Swa).map_err(CopierError::Unsupported)?;
        if regions.mtp() != mtp || ga_item as u64 != ga_page_bytes() || swa_item as u64 != swa_unit_bytes(mtp) {
            return Err(CopierError::Unsupported(format!(
                "the device's pools give {ga_item} B full-attention pages and {swa_item} B sliding-window units{}, the cache sizes \
                 {} B and {} B",
                if regions.mtp() { " with the draft heads' pages" } else { "" },
                ga_page_bytes(),
                swa_unit_bytes(mtp)
            )));
        }
        if engine.is_null() {
            return Err(CopierError::Unsupported("the device has no engine stream".into()));
        }
        let side = || Stream::new_nonblocking().map_err(|e| CopierError::Unsupported(format!("cannot make the host tier's copy streams: {e}")));
        let sides = [side()?, side()?];
        let pin = |items: u32, item: usize| -> Result<PinnedHost, CopierError> {
            let bytes = (items as usize).checked_mul(item).ok_or_else(|| CopierError::Pin(format!("{items} items of {item} B overflow")))?;
            PinnedHost::alloc(bytes).map_err(|e| CopierError::Pin(format!("{bytes} B: {e}")))
        };
        let ga = pin(ga_pages, ga_item)?;
        let swa = pin(swa_units, swa_item)?;
        Ok(Self { regions, ga, swa, ga_pages, swa_units, engine: Stream::from_raw(engine), sides, handed: AtomicUsize::new(0) })
    }

    /// The host pool of `pool` and its items.
    fn host(&self, pool: PoolName) -> Result<(&PinnedHost, u32), String> {
        match pool {
            PoolName::Kv => Ok((&self.ga, self.ga_pages)),
            PoolName::Swa => Ok((&self.swa, self.swa_units)),
            other => Err(format!("MiMo-V2.6-Flash has no {other:?} host pool")),
        }
    }

    /// The bytes of `pool`'s host items, for a reader that knows no copy is in flight (the round-trip test).
    pub fn host_bytes(&self, pool: PoolName) -> Result<&[u8], String> {
        Ok(self.host(pool)?.0.as_slice())
    }

    /// A side stream, or for `None` the engine stream, which no graph capture may see a host-tier event or wait
    /// on (the cache runs between steps, never inside a capture window).
    fn stream(&self, stream: Option<&SideStream>) -> &Stream {
        match stream {
            Some(s) => &self.sides[s.0],
            None => {
                if CaptureGuard::active() {
                    device_failure("an engine-stream event or wait", "it is inside a graph capture window");
                }
                &self.engine
            }
        }
    }
}

impl PageCopier for CudaCopier {
    type Stream = SideStream;
    type Event = CopyEvent;
    fn new_stream(&self) -> SideStream {
        SideStream(self.handed.fetch_add(1, Ordering::Relaxed) % self.sides.len())
    }
    fn new_event(&self, enable_timing: bool) -> CopyEvent {
        let made = if enable_timing { Event::new_timing() } else { Event::new_disable_timing() };
        CopyEvent(made.unwrap_or_else(|e| device_failure("event creation", e)))
    }
    fn record(&self, event: &CopyEvent, stream: Option<&SideStream>) {
        event.0.record(self.stream(stream)).unwrap_or_else(|e| device_failure("event record", e))
    }
    /// `None`: the engine stream waits, on the device (the forward after a load-back).
    fn wait_event(&self, stream: Option<&SideStream>, event: &CopyEvent) {
        self.stream(stream).wait(&event.0).unwrap_or_else(|e| device_failure("stream wait", e))
    }
    fn query(&self, event: &CopyEvent) -> bool {
        event.0.query().unwrap_or_else(|e| device_failure("event query", e))
    }
    /// Flush and error paths only: an event recorded now, waited on.
    fn synchronize(&self, stream: &SideStream) {
        let event = PageCopier::new_event(self, false);
        PageCopier::record(self, &event, Some(stream));
        PageCopier::synchronize_event(self, &event);
    }
    fn synchronize_event(&self, event: &CopyEvent) {
        event.0.sync().unwrap_or_else(|e| device_failure("event synchronize", e))
    }
    fn copy(&self, stream: &SideStream, to_host: bool, pool: PoolName, pairs: &[(u32, u32)]) -> Result<(), String> {
        let (pinned, items) = self.host(pool)?;
        let side = &self.sides[stream.0];
        for c in self.regions.copies(pool, pairs, pinned.as_ptr() as u64, items)? {
            let (device, host) = (c.device as *mut c_void, c.host as *mut c_void);
            // SAFETY: `copies` keeps every row inside its region's pool and its host item inside the pinned pool;
            // both outlive the copy (the drop waits for the side streams), and the framework orders the pages'
            // other readers and writers around it with its start and finish events.
            let done = unsafe {
                if to_host {
                    d2h_2d_async(side, host, c.host_pitch, device, c.width, c.width, c.rows)
                } else {
                    h2d_2d_async(side, device, c.width, host, c.host_pitch, c.width, c.rows)
                }
            };
            done.map_err(|e| format!("{pool:?} {}: {e}", if to_host { "backup" } else { "load-back" }))?;
        }
        Ok(())
    }
}

impl Drop for CudaCopier {
    /// Copies in flight read or write the pinned pools: they finish before the pools are freed.
    fn drop(&mut self) {
        for side in &self.sides {
            if let Ok(done) = Event::new_disable_timing() {
                if done.record(side).is_ok() {
                    let _ = done.sync();
                }
            }
        }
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

    fn transfer(pool: PoolName, device: Tensor, host: Tensor) -> L2Transfer {
        L2Transfer { pool, host_indices: host, device_indices: device, layer_mapper: None, draft_depth: None }
    }

    #[test]
    fn a_backup_and_its_load_back_move_whole_pages_of_both_pools() {
        let backend = HostTierBackend::new(MemoryCopier::default());
        backend.copier().set_device(PoolName::Kv, 5, 55);
        backend.copier().set_device(PoolName::Kv, 9, 99);
        backend.copier().set_device(PoolName::Swa, 3, 33);
        backend.backup_from_device_all_layer(&(), &transfer(PoolName::Kv, page_slots(&[5, 9]), page_slots(&[0, 1]))).unwrap();
        backend.backup_from_device_all_layer(&(), &transfer(PoolName::Swa, page_slots(&[3]), page_slots(&[7]))).unwrap();
        // Load back into other device pages.
        backend.load_to_device_per_layer(&(), &transfer(PoolName::Kv, page_slots(&[2, 4]), page_slots(&[0, 1])), 0).unwrap();
        backend.load_to_device_per_layer(&(), &transfer(PoolName::Swa, page_slots(&[1]), page_slots(&[7])), 0).unwrap();
        let c = backend.copier();
        assert_eq!((c.device_value(PoolName::Kv, 2), c.device_value(PoolName::Kv, 4), c.device_value(PoolName::Swa, 1)), (55, 99, 33));
        assert_eq!(*c.log.lock().unwrap(), vec![(true, PoolName::Kv, 2), (true, PoolName::Swa, 1), (false, PoolName::Kv, 2), (false, PoolName::Swa, 1)]);
        assert!(backend.load_to_device_per_layer(&(), &transfer(PoolName::Kv, page_slots(&[2]), page_slots(&[0])), 1).is_err(), "one layer");
        // A host page never backed up is not loaded.
        assert!(backend.load_to_device_per_layer(&(), &transfer(PoolName::Swa, page_slots(&[1]), page_slots(&[8])), 0).is_err());
    }

    #[test]
    fn partial_pages_draft_pools_and_other_pools_are_refused() {
        let backend = HostTierBackend::new(MemoryCopier::default());
        let partial = Tensor::from_slice(&(0..100).collect::<Vec<u32>>());
        for pool in [PoolName::Kv, PoolName::Swa] {
            assert!(backend.backup_from_device_all_layer(&(), &transfer(pool, partial.shallow_clone(), partial.shallow_clone())).is_err(), "{pool:?}");
        }
        let shifted = Tensor::from_slice(&(1..129).collect::<Vec<u32>>());
        assert!(backend.backup_from_device_all_layer(&(), &transfer(PoolName::Kv, shifted, page_slots(&[0]))).is_err(), "not one pool page");
        let mut draft = transfer(PoolName::Swa, page_slots(&[1]), page_slots(&[1]));
        draft.draft_depth = Some(0);
        assert!(backend.backup_from_device_all_layer(&(), &draft).is_err(), "the draft pages travel in the sliding-window units");
        assert!(backend.backup_from_device_all_layer(&(), &transfer(PoolName::Mamba, page_slots(&[1]), page_slots(&[1]))).is_err());
        assert_eq!((backend.host_layer_num(PoolName::Kv), backend.host_layer_num(PoolName::Swa), backend.host_layer_num(PoolName::Mamba)), (1, 1, 0));
        assert!(backend.copier().log.lock().unwrap().is_empty(), "nothing refused was copied");
    }

    #[test]
    fn the_host_pages_and_units_hold_the_pools_pages() {
        assert_eq!(ga_token_bytes(), 23_040);
        assert_eq!(ga_page_bytes(), 2_949_120);
        assert_eq!((swa_token_bytes(false), swa_token_bytes(true)), (199_680, 215_040));
        assert_eq!((swa_unit_bytes(false), swa_unit_bytes(true)), (25_559_040, 27_525_120));
    }

    #[test]
    fn a_host_budget_splits_into_pages_and_units() {
        assert_eq!(host_split(0, 16, true), None);
        assert_eq!(host_split(74_711_039, 16, true), None, "less than one unit and its pages");
        // Twice the default full-attention pool (8,192 pages) and a unit per 16 pages: 76.5 GB a rank.
        assert_eq!(host_split(76_504_104_960, 16, true), Some((16_384, 1_024)));
        // Twice the pool of 2,519,040 resident tokens (19,680 pages): 183.8 GB a rank.
        assert_eq!(host_split(183_789_158_400, 16, true), Some((39_360, 2_460)));
        assert_eq!(host_split(64 << 30, 16, true), Some((14_704, 919)));
        for (ratio, mtp) in [(1, false), (16, false), (32, true)] {
            let (ga, swa) = host_split(64 << 30, ratio, mtp).unwrap();
            assert_eq!(ga, swa * ratio);
            assert!(u64::from(ga) * ga_page_bytes() + u64::from(swa) * swa_unit_bytes(mtp) <= 64 << 30);
        }
    }

    #[test]
    fn the_host_tier_needs_the_prefix_cache_and_a_unit_per_rank() {
        let on = plan_tiers(8 * 76_504_104_960, true, 16, true, 8);
        assert_eq!((on.ga_pages, on.swa_units, on.off_reason.as_deref()), (16_384, 1_024, None));
        assert_eq!(on.bytes_per_rank(true), 76_504_104_960);
        assert!(on.log[0].contains("16384 full-attention pages"), "{:?}", on.log);
        let off = plan_tiers(512 << 30, false, 16, true, 8);
        assert_eq!((off.ga_pages, off.swa_units, off.log.len()), (0, 0, 1));
        assert!(off.off_reason.unwrap().contains("prefix_cache = false"));
        let zero = plan_tiers(0, true, 16, true, 8);
        assert_eq!((zero.off_reason.as_deref(), zero.log.len()), (Some("host tier size is 0"), 0), "no line for the default");
        let small = plan_tiers(8 * 74_711_039, true, 16, true, 8);
        assert_eq!((small.ga_pages, small.swa_units), (0, 0));
        assert!(small.off_reason.unwrap().contains("less than one sliding-window unit"));
    }

    #[test]
    fn a_failed_pin_halves_the_tier_and_a_device_without_copies_stays_device_only() {
        let mut asked = Vec::new();
        let t = pin_host_tier(1_024, 64, true, |ga, swa| {
            asked.push((ga, swa));
            if ga > 300 {
                Err(CopierError::Pin("out of pinned memory".into()))
            } else {
                Ok(AnyCopier::new(MemoryCopier::default()))
            }
        })
        .unwrap();
        assert_eq!((t.ga_pages, t.swa_units, t.mtp), (256, 16, true));
        assert_eq!(asked, vec![(1_024, 64), (512, 32), (256, 16)]);
        assert_eq!(t.pinned_bytes(), 256 * ga_page_bytes() + 16 * swa_unit_bytes(true));
        let e = pin_host_tier(1_024, 64, true, |_, _| Err(CopierError::Pin("no".into()))).err().unwrap();
        assert!(e.contains("pinning host memory failed"), "{e}");
        let mut calls = 0;
        let e = pin_host_tier(1_024, 64, true, |_, _| {
            calls += 1;
            Err(CopierError::Unsupported("fake: none".into()))
        })
        .err()
        .unwrap();
        assert_eq!((e.as_str(), calls), ("fake: none", 1));
    }

    /// The `(k, v)` pool addresses of every layer, and of the draft heads.
    type Pools = (Vec<(u64, u64)>, Vec<(u64, u64)>);

    /// Distinct addresses standing in for every layer's pools and `heads` draft heads' pools: `(k, v)` of layer
    /// (or `LAYERS` + head) `l` at `(2l + 1) << 32` and `(2l + 2) << 32`.
    fn fake_pools(heads: usize) -> Pools {
        let pool = |l: usize| (((2 * l + 1) as u64) << 32, ((2 * l + 2) as u64) << 32);
        ((0..LAYERS).map(pool).collect(), (LAYERS..LAYERS + heads).map(pool).collect())
    }

    #[test]
    fn the_regions_are_every_pools_tensors_in_host_order() {
        let (layers, heads) = fake_pools(MTP_HEADS);
        let with = HostRegions::new(&layers, 8_192, 3_063, &heads).unwrap();
        let without = HostRegions::new(&layers, 8_192, 3_063, &[]).unwrap();
        assert_eq!((with.ga.len(), with.swa.len(), without.ga.len(), without.swa.len()), (18, 84, 18, 78));
        assert_eq!((with.mtp(), without.mtp()), (true, false));
        // The pages the cache sizes its host pools by.
        assert_eq!(with.item_bytes(PoolName::Kv).unwrap() as u64, ga_page_bytes());
        assert_eq!(with.item_bytes(PoolName::Swa).unwrap() as u64, swa_unit_bytes(true));
        assert_eq!(without.item_bytes(PoolName::Swa).unwrap() as u64, swa_unit_bytes(false));
        // Full attention: 4 heads, 196,608 B of keys and 131,072 B of values a page; sliding window and draft
        // heads: 8 heads, 393,216 B and 262,144 B.
        let ga_layers: Vec<usize> = with.ga.iter().step_by(2).map(|r| r.layer).collect();
        assert_eq!(ga_layers, FULL_ATTENTION_LAYERS.to_vec());
        assert_eq!(with.ga[0], Region { layer: 0, values: false, base: 1 << 32, page_bytes: 196_608, pages: 8_192 });
        assert_eq!(with.ga[1], Region { layer: 0, values: true, base: 2 << 32, page_bytes: 131_072, pages: 8_192 });
        assert_eq!(with.swa[0], Region { layer: 1, values: false, base: 3 << 32, page_bytes: 393_216, pages: 3_063 });
        assert_eq!(with.swa[83], Region { layer: 50, values: true, base: 102 << 32, page_bytes: 262_144, pages: 3_063 });
        assert!(with.swa[..78].iter().all(|r| r.layer < LAYERS && !FULL_ATTENTION_LAYERS.contains(&r.layer)));
        assert_eq!(with.swa[..78], without.swa[..]);
        // Refused: a missing layer, some of the draft heads only, a pool never allocated, another pool.
        assert!(HostRegions::new(&layers[..47], 8_192, 3_063, &[]).is_err());
        assert!(HostRegions::new(&layers, 8_192, 3_063, &heads[..2]).is_err());
        let mut holed = layers.clone();
        holed[5].1 = 0;
        assert!(HostRegions::new(&holed, 8_192, 3_063, &[]).is_err());
        assert!(with.of(PoolName::Mamba).is_err());
    }

    #[test]
    fn a_run_of_consecutive_pages_is_one_copy_per_region() {
        let (layers, heads) = fake_pools(MTP_HEADS);
        let r = HostRegions::new(&layers, 64, 16, &heads).unwrap();
        let item = ga_page_bytes() as usize;
        let base = 0x7000_0000_0000u64;
        // Device pages 3, 4 to host pages 5, 6 (one run), then 9 to 0, then 10 to 2 (not consecutive on the host).
        let copies = r.copies(PoolName::Kv, &[(3, 5), (4, 6), (9, 0), (10, 2)], base, 8).unwrap();
        assert_eq!(copies.len(), 3 * 18);
        assert_eq!(copies[0], PageCopy { device: (1 << 32) + 3 * 196_608, host: base + 5 * item as u64, width: 196_608, host_pitch: item, rows: 2 });
        assert_eq!(copies[1], PageCopy { device: (2 << 32) + 3 * 131_072, host: base + 5 * item as u64 + 196_608, width: 131_072, host_pitch: item, rows: 2 });
        assert_eq!(copies[17].host + copies[17].width as u64, base + 6 * item as u64, "the last region ends its host page");
        assert_eq!((copies[18].rows, copies[18].host, copies[36].host), (1, base, base + 2 * item as u64));
        assert_eq!(copies.iter().map(|c| c.width * c.rows).sum::<usize>(), 4 * item);
        // A sliding-window unit: one copy per region, the 84 regions filling the unit.
        let unit = r.copies(PoolName::Swa, &[(7, 1)], base, 2).unwrap();
        assert_eq!((unit.len(), unit.iter().map(|c| c.width).sum::<usize>() as u64), (84, swa_unit_bytes(true)));
        assert_eq!((unit[0].device, unit[0].host), ((3 << 32) + 7 * 393_216, base + swa_unit_bytes(true)));
        assert_eq!(unit[83].host + unit[83].width as u64, base + 2 * swa_unit_bytes(true));
        // A pair outside a pool lists nothing.
        assert!(r.copies(PoolName::Kv, &[(3, 5), (64, 6)], base, 8).is_err(), "a device page past the pool");
        assert!(r.copies(PoolName::Kv, &[(3, 8)], base, 8).is_err(), "a host page past the pool");
        assert!(r.copies(PoolName::Swa, &[(16, 0)], base, 2).is_err());
        assert!(r.copies(PoolName::Mamba, &[(1, 0)], base, 2).is_err());
        assert!(r.copies(PoolName::Kv, &[], base, 8).unwrap().is_empty());
    }

    /// `copies` applied as `cudaMemcpy2DAsync` applies them, on host memory standing in for the device and for the
    /// host pool (the addresses being offsets into each).
    fn apply(copies: &[PageCopy], to_host: bool, device: &mut [u8], host: &mut [u8]) {
        for c in copies {
            for row in 0..c.rows {
                let (d, h) = (c.device as usize + row * c.width, c.host as usize + row * c.host_pitch);
                if to_host {
                    host[h..h + c.width].copy_from_slice(&device[d..d + c.width]);
                } else {
                    device[d..d + c.width].copy_from_slice(&host[h..h + c.width]);
                }
            }
        }
    }

    #[test]
    fn strided_copies_bring_back_the_pages_they_saved() {
        // Three regions of different widths, five pages each, one after another in `device`.
        let mut regions = Vec::new();
        let mut end = 0u64;
        for (i, width) in [6usize, 4, 10].into_iter().enumerate() {
            regions.push(Region { layer: i, values: false, base: end, page_bytes: width, pages: 5 });
            end += 5 * width as u64;
        }
        let table = HostRegions { ga: regions.clone(), swa: Vec::new() };
        let item = table.item_bytes(PoolName::Kv).unwrap();
        let at = |r: &Region, page: usize| r.base as usize + page * r.page_bytes;
        let mut device: Vec<u8> = (0..end as usize).map(|i| (i % 251) as u8 + 1).collect();
        let saved = device.clone();
        let mut host = vec![0u8; 4 * item];
        // Device pages 1, 2, 4 to host pages 2, 3, 0.
        let pairs: [(u32, u32); 3] = [(1, 2), (2, 3), (4, 0)];
        let out = table.copies(PoolName::Kv, &pairs, 0, 4).unwrap();
        assert_eq!(out.len(), 2 * regions.len(), "two runs");
        apply(&out, true, &mut device, &mut host);
        for &(d, h) in &pairs {
            let mut offset = h as usize * item;
            for r in &regions {
                assert_eq!(&host[offset..][..r.page_bytes], &saved[at(r, d as usize)..][..r.page_bytes]);
                offset += r.page_bytes;
            }
        }
        // The device zeroed, host pages 0, 2, 3 go back into device pages 3, 0, 1.
        device.fill(0);
        let back: [(u32, u32); 3] = [(3, 0), (0, 2), (1, 3)];
        apply(&table.copies(PoolName::Kv, &back, 0, 4).unwrap(), false, &mut device, &mut host);
        for r in &regions {
            for (now, was) in [(3, Some(4)), (0, Some(1)), (1, Some(2)), (2, None), (4, None)] {
                let want = was.map_or_else(|| vec![0u8; r.page_bytes], |p| saved[at(r, p)..][..r.page_bytes].to_vec());
                assert_eq!(&device[at(r, now)..][..r.page_bytes], &want[..], "region {} page {now}", r.layer);
            }
        }
    }

    /// Page `page` of region `region` of the pool tagged `tag`, as the round trip fills it: no zero byte.
    fn pattern(tag: usize, region: usize, page: usize, len: usize) -> Vec<u8> {
        (0..len).map(|i| (1 + (tag * 97 + region * 31 + page * 7 + i) % 251) as u8).collect()
    }

    /// The device copier on GPU 0 with the real page geometry: pages of both pools filled with known bytes go to
    /// the host and come back into other pages, driven as the cache framework drives the backend (a start event on
    /// the engine stream, the copies on a side stream after it, a finish event there, the engine stream waiting on
    /// it). A copy on the engine stream after the load's wait reads the loaded bytes.
    #[test]
    #[ignore = "needs a CUDA device: cargo test --release -p mimo26f-engine cuda_copier -- --ignored"]
    fn the_cuda_copier_round_trips_pages_through_pinned_memory() {
        use mimo26f_kernels::host::{d2d_async, set_device, DeviceBuf};
        fn at(bufs: &mut [DeviceBuf], base: u64) -> &mut DeviceBuf {
            bufs.iter_mut().find(|b| b.ptr() as u64 == base).expect("a pool of the table")
        }
        assert!(!mimo26f_kernels::is_stub_build(), "a declarations-only build has no device");
        set_device(0).unwrap();
        let engine = Stream::new_nonblocking().unwrap();
        let (ga_pool, swa_pool, page) = (5usize, 4usize, PAGE as usize);
        let mut bufs: Vec<DeviceBuf> = Vec::new();
        let mut alloc = |bytes: usize| -> u64 {
            let b = DeviceBuf::alloc(bytes).unwrap();
            let p = b.ptr() as u64;
            bufs.push(b);
            p
        };
        let layer_kv: Vec<(u64, u64)> = (0..LAYERS)
            .map(|l| {
                let kv_heads = AttnShape::of_layer(l).kv_heads;
                let pages = if FULL_ATTENTION_LAYERS.contains(&l) { ga_pool } else { swa_pool };
                (alloc(pages * page * kv_heads * QK_DIM * 2), alloc(pages * page * kv_heads * V_DIM * 2))
            })
            .collect();
        let (k_slot, v_slot) = slot_bytes();
        let heads: Vec<(u64, u64)> = (0..MTP_HEADS).map(|_| (alloc(swa_pool * page * k_slot), alloc(swa_pool * page * v_slot))).collect();
        let regions = HostRegions::new(&layer_kv, ga_pool, swa_pool, &heads).unwrap();
        let pools = [(PoolName::Kv, 1usize), (PoolName::Swa, 2)];
        for (pool, tag) in pools {
            for (ri, r) in regions.of(pool).unwrap().iter().enumerate() {
                let bytes: Vec<u8> = (0..r.pages).flat_map(|p| pattern(tag, ri, p, r.page_bytes)).collect();
                at(&mut bufs, r.base).write(0, &bytes).unwrap();
            }
        }
        let backend = HostTierBackend::new(CudaCopier::new(regions.clone(), engine.as_raw(), 4, 3, true).unwrap());
        let (backup, load) = (backend.new_stream(), backend.new_stream());
        let submit = |stream: &SideStream, to_host: bool, pool: PoolName, pairs: &[(u32, u32)]| -> CopyEvent {
            let (device, host): (Vec<u32>, Vec<u32>) = pairs.iter().copied().unzip();
            let start = backend.new_event(false);
            backend.record(&start, None);
            backend.wait_event(Some(stream), &start);
            let t = L2Transfer { pool, host_indices: page_slots(&host), device_indices: page_slots(&device), layer_mapper: None, draft_depth: None };
            let done = if to_host { backend.backup_from_device_all_layer(stream, &t) } else { backend.load_to_device_per_layer(stream, &t, 0) };
            done.unwrap();
            let finish = backend.new_event(false);
            backend.record(&finish, Some(stream));
            backend.wait_event(None, &finish);
            finish
        };
        // Full-attention pages 1, 2, 3 to host pages 2, 3, 0 (a run and a single); sliding-window pages 2, 3 to
        // units 1, 2 (a run).
        let (ga_backup, swa_backup) = ([(1u32, 2u32), (2, 3), (3, 0)], [(2u32, 1u32), (3, 2)]);
        let saved = [submit(&backup, true, PoolName::Kv, &ga_backup), submit(&backup, true, PoolName::Swa, &swa_backup)];
        saved.iter().for_each(|e| backend.synchronize_event(e));
        for (pool, tag, pairs) in [(PoolName::Kv, 1usize, &ga_backup[..]), (PoolName::Swa, 2, &swa_backup[..])] {
            let host = backend.copier().host_bytes(pool).unwrap();
            let item = regions.item_bytes(pool).unwrap();
            for &(d, h) in pairs {
                let mut offset = h as usize * item;
                for (ri, r) in regions.of(pool).unwrap().iter().enumerate() {
                    assert!(host[offset..][..r.page_bytes] == pattern(tag, ri, d as usize, r.page_bytes)[..], "{pool:?} host {h} region {ri}");
                    offset += r.page_bytes;
                }
            }
        }
        for pool in [PoolName::Kv, PoolName::Swa] {
            for r in regions.of(pool).unwrap() {
                at(&mut bufs, r.base).write(0, &vec![0u8; r.pages * r.page_bytes]).unwrap();
            }
        }
        // Host pages 0, 2, 3 into full-attention pages 4, 0, 1 (a single and a run); units 1, 2 into sliding-window
        // pages 0, 1.
        let loaded = [submit(&load, false, PoolName::Kv, &[(4, 0), (0, 2), (1, 3)]), submit(&load, false, PoolName::Swa, &[(0, 1), (1, 2)])];
        // Ordered after the loads by the engine stream's waits alone: a copy of full-attention region 0's page 4.
        let r0 = regions.ga[0];
        let mut scratch = DeviceBuf::alloc(r0.page_bytes).unwrap();
        unsafe { d2d_async(&engine, scratch.ptr_mut(), (r0.base + 4 * r0.page_bytes as u64) as *const c_void, r0.page_bytes) }.unwrap();
        let fence = Event::new_disable_timing().unwrap();
        fence.record(&engine).unwrap();
        fence.sync().unwrap();
        let mut got = vec![0u8; r0.page_bytes];
        scratch.read(0, &mut got).unwrap();
        assert!(got == pattern(1, 0, 3, r0.page_bytes), "the engine stream read a loaded page before its load finished");
        loaded.iter().for_each(|e| backend.synchronize_event(e));
        // Every page: what the load put there, or zero.
        let want = [
            (PoolName::Kv, 1usize, vec![(0usize, Some(1usize)), (1, Some(2)), (2, None), (3, None), (4, Some(3))]),
            (PoolName::Swa, 2, vec![(0, Some(2)), (1, Some(3)), (2, None), (3, None)]),
        ];
        for (pool, tag, pages) in want {
            for (ri, r) in regions.of(pool).unwrap().iter().enumerate() {
                let mut now = vec![0u8; r.pages * r.page_bytes];
                at(&mut bufs, r.base).read(0, &mut now).unwrap();
                for &(p, was) in &pages {
                    let want = was.map_or_else(|| vec![0u8; r.page_bytes], |w| pattern(tag, ri, w, r.page_bytes));
                    assert!(now[p * r.page_bytes..][..r.page_bytes] == want[..], "{pool:?} region {ri} page {p}");
                }
            }
        }
    }
}
