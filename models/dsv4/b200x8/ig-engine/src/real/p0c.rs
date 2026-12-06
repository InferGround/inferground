//! P0-c: measurement-only instrumentation for the EP decode local-expert run
//! phase, plus an opt-in cross-step cache probe.
//!
//! This module is inert on every default path:
//!   * timing is active only when IG_P0C_TIMING_OUT names a writable file;
//!   * the cache probe is active only when IG_P0C_PROBE is 1 or 2.
//! No product behavior depends on any bucket; the probe only rewrites the
//! inputs of the expert run and is documented as a timing upper bound.
//!
//! Buckets are accumulated per phase (0 = prefill, 1 = decode) so a decode
//! figure is never polluted by prefill rows. The caller-side entry points set
//! the phase; inner scopes read it from a thread local.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Bucket ids. Keep NAMES in sync; the dump writes one line per bucket.
pub const B_D2D_NORMED: usize = 0;
pub const B_D2D_SEL: usize = 1;
pub const B_D2D_W: usize = 2;
pub const B_SEL_D2H: usize = 3;
pub const B_SEL_DECODE: usize = 4;
pub const B_W_D2H: usize = 5;
pub const B_EOR_CPU: usize = 6;
pub const B_W_H2D: usize = 7;
pub const B_FP8_OUTER: usize = 8;
pub const B_ADD_ASSIGN: usize = 9;
pub const B_CSR_CPU: usize = 10;
pub const B_IDX_H2D: usize = 11;
pub const B_QUANT_CONTIG: usize = 12;
pub const B_GEMM_GATE: usize = 13;
pub const B_GEMM_UP: usize = 14;
pub const B_SWIGLU: usize = 15;
pub const B_QUANT_MID: usize = 16;
pub const B_GEMM_DOWN: usize = 17;
pub const B_SCATTER: usize = 18;
pub const B_FP8_TOTAL: usize = 19;
pub const B_Q8_XQ: usize = 20;
pub const B_GATHER_PTRS: usize = 21;
pub const B_MOE_PAIR: usize = 22;
pub const B_Q8_MID: usize = 23;
pub const B_MOE_DOWN: usize = 24;
pub const B_RUN_TOTAL: usize = 25;
pub const B_FP8_MISC: usize = 26;
pub const N_BUCKETS: usize = 27;

pub const NAMES: [&str; N_BUCKETS] = [
    "d2d_normed",
    "d2d_sel",
    "d2d_w",
    "sel_d2h",
    "sel_decode",
    "w_d2h",
    "eor_cpu",
    "w_h2d",
    "fp8_outer",
    "add_assign",
    "csr_cpu",
    "idx_h2d",
    "quant_contig",
    "gemm_gate",
    "gemm_up",
    "swiglu",
    "quant_mid",
    "gemm_down",
    "scatter",
    "fp8_total",
    "q8_xq",
    "gather_ptrs",
    "moe_pair",
    "q8_mid",
    "moe_down",
    "run_total",
    "fp8_misc",
];

const NPHASE: usize = 2;
const SLOTS: usize = NPHASE * N_BUCKETS;

static NS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static CALLS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static BYTES: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static D2H_CALLS: [AtomicU64; NPHASE] = [const { AtomicU64::new(0) }; NPHASE];
static D2H_BYTES: [AtomicU64; NPHASE] = [const { AtomicU64::new(0) }; NPHASE];
static H2D_CALLS: [AtomicU64; NPHASE] = [const { AtomicU64::new(0) }; NPHASE];
static H2D_BYTES: [AtomicU64; NPHASE] = [const { AtomicU64::new(0) }; NPHASE];
static D2D_CALLS: [AtomicU64; NPHASE] = [const { AtomicU64::new(0) }; NPHASE];
static D2D_BYTES: [AtomicU64; NPHASE] = [const { AtomicU64::new(0) }; NPHASE];

static ENABLED: OnceLock<bool> = OnceLock::new();
static PROBE: OnceLock<u8> = OnceLock::new();

thread_local! {
    static PHASE: Cell<usize> = const { Cell::new(0) };
    static CUR_LAYER: Cell<usize> = const { Cell::new(0) };
    static CUR_SLOT: Cell<usize> = const { Cell::new(0) };
}

/// True when IG_P0C_TIMING_OUT names a destination.
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| {
        std::env::var_os("IG_P0C_TIMING_OUT").is_some_and(|v| !v.is_empty())
    })
}

/// 0 = off, 1 = cache the selection/eOR/CSR host build, 2 = also skip the
/// per-slot weight upload (stale but in-bounds device data).
pub fn probe_level() -> u8 {
    *PROBE.get_or_init(|| {
        std::env::var("IG_P0C_PROBE")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0)
    })
}

/// Mark the current call as prefill (false) or decode (true). With both
/// consumers disabled this is a no-op, so the default path stores nothing.
pub fn set_phase(decode: bool) {
    if enabled() || probe_level() > 0 {
        PHASE.with(|p| p.set(usize::from(decode)));
    }
}

/// True when the last set_phase marked a one-token call. The engine's own
/// n_tok argument is the RECEIVE ROW count (fixed-recv padding makes it
/// world*n_tok at decode), so callers must set the phase from the real token
/// count and the engine must ask this instead of testing n_tok == 1.
pub fn is_decode() -> bool {
    PHASE.with(|p| p.get()) == 1
}

pub fn set_cur(layer: usize, slot: usize) {
    if enabled() || probe_level() > 0 {
        CUR_LAYER.with(|c| c.set(layer));
        CUR_SLOT.with(|c| c.set(slot));
    }
}

pub fn cur() -> (usize, usize) {
    (CUR_LAYER.with(|c| c.get()), CUR_SLOT.with(|c| c.get()))
}

fn phase() -> usize {
    PHASE.with(|p| p.get())
}

/// RAII timer for one bucket. Dropping it adds the elapsed wall clock.
pub struct Scope {
    slot: usize,
    t0: Instant,
    on: bool,
}

impl Scope {
    pub fn stop(self) {}
}

impl Drop for Scope {
    fn drop(&mut self) {
        if self.on {
            let ns = self.t0.elapsed().as_nanos() as u64;
            NS[self.slot].fetch_add(ns, Ordering::Relaxed);
            CALLS[self.slot].fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub fn scope(bucket: usize) -> Scope {
    let on = enabled();
    Scope {
        slot: phase() * N_BUCKETS + bucket,
        t0: Instant::now(),
        on,
    }
}

/// Record extra calls and bytes on a bucket (no timer).
pub fn note(bucket: usize, calls: u64, bytes: u64) {
    if enabled() {
        let slot = phase() * N_BUCKETS + bucket;
        if calls != 0 {
            CALLS[slot].fetch_add(calls, Ordering::Relaxed);
        }
        if bytes != 0 {
            BYTES[slot].fetch_add(bytes, Ordering::Relaxed);
        }
    }
}

/// Record bytes for a copy bucket and for the copy-kind totals.
pub fn copy_bytes(bucket: usize, bytes: u64, kind: usize) {
    if enabled() {
        let slot = phase() * N_BUCKETS + bucket;
        BYTES[slot].fetch_add(bytes, Ordering::Relaxed);
        let p = phase();
        let (c, b) = match kind {
            0 => (&D2H_CALLS[p], &D2H_BYTES[p]),
            1 => (&H2D_CALLS[p], &H2D_BYTES[p]),
            _ => (&D2D_CALLS[p], &D2D_BYTES[p]),
        };
        c.fetch_add(1, Ordering::Relaxed);
        b.fetch_add(bytes, Ordering::Relaxed);
    }
}

pub const KIND_D2H: usize = 0;
pub const KIND_H2D: usize = 1;
pub const KIND_D2D: usize = 2;

fn get(a: &[AtomicU64; SLOTS], phase: usize, bucket: usize) -> u64 {
    a[phase * N_BUCKETS + bucket].load(Ordering::Relaxed)
}

/// Write the accumulated buckets to IG_P0C_TIMING_OUT (no-op when unset).
pub fn dump_from_env() {
    let Ok(path) = std::env::var("IG_P0C_TIMING_OUT") else {
        return;
    };
    if path.is_empty() {
        return;
    }
    let _ = dump(&path);
}

/// Write one line per bucket per phase plus the copy-kind totals.
pub fn dump(path: &str) -> std::io::Result<()> {
    let mut out = String::new();
    for p in 0..NPHASE {
        let name = if p == 0 { "prefill" } else { "decode" };
        let inner: u64 = (0..B_FP8_MISC)
            .filter(|b| *b >= B_CSR_CPU && *b <= B_SCATTER)
            .map(|b| get(&NS, p, b))
            .sum();
        for b in 0..N_BUCKETS {
            let ns = if b == B_FP8_MISC {
                get(&NS, p, B_FP8_TOTAL).saturating_sub(inner)
            } else {
                get(&NS, p, b)
            };
            out.push_str(&format!(
                "phase={name}\tbucket={}\tns={ns}\tcalls={}\tbytes={}\n",
                NAMES[b],
                get(&CALLS, p, b),
                get(&BYTES, p, b),
            ));
        }
        out.push_str(&format!(
            "phase={name}\tcopy_kind=d2h\tcalls={}\tbytes={}\n",
            D2H_CALLS[p].load(Ordering::Relaxed),
            D2H_BYTES[p].load(Ordering::Relaxed)
        ));
        out.push_str(&format!(
            "phase={name}\tcopy_kind=h2d\tcalls={}\tbytes={}\n",
            H2D_CALLS[p].load(Ordering::Relaxed),
            H2D_BYTES[p].load(Ordering::Relaxed)
        ));
        out.push_str(&format!(
            "phase={name}\tcopy_kind=d2d\tcalls={}\tbytes={}\n",
            D2D_CALLS[p].load(Ordering::Relaxed),
            D2D_BYTES[p].load(Ordering::Relaxed)
        ));
    }
    std::fs::write(path, out)
}

/* ---- cross-step cache probe (IG_P0C_PROBE) -------------------------------- */

/// Cached host selection for one layer.
pub struct CachedSel {
    pub rows: usize,
    pub k: usize,
    pub sel: Vec<i32>,
    pub w: Vec<f32>,
}

/// Cached per-(layer, slot) expert-of-row map and weights.
pub struct CachedEor {
    pub rows: usize,
    pub k: usize,
    pub eor: Vec<i32>,
    pub wh: Vec<f32>,
}

/// Cached per-(layer, slot) contiguous CSR table and derived batch maxima.
pub struct CachedCsr {
    pub recv_rows: u32,
    pub grp: usize,
    pub n_valid: usize,
    pub m_total: usize,
    pub max_tiles: usize,
    pub max_count: usize,
    pub idx_host: Vec<i32>,
}

fn sel_map() -> &'static Mutex<HashMap<usize, Arc<CachedSel>>> {
    static M: OnceLock<Mutex<HashMap<usize, Arc<CachedSel>>>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(HashMap::new()))
}

fn eor_map() -> &'static Mutex<HashMap<(usize, usize), Arc<CachedEor>>> {
    static M: OnceLock<Mutex<HashMap<(usize, usize), Arc<CachedEor>>>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(HashMap::new()))
}

fn csr_map() -> &'static Mutex<HashMap<(usize, usize), Arc<CachedCsr>>> {
    static M: OnceLock<Mutex<HashMap<(usize, usize), Arc<CachedCsr>>>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn probe_sel_get(layer: usize, rows: usize, k: usize) -> Option<Arc<CachedSel>> {
    let m = sel_map().lock().ok()?;
    let e = m.get(&layer)?;
    if e.rows == rows && e.k == k {
        Some(Arc::clone(e))
    } else {
        None
    }
}

pub fn probe_sel_put(layer: usize, rows: usize, k: usize, sel: Vec<i32>, w: Vec<f32>) {
    if let Ok(mut m) = sel_map().lock() {
        m.insert(
            layer,
            Arc::new(CachedSel {
                rows,
                k,
                sel,
                w,
            }),
        );
    }
}

pub fn probe_eor_get(
    layer: usize,
    slot: usize,
    rows: usize,
    k: usize,
) -> Option<Arc<CachedEor>> {
    let m = eor_map().lock().ok()?;
    let e = m.get(&(layer, slot))?;
    if e.rows == rows && e.k == k {
        Some(Arc::clone(e))
    } else {
        None
    }
}

pub fn probe_eor_put(
    layer: usize,
    slot: usize,
    rows: usize,
    k: usize,
    eor: Vec<i32>,
    wh: Vec<f32>,
) {
    if let Ok(mut m) = eor_map().lock() {
        m.insert(
            (layer, slot),
            Arc::new(CachedEor {
                rows,
                k,
                eor,
                wh,
            }),
        );
    }
}

pub fn probe_csr_get(
    layer: usize,
    slot: usize,
    recv_rows: u32,
    grp: usize,
) -> Option<Arc<CachedCsr>> {
    let m = csr_map().lock().ok()?;
    let e = m.get(&(layer, slot))?;
    if e.recv_rows == recv_rows && e.grp == grp {
        Some(Arc::clone(e))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub fn probe_csr_put(
    layer: usize,
    slot: usize,
    recv_rows: u32,
    grp: usize,
    n_valid: usize,
    m_total: usize,
    max_tiles: usize,
    max_count: usize,
    idx_host: Vec<i32>,
) {
    if let Ok(mut m) = csr_map().lock() {
        m.insert(
            (layer, slot),
            Arc::new(CachedCsr {
                recv_rows,
                grp,
                n_valid,
                m_total,
                max_tiles,
                max_count,
                idx_host,
            }),
        );
    }
}
