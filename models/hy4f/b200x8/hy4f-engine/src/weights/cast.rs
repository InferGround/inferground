//! The load-time BF16 -> FP8 cast of the checkpoint's BF16 linears (the FP8 path for
//! every linear).
//!
//! Hy4f's checkpoint keeps a set of linears in BF16 (q_a, kv_a, q_b, the shared experts, the
//! indexer's wq_b and wk, and layer 0's dense FFN, o_proj and linear_gate). Except the ones the
//! revert table serves at the checkpoint's BF16 (`super::BF16_REVERT`; 231 as shipped,
//! `super::EXPECTED_BF16_REVERT_WEIGHTS`),
//! they take the same FP8 path as the checkpoint's FP8 linears: the loader casts each one on the host
//! with [`hy4f_kernels::fp8::per_block_cast_to_fp8_ue8m0_host`] (SGLang's `per_block_cast_to_fp8`
//! with UE8M0 scales, bit-exact on 289 tensors in gate 2) and hands the device pack an FP8
//! weight plus an F32 block-scale grid, which the pack requantizes as it does any FP8 weight
//! (the two steps together equal SGLang's cast and requant byte for
//! byte). No device entry takes a cast linear's weight in BF16.
//!
//! The cast produces both halves at once, but the loader's callers ask for the weight and its
//! `.weight_scale` separately, often from different threads. [`CastCache`] casts each tensor
//! once, whichever half is asked for first, hands each half out once and then forgets the
//! tensor; a half asked for again is cast again.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use hy4f_kernels::fp8::{per_block_cast_to_fp8_ue8m0_host, scale_grid, Fp8Error};

use super::plan::PlanEntry;
use crate::{Error, Result};

/// The two halves the cast of one BF16 tensor produces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CastOutput {
    /// FP8 E4M3 bytes, row-major `[n, k]`.
    pub weight: Vec<u8>,
    /// F32 block scales (powers of two), row-major `[ceil(n / 128), ceil(k / 128)]`, little endian.
    pub scale: Vec<u8>,
}

/// Which half of a cast tensor a caller reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastHalf {
    Weight,
    Scale,
}

/// Bytes of the F32 scale grid the cast of an `[n, k]` tensor produces.
pub fn cast_scale_bytes(n: usize, k: usize) -> u64 {
    let (nb, kb) = scale_grid(n, k);
    (nb * kb * 4) as u64
}

/// The host CPU use and wall time of the load-time casts (the stage records
/// them, since 8 ranks casting at once can disturb other lines' timed jobs on the host). Every
/// successful [`cast_bf16_to_fp8`] adds its tensor, its elements and its thread's CPU time, and
/// widens the window from the first cast's start to the last cast's end. Measurement only: no
/// cast reads it. A worker prints it once, as [`load_line`], before its ready event.
pub mod timing {
    use std::sync::Mutex;

    /// What the casts so far add up to (nanoseconds).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Totals {
        pub tensors: u64,
        pub elements: u64,
        /// The casting threads' CPU time inside the casts (CLOCK_THREAD_CPUTIME_ID).
        pub thread_cpu_ns: u64,
        /// The first cast's start and the last cast's end (CLOCK_MONOTONIC).
        pub first_start_ns: Option<u64>,
        pub last_end_ns: u64,
    }

    static TOTALS: Mutex<Totals> =
        Mutex::new(Totals { tensors: 0, elements: 0, thread_cpu_ns: 0, first_start_ns: None, last_end_ns: 0 });

    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }
    /// Linux `struct rusage`: the user and system `timeval`s, then 14 longs.
    #[repr(C)]
    struct Rusage {
        utime: [i64; 2],
        stime: [i64; 2],
        rest: [i64; 14],
    }
    extern "C" {
        fn clock_gettime(clock: i32, value: *mut Timespec) -> i32;
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }
    const CLOCK_MONOTONIC: i32 = 1;
    const CLOCK_THREAD_CPUTIME_ID: i32 = 3;

    fn clock_ns(clock: i32) -> u64 {
        let mut t = Timespec { tv_sec: 0, tv_nsec: 0 };
        if unsafe { clock_gettime(clock, &mut t) } != 0 {
            return 0;
        }
        (t.tv_sec as u64).saturating_mul(1_000_000_000).saturating_add(t.tv_nsec as u64)
    }

    /// The process's CPU time so far, user plus system, every thread (getrusage RUSAGE_SELF).
    pub fn process_cpu_ns() -> u64 {
        let mut u = Rusage { utime: [0; 2], stime: [0; 2], rest: [0; 14] };
        if unsafe { getrusage(0, &mut u) } != 0 {
            return 0;
        }
        let ns = |tv: [i64; 2]| (tv[0] as u64).saturating_mul(1_000_000_000).saturating_add(tv[1] as u64 * 1000);
        ns(u.utime).saturating_add(ns(u.stime))
    }

    /// The monotonic and the thread CPU clock at the start of one cast.
    pub(super) fn start() -> (u64, u64) {
        (clock_ns(CLOCK_MONOTONIC), clock_ns(CLOCK_THREAD_CPUTIME_ID))
    }

    /// Book one finished cast of `elements` elements that started at `started`.
    pub(super) fn finish((start, thread_start): (u64, u64), elements: u64) {
        let thread_cpu = clock_ns(CLOCK_THREAD_CPUTIME_ID).saturating_sub(thread_start);
        let end = clock_ns(CLOCK_MONOTONIC);
        let mut t = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
        t.tensors += 1;
        t.elements = t.elements.saturating_add(elements);
        t.thread_cpu_ns = t.thread_cpu_ns.saturating_add(thread_cpu);
        t.first_start_ns = Some(t.first_start_ns.map_or(start, |first| first.min(start)));
        t.last_end_ns = t.last_end_ns.max(end);
    }

    pub fn totals() -> Totals {
        *TOTALS.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// One line for the load's record: `HY4F_LOAD_CAST {json}` with the rank, the tensors and elements
/// cast, the casts' wall time (`wall_s`, first start to last end), the casting threads' CPU time
/// inside them (`thread_cpu_s`) and the process's CPU time so far (`process_cpu_s`, every thread,
/// getrusage).
pub fn load_line(rank: u8) -> String {
    let t = timing::totals();
    let s = |ns: u64| ns as f64 / 1e9;
    let wall = t.first_start_ns.map_or(0, |first| t.last_end_ns.saturating_sub(first));
    let fields = serde_json::json!({
        "rank": rank, "tensors": t.tensors, "elements": t.elements, "wall_s": s(wall),
        "thread_cpu_s": s(t.thread_cpu_ns), "process_cpu_s": s(timing::process_cpu_ns()),
    });
    format!("HY4F_LOAD_CAST {fields}")
}

/// Cast the BF16 tensor `name` (`raw`, little endian, `[n, k]`) to FP8 E4M3 with F32 block scales.
pub fn cast_bf16_to_fp8(name: &str, raw: &[u8], n: usize, k: usize) -> Result<CastOutput> {
    let started = timing::start();
    let out = cast_untimed(name, raw, n, k)?;
    timing::finish(started, (n * k) as u64);
    Ok(out)
}

fn cast_untimed(name: &str, raw: &[u8], n: usize, k: usize) -> Result<CastOutput> {
    let elements = n
        .checked_mul(k)
        .ok_or_else(|| Error::new(format!("cast: {name}: [{n}, {k}] overflows")))?;
    if raw.len() != elements * 2 {
        return Err(Error::new(format!(
            "cast: {name}: {} bytes read, a BF16 [{n}, {k}] tensor has {}",
            raw.len(),
            elements * 2
        )));
    }
    let x: Vec<u16> = raw
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    let (nb, kb) = scale_grid(n, k);
    let mut weight = vec![0u8; elements];
    let mut scale = vec![0f32; nb * kb];
    per_block_cast_to_fp8_ue8m0_host(&x, n, k, &mut weight, &mut scale).map_err(|e| match e {
        Fp8Error::NonFinite { index } => Error::new(format!(
            "cast: {name}: non-finite BF16 value at row {}, column {} (the checkpoint's own value)",
            index / k,
            index % k
        )),
        other => Error::new(format!("cast: {name}: {other}")),
    })?;
    let scale = scale.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok(CastOutput { weight, scale })
}

#[derive(Default)]
struct CastSlot {
    cast: bool,
    weight: Option<Vec<u8>>,
    scale: Option<Vec<u8>>,
}

/// One cast per tensor, whichever half is read first (see the module documentation).
#[derive(Default)]
pub struct CastCache {
    slots: Mutex<HashMap<String, Arc<Mutex<CastSlot>>>>,
}

impl std::fmt::Debug for CastCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CastCache").field("held", &self.held()).finish()
    }
}

impl CastCache {
    /// The `half` of tensor `name`, from `cast` (called at most once per pair of reads; a
    /// half read a second time calls it again).
    pub fn take<F>(&self, name: &str, half: CastHalf, cast: F) -> Result<Vec<u8>>
    where
        F: Fn() -> Result<CastOutput>,
    {
        let slot = {
            let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(slots.entry(name.to_string()).or_default())
        };
        let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
        if !s.cast {
            let out = cast()?;
            s.weight = Some(out.weight);
            s.scale = Some(out.scale);
            s.cast = true;
        }
        let got = match half {
            CastHalf::Weight => s.weight.take(),
            CastHalf::Scale => s.scale.take(),
        };
        let spent = s.weight.is_none() && s.scale.is_none();
        drop(s);
        if spent {
            let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            if slots.get(name).is_some_and(|current| Arc::ptr_eq(current, &slot)) {
                slots.remove(name);
            }
        }
        match got {
            Some(bytes) => Ok(bytes),
            None => {
                let out = cast()?;
                Ok(match half {
                    CastHalf::Weight => out.weight,
                    CastHalf::Scale => out.scale,
                })
            }
        }
    }

    /// Tensors with a half still held (both halves read releases a tensor).
    pub fn held(&self) -> usize {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// The `half` the loader serves for the cast entry `entry`, its BF16 bytes read by `read`
/// (called at most once per pair of halves, see [`CastCache`]). The cast's output must have
/// the sizes the plan declared for the entry.
pub fn read_cast_entry<R>(casts: &CastCache, entry: &PlanEntry, half: CastHalf, read: R) -> Result<Vec<u8>>
where
    R: Fn() -> Result<Vec<u8>>,
{
    let name = entry.name.as_str();
    let source = entry
        .cast_from
        .as_ref()
        .ok_or_else(|| Error::new(format!("cast: {name} is not a cast entry")))?;
    let (n, k) = entry
        .shape_2d()
        .ok_or_else(|| Error::new(format!("cast: {name}: shape {:?} is not two-dimensional", entry.shape)))?;
    let scale_bytes = entry
        .scale
        .as_ref()
        .ok_or_else(|| Error::new(format!("cast: {name}: the plan declares no scale for a cast entry")))?
        .bytes;
    casts.take(name, half, || {
        let raw = read()?;
        if raw.len() as u64 != source.bytes {
            return Err(Error::new(format!(
                "cast: {name}: {} bytes read, the checkpoint declares {}",
                raw.len(),
                source.bytes
            )));
        }
        let out = cast_bf16_to_fp8(name, &raw, n as usize, k as usize)?;
        if out.weight.len() as u64 != entry.bytes || out.scale.len() as u64 != scale_bytes {
            return Err(Error::new(format!(
                "cast: {name}: the cast gave {} + {} bytes, the plan declares {} + {}",
                out.weight.len(),
                out.scale.len(),
                entry.bytes,
                scale_bytes
            )));
        }
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    #[test]
    fn the_cast_is_the_kernels_crate_cast() {
        let (n, k) = (130, 260);
        let values: Vec<f32> = (0..n * k).map(|i| ((i % 97) as f32 - 48.0) * 0.37).collect();
        let raw = bf16_bytes(&values);
        let out = cast_bf16_to_fp8("t", &raw, n, k).unwrap();
        let x: Vec<u16> = raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let (nb, kb) = scale_grid(n, k);
        let (mut q, mut s) = (vec![0u8; n * k], vec![0f32; nb * kb]);
        per_block_cast_to_fp8_ue8m0_host(&x, n, k, &mut q, &mut s).unwrap();
        assert_eq!(out.weight, q);
        assert_eq!(out.scale, s.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        assert_eq!(out.scale.len() as u64, cast_scale_bytes(n, k));
        // A partial grid on both axes (kv_a's 576 rows give 5 row blocks).
        assert_eq!((nb, kb), (2, 3));
        assert_eq!(cast_scale_bytes(576, 6144), 5 * 48 * 4);
    }

    #[test]
    fn a_non_finite_value_and_a_wrong_length_are_refused_by_name() {
        let mut values = vec![1.0f32; 4 * 8];
        values[8 + 3] = f32::NAN;
        let e = cast_bf16_to_fp8("model.layers.1.self_attn.q_a_proj.weight", &bf16_bytes(&values), 4, 8)
            .unwrap_err()
            .to_string();
        assert!(e.contains("q_a_proj") && e.contains("row 1, column 3"), "{e}");
        let e = cast_bf16_to_fp8("t", &[0u8; 6], 2, 2).unwrap_err().to_string();
        assert!(e.contains("6 bytes"), "{e}");
    }

    #[test]
    fn one_cast_whichever_half_is_read_first_and_released_after_both() {
        let cache = CastCache::default();
        let calls = AtomicUsize::new(0);
        let cast = || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(CastOutput { weight: vec![1, 2], scale: vec![3, 4, 5, 6] })
        };
        assert_eq!(cache.take("a", CastHalf::Scale, cast).unwrap(), vec![3, 4, 5, 6]);
        assert_eq!(cache.held(), 1);
        assert_eq!(cache.take("a", CastHalf::Weight, cast).unwrap(), vec![1, 2]);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.held(), 0);
        // A half read again is cast again.
        assert_eq!(cache.take("a", CastHalf::Weight, cast).unwrap(), vec![1, 2]);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn parallel_readers_share_one_cast() {
        let cache = CastCache::default();
        let calls = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for i in 0..16 {
                let (cache, calls) = (&cache, &calls);
                scope.spawn(move || {
                    let name = format!("t{}", i / 2);
                    let half = if i % 2 == 0 { CastHalf::Weight } else { CastHalf::Scale };
                    cache
                        .take(&name, half, || {
                            calls.fetch_add(1, Ordering::SeqCst);
                            Ok(CastOutput { weight: vec![i as u8], scale: vec![0; 4] })
                        })
                        .unwrap();
                });
            }
        });
        assert_eq!(calls.load(Ordering::SeqCst), 8);
        assert_eq!(cache.held(), 0);
    }

    fn cast_entry(n: u64, k: u64) -> PlanEntry {
        use crate::weights::{Dtype, LinearProj, ScaleInfo, TensorRole};
        let (nb, kb) = scale_grid(n as usize, k as usize);
        PlanEntry {
            name: "model.layers.1.self_attn.q_a_proj.weight".to_string(),
            role: TensorRole::Fp8Linear { layer: 1, proj: LinearProj::QA },
            shard: "fixture".to_string(),
            dtype: Dtype::F8E4M3,
            shape: vec![n, k],
            bytes: n * k,
            scale: Some(ScaleInfo { dtype: Dtype::F32, shape: vec![nb as u64, kb as u64], bytes: (nb * kb * 4) as u64 }),
            cast_from: Some(crate::weights::CastSource { dtype: Dtype::BF16, bytes: n * k * 2 }),
        }
    }

    #[test]
    fn a_cast_entry_serves_both_halves_from_one_read() {
        let (n, k) = (130u64, 256u64);
        let values: Vec<f32> = (0..n * k).map(|i| ((i % 89) as f32 - 44.0) * 0.11).collect();
        let raw = bf16_bytes(&values);
        let entry = cast_entry(n, k);
        let casts = CastCache::default();
        let reads = AtomicUsize::new(0);
        let read = || {
            reads.fetch_add(1, Ordering::SeqCst);
            Ok(raw.clone())
        };
        let weight = read_cast_entry(&casts, &entry, CastHalf::Weight, read).unwrap();
        let scale = read_cast_entry(&casts, &entry, CastHalf::Scale, read).unwrap();
        let want = cast_bf16_to_fp8(&entry.name, &raw, n as usize, k as usize).unwrap();
        assert_eq!((weight, scale), (want.weight, want.scale));
        assert_eq!(reads.load(Ordering::SeqCst), 1);
        assert_eq!(casts.held(), 0);
    }

    #[test]
    fn a_cast_entry_refuses_a_short_read_a_wrong_plan_and_a_plain_entry() {
        let (n, k) = (128u64, 128u64);
        let raw = bf16_bytes(&vec![0.5f32; (n * k) as usize]);
        let casts = CastCache::default();
        let entry = cast_entry(n, k);
        let e = read_cast_entry(&casts, &entry, CastHalf::Weight, || Ok(raw[..10].to_vec())).unwrap_err();
        assert!(e.to_string().contains("10 bytes read"), "{e}");
        let mut wrong = cast_entry(n, k);
        wrong.bytes += 1;
        let e = read_cast_entry(&casts, &wrong, CastHalf::Weight, || Ok(raw.clone())).unwrap_err();
        assert!(e.to_string().contains("the plan declares"), "{e}");
        let mut plain = cast_entry(n, k);
        plain.cast_from = None;
        let e = read_cast_entry(&casts, &plain, CastHalf::Weight, || Ok(raw.clone())).unwrap_err();
        assert!(e.to_string().contains("not a cast entry"), "{e}");
    }

    /// The load line: every successful cast is counted with its elements and its
    /// thread's CPU time inside a widening window. The totals belong to the process and tests run
    /// in parallel, so only growth is asserted.
    #[test]
    fn casts_are_counted_and_timed_for_the_load_line() {
        let before = timing::totals();
        let (n, k) = (256, 384);
        let values: Vec<f32> = (0..n * k).map(|i| ((i % 53) as f32 - 26.0) * 0.21).collect();
        cast_bf16_to_fp8("t", &bf16_bytes(&values), n, k).unwrap();
        let after = timing::totals();
        assert!(after.tensors > before.tensors);
        assert!(after.elements >= before.elements + (n * k) as u64);
        assert!(after.thread_cpu_ns > before.thread_cpu_ns, "the cast's own CPU time is booked");
        assert!(after.last_end_ns > after.first_start_ns.expect("a window"));
        let line = load_line(3);
        let (tag, json) = line.split_once(' ').unwrap();
        assert_eq!(tag, "HY4F_LOAD_CAST");
        let v: serde_json::Value = serde_json::from_str(json).unwrap();
        assert_eq!(v["rank"], 3);
        assert!(v["tensors"].as_u64().unwrap() >= after.tensors);
        assert!(v["elements"].as_u64().unwrap() >= after.elements);
        for key in ["wall_s", "thread_cpu_s", "process_cpu_s"] {
            assert!(v[key].as_f64().is_some_and(|x| x > 0.0), "{key}: {v}");
        }
    }

    #[test]
    fn a_failed_cast_is_not_cached() {
        let cache = CastCache::default();
        let e = cache
            .take("a", CastHalf::Weight, || Err(Error::new("boom")))
            .unwrap_err();
        assert!(e.to_string().contains("boom"));
        let ok = cache.take("a", CastHalf::Weight, || Ok(CastOutput { weight: vec![9], scale: vec![] }));
        assert_eq!(ok.unwrap(), vec![9]);
    }
}
