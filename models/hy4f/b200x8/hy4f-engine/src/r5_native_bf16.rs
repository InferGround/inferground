//! DeepGEMM's deterministic BF16 kernels for Hy4f under `batch_invariant`: the head and the router
//! (not invariant in the rows on their derived paths), and, as measured
//! on one GPU against the other candidates, the indexer projection (the same
//! GEMM with a BF16 D, n 160) and the absorbed bmm (einsum "bhr,hdr->bhd" on the engine's
//! layouts, both paths).
//!
//! The arm A4 of the M-invariance step: DeepGEMM 0.2.2's `bf16_gemm_nt` with
//! `use_deterministic_algorithms(true)` (its own SM100 kernel, no split-K), invariant in the
//! number of rows and bitwise equal to the competitor's batch-invariant matmul at every M. The
//! host wrapper is `libhy4f_bf16.so` (`native/r5_deepgemm/bf16.c`, `bf16_stream.cc`); the
//! DeepGEMM entries are the process's deepgemm-runtime `_C.so`; the kernels come from the
//! deepgemm group's cache. With `batch_invariant` off, head, router, the indexer's key projection
//! and the absorbed bmm keep their derivation-baseline paths and do not call it; the projections
//! the revert table serves at the checkpoint's BF16 (`weights::BF16_REVERT`, of the shapes in
//! [`BF16_OUT_SHAPES`]; as shipped, the shared experts' of layers 1 to 77) open it in
//! both switch positions, because no other BF16 GEMM of those shapes is loaded. Its open sets
//! DeepGEMM's deterministic algorithms process-wide. In DeepGEMM 0.2.2 the flag is read by the
//! `bf16_gemm_*` entries (these GEMMs), by `einsum` only when it is asked for cuBLASLt (the absorbed
//! bmm passes `use_cublaslt` false), and by the `mega_*` entries (`mega_mhc`, `mega_gate`), which the
//! engine does not call; the FP8 GEMMs do not read it. So with the switch off it changes nothing
//! but those projections.
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use hy4f_kernels::host::{current_device_index, Stream};
use serde_json::Value;
use std::ffi::c_void;
use std::path::Path;

type Raw = *mut c_void;
type Gemm = unsafe extern "C" fn(Raw, Raw, Raw, i32, *const c_void, *const c_void, Raw, i64, i64, i64) -> i32;
type Einsum = unsafe extern "C" fn(Raw, Raw, Raw, i32, i32, *const c_void, *const c_void, Raw, i64) -> i32;
type EinsumHeads = unsafe extern "C" fn(Raw, Raw, Raw, i32, i32, i64, *const c_void, *const c_void, Raw, i64) -> i32;
type Deterministic = unsafe extern "C" fn(Raw, Raw) -> i32;
type OutSmsRule = unsafe extern "C" fn(i64, i64, i64, i64) -> i32;

/// The library's file name in the head group's `modules` and the router group's
/// `runtime_modules`.
pub(super) const LIBRARY: &str = "libhy4f_bf16.so";

pub(crate) struct Bf16Gemm {
    _module: Module,
    gemm: Gemm,
    gemm_bf16: Gemm,
    einsum: Einsum,
    einsum_heads: Option<EinsumHeads>,
    entry: Raw,
    einsum_entry: Raw,
    num_sms: Raw,
    rank: i32,
    /// `hy4f_bf16_out_sms_rule`, absent in a wrapper built before it (which refuses any lowered count).
    out_sms_rule: Option<OutSmsRule>,
}

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r5-native-bf16: {message}"))
}

impl Bf16Gemm {
    /// Load the wrapper named in `table` (the group manifest's module table) from `directory`,
    /// check that it accepts `rows` rows per call, resolve DeepGEMM's entries in the process, and
    /// switch DeepGEMM to its deterministic algorithms (read back). Before any launch or graph
    /// capture.
    pub(crate) fn open(directory: &Path, table: &Value, rows: usize) -> Result<Self> {
        let rank = current_device_index();
        if !(0..8).contains(&rank) {
            return Err(error("rank is outside DP8"));
        }
        let module = open_library(directory, table)?;
        let capacity =
            unsafe { std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(module.symbol(b"hy4f_bf16_capacity_rows\0")?) };
        if usize::try_from(unsafe { capacity() }).map_or(true, |capacity| capacity < rows) {
            return Err(error(format!("{LIBRARY} accepts fewer rows than the row budget {rows}")));
        }
        let gemm = unsafe { std::mem::transmute::<Raw, Gemm>(module.symbol(b"hy4f_bf16_gemm_nt_on_stream\0")?) };
        let gemm_bf16 = unsafe { std::mem::transmute::<Raw, Gemm>(module.symbol(b"hy4f_bf16_gemm_nt_bf16_on_stream\0")?) };
        let einsum =
            unsafe { std::mem::transmute::<Raw, Einsum>(module.symbol(b"hy4f_bf16_absorb_einsum_on_stream\0")?) };
        let einsum_heads = module
            .symbol(b"hy4f_bf16_absorb_einsum_heads_on_stream\0")
            .ok()
            .map(|sym| unsafe { std::mem::transmute::<Raw, EinsumHeads>(sym) });
        let deterministic =
            unsafe { std::mem::transmute::<Raw, Deterministic>(module.symbol(b"hy4f_bf16_deterministic\0")?) };
        let entry = Module::process_symbol(b"__tvm_ffi_bf16_gemm_nt\0")?;
        let einsum_entry = Module::process_symbol(b"__tvm_ffi_einsum\0")?;
        let num_sms = Module::process_symbol(b"__tvm_ffi_get_num_sms\0")?;
        let set = Module::process_symbol(b"__tvm_ffi_use_deterministic_algorithms\0")?;
        let get = Module::process_symbol(b"__tvm_ffi_get_deterministic_algorithms\0")?;
        let out_sms_rule = module
            .symbol(b"hy4f_bf16_out_sms_rule\0")
            .ok()
            .map(|rule| unsafe { std::mem::transmute::<Raw, OutSmsRule>(rule) });
        match unsafe { deterministic(set, get) } {
            0 => Ok(Self { _module: module, gemm, gemm_bf16, einsum, einsum_heads, entry, einsum_entry, num_sms, rank, out_sms_rule }),
            status => Err(error(format!("DeepGEMM's deterministic algorithms returned {status}"))),
        }
    }

    /// `d[m, n]` FP32 = `a[m, k]` BF16 x `b[n, k]`^T BF16 on `stream`, refused unless DeepGEMM's
    /// SM count is the device's (the engine lowers it only around a shared MLP beside the MoE combine).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm(&self, stream: &Stream, a: *const c_void, b: *const c_void, d: Raw, m: usize, n: usize, k: usize) -> Result<()> {
        self.own_rank()?;
        let status = unsafe {
            (self.gemm)(self.entry, self.num_sms, stream.as_raw(), self.rank, a, b, d, m as i64, n as i64, k as i64)
        };
        outcome(status, "bf16_gemm_nt")
    }

    /// `d[m, n]` BF16 = `a[m, k]` BF16 x `b[n, k]`^T BF16 on `stream`, (n, k) one of
    /// [`BF16_OUT_SHAPES`]: the indexer projection (wk then weights_proj, 160 x 6144) or one of layer
    /// 0's projections at the checkpoint's BF16. Another shape is refused before the call (the
    /// wrapper refuses it as well). The SM count must be the device's, except that a shared expert's
    /// two shapes also run at [`SHARED_OVERLAP_SMS`] (`hy4f_bf16_out_sms_rule`): the count the engine
    /// sets around the shared MLP it runs beside the MoE combine.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_bf16(&self, stream: &Stream, a: *const c_void, b: *const c_void, d: Raw, m: usize, n: usize, k: usize) -> Result<()> {
        if !bf16_out_shape_known(n, k) {
            return Err(error(format!("bf16_gemm_nt (BF16 out) has no cached kernel for (n, k) = ({n}, {k})")));
        }
        self.own_rank()?;
        let status = unsafe {
            (self.gemm_bf16)(self.entry, self.num_sms, stream.as_raw(), self.rank, a, b, d, m as i64, n as i64, k as i64)
        };
        outcome(status, "bf16_gemm_nt (BF16 out)")
    }

    /// The absorbed bmm of `rows` tokens on `stream`, on the memory `hy4f_capacity_absorb_bmm` uses:
    /// query (`value_path` false) the token-major q [rows, 64, 256] against the key bank into the
    /// head-major [64, rows, 512]; value the token-major latent [rows, 64, 512] against the value
    /// bank into the token-major [rows, 64, 256]. DeepGEMM's einsum "bhr,hdr->bhd" (use_cublaslt
    /// false). The SM count must be the device's.
    pub(crate) fn absorb_einsum(&self, stream: &Stream, value_path: bool, input: *const c_void, bank: *const c_void, output: Raw, rows: usize) -> Result<()> {
        self.own_rank()?;
        let status = unsafe {
            (self.einsum)(self.einsum_entry, self.num_sms, stream.as_raw(), self.rank, i32::from(value_path), input, bank,
                          output, rows as i64)
        };
        outcome(status, "einsum bhr,hdr->bhd")
    }

    /// Head-parameterized absorbed bmm (`heads` in `{32, 64}` for DSA/DFly2 vs SWA).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn absorb_einsum_heads(
        &self,
        stream: &Stream,
        value_path: bool,
        heads: usize,
        input: *const c_void,
        bank: *const c_void,
        output: Raw,
        rows: usize,
    ) -> Result<()> {
        if heads == 64 && self.einsum_heads.is_none() {
            return self.absorb_einsum(stream, value_path, input, bank, output, rows);
        }
        let call = self
            .einsum_heads
            .ok_or_else(|| error("libhy4f_bf16.so lacks hy4f_bf16_absorb_einsum_heads_on_stream"))?;
        self.own_rank()?;
        let status = unsafe {
            call(
                self.einsum_entry,
                self.num_sms,
                stream.as_raw(),
                self.rank,
                i32::from(value_path),
                heads as i64,
                input,
                bank,
                output,
                rows as i64,
            )
        };
        outcome(status, "einsum_heads bhr,hdr->bhd")
    }

    /// Whether this wrapper runs both of a shared expert's BF16-out shapes at [`SHARED_OVERLAP_SMS`] on a
    /// device of `device_sms` SMs (its `hy4f_bf16_out_sms_rule`). A wrapper built before the rule has none
    /// and refuses every lowered count, so the engine keeps such a shared expert off the combine's SMs.
    pub(crate) fn admits_shared_overlap(&self, device_sms: i32) -> bool {
        let Some(rule) = self.out_sms_rule else {
            return false;
        };
        let sms = i64::from(SHARED_OVERLAP_SMS);
        SHARED_OVERLAP_SHAPES
            .iter()
            .all(|&(n, k)| unsafe { rule(sms, i64::from(device_sms), n as i64, k as i64) } == 0)
    }

    fn own_rank(&self) -> Result<()> {
        if current_device_index() != self.rank {
            return Err(error("the GEMM runs on its own rank only"));
        }
        Ok(())
    }
}

fn outcome(status: i32, what: &str) -> Result<()> {
    match status {
        0 => Ok(()),
        -1005 => Err(error(
            "DeepGEMM's SM count is not the device's (nor, for a shared expert's BF16-out shapes, the combine \
             overlap's 84); the GEMM is refused",
        )),
        status => Err(error(format!("{what} returned {status}"))),
    }
}

/// The end of weight loading: `hy4f_bf16_empty_cache` of the `libhy4f_bf16.so` named in `table` (the
/// group manifest's module table) in `directory`: the libtorch caching allocator returns its cached,
/// unused blocks (the weight pack's ATen temporaries, `native/r5_moe/weight_pack.cc`) to the driver.
/// The allocator's reserved bytes on this device before and after, or the wrapper's status. Opens the
/// library without switching DeepGEMM's deterministic algorithms.
pub(crate) fn empty_cache(directory: &Path, table: &Value) -> Result<std::result::Result<(i64, i64), i32>> {
    type EmptyCache = unsafe extern "C" fn(i32, *mut i64, *mut i64) -> i32;
    let module = open_library(directory, table)?;
    let call = unsafe { std::mem::transmute::<Raw, EmptyCache>(module.symbol(b"hy4f_bf16_empty_cache\0")?) };
    let (mut before, mut after) = (0i64, 0i64);
    let status = unsafe { call(current_device_index(), &mut before, &mut after) };
    Ok(if status == 0 { Ok((before, after)) } else { Err(status) })
}

/// After the cache is returned: `hy4f_bf16_reserve_cache` of the same library. The libtorch caching
/// allocator takes a large segment of `large` bytes and `small` bytes in 1 MiB small-pool blocks on
/// `stream` and frees them all, so they stay cached on that stream. The allocator's reserved bytes on
/// this device before and after, or the wrapper's status.
pub(crate) fn reserve_cache(
    directory: &Path,
    table: &Value,
    stream: Raw,
    large: u64,
    small: u64,
) -> Result<std::result::Result<(i64, i64), i32>> {
    type ReserveCache = unsafe extern "C" fn(i32, Raw, i64, i64, *mut i64, *mut i64) -> i32;
    let module = open_library(directory, table)?;
    let call = unsafe { std::mem::transmute::<Raw, ReserveCache>(module.symbol(b"hy4f_bf16_reserve_cache\0")?) };
    let (large, small) = (i64::try_from(large).map_err(error)?, i64::try_from(small).map_err(error)?);
    let (mut before, mut after) = (0i64, 0i64);
    let status = unsafe { call(current_device_index(), stream, large, small, &mut before, &mut after) };
    Ok(if status == 0 { Ok((before, after)) } else { Err(status) })
}

/// The libtorch caching allocator's counters on one device (`hy4f_bf16_cache_stats`): reserved bytes
/// (segments held from the driver, in use or cached) and allocated bytes (live blocks), each current
/// and its peak since the peaks were last reset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CacheStats {
    pub(crate) reserved_current: i64,
    pub(crate) reserved_peak: i64,
    pub(crate) allocated_current: i64,
    pub(crate) allocated_peak: i64,
}

type ReadCacheStats = unsafe extern "C" fn(i32, *mut i64, *mut i64, *mut i64, *mut i64) -> i32;
type ResetCachePeaks = unsafe extern "C" fn(i32) -> i32;

/// `hy4f_bf16_cache_stats` and `hy4f_bf16_reset_cache_peaks` of the same library for this device,
/// resolved once, so a read checks no file: it costs one lock of the allocator and a copy of its
/// counters.
pub(crate) struct CacheCounters {
    _module: Module,
    read: ReadCacheStats,
    reset: ResetCachePeaks,
    device: i32,
}

impl CacheCounters {
    /// The two exports of the `libhy4f_bf16.so` named in `table` in `directory`, for the current
    /// device; a library that lacks either fails here.
    pub(crate) fn open(directory: &Path, table: &Value) -> Result<Self> {
        let module = open_library(directory, table)?;
        let read = unsafe { std::mem::transmute::<Raw, ReadCacheStats>(module.symbol(b"hy4f_bf16_cache_stats\0")?) };
        let reset =
            unsafe { std::mem::transmute::<Raw, ResetCachePeaks>(module.symbol(b"hy4f_bf16_reset_cache_peaks\0")?) };
        Ok(Self { _module: module, read, reset, device: current_device_index() })
    }

    /// The counters now, or the wrapper's status.
    pub(crate) fn read(&self) -> std::result::Result<CacheStats, i32> {
        let mut s = CacheStats::default();
        let status = unsafe {
            (self.read)(
                self.device,
                &mut s.reserved_current,
                &mut s.reserved_peak,
                &mut s.allocated_current,
                &mut s.allocated_peak,
            )
        };
        if status == 0 {
            Ok(s)
        } else {
            Err(status)
        }
    }

    /// The peaks restart from the current values, or the wrapper's status.
    pub(crate) fn reset_peaks(&self) -> std::result::Result<(), i32> {
        let status = unsafe { (self.reset)(self.device) };
        if status == 0 {
            Ok(())
        } else {
            Err(status)
        }
    }
}

/// The `libhy4f_bf16.so` named in `table` (the group manifest's module table) in `directory`,
/// checked against the manifest's size and FNV-1a 64, without switching DeepGEMM's deterministic
/// algorithms.
fn open_library(directory: &Path, table: &Value) -> Result<Module> {
    let row = &table[LIBRARY];
    let field = |key: &str| row[key].as_u64().ok_or_else(|| error(format!("the manifest lacks {LIBRARY} {key}")));
    Module::open(
        directory,
        Identity { file: LIBRARY, bytes: usize::try_from(field("bytes")?).map_err(error)?, fnv1a64: field("fnv1a64")? },
    )
}

/// The BF16-out shapes (n, k) the deepgemm group's cache holds (manifest `shapes.bf16o_gemm_nk`) and
/// `hy4f_bf16_gemm_nt_bf16` accepts (bf16.h), from the model contract: the indexer projection (the
/// rows of wk and weights_proj, 128 and 32, by the hidden size), then layer 0's projections at the
/// checkpoint's BF16 (`weights::BF16_REVERT`): the index query (wq_b, index heads times
/// index head dim by q_lora_rank), q_a with kv_a (q_lora_rank, kv_lora_rank and the rope dim by
/// hidden), q_b (heads times nope plus rope, by q_lora_rank), linear_gate (the output gate's width by
/// hidden), o_proj (hidden by heads times v_head), the dense gate and up (the dense intermediate by
/// hidden) and the dense down (hidden by the dense intermediate); and a shared expert's, for a revert
/// table that serves them at BF16: the fused gate and up (twice the MoE intermediate by hidden) and the
/// down (hidden by the MoE intermediate).
/// Shared expert BF16-out shapes admitted at [`SHARED_OVERLAP_SMS`] beside MoE combine.
pub(crate) const SHARED_OVERLAP_SHAPES: [(usize, usize); 2] = [
    (2 * crate::hy4f_contract::MOE_INTERMEDIATE as usize, crate::hy4f_contract::HIDDEN),
    (crate::hy4f_contract::HIDDEN, crate::hy4f_contract::MOE_INTERMEDIATE as usize),
];

/// Every Hy4-flash BF16-out shape `(n, k)` matching `native/r5_deepgemm/bf16.h` (`HY4F_BF16_OUT_SHAPES`).
pub(crate) const BF16_OUT_SHAPES: [(usize, usize); 24] = {
    use crate::hy4f_contract as c;
    let hidden = c::HIDDEN;
    let q_lora = c::Q_LORA_RANK as usize;
    let dsa_h = c::DSA_HEADS as usize;
    let swa_h = c::SWA_HEADS as usize;
    let q_dim = (c::QK_NOPE_DIM + c::ROPE_DIM) as usize;
    let v_dim = c::V_HEAD_DIM as usize;
    let dense = c::DENSE_INTERMEDIATE as usize;
    let dfly = c::DFLY_INTERMEDIATE as usize;
    let moe = c::MOE_INTERMEDIATE as usize;
    let latent = c::ROUTED_EXPERT_HIDDEN as usize;
    [
        (400, hidden),
        (128, hidden),
        (256, hidden),
        (16, hidden),
        (c::INDEX_HEADS as usize * c::INDEX_HEAD_DIM as usize, q_lora),
        (q_lora + c::KV_LORA_RANK as usize + c::ROPE_DIM as usize, hidden),
        (q_lora, hidden),
        ((c::KV_LORA_RANK + c::ROPE_DIM) as usize, hidden),
        (dsa_h * q_dim, q_lora),
        (swa_h * q_dim, q_lora),
        (dsa_h * v_dim, hidden),
        (swa_h * v_dim, hidden),
        (hidden, dsa_h * v_dim),
        (hidden, swa_h * v_dim),
        (dense, hidden),
        (2 * dense, hidden),
        (hidden, dense),
        (dfly, hidden),
        (2 * dfly, hidden),
        (hidden, dfly),
        (2 * moe, hidden),
        (hidden, moe),
        (latent, hidden),
        (5 * hidden, latent),
    ]
};

/// Whether `(n, k)` is one of [`BF16_OUT_SHAPES`].
pub(crate) fn bf16_out_shape_known(n: usize, k: usize) -> bool {
    BF16_OUT_SHAPES.contains(&(n, k))
}

/// The lowered DeepGEMM SM count `libhy4f_bf16.so` admits for a shared expert's two BF16-out shapes
/// (bf16.h `HY4F_BF16_SHARED_OVERLAP_SMS`): the device's 148 less the 64 the MoE combine takes beside
/// the shared MLP. Every other shape and entry runs at the device's count only.
pub(crate) const SHARED_OVERLAP_SMS: i32 = 84;

#[cfg(test)]
mod shape_tests {
    use super::{bf16_out_shape_known, BF16_OUT_SHAPES, SHARED_OVERLAP_SHAPES};

    #[test]
    fn the_bf16_out_shapes_are_the_indexer_projection_and_the_revertible_projections() {
        assert_eq!(
            BF16_OUT_SHAPES,
            [
                (400, 3072),
                (128, 3072),
                (256, 3072),
                (16, 3072),
                (2048, 1024),
                (1600, 3072),
                (1024, 3072),
                (576, 3072),
                (8192, 1024),
                (16384, 1024),
                (8192, 3072),
                (16384, 3072),
                (3072, 8192),
                (3072, 16384),
                (13824, 3072),
                (27648, 3072),
                (3072, 13824),
                (9216, 3072),
                (18432, 3072),
                (3072, 9216),
                (3072, 3072),
                (3072, 1536),
                (1536, 3072),
                (15360, 1536),
            ]
        );
        for (n, k) in BF16_OUT_SHAPES {
            assert!(bf16_out_shape_known(n, k), "({n}, {k})");
        }
        for (n, k) in [
            (4096, 18432),
            (160, 2048),
            (2624, 6144),
            (120_832, 3072),
            (512, 3072),
            (1600, 3071),
            (0, 0),
        ] {
            assert!(!bf16_out_shape_known(n, k), "({n}, {k})");
        }
    }

    #[test]
    fn the_shapes_are_the_wrapper_headers() {
        let header = include_str!("../../native/r5_deepgemm/bf16.h");
        let define = |name: &str| -> usize {
            if let Ok(v) = name.parse::<usize>() {
                return v;
            }
            let rows: Vec<&str> = header
                .lines()
                .filter_map(|line| line.strip_prefix(&format!("#define {name} ")))
                .collect();
            assert_eq!(rows.len(), 1, "{name}");
            rows[0].trim().parse().unwrap()
        };
        let pairs = [
            ("HY4F_BF16_INDEX_N", "HY4F_BF16_K"),
            ("128", "HY4F_BF16_K"),
            ("256", "HY4F_BF16_K"),
            ("16", "HY4F_BF16_K"),
            ("HY4F_BF16_INDEX_QUERY_N", "HY4F_BF16_INDEX_QUERY_K"),
            ("HY4F_BF16_QKV_A_N", "HY4F_BF16_K"),
            ("1024", "HY4F_BF16_K"),
            ("576", "HY4F_BF16_K"),
            ("HY4F_BF16_DSA_QUERY_B_N", "HY4F_BF16_QUERY_B_K"),
            ("HY4F_BF16_SWA_QUERY_B_N", "HY4F_BF16_QUERY_B_K"),
            ("HY4F_BF16_DSA_ATTENTION_GATE_N", "HY4F_BF16_K"),
            ("HY4F_BF16_SWA_ATTENTION_GATE_N", "HY4F_BF16_K"),
            ("HY4F_BF16_ATTENTION_OUT_N", "HY4F_BF16_DSA_ATTENTION_OUT_K"),
            ("HY4F_BF16_ATTENTION_OUT_N", "HY4F_BF16_SWA_ATTENTION_OUT_K"),
            ("HY4F_BF16_DENSE_GATE_UP_N", "HY4F_BF16_K"),
            ("HY4F_BF16_DENSE_GATE_UP_FUSED_N", "HY4F_BF16_K"),
            ("HY4F_BF16_DENSE_DOWN_N", "HY4F_BF16_DENSE_DOWN_K"),
            ("HY4F_BF16_DFLY_GATE_UP_N", "HY4F_BF16_K"),
            ("HY4F_BF16_DFLY_GATE_UP_FUSED_N", "HY4F_BF16_K"),
            ("HY4F_BF16_DENSE_DOWN_N", "HY4F_BF16_DFLY_DOWN_K"),
            ("HY4F_BF16_SHARED_GATE_UP_N", "HY4F_BF16_K"),
            ("HY4F_BF16_SHARED_DOWN_N", "HY4F_BF16_SHARED_DOWN_K"),
            ("HY4F_BF16_LATENT_DOWN_N", "HY4F_BF16_K"),
            ("HY4F_BF16_ENGRAM_FUSED_N", "HY4F_BF16_ENGRAM_K"),
        ];
        let header_shapes: Vec<(usize, usize)> = pairs.iter().map(|(n, k)| (define(n), define(k))).collect();
        assert_eq!(header_shapes, BF16_OUT_SHAPES);
    }

    #[test]
    fn the_shared_overlap_sm_count_is_the_wrapper_headers() {
        let header = include_str!("../../native/r5_deepgemm/bf16.h");
        let rows: Vec<&str> = header
            .lines()
            .filter_map(|line| line.strip_prefix("#define HY4F_BF16_SHARED_OVERLAP_SMS "))
            .collect();
        assert_eq!(rows, [super::SHARED_OVERLAP_SMS.to_string()]);
        let source = include_str!("../../native/r5_deepgemm/bf16.c");
        assert!(source.contains("(n == HY4F_BF16_SHARED_GATE_UP_N && k == HY4F_BF16_K) ||")
                && source.contains("(n == HY4F_BF16_SHARED_DOWN_N && k == HY4F_BF16_SHARED_DOWN_K);")
                && source.contains("return sms == HY4F_BF16_SHARED_OVERLAP_SMS && shared_expert_shape(n, k) ? 0 : -1005;"),
                "only a shared expert's two shapes run at the lowered count");
        assert_eq!(SHARED_OVERLAP_SHAPES, [(3072, 3072), (3072, 1536)]);
    }
}
