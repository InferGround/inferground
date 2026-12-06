//! Verified production frequency asset, generated once by the frozen SG recipe.
use super::{ProCheckpoint, Result};
use serde_json::Value;
use std::{collections::BTreeMap, path::Path, process::Command, sync::Arc};
use super::pro_f32_ops::{big_packed_rows, PRO_WIDE_PACKED_ATTENTION_ROWS, PRO_WIDE_PACKED_C4_KEY_ROWS};
use crate::pro_geometry::{LONG_MAX_CONTEXT, SHORT_MAX_CONTEXT};

pub fn pro_file_sha256(path: &Path) -> Result<String> {
    let out = Command::new("sha256sum").arg("--").arg(path).output()?;
    if !out.status.success() {
        return Err("Pro asset hash command failed".into());
    }
    let text = String::from_utf8(out.stdout)?;
    let sha = text
        .split_whitespace()
        .next()
        .ok_or("Pro asset digest absent")?;
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("Pro asset digest malformed".into());
    }
    Ok(sha.into())
}
const PRODUCER_SHA: &str = "29b88fec35007c1e722904db7083505e7728efabdb72a4378b062d018c5a9a43";
const CPU_PRODUCER: &str = "SGLang-00c3b143-precompute_freqs_cis-FP32-CPU";
const CUDA_PRODUCER: &str = "SGLang-297e54fd-precompute_freqs_cis-FP32-CUDA";
const CUDA_PRODUCER_SHA: &str = "984f794a41cc3dbf0fcca29bf560c1339f3f94cc07418cb3211fca74e88abe6c";
const CUDA_UPSTREAM_HEAD: &str = "297e54fd105e974cdf401e5b4d20253a22c16f90";
const CUDA_PRO_CONFIG_SHA: &str = "5fe4568daee51c208cb8a79538eaeda090ae011ade1dee2c386aa95f569c810e";
const CUDA_MAIN_SHA: &str = "cfb67a457d1597ec1ecd066808769de2a612402f7d41489ad544e0ebc9585332";
const CUDA_COMPRESSED_SHA: &str = "a0de9dacd5e285f905c3505bf998d8c9e9cd04096d9affee36580d9331a71c41";
// Long geometry: the 1,048,576-position tables (`frequencies/1048576` of the jit-cache asset),
// SGLang 297e54fd's precompute_freqs_cis on cuda:0 of a B200 with the model's kwargs, as the
// SGLang server computes them. Their first 9472 rows are the 9472 asset byte for byte.
const LONG_CUDA_PRODUCER_SHA: &str = "d25123622ab61781cb43080f5bdde6ce5e8282790488a3f982b75105fb1bd1fd";
const LONG_CUDA_ORIGIN_JOB: &str = "longctx-v1-g1-a2-20261203-122153";
const LONG_CUDA_MAIN_SHA: &str = "4fc14ba78ee9bd20c9d63b7af974e1bfec0de279b5f5cd59fd220e6e9c9c4727";
const LONG_CUDA_COMPRESSED_SHA: &str = "05106ae8c428f59e11ea3e53aeda4e5fa8e31b554d2b30c652e0f03e074cd1e8";
/// Bytes of each long table: 1,048,576 positions x 256.
pub const LONG_FREQUENCY_TABLE_BYTES: usize = crate::pro_geometry::LONG_MAX_CONTEXT * 256;

fn valid_cuda_origin_job(job: &str) -> bool {
    let parts = job.split('-').collect::<Vec<_>>();
    parts.len() == 3
        && parts.iter().zip([8, 6, 4]).all(|(part, len)| {
            part.len() == len && part.bytes().all(|byte| byte.is_ascii_digit())
        })
}

fn verify_producer(meta: &Value, configured_positions: u64) -> Result<()> {
    let valid = match meta["producer"].as_str() {
        Some(CPU_PRODUCER) => meta["producer_sha256"].as_str() == Some(PRODUCER_SHA),
        Some(CUDA_PRODUCER) => {
            meta["schema"] == 1
                && meta["producer_sha256"] == CUDA_PRODUCER_SHA
                && meta["upstream_head"] == CUDA_UPSTREAM_HEAD
                && meta["config_sha256"] == CUDA_PRO_CONFIG_SHA
                && meta["torch_version"] == "2.14.1+cu130"
                && meta["architecture"] == "sm_100"
                && configured_positions == 1_048_576
                && meta["generated_positions"] == configured_positions
                && meta["max_context"] == 9_472
                && meta["origin_job"].as_str().is_some_and(valid_cuda_origin_job)
                && meta["tables"]["main"]["sha256"] == CUDA_MAIN_SHA
                && meta["tables"]["compressed"]["sha256"] == CUDA_COMPRESSED_SHA
        }
        _ => false,
    };
    if !valid {
        return Err("Pro production frequency provenance differs from its verified producer".into());
    }
    Ok(())
}

/// Long geometry: the environment variable naming the long frequency table directory (the
/// jit-cache asset's `frequencies/1048576`: `manifest.json`, `main.bin`, `compressed.bin`, 256 MiB
/// each), read when the long region is on (`IG_PRO_LONG_POOL_PAGES` > 0). The tables are SGLang's
/// GPU-produced ones, pinned by digest like the 9472 tables; the in-tree CPU producer
/// (`scripts/dsv4/pro-frequency-cache.py`) only documents the formula: F32 on the CPU differs
/// from the GPU at large angles (main table up to 3.9e-3, compressed 7.6e-6, SGLang 297e54fd).
pub const LONG_FREQUENCY_CACHE_ENV: &str = "IG_PRO_LONG_FREQUENCY_CACHE";

/// The extent, dtype and checkpoint identity of a frequency manifest: its table length, at
/// least `required` positions and at most the checkpoint's `configured_positions`.
fn admit_extent(meta: &Value, max: usize, configured_positions: u64, config_sha256: &str, required: usize) -> Result<()> {
    if required == 0
        || required > max
        || max as u64 > configured_positions
        || meta["dtype"] != "F32_COMPLEX_INTERLEAVED"
        || meta["rotary_dim"] != 64
        || meta["config_sha256"].as_str() != Some(config_sha256)
    {
        return Err("Pro production frequency provenance/extent/dtype mismatch".into());
    }
    Ok(())
}

/// Long geometry: admit the long table manifest (the pinned SGLang GPU tables of the full long
/// geometry, as [`verify_producer`] pins the 9472 tables) and return its length, which covers
/// `required` positions.
fn admit_long_manifest(meta: &Value, configured_positions: u64, config_sha256: &str, required: usize) -> Result<usize> {
    let max = meta["max_context"].as_u64().ok_or("Pro frequency length missing")? as usize;
    let pinned = meta["schema"] == 1
        && meta["producer"] == CUDA_PRODUCER
        && meta["producer_sha256"] == LONG_CUDA_PRODUCER_SHA
        && meta["upstream_head"] == CUDA_UPSTREAM_HEAD
        && meta["config_sha256"] == CUDA_PRO_CONFIG_SHA
        && meta["torch_version"] == "2.14.1+cu130"
        && meta["architecture"] == "sm_100"
        && meta["origin_job"] == LONG_CUDA_ORIGIN_JOB
        && configured_positions == LONG_MAX_CONTEXT as u64
        && meta["generated_positions"] == configured_positions
        && max == LONG_MAX_CONTEXT
        && meta["tables"]["main"]["sha256"] == LONG_CUDA_MAIN_SHA
        && meta["tables"]["compressed"]["sha256"] == LONG_CUDA_COMPRESSED_SHA;
    if !pinned {
        return Err("Pro long frequency provenance differs from the pinned SGLang GPU tables".into());
    }
    admit_extent(meta, max, configured_positions, config_sha256, required)?;
    Ok(max)
}

/// Long geometry: the long tables' first [`SHORT_MAX_CONTEXT`] rows are the 9472 asset's tables
/// byte for byte (both are SGLang's GPU tables; a position's values do not depend on the length).
fn check_short_prefix(tables: &BTreeMap<String, Vec<u8>>) -> Result<()> {
    for (name, sha) in [("main", CUDA_MAIN_SHA), ("compressed", CUDA_COMPRESSED_SHA)] {
        let prefix = tables.get(name).and_then(|table| table.get(..SHORT_MAX_CONTEXT * 256));
        if prefix.map(table_sha256).as_deref() != Some(sha) {
            return Err(format!("Pro long {name} frequency table's first {SHORT_MAX_CONTEXT} rows differ from the 9472 asset").into());
        }
    }
    Ok(())
}

fn table_sha256(bytes: &[u8]) -> String {
    ring::digest::digest(&ring::digest::SHA256, bytes)
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The frequency tables a [`ProRotaryCache`] holds, by role: every table a gather
/// or prefix reads (`table_role`) is one of these, and [`admit_tables`] validates
/// each one before the cache exists.
const TABLES: [&str; 2] = ["main", "compressed"];

/// The table a compression ratio's rows come from: main for ratio 0, the
/// compressed table for the C4 / C128 layers; `None` for any other ratio.
fn table_role(ratio: usize) -> Option<&'static str> {
    match ratio {
        0 => Some(TABLES[0]),
        4 | 128 => Some(TABLES[1]),
        _ => None,
    }
}

/// Read and admit every table in [`TABLES`] (`read` gets the table's file name):
/// manifest role, parameters, extent, digest, finite values and the position-zero
/// witness. Rows gathered from the admitted tables need no further finite scan
/// (`ProPreparationContext::table_rotary_rows`).
fn admit_tables(
    meta: &Value, config: &Value, max: usize, read: impl Fn(&str) -> Result<Vec<u8>>,
) -> Result<BTreeMap<String, Vec<u8>>> {
    let scaling = &config["rope_scaling"];
    let mut tables = BTreeMap::new();
    for name in TABLES {
        let t = &meta["tables"][name];
        let filename = format!("{name}.bin");
        if t["file"].as_str() != Some(filename.as_str()) {
            return Err("Pro frequency file role mismatch".into());
        }
        let params = &t["params"];
        for (key, value) in [
            ("dim", 64.0),
            (
                "base",
                config[if name == "compressed" {
                    "compress_rope_theta"
                } else {
                    "rope_theta"
                }]
                .as_f64()
                .ok_or("Pro theta absent")?,
            ),
            (
                "original_seq_len",
                if name == "compressed" {
                    scaling["original_max_position_embeddings"]
                        .as_f64()
                        .ok_or("Pro original context absent")?
                } else {
                    0.0
                },
            ),
            ("factor", scaling["factor"].as_f64().unwrap_or(1.0)),
            ("beta_fast", scaling["beta_fast"].as_f64().unwrap_or(32.0)),
            ("beta_slow", scaling["beta_slow"].as_f64().unwrap_or(1.0)),
        ] {
            if params[key].as_f64() != Some(value) {
                return Err(format!("Pro frequency parameter {key} mismatch").into());
            }
        }
        let bytes = read(&filename)?;
        if bytes.len() != max * 256
            || t["bytes"].as_u64() != Some(bytes.len() as u64)
            || t["sha256"].as_str() != Some(table_sha256(&bytes).as_str())
            || bytes
                .chunks_exact(4)
                .any(|b| u32::from_le_bytes(b.try_into().unwrap()) & 0x7f800000 == 0x7f800000)
        {
            return Err("Pro frequency bytes/digest/finite-value mismatch".into());
        }
        for pair in bytes[..256].chunks_exact(8) {
            if pair != [1f32.to_le_bytes(), 0f32.to_le_bytes()].concat() {
                return Err("Pro position-zero frequency witness failed".into());
            }
        }
        tables.insert(name.into(), bytes);
    }
    Ok(tables)
}

pub struct ProRotaryCache {
    tables: BTreeMap<String, Vec<u8>>,
    pub max_context: usize,
    pub manifest: Value,
}
impl ProRotaryCache {
    pub fn load(source: &ProCheckpoint, root: &Path, required: usize) -> Result<Self> {
        let meta: Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json"))?)?;
        let max = meta["max_context"]
            .as_u64()
            .ok_or("Pro frequency length missing")? as usize;
        let config = &source.config.raw;
        let configured_positions = config["max_position_embeddings"].as_u64().unwrap_or(0);
        verify_producer(&meta, configured_positions)?;
        admit_extent(&meta, max, configured_positions, &pro_file_sha256(&source.root().join("config.json"))?, required)?;
        let tables = admit_tables(&meta, config, max, |file| Ok(std::fs::read(root.join(file))?))?;
        Ok(Self {
            tables,
            max_context: max,
            manifest: meta,
        })
    }

    /// Long geometry: the long frequency tables in `root` (the jit-cache asset's
    /// `frequencies/1048576`, see [`LONG_FREQUENCY_CACHE_ENV`]), holding at least `required`
    /// positions. The short geometry keeps its own tables ([`Self::load`], the 9472 asset, which
    /// the M8192 full prefill bridges need at exactly 9472 rows); the long tables' first 9472
    /// rows are those tables byte for byte.
    pub fn load_long(source: &ProCheckpoint, root: &Path, required: usize) -> Result<Self> {
        let meta: Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json"))?)?;
        let config = &source.config.raw;
        let configured_positions = config["max_position_embeddings"].as_u64().unwrap_or(0);
        let config_sha256 = pro_file_sha256(&source.root().join("config.json"))?;
        let max = admit_long_manifest(&meta, configured_positions, &config_sha256, required)?;
        let tables = admit_tables(&meta, config, max, |file| Ok(std::fs::read(root.join(file))?))?;
        check_short_prefix(&tables)?;
        Ok(Self { tables, max_context: max, manifest: meta })
    }

    /// Long geometry: the long tables (from [`LONG_FREQUENCY_CACHE_ENV`], at least `required`
    /// positions) when the long region is on (`IG_PRO_LONG_POOL_PAGES` > 0); `None` when it is
    /// off, without reading anything.
    pub fn load_long_if_enabled(source: &ProCheckpoint, required: usize) -> Result<Option<Self>> {
        if crate::pro_geometry::long_pool_pages()? == 0 {
            return Ok(None);
        }
        let root = std::env::var_os(LONG_FREQUENCY_CACHE_ENV).filter(|root| !root.is_empty()).ok_or_else(|| {
            format!("{} > 0 needs the long frequency tables ({LONG_FREQUENCY_CACHE_ENV})", crate::pro_geometry::LONG_POOL_PAGES_ENV)
        })?;
        Ok(Some(Self::load_long(source, Path::new(&root), required)?))
    }

    /// The whole table of `ratio`'s role (main for ratio 0, compressed for 4 and 128):
    /// `max_context` rows of 256 bytes (32 F32 complex pairs), indexed by absolute position.
    pub fn table(&self, ratio: usize) -> Result<&[u8]> {
        self.prefix_bytes(ratio, self.max_context)
    }

    /// Device bytes of both tables resident (main and compressed): 512 per position.
    pub fn device_bytes(&self) -> usize {
        TABLES.len() * self.max_context * 256
    }
    /// Borrow the already verified contiguous coefficient prefix for device
    /// residency. The fused writer indexes these rows by absolute position.
    pub(super) fn prefix_bytes(&self, ratio: usize, rows: usize) -> Result<&[u8]> {
        let role = table_role(ratio);
        if role.is_none() || rows == 0 || rows > self.max_context {
            return Err("Pro frequency prefix rows or role invalid".into());
        }
        let data = &self.tables[role.expect("checked role")];
        Ok(&data[..rows * 256])
    }

    pub fn rows(&self, ratio: usize, positions: &[u32]) -> Result<Vec<u8>> {
        self.gather_rows(ratio, positions, false)
    }

    pub(super) fn packed_attention_rows(&self, ratio: usize, positions: &[u32]) -> Result<Vec<u8>> {
        self.gather_rows(ratio, positions, true)
    }

    /// The rows of `positions` from `ratio`'s table under the narrow (up to 128
    /// rows) or the wide packed admission: `packed_attention_rows` when `wide`,
    /// else `rows`.
    pub(super) fn table_rows(&self, ratio: usize, positions: &[u32], wide: bool) -> Result<Vec<u8>> {
        self.gather_rows(ratio, positions, wide)
    }

    fn gather_rows(&self, ratio: usize, positions: &[u32], wide: bool) -> Result<Vec<u8>> {
        let rows = positions.len();
        let valid_rows = gather_rows_admitted(rows, ratio, wide);
        let role = table_role(ratio);
        if role.is_none()
            || !valid_rows
            || positions.iter().any(|&p| p as usize >= self.max_context)
        {
            return Err("Pro frequency gather positions/role invalid".into());
        }
        // One 256-byte row copy per position (H1: a byte-wise flat_map took
        // ~139 us for 1024 rows, the row copies ~7.5 us; same bytes).
        let data = &self.tables[role.expect("checked role")];
        let mut bytes = Vec::with_capacity(rows * 256);
        for &p in positions {
            bytes.extend_from_slice(&data[p as usize * 256..(p as usize + 1) * 256]);
        }
        Ok(bytes)
    }
}

/// The frequency gather's row admission: up to 128 rows; `wide`, a packed span aggregate's
/// 256 / 512 / 1024 rows (any ratio, and the 2048 / 4096 / 8192-row varlen blocks), and the M256
/// C4 keys.
fn gather_rows_admitted(rows: usize, ratio: usize, wide: bool) -> bool {
    (1..=128).contains(&rows)
        || (wide && (matches!(rows, 256 | 512 | PRO_WIDE_PACKED_ATTENTION_ROWS) || big_packed_rows(rows)
            || (rows == PRO_WIDE_PACKED_C4_KEY_ROWS && ratio == 4)))
}

/// The wide gather's admission of a packed block's rows (the CPU plan replay).
#[cfg(test)]
pub(crate) fn wide_rows_admitted(rows: usize) -> bool {
    gather_rows_admitted(rows, 0, true)
}

/// Compressed rows (completed windows) of one wide packed span that the
/// rotary gather and the wide norm / RoPE / Hadamard / QAT operators behind it
/// accept: the narrow path up to 128 rows, or exactly the M256 C4 key shape.
pub(crate) fn compressed_rows_admitted(ratio: usize, rows: usize) -> bool {
    (1..=128).contains(&rows) || (ratio == 4 && rows == PRO_WIDE_PACKED_C4_KEY_ROWS)
}

/// H1: one prefill step's rotary rows, kept per table role and exact positions
/// for the rest of the step. Every layer of a varlen / packed prefill step
/// gathers the same aggregate positions from one of two tables (main for
/// ratio 0, compressed for ratio 4 / 128), so the step gathers and uploads each
/// once instead of once per layer (the per-layer byte gather, finite scan and
/// pageable upload were ~11 ms of GPU-idle host time per 1024-row step).
///
/// A value is reused only for the same table cache, table role, admission
/// (`wide`) and positions, so it holds exactly the bytes a fresh gather would.
/// The owner creates one per step and drops it with the step; nothing crosses
/// steps.
pub(crate) struct StepRotaryMemo<V> {
    entries: Vec<StepRotaryEntry<V>>,
}

struct StepRotaryEntry<V> {
    table: Arc<ProRotaryCache>,
    role: &'static str,
    wide: bool,
    positions: Vec<u32>,
    value: V,
}

impl<V> Default for StepRotaryMemo<V> {
    fn default() -> Self {
        Self { entries: Vec::new() }
    }
}

impl<V: Clone> StepRotaryMemo<V> {
    /// The step's value for `positions` of `ratio`'s table under the `wide`
    /// admission when one was made and `reuse` accepts it, else `make`'s, kept
    /// for the rest of the step. A ratio without a table always takes `make`
    /// (whose gather refuses it).
    pub(crate) fn get_or_make(
        &mut self,
        table: &Arc<ProRotaryCache>,
        ratio: usize,
        positions: &[u32],
        wide: bool,
        reuse: impl Fn(&V) -> bool,
        make: impl FnOnce() -> Result<V>,
    ) -> Result<V> {
        let Some(role) = table_role(ratio) else {
            return make();
        };
        let found = self.entries.iter().find(|entry| {
            Arc::ptr_eq(&entry.table, table) && entry.role == role && entry.wide == wide
                && entry.positions == positions && reuse(&entry.value)
        });
        if let Some(entry) = found {
            return Ok(entry.value.clone());
        }
        let value = make()?;
        self.entries.push(StepRotaryEntry {
            table: Arc::clone(table), role, wide, positions: positions.to_vec(), value: value.clone(),
        });
        Ok(value)
    }

    /// Values the step made so far.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admits_only_the_verified_cuda_frequency_prefix() {
        let manifest = serde_json::json!({
            "schema": 1,
            "producer": CUDA_PRODUCER,
            "producer_sha256": CUDA_PRODUCER_SHA,
            "upstream_head": CUDA_UPSTREAM_HEAD,
            "config_sha256": CUDA_PRO_CONFIG_SHA,
            "torch_version": "2.14.1+cu130",
            "architecture": "sm_100",
            "origin_job": "19700101-000000-0000",
            "generated_positions": 1_048_576,
            "max_context": 9_472,
            "tables": {
                "main": {"sha256": CUDA_MAIN_SHA},
                "compressed": {"sha256": CUDA_COMPRESSED_SHA}
            }
        });
        assert!(verify_producer(&manifest, 1_048_576).is_ok());
        assert!(verify_producer(&manifest, 9_472).is_err());
        let mut bad = manifest.clone();
        bad["tables"]["compressed"]["sha256"] = CUDA_MAIN_SHA.into();
        assert!(verify_producer(&bad, 1_048_576).is_err());
        let mut bad = manifest;
        bad["origin_job"] = "../invalid".into();
        assert!(verify_producer(&bad, 1_048_576).is_err());
        let old = serde_json::json!({"producer": CPU_PRODUCER, "producer_sha256": PRODUCER_SHA});
        assert!(verify_producer(&old, 1_048_576).is_ok());
    }

    /// The long tables' manifest (`frequencies/1048576` of the jit-cache asset).
    fn long_manifest() -> Value {
        serde_json::json!({
            "schema": 1,
            "producer": CUDA_PRODUCER,
            "producer_sha256": LONG_CUDA_PRODUCER_SHA,
            "upstream_head": CUDA_UPSTREAM_HEAD,
            "config_sha256": CUDA_PRO_CONFIG_SHA,
            "torch_version": "2.14.1+cu130",
            "architecture": "sm_100",
            "origin_job": LONG_CUDA_ORIGIN_JOB,
            "generated_positions": 1_048_576,
            "max_context": 1_048_576,
            "dtype": "F32_COMPLEX_INTERLEAVED",
            "rotary_dim": 64,
            "tables": {
                "main": {"sha256": LONG_CUDA_MAIN_SHA, "bytes": LONG_FREQUENCY_TABLE_BYTES},
                "compressed": {"sha256": LONG_CUDA_COMPRESSED_SHA, "bytes": LONG_FREQUENCY_TABLE_BYTES},
            },
        })
    }

    /// Long geometry: only the pinned SGLang GPU tables of the full long geometry, covering the
    /// configured context, from the official checkpoint config; never the CPU producer's.
    #[test]
    fn long_tables_are_the_pinned_sglang_gpu_tables() {
        let manifest = long_manifest();
        let admit = |meta: &Value, required| admit_long_manifest(meta, 1_048_576, CUDA_PRO_CONFIG_SHA, required);
        assert_eq!(admit(&manifest, 1_048_576).unwrap(), 1_048_576);
        assert_eq!(admit(&manifest, 131_072).unwrap(), 1_048_576);
        assert!(admit(&manifest, 0).is_err());
        assert!(admit(&manifest, 1_048_577).is_err());
        assert!(admit_long_manifest(&manifest, 524_288, CUDA_PRO_CONFIG_SHA, 9473).is_err());
        assert!(admit_long_manifest(&manifest, 1_048_576, CUDA_MAIN_SHA, 9473).is_err());
        // Any other table, length, producer or provenance is refused: the 9472 asset's pins,
        // a shorter table, the CPU producer's tables.
        let edits: [(&str, Value); 11] = [
            ("max_context", 9472.into()),
            ("max_context", 131_072.into()),
            ("generated_positions", 9472.into()),
            ("producer", CPU_PRODUCER.into()),
            ("producer_sha256", PRODUCER_SHA.into()),
            ("producer_sha256", CUDA_PRODUCER_SHA.into()),
            ("origin_job", "20261114-191333-2297".into()),
            ("upstream_head", "00c3b143c081b9edf5b8c30b23641f91ce9dfe8b".into()),
            ("architecture", "sm_90".into()),
            ("dtype", "BF16".into()),
            ("rotary_dim", 32.into()),
        ];
        for (key, value) in edits {
            let mut bad = manifest.clone();
            bad[key] = value;
            assert!(admit(&bad, 9473).is_err(), "{key}");
        }
        for (table, sha) in [("main", CUDA_MAIN_SHA), ("compressed", CUDA_COMPRESSED_SHA), ("main", LONG_CUDA_COMPRESSED_SHA)] {
            let mut bad = manifest.clone();
            bad["tables"][table]["sha256"] = sha.into();
            assert!(admit(&bad, 9473).is_err(), "{table}");
        }
        let cpu = serde_json::json!({"producer": CPU_PRODUCER, "producer_sha256": PRODUCER_SHA, "max_context": 1_048_576,
            "config_sha256": CUDA_PRO_CONFIG_SHA, "dtype": "F32_COMPLEX_INTERLEAVED", "rotary_dim": 64});
        assert!(admit(&cpu, 9473).is_err());

        // The long tables' first 9472 rows must be the 9472 asset (here: rows that are not).
        let tables = BTreeMap::from([("main".to_string(), vec![0u8; 9472 * 256]), ("compressed".to_string(), vec![0u8; 9472 * 256])]);
        assert!(check_short_prefix(&tables).is_err());
        assert!(check_short_prefix(&BTreeMap::new()).is_err());

        // The resident size of the full long tables: 512 B per position, 512 MiB.
        let cache = ProRotaryCache {
            tables: BTreeMap::from([("main".into(), vec![0; 4 * 256]), ("compressed".into(), vec![1; 4 * 256])]),
            max_context: 4,
            manifest: Value::Null,
        };
        assert_eq!(cache.device_bytes(), 4 * 512);
        assert_eq!(cache.table(0).unwrap(), &[0; 1024]);
        assert_eq!(cache.table(128).unwrap(), cache.table(4).unwrap());
        assert!(cache.table(3).is_err());
        assert_eq!((LONG_FREQUENCY_TABLE_BYTES, 2 * LONG_FREQUENCY_TABLE_BYTES), (256 << 20, 512 << 20));
    }

    /// The real long tables (`IG_PRO_LONG_FREQUENCY_TEST_DIR`: the asset directory) pass the long
    /// admission against the checkpoint config (`IG_PRO_LONG_FREQUENCY_TEST_CONFIG`), with the
    /// 9472 asset as their first rows.
    #[test]
    #[ignore = "needs the long frequency asset (1 GiB of host memory)"]
    fn the_long_frequency_asset_passes_the_long_admission() {
        let root = std::path::PathBuf::from(std::env::var("IG_PRO_LONG_FREQUENCY_TEST_DIR").unwrap());
        let config_path = std::path::PathBuf::from(std::env::var("IG_PRO_LONG_FREQUENCY_TEST_CONFIG").unwrap());
        let config: Value = serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        let meta: Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
        let positions = config["max_position_embeddings"].as_u64().unwrap();
        let sha = pro_file_sha256(&config_path).unwrap();
        let max = admit_long_manifest(&meta, positions, &sha, 1_048_576).unwrap();
        let tables = admit_tables(&meta, &config, max, |file| Ok(std::fs::read(root.join(file))?)).unwrap();
        check_short_prefix(&tables).unwrap();
        let cache = ProRotaryCache { tables, max_context: max, manifest: meta };
        assert_eq!(cache.device_bytes(), 512 << 20);
    }

    #[test]
    fn b32_coefficients_follow_each_step_and_compressed_table_role() {
        use super::super::pro_block_attention::b32_rotary_bytes;
        let table = |base| (0..48).flat_map(|position| [base + position; 256]).collect();
        let cache = ProRotaryCache {
            tables: BTreeMap::from([("main".into(), table(0u8)), ("compressed".into(), table(100u8))]),
            max_context: 48,
            manifest: Value::Null,
        };
        let first = (0..32).collect::<Vec<_>>();
        let second = (8..40).rev().collect::<Vec<_>>();
        let main = b32_rotary_bytes(&cache, 0, &first).unwrap();
        let compressed = b32_rotary_bytes(&cache, 4, &first).unwrap();
        assert_eq!(compressed, b32_rotary_bytes(&cache, 128, &first).unwrap());
        assert_ne!(main, compressed);
        let refreshed = b32_rotary_bytes(&cache, 128, &second).unwrap();
        assert_ne!(compressed, refreshed);
        for (&position, coeff) in second.iter().zip(refreshed.chunks_exact(256)) {
            assert_eq!(coeff, cache.rows(4, &[position]).unwrap());
        }
        assert!(b32_rotary_bytes(&cache, 4, &second[..31]).is_err());
        let mut invalid = second;
        invalid[4] = 48;
        assert!(b32_rotary_bytes(&cache, 4, &invalid).is_err());
    }

    #[test]
    fn gather_is_position_and_role_sensitive() {
        let mut tables = BTreeMap::new();
        tables.insert("main".into(), vec![1; 3 * 256]);
        tables.insert(
            "compressed".into(),
            [vec![2; 256], vec![3; 256], vec![4; 256]].concat(),
        );
        let x = ProRotaryCache {
            tables,
            max_context: 3,
            manifest: Value::Null,
        };
        assert_eq!(x.prefix_bytes(0, 2).unwrap(), &[1; 512]);
        assert_eq!(
            x.prefix_bytes(128, 2).unwrap(),
            [vec![2; 256], vec![3; 256]].concat()
        );
        assert!(x.prefix_bytes(4, 4).is_err());
        assert_eq!(
            x.rows(4, &[2, 0]).unwrap(),
            [vec![4; 256], vec![2; 256]].concat()
        );
        assert_eq!(x.rows(0, &[1]).unwrap(), vec![1; 256]);
        for (role, positions) in [(3, vec![0]), (4, vec![3]), (128, vec![])] {
            assert!(x.rows(role, &positions).is_err());
        }
    }

    /// The gather before H1, byte by byte (the reference the row copies must match).
    fn bytewise_gather(cache: &ProRotaryCache, ratio: usize, positions: &[u32]) -> Vec<u8> {
        let data = &cache.tables[if ratio == 0 { "main" } else { "compressed" }];
        positions
            .iter()
            .flat_map(|&p| data[p as usize * 256..(p as usize + 1) * 256].iter().copied())
            .collect()
    }

    /// Two tables whose every row (and every byte in it) differs from the others'.
    fn distinct_cache(rows: usize, salt: u32) -> ProRotaryCache {
        let table = |role: u32| -> Vec<u8> {
            (0..rows * 256)
                .map(|i| {
                    let x = (i as u32).wrapping_mul(2_654_435_761) ^ role.wrapping_mul(40_503) ^ salt;
                    (x ^ (x >> 13)).wrapping_mul(0x5bd1_e995).to_le_bytes()[1]
                })
                .collect()
        };
        ProRotaryCache {
            tables: BTreeMap::from([("main".into(), table(1)), ("compressed".into(), table(2))]),
            max_context: rows,
            manifest: Value::Null,
        }
    }

    #[test]
    fn row_copy_gather_matches_the_bytewise_gather() {
        let cache = distinct_cache(2048, 7);
        let max = cache.max_context as u32;
        let shapes: Vec<(Vec<u32>, bool)> = vec![
            (vec![0], false),
            (vec![max - 1, 0, max - 1], false),
            ((5..12).collect(), false),
            ((0..64).map(|p| (p * 37) % max).collect(), false),
            ((900..1028).collect(), false),
            ((900..1028).collect(), true),
            ((0..256).map(|w| w * 4).collect(), true),
            ((40..296).collect(), true),
            ((300..812).collect(), true),
            ((0..1024).map(|p| (p * 613 + 11) % max).collect(), true),
            ((0..1024).map(|p| if p < 520 { p } else { 0 }).collect(), true),
        ];
        for (positions, wide) in &shapes {
            for ratio in [0, 4, 128] {
                let reference = bytewise_gather(&cache, ratio, positions);
                assert_eq!(reference.len(), positions.len() * 256);
                assert_eq!(cache.table_rows(ratio, positions, *wide).unwrap(), reference);
                let entry = if *wide { cache.packed_attention_rows(ratio, positions) } else { cache.rows(ratio, positions) };
                assert_eq!(entry.unwrap(), reference);
            }
        }
        // The admission is unchanged: no rows, too many narrow rows, an
        // unadmitted wide count, an out-of-range position or a ratio without a table.
        assert!(cache.table_rows(0, &[], true).is_err());
        assert!(cache.table_rows(0, &(0..129).collect::<Vec<_>>(), false).is_err());
        assert!(cache.table_rows(0, &(0..129).collect::<Vec<_>>(), true).is_err());
        assert!(cache.table_rows(4, &(0..1023).collect::<Vec<_>>(), true).is_err());
        assert!(cache.table_rows(0, &[max], false).is_err());
        for ratio in [1, 2, 3, 8, 64, 256] {
            assert!(cache.table_rows(ratio, &[0], false).is_err());
        }
    }

    /// The premise of skipping the finite scan of gathered rows: the load admits
    /// every table a gather or prefix reads, and refuses a table carrying any
    /// non-finite value even when its manifest digest and extent are consistent.
    #[test]
    fn load_admission_rejects_a_non_finite_value_in_every_gathered_table() {
        const MAX: usize = 6;
        let config = serde_json::json!({
            "rope_theta": 10000.0,
            "compress_rope_theta": 160000.0,
            "rope_scaling": {"original_max_position_embeddings": 65536.0, "factor": 16.0, "beta_fast": 32.0, "beta_slow": 1.0},
        });
        let finite_table = |salt: f32| -> Vec<u8> {
            (0..MAX)
                .flat_map(|row| {
                    (0..32).flat_map(move |pair| match row {
                        0 => [1.0f32, 0.0],
                        _ => {
                            let angle = salt + row as f32 * 0.37 + pair as f32 * 0.011;
                            [angle.cos(), angle.sin()]
                        }
                    })
                })
                .flat_map(f32::to_le_bytes)
                .collect()
        };
        let manifest = |files: &BTreeMap<String, Vec<u8>>| -> Value {
            let entry = |name: &str, base: f64, original: f64| {
                let bytes = &files[&format!("{name}.bin")];
                serde_json::json!({
                    "file": format!("{name}.bin"),
                    "bytes": bytes.len(),
                    "sha256": table_sha256(bytes),
                    "params": {"dim": 64.0, "base": base, "original_seq_len": original,
                               "factor": 16.0, "beta_fast": 32.0, "beta_slow": 1.0},
                })
            };
            serde_json::json!({"tables": {
                "main": entry("main", 10000.0, 0.0),
                "compressed": entry("compressed", 160000.0, 65536.0),
            }})
        };
        let admit = |files: &BTreeMap<String, Vec<u8>>| {
            admit_tables(&manifest(files), &config, MAX, |file| {
                files.get(file).cloned().ok_or_else(|| format!("no {file}").into())
            })
        };
        let files: BTreeMap<String, Vec<u8>> = TABLES
            .iter()
            .enumerate()
            .map(|(index, name)| (format!("{name}.bin"), finite_table(index as f32 + 0.5)))
            .collect();

        // The admitted tables are exactly TABLES, and every ratio a gather or a
        // prefix accepts reads one of them.
        let admitted = admit(&files).unwrap();
        assert_eq!(admitted.keys().map(String::as_str).collect::<Vec<_>>(), {
            let mut names = TABLES.to_vec();
            names.sort();
            names
        });
        for ratio in 0..=1024 {
            match table_role(ratio) {
                Some(role) => {
                    assert!(matches!(ratio, 0 | 4 | 128));
                    assert!(admitted.contains_key(role));
                }
                None => assert!(!matches!(ratio, 0 | 4 | 128)),
            }
        }
        let cache = ProRotaryCache { tables: admitted, max_context: MAX, manifest: Value::Null };
        for ratio in [0, 4, 128] {
            let role = table_role(ratio).unwrap();
            let positions = (0..MAX as u32).rev().collect::<Vec<_>>();
            assert_eq!(cache.table_rows(ratio, &positions, false).unwrap(), bytewise_gather(&cache, ratio, &positions));
            assert_eq!(cache.prefix_bytes(ratio, MAX).unwrap(), files[&format!("{role}.bin")].as_slice());
        }

        // Each table, poisoned anywhere with any non-finite F32 (the manifest
        // rewritten to the poisoned bytes' digest), is refused.
        let non_finite = [0x7fc0_0000u32, 0xffc0_0000, 0x7f80_0001, 0x7fff_ffff, 0x7f80_0000, 0xff80_0000];
        let floats = MAX * 64;
        for name in TABLES {
            let file = format!("{name}.bin");
            for bits in non_finite {
                assert!(!f32::from_bits(bits).is_finite());
                for float in [64, 64 + 1, floats / 2, floats - 1] {
                    let mut poisoned = files.clone();
                    let bytes = poisoned.get_mut(&file).unwrap();
                    bytes[float * 4..float * 4 + 4].copy_from_slice(&bits.to_le_bytes());
                    let error = admit(&poisoned).err().unwrap_or_else(|| panic!("{name} float {float} {bits:#x} admitted"));
                    assert_eq!(error.to_string(), "Pro frequency bytes/digest/finite-value mismatch");
                }
            }
        }
    }

    /// H1: a step's memo hands every layer the bytes its own per-layer gather
    /// would produce, gathering once per table role and exact positions.
    #[test]
    fn step_rows_are_the_per_layer_gather_of_every_layer() {
        use super::super::pro_block_attention::PackedSpanLayout;
        let cache = Arc::new(distinct_cache(2048, 3));
        let layouts = [
            // Two 64-row spans in the 128 bucket (narrow).
            PackedSpanLayout::new([(0..64, 0..64), (64..128, 700..764)]).unwrap(),
            // A padded second span inside the 128 bucket.
            PackedSpanLayout::new([(0..100, 0..100), (100..128, 500..520)]).unwrap(),
            // One padded 256-row span; one 512-row span.
            PackedSpanLayout::new([(0..256, 40..289)]).unwrap(),
            PackedSpanLayout::new([(0..512, 300..812)]).unwrap(),
            // Four chunks and a one-token tail padded to 8, run as 1024 (tail rows at 0).
            PackedSpanLayout::new([(0..128, 0..128), (128..256, 384..512), (256..384, 0..128),
                                   (384..512, 1024..1152), (512..520, 77..78)]).unwrap(),
            PackedSpanLayout::new([(0..1023, 0..1023), (1023..1024, 1500..1501)]).unwrap(),
        ];
        let ratios = (0..61).map(|layer| match layer {
            0 | 1 => 0,
            layer if layer % 2 == 0 => 4,
            _ => 128,
        }).collect::<Vec<_>>();
        for layout in &layouts {
            let positions = layout.positions();
            let wide = layout.wide();
            assert_eq!(positions.len(), layout.rows());
            // The varlen compressed windows of the C4 / C128 layers.
            let c4 = (0..256).map(|window| window * 4).collect::<Vec<u32>>();
            let c128 = (0..8).map(|window| window * 128).collect::<Vec<u32>>();
            let mut memo = StepRotaryMemo::<Vec<u8>>::default();
            let mut made = 0;
            for &ratio in &ratios {
                let mut lookups = vec![(positions.clone(), wide)];
                match ratio {
                    4 => lookups.push((c4.clone(), true)),
                    128 => lookups.push((c128.clone(), true)),
                    _ => {}
                }
                for (positions, wide) in lookups {
                    let rows = memo.get_or_make(&cache, ratio, &positions, wide, |_| true, || {
                        made += 1;
                        cache.table_rows(ratio, &positions, wide)
                    }).unwrap();
                    let per_layer = if wide {
                        cache.packed_attention_rows(ratio, &positions).unwrap()
                    } else {
                        cache.rows(ratio, &positions).unwrap()
                    };
                    assert_eq!(rows, per_layer);
                    assert_eq!(rows, bytewise_gather(&cache, ratio, &positions));
                }
            }
            // Main and compressed rows of the aggregate, and each window set.
            assert_eq!((made, memo.len()), (4, 4));
            // Each span's view of the shared rows is what the span alone gathers,
            // its padding rows included.
            for ratio in [0, 4] {
                let rows = memo.get_or_make(&cache, ratio, &positions, wide, |_| true, || unreachable!()).unwrap();
                for span in layout.spans() {
                    let own = (span.start..span.start + span.width).map(|p| p as u32).collect::<Vec<_>>();
                    assert_eq!(&rows[span.offset * 256..(span.offset + span.width) * 256],
                               bytewise_gather(&cache, ratio, &own).as_slice());
                }
                assert!(rows[layout.total() * 256..].chunks_exact(256)
                    .all(|row| row == bytewise_gather(&cache, ratio, &[0]).as_slice()));
            }
        }
    }

    #[test]
    fn step_rows_reuse_only_the_same_table_role_admission_and_positions() {
        let cache = Arc::new(distinct_cache(1024, 5));
        let other = Arc::new(distinct_cache(1024, 6));
        let positions = (100..356).collect::<Vec<u32>>();
        let mut memo = StepRotaryMemo::<Vec<u8>>::default();
        let mut made = 0;
        let mut get = |memo: &mut StepRotaryMemo<Vec<u8>>, table: &Arc<ProRotaryCache>, ratio, positions: &[u32], wide, reuse: bool| {
            memo.get_or_make(table, ratio, positions, wide, |_| reuse, || {
                made += 1;
                table.table_rows(ratio, positions, wide)
            })
        };
        let first = get(&mut memo, &cache, 4, &positions, true, true).unwrap();
        // C4 and C128 layers share the compressed table.
        assert_eq!(get(&mut memo, &cache, 128, &positions, true, true).unwrap(), first);
        assert_eq!(memo.len(), 1);
        // The main table, another cache, one moved position, a reordering, a
        // rejected owner: each is its own gather.
        assert_ne!(get(&mut memo, &cache, 0, &positions, true, true).unwrap(), first);
        assert_ne!(get(&mut memo, &other, 4, &positions, true, true).unwrap(), first);
        let mut moved = positions.clone();
        moved[255] += 1;
        assert_eq!(get(&mut memo, &cache, 4, &moved, true, true).unwrap(), cache.packed_attention_rows(4, &moved).unwrap());
        let mut reordered = positions.clone();
        reordered.swap(0, 1);
        assert_eq!(get(&mut memo, &cache, 4, &reordered, true, true).unwrap(), cache.packed_attention_rows(4, &reordered).unwrap());
        assert_eq!(get(&mut memo, &cache, 4, &positions, true, false).unwrap(), first);
        assert_eq!(memo.len(), 6);
        // The narrow admission still refuses 256 rows, and a ratio without a
        // table is never served from the compressed rows; neither is kept.
        assert!(get(&mut memo, &cache, 4, &positions, false, true).is_err());
        assert!(get(&mut memo, &cache, 3, &positions, true, true).is_err());
        // Narrow and wide rows of the same 128 positions are separate entries.
        let narrow = (0..128).collect::<Vec<u32>>();
        let a = get(&mut memo, &cache, 0, &narrow, false, true).unwrap();
        let b = get(&mut memo, &cache, 0, &narrow, true, true).unwrap();
        assert_eq!(a, b);
        assert_eq!(memo.len(), 8);
        drop(get);
        assert_eq!(made, 10);
    }
}
