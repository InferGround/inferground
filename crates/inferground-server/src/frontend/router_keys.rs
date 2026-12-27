//! `[scheduler]` keys that tune the front end's cache-aware DP router.
//!
//! Like `forced_tool_block_eos_in_reasoning` they are reserved: every build
//! accepts them, and the resolved configuration takes them out before the
//! backend sees its table. The defaults are [`RouterConfig::default()`], the
//! values upstream's Rust launcher deploys; the keys exist so a deployment
//! (or an A/B) can set what upstream's launchers expose as
//! `--cache-threshold`, `--balance-abs-threshold`,
//! `--balance-rel-threshold`, `--eviction-interval` and `--max-tree-size`,
//! checked with upstream's ranges (sgl-model-gateway v0.5.22
//! `src/config/validation.rs:161-191`), and `router_capacity_divert`, which
//! upstream has no counterpart of, nor has `router_prefill_backlog` (its DP
//! controller's `total_tokens` method is the nearest).
//!
//! The keys are accepted and shown (`--print-config`, `/get_server_info`)
//! on every build, but they are ignored without DP routing: a backend with
//! one DP rank has no router.

use inferground_backend::ConfigTable;
pub use inferground_cache::router::CacheAwareConfig as RouterConfig;
use serde_json::Value;

/// Minimum matched fraction (0..=1) for affinity routing; ignored without
/// DP routing, as are all these keys. A match must exceed it, so 1.0 turns
/// affinity off: every request goes to the least-loaded rank, the setting
/// for a backend without a cross-request prefix cache.
pub const ROUTER_CACHE_THRESHOLD_KEY: &str = "router_cache_threshold";
/// Imbalance needs `max_load - min_load` above this (requests).
pub const ROUTER_BALANCE_ABS_THRESHOLD_KEY: &str = "router_balance_abs_threshold";
/// ...and `max_load > min_load * this` (>= 1).
pub const ROUTER_BALANCE_REL_THRESHOLD_KEY: &str = "router_balance_rel_threshold";
/// Seconds between tree trims (> 0). 0 is refused, as upstream's config
/// validation refuses it (`config/validation.rs:177-183`): an untrimmed tree
/// grows with every distinct prompt. `RouterConfig`'s 0 (no trim task) is
/// for tests only.
pub const ROUTER_EVICTION_INTERVAL_SECS_KEY: &str = "router_eviction_interval_secs";
/// Characters (tokens) each rank may keep in the routing tree (> 0).
pub const ROUTER_MAX_TREE_SIZE_KEY: &str = "router_max_tree_size";
/// Whether a prefix match avoids a rank at the backend's per-rank running
/// limit while another rank has room (true, the default). false keeps only
/// the imbalance rule, as upstream's router.
pub const ROUTER_CAPACITY_DIVERT_KEY: &str = "router_capacity_divert";
/// Whether requests below the match threshold (and matches diverted from a
/// full rank) go to the rank with the least prefill still to do, as the
/// backend reports it, before comparing in-flight counts. false (the
/// default) compares in-flight counts alone, as upstream's router; a
/// backend that reports no backlog routes the same either way.
pub const ROUTER_PREFILL_BACKLOG_KEY: &str = "router_prefill_backlog";

/// Declared by a model profile only, in its scheduler defaults (never a
/// setting a user may write): the `router_cache_threshold` default to use
/// when `[scheduler] prefix_cache` resolves to true. A backend whose prefix
/// cache is optional keeps affinity off without it (e.g. 1.0) and turns it
/// on with it (e.g. 0.3, upstream's launcher default). An explicit
/// `router_cache_threshold` from the user still wins. A profile that does
/// not declare it keeps one default either way.
pub const ROUTER_CACHE_THRESHOLD_WITH_PREFIX_CACHE_KEY: &str = "router_cache_threshold_with_prefix_cache";
/// The scheduler key [`ROUTER_CACHE_THRESHOLD_WITH_PREFIX_CACHE_KEY`] follows.
pub const PREFIX_CACHE_KEY: &str = "prefix_cache";
/// The same switch as a size: a backend whose prefix cache is sized in MiB
/// (`prefix_cache_mb`, 0 = off) has it on when the size is positive.
pub const PREFIX_CACHE_MB_KEY: &str = "prefix_cache_mb";

/// Where the effective `router_cache_threshold` came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheThresholdSource {
    /// The model's default (profile or built-in config), else the router's.
    Default,
    /// [`ROUTER_CACHE_THRESHOLD_WITH_PREFIX_CACHE_KEY`], prefix cache on.
    Derived,
    /// The user's `--config` file.
    User,
}

impl CacheThresholdSource {
    /// The name `/get_server_info` and `--print-config` show.
    pub fn as_str(self) -> &'static str {
        match self {
            CacheThresholdSource::Default => "default",
            CacheThresholdSource::Derived => "derived",
            CacheThresholdSource::User => "user",
        }
    }
}

/// Check a declared [`ROUTER_CACHE_THRESHOLD_WITH_PREFIX_CACHE_KEY`] value.
pub fn derived_cache_threshold(v: &Value) -> Result<f32, String> {
    match v.as_f64() {
        Some(x) if (0.0..=1.0).contains(&x) => Ok(x as f32),
        _ => Err(format!("profile `{ROUTER_CACHE_THRESHOLD_WITH_PREFIX_CACHE_KEY}` must be a number in 0..=1, got {v}")),
    }
}

/// Every router key.
pub const ROUTER_KEYS: [&str; 7] = [
    ROUTER_CACHE_THRESHOLD_KEY,
    ROUTER_BALANCE_ABS_THRESHOLD_KEY,
    ROUTER_BALANCE_REL_THRESHOLD_KEY,
    ROUTER_EVICTION_INTERVAL_SECS_KEY,
    ROUTER_MAX_TREE_SIZE_KEY,
    ROUTER_CAPACITY_DIVERT_KEY,
    ROUTER_PREFILL_BACKLOG_KEY,
];

/// An `f32` as the JSON number it prints as (0.3, not 0.30000001192...).
fn f32_value(x: f32) -> Value {
    format!("{x}").parse::<f64>().map(Value::from).unwrap_or(Value::Null)
}

/// Write `c` into `table` under the router keys.
pub fn show_router_config(c: &RouterConfig, table: &mut ConfigTable) {
    table.insert(ROUTER_CACHE_THRESHOLD_KEY.into(), f32_value(c.cache_threshold));
    table.insert(ROUTER_BALANCE_ABS_THRESHOLD_KEY.into(), (c.balance_abs_threshold as u64).into());
    table.insert(ROUTER_BALANCE_REL_THRESHOLD_KEY.into(), f32_value(c.balance_rel_threshold));
    table.insert(ROUTER_EVICTION_INTERVAL_SECS_KEY.into(), c.eviction_interval_secs.into());
    table.insert(ROUTER_MAX_TREE_SIZE_KEY.into(), (c.max_tree_size as u64).into());
    table.insert(ROUTER_CAPACITY_DIVERT_KEY.into(), c.capacity_divert.into());
    table.insert(ROUTER_PREFILL_BACKLOG_KEY.into(), c.backlog_balance.into());
}

/// Remove the router keys from a resolved scheduler table and check them.
/// A missing key keeps its default.
pub fn take_router_config(table: &mut ConfigTable) -> Result<RouterConfig, String> {
    let mut c = RouterConfig::default();
    let float = |table: &mut ConfigTable, key: &str| -> Result<Option<f32>, String> {
        match table.remove(key) {
            None => Ok(None),
            Some(v) => match v.as_f64() {
                // An integer is a number too: `router_balance_rel_threshold = 2`.
                Some(x) if x.is_finite() => Ok(Some(x as f32)),
                _ => Err(format!("[scheduler] `{key}` must be a number (a float such as 1.5), got {v}")),
            },
        }
    };
    let int = |table: &mut ConfigTable, key: &str| -> Result<Option<u64>, String> {
        match table.remove(key) {
            None => Ok(None),
            Some(v) => v
                .as_u64()
                .map(Some)
                .ok_or_else(|| format!("[scheduler] `{key}` must be a non-negative integer, got {v}")),
        }
    };
    if let Some(x) = float(table, ROUTER_CACHE_THRESHOLD_KEY)? {
        if !(0.0..=1.0).contains(&x) {
            return Err(format!("[scheduler] `{ROUTER_CACHE_THRESHOLD_KEY}` must be in 0..=1, got {x}"));
        }
        c.cache_threshold = x;
    }
    if let Some(n) = int(table, ROUTER_BALANCE_ABS_THRESHOLD_KEY)? {
        c.balance_abs_threshold = usize::try_from(n).map_err(|e| e.to_string())?;
    }
    if let Some(x) = float(table, ROUTER_BALANCE_REL_THRESHOLD_KEY)? {
        if x < 1.0 {
            return Err(format!("[scheduler] `{ROUTER_BALANCE_REL_THRESHOLD_KEY}` must be >= 1.0, got {x}"));
        }
        c.balance_rel_threshold = x;
    }
    if let Some(n) = int(table, ROUTER_EVICTION_INTERVAL_SECS_KEY)? {
        if n == 0 {
            return Err(format!("[scheduler] `{ROUTER_EVICTION_INTERVAL_SECS_KEY}` must be positive"));
        }
        c.eviction_interval_secs = n;
    }
    if let Some(n) = int(table, ROUTER_MAX_TREE_SIZE_KEY)? {
        if n == 0 {
            return Err(format!("[scheduler] `{ROUTER_MAX_TREE_SIZE_KEY}` must be positive"));
        }
        c.max_tree_size = usize::try_from(n).map_err(|e| e.to_string())?;
    }
    if let Some(v) = table.remove(ROUTER_CAPACITY_DIVERT_KEY) {
        c.capacity_divert =
            v.as_bool().ok_or_else(|| format!("[scheduler] `{ROUTER_CAPACITY_DIVERT_KEY}` must be true or false, got {v}"))?;
    }
    if let Some(v) = table.remove(ROUTER_PREFILL_BACKLOG_KEY) {
        c.backlog_balance =
            v.as_bool().ok_or_else(|| format!("[scheduler] `{ROUTER_PREFILL_BACKLOG_KEY}` must be true or false, got {v}"))?;
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn table(pairs: &[(&str, Value)]) -> ConfigTable {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    #[test]
    fn defaults_round_trip_through_the_table() {
        let mut t = ConfigTable::new();
        show_router_config(&RouterConfig::default(), &mut t);
        assert_eq!(t[ROUTER_CACHE_THRESHOLD_KEY], json!(0.3));
        assert_eq!(t[ROUTER_BALANCE_REL_THRESHOLD_KEY], json!(1.5));
        assert_eq!(t[ROUTER_MAX_TREE_SIZE_KEY], json!(1u64 << 26));
        t.insert("other".into(), json!(1));
        assert_eq!(take_router_config(&mut t).unwrap(), RouterConfig::default());
        // Only the router keys are taken.
        assert_eq!(t, table(&[("other", json!(1))]));
    }

    #[test]
    fn upstream_struct_values_parse() {
        // Upstream `CacheAwareConfig::default()`, the other arm of the A/B.
        let mut t = table(&[
            (ROUTER_CACHE_THRESHOLD_KEY, json!(0.5)),
            (ROUTER_BALANCE_ABS_THRESHOLD_KEY, json!(32)),
            (ROUTER_BALANCE_REL_THRESHOLD_KEY, json!(1.1)),
            (ROUTER_EVICTION_INTERVAL_SECS_KEY, json!(30)),
            (ROUTER_MAX_TREE_SIZE_KEY, json!(10000u64)),
        ]);
        let c = take_router_config(&mut t).unwrap();
        assert!(t.is_empty());
        assert_eq!(
            c,
            RouterConfig {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 30,
                max_tree_size: 10000,
                capacity_divert: true,
                backlog_balance: false,
            }
        );
        let mut shown = ConfigTable::new();
        show_router_config(&c, &mut shown);
        assert_eq!(shown[ROUTER_CACHE_THRESHOLD_KEY], json!(0.5));
    }

    #[test]
    fn the_prefill_backlog_key_is_a_bool_and_off_by_default() {
        let mut shown = ConfigTable::new();
        show_router_config(&RouterConfig::default(), &mut shown);
        assert_eq!(shown[ROUTER_PREFILL_BACKLOG_KEY], json!(false));
        let mut t = table(&[(ROUTER_PREFILL_BACKLOG_KEY, json!(true))]);
        assert!(take_router_config(&mut t).unwrap().backlog_balance);
        assert!(t.is_empty());
        let mut t = table(&[(ROUTER_PREFILL_BACKLOG_KEY, json!(1))]);
        let err = take_router_config(&mut t).unwrap_err();
        assert!(err.contains(ROUTER_PREFILL_BACKLOG_KEY), "{err}");
    }

    #[test]
    fn the_capacity_divert_key_is_a_bool() {
        let mut t = table(&[(ROUTER_CAPACITY_DIVERT_KEY, json!(false))]);
        assert!(!take_router_config(&mut t).unwrap().capacity_divert);
        assert!(t.is_empty());
        let mut shown = ConfigTable::new();
        show_router_config(&RouterConfig::default(), &mut shown);
        assert_eq!(shown[ROUTER_CAPACITY_DIVERT_KEY], json!(true));
        let mut t = table(&[(ROUTER_CAPACITY_DIVERT_KEY, json!(0))]);
        let err = take_router_config(&mut t).unwrap_err();
        assert!(err.contains(ROUTER_CAPACITY_DIVERT_KEY), "{err}");
    }

    #[test]
    fn an_integer_threshold_is_a_number() {
        let mut t = table(&[(ROUTER_CACHE_THRESHOLD_KEY, json!(1)), (ROUTER_BALANCE_REL_THRESHOLD_KEY, json!(2))]);
        let c = take_router_config(&mut t).unwrap();
        assert_eq!((c.cache_threshold, c.balance_rel_threshold), (1.0, 2.0));
    }

    #[test]
    fn bad_values_are_refused() {
        for (k, v) in [
            (ROUTER_CACHE_THRESHOLD_KEY, json!(1.5)),
            (ROUTER_CACHE_THRESHOLD_KEY, json!(-0.1)),
            (ROUTER_BALANCE_ABS_THRESHOLD_KEY, json!(-1)),
            (ROUTER_BALANCE_ABS_THRESHOLD_KEY, json!(64.5)),
            (ROUTER_BALANCE_REL_THRESHOLD_KEY, json!(0.9)),
            (ROUTER_EVICTION_INTERVAL_SECS_KEY, json!("30s")),
            (ROUTER_EVICTION_INTERVAL_SECS_KEY, json!(0)),
            (ROUTER_MAX_TREE_SIZE_KEY, json!(0)),
        ] {
            let mut t = table(&[(k, v.clone())]);
            let err = take_router_config(&mut t).unwrap_err();
            assert!(err.contains(k), "{k}={v}: {err}");
        }
    }
}
