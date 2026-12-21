//! Instance-owned converted parameters, adapted from model-lifetime upstream weights.
use std::collections::BTreeMap;

use crate::{Error, Result};

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct WeightViewKey {
    pub device: i32,
    pub layer: u16,
    pub role: String,
    pub dtype: &'static str,
    pub out_dim: usize,
    pub in_dim: usize,
}

#[derive(Clone, Debug, Default)]
pub struct ViewStats {
    pub budget_bytes: u64,
    pub resident_bytes: u64,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub conversions: u64,
}

struct Entry<V> {
    bytes: u64,
    value: V,
}

/// No eviction or aliases between instances; construction must finish before insertion.
pub struct ViewCache<V> {
    entries: BTreeMap<WeightViewKey, Entry<V>>,
    stats: ViewStats,
    sealed: bool,
}

impl<V> ViewCache<V> {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            entries: BTreeMap::new(),
            sealed: false,
            stats: ViewStats {
                budget_bytes,
                ..ViewStats::default()
            },
        }
    }

    pub fn stats(&self) -> ViewStats {
        self.stats.clone()
    }

    pub(crate) fn sealed(&self) -> bool {
        self.sealed
    }

    pub(crate) fn seal(&mut self) {
        self.sealed = true;
    }

    pub fn get_or_try_insert(
        &mut self,
        key: WeightViewKey,
        bytes: u64,
        build: impl FnOnce() -> Result<V>,
    ) -> Result<&V> {
        if self.entries.contains_key(&key) {
            let entry = self.entries.get(&key).expect("existing immutable view");
            if entry.bytes != bytes {
                return Err(Error::new("converted view byte geometry changed"));
            }
            self.stats.hits += 1;
            return Ok(&entry.value);
        }
        if self.sealed {
            return Err(Error::new(format!(
                "converted view {} at layer {} is missing from the sealed cache",
                key.role, key.layer,
            )));
        }
        self.stats.misses += 1;
        let resident = self
            .stats
            .resident_bytes
            .checked_add(bytes)
            .ok_or_else(|| Error::new("converted view byte accounting overflow"))?;
        if bytes == 0 || resident > self.stats.budget_bytes {
            return Err(Error::new(format!(
                "converted view budget refused: resident={} new={bytes} budget={}",
                self.stats.resident_bytes, self.stats.budget_bytes
            )));
        }
        let value = build()?;
        let entry = self.entries.entry(key).or_insert(Entry { bytes, value });
        self.stats.resident_bytes = resident;
        self.stats.entries += 1;
        self.stats.conversions += 1;
        Ok(&entry.value)
    }
}

pub fn check_resource_devices(
    resident: i32,
    streamed: i32,
    current: i32,
    stub_fixture: bool,
) -> Result<()> {
    if stub_fixture && resident == -1 && streamed == -1 {
        return Ok(());
    }
    if resident < 0 || streamed != resident || current != resident {
        return Err(Error::new(format!("R2 resource device mismatch: resident={resident} streamed={streamed} current={current}")));
    }
    Ok(())
}

pub fn parse_budget_mib(name: &str, text: Option<&str>) -> Result<u64> {
    let Some(text) = text else {
        return Ok(0);
    };
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(Error::new(format!(
            "{name} must be a nonnegative integer MiB budget"
        )));
    }
    text.parse::<u64>()
        .ok()
        .and_then(|mib| mib.checked_mul(1024 * 1024))
        .ok_or_else(|| Error::new(format!("{name} MiB budget overflow")))
}

#[cfg(test)]
mod tests {
    #[test]
    fn arena_owner_is_fixed_even_when_a_new_cache_key_would_miss() {
        super::check_resource_devices(0, 0, 0, false).unwrap();
        for (resident, streamed, current) in
            [(0, 0, 1), (0, 1, 0), (-1, -1, 0), (0, -1, 0), (-2, -2, -2)]
        {
            assert!(super::check_resource_devices(resident, streamed, current, false).is_err());
        }
        super::check_resource_devices(-1, -1, 0, true).unwrap();
        assert!(super::check_resource_devices(-1, 0, 0, true).is_err());
    }

    use super::*;
    use std::cell::Cell;

    #[test]
    fn sealed_cache_returns_existing_views_and_never_builds_a_missing_view() {
        let mut cache = ViewCache::new(8);
        let key = WeightViewKey {
            device: 0,
            layer: 3,
            role: "router".into(),
            dtype: "bf16",
            out_dim: 1,
            in_dim: 1,
        };
        assert_eq!(*cache.get_or_try_insert(key.clone(), 4, || Ok(7)).unwrap(), 7);
        cache.seal();
        assert_eq!(*cache.get_or_try_insert(key.clone(), 4, || panic!("hit must not rebuild")).unwrap(), 7);
        let absent = WeightViewKey { layer: 4, ..key };
        assert!(cache.get_or_try_insert(absent, 4, || panic!("sealed cache must not build")).is_err());
        assert_eq!(cache.stats().conversions, 1);
    }

    fn key() -> WeightViewKey {
        WeightViewKey {
            device: 0,
            layer: 1,
            role: "wk".into(),
            dtype: "fp8",
            out_dim: 2,
            in_dim: 2,
        }
    }

    #[test]
    fn immutable_hits_do_not_rebuild_and_keep_exact_values() {
        let calls = Cell::new(0);
        let mut cache = ViewCache::new(16);
        let value = cache
            .get_or_try_insert(key(), 16, || {
                calls.set(calls.get() + 1);
                Ok(vec![0u32, 1, 0x80000000, 0x7f7fffff])
            })
            .unwrap();
        assert_eq!(value, &[0, 1, 0x80000000, 0x7f7fffff]);
        let value = cache
            .get_or_try_insert(key(), 16, || {
                calls.set(calls.get() + 1);
                Err(Error::new("must not build"))
            })
            .unwrap();
        assert_eq!(value[2], 0x80000000);
        assert_eq!(calls.get(), 1);
        assert_eq!(
            (
                cache.stats().hits,
                cache.stats().conversions,
                cache.stats().resident_bytes
            ),
            (1, 1, 16)
        );
    }

    #[test]
    fn budget_refuses_before_builder_and_failed_build_does_not_reside() {
        let called = Cell::new(false);
        let mut cache: ViewCache<Vec<u8>> = ViewCache::new(3);
        assert!(cache
            .get_or_try_insert(key(), 4, || {
                called.set(true);
                Ok(vec![0; 4])
            })
            .is_err());
        assert!(!called.get());
        assert!(cache
            .get_or_try_insert(key(), 3, || Err(Error::new("construction failed")))
            .is_err());
        assert_eq!(
            (cache.stats().entries, cache.stats().resident_bytes),
            (0, 0)
        );
    }

    #[test]
    fn role_dtype_geometry_device_and_layer_are_isolated() {
        let mut cache = ViewCache::new(64);
        let first = key();
        let mut keys = vec![first.clone()];
        let mut other = first.clone();
        other.role = "wq_b".into();
        keys.push(other);
        let mut other = first.clone();
        other.dtype = "bf16";
        keys.push(other);
        let mut other = first.clone();
        other.out_dim = 4;
        keys.push(other);
        let mut other = first.clone();
        other.device = 1;
        keys.push(other);
        let mut other = first;
        other.layer = 2;
        keys.push(other);
        for (index, key) in keys.into_iter().enumerate() {
            assert_eq!(
                *cache.get_or_try_insert(key, 1, || Ok(index)).unwrap(),
                index
            );
        }
        assert_eq!(cache.stats().entries, 6);
    }

    #[test]
    fn same_key_different_byte_extent_is_not_a_hit() {
        let mut cache = ViewCache::new(16);
        cache.get_or_try_insert(key(), 8, || Ok(1)).unwrap();
        assert!(cache.get_or_try_insert(key(), 4, || Ok(2)).is_err());
        assert_eq!(cache.stats().hits, 0);
    }

    #[test]
    fn independent_instances_do_not_share_sources() {
        let mut left = ViewCache::new(4);
        let mut right = ViewCache::new(4);
        assert_eq!(*left.get_or_try_insert(key(), 4, || Ok(1)).unwrap(), 1);
        assert_eq!(*right.get_or_try_insert(key(), 4, || Ok(2)).unwrap(), 2);
    }

    #[test]
    fn budgets_are_strict_and_overflow_checked() {
        assert_eq!(parse_budget_mib("TEST", None).unwrap(), 0);
        assert_eq!(parse_budget_mib("TEST", Some("0")).unwrap(), 0);
        assert_eq!(
            parse_budget_mib("TEST", Some("2048")).unwrap(),
            2 * 1024 * 1024 * 1024
        );
        for text in ["", "-1", "+1", "1.0", " 1", "18446744073709551615"] {
            assert!(parse_budget_mib("TEST", Some(text)).is_err());
        }
    }
}
