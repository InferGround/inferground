//! Instance-local expert storage. Admission happens before any compute launch.
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct WeightKey {
    pub card: u8,
    pub layer: u32,
    pub expert: u32,
    pub tensor: u8,
}

struct Entry<T> {
    value: T,
    bytes: usize,
    used: u64,
}

pub(super) fn cache_budget(value: Option<&str>) -> Result<usize> {
    let value = value.unwrap_or("0");
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::new(
            "ep8-moe: IG_MIMO26F_EP8_WEIGHT_CACHE_MIB must be an unsigned integer",
        ));
    }
    let mib: usize = value
        .parse()
        .map_err(|_| Error::new("ep8-moe: weight cache budget overflow"))?;
    if mib > 131072 {
        return Err(Error::new(
            "ep8-moe: weight cache budget must not exceed 131072 MiB per card",
        ));
    }
    mib.checked_mul(1024 * 1024)
        .ok_or_else(|| Error::new("ep8-moe: weight cache budget overflow"))
}

pub(crate) fn reuse_round(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(Error::new("ep8-moe: IG_MIMO26F_EP8_REUSE_ROUND must be 0 or 1")),
    }
}

#[derive(Clone)]
pub(super) struct CacheStats {
    pub budget: usize,
    pub resident: Vec<usize>,
    pub peak: Vec<usize>,
    pub hits: u64,
    pub misses: u64,
    pub uploads: u64,
    pub evictions: u64,
}

impl CacheStats {
    pub fn empty(cards: u32, budget: usize) -> Self {
        Self {
            budget,
            resident: vec![0; cards as usize],
            peak: vec![0; cards as usize],
            hits: 0,
            misses: 0,
            uploads: 0,
            evictions: 0,
        }
    }
    pub fn fields(&self) -> String {
        let csv = |values: &[usize]| {
            values
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
        format!("weight_cache_budget_bytes={} weight_cache_hits={} weight_cache_misses={} weight_cache_upload_bytes={} weight_cache_evictions={} weight_cache_resident_bytes={} weight_cache_peak_bytes={}",
            self.budget, self.hits, self.misses, self.uploads, self.evictions, csv(&self.resident), csv(&self.peak))
    }
}

pub(super) struct WeightCache<T> {
    entries: BTreeMap<WeightKey, Entry<T>>,
    budget: usize,
    resident: Vec<usize>,
    peak: Vec<usize>,
    clock: u64,
    hits: u64,
    misses: u64,
    uploads: u64,
    evictions: u64,
}

impl<T> WeightCache<T> {
    pub fn new(cards: u32, budget: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            budget,
            resident: vec![0; cards as usize],
            peak: vec![0; cards as usize],
            clock: 0,
            hits: 0,
            misses: 0,
            uploads: 0,
            evictions: 0,
        }
    }

    pub fn persistent(&self) -> bool {
        self.budget != 0
    }
    pub fn contains(&self, key: &WeightKey) -> bool {
        self.entries.contains_key(key)
    }
    pub fn bytes(&self, key: &WeightKey) -> Option<usize> {
        self.entries.get(key).map(|e| e.bytes)
    }
    pub fn peek(&self, key: &WeightKey) -> Option<&T> {
        self.entries.get(key).map(|e| &e.value)
    }

    pub fn hit(&mut self, key: &WeightKey) {
        self.clock = self.clock.saturating_add(1);
        self.entries
            .get_mut(key)
            .expect("a cache hit has a live entry")
            .used = self.clock;
        self.hits = self.hits.saturating_add(1);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.resident.fill(0);
    }

    /// Protect the entire current card round before returning any pointer aliases.
    /// The caller must have fenced all previous successful compute rounds.
    pub fn prepare(&mut self, card: u8, needed: &[(WeightKey, usize)]) -> Result<()> {
        if card as usize >= self.resident.len() {
            return Err(Error::new("ep8-moe: weight cache card is out of range"));
        }
        let mut protected = BTreeSet::new();
        let mut required = 0usize;
        let mut missing = 0usize;
        for &(key, bytes) in needed {
            if key.card != card || bytes == 0 {
                return Err(Error::new("ep8-moe: invalid weight cache working set"));
            }
            if !protected.insert(key) {
                continue;
            }
            required = required
                .checked_add(bytes)
                .ok_or_else(|| Error::new("ep8-moe: weight working set overflow"))?;
            match self.bytes(&key) {
                Some(n) if n != bytes => {
                    return Err(Error::new("ep8-moe: cached tensor size changed"))
                }
                Some(_) => (),
                None => {
                    missing = missing
                        .checked_add(bytes)
                        .ok_or_else(|| Error::new("ep8-moe: weight working set overflow"))?
                }
            }
        }
        if !self.persistent() {
            return Ok(());
        }
        if required > self.budget {
            return Err(Error::new(format!(
                "ep8-moe: card {card} weight working set {required} exceeds cache budget {}",
                self.budget
            )));
        }
        while self.resident[card as usize] > self.budget - missing {
            let victim = self
                .entries
                .iter()
                .filter(|(key, _)| key.card == card && !protected.contains(key))
                .min_by_key(|(key, entry)| (entry.used, **key))
                .map(|(key, _)| *key)
                .ok_or_else(|| Error::new("ep8-moe: protected weights prevent cache admission"))?;
            let entry = self
                .entries
                .remove(&victim)
                .expect("selected cache entry exists");
            self.resident[card as usize] -= entry.bytes;
            self.evictions = self.evictions.saturating_add(1);
        }
        Ok(())
    }

    pub fn insert(&mut self, key: WeightKey, bytes: usize, value: T) -> Result<()> {
        let card = key.card as usize;
        if card >= self.resident.len() || bytes == 0 || self.contains(&key) {
            return Err(Error::new("ep8-moe: invalid weight cache insertion"));
        }
        let total = self.resident[card]
            .checked_add(bytes)
            .ok_or_else(|| Error::new("ep8-moe: resident weight bytes overflow"))?;
        if self.persistent() && total > self.budget {
            return Err(Error::new(
                "ep8-moe: weight insertion was not admitted before launch",
            ));
        }
        self.clock = self.clock.saturating_add(1);
        self.entries.insert(
            key,
            Entry {
                value,
                bytes,
                used: self.clock,
            },
        );
        self.resident[card] = total;
        self.peak[card] = self.peak[card].max(total);
        self.misses = self.misses.saturating_add(1);
        self.uploads = self.uploads.saturating_add(bytes as u64);
        Ok(())
    }

    pub fn snapshot(&self) -> CacheStats {
        CacheStats {
            budget: self.budget,
            resident: self.resident.clone(),
            peak: self.peak.clone(),
            hits: self.hits,
            misses: self.misses,
            uploads: self.uploads,
            evictions: self.evictions,
        }
    }

    pub fn fields(&self) -> String {
        self.snapshot().fields()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(card: u8, layer: u32, tensor: u8) -> WeightKey {
        WeightKey {
            card,
            layer,
            expert: 7,
            tensor,
        }
    }

    #[test]
    fn settings_refuse_malformed_and_overflowing_values() {
        assert_eq!(cache_budget(None).unwrap(), 0);
        assert_eq!(cache_budget(Some("98304")).unwrap(), 96 * 1024usize.pow(3));
        for s in [
            "",
            "-1",
            "+1",
            "1.5",
            " 1",
            "131073",
            "99999999999999999999999",
        ] {
            assert!(cache_budget(Some(s)).is_err(), "{s}");
        }
        assert!(!reuse_round(None).unwrap());
        assert!(reuse_round(Some("1")).unwrap());
        assert!(reuse_round(Some("true")).is_err());
    }

    #[test]
    fn identity_isolates_layers_cards_roles_and_source_instances() {
        let mut a = WeightCache::new(2, 32);
        for k in [key(0, 3, 0), key(0, 4, 0), key(0, 3, 1), key(1, 3, 0)] {
            a.insert(k, 8, k.layer).unwrap();
        }
        assert_eq!(a.resident, [24, 8]);
        assert_eq!(a.peek(&key(0, 4, 0)), Some(&4));
        let b: WeightCache<u32> = WeightCache::new(2, 32);
        assert!(!b.contains(&key(0, 3, 0)));
    }

    #[test]
    fn admission_evicts_lru_but_protects_the_complete_round() {
        let mut c = WeightCache::new(2, 24);
        for layer in 1..=3 {
            c.insert(key(0, layer, 0), 8, layer).unwrap();
        }
        c.insert(key(1, 1, 0), 8, 11).unwrap();
        c.hit(&key(0, 1, 0));
        c.prepare(0, &[(key(0, 3, 0), 8), (key(0, 4, 0), 8)])
            .unwrap();
        assert!(!c.contains(&key(0, 2, 0)));
        assert!(c.contains(&key(0, 1, 0)));
        assert!(c.contains(&key(1, 1, 0)));
        c.insert(key(0, 4, 0), 8, 4).unwrap();
        assert_eq!(c.resident, [24, 8]);
        assert_eq!(c.peak, [24, 8]);
        assert_eq!(c.evictions, 1);
        assert_eq!(c.uploads, 40);
    }

    #[test]
    fn impossible_working_set_refuses_without_eviction() {
        let mut c = WeightCache::new(1, 8);
        c.insert(key(0, 1, 0), 8, 1).unwrap();
        assert!(c.prepare(0, &[(key(0, 2, 0), 9)]).is_err());
        assert!(c.contains(&key(0, 1, 0)));
        assert_eq!(c.evictions, 0);
        assert!(c.prepare(0, &[(key(1, 2, 0), 1)]).is_err());
        assert!(c.prepare(0, &[(key(0, 1, 0), 7)]).is_err());
        assert!(c.insert(key(0, 2, 0), 1, 2).is_err());
    }

    #[test]
    fn duplicate_cells_are_counted_once_and_legacy_clear_releases_bytes() {
        let mut c = WeightCache::new(1, 8);
        c.prepare(0, &[(key(0, 1, 0), 8), (key(0, 1, 0), 8)])
            .unwrap();
        c.insert(key(0, 1, 0), 8, 1).unwrap();
        c.clear();
        assert_eq!(c.resident, [0]);
        assert_eq!(c.peak, [8]);
        let mut legacy = WeightCache::new(1, 0);
        assert!(!legacy.persistent());
        legacy.insert(key(0, 1, 0), 100, 1).unwrap();
        legacy.clear();
        assert_eq!(legacy.resident, [0]);
    }

    #[test]
    fn eviction_and_model_drop_release_each_owned_value_once() {
        use std::sync::{Arc, Mutex};
        struct Allocation(u32, Arc<Mutex<Vec<u32>>>);
        impl Drop for Allocation {
            fn drop(&mut self) {
                self.1.lock().unwrap().push(self.0);
            }
        }
        let freed = Arc::new(Mutex::new(Vec::new()));
        {
            let mut c = WeightCache::new(1, 16);
            for layer in 1..=2 {
                c.insert(key(0, layer, 0), 8, Allocation(layer, Arc::clone(&freed)))
                    .unwrap();
            }
            c.prepare(0, &[(key(0, 1, 0), 8), (key(0, 3, 0), 8)])
                .unwrap();
            assert_eq!(*freed.lock().unwrap(), [2]);
            assert!(c.peek(&key(0, 1, 0)).is_some());
            c.insert(key(0, 3, 0), 8, Allocation(3, Arc::clone(&freed)))
                .unwrap();
        }
        let mut actual = freed.lock().unwrap().clone();
        actual.sort();
        assert_eq!(actual, [1, 2, 3]);
    }
}
