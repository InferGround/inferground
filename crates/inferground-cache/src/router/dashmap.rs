//! Minimal stand-in for the `dashmap` API subset used by the ported `tree.rs`.
//!
//! The `dashmap` crate is not available to this workspace's offline build, so
//! this keeps `tree.rs` a line-for-line port. One `parking_lot::RwLock`
//! guards the whole map instead of per-shard locks; the shard-count
//! constructors are kept for signature parity and ignore the count.
//!
//! Semantics that matter to the tree and are kept:
//! - `entry` holds the map's write lock until the entry guard drops, so a
//!   check-and-insert is atomic;
//! - `get` returns a guard that holds the read lock;
//! - `iter` visits a snapshot taken under the read lock (dashmap's iteration
//!   is also only weakly consistent across shards).

use std::borrow::Borrow;
use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::{BuildHasher, Hash};

use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};

pub struct DashMap<K, V, S = RandomState> {
    inner: RwLock<HashMap<K, V, S>>,
}

impl<K: fmt::Debug, V: fmt::Debug, S> fmt::Debug for DashMap<K, V, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.inner.read().iter()).finish()
    }
}

impl<K: Eq + Hash + Clone, V: Clone, S: BuildHasher + Clone> Clone for DashMap<K, V, S> {
    fn clone(&self) -> Self {
        DashMap {
            inner: RwLock::new(self.inner.read().clone()),
        }
    }
}

impl<K: Eq + Hash, V> Default for DashMap<K, V, RandomState> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, V> DashMap<K, V, RandomState> {
    pub fn new() -> Self {
        DashMap {
            inner: RwLock::new(HashMap::new()),
        }
    }

    pub fn with_shard_amount(_shard_amount: usize) -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> DashMap<K, V, S> {
    pub fn with_hasher_and_shard_amount(hasher: S, _shard_amount: usize) -> Self {
        DashMap {
            inner: RwLock::new(HashMap::with_hasher(hasher)),
        }
    }

    pub fn get<Q>(&self, key: &Q) -> Option<Ref<'_, K, V, S>>
    where
        K: Borrow<Q> + Clone,
        Q: Hash + Eq + ?Sized,
    {
        let guard = self.inner.read();
        let key = guard.get_key_value(key)?.0.clone();
        Some(Ref { guard, key })
    }

    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.inner.read().contains_key(key)
    }

    pub fn insert(&self, key: K, value: V) -> Option<V> {
        self.inner.write().insert(key, value)
    }

    pub fn remove<Q>(&self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.inner.write().remove_entry(key)
    }

    pub fn is_empty(&self) -> bool {
        self.inner.read().is_empty()
    }

    pub fn len(&self) -> usize {
        self.inner.read().len()
    }

    pub fn entry(&self, key: K) -> Entry<'_, K, V, S> {
        let guard = self.inner.write();
        if guard.contains_key(&key) {
            Entry::Occupied(OccupiedEntry { guard, key })
        } else {
            Entry::Vacant(VacantEntry { guard, key })
        }
    }

    /// Snapshot iteration: items own clones of each key and value.
    pub fn iter(&self) -> std::vec::IntoIter<RefMulti<K, V>>
    where
        K: Clone,
        V: Clone,
    {
        self.inner
            .read()
            .iter()
            .map(|(k, v)| RefMulti {
                key: k.clone(),
                value: v.clone(),
            })
            .collect::<Vec<_>>()
            .into_iter()
    }
}

/// A read guard on one entry.
pub struct Ref<'a, K, V, S> {
    guard: RwLockReadGuard<'a, HashMap<K, V, S>>,
    key: K,
}

impl<K: Eq + Hash, V, S: BuildHasher> Ref<'_, K, V, S> {
    pub fn key(&self) -> &K {
        &self.key
    }

    pub fn value(&self) -> &V {
        self.guard
            .get(&self.key)
            .expect("entry is pinned by the read guard")
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> std::ops::Deref for Ref<'_, K, V, S> {
    type Target = V;

    fn deref(&self) -> &V {
        self.value()
    }
}

/// One item of a snapshot iteration.
pub struct RefMulti<K, V> {
    key: K,
    value: V,
}

impl<K, V> RefMulti<K, V> {
    pub fn key(&self) -> &K {
        &self.key
    }

    pub fn value(&self) -> &V {
        &self.value
    }
}

impl<K, V> std::ops::Deref for RefMulti<K, V> {
    type Target = V;

    fn deref(&self) -> &V {
        &self.value
    }
}

pub mod mapref {
    pub mod entry {
        pub use super::super::{Entry, OccupiedEntry, VacantEntry};
    }
}

pub enum Entry<'a, K, V, S> {
    Occupied(OccupiedEntry<'a, K, V, S>),
    Vacant(VacantEntry<'a, K, V, S>),
}

pub struct OccupiedEntry<'a, K, V, S> {
    guard: RwLockWriteGuard<'a, HashMap<K, V, S>>,
    key: K,
}

pub struct VacantEntry<'a, K, V, S> {
    guard: RwLockWriteGuard<'a, HashMap<K, V, S>>,
    key: K,
}

impl<K: Eq + Hash, V, S: BuildHasher> OccupiedEntry<'_, K, V, S> {
    pub fn get(&self) -> &V {
        self.guard.get(&self.key).expect("occupied entry")
    }

    pub fn get_mut(&mut self) -> &mut V {
        self.guard.get_mut(&self.key).expect("occupied entry")
    }

    pub fn insert(&mut self, value: V) -> V {
        std::mem::replace(self.get_mut(), value)
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> VacantEntry<'_, K, V, S> {
    pub fn insert(mut self, value: V) {
        self.guard.insert(self.key, value);
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> Entry<'_, K, V, S> {
    pub fn or_insert(self, default: V) {
        if let Entry::Vacant(v) = self {
            v.insert(default);
        }
    }

    pub fn and_modify(mut self, f: impl FnOnce(&mut V)) -> Self {
        if let Entry::Occupied(o) = &mut self {
            f(o.get_mut());
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_get_and_iter() {
        let m: DashMap<String, usize> = DashMap::new();
        m.entry("a".into()).or_insert(1);
        m.entry("a".into()).and_modify(|c| *c += 2).or_insert(9);
        m.entry("b".into()).and_modify(|c| *c += 2).or_insert(5);
        assert_eq!(*m.get("a").unwrap(), 3);
        assert_eq!(m.get("b").unwrap().key(), "b");
        let mut all: Vec<_> = m.iter().map(|e| (e.key().clone(), *e.value())).collect();
        all.sort();
        assert_eq!(all, vec![("a".into(), 3), ("b".into(), 5)]);
        assert_eq!(m.remove("a"), Some(("a".into(), 3)));
        assert!(!m.contains_key("a"));
        let c = m.clone();
        assert_eq!(c.len(), 1);
    }
}
