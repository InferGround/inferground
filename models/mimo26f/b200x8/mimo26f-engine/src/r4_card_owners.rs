//! Card-owned state uses one strong runtime owner and weak synchronous frontends.
use super::card_workers::Fanout;
use crate::{Error, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

pub(super) fn switch(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(Error::new("IG_MIMO26F_R4_CARD_OWNERS must be 0 or 1")),
    }
}

pub(crate) fn requested() -> Result<bool> {
    match std::env::var("IG_MIMO26F_R4_CARD_OWNERS") {
        Ok(value) => switch(Some(&value)),
        Err(std::env::VarError::NotPresent) => switch(None),
        Err(_) => Err(Error::new("IG_MIMO26F_R4_CARD_OWNERS must be Unicode 0 or 1")),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn admit(
    enabled: bool,
    device: bool,
    parallel: bool,
    route: bool,
    resident: bool,
    legacy: bool,
    frames: bool,
    segment: bool,
    cards: u32,
    active: usize,
    capacity: usize,
) -> Result<()> {
    if enabled
        && (!device
            || !parallel
            || !route
            || !resident
            || legacy
            || !frames
            || segment
            || cards != 8
            || !matches!(active, 1 | 8)
            || !matches!(capacity, 3 | 32 | 64))
    {
        return Err(Error::new("unified card owners require the qualified resident fixed route, return frames, parallel device payload and three prepared capacities; parent segment is unsupported"));
    }
    Ok(())
}

pub(super) struct Shared<J, R> {
    pool: Fanout<J, R>,
    failed: Arc<AtomicBool>,
}

pub(super) enum OwnerPool<J, R> {
    Separate(Fanout<J, R>),
    Unified(Arc<Mutex<Shared<J, R>>>),
}

pub(super) struct OwnerProxy<J, R> {
    shared: Weak<Mutex<Shared<J, R>>>,
    coordinator_only: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl<J: Send + 'static, R: Send + 'static> OwnerPool<J, R> {
    pub(super) fn new(pool: Fanout<J, R>, failed: Option<Arc<AtomicBool>>) -> Self {
        match failed {
            Some(failed) => Self::Unified(Arc::new(Mutex::new(Shared { pool, failed }))),
            None => Self::Separate(pool),
        }
    }

    pub(super) fn proxy(&self) -> Result<OwnerProxy<J, R>> {
        match self {
            Self::Unified(shared) => Ok(OwnerProxy {
                shared: Arc::downgrade(shared),
                coordinator_only: std::marker::PhantomData,
            }),
            Self::Separate(_) => Err(Error::new("separate expert pool has no payload proxy")),
        }
    }

    pub(super) fn run(&mut self, jobs: Vec<(usize, J)>) -> Result<Vec<(usize, R)>> {
        match self {
            Self::Separate(pool) => pool.run(jobs),
            Self::Unified(shared) => dispatch(shared, jobs),
        }
    }
}

impl<J: Send + 'static, R: Send + 'static> OwnerProxy<J, R> {
    pub(super) fn run(&mut self, jobs: Vec<(usize, J)>) -> Result<Vec<(usize, R)>> {
        let shared = self
            .shared
            .upgrade()
            .ok_or_else(|| Error::new("actual card owner has retired"))?;
        dispatch(&shared, jobs)
    }
}

fn dispatch<J: Send + 'static, R: Send + 'static>(
    shared: &Mutex<Shared<J, R>>,
    jobs: Vec<(usize, J)>,
) -> Result<Vec<(usize, R)>> {
    let mut state = shared
        .lock()
        .map_err(|_| Error::new("unified card transaction mutex poisoned"))?;
    if state.failed.load(Ordering::Acquire) {
        return Err(Error::new("failed unified card owners cannot be reused"));
    }
    let result = state.pool.run(jobs);
    if result.is_err() {
        state.failed.store(true, Ordering::Release);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn strict_switch_and_all_admission_boundaries() {
        assert!(!switch(None).unwrap());
        assert!(!switch(Some("0")).unwrap());
        assert!(switch(Some("1")).unwrap());
        for value in ["", "true", "2", " 1", "1\n"] {
            assert!(switch(Some(value)).is_err());
        }
        for capacity in [3, 32, 64] {
            for active in [1, 8] {
                admit(
                    true, true, true, true, true, false, true, false, 8, active, capacity,
                )
                .unwrap();
            }
        }
        for index in 0..8 {
            let mut flags = [true, true, true, true, false, true, false];
            if index < 7 {
                flags[index] = !flags[index];
            }
            let cards = if index == 7 { 7 } else { 8 };
            assert!(admit(
                true, flags[0], flags[1], flags[2], flags[3], flags[4], flags[5], flags[6], cards,
                1, 3
            )
            .is_err());
        }
        for capacity in [0, 1, 2, 4, 31, 65] {
            assert!(
                admit(true, true, true, true, true, false, true, false, 8, 1, capacity).is_err()
            );
        }
        for active in [0, 2, 7, 9] {
            assert!(admit(true, true, true, true, true, false, true, false, 8, active, 3).is_err());
        }
        admit(
            false, false, false, false, false, true, false, true, 0, 0, 0,
        )
        .unwrap();
    }

    #[test]
    fn actual_threads_own_both_roles_and_broadcast_precedes_collect() {
        let barrier = Arc::new(Barrier::new(8));
        let failed = Arc::new(AtomicBool::new(false));
        let pool = Fanout::new(8, move |card| {
            let barrier = Arc::clone(&barrier);
            let owner = std::thread::current().id();
            let mut value = 0;
            Ok(Box::new(move |delta| {
                barrier.wait();
                value += delta;
                (card, owner, std::thread::current().id(), value)
            }))
        })
        .unwrap();
        let mut pool = OwnerPool::new(pool, Some(failed));
        let mut payload = pool.proxy().unwrap();
        let mut ids = Vec::new();
        for (index, delta) in [2, 3, 5].into_iter().enumerate() {
            let jobs = (0..8).map(|i| (i, delta)).collect();
            let rows = if index == 1 {
                pool.run(jobs).unwrap()
            } else {
                payload.run(jobs).unwrap()
            };
            for (card, (actual, cold, hot, value)) in rows {
                assert_eq!(card, actual);
                assert_eq!(cold, hot);
                assert_eq!(value, [2, 5, 10][index]);
                if index == 0 {
                    ids.push(cold);
                } else {
                    assert_eq!(ids[card], cold);
                }
            }
        }
        assert_eq!(
            ids.into_iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            8
        );
        assert!(payload.run(vec![(0, 1), (0, 1)]).is_err());
        assert!(pool.run(vec![(0, 1)]).is_err());
    }

    #[test]
    fn weak_frontend_does_not_extend_worker_lifetime() {
        struct Guard(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = Arc::clone(&dropped);
        let pool = Fanout::new(8, move |_| {
            let guard = Guard(Arc::clone(&counter));
            Ok(Box::new(move |()| {
                let _ = &guard;
            }))
        })
        .unwrap();
        let pool = OwnerPool::new(pool, Some(Arc::new(AtomicBool::new(false))));
        let mut proxy = pool.proxy().unwrap();
        drop(pool);
        assert_eq!(dropped.load(Ordering::SeqCst), 8);
        assert!(proxy.run(vec![(0, ())]).is_err());
    }

    #[test]
    fn application_failure_drains_every_issued_reply_and_poisons_both_roles() {
        let failed = Arc::new(AtomicBool::new(false));
        let f = Arc::clone(&failed);
        let barrier = Arc::new(Barrier::new(8));
        let pool = Fanout::new(8, move |card| {
            let f = Arc::clone(&f);
            let b = Arc::clone(&barrier);
            Ok(Box::new(move |()| {
                b.wait();
                if card == 3 {
                    f.store(true, Ordering::Release);
                    Err("actual owner failure")
                } else {
                    Ok(card)
                }
            }))
        })
        .unwrap();
        let mut pool = OwnerPool::new(pool, Some(failed));
        let mut proxy = pool.proxy().unwrap();
        let replies = proxy.run((0..8).map(|i| (i, ())).collect()).unwrap();
        assert_eq!(replies.len(), 8);
        assert!(replies[3].1.is_err());
        assert!(pool.run(vec![(0, ())]).is_err());
        assert!(proxy.run(vec![(0, ())]).is_err());
    }

    #[test]
    fn disconnected_actor_poisons_all_frontends_after_full_collection() {
        let pool = Fanout::new(2, move |card| {
            Ok(Box::new(move |()| {
                if card == 0 {
                    panic!("injected actor channel failure");
                }
                card
            }))
        })
        .unwrap();
        let mut pool = OwnerPool::new(pool, Some(Arc::new(AtomicBool::new(false))));
        let mut proxy = pool.proxy().unwrap();
        assert!(proxy.run(vec![(0, ()), (1, ())]).is_err());
        assert!(pool.run(vec![(1, ())]).is_err());
    }

    #[test]
    fn old_separate_pool_has_no_proxy_and_preserves_reuse() {
        let pool = Fanout::new(1, move |_| Ok(Box::new(move |value| value))).unwrap();
        let mut pool = OwnerPool::new(pool, None);
        assert!(pool.proxy().is_err());
        assert_eq!(pool.run(vec![(0, 7)]).unwrap(), vec![(0, 7)]);
        assert!(pool.run(vec![(1, 8)]).is_err());
        assert_eq!(pool.run(vec![(0, 9)]).unwrap(), vec![(0, 9)]);
    }
    #[test]
    fn weak_proxy_cannot_be_sent_or_shared_outside_its_coordinator() {
        trait AmbiguousIfSend<A> {
            fn marker() {}
        }
        impl<T: ?Sized> AmbiguousIfSend<()> for T {}
        impl<T: ?Sized + Send> AmbiguousIfSend<u8> for T {}
        let _ = <OwnerProxy<(), ()> as AmbiguousIfSend<_>>::marker;
        trait AmbiguousIfSync<A> {
            fn marker() {}
        }
        impl<T: ?Sized> AmbiguousIfSync<()> for T {}
        impl<T: ?Sized + Sync> AmbiguousIfSync<u8> for T {}
        let _ = <OwnerProxy<(), ()> as AmbiguousIfSync<_>>::marker;
    }

    #[test]
    fn cold_factory_failure_joins_every_actual_owner_before_return() {
        struct Guard(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = Arc::clone(&dropped);
        let result: Result<Fanout<(), ()>> = Fanout::new(8, move |card| {
            let guard = Guard(Arc::clone(&counter));
            if card == 3 {
                return Err(Error::new("injected cold owner construction failure"));
            }
            Ok(Box::new(move |()| {
                let _ = &guard;
            }))
        });
        assert!(result.is_err());
        assert_eq!(dropped.load(Ordering::SeqCst), 8);
    }
}
