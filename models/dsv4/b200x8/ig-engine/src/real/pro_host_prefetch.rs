//! Bounded preparation with ordered consumption, following SGLang's
//! buffered safetensors iterator. The caller may bind a device in its task.
use super::Result;
use serde::Serialize;
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Mutex,
    },
    time::Instant,
};

#[derive(Debug, Clone, Default, Serialize)]
pub struct ProLoadPipelineStats {
    pub configured_workers: usize,
    pub workers: usize,
    pub inflight_limit: usize,
    pub items: usize,
    pub max_parallel_prepares: usize,
    pub worker_tasks: Vec<usize>,
    pub worker_prepare_s: Vec<f64>,
    pub prepare_wall_sum_s: f64,
    pub consume_wall_s: f64,
    pub pipeline_wall_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_device_upload: Option<ProExpertUploadStats>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProExpertUploadStats {
    pub device: i32,
    /// Concurrent host upload tasks, including allocation and stream completion.
    pub max_parallel_upload_tasks: usize,
    pub host_prepare_sum_s: f64,
    pub upload_sum_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_source: Option<&'static str>,
}

pub(crate) fn parse_load_threads(value: Option<&str>) -> Result<usize> {
    let text = value.unwrap_or("8");
    let workers = text
        .parse::<usize>()
        .map_err(|_| "IG_PRO_LOAD_THREADS must be an integer in1..8")?;
    if !(1..=8).contains(&workers) || workers.to_string() != text {
        return Err("IG_PRO_LOAD_THREADS must be an integer in1..8".into());
    }
    Ok(workers)
}

type Prepared<T> = (usize, std::result::Result<T, String>);
type Task<T> = (usize, mpsc::SyncSender<Prepared<T>>);

fn schedule<T>(
    sender: &mpsc::SyncSender<Task<T>>,
    index: usize,
) -> Result<mpsc::Receiver<Prepared<T>>> {
    let (tx, rx) = mpsc::sync_channel(1);
    sender
        .send((index, tx))
        .map_err(|_| "Pro host loader task channel disconnected")?;
    Ok(rx)
}

pub(crate) fn ordered_prefetch<T, F, C>(
    items: &[usize],
    configured_workers: usize,
    prepare: F,
    mut consume: C,
) -> Result<ProLoadPipelineStats>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
    C: FnMut(usize, T) -> Result<()>,
{
    if items.is_empty() || !(1..=8).contains(&configured_workers) {
        return Err("Pro host loader needs nonempty items and1..8 workers".into());
    }
    let workers = configured_workers.min(items.len());
    let started = Instant::now();
    let mut stats = ProLoadPipelineStats {
        configured_workers,
        workers,
        inflight_limit: if workers == 1 { 1 } else { workers + 1 },
        items: items.len(),
        worker_tasks: vec![0; workers],
        worker_prepare_s: vec![0.0; workers],
        ..Default::default()
    };
    if workers == 1 {
        for &item in items {
            let edge = Instant::now();
            let value = prepare(item)?;
            stats.worker_prepare_s[0] += edge.elapsed().as_secs_f64();
            stats.worker_tasks[0] += 1;
            let edge = Instant::now();
            consume(item, value)?;
            stats.consume_wall_s += edge.elapsed().as_secs_f64();
        }
        stats.max_parallel_prepares = 1;
    } else {
        let cancelled = AtomicBool::new(false);
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        std::thread::scope(|scope| -> Result<()> {
            let (task_tx, task_rx) = mpsc::sync_channel::<Task<T>>(workers + 1);
            let task_rx = Arc::new(Mutex::new(task_rx));
            let mut handles = Vec::with_capacity(workers);
            for worker in 0..workers {
                let rx = Arc::clone(&task_rx);
                let (prepare, cancelled, active, peak) = (&prepare, &cancelled, &active, &peak);
                handles.push((
                    worker,
                    scope.spawn(move || {
                        let mut count = 0;
                        let mut seconds = 0.0;
                        loop {
                            if cancelled.load(Ordering::Acquire) {
                                break;
                            }
                            let next = match rx.lock() {
                                Ok(receiver) => receiver.recv(),
                                Err(_) => break,
                            };
                            let Ok((index, reply)) = next else {
                                break;
                            };
                            if cancelled.load(Ordering::Acquire) {
                                break;
                            }
                            let now = active.fetch_add(1, Ordering::AcqRel) + 1;
                            peak.fetch_max(now, Ordering::AcqRel);
                            let edge = Instant::now();
                            let value =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    prepare(items[index])
                                }))
                                .map_err(|_| "Pro host loader prepare worker panicked".to_string())
                                .and_then(|value| value.map_err(|error| error.to_string()));
                            seconds += edge.elapsed().as_secs_f64();
                            count += 1;
                            active.fetch_sub(1, Ordering::AcqRel);
                            let failed = value.is_err();
                            if reply.send((index, value)).is_err() || failed {
                                break;
                            }
                        }
                        (count, seconds)
                    }),
                ));
            }
            let mut pending = VecDeque::new();
            let mut next = 0;
            let result = (|| -> Result<()> {
                while next < items.len().min(workers + 1) {
                    pending.push_back((next, schedule(&task_tx, next)?));
                    next += 1;
                }
                for expected in 0..items.len() {
                    let (ordinal, future) = pending
                        .pop_front()
                        .ok_or("Pro loader lost its ordered future")?;
                    let (index, value) = future
                        .recv()
                        .map_err(|_| "Pro loader preparation disconnected")?;
                    if ordinal != expected || index != expected {
                        return Err("Pro loader preparation order differs".into());
                    }
                    let value = value.map_err(|error| {
                        format!("Pro host loader item{}: {error}", items[index])
                    })?;
                    // Replenish before consumption to overlap CPU prepare with H2D.
                    if next < items.len() {
                        pending.push_back((next, schedule(&task_tx, next)?));
                        next += 1;
                    }
                    let edge = Instant::now();
                    consume(items[index], value)?;
                    stats.consume_wall_s += edge.elapsed().as_secs_f64();
                }
                Ok(())
            })();
            cancelled.store(result.is_err(), Ordering::Release);
            drop(task_tx);
            drop(pending);
            let mut join_failed = false;
            for (worker, handle) in handles {
                match handle.join() {
                    Ok((count, seconds)) => {
                        stats.worker_tasks[worker] = count;
                        stats.worker_prepare_s[worker] = seconds;
                    }
                    Err(_) => join_failed = true,
                }
            }
            result?;
            if join_failed {
                return Err("Pro host loader worker join failed".into());
            }
            Ok(())
        })?;
        stats.max_parallel_prepares = peak.load(Ordering::Acquire);
    }
    stats.prepare_wall_sum_s = stats.worker_prepare_s.iter().sum();
    stats.pipeline_wall_s = started.elapsed().as_secs_f64();
    if stats.worker_tasks.iter().sum::<usize>() != items.len() {
        return Err("Pro host loader did not prepare each item exactly once".into());
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{atomic::AtomicIsize, Barrier};

    #[test]
    fn ordered_parallel_bytes_match_serial_and_consume_on_owner_thread() {
        let owner = std::thread::current().id();
        let barrier = Barrier::new(4);
        let items = (0..17).collect::<Vec<_>>();
        let mut seen = Vec::new();
        let stats = ordered_prefetch(
            &items,
            4,
            |index| {
                assert_ne!(std::thread::current().id(), owner);
                if index < 4 {
                    barrier.wait();
                }
                Ok((0..1027)
                    .map(|byte| ((index * 17 + byte * 13) % 256) as u8)
                    .collect::<Vec<_>>())
            },
            |index, value| {
                assert_eq!(std::thread::current().id(), owner);
                let expected = (0..1027)
                    .map(|byte| ((index * 17 + byte * 13) % 256) as u8)
                    .collect::<Vec<_>>();
                assert_eq!(value, expected);
                seen.push(index);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen, items);
        assert_eq!(stats.max_parallel_prepares, 4);
        assert_eq!(stats.inflight_limit, 5);
        assert_eq!(stats.worker_tasks.iter().sum::<usize>(), 17);
    }

    #[test]
    fn serial_control_creates_no_worker_thread() {
        let owner = std::thread::current().id();
        let stats = ordered_prefetch(
            &[0, 1, 2],
            1,
            |item| {
                assert_eq!(std::thread::current().id(), owner);
                Ok(item)
            },
            |item, value| {
                assert_eq!(item, value);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(stats.workers, 1);
        assert_eq!(stats.inflight_limit, 1);
        assert_eq!(stats.worker_tasks, vec![3]);
    }

    struct Tracked<'a>(&'a AtomicIsize);
    impl Drop for Tracked<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    #[test]
    fn window_and_consumer_failure_release_all_prepared_items() {
        let live = AtomicIsize::new(0);
        let peak = AtomicIsize::new(0);
        let result = ordered_prefetch(
            &(0..61).collect::<Vec<_>>(),
            4,
            |_| {
                let n = live.fetch_add(1, Ordering::AcqRel) + 1;
                peak.fetch_max(n, Ordering::AcqRel);
                Ok(Tracked(&live))
            },
            |index, _| {
                if index == 7 {
                    Err("intentional consumer failure".into())
                } else {
                    Ok(())
                }
            },
        );
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("intentional consumer failure"));
        assert_eq!(live.load(Ordering::Acquire), 0);
        assert!(peak.load(Ordering::Acquire) <= 6);
    }

    #[test]
    fn preparation_error_and_panic_are_loud_and_joined() {
        for panic in [false, true] {
            let active = AtomicIsize::new(0);
            let result = ordered_prefetch(
                &(0..20).collect::<Vec<_>>(),
                4,
                |item| {
                    let _guard = Tracked(&active);
                    active.fetch_add(1, Ordering::AcqRel);
                    if item == 3 {
                        if panic {
                            panic!("intentional prepare panic")
                        } else {
                            return Err("intentional prepare failure".into());
                        }
                    }
                    Ok(item)
                },
                |_, _| Ok(()),
            );
            assert!(result.is_err());
            assert_eq!(active.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn malformed_configuration_and_one_byte_mutation_are_rejected() {
        for text in ["0", "9", "-1", "4.0", "04", "+4", ""] {
            assert!(parse_load_threads(Some(text)).is_err());
        }
        assert_eq!(parse_load_threads(None).unwrap(), 8);
        for threads in [0, 9] {
            assert!(ordered_prefetch(&[0], threads, Ok, |_, _| Ok(())).is_err());
        }
        assert!(ordered_prefetch::<usize, _, _>(&[], 1, Ok, |_, _| Ok(())).is_err());
        let result = ordered_prefetch(
            &[0, 1],
            2,
            |_| Ok(vec![3u8; 37]),
            |item, mut value| {
                if item == 1 {
                    value[17] ^= 1;
                }
                if value != vec![3u8; 37] {
                    return Err("exact host image differs".into());
                }
                Ok(())
            },
        );
        assert!(result.is_err());
    }
}
