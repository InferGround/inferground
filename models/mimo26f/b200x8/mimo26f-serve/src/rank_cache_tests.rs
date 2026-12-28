//! What `/metrics` reads per rank (KV pages in use, prefix-cache lookups, page size), over a
//! front end whose rank workers are shell scripts speaking the worker's line protocol.
use super::*;
use inferground_backend::{event_channel, RequestId, Sampling};
use mimo26f_engine::serve_front::{Spec, WorkerSpec};

/// Rank 0 reports its load line as the worker does when requests join or leave: with its second
/// request both running, 10 pages in use and both prompts looked up (`$LOOKUPS`, 0 with the cache
/// off); it is full then, and a third one waits until a cancelled request retires.
const RANK0: &str = r#"printf '{"event":"ready","rank":0,"reservation_extra":0}\n'; n=0; left=0
while IFS= read -r line; do
  key=$(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"op":"submit"'*) n=$((n+1)); [ "$n" = 2 ] && printf '{"event":"load","running":2,"kv_used":10,%s}\n' "$LOOKUPS";;
    *'"op":"cancel"'*) printf '{"event":"retired","keys":[%s]}\n' "$key"
      left=$((left+1))
      case $left in
        1) printf '{"event":"load","running":2,"kv_used":10,%s}\n' "$LOOKUPS_3";;
        3) printf '{"event":"load","running":0,"kv_used":0,%s}\n' "$LOOKUPS_3";;
      esac;;
  esac
done"#;
const OTHERS: &str = r#"printf '{"event":"ready","rank":%s,"reservation_extra":0}\n' "$RANK"; cat > /dev/null"#;

fn backend(name: &str, lookups: [&str; 2]) -> (Backend, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("mimo26f-rank-cache-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let workers = (0..serve_front::RANKS)
        .map(|rank| WorkerSpec {
            command: vec!["/bin/sh".into(), "-c".into(), if rank == 0 { RANK0 } else { OTHERS }.into()],
            env: vec![
                ("PATH".into(), "/usr/bin:/bin".into()),
                // Explicitly no GPU: a launch with the GPUs hidden requires it.
                ("CUDA_VISIBLE_DEVICES".into(), String::new()),
                ("RANK".into(), rank.to_string()),
                ("LOOKUPS".into(), lookups[0].into()),
                ("LOOKUPS_3".into(), lookups[1].into()),
            ],
            cwd: dir.clone(),
        })
        .collect();
    let spec = Spec {
        workers,
        sync: dir.join("sync"),
        control: dir.join("control"),
        port: 0,
        active_per_rank: 4,
        resident_tokens: 1 << 16,
        queue_capacity: 8,
        request_timeout: Duration::from_secs(60),
        ready_timeout: Duration::from_secs(30),
        hold_submissions: Vec::new(),
        hold_by_rid: false,
        dp_routing: serve_front::Routing::LeastLoad,
        nccl_library: None,
        eos_token_ids: None,
    };
    let (front, _, _) = Front::launch(spec).unwrap();
    (Backend { front, capabilities: Backend::default_capabilities(1 << 16), tiers: CacheTiers { host: false, host_ga_pages: 0, host_swa_units: 0, host_bytes_per_rank: 0, disk: None, host_off_reason: None, disk_off_reason: None, log: Vec::new() }, prefix_cache: true, kv_total_pages: 8192 }, dir)
}

fn request(rid: u64, prompt: usize, max: u32) -> GenRequest {
    GenRequest {
        rid: RequestId(rid),
        input_ids: vec![1; prompt],
        mm: Vec::new(),
        max_new_tokens: max,
        min_new_tokens: 0,
        stop_token_ids: vec![7],
        sampling: Sampling::GREEDY,
        logprobs: None,
        grammar: None,
        routed_rank: Some(0),
        cache_salt: None,
    }
}

fn rank_lines(backend: &Backend) -> Vec<String> {
    let stats = backend.cache_stats().expect("reported with the cache off too");
    assert_eq!(stats.len(), serve_front::RANKS);
    backend.load().ranks.iter().zip(&stats).take(2).map(|(load, s)| {
        format!("waiting {} running {} kv {}/{} queries {} hits {} block_size {}", load.queued, load.running, load.kv_used_pages, load.kv_total_pages,
                s.prefix_queried_tokens, s.prefix_hit_tokens, s.page_tokens)
    }).collect()
}

#[test]
fn kv_use_and_lookups_count_admitted_requests() {
    let idle = "waiting 0 running 0 kv 0/8192 queries 0 hits 0 block_size 128";
    for (name, lookups, running, after) in [
        ("on", [r#""queried_tokens":700,"hit_tokens":128"#, r#""queried_tokens":1200,"hit_tokens":128"#], "kv 10/8192 queries 700 hits 128 block_size 128", "waiting 0 running 0 kv 0/8192 queries 1200 hits 128 block_size 128"),
        ("off", [r#""queried_tokens":0,"hit_tokens":0"#; 2], "kv 10/8192 queries 0 hits 0 block_size 128", idle),
    ] {
        let (backend, dir) = backend(name, lookups);
        assert_eq!(rank_lines(&backend), [idle, idle], "{name}: before the first request");
        let wait = |what: &str, ready: &dyn Fn() -> bool| {
            let deadline = std::time::Instant::now() + Duration::from_secs(20);
            while !ready() {
                assert!(std::time::Instant::now() < deadline, "{name}: {what}: {:?}", rank_lines(&backend));
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let mut held = Vec::new();
        for (rid, prompt, max) in [(1, 300, 100), (2, 400, 100)] {
            let (sink, stream) = event_channel(0);
            held.push((backend.submit(request(rid, prompt, max), sink).unwrap(), stream));
        }
        wait("the step's pages", &|| backend.load().ranks[0].kv_used_pages == 10);
        // Queued: its reservation (the whole pool) is no page in use, and it is not looked up yet.
        let (sink, stream) = event_channel(0);
        held.push((backend.submit(request(3, 500, 60_000), sink).unwrap(), stream));
        assert_eq!(rank_lines(&backend), [format!("waiting 1 running 2 {running}"), idle.into()], "{name}: two admitted, one queued");
        // One leaves and the waiting one is admitted.
        backend.cancel(held[0].0);
        wait("the third request's admission", &|| backend.load().ranks[0].queued == 0);
        assert_eq!(backend.load().ranks[0].running, 2, "{name}");
        for (handle, _) in &held[1..] {
            backend.cancel(*handle);
        }
        wait("the retirements", &|| backend.front.load().requests[0] == 0 && backend.load().ranks[0].kv_used_pages == 0);
        assert_eq!(rank_lines(&backend), [after, idle], "{name}: idle again");
        backend.shutdown(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// The frontend answers 400, not 500, by this prefix.
#[test]
fn a_rank_s_refusal_starts_with_the_seam_s_prefix() {
    assert_eq!(mimo26f_engine::serve_front::REFUSED_PREFIX, inferground_backend::REFUSED_PREFIX);
}
