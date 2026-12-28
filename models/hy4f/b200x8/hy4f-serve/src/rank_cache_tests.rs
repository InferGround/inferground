//! What `/metrics` reads per rank (KV pages in use, prefix-cache lookups, page size), over a
//! front end whose rank workers are shell scripts speaking the worker's line protocol.
use super::*;
use inferground_backend::{event_channel, RequestId, Sampling};
use hy4f_engine::serve_front::{Spec, WorkerSpec};

/// Rank 0 admits its first two requests together (the first with a hit of 256 prompt tokens, 128
/// of them from the host tier) and runs one step holding 10 pages; it is full then, and a third one
/// waits until a cancelled request retires. `$CACHED` is the event's `cached` field, empty with the cache off.
const RANK0: &str = r#"printf '{"event":"ready","rank":0,"reservation_extra":0}\n'; keys=""; n=0
while IFS= read -r line; do
  key=$(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')
  case "$line" in
    *'"op":"submit"'*) keys="$keys $key"; n=$((n+1))
      if [ "$n" = 2 ]; then set -- $keys
        if [ -n "$CACHED" ]; then cached=",\"cached\":[[$1,256,128]]"; else cached=""; fi
        printf '{"event":"admitted","keys":[%s,%s]%s}\n' "$1" "$2" "$cached"
        printf '{"event":"step","epoch":1,"items":[[%s,5,false]],"kv_used":10}\n' "$1"
      fi;;
    *'"op":"cancel"'*) printf '{"event":"retired","keys":[%s]}\n' "$key"
      if [ "$n" = 3 ]; then n=4; set -- $keys
        if [ -n "$CACHED" ]; then cached=',"cached":[]'; else cached=""; fi
        printf '{"event":"admitted","keys":[%s]%s}\n' "$3" "$cached"
      fi;;
  esac
done"#;
const OTHERS: &str = r#"printf '{"event":"ready","rank":%s,"reservation_extra":0}\n' "$RANK"; cat > /dev/null"#;

fn backend(name: &str, cached: &str) -> (Backend, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("hy4f-rank-cache-{name}-{}", std::process::id()));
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
                ("CACHED".into(), cached.into()),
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
        hold_submissions: 0,
        nccl_library: None,
        eos_token_ids: None,
        pooled_prefill: false,
    };
    let (front, _, _) = Front::launch(spec).unwrap();
    (Backend { front, capabilities: Backend::default_capabilities(1 << 16), pool_tokens: 1 << 16, tiers: CacheTiers { host: false, disk: None, host_off_reason: None, disk_off_reason: None } }, dir)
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
    let idle = "waiting 0 running 0 kv 0/512 queries 0 hits 0 block_size 128";
    for (name, cached, running, after) in [
        ("on", "1", "kv 10/512 queries 700 hits 128 block_size 128", "waiting 0 running 0 kv 0/512 queries 1200 hits 128 block_size 128"),
        ("off", "", "kv 10/512 queries 0 hits 0 block_size 128", idle),
    ] {
        let (backend, dir) = backend(name, cached);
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
        wait("the retirements", &|| backend.front.load().requests[0] == 0);
        assert_eq!(rank_lines(&backend), [after, idle], "{name}: idle again");
        backend.shutdown(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// The frontend answers 400, not 500, by this prefix.
#[test]
fn a_rank_s_refusal_starts_with_the_seam_s_prefix() {
    assert_eq!(hy4f_engine::serve_front::REFUSED_PREFIX, inferground_backend::REFUSED_PREFIX);
}
