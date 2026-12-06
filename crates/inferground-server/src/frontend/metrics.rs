//! Frontend Prometheus metrics (`inferground:` prefix; categories follow the
//! `sglang:` / `vllm:` families: request counts, tokens, TTFT, ITL, E2E).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use inferground_backend::{BackendMetrics, LoadSnapshot, MetricKind};

/// Monotonic counter.
#[derive(Default)]
pub(crate) struct Counter(AtomicU64);

impl Counter {
    pub fn add(&self, v: u64) {
        self.0.fetch_add(v, Ordering::Relaxed);
    }
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// Fixed-bucket histogram (seconds).
pub(crate) struct Histogram {
    bounds: &'static [f64],
    counts: Vec<AtomicU64>,
    sum_us: AtomicU64,
    count: AtomicU64,
}

const LATENCY_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0,
    160.0, 640.0, 2560.0,
];

impl Histogram {
    fn new(bounds: &'static [f64]) -> Self {
        Self {
            bounds,
            counts: bounds.iter().map(|_| AtomicU64::new(0)).collect(),
            sum_us: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    pub fn observe(&self, secs: f64) {
        if let Some(i) = self.bounds.iter().position(|b| secs <= *b) {
            self.counts[i].fetch_add(1, Ordering::Relaxed);
        }
        self.sum_us.fetch_add((secs * 1e6) as u64, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    fn render(&self, out: &mut String, name: &str, help: &str, labels: &str) {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
        let mut cum = 0;
        for (b, c) in self.bounds.iter().zip(&self.counts) {
            cum += c.load(Ordering::Relaxed);
            let _ = writeln!(out, "{name}_bucket{{{labels}le=\"{b}\"}} {cum}");
        }
        let n = self.count.load(Ordering::Relaxed);
        let _ = writeln!(out, "{name}_bucket{{{labels}le=\"+Inf\"}} {n}");
        let _ = writeln!(out, "{name}_sum{{{}}} {}", labels.trim_end_matches(','), self.sum_us.load(Ordering::Relaxed) as f64 / 1e6);
        let _ = writeln!(out, "{name}_count{{{}}} {n}", labels.trim_end_matches(','));
    }
}

/// All frontend metrics.
pub(crate) struct FrontendMetrics {
    pub requests: Mutex<std::collections::BTreeMap<(&'static str, u16), u64>>,
    pub prompt_tokens: Counter,
    pub generation_tokens: Counter,
    pub cached_tokens: Counter,
    pub aborted: Counter,
    pub disconnected: Counter,
    pub ttft: Histogram,
    pub itl: Histogram,
    pub e2e: Histogram,
}

impl FrontendMetrics {
    pub fn new() -> Self {
        Self {
            requests: Mutex::new(Default::default()),
            prompt_tokens: Counter::default(),
            generation_tokens: Counter::default(),
            cached_tokens: Counter::default(),
            aborted: Counter::default(),
            disconnected: Counter::default(),
            ttft: Histogram::new(LATENCY_BUCKETS),
            itl: Histogram::new(LATENCY_BUCKETS),
            e2e: Histogram::new(LATENCY_BUCKETS),
        }
    }

    pub fn request(&self, route: &'static str, status: u16) {
        *self.requests.lock().unwrap_or_else(|e| e.into_inner()).entry((route, status)).or_insert(0) += 1;
    }

    pub fn render(&self, model: &str, load: &LoadSnapshot, backend: &BackendMetrics) -> String {
        let l = format!("model_name=\"{}\",", escape(model));
        let lb = l.trim_end_matches(',');
        let mut o = String::new();
        let _ = writeln!(o, "# HELP inferground:requests_total Requests by route and HTTP status.\n# TYPE inferground:requests_total counter");
        for ((route, status), n) in self.requests.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            let _ = writeln!(o, "inferground:requests_total{{{l}route=\"{route}\",status=\"{status}\"}} {n}");
        }
        let counters: [(&str, &str, u64); 5] = [
            ("prompt_tokens_total", "Prompt tokens processed.", self.prompt_tokens.get()),
            ("generation_tokens_total", "Tokens generated.", self.generation_tokens.get()),
            // Per-tier `cached_tokens_total{source=device|host|storage}` comes
            // from the backend, which owns the cache.
            ("prompt_tokens_cached_total", "Prompt tokens served from any cache tier.", self.cached_tokens.get()),
            ("aborted_requests_total", "Requests aborted (stop string, abort API, shutdown).", self.aborted.get()),
            ("client_disconnects_total", "Requests cancelled because the client went away.", self.disconnected.get()),
        ];
        for (name, help, v) in counters {
            let _ = writeln!(o, "# HELP inferground:{name} {help}\n# TYPE inferground:{name} counter\ninferground:{name}{{{lb}}} {v}");
        }
        let _ = writeln!(o, "# HELP inferground:num_running_reqs Running requests.\n# TYPE inferground:num_running_reqs gauge");
        let _ = writeln!(o, "inferground:num_running_reqs{{{lb}}} {}", load.running());
        let _ = writeln!(o, "# HELP inferground:num_queue_reqs Queued requests.\n# TYPE inferground:num_queue_reqs gauge");
        let _ = writeln!(o, "inferground:num_queue_reqs{{{lb}}} {}", load.queued());
        let _ = writeln!(o, "# HELP inferground:kv_used_pages KV pages in use per DP rank.\n# TYPE inferground:kv_used_pages gauge");
        for (i, r) in load.ranks.iter().enumerate() {
            let _ = writeln!(o, "inferground:kv_used_pages{{{l}rank=\"{i}\"}} {}", r.kv_used_pages);
        }
        render_process(&mut o, lb);
        self.ttft.render(&mut o, "inferground:time_to_first_token_seconds", "Time to first token.", &l);
        self.itl.render(&mut o, "inferground:inter_token_latency_seconds", "Inter-token latency.", &l);
        self.e2e.render(&mut o, "inferground:e2e_request_latency_seconds", "End-to-end request latency.", &l);
        let mut seen = std::collections::BTreeSet::new();
        for s in &backend.samples {
            let name = format!("inferground:{}", s.name);
            if seen.insert(s.name) {
                let kind = match s.kind {
                    MetricKind::Counter => "counter",
                    MetricKind::Gauge => "gauge",
                };
                let _ = writeln!(o, "# HELP {name} {}\n# TYPE {name} {kind}", s.help);
            }
            let mut labels = l.clone();
            for (k, v) in &s.labels {
                let _ = write!(labels, "{k}=\"{}\",", escape(v));
            }
            let _ = writeln!(o, "{name}{{{}}} {}", labels.trim_end_matches(','), s.value);
        }
        o
    }
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

/// Resident bytes and open fds of a process from /proc (Linux).
fn proc_usage(pid: &str) -> Option<(u64, u64)> {
    let statm = std::fs::read_to_string(format!("/proc/{pid}/statm")).ok()?;
    let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    // 4 KiB pages: the page size of every supported host (x86-64 B200 nodes).
    let rss = pages * 4096;
    let fds = std::fs::read_dir(format!("/proc/{pid}/fd")).map(|d| d.count() as u64).unwrap_or(0);
    Some((rss, fds))
}

/// Standard `process_*` gauges of the frontend, plus the summed resident
/// memory and fds of its worker processes (leak checks in soak tests).
fn render_process(o: &mut String, labels: &str) {
    if let Some((rss, fds)) = proc_usage("self") {
        let _ = writeln!(o, "# HELP process_resident_memory_bytes Resident memory of the frontend.\n# TYPE process_resident_memory_bytes gauge\nprocess_resident_memory_bytes {rss}");
        let _ = writeln!(o, "# HELP process_open_fds Open file descriptors of the frontend.\n# TYPE process_open_fds gauge\nprocess_open_fds {fds}");
    }
    let me = std::process::id().to_string();
    let (mut n, mut rss_sum, mut fd_sum) = (0u64, 0u64, 0u64);
    if let Ok(dir) = std::fs::read_dir("/proc") {
        for e in dir.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if !name.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let Ok(stat) = std::fs::read_to_string(format!("/proc/{name}/stat")) else { continue };
            let ppid = stat.rsplit_once(')').and_then(|(_, r)| r.split_whitespace().nth(1));
            if ppid == Some(me.as_str()) {
                if let Some((r, f)) = proc_usage(&name) {
                    n += 1;
                    rss_sum += r;
                    fd_sum += f;
                }
            }
        }
    }
    let _ = writeln!(o, "# HELP inferground:worker_processes Worker processes of this server.\n# TYPE inferground:worker_processes gauge\ninferground:worker_processes{{{labels}}} {n}");
    let _ = writeln!(o, "# HELP inferground:worker_resident_memory_bytes Summed resident memory of the workers.\n# TYPE inferground:worker_resident_memory_bytes gauge\ninferground:worker_resident_memory_bytes{{{labels}}} {rss_sum}");
    let _ = writeln!(o, "# HELP inferground:worker_open_fds Summed open file descriptors of the workers.\n# TYPE inferground:worker_open_fds gauge\ninferground:worker_open_fds{{{labels}}} {fd_sum}");
}
