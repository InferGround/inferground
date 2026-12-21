//! Frontend Prometheus metrics (`inferground:` prefix; categories follow the
//! `sglang:` / `vllm:` families: request counts, tokens, TTFT, ITL, E2E).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use inferground_backend::{BackendMetrics, LoadSnapshot, MetricKind, MetricSample};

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
        // The text format wants every sample of a family in one group under its HELP/TYPE: a
        // sample after another family's lines starts a new (untyped) family in a parser. A
        // backend may list its samples rank by rank, so they are grouped by family here.
        for family in families(&backend.samples) {
            let first = family[0];
            let name = format!("inferground:{}", first.name);
            let kind = match first.kind {
                MetricKind::Counter => "counter",
                MetricKind::Gauge => "gauge",
            };
            let _ = writeln!(o, "# HELP {name} {}\n# TYPE {name} {kind}", first.help);
            for s in family {
                let mut labels = l.clone();
                for (k, v) in &s.labels {
                    let _ = write!(labels, "{k}=\"{}\",", escape(v));
                }
                let _ = writeln!(o, "{name}{{{}}} {}", labels.trim_end_matches(','), s.value);
            }
        }
        o
    }
}

/// The samples grouped by name: families in the order their first sample comes, the samples of
/// a family in the order they come.
fn families(samples: &[MetricSample]) -> Vec<Vec<&MetricSample>> {
    let mut index = std::collections::HashMap::new();
    let mut out: Vec<Vec<&MetricSample>> = Vec::new();
    for s in samples {
        let i = *index.entry(s.name).or_insert_with(|| {
            out.push(Vec::new());
            out.len() - 1
        });
        out[i].push(s);
    }
    out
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(name: &'static str, rank: usize, value: f64) -> MetricSample {
        MetricSample { name, help: "h", kind: MetricKind::Counter, labels: vec![("rank", rank.to_string())], value }
    }

    /// Two counter families, three ranks, listed rank by rank as a backend does.
    fn rank_outer() -> BackendMetrics {
        let mut samples = Vec::new();
        for rank in 0..3 {
            samples.push(sample("a_total", rank, rank as f64));
            samples.push(sample("b_total", rank, 10.0 + rank as f64));
        }
        BackendMetrics { samples }
    }

    /// Check the text format's grouping: every sample line belongs to the family of the TYPE line
    /// above it (a histogram's `_bucket`, `_sum` and `_count` included), and no family is typed
    /// twice. Returns the sample lines of each family, in order.
    fn grouped(text: &str) -> Vec<(String, Vec<String>)> {
        let mut out: Vec<(String, Vec<String>)> = Vec::new();
        let mut kind = "";
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                let (name, k) = rest.split_once(' ').expect("TYPE name kind");
                assert!(out.iter().all(|(f, _)| f != name), "family {name} typed twice in\n{text}");
                out.push((name.to_string(), Vec::new()));
                kind = match k {
                    "histogram" => "histogram",
                    _ => "",
                };
                continue;
            }
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let name = line.split(['{', ' ']).next().unwrap();
            let (family, lines) = out.last_mut().unwrap_or_else(|| panic!("sample before any TYPE: {line}"));
            let belongs = name == family
                || (kind == "histogram" && ["_bucket", "_sum", "_count"].iter().any(|s| name == format!("{family}{s}")));
            assert!(belongs, "sample `{line}` is outside its family (under {family}) in\n{text}");
            lines.push(line.to_string());
        }
        out
    }

    #[test]
    fn backend_samples_listed_rank_by_rank_render_one_group_per_family() {
        let text = FrontendMetrics::new().render("m", &LoadSnapshot::default(), &rank_outer());
        let families = grouped(&text);
        let lines_of = |f: &str| families.iter().find(|(n, _)| n == f).unwrap_or_else(|| panic!("no {f} in\n{text}")).1.clone();
        let rank = |r: usize| format!("model_name=\"m\",rank=\"{r}\"");
        assert_eq!(lines_of("inferground:a_total"), (0..3).map(|r| format!("inferground:a_total{{{}}} {r}", rank(r))).collect::<Vec<_>>());
        assert_eq!(
            lines_of("inferground:b_total"),
            (0..3).map(|r| format!("inferground:b_total{{{}}} {}", rank(r), 10 + r)).collect::<Vec<_>>()
        );
        // Families keep the order of their first sample.
        let a = families.iter().position(|(n, _)| n == "inferground:a_total").unwrap();
        assert_eq!(families[a + 1].0, "inferground:b_total");
        assert!(text.contains("# HELP inferground:a_total h\n# TYPE inferground:a_total counter\n"));
    }

    #[test]
    fn backend_samples_already_grouped_render_as_before() {
        let mut by_family = rank_outer();
        by_family.samples.sort_by_key(|s| s.name);
        let text = FrontendMetrics::new().render("m", &LoadSnapshot::default(), &by_family);
        let backend = &text[text.find("# HELP inferground:a_total").expect("backend families")..];
        let mut expect = String::new();
        for (f, base) in [("a_total", 0), ("b_total", 10)] {
            expect += &format!("# HELP inferground:{f} h\n# TYPE inferground:{f} counter\n");
            for r in 0..3 {
                expect += &format!("inferground:{f}{{model_name=\"m\",rank=\"{r}\"}} {}\n", base + r);
            }
        }
        assert_eq!(backend, expect);
    }

    #[test]
    fn families_groups_by_name_in_first_seen_order() {
        let samples = rank_outer().samples;
        let groups = families(&samples);
        assert_eq!(groups.len(), 2);
        assert!(groups[0].iter().all(|s| s.name == "a_total") && groups[1].iter().all(|s| s.name == "b_total"));
        assert_eq!(groups[0].iter().map(|s| s.value).collect::<Vec<_>>(), [0.0, 1.0, 2.0]);
        assert!(families(&[]).is_empty());
    }
}
