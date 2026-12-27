//! Frontend Prometheus metrics (`inferground:` prefix; categories follow the
//! `sglang:` / `vllm:` families: request counts, tokens, TTFT, ITL, E2E).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use inferground_backend::{BackendMetrics, LoadSnapshot, MetricKind, MetricSample, RankCacheStats};

/// Which other servers' metric names `/metrics` repeats the per-rank load and
/// cache families under, with the same values (for schedulers that read those
/// names, such as llm-d's and the Gateway API Inference Extension's vLLM
/// configuration, or SGLang's router).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetricsCompat {
    /// `vllm:` names, rank label `engine`.
    pub vllm: bool,
    /// `sglang:` names, rank label `dp_rank`.
    pub sglang: bool,
}

impl Default for MetricsCompat {
    /// `vllm` names on, `sglang` names off.
    fn default() -> Self {
        Self { vllm: true, sglang: false }
    }
}

impl MetricsCompat {
    /// No compatibility names.
    pub const NONE: Self = Self { vllm: false, sglang: false };

    /// From a list of names: `vllm`, `sglang`, or `none` alone (an empty list
    /// is `none` too).
    pub fn parse<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<Self, String> {
        let mut out = Self::NONE;
        let mut none = false;
        for name in names.into_iter().map(str::trim).filter(|n| !n.is_empty()) {
            match name {
                "vllm" => out.vllm = true,
                "sglang" => out.sglang = true,
                "none" => none = true,
                other => return Err(format!("unknown name {other:?} (expected vllm, sglang or none)")),
            }
        }
        if none && out != Self::NONE {
            return Err("none cannot be combined with other names".into());
        }
        Ok(out)
    }

    /// The names that are on, for `--print-config`.
    pub fn names(&self) -> Vec<&'static str> {
        [("vllm", self.vllm), ("sglang", self.sglang)].into_iter().filter(|(_, on)| *on).map(|(n, _)| n).collect()
    }
}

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
    /// Answers whose constraint never started; see `Generation::check_constraint`.
    pub constraint_not_started: Counter,
    pub ttft: Histogram,
    pub itl: Histogram,
    pub e2e: Histogram,
    /// Per request: time from the first to the last output token over the
    /// tokens after the first (vLLM's `request_time_per_output_token`).
    pub tpot: Histogram,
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
            constraint_not_started: Counter::default(),
            ttft: Histogram::new(LATENCY_BUCKETS),
            itl: Histogram::new(LATENCY_BUCKETS),
            e2e: Histogram::new(LATENCY_BUCKETS),
            tpot: Histogram::new(LATENCY_BUCKETS),
        }
    }

    pub fn request(&self, route: &'static str, status: u16) {
        *self.requests.lock().unwrap_or_else(|e| e.into_inner()).entry((route, status)).or_insert(0) += 1;
    }

    /// The `/metrics` text. The families of earlier releases come first and are
    /// unchanged; the per-rank load and cache families follow, then their
    /// copies under the names `compat` selects.
    pub fn render(
        &self,
        model: &str,
        load: &LoadSnapshot,
        backend: &BackendMetrics,
        cache: Option<&[RankCacheStats]>,
        compat: MetricsCompat,
    ) -> String {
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
        let ranks = RankFigures::new(load, cache);
        ranks.render(&mut o, "inferground", &escape(model));
        self.tpot.render(&mut o, "inferground:request_time_per_output_token_seconds", TPOT_HELP, &l);
        let _ = writeln!(
            o,
            "# HELP inferground:constraint_not_started_total Requests whose answer went on after the reasoning without their format constraint starting.\n\
             # TYPE inferground:constraint_not_started_total counter\ninferground:constraint_not_started_total{{{lb}}} {}",
            self.constraint_not_started.get()
        );
        if compat.vllm {
            ranks.render(&mut o, "vllm", &escape(model));
            self.ttft.render(&mut o, "vllm:time_to_first_token_seconds", "Time to first token.", &l);
            self.itl.render(&mut o, "vllm:inter_token_latency_seconds", "Inter-token latency.", &l);
            self.e2e.render(&mut o, "vllm:e2e_request_latency_seconds", "End-to-end request latency.", &l);
            self.tpot.render(&mut o, "vllm:request_time_per_output_token_seconds", TPOT_HELP, &l);
        }
        if compat.sglang {
            ranks.render_sglang(&mut o, &escape(model));
        }
        o
    }
}

const TPOT_HELP: &str = "Time per output token of each request after its first token.";

/// The per-rank figures `/metrics` shows under each naming.
struct RankFigures {
    waiting: Vec<(usize, f64)>,
    running: Vec<(usize, f64)>,
    /// used / total pages, ranks with a known total only.
    usage: Vec<(usize, f64)>,
    queried: Vec<(usize, f64)>,
    hits: Vec<(usize, f64)>,
    /// (rank, page tokens, total pages), ranks reporting both only.
    pages: Vec<(usize, u32, u64)>,
}

impl RankFigures {
    fn new(load: &LoadSnapshot, cache: Option<&[RankCacheStats]>) -> Self {
        let r = &load.ranks;
        let cache = cache.unwrap_or(&[]);
        Self {
            waiting: r.iter().enumerate().map(|(i, l)| (i, l.queued as f64)).collect(),
            running: r.iter().enumerate().map(|(i, l)| (i, l.running as f64)).collect(),
            usage: r
                .iter()
                .enumerate()
                .filter(|(_, l)| l.kv_total_pages > 0)
                .map(|(i, l)| (i, l.kv_used_pages as f64 / l.kv_total_pages as f64))
                .collect(),
            queried: cache.iter().enumerate().map(|(i, c)| (i, c.prefix_queried_tokens as f64)).collect(),
            hits: cache.iter().enumerate().map(|(i, c)| (i, c.prefix_hit_tokens as f64)).collect(),
            pages: cache
                .iter()
                .zip(r)
                .enumerate()
                .filter(|(_, (c, l))| c.page_tokens > 0 && l.kv_total_pages > 0)
                .map(|(i, (c, l))| (i, c.page_tokens, l.kv_total_pages))
                .collect(),
        }
    }

    /// The vLLM-shaped families under `prefix` (`inferground` or `vllm`), rank
    /// label `engine` as vLLM's.
    fn render(&self, o: &mut String, prefix: &str, model: &str) {
        let rank_label = "engine";
        let fam = |o: &mut String, name: &str, help: &str, kind: &str, v: &[(usize, f64)]| {
            family_by_rank(o, &format!("{prefix}:{name}"), help, kind, model, rank_label, v)
        };
        fam(o, "num_requests_waiting", "Requests admitted by the rank and not yet scheduled.", "gauge", &self.waiting);
        fam(o, "num_requests_running", "Requests in the rank's running batch.", "gauge", &self.running);
        fam(o, "kv_cache_usage_perc", "Fraction of the rank's KV pages in use (0 to 1).", "gauge", &self.usage);
        fam(o, "prefix_cache_queries_total", "Prompt tokens looked up in the prefix cache.", "counter", &self.queried);
        fam(o, "prefix_cache_hits_total", "Prompt tokens found in the prefix cache.", "counter", &self.hits);
        if !self.pages.is_empty() {
            let name = format!("{prefix}:cache_config_info");
            let _ = writeln!(o, "# HELP {name} KV cache configuration of the rank.\n# TYPE {name} gauge");
            for (rank, block, blocks) in &self.pages {
                let _ = writeln!(
                    o,
                    "{name}{{model_name=\"{model}\",{rank_label}=\"{rank}\",block_size=\"{block}\",num_gpu_blocks=\"{blocks}\"}} 1"
                );
            }
        }
    }

    /// SGLang's names for the same figures (rank label `dp_rank`).
    fn render_sglang(&self, o: &mut String, model: &str) {
        let fam = |o: &mut String, name: &str, help: &str, v: &[(usize, f64)]| {
            family_by_rank(o, &format!("sglang:{name}"), help, "gauge", model, "dp_rank", v)
        };
        fam(o, "num_queue_reqs", "Requests admitted by the rank and not yet scheduled.", &self.waiting);
        fam(o, "num_running_reqs", "Requests in the rank's running batch.", &self.running);
        fam(o, "token_usage", "Fraction of the rank's KV pages in use (0 to 1).", &self.usage);
        let page: Vec<(usize, f64)> = self.pages.iter().map(|(r, b, _)| (*r, *b as f64)).collect();
        let num: Vec<(usize, f64)> = self.pages.iter().map(|(r, _, n)| (*r, *n as f64)).collect();
        fam(o, "page_size", "Tokens per KV page.", &page);
        fam(o, "num_pages", "KV pages of the rank.", &num);
    }
}

/// One family with a sample per rank; nothing when no rank reports it.
fn family_by_rank(o: &mut String, name: &str, help: &str, kind: &str, model: &str, rank_label: &str, values: &[(usize, f64)]) {
    if values.is_empty() {
        return;
    }
    let _ = writeln!(o, "# HELP {name} {help}\n# TYPE {name} {kind}");
    for (rank, v) in values {
        let _ = writeln!(o, "{name}{{model_name=\"{model}\",{rank_label}=\"{rank}\"}} {v}");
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
    use inferground_backend::RankLoad;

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
        let text = FrontendMetrics::new().render("m", &LoadSnapshot::default(), &rank_outer(), None, MetricsCompat::NONE);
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
        let text = FrontendMetrics::new().render("m", &LoadSnapshot::default(), &by_family, None, MetricsCompat::NONE);
        let start = text.find("# HELP inferground:a_total").expect("backend families");
        // The families added after the backend's start at the TPOT histogram (no ranks here).
        let end = text.find("# HELP inferground:request_time_per_output_token_seconds").expect("TPOT family");
        let backend = &text[start..end];
        let mut expect = String::new();
        for (f, base) in [("a_total", 0), ("b_total", 10)] {
            expect += &format!("# HELP inferground:{f} h\n# TYPE inferground:{f} counter\n");
            for r in 0..3 {
                expect += &format!("inferground:{f}{{model_name=\"m\",rank=\"{r}\"}} {}\n", base + r);
            }
        }
        assert_eq!(backend, expect);
    }

    /// Counters and histograms set, two ranks (the second with an empty KV
    /// cache), and the backend's own families.
    fn filled() -> (FrontendMetrics, LoadSnapshot) {
        let m = FrontendMetrics::new();
        m.request("chat", 200);
        m.request("chat", 400);
        m.prompt_tokens.add(100);
        m.generation_tokens.add(20);
        m.cached_tokens.add(30);
        m.aborted.add(1);
        m.disconnected.add(2);
        m.ttft.observe(0.03);
        m.itl.observe(0.007);
        m.e2e.observe(1.5);
        let load = LoadSnapshot {
            ranks: vec![
                RankLoad { running: 3, queued: 1, reserved_tokens: 9, kv_used_pages: 40, kv_total_pages: 100 },
                RankLoad { running: 0, queued: 2, reserved_tokens: 0, kv_used_pages: 0, kv_total_pages: 100 },
            ],
        };
        (m, load)
    }

    fn cache() -> Vec<RankCacheStats> {
        vec![
            RankCacheStats { page_tokens: 64, prefix_queried_tokens: 1000, prefix_hit_tokens: 600 },
            RankCacheStats { page_tokens: 64, prefix_queried_tokens: 10, prefix_hit_tokens: 0 },
        ]
    }

    /// The text without the process families, whose values vary.
    fn stable(text: &str) -> String {
        text.lines()
            .filter(|l| {
                let name = l.strip_prefix("# HELP ").or_else(|| l.strip_prefix("# TYPE ")).unwrap_or(l);
                !(name.starts_with("process_") || name.starts_with("inferground:worker_"))
            })
            .map(|l| format!("{l}\n"))
            .collect()
    }

    /// The families of earlier releases keep their names, types, labels and
    /// order, whatever the new families and compatibility names add after them.
    #[test]
    fn existing_families_match_the_golden_text() {
        let golden = include_str!("testdata/metrics-golden.txt");
        let (m, load) = filled();
        let cache = cache();
        for (c, compat) in [(None, MetricsCompat::NONE), (Some(&cache[..]), MetricsCompat::default()), (Some(&cache[..]), MetricsCompat { vllm: true, sglang: true })] {
            let text = stable(&m.render("m", &load, &rank_outer(), c, compat));
            assert!(text.starts_with(golden), "changed existing families:\n{text}");
            grouped(&text);
        }
    }

    fn lines_of(text: &str, family: &str) -> Vec<String> {
        grouped(text).into_iter().find(|(n, _)| n == family).map(|(_, l)| l).unwrap_or_default()
    }

    #[test]
    fn rank_families_carry_the_load_and_cache_figures() {
        let (m, load) = filled();
        let text = m.render("m", &load, &BackendMetrics::default(), Some(&cache()), MetricsCompat::NONE);
        let e = |r: u32| format!("model_name=\"m\",engine=\"{r}\"");
        assert_eq!(
            lines_of(&text, "inferground:num_requests_waiting"),
            [format!("inferground:num_requests_waiting{{{}}} 1", e(0)), format!("inferground:num_requests_waiting{{{}}} 2", e(1))]
        );
        assert_eq!(
            lines_of(&text, "inferground:num_requests_running"),
            [format!("inferground:num_requests_running{{{}}} 3", e(0)), format!("inferground:num_requests_running{{{}}} 0", e(1))]
        );
        assert_eq!(
            lines_of(&text, "inferground:kv_cache_usage_perc"),
            [format!("inferground:kv_cache_usage_perc{{{}}} 0.4", e(0)), format!("inferground:kv_cache_usage_perc{{{}}} 0", e(1))]
        );
        assert_eq!(
            lines_of(&text, "inferground:prefix_cache_queries_total"),
            [format!("inferground:prefix_cache_queries_total{{{}}} 1000", e(0)), format!("inferground:prefix_cache_queries_total{{{}}} 10", e(1))]
        );
        assert_eq!(
            lines_of(&text, "inferground:prefix_cache_hits_total"),
            [format!("inferground:prefix_cache_hits_total{{{}}} 600", e(0)), format!("inferground:prefix_cache_hits_total{{{}}} 0", e(1))]
        );
        assert_eq!(
            lines_of(&text, "inferground:cache_config_info"),
            (0..2).map(|r| format!("inferground:cache_config_info{{{},block_size=\"64\",num_gpu_blocks=\"100\"}} 1", e(r))).collect::<Vec<_>>()
        );
        assert!(text.contains("# TYPE inferground:prefix_cache_hits_total counter\n"));
        assert!(text.contains("# TYPE inferground:request_time_per_output_token_seconds histogram\n"));
        assert!(!text.contains("vllm:") && !text.contains("sglang:"), "compatibility names off:\n{text}");
    }

    #[test]
    fn figures_a_backend_does_not_report_are_left_out() {
        let mut load = filled().1;
        load.ranks[1].kv_total_pages = 0;
        let text = FrontendMetrics::new().render("m", &load, &BackendMetrics::default(), None, MetricsCompat::default());
        assert_eq!(lines_of(&text, "vllm:kv_cache_usage_perc"), ["vllm:kv_cache_usage_perc{model_name=\"m\",engine=\"0\"} 0.4"]);
        for family in ["prefix_cache_queries_total", "prefix_cache_hits_total", "cache_config_info"] {
            assert!(!text.contains(&format!("inferground:{family}")) && !text.contains(&format!("vllm:{family}")), "{family} in\n{text}");
        }
    }

    #[test]
    fn compatibility_names_repeat_the_same_values() {
        let (m, load) = filled();
        m.tpot.observe(0.02);
        let both = MetricsCompat { vllm: true, sglang: true };
        let text = m.render("m", &load, &BackendMetrics::default(), Some(&cache()), both);
        for family in [
            "num_requests_waiting",
            "num_requests_running",
            "kv_cache_usage_perc",
            "prefix_cache_queries_total",
            "prefix_cache_hits_total",
            "cache_config_info",
        ] {
            let ours = lines_of(&text, &format!("inferground:{family}"));
            let vllm: Vec<String> = lines_of(&text, &format!("vllm:{family}")).iter().map(|l| l.replacen("vllm:", "inferground:", 1)).collect();
            assert!(!ours.is_empty());
            assert_eq!(vllm, ours, "{family}");
        }
        for (ours, theirs) in [
            ("inferground:time_to_first_token_seconds", "vllm:time_to_first_token_seconds"),
            ("inferground:inter_token_latency_seconds", "vllm:inter_token_latency_seconds"),
            ("inferground:e2e_request_latency_seconds", "vllm:e2e_request_latency_seconds"),
            ("inferground:request_time_per_output_token_seconds", "vllm:request_time_per_output_token_seconds"),
        ] {
            let a = lines_of(&text, ours);
            let b: Vec<String> = lines_of(&text, theirs).iter().map(|l| l.replacen(theirs, ours, 1)).collect();
            assert!(!a.is_empty());
            assert_eq!(a, b, "{theirs}");
        }
        let d = |r: u32| format!("model_name=\"m\",dp_rank=\"{r}\"");
        assert_eq!(lines_of(&text, "sglang:num_queue_reqs"), [format!("sglang:num_queue_reqs{{{}}} 1", d(0)), format!("sglang:num_queue_reqs{{{}}} 2", d(1))]);
        assert_eq!(lines_of(&text, "sglang:num_running_reqs"), [format!("sglang:num_running_reqs{{{}}} 3", d(0)), format!("sglang:num_running_reqs{{{}}} 0", d(1))]);
        assert_eq!(lines_of(&text, "sglang:token_usage"), [format!("sglang:token_usage{{{}}} 0.4", d(0)), format!("sglang:token_usage{{{}}} 0", d(1))]);
        assert_eq!(lines_of(&text, "sglang:page_size"), [format!("sglang:page_size{{{}}} 64", d(0)), format!("sglang:page_size{{{}}} 64", d(1))]);
        assert_eq!(lines_of(&text, "sglang:num_pages"), [format!("sglang:num_pages{{{}}} 100", d(0)), format!("sglang:num_pages{{{}}} 100", d(1))]);
    }

    #[test]
    fn compatibility_list_parses() {
        assert_eq!(MetricsCompat::default(), MetricsCompat { vllm: true, sglang: false });
        assert_eq!(MetricsCompat::parse(["vllm"]), Ok(MetricsCompat::default()));
        assert_eq!(MetricsCompat::parse(" sglang , vllm ".split(',')), Ok(MetricsCompat { vllm: true, sglang: true }));
        assert_eq!(MetricsCompat::parse(["none"]), Ok(MetricsCompat::NONE));
        assert_eq!(MetricsCompat::parse([""]), Ok(MetricsCompat::NONE));
        assert_eq!(MetricsCompat::parse(Vec::<&str>::new()), Ok(MetricsCompat::NONE));
        assert!(MetricsCompat::parse(["none", "vllm"]).is_err());
        assert!(MetricsCompat::parse(["trtllm"]).is_err());
        assert_eq!(MetricsCompat { vllm: true, sglang: true }.names(), ["vllm", "sglang"]);
        assert!(MetricsCompat::NONE.names().is_empty());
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
