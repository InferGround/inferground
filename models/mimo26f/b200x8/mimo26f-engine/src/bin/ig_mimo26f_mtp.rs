//! ig-mimo26f-mtp: the three MTP heads and the sampler shim's entries of one rank, replayed on the
//! competitor's dump (`scripts/mimo26f/p5-dump.sh`) and compared byte for byte.
//!
//! For every prefill draft extend of the rank (`rank<R>/x<NNNN>`) and every head in it, in dump order: the
//! competitor's input ids, positions and target hidden states go through our head's forward with the same
//! request split and the same rows. Before it, the keys and values the competitor's same head wrote for the
//! same request in earlier extends are written into our head's draft pool (every one the dump holds; the
//! window's must be there). Every site the dump holds (enorm, hnorm, attn_in, q / k / v, the attention output,
//! ffn_in, final, the logits, the draft top1) is compared (M1), and the shim's `draft_top1` runs on the
//! competitor's logits (M2). Then the sampling dumps:
//!   S1   the ordinary sampler: `temperature_softmax` on the logits and temperatures it received, against
//!        its probs (S1b: the same on the divided logits with temperature 1, the softmax alone);
//!   S2   the verify's `sampling_softmax`: `temperature_softmax` on its logits and expanded temperatures;
//!   S3   `top_k_renorm` (deterministic) on the competitor's input against its output (reported, rows);
//!   S4   `top_p_renorm` on the competitor's input against its output;
//!   S5   the greedy verify: `argmax_f32` on its logits against `target_predict`.
//!
//! Usage:
//!   ig-mimo26f-mtp --dump DIR --rank R --weights DIR --out DIR --backend fake-device
//!   ig-mimo26f-mtp --dump DIR --rank R --weights DIR --out DIR --backend device --kit DIR --arms FILE
//!       --rope-swa FILE [--device-id N]
//!   [--pool-pages N] [--workspace-bytes N]
//!
//! `--pool-pages`: the pages of each head's draft pool (default: what the largest extend needs, at least 64; a
//! sliding-window call reads at most 257 keys, so the plan is the competitor's from 3 pages on).
//!
//! `--arms`: `{"o_proj": {"<rows>": "gemmex" | "lt"}, "lm_head": {"<requests>": ...}}`, the cuBLAS path the
//! competitor's torch takes for `F.linear` of `[rows, 8192]` by `[4096, 8192]` (eh_proj at every row count,
//! o_proj above 16 rows) and for the LM head at every request count. `--rope-swa`: the competitor's
//! sliding-window RoPE table (bf16 `[rows, 64]`). The fake device takes GemmEx and a host table.
//!
//! Writes OUT/report-rank<R>.json and prints `IG_MIMO26F_MTP {summary}` as its last line. Exit status 0 when
//! the replay ran (the comparison is in the report), 3 when it could not, 2 usage.
//!
//! English-only code (gate: scripts/check-code-english.sh).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use mimo26f_engine::mimo::checkpoint::Checkpoint;
use mimo26f_engine::mimo::device::backend::{host_rope_table, DeviceLayer0, Layer0Config, DEFAULT_BLAS_WORKSPACE};
use mimo26f_engine::mimo::device::cuda::CudaDevice;
use mimo26f_engine::mimo::device::fake::FakeDevice;
use mimo26f_engine::mimo::device::kit::Kit;
use mimo26f_engine::mimo::device::mtp::{slot_bytes, HeadTables, HostMtpHead, MtpHeads, Site, MTP_HEADS};
use mimo26f_engine::mimo::device::s2::Arms;
use mimo26f_engine::mimo::device::s5::host_meta;
use mimo26f_engine::mimo::device::{BlasPath, DevPtr, Device};
use mimo26f_engine::mimo::layer0::{Layer0Weights, HIDDEN};
use serde_json::{json, Value};

const PAGE: usize = 128;
/// Keys before the first extend row a window (128, 0) query still reads.
const WINDOW: usize = 128;
/// The sites of a head's forward, in the order the forward reaches them.
const SITES: [&str; 21] = [
    "enorm.x",
    "enorm.out",
    "hnorm.out",
    "attn_in.x",
    "attn_in.out",
    "attn.q",
    "attn.k",
    "attn.v",
    "attn.out",
    "ffn_in.x",
    "ffn_in.residual",
    "ffn_in.out",
    "ffn_in.res_out",
    "final.x",
    "final.residual",
    "final.out",
    "final.res_out",
    "logits",
    "top1.probs",
    "top1.p",
    "top1.index",
];

struct Args {
    dump: PathBuf,
    rank: usize,
    weights: PathBuf,
    out: PathBuf,
    backend: String,
    kit: Option<PathBuf>,
    arms: Option<PathBuf>,
    rope_swa: Option<PathBuf>,
    device_id: i32,
    pool_pages: usize,
    workspace_bytes: usize,
}

fn usage(msg: &str) -> ExitCode {
    eprintln!("ig-mimo26f-mtp: {msg}");
    eprintln!(
        "usage: ig-mimo26f-mtp --dump DIR --rank R --weights DIR --out DIR --backend fake-device|device \
         [--kit DIR --arms FILE --rope-swa FILE] [--device-id N] [--pool-pages N] [--workspace-bytes N]"
    );
    ExitCode::from(2)
}

fn parse() -> Result<Args, String> {
    let mut m: HashMap<String, String> = HashMap::new();
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let key = k.strip_prefix("--").ok_or_else(|| format!("unexpected argument {k}"))?.to_string();
        let v = it.next().ok_or_else(|| format!("--{key} needs a value"))?;
        if m.insert(key.clone(), v).is_some() {
            return Err(format!("--{key} given twice"));
        }
    }
    let mut take = |k: &str| m.remove(k);
    let need = |v: Option<String>, k: &str| v.ok_or_else(|| format!("--{k} is required"));
    let num = |v: Option<String>, k: &str, d: usize| -> Result<usize, String> {
        v.map_or(Ok(d), |s| s.parse().map_err(|_| format!("--{k}: not a number: {s}")))
    };
    let a = Args {
        dump: need(take("dump"), "dump")?.into(),
        rank: num(Some(need(take("rank"), "rank")?), "rank", 0)?,
        weights: need(take("weights"), "weights")?.into(),
        out: need(take("out"), "out")?.into(),
        backend: need(take("backend"), "backend")?,
        kit: take("kit").map(PathBuf::from),
        arms: take("arms").map(PathBuf::from),
        rope_swa: take("rope-swa").map(PathBuf::from),
        device_id: num(take("device-id"), "device-id", 0)? as i32,
        pool_pages: num(take("pool-pages"), "pool-pages", 0)?,
        workspace_bytes: num(take("workspace-bytes"), "workspace-bytes", DEFAULT_BLAS_WORKSPACE)?,
    };
    if let Some(k) = m.keys().next() {
        return Err(format!("unknown option --{k}"));
    }
    match &a.backend[..] {
        "fake-device" => {}
        "device" => {
            if a.kit.is_none() || a.arms.is_none() || a.rope_swa.is_none() {
                return Err("the device backend needs --kit, --arms and --rope-swa".into());
            }
        }
        b => return Err(format!("--backend {b}: fake-device or device")),
    }
    Ok(a)
}

// ------------------------------------------------------------------------------------------------ the dump
struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    bytes: usize,
}

/// The dump's index lines (every `index-*.jsonl`) and its tensor files.
struct Dump {
    root: PathBuf,
    events: Vec<Value>,
    heads: Vec<Value>,
    tensors: HashMap<String, TensorMeta>,
    hook_errors: usize,
}

impl Dump {
    fn open(root: &Path) -> Result<Dump, String> {
        let mut d = Dump { root: root.to_path_buf(), events: Vec::new(), heads: Vec::new(), tensors: HashMap::new(), hook_errors: 0 };
        let mut files: Vec<PathBuf> = std::fs::read_dir(root)
            .map_err(|e| format!("read {}: {e}", root.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("index-") && n.ends_with(".jsonl")))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!("{}: no index-*.jsonl", root.display()));
        }
        for f in files {
            let text = std::fs::read_to_string(&f).map_err(|e| format!("read {}: {e}", f.display()))?;
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let v: Value = serde_json::from_str(line).map_err(|e| format!("{}: {e}", f.display()))?;
                match v["t"].as_str() {
                    Some("event") => d.events.push(v),
                    Some("head") => d.heads.push(v),
                    Some("error") => d.hook_errors += 1,
                    Some("tensor") => {
                        let key = format!("{}/{}", v["dir"].as_str().unwrap_or(""), v["name"].as_str().unwrap_or(""));
                        let shape = v["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
                        let meta = TensorMeta { dtype: v["dtype"].as_str().unwrap_or("").to_string(), shape, bytes: v["bytes"].as_u64().unwrap_or(0) as usize };
                        d.tensors.insert(key, meta);
                    }
                    _ => {}
                }
            }
        }
        Ok(d)
    }

    fn has(&self, dir: &str, name: &str) -> bool {
        self.tensors.contains_key(&format!("{dir}/{name}"))
    }

    fn meta(&self, dir: &str, name: &str) -> Result<&TensorMeta, String> {
        self.tensors.get(&format!("{dir}/{name}")).ok_or_else(|| format!("dump: no {dir}/{name} in the index"))
    }

    fn raw(&self, dir: &str, name: &str) -> Result<Vec<u8>, String> {
        let m = self.meta(dir, name)?;
        let p = self.root.join(dir).join(format!("{name}.bin"));
        let b = std::fs::read(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
        if b.len() != m.bytes {
            return Err(format!("{}: {} bytes, the index says {}", p.display(), b.len(), m.bytes));
        }
        Ok(b)
    }

    /// An integer tensor (int64 or int32) as i64.
    fn ints(&self, dir: &str, name: &str) -> Result<Vec<i64>, String> {
        let b = self.raw(dir, name)?;
        match &self.meta(dir, name)?.dtype[..] {
            "int64" => Ok(b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes"))).collect()),
            "int32" => Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().expect("4 bytes")) as i64).collect()),
            t => Err(format!("dump: {dir}/{name} is {t}, not an integer tensor")),
        }
    }

    fn typed(&self, dir: &str, name: &str, dtype: &str) -> Result<Vec<u8>, String> {
        let t = &self.meta(dir, name)?.dtype;
        if t != dtype {
            return Err(format!("dump: {dir}/{name} is {t}, not {dtype}"));
        }
        self.raw(dir, name)
    }

    /// The `[rows, cols]` of a 2-D (or `[rows, 1]`-like) tensor.
    fn rows_cols(&self, dir: &str, name: &str) -> Result<(usize, usize), String> {
        let s = &self.meta(dir, name)?.shape;
        match s.len() {
            1 => Ok((s[0], 1)),
            0 => Err(format!("dump: {dir}/{name} is a scalar")),
            _ => Ok((s[0], s[1..].iter().product())),
        }
    }
}

fn event_number(dir: &str) -> usize {
    dir.rsplit('/').next().map(|s| s.trim_start_matches(|c: char| c.is_ascii_alphabetic())).and_then(|s| s.parse().ok()).unwrap_or(usize::MAX)
}

fn usizes(v: &Value) -> Option<Vec<usize>> {
    v.as_array()?.iter().map(|x| x.as_u64().map(|x| x as usize)).collect()
}

fn rid_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

// ------------------------------------------------------------------------------------------------ compare
fn hex(b: &[u8]) -> String {
    b.iter().rev().map(|x| format!("{x:02x}")).collect()
}

/// Byte equality of two tensors of `elem`-byte elements, `cols` per row: equal, or how many elements differ
/// and the first one.
fn compare(ours: &[u8], theirs: &[u8], elem: usize, cols: usize) -> Value {
    if ours.len() != theirs.len() {
        return json!({"equal": false, "bytes": [ours.len(), theirs.len()]});
    }
    let mut n = 0usize;
    let mut first = None;
    for (i, (a, b)) in ours.chunks_exact(elem).zip(theirs.chunks_exact(elem)).enumerate() {
        if a != b {
            n += 1;
            if first.is_none() {
                first = Some((i, hex(a), hex(b)));
            }
        }
    }
    match first {
        None => json!({"equal": true}),
        Some((i, a, b)) => json!({"equal": false, "differ": n, "of": ours.len() / elem, "first": {"row": i / cols.max(1), "col": i % cols.max(1), "ours": a, "theirs": b}}),
    }
}

/// Rows equal byte for byte, and the first row that is not.
fn compare_rows(ours: &[u8], theirs: &[u8], row_bytes: usize) -> Value {
    if ours.len() != theirs.len() || row_bytes == 0 {
        return json!({"equal": false, "bytes": [ours.len(), theirs.len()]});
    }
    let rows = ours.len() / row_bytes;
    let differ: Vec<usize> = (0..rows).filter(|&r| ours[r * row_bytes..(r + 1) * row_bytes] != theirs[r * row_bytes..(r + 1) * row_bytes]).collect();
    json!({"equal": differ.is_empty(), "rows": rows, "equal_rows": rows - differ.len(), "first_row": differ.first()})
}

fn download<D: Device>(dev: &mut D, ptr: DevPtr, bytes: usize) -> mimo26f_engine::Result<Vec<u8>> {
    let mut v = vec![0u8; bytes];
    dev.download(ptr, &mut v)?;
    Ok(v)
}

fn upload_new<D: Device>(dev: &mut D, data: &[u8]) -> mimo26f_engine::Result<DevPtr> {
    let p = dev.alloc(data.len().max(1))?;
    dev.upload(p, data)?;
    Ok(p)
}

/// A site's rows, compact.
fn site_bytes<D: Device>(dev: &mut D, s: Site) -> mimo26f_engine::Result<Vec<u8>> {
    if s.rows == 0 {
        return Ok(Vec::new());
    }
    let block = download(dev, s.ptr, ((s.rows - 1) * s.pitch + s.cols) * s.elem)?;
    if s.pitch == s.cols {
        return Ok(block);
    }
    let mut out = Vec::with_capacity(s.rows * s.cols * s.elem);
    for r in 0..s.rows {
        out.extend_from_slice(&block[r * s.pitch * s.elem..(r * s.pitch + s.cols) * s.elem]);
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ replay
/// The keys and values the competitor's heads wrote, by (head, request id), by position.
type KvRows = HashMap<(usize, String), BTreeMap<i64, (Vec<u8>, Vec<u8>)>>;

struct Replay<'r> {
    dump: &'r Dump,
    heads: &'r MtpHeads,
    tables: HeadTables,
    arms: &'r Arms,
    kv: KvRows,
    harness: Vec<String>,
}

impl Replay<'_> {
    fn refuse(&mut self, dir: &str, why: String) -> Result<Option<Value>, String> {
        self.harness.push(format!("{dir}: {why}"));
        Ok(None)
    }

    /// The competitor's keys and values of one extend's rows, for the later extends of the same requests.
    fn remember_kv(&mut self, k: usize, hdir: &str, rids: &[String], ext: &[usize], positions: &[i64]) {
        let (kb, vb) = slot_bytes();
        let t = positions.len();
        let rows = match (self.dump.raw(hdir, "attn.k"), self.dump.raw(hdir, "attn.v")) {
            (Ok(kr), Ok(vr)) if kr.len() == t * kb && vr.len() == t * vb => (kr, vr),
            (Ok(_), Ok(_)) => {
                self.harness.push(format!("{hdir}: attn.k / attn.v are not [{t}, 8, 192] / [{t}, 8, 128]"));
                return;
            }
            (Err(x), _) | (_, Err(x)) => {
                self.harness.push(format!("{hdir}: the keys and values: {x}"));
                return;
            }
        };
        let mut row = 0;
        for (i, rid) in rids.iter().enumerate() {
            let m = self.kv.entry((k, rid.clone())).or_default();
            for _ in 0..ext[i] {
                m.insert(positions[row], (rows.0[row * kb..(row + 1) * kb].to_vec(), rows.1[row * vb..(row + 1) * vb].to_vec()));
                row += 1;
            }
        }
    }

    /// One head's forward of one draft extend; `None` when the dump cannot drive it (the reason is in
    /// `harness`). An error is a device failure.
    fn head<'a, D: Device>(&mut self, l0: &mut DeviceLayer0<'a, D>, ev: &Value, hd: &Value) -> Result<Option<Value>, String> {
        let e = |x: mimo26f_engine::Error| x.to_string();
        let edir = ev["dir"].as_str().unwrap_or("").to_string();
        let hdir = hd["dir"].as_str().unwrap_or("").to_string();
        let k = hd["k"].as_u64().unwrap_or(u64::MAX) as usize;
        if k >= MTP_HEADS {
            return self.refuse(&hdir, format!("head {k}"));
        }
        let ext = usizes(&hd["extend_seq_lens"]).or_else(|| usizes(&ev["extend_lens"]));
        let pre = usizes(&hd["extend_prefix_lens"]).or_else(|| usizes(&ev["prefix_lens"]));
        let rids: Vec<String> = ev["rids"].as_array().map(|a| a.iter().map(rid_of).collect()).unwrap_or_default();
        let (ext, pre) = match (ext, pre) {
            (Some(x), Some(p)) if x.len() == p.len() && x.len() == rids.len() && !x.is_empty() => (x, p),
            _ => return self.refuse(&hdir, "extend and prefix lengths disagree with the requests".into()),
        };
        let (ids, positions) = match (self.dump.ints(&hdir, "input_ids"), self.dump.ints(&hdir, "positions")) {
            (Ok(i), Ok(p)) => (i, p),
            (Err(x), _) | (_, Err(x)) => return self.refuse(&hdir, x),
        };
        let t = ids.len();
        let real: usize = ext.iter().sum();
        if t != real || positions.len() != t {
            return self.refuse(&hdir, format!("{t} rows for {real} extend tokens (padded rows are not replayed)"));
        }
        // This extend's positions come after every earlier key it reads: held from here on, replayed or not.
        self.remember_kv(k, &hdir, &rids, &ext, &positions);
        let hsrc = if hd["h_target_same"] == json!(false) && self.dump.has(&hdir, "spec_hidden") { (hdir.clone(), "spec_hidden") } else { (edir.clone(), "h_target") };
        let h = match self.dump.typed(&hsrc.0, hsrc.1, "bfloat16") {
            Ok(h) if h.len() == t * HIDDEN * 2 => h,
            Ok(h) => return self.refuse(&hdir, format!("{}/{}: {} bytes for {t} rows", hsrc.0, hsrc.1, h.len())),
            Err(x) => return self.refuse(&hdir, x),
        };
        // Pages: request i takes ceil((prefix + extend) / 128) pages from page 1 on, in order.
        let mut pieces = Vec::new();
        let mut base = 1;
        for (&x, &p) in ext.iter().zip(&pre) {
            pieces.push((base, p, x));
            base += (p + x).div_ceil(PAGE);
        }
        if base > self.heads.pool_pages() {
            let why = format!("{base} pages, the draft pools hold {}", self.heads.pool_pages());
            return self.refuse(&hdir, why);
        }
        let meta = host_meta(&pieces, 0).map_err(e)?;
        if meta.positions != positions {
            return self.refuse(&hdir, "positions are not prefix..prefix+extend per request".into());
        }
        // The competitor's earlier keys and values of each request: every one held, the window's required.
        let mut inject = (Vec::new(), Vec::new(), Vec::new());
        let mut injected = 0usize;
        for (i, rid) in rids.iter().enumerate() {
            let (b, p, _) = pieces[i];
            if p == 0 {
                continue;
            }
            let held = self.kv.get(&(k, rid.clone()));
            let missing = (p.saturating_sub(WINDOW)..p).filter(|&q| held.is_none_or(|m| !m.contains_key(&(q as i64)))).count();
            if missing > 0 {
                return self.refuse(&hdir, format!("request {rid}: {missing} of the window's earlier keys are not in the dump"));
            }
            for (&q, (kr, vr)) in held.expect("checked").range(0..p as i64) {
                inject.0.push((b * PAGE) as i64 + q);
                inject.1.extend_from_slice(kr);
                inject.2.extend_from_slice(vr);
                injected += 1;
            }
        }
        let mark = l0.dev.alloc_mark();
        let run = (|| -> Result<Value, String> {
            self.heads.zero_pages(&mut l0.dev, k, base).map_err(e)?;
            if !inject.0.is_empty() {
                self.heads.write_kv(&mut l0.dev, k, &inject.0, &inject.1, &inject.2).map_err(e)?;
            }
            let hp = upload_new(&mut l0.dev, &h).map_err(e)?;
            let mut sites: Vec<(String, Value)> = Vec::new();
            let dump = self.dump;
            let hd_dir = hdir.clone();
            let mut rec = |l0: &mut DeviceLayer0<'a, D>, name: &str, s: Site| -> mimo26f_engine::Result<()> {
                let v = if !dump.has(&hd_dir, name) {
                    json!({"equal": false, "missing": true})
                } else {
                    let ours = site_bytes(&mut l0.dev, s)?;
                    match dump.raw(&hd_dir, name) {
                        Ok(theirs) => compare(&ours, &theirs, s.elem, s.cols),
                        Err(x) => json!({"equal": false, "missing": true, "error": x}),
                    }
                };
                sites.push((name.to_string(), v));
                Ok(())
            };
            let env = self.tables.env(self.arms);
            let out = self.heads.forward(l0, k, &ids, hp, &meta, &env, Some(&mut rec)).map_err(e)?;
            // M2: the shim's draft top1 on the competitor's logits.
            let s = out.requests;
            let mut m2 = serde_json::Map::new();
            let theirs = self.dump.typed(&hdir, "logits", "float32").and_then(|b| Ok((b, self.dump.rows_cols(&hdir, "logits")?)));
            match theirs {
                Err(x) => {
                    m2.insert("error".into(), json!(x));
                }
                Ok((theirs, (lr, lc))) if lr != s || theirs.len() != s * lc * 4 => {
                    m2.insert("shape".into(), json!([lr, lc, s]));
                }
                Ok((theirs, (_, lc))) => {
                    let dev = &mut l0.dev;
                    let lp = upload_new(dev, &theirs).map_err(e)?;
                    let (probs, p, index) = (dev.alloc(s * lc * 4).map_err(e)?, dev.alloc(s * 4).map_err(e)?, dev.alloc(s * 8).map_err(e)?);
                    dev.draft_top1(lp, s, lc, probs, p, index).map_err(e)?;
                    for (name, ptr, bytes, elem, cols) in [("top1.probs", probs, s * lc * 4, 4, lc), ("top1.p", p, s * 4, 4, 1), ("top1.index", index, s * 8, 8, 1)] {
                        let ours = download(dev, ptr, bytes).map_err(e)?;
                        let c = match self.dump.raw(&hdir, name) {
                            Ok(t) => compare(&ours, &t, elem, cols),
                            Err(x) => json!({"equal": false, "missing": true, "error": x}),
                        };
                        m2.insert(name.into(), c);
                    }
                }
            }
            let compared: Vec<&str> = sites.iter().map(|(n, _)| n.as_str()).collect();
            let absent: Vec<&str> = SITES.iter().copied().filter(|n| !compared.contains(n)).collect();
            let first = sites.iter().find(|(_, v)| v["equal"] != json!(true)).map(|(n, _)| n.clone());
            let m1 = first.is_none() && absent.is_empty();
            let m2_equal = ["top1.probs", "top1.p", "top1.index"].iter().all(|n| m2.get(*n).is_some_and(|v| v["equal"] == json!(true)));
            Ok(json!({
                "event": edir, "head": k, "dir": hdir, "rows": t, "requests": s, "prefix": pre, "extend": ext,
                "injected_keys": injected, "h_input": format!("{}/{}", hsrc.0, hsrc.1),
                "m1": m1, "first_difference": first, "sites_not_reached": absent,
                "sites": Value::Object(sites.into_iter().collect()), "m2": m2_equal, "m2_sites": Value::Object(m2),
            }))
        })();
        l0.dev.release_to(mark).map_err(e)?;
        let v = run?;
        Ok(Some(v))
    }
}

/// The sampling checks of one ordinary-sampler (s) or verify (v) event. A check that cannot run (a dump file
/// missing, a device call refused) records its error, which the judge counts as a harness problem.
fn sampling_checks<D: Device>(dev: &mut D, dump: &Dump, ev: &Value) -> Result<Value, String> {
    let e = |x: mimo26f_engine::Error| x.to_string();
    let dir = ev["dir"].as_str().unwrap_or("").to_string();
    let mut out = serde_json::Map::new();
    out.insert("event".into(), json!(dir));
    let mark = dev.alloc_mark();
    // probs = softmax(logits / t) through the shim, against `want`.
    let softmax = |dev: &mut D, logits: &str, temps: Option<&str>, want: &str| -> Result<Value, String> {
        let (rows, vocab) = dump.rows_cols(&dir, logits)?;
        let x = dump.typed(&dir, logits, "float32")?;
        let t: Vec<u8> = match temps {
            Some(n) => dump.typed(&dir, n, "float32")?,
            None => (0..rows).flat_map(|_| 1.0f32.to_le_bytes()).collect(),
        };
        if t.len() != rows * 4 {
            return Err(format!("{} temperatures for {rows} rows", t.len() / 4));
        }
        let (xp, tp, pp) = (upload_new(dev, &x).map_err(e)?, upload_new(dev, &t).map_err(e)?, dev.alloc(rows * vocab * 4).map_err(e)?);
        dev.temperature_softmax(xp, tp, rows, vocab, pp).map_err(e)?;
        let ours = download(dev, pp, rows * vocab * 4).map_err(e)?;
        let mut c = compare(&ours, &dump.typed(&dir, want, "float32")?, 4, vocab);
        c["rows"] = json!(rows);
        Ok(c)
    };
    let top_k = |dev: &mut D| -> Result<Value, String> {
        let (rows, vocab) = dump.rows_cols(&dir, "topk.probs")?;
        let p = dump.typed(&dir, "topk.probs", "float32")?;
        let k: Vec<u8> = dump.ints(&dir, "topk.top_k")?.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect();
        if k.len() != rows * 4 {
            return Err(format!("{} top_k values for {rows} rows", k.len() / 4));
        }
        let (pp, kp, op) = (upload_new(dev, &p).map_err(e)?, upload_new(dev, &k).map_err(e)?, dev.alloc(rows * vocab * 4).map_err(e)?);
        dev.top_k_renorm(pp, rows, vocab, kp, op).map_err(e)?;
        let ours = download(dev, op, rows * vocab * 4).map_err(e)?;
        Ok(compare_rows(&ours, &dump.typed(&dir, "topk.out", "float32")?, vocab * 4))
    };
    let top_p = |dev: &mut D| -> Result<Value, String> {
        let (rows, vocab) = dump.rows_cols(&dir, "topp.probs")?;
        let p = dump.typed(&dir, "topp.probs", "float32")?;
        let tp = dump.typed(&dir, "topp.top_p", "float32")?;
        if tp.len() != rows * 4 {
            return Err(format!("{} top_p values for {rows} rows", tp.len() / 4));
        }
        let (pp, tpp, op) = (upload_new(dev, &p).map_err(e)?, upload_new(dev, &tp).map_err(e)?, dev.alloc(rows * vocab * 4).map_err(e)?);
        dev.top_p_renorm(pp, rows, vocab, tpp, op).map_err(e)?;
        let ours = download(dev, op, rows * vocab * 4).map_err(e)?;
        let mut c = compare(&ours, &dump.typed(&dir, "topp.out", "float32")?, 4, vocab);
        c["rows"] = json!(rows);
        Ok(c)
    };
    let argmax = |dev: &mut D| -> Result<Value, String> {
        let (rows, vocab) = dump.rows_cols(&dir, "logits")?;
        let x = dump.typed(&dir, "logits", "float32")?;
        let (xp, ip) = (upload_new(dev, &x).map_err(e)?, dev.alloc(rows * 8).map_err(e)?);
        dev.argmax_f32(xp, rows, vocab, ip).map_err(e)?;
        let ours: Vec<i64> = download(dev, ip, rows * 8).map_err(e)?.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes"))).collect();
        let theirs = dump.ints(&dir, "greedy.target_predict")?;
        let differ: Vec<usize> = (0..rows.max(theirs.len())).filter(|&i| ours.get(i) != theirs.get(i)).collect();
        Ok(json!({"equal": differ.is_empty() && ours.len() == theirs.len(), "rows": rows, "differ": differ.len(), "first_row": differ.first()}))
    };
    let mut put = |key: &str, r: Result<Value, String>| {
        out.insert(key.into(), r.unwrap_or_else(|x| json!({"equal": false, "error": x})));
    };
    match ev["kind"].as_str() {
        Some("s") if dump.has(&dir, "softmax.out") => {
            put("s1", softmax(dev, "logits", Some("temperatures"), "softmax.out"));
            if dump.has(&dir, "softmax.in") {
                put("s1b", softmax(dev, "softmax.in", None, "softmax.out"));
            }
        }
        Some("v") => {
            if dump.has(&dir, "softmax.out") {
                put("s2", softmax(dev, "softmax.logits", Some("softmax.temperatures"), "softmax.out"));
            }
            if dump.has(&dir, "topk.out") {
                put("s3", top_k(dev));
            }
            if dump.has(&dir, "topp.out") {
                put("s4", top_p(dev));
            }
            if dump.has(&dir, "greedy.target_predict") {
                put("s5", argmax(dev));
            }
        }
        _ => {}
    }
    dev.release_to(mark).map_err(e)?;
    Ok(Value::Object(out))
}

/// The pages the largest draft extend of the rank needs, the reserved page included.
fn pages_needed(dump: &Dump, rank_prefix: &str) -> usize {
    dump.heads
        .iter()
        .filter(|h| h["dir"].as_str().is_some_and(|d| d.starts_with(rank_prefix)))
        .filter_map(|h| Some(usizes(&h["extend_seq_lens"])?.iter().zip(usizes(&h["extend_prefix_lens"])?.iter()).map(|(x, p)| (x + p).div_ceil(PAGE)).sum::<usize>()))
        .max()
        .unwrap_or(0)
        + 1
}

fn count(items: &[Value], key: &str) -> Value {
    let with: Vec<&Value> = items.iter().filter_map(|v| v.get(key)).collect();
    json!({"n": with.len(), "equal": with.iter().filter(|v| v["equal"] == json!(true)).count()})
}

fn run<D: Device>(a: &Args, dev: D, dump: &Dump, timing: &mut serde_json::Map<String, Value>) -> Result<Value, String> {
    let e = |x: mimo26f_engine::Error| x.to_string();
    let prefix = format!("rank{}/", a.rank);
    let mut xs: Vec<&Value> = dump.events.iter().filter(|v| v["kind"] == json!("x") && v["dir"].as_str().is_some_and(|d| d.starts_with(&prefix))).collect();
    xs.sort_by_key(|v| event_number(v["dir"].as_str().unwrap_or("")));
    let mut checks: Vec<&Value> = dump.events.iter().filter(|v| matches!(v["kind"].as_str(), Some("s" | "v")) && v["dir"].as_str().is_some_and(|d| d.starts_with(&prefix))).collect();
    checks.sort_by_key(|v| (v["kind"].as_str().unwrap_or("").to_string(), event_number(v["dir"].as_str().unwrap_or(""))));
    // The tables: the competitor's RoPE table and arms on the device, a host table and GemmEx on the fake.
    let max_pos = dump
        .heads
        .iter()
        .filter(|h| h["dir"].as_str().is_some_and(|d| d.starts_with(&prefix)))
        .filter_map(|h| Some(usizes(&h["extend_seq_lens"])?.iter().zip(usizes(&h["extend_prefix_lens"])?.iter()).map(|(x, p)| x + p).max().unwrap_or(0)))
        .max()
        .unwrap_or(1);
    let rope = match &a.rope_swa {
        Some(p) => {
            let b = std::fs::read(p).map_err(|x| format!("read {}: {x}", p.display()))?;
            if b.is_empty() || b.len() % 128 != 0 {
                return Err(format!("{}: not a [rows, 64] bf16 table", p.display()));
            }
            b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<u16>>()
        }
        None => host_rope_table(max_pos + 1, 1e4),
    };
    if rope.len() / 64 < max_pos {
        return Err(format!("the RoPE table has {} rows; position {} needs more", rope.len() / 64, max_pos - 1));
    }
    let arms = match &a.arms {
        Some(p) => {
            let text = std::fs::read_to_string(p).map_err(|x| format!("read {}: {x}", p.display()))?;
            Arms::parse(&serde_json::from_str(&text).map_err(|x| format!("parse {}: {x}", p.display()))?).map_err(e)?
        }
        None => Arms::any(BlasPath::GemmEx),
    };
    let mut missing = Vec::new();
    for h in dump.heads.iter().filter(|h| h["dir"].as_str().is_some_and(|d| d.starts_with(&prefix))) {
        let rows = h["rows"].as_u64().unwrap_or(0) as usize;
        let reqs = usizes(&h["extend_seq_lens"]).map_or(0, |x| x.len());
        if arms.get("o_proj", rows).is_err() {
            missing.push(format!("o_proj@{rows}"));
        }
        if arms.get("lm_head", reqs).is_err() {
            missing.push(format!("lm_head@{reqs}"));
        }
    }
    missing.sort();
    missing.dedup();
    if !missing.is_empty() {
        return Err(format!("arms: no cuBLAS path for {missing:?}"));
    }
    let pool_pages = if a.pool_pages > 0 { a.pool_pages } else { pages_needed(dump, &prefix).max(64) };
    // Weights: layer 0 (its ops), the target's LM head, the three heads.
    let t = Instant::now();
    let ck = Checkpoint::open(&a.weights).map_err(e)?;
    let w0 = Layer0Weights::load(&ck).map_err(e)?;
    let cfg0 = Layer0Config { pool_pages: 2, swa_keys: mimo26f_engine::mimo::layer0::SWA_KEYS, oproj: BlasPath::GemmEx, workspace_bytes: a.workspace_bytes, device_id: a.device_id, rope_table: host_rope_table(2, 1e7) };
    let mut l0 = DeviceLayer0::new(dev, &ck, &w0, cfg0).map_err(e)?;
    drop(w0);
    let tables = HeadTables::upload(&mut l0.dev, &ck, &rope).map_err(e)?;
    let mut heads = MtpHeads::new(pool_pages).map_err(e)?;
    let mut pool_bytes = 0;
    for k in 0..MTP_HEADS {
        let h = HostMtpHead::load(&ck, k).map_err(e)?;
        pool_bytes += heads.upload(&mut l0.dev, &h).map_err(e)?;
    }
    l0.dev.sync().map_err(e)?;
    timing.insert("load_s".into(), json!(t.elapsed().as_secs_f64()));
    let t = Instant::now();
    let mut rp = Replay { dump, heads: &heads, tables, arms: &arms, kv: HashMap::new(), harness: Vec::new() };
    let mut forwards = Vec::new();
    for ev in &xs {
        let edir = ev["dir"].as_str().unwrap_or("");
        let mut hs: Vec<&Value> = dump.heads.iter().filter(|h| h["dir"].as_str().is_some_and(|d| d.rsplit_once('/').map(|x| x.0) == Some(edir))).collect();
        hs.sort_by_key(|h| h["k"].as_u64().unwrap_or(u64::MAX));
        if hs.len() != MTP_HEADS {
            rp.harness.push(format!("{edir}: {} heads", hs.len()));
        }
        for hd in hs {
            if let Some(v) = rp.head(&mut l0, ev, hd)? {
                forwards.push(v);
            }
        }
    }
    timing.insert("replay_s".into(), json!(t.elapsed().as_secs_f64()));
    let t = Instant::now();
    let mut sampling = Vec::new();
    for ev in &checks {
        sampling.push(sampling_checks(&mut l0.dev, dump, ev)?);
    }
    timing.insert("sampling_s".into(), json!(t.elapsed().as_secs_f64()));
    let m1 = forwards.iter().filter(|v| v["m1"] == json!(true)).count();
    let m2 = forwards.iter().filter(|v| v["m2"] == json!(true)).count();
    let first_differences: Vec<Value> = forwards.iter().filter(|v| v["m1"] != json!(true)).take(16).map(|v| json!({"dir": v["dir"], "first": v["first_difference"], "not_reached": v["sites_not_reached"]})).collect();
    let summary = json!({
        "x_events": xs.len(), "forwards": forwards.len(), "m1_equal": m1, "m2_equal": m2,
        "s1": count(&sampling, "s1"), "s1b": count(&sampling, "s1b"), "s2": count(&sampling, "s2"),
        "s3": count(&sampling, "s3"), "s4": count(&sampling, "s4"), "s5": count(&sampling, "s5"),
        "s3_rows": sampling.iter().filter_map(|v| v.get("s3")).map(|v| json!([v["equal_rows"], v["rows"]])).collect::<Vec<_>>(),
        "harness": rp.harness.len(), "hook_errors": dump.hook_errors, "first_differences": first_differences,
        "pool_pages": pool_pages, "pool_bytes": pool_bytes, "kv_requests": rp.kv.len(),
    });
    Ok(json!({"summary": summary, "harness": rp.harness, "forwards": forwards, "sampling": sampling}))
}

fn main() -> ExitCode {
    let a = match parse() {
        Ok(a) => a,
        Err(e) => return usage(&e),
    };
    let t0 = Instant::now();
    let mut timing = serde_json::Map::new();
    let r = (|| -> Result<Value, String> {
        if a.out.join(format!("report-rank{}.json", a.rank)).exists() {
            return Err(format!("{} already holds rank {}'s report", a.out.display(), a.rank));
        }
        let dump = Dump::open(&a.dump)?;
        if a.backend == "device" {
            let dir = a.kit.as_ref().expect("parsed");
            let kit = Kit::open(dir).map_err(|e| e.to_string())?;
            kit.verify().map_err(|e| e.to_string())?;
            if !kit.stage.samples() {
                return Err(format!("{}: a {} kit has no sampler shim", dir.display(), kit.stage.name()));
            }
            let dev = CudaDevice::open(&kit, a.device_id).map_err(|e| e.to_string())?;
            run(&a, dev, &dump, &mut timing)
        } else {
            let mut dev = FakeDevice::with_virtual_weights();
            dev.symmetric = true;
            run(&a, dev, &dump, &mut timing)
        }
    })();
    timing.insert("total_s".into(), json!(t0.elapsed().as_secs_f64()));
    let (mut v, code) = match r {
        Ok(v) => (v, 0),
        Err(x) => (json!({"error": x}), 3),
    };
    v["rank"] = json!(a.rank);
    v["backend"] = json!(a.backend);
    v["timing"] = Value::Object(timing);
    v["completed"] = json!(code == 0);
    let line = json!({"rank": a.rank, "backend": a.backend, "completed": code == 0, "summary": v.get("summary"), "error": v.get("error")});
    if let Err(x) = std::fs::create_dir_all(&a.out).and_then(|_| std::fs::write(a.out.join(format!("report-rank{}.json", a.rank)), format!("{v:#}\n"))) {
        eprintln!("ig-mimo26f-mtp: write the report: {x}");
        println!("IG_MIMO26F_MTP {line}");
        return ExitCode::from(3);
    }
    println!("IG_MIMO26F_MTP {line}");
    ExitCode::from(code)
}
