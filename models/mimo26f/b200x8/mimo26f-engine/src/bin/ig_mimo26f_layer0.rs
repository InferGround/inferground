//! Layer 0 of MiMo-V2.6-Flash on the oracle's prefill inputs, with the per-layer dumps
//! (the dump tree is described in `mimo::dump`).
//!
//! ```text
//! ig-mimo26f-layer0 --inputs INPUTS.json --weights DIR --out TREE [--backend host|fake-device|device]
//!                   [--rids R,..] [--kit DIR] [--rope-table FILE] [--oproj gemmex|lt]
//!                   [--workspace-bytes N] [--pool-pages N] [--device N]
//! ig-mimo26f-layer0 --self-test v-scale --out FILE [--backend fake-device|device] [--device N]
//! ig-mimo26f-layer0 --self-test load --kit DIR [--out FILE]
//! ```
//!
//! `INPUTS.json` is what `scripts/mimo26f/p3-oracle-inputs.py` extracts from the oracle. Each rid runs
//! alone, as the oracle did: its prompt ids at positions `0..n-1` in one prefill chunk (step `p0`), on its
//! serving rank, no cached prefix. The tree gets per rid the `input_ids.all`, `positions.all`,
//! `attn_in.0.x`, `ffn_in.0.{x,residual}`, `mlp0.{in,out}` and `attn_in.1.{x,residual}` tensors, one
//! meta line, and at the end `dumps-sha256.tsv`.
//!
//! Backends:
//! - `host`: the structural rehearsal. Exact embedding gather and residual add, stand-ins for the rest,
//!   so a comparison passes the inputs and the embedding and fails from `ffn_in.0.x` on.
//! - `fake-device`: the device path over the in-memory fake device, which checks every competitor call
//!   frame (arity, kinds, shapes, strides, bounds, overlap) and stands in for the arithmetic. The RoPE
//!   table is the host stand-in unless `--rope-table` names one.
//! - `device`: the competitor kernels on one GPU, from the verified kit (`--kit`, the `kit.json`
//!   directory), with the competitor's own RoPE table (`--rope-table`, raw little-endian bf16
//!   `[rows, 64]`). o_proj goes through cuBLAS as torch issues it: `--oproj` (or
//!   `IG_MIMO26F_OPROJ_BLAS`) picks `cublasGemmEx` (`gemmex`, the default) or `cublasLtMatmul` (`lt`).
//!
//! `--self-test v-scale` runs the line's own `v * 0.707` kernel over all 65536 bf16 bit patterns and writes
//! the 65536 results (raw little-endian bf16, in pattern order) to `--out`.
//!
//! `--self-test load` needs no GPU: it verifies the kit and opens every library the device backend opens, in
//! the same order and with the same flags, resolving every symbol it uses (the competitor entries, the
//! DeepGEMM init symbol, TVM-FFI and the cuBLAS functions), without a CUDA call. It reports the libraries
//! and the symbol count (also to `--out` when given). An unresolved library or symbol is `REFUSED`.
//!
//! The process prints one `MIMO26F_LAYER0 {json}` line at the end (verdict `WROTE` or `REFUSED`/`FAILED`).
//! Exit status 0 wrote the tree, 2 usage, 3 refused or failed.

use std::path::PathBuf;
use std::process::ExitCode;

use mimo26f_engine::mimo::checkpoint::Checkpoint;
use mimo26f_engine::mimo::device::backend::{host_rope_table, DeviceLayer0, Layer0Config, DEFAULT_BLAS_WORKSPACE, REFERENCE_POOL_PAGES};
use mimo26f_engine::mimo::device::cuda::{load_check, v_scale_all_patterns, CudaDevice};
use mimo26f_engine::mimo::device::fake::{v_scale_host, FakeDevice};
use mimo26f_engine::mimo::device::kit::Kit;
use mimo26f_engine::mimo::device::{BlasPath, Device};
use mimo26f_engine::mimo::dump::{bf16_bytes, i64_bytes, DumpDtype, DumpSource, DumpWriter, ForwardMeta};
use mimo26f_engine::mimo::layer0::{forward_layer0, AttnShape, HostStandIn, Layer0Ops, Layer0Weights, DEVICE_PLAN};
use serde_json::{json, Value};

const OPROJ_ENV: &str = "IG_MIMO26F_OPROJ_BLAS";

struct Args {
    inputs: Option<PathBuf>,
    weights: Option<PathBuf>,
    out: PathBuf,
    backend: String,
    rids: Vec<String>,
    kit: Option<PathBuf>,
    rope_table: Option<PathBuf>,
    oproj: BlasPath,
    workspace_bytes: usize,
    pool_pages: usize,
    device: i32,
    self_test: Option<String>,
}

fn usage(msg: &str) -> ExitCode {
    eprintln!("ig-mimo26f-layer0: {msg}");
    eprintln!(
        "usage: ig-mimo26f-layer0 --inputs INPUTS.json --weights DIR --out TREE [--backend host|fake-device|device] [--rids R,..] \
         [--kit DIR] [--rope-table FILE] [--oproj gemmex|lt] [--workspace-bytes N] [--pool-pages N] [--device N]\n       \
         ig-mimo26f-layer0 --self-test v-scale --out FILE [--backend fake-device|device] [--device N]\n       \
         ig-mimo26f-layer0 --self-test load --kit DIR [--out FILE]"
    );
    ExitCode::from(2)
}

fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        inputs: None,
        weights: None,
        out: PathBuf::new(),
        backend: "host".into(),
        rids: Vec::new(),
        kit: None,
        rope_table: None,
        oproj: BlasPath::GemmEx,
        workspace_bytes: DEFAULT_BLAS_WORKSPACE,
        pool_pages: REFERENCE_POOL_PAGES,
        device: 0,
        self_test: None,
    };
    let mut out = None;
    let mut oproj = std::env::var(OPROJ_ENV).ok().filter(|s| !s.is_empty());
    let num = |flag: &str, v: String| v.parse::<usize>().map_err(|_| format!("{flag} {v}: not a number"));
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--inputs" => a.inputs = Some(PathBuf::from(val()?)),
            "--weights" => a.weights = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--backend" => a.backend = val()?,
            "--rids" => a.rids = val()?.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect(),
            "--kit" => a.kit = Some(PathBuf::from(val()?)),
            "--rope-table" => a.rope_table = Some(PathBuf::from(val()?)),
            "--oproj" => oproj = Some(val()?),
            "--workspace-bytes" => a.workspace_bytes = num(&flag, val()?)?,
            "--pool-pages" => a.pool_pages = num(&flag, val()?)?,
            "--device" => a.device = num(&flag, val()?)? as i32,
            "--self-test" => a.self_test = Some(val()?),
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    if let Some(o) = oproj {
        a.oproj = BlasPath::parse(&o).ok_or(format!("o_proj path {o}: gemmex or lt"))?;
    }
    let load_test = a.self_test.as_deref() == Some("load");
    a.out = match out {
        Some(o) => o,
        None if load_test => PathBuf::new(),
        None => return Err("--out is required".into()),
    };
    if !["host", "fake-device", "device"].contains(&a.backend.as_str()) {
        return Err(format!("--backend {}: host, fake-device or device", a.backend));
    }
    match a.self_test.as_deref() {
        None => {
            if a.inputs.is_none() || a.weights.is_none() {
                return Err("--inputs and --weights are required".into());
            }
            if a.backend == "device" && (a.kit.is_none() || a.rope_table.is_none()) {
                return Err("--backend device needs --kit and --rope-table".into());
            }
        }
        Some("v-scale") if a.backend != "host" => {}
        Some("load") if a.kit.is_some() => {}
        Some("load") => return Err("--self-test load needs --kit".into()),
        Some(t) => return Err(format!("--self-test {t}: v-scale (on fake-device or device) or load")),
    }
    Ok(a)
}

fn report(v: Value) {
    println!("MIMO26F_LAYER0 {v}");
}

struct Request {
    rid: String,
    rank: u32,
    world: usize,
    ids: Vec<i64>,
    positions: Vec<i64>,
}

fn requests(inputs: &Value, only: &[String]) -> Result<Vec<Request>, String> {
    if inputs.get("verdict").and_then(Value::as_str) != Some("CONSISTENT") {
        return Err("inputs: verdict is not CONSISTENT".into());
    }
    let rids = inputs.get("rids").and_then(Value::as_object).ok_or("inputs: no rids table")?;
    let mut out = Vec::new();
    for (rid, e) in rids {
        if !only.is_empty() && !only.iter().any(|o| o == rid || format!("j7-{o}") == *rid) {
            continue;
        }
        let ints = |k: &str| -> Result<Vec<i64>, String> {
            e.get(k)
                .and_then(Value::as_array)
                .ok_or(format!("inputs: {rid} has no {k}"))?
                .iter()
                .map(|v| v.as_i64().ok_or(format!("inputs: {rid} {k} holds a non-integer")))
                .collect()
        };
        let (ids, positions) = (ints("prompt_ids")?, ints("positions")?);
        if ids.len() != positions.len() || positions.iter().enumerate().any(|(i, &p)| p != i as i64) {
            return Err(format!("inputs: {rid} positions are not 0..n-1"));
        }
        let rank = e.get("serving_rank").and_then(Value::as_u64).ok_or(format!("inputs: {rid} has no serving_rank"))? as u32;
        let world = e.get("world").and_then(Value::as_u64).unwrap_or(8) as usize;
        if rank as usize >= world {
            return Err(format!("inputs: {rid} serving rank {rank} outside world {world}"));
        }
        out.push(Request { rid: rid.clone(), rank, world, ids, positions });
    }
    if out.is_empty() {
        return Err("inputs: no rid selected".into());
    }
    Ok(out)
}

fn read_rope_table(path: &PathBuf) -> Result<Vec<u16>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.is_empty() || bytes.len() % 128 != 0 {
        return Err(format!("{}: not a [rows, 64] bf16 table ({} bytes)", path.display(), bytes.len()));
    }
    Ok(bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect())
}

/// Per-rid notes of the device backends: the FA4 plan, the launches and the cuBLAS reports.
type Notes = Vec<Value>;

fn run_requests<B: Layer0Ops>(
    backend: &mut B,
    reqs: &[Request],
    dw: &mut DumpWriter,
    mut after: impl FnMut(&mut B, &Request) -> Value,
) -> Result<(usize, Notes), String> {
    let (step, source) = ("p0", DumpSource::Eager);
    let mut written = 0usize;
    let mut notes = Vec::new();
    for r in reqs {
        let n = r.ids.len();
        let mut global = vec![0u64; r.world];
        global[r.rank as usize] = n as u64;
        dw.meta(&ForwardMeta {
            rid: r.rid.clone(),
            step: step.into(),
            rank: r.rank,
            source,
            batch_rids: vec![r.rid.clone()],
            n_rows: Some(n),
            graph_bs: None,
            global_num_tokens: global,
            forward_mode: "EXTEND",
        })
        .map_err(|e| e.to_string())?;
        dw.tensor(&r.rid, step, "input_ids", "all", DumpDtype::I64, &[n], &i64_bytes(&r.ids), source, r.rank)
            .map_err(|e| e.to_string())?;
        dw.tensor(&r.rid, step, "positions", "all", DumpDtype::I64, &[n], &i64_bytes(&r.positions), source, r.rank)
            .map_err(|e| e.to_string())?;
        written += 2;
        let mut sink = |(site, slot, v, rows, cols): (&'static str, &'static str, Vec<u16>, usize, usize)| {
            written += 1;
            dw.tensor(&r.rid, step, site, slot, DumpDtype::Bf16, &[rows, cols], &bf16_bytes(&v), source, r.rank)
        };
        forward_layer0(backend, &r.ids, &r.positions, &mut sink).map_err(|e| e.to_string())?;
        notes.push(after(backend, r));
        eprintln!("ig-mimo26f-layer0: {} {} rows done", r.rid, n);
    }
    Ok((written, notes))
}

fn device_notes<D: Device>(b: &mut DeviceLayer0<'_, D>, r: &Request) -> Value {
    let plan = b.attention_plan(r.ids.len());
    let launches: Vec<Value> = b.launches.drain(..).map(|l| json!([l.op, l.detail])).collect();
    let blas: Vec<Value> = b
        .blas
        .drain(..)
        .map(|x| json!({"algo_id": x.algo_id, "tile_id": x.tile_id, "splitk": x.splitk, "stages_id": x.stages_id,
                        "workspace_needed": x.workspace_needed}))
        .collect();
    json!({"rid": r.rid, "rows": r.ids.len(),
           "fa4": {"fwd": plan.fwd.file(), "splits": plan.splits, "combine": plan.combine.map(|c| c.file()),
                   "q_stage": plan.q_stage, "tile_n": plan.tile_n},
           "launches": launches, "blas": blas})
}

fn self_test(a: &Args) -> Result<Value, String> {
    if a.self_test.as_deref() == Some("load") {
        return load_test(a);
    }
    if a.out.exists() {
        return Err(format!("{} exists; the output must be new", a.out.display()));
    }
    let out: Vec<u16> = if a.backend == "device" {
        v_scale_all_patterns(a.device).map_err(|e| e.to_string())?
    } else {
        (0..=u16::MAX).map(v_scale_host).collect()
    };
    std::fs::write(&a.out, bf16_bytes(&out)).map_err(|e| format!("write {}: {e}", a.out.display()))?;
    Ok(json!({"verdict": "WROTE", "self_test": "v-scale", "backend": a.backend, "out": a.out, "patterns": out.len()}))
}

fn load_test(a: &Args) -> Result<Value, String> {
    let has_out = !a.out.as_os_str().is_empty();
    if has_out && a.out.exists() {
        return Err(format!("{} exists; the output must be new", a.out.display()));
    }
    let dir = a.kit.as_ref().expect("parsed");
    let kit = Kit::open(dir).map_err(|e| e.to_string())?;
    let (opened, symbols) = load_check(&kit).map_err(|e| e.to_string())?;
    let v = json!({"verdict": "LOADED", "self_test": "load", "kit": dir, "libraries": opened.len(), "opened": opened,
                   "symbols": symbols});
    if has_out {
        std::fs::write(&a.out, format!("{v}\n")).map_err(|e| format!("write {}: {e}", a.out.display()))?;
    }
    Ok(v)
}

fn run(a: &Args) -> Result<Value, String> {
    if a.self_test.is_some() {
        return self_test(a);
    }
    let (inputs_path, weights) = (a.inputs.as_ref().expect("parsed"), a.weights.as_ref().expect("parsed"));
    let text = std::fs::read_to_string(inputs_path).map_err(|e| format!("read {}: {e}", inputs_path.display()))?;
    let inputs: Value = serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", inputs_path.display()))?;
    let reqs = requests(&inputs, &a.rids)?;
    if a.out.exists() {
        return Err(format!("{} exists; the tree must be new", a.out.display()));
    }
    // The device kit is verified before any weight is read.
    let kit = match (&a.backend[..], &a.kit) {
        ("device", Some(dir)) => {
            let kit = Kit::open(dir).map_err(|e| e.to_string())?;
            kit.verify().map_err(|e| e.to_string())?;
            Some(kit)
        }
        _ => None,
    };
    let max_pos = reqs.iter().flat_map(|r| r.positions.iter().copied()).max().unwrap_or(0) as usize;
    let rope_table = match &a.rope_table {
        Some(p) => read_rope_table(p)?,
        None => host_rope_table(max_pos + 1, AttnShape::of_layer(0).rope_theta as f64),
    };
    if rope_table.len() / 64 <= max_pos {
        return Err(format!("the RoPE table has {} rows; position {max_pos} needs more", rope_table.len() / 64));
    }
    let rope_rows = rope_table.len() / 64;
    let ck = Checkpoint::open(weights).map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    let w = Layer0Weights::load(&ck).map_err(|e| e.to_string())?;
    let load_s = t0.elapsed().as_secs_f64();
    let mut dw = DumpWriter::create(&a.out).map_err(|e| e.to_string())?;
    let cfg = Layer0Config {
        pool_pages: a.pool_pages,
        swa_keys: mimo26f_engine::mimo::layer0::SWA_KEYS,
        oproj: a.oproj,
        workspace_bytes: a.workspace_bytes,
        device_id: a.device,
        rope_table,
    };
    let (written, notes) = match &a.backend[..] {
        "host" => run_requests(&mut HostStandIn::new(&ck, &w), &reqs, &mut dw, |_, r| json!({"rid": r.rid}))?,
        "fake-device" => {
            let mut b = DeviceLayer0::new(FakeDevice::new(), &ck, &w, cfg).map_err(|e| e.to_string())?;
            run_requests(&mut b, &reqs, &mut dw, device_notes)?
        }
        _ => {
            let dev = CudaDevice::open(kit.as_ref().expect("verified"), a.device).map_err(|e| e.to_string())?;
            let mut b = DeviceLayer0::new(dev, &ck, &w, cfg).map_err(|e| e.to_string())?;
            run_requests(&mut b, &reqs, &mut dw, device_notes)?
        }
    };
    let manifest = dw.finish().map_err(|e| e.to_string())?;
    let plan: serde_json::Map<String, Value> = DEVICE_PLAN.iter().map(|(op, art)| (op.to_string(), json!(art))).collect();
    Ok(json!({"verdict": "WROTE", "backend": a.backend, "oproj": a.oproj.name(), "workspace_bytes": a.workspace_bytes,
              "pool_pages": a.pool_pages, "rope_table": a.rope_table, "rope_rows": rope_rows, "tree": a.out, "manifest": manifest, "rids": reqs.len(), "tensors": written,
              "plan": plan, "requests": notes, "load_seconds": load_s, "seconds": t0.elapsed().as_secs_f64()}))
}

fn main() -> ExitCode {
    let a = match parse() {
        Ok(a) => a,
        Err(e) => return usage(&e),
    };
    match run(&a) {
        Ok(v) => {
            report(v);
            ExitCode::SUCCESS
        }
        Err(e) => {
            let detail: Value = serde_json::from_str(&e).unwrap_or(json!(e));
            let refused = a.backend == "device" || a.self_test.as_deref() == Some("load");
            report(json!({"verdict": if refused { "REFUSED" } else { "FAILED" }, "backend": a.backend, "error": detail}));
            ExitCode::from(3)
        }
    }
}
