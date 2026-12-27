//! Lease L1, arm D: Hy4f's vision tower on one GPU, dumping the CPU oracle's stages (the L1 arm
//! contract). Runs only inside a GPU
//! lease; refuses at once, before anything else, when the GPUs are hidden (exit 3).
//!
//! ```text
//! hy4f-vit-arm --ckpt DIR --inputs DIR --out DIR --images A,B,C,X [--device 0]
//!             [--kernels DIR] [--rerun-tag NAME] [--posgrids 24x32,128x64,...]
//!             [--teacher-forced] [--runs 20]
//! ```
//!
//! - `--ckpt`: the checkpoint (only `config.json`, the index and the `vit.*` tensors are read).
//! - `--kernels` (or `HY4F_VIT_KERNELS`): the output of the vit native build
//!   (models/hy4f/b200x8/hy4f-serve/tools/build-vit.py: `libhy4f_vit.so`, `libhy4f_vit.so.json`,
//!   `manifest.json`; the cubin in `cubins/` or the flashinfer-cubin install next to it; checked by
//!   `engine::kernel_dir`); default: the directory of this program. The CUDA runtime and cuBLASLt come from the loader's search path.
//! - inputs per image: `<inputs>/<image>/pixel_values_bf16.bin` (raw little-endian BF16
//!   [P, 768]) and `<inputs>/<image>/meta.json` (`h_patches`, `w_patches`, `P`, `rows`, `cols`,
//!   `sha256` of the .bin), checked against each other.
//! - outputs per image: `<out>/D/<image>/<stage>.bf16` (raw little-endian BF16, row-major) and
//!   `<out>/D/<image>/manifest.json` (`{stage: {shape, sha256}}`); the oracle's stage names
//!   (every block's `out`, the intermediates of blocks 00, 01, 20 and 39 including `o_proj` and
//!   `fc2` as separate GEMMs, q/k/v/attn unpadded: column h * 96 + d). Image X: `merger.out`
//!   only, and `<out>/D/X/perf.json` (peak device memory and how it was measured, baseline and
//!   workspace bytes, the median of `--runs` forwards timed with CUDA events).
//! - `--rerun-tag NAME`: this invocation's images go to `<out>/D-NAME/` instead of `<out>/D/`
//!   (the lease calls the program a second time for the determinism check).
//! - `--posgrids`: the host position tables to `<out>/D/posgrid/<h>x<w>.bf16`.
//! - `--teacher-forced` (arm K; images A and B, the default): block 00, block 39 and the merger
//!   alone, fed `<inputs>/<image>/tf/{embed.out,block.38.out,block.39.out}.bf16` as
//!   `tf/meta.json` records them, dumped to `<out>/K/<image>/`; and the blocks' LayerNorm with
//!   `vit.layers.0.input_layernorm` and eps 1e-5 on `<inputs>/K/ln_lowvar.bf16` (as
//!   `ln_lowvar.json` records it) to `<out>/K/ln_lowvar.bf16`. No D forward in this mode.
//! - the run log (kernels loaded, cubin sha256, cuBLASLt algorithms, versions, memory):
//!   `run.json` in the tree this invocation wrote (`<out>/D`, `D-NAME` or `K`), or
//!   `run.<images>.json` when an earlier invocation wrote `run.json` there. Nothing existing is
//!   overwritten: an image directory or table that exists already is refused.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use hy4f_vit::arm::{median, read_input, read_recorded, write_json, FileSink, Input};
use hy4f_vit::config::{self, HIDDEN};
use hy4f_vit::engine::{kernel_dir, Capacity, StageSink, VitEngine, Workspace};
use hy4f_vit::guard::{process_variable, refuse_hidden_gpus};
use hy4f_vit::native::Lib;
use hy4f_vit::safetensors::VitIndex;
use serde_json::{json, Value};

struct Args {
    ckpt: PathBuf,
    inputs: PathBuf,
    out: PathBuf,
    images: Vec<String>,
    device: i32,
    kernels: Option<PathBuf>,
    rerun_tag: Option<String>,
    posgrids: Vec<(usize, usize)>,
    teacher_forced: bool,
    runs: usize,
}

const USAGE: &str = "usage: hy4f-vit-arm --ckpt DIR --inputs DIR --out DIR --images A,B,C,X [--device N] \
[--kernels DIR] [--rerun-tag NAME] [--posgrids HxW,...] [--teacher-forced] [--runs N]";

fn parse_grid(s: &str) -> Result<(usize, usize)> {
    let (h, w) = s.split_once('x').with_context(|| format!("grid {s:?} is not HxW"))?;
    let (h, w): (usize, usize) = (h.parse()?, w.parse()?);
    ensure!(h > 0 && w > 0, "grid {s:?} has a zero side");
    Ok((h, w))
}

fn parse_args() -> Result<Args> {
    let mut it = std::env::args().skip(1);
    let (mut ckpt, mut inputs, mut out, mut images) = (None, None, None, Vec::new());
    let mut a = Args {
        ckpt: PathBuf::new(),
        inputs: PathBuf::new(),
        out: PathBuf::new(),
        images: Vec::new(),
        device: 0,
        kernels: None,
        rerun_tag: None,
        posgrids: Vec::new(),
        teacher_forced: false,
        runs: 20,
    };
    while let Some(flag) = it.next() {
        let mut value = || it.next().with_context(|| format!("{flag} needs a value\n{USAGE}"));
        match flag.as_str() {
            "--ckpt" => ckpt = Some(PathBuf::from(value()?)),
            "--inputs" => inputs = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--images" => images = value()?.split(',').filter(|s| !s.is_empty()).map(str::to_owned).collect(),
            "--device" => a.device = value()?.parse().context("--device")?,
            "--kernels" => a.kernels = Some(PathBuf::from(value()?)),
            "--rerun-tag" => a.rerun_tag = Some(value()?),
            "--posgrids" => a.posgrids = value()?.split(',').filter(|s| !s.is_empty()).map(parse_grid).collect::<Result<_>>()?,
            "--teacher-forced" => a.teacher_forced = true,
            "--runs" => a.runs = value()?.parse().context("--runs")?,
            "-h" | "--help" => bail!("{USAGE}"),
            other => bail!("unknown argument {other:?}\n{USAGE}"),
        }
    }
    a.ckpt = ckpt.with_context(|| format!("--ckpt is required\n{USAGE}"))?;
    a.out = out.with_context(|| format!("--out is required\n{USAGE}"))?;
    a.inputs = inputs.with_context(|| format!("--inputs is required\n{USAGE}"))?;
    a.images = if images.is_empty() && a.teacher_forced { vec!["A".to_owned(), "B".to_owned()] } else { images };
    ensure!(!a.images.is_empty() || a.teacher_forced || !a.posgrids.is_empty(), "nothing to do: give --images, --teacher-forced or --posgrids\n{USAGE}");
    ensure!(a.device >= 0, "--device must not be negative");
    ensure!(a.runs >= 1, "--runs must be at least 1");
    for i in &a.images {
        ensure!(!i.is_empty() && i.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'), "image name {i:?} is not a plain name");
    }
    if let Some(t) = &a.rerun_tag {
        ensure!(!t.is_empty() && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'), "rerun tag {t:?} is not a plain name");
    }
    Ok(a)
}

struct Memory {
    snapshots: Vec<Value>,
    peak_used: usize,
}

impl Memory {
    fn take(&mut self, engine: &VitEngine, at: &str) -> Result<()> {
        let (free, total) = engine.mem_info()?;
        let used = total - free;
        self.peak_used = self.peak_used.max(used);
        self.snapshots.push(json!({"at": at, "free": free, "total": total, "used": used}));
        Ok(())
    }
}

fn forward_all(engine: &mut VitEngine, inputs: &[Input], root: &Path, mem: &mut Memory, tag: &str) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for input in inputs {
        let only = (input.name == "X").then(|| vec!["merger.out".to_owned()]);
        let mut sink = FileSink::new(root.join(&input.name), only)?;
        let t0 = Instant::now();
        engine.encode(&input.patches, input.grid, &mut sink)?;
        let wall = t0.elapsed().as_secs_f64();
        let merger = sink.manifest.get("merger.out").and_then(|v| v["sha256"].as_str()).unwrap_or("").to_owned();
        sink.finish()?;
        mem.take(engine, &format!("{tag} after {}", input.name))?;
        rows.push(json!({"image": input.name, "grid": [input.grid.gh, input.grid.gw], "patches": input.grid.patches(),
                         "tokens": input.grid.tokens(), "input_sha256": input.sha256, "wall_s_with_dumps": wall,
                         "merger_out_sha256": merger}));
        eprintln!("hy4f-vit-arm: {tag} {} {}x{} done ({wall:.2} s with dumps)", input.name, input.grid.gh, input.grid.gw);
    }
    Ok(rows)
}


/// The teacher-forced units of one image (arm K): block 00, block 39 and the merger, each fed
/// the BF16 truth of its input as `<inputs>/<image>/tf/meta.json` names it.
fn teacher_forced(engine: &mut VitEngine, a: &Args, input: &Input) -> Result<Value> {
    let p = input.grid.patches();
    let tf = a.inputs.join(&input.name).join("tf");
    let meta: Value = serde_json::from_slice(&std::fs::read(tf.join("meta.json")).with_context(|| format!("{}: no tf/meta.json", input.name))?)
        .with_context(|| format!("{}: tf/meta.json is not valid JSON", input.name))?;
    let feed = |unit: &str, stage: &str| -> Result<Vec<u16>> {
        let record = meta.get(unit).with_context(|| format!("{}: tf/meta.json has no {unit}", input.name))?;
        let want = format!("{stage}.bf16");
        ensure!(record["file"].as_str() == Some(want.as_str()), "{}: tf/meta.json {unit} is not {want}", input.name);
        read_recorded(&tf, record, p * HIDDEN, HIDDEN)
    };
    let mut sink = FileSink::new(a.out.join("K").join(&input.name), None)?;
    engine.run_block_from(0, &feed("block.00", "embed.out")?, p, &mut sink)?;
    engine.run_block_from(39, &feed("block.39", "block.38.out")?, p, &mut sink)?;
    engine.run_merger_from(&feed("merger", "block.39.out")?, input.grid, &mut sink)?;
    let stages = sink.manifest.len();
    sink.finish()?;
    eprintln!("hy4f-vit-arm: K {} done ({stages} stages)", input.name);
    Ok(json!({"image": input.name, "grid": [input.grid.gh, input.grid.gw], "stages": stages,
              "feeds": {"block.00": "tf/embed.out.bf16", "block.39": "tf/block.38.out.bf16", "merger": "tf/block.39.out.bf16"}}))
}

/// The LayerNorm unit case: `<inputs>/K/ln_lowvar.bf16` (as `ln_lowvar.json` records it) through
/// the blocks' LayerNorm with block 0's input_layernorm weight and bias and the config's eps.
fn layernorm_unit(engine: &mut VitEngine, a: &Args) -> Result<Value> {
    let dir = a.inputs.join("K");
    let record: Value = serde_json::from_slice(&std::fs::read(dir.join("ln_lowvar.json")).context("no K/ln_lowvar.json")?)
        .context("K/ln_lowvar.json is not valid JSON")?;
    let input = read_recorded(&dir, &record, 0, HIDDEN)?;
    let rows = input.len() / HIDDEN;
    let y = engine.layernorm_unit(&input, 0)?;
    let mut sink = FileSink::new(a.out.join("K"), None)?;
    sink.put("ln_lowvar", rows, HIDDEN, y)?;
    sink.finish()?;
    Ok(json!({"rows": rows, "weights": "vit.layers.0.input_layernorm (weight, bias as F32)", "eps": config::EPS,
              "kernel": "flashinfer::norm::LayerNorm<__nv_bfloat16, float>"}))
}

/// `<dir>/run.json`, or `run.<images>.json` when an earlier invocation wrote one there.
fn run_log_path(dir: &Path, images: &[String]) -> PathBuf {
    let first = dir.join("run.json");
    if !first.exists() {
        return first;
    }
    let tag = if images.is_empty() { "posgrid".to_owned() } else { images.join("-") };
    (0..)
        .map(|n| dir.join(if n == 0 { format!("run.{tag}.json") } else { format!("run.{tag}.{n}.json") }))
        .find(|p| !p.exists())
        .unwrap_or(first)
}

fn run(a: Args) -> Result<()> {
    let t_start = Instant::now();
    // The tree this invocation writes: <out>/D (or D-<tag>) per image, or <out>/K with
    // --teacher-forced; position tables always to <out>/D/posgrid. Nothing is overwritten.
    let root = if a.teacher_forced {
        a.out.join("K")
    } else {
        a.out.join(a.rerun_tag.as_ref().map_or("D".to_owned(), |t| format!("D-{t}")))
    };
    for name in &a.images {
        ensure!(!root.join(name).exists(), "{} exists already", root.join(name).display());
        if a.teacher_forced {
            ensure!(name == "A" || name == "B", "--teacher-forced takes images A and B, not {name}");
        }
    }
    if a.teacher_forced {
        ensure!(!root.join("ln_lowvar.bf16").exists(), "{} exists already", root.join("ln_lowvar.bf16").display());
    }
    let posgrid_dir = a.out.join("D").join("posgrid");
    if !a.posgrids.is_empty() {
        ensure!(!posgrid_dir.exists(), "{} exists already", posgrid_dir.display());
    }
    // Everything on the host first: inputs, checkpoint index and config, kernel files.
    let inputs: Vec<Input> = a.images.iter().map(|n| read_input(&a.inputs, n)).collect::<Result<_>>()?;
    config::check_checkpoint(&a.ckpt)?;
    let index = VitIndex::open(&a.ckpt)?;
    let kernels = match (&a.kernels, std::env::var_os("HY4F_VIT_KERNELS")) {
        (Some(k), _) => k.clone(),
        (None, Some(k)) => PathBuf::from(k),
        (None, None) => std::env::current_exe()?.parent().context("program has no directory")?.to_path_buf(),
    };
    let kd = kernel_dir(&kernels)?;
    let max_p = inputs.iter().map(|i| i.grid.patches()).max().unwrap_or(4).max(256);
    let cap = Capacity::for_patches(max_p);
    std::fs::create_dir_all(&root)?;

    // From here on CUDA: the library is opened only now.
    let lib = Arc::new(Lib::open(&kd.lib)?);
    let t_load = Instant::now();
    let mut engine = VitEngine::load(lib, a.device, &index, &kd.cubin, cap)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let mut mem = Memory { snapshots: Vec::new(), peak_used: engine.baseline_used };
    mem.snapshots.push(json!({"at": "after context creation, before any allocation", "used": engine.baseline_used}));
    mem.take(&engine, "after load (weights and workspace)")?;
    eprintln!("hy4f-vit-arm: loaded in {load_s:.1} s on device {} ({})", a.device, hy4f_vit::native::c_array_text(&engine.info.name));

    let mut images = Vec::new();
    let mut k_units = Vec::new();
    let mut ln = Value::Null;
    if a.teacher_forced {
        for input in &inputs {
            k_units.push(teacher_forced(&mut engine, &a, input)?);
        }
        ln = layernorm_unit(&mut engine, &a)?;
        mem.take(&engine, "after the teacher-forced units")?;
    } else {
        images = forward_all(&mut engine, &inputs, &root, &mut mem, &root.file_name().unwrap_or_default().to_string_lossy())?;
    }

    if let Some(x) = inputs.iter().find(|i| i.name == "X").filter(|_| !a.teacher_forced) {
        let t_up = Instant::now();
        engine.upload(&x.patches, x.grid)?;
        let upload_s = t_up.elapsed().as_secs_f64();
        engine.run(&mut hy4f_vit::engine::NoSink)?;
        let times = engine.time_forwards(&x.patches, x.grid, a.runs)?;
        mem.take(&engine, "after timing X")?;
        let weights = engine.allocations.iter().find(|(w, _)| w == "weights").map(|(_, b)| *b).unwrap_or(0);
        let perf = json!({
            "image": "X", "grid": [x.grid.gh, x.grid.gw], "patches": x.grid.patches(), "tokens": x.grid.tokens(),
            "forwards": a.runs, "warmup_forwards": 2, "median_ms": median(&times), "times_ms": times,
            "timing": "CUDA events recorded on the forward's stream around the device forward (40 blocks and the merger); \
                       the upload of the patches and of the host-computed position embedding precedes each start event \
                       and is not included; two untimed forwards first (the dumped one and one more)",
            "host_upload_and_position_s_first": upload_s,
            "peak_device_bytes": mem.peak_used,
            "peak_device_how": "the largest cudaMemGetInfo total - free on this device among: after context creation, after \
                                load, after every image, after the timed forwards; every buffer (weights, workspace, the \
                                cuBLASLt workspace) is allocated in load and a forward allocates nothing, so this is the \
                                peak; it includes the CUDA context, the loaded modules and anything else on the device",
            "baseline_bytes": engine.baseline_used,
            "own_allocation_bytes": engine.allocations.iter().map(|(_, b)| b).sum::<usize>(),
            "weights_bytes": weights,
            "workspace_bytes": Workspace::bytes(cap),
            "workspace_buffers": Workspace::sizes(cap).iter().map(|(w, b)| json!({"buffer": w, "bytes": b})).collect::<Vec<_>>(),
            "capacity": {"patches": cap.patches, "merged_rows": cap.merged_rows, "tokens": cap.tokens},
            "memory_snapshots": mem.snapshots,
        });
        write_json(&root.join("X").join("perf.json"), &perf)?;
        eprintln!("hy4f-vit-arm: X median {:.3} ms over {} forwards, peak {} bytes", median(&times), a.runs, mem.peak_used);
    }

    if !a.posgrids.is_empty() {
        let mut sink = FileSink::new(posgrid_dir, None)?;
        for &(gh, gw) in &a.posgrids {
            let g = engine.pos_table().grid_bf16(gh, gw);
            sink.put(&format!("{gh}x{gw}"), gh * gw, HIDDEN, g.to_vec())?;
        }
        sink.finish()?;
    }

    let run = json!({
        "tool": "hy4f-vit-arm (lease L1, arm D)",
        "args": std::env::args().collect::<Vec<_>>(),
        "kernels_dir_manifest": kd.manifest,
        "library": {"file": "libhy4f_vit.so", "sha256": kd.record["sha256"], "bytes": kd.record["bytes"],
                    "device_digest": kd.record["device_digest"], "nvcc": kd.record["nvcc"], "cxx": kd.record["cxx"]},
        "cubin": kd.cubin_path.file_name().map(|n| n.to_string_lossy().into_owned()),
        "engine": engine.describe(),
        "checkpoint": {"vit_tensors": index.entries.len(), "vit_bytes": index.total_bytes()},
        "capacity": {"patches": cap.patches, "merged_rows": cap.merged_rows, "tokens": cap.tokens},
        "workspace_bytes": Workspace::bytes(cap),
        "baseline_bytes": engine.baseline_used,
        "load_s": load_s,
        "images": images,
        "teacher_forced": k_units,
        "ln_lowvar": ln,
        "posgrids": a.posgrids.iter().map(|(h, w)| format!("{h}x{w}")).collect::<Vec<_>>(),
        "memory_snapshots": mem.snapshots,
        "peak_device_bytes": mem.peak_used,
        "wall_s": t_start.elapsed().as_secs_f64(),
    });
    let log_dir = if a.images.is_empty() && !a.teacher_forced { a.out.join("D") } else { root };
    std::fs::create_dir_all(&log_dir)?;
    write_json(&run_log_path(&log_dir, &a.images), &run)?;
    eprintln!("hy4f-vit-arm: done in {:.1} s", t_start.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> ExitCode {
    // First, before parsing anything or touching a file: a process with the GPUs hidden is a
    // CPU-side run and must not reach CUDA.
    if let Err(message) = refuse_hidden_gpus(process_variable) {
        eprintln!("{message}");
        return ExitCode::from(3);
    }
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("hy4f-vit-arm: {e:#}");
            return ExitCode::from(2);
        }
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("hy4f-vit-arm: {e:#}");
            ExitCode::FAILURE
        }
    }
}
