//! One rank of the S2 prefill run (and, with `--stage s3`, the S3 decode run) of MiMo-V2.6-Flash: all 48
//! layers, the final norm and the logits of every oracle request, in the competitor's serving layout (DP 8
//! attention, dense layer 0 at TP 1, EP 8 MoE), with the P3 dumps.
//!
//! ```text
//! ig-mimo26f-s2 --rank R --rdv DIR --inputs INPUTS.json --weights DIR --out TREE [--backend fake-device|device]
//!               [--kit DIR] [--rope-ga FILE] [--rope-swa FILE] [--arms FILE] [--rids R,..] [--last-layer N]
//!               [--pool-pages N] [--swa-pool-pages N] [--workspace-bytes N] [--load-threads N]
//!               [--rdv-deadline-s S] [--load-deadline-s S] [--report FILE]
//!               [--stage s2|s3|s4|s5] [--arms-graph FILE] [--eager-out TREE] [--decode-steps N] [--call-log FILE | --call-log-dir DIR] [--stream-plan engine|control-per-thread|control-allocator] [--smoke]
//!               [--workloads FILE] [--workload NAME,..]
//!               [--verify [--timing-bs B,..] [--timing-position C] [--timing-warm N] [--timing-reps N]]
//! ig-mimo26f-s2 --self-test load --kit DIR [--rank R] [--out FILE]
//! ig-mimo26f-s2 --self-test s5-plan --inputs INPUTS.json --workloads FILE [--workload NAME,..] [--out FILE]
//! ig-mimo26f-s2 --self-test rendezvous --rank R --rdv DIR [--rdv-deadline-s S] [--out FILE]
//! ig-mimo26f-s2 --self-test moe-call --rows M,.. [--report FILE]
//! ig-mimo26f-s2 --self-test stream-sources
//! ig-mimo26f-s2 --self-test accept --inputs CASES.json --out RESULT.json [--backend device --kit DIR] [--rank R]
//! ig-mimo26f-s2 --self-test renorm-time --inputs CASES.json --out RESULT.json [--backend device --kit DIR] [--rank R]
//! ```
//!
//! The launcher starts 8 of these, ranks 0..7, all on the same arguments; rank r drives GPU r. They meet in
//! the rendezvous directory (host files: the NCCL unique id, the custom all-reduce workspace handles,
//! barriers; a rank that fails writes its reason there and the others stop). Every rank runs every forward in
//! the order of `INPUTS.json`: the serving rank of a request (`serving_rank`) runs its attention and dense
//! layer 0 and writes its dumps; all ranks run every MoE layer. Rank 0 writes `dumps-sha256.tsv` after the
//! last forward of every rank.
//!
//! Backends: `device` (the S2 kit, one GPU per rank, the competitor's RoPE tables `--rope-ga` (theta 1e7) and
//! `--rope-swa` (theta 1e4), raw little-endian bf16 `[rows, 64]`, and the cuBLAS path of every (op, M) from
//! `--arms`); `fake-device` (the in-memory fake with virtual weights and file collectives, for rehearsals;
//! host RoPE tables and `cublasGemmEx` everywhere unless given).
//!
//! `--last-layer N` stops after MoE layer N (rehearsals only; the gate runs 47).
//!
//! `--stage s3` (an S3 kit on the device backend): after each request's prefill (`p0`, as S2) every rank runs
//! the request's decode steps `d1..` of `INPUTS.json` (`steps.dN.fed_token` at `steps.dN.position` on the
//! serving rank; the other ranks feed the padded row). Per step, on every rank: the eager arm (the decode
//! body launched directly, cuBLAS paths of `--arms`; dumps to `--eager-out`), the decode graph (captured once,
//! at the first step, cuBLAS paths of `--arms-graph`) replayed with the idle ranks on token 0 (dumps to
//! `--out`, the gated tree), and the control replay with the idle ranks on token 151643: every rank compares
//! the serving rank's row of the MoE traces (and the serving rank its own dump sites) between the two
//! replays and reports the first record that differs with the op behind it. `--decode-steps N` runs only
//! the first N steps (rehearsals).
//!
//! `--call-log FILE` (fake device only): every distinct launch the run made, described without addresses
//! (TVM-FFI frames with dtypes, shapes and strides, the cuBLAS arguments, the TGV views, the router launch,
//! the NCCL calls; launches of a graph replay marked `"graph": true`), for `p3-s3-checks.py call-args` and
//! `blas-args`. `--call-log-dir DIR` writes it to `DIR/rank-<R>.json` (one argument list for all 8 ranks).
//! Streams (see `mimo::device::streams`): every launch goes to one non-blocking stream of the device, which
//! is also TVM-FFI's environment stream and torch's current stream (the device backend checks all three on
//! the device and reports them under "streams"). The fake device resolves each launch's stream the way the
//! real library finds it and refuses CUDA's capture violations, for every launch and for the allocations
//! the libraries make through TVM-FFI's environment allocator (which allocates on TVM-FFI's environment
//! stream); `--stream-plan control-per-thread` (fake device only) gives it the stream setup of the first
//! S3 job's binary and `--stream-plan control-allocator` that of the second (the allocator on the
//! per-thread default stream), which a rehearsal must see refused.
//!
//! `--smoke` (`--stage s3`, report only): the device run without the reference side's inputs, to check the
//! CUDA runtime's own behaviour before a gate (the device opened as the gate opens it, the environment
//! allocator, an eager prefill with the custom all-reduce and NCCL, one decode step captured and replayed).
//! The RoPE tables are then the host's and every cuBLAS path is `cublasGemmEx` unless given; the report
//! carries `"smoke": true`. The launcher passes one request, `--last-layer 1` and `--decode-steps 1`.
//! `--self-test stream-sources` prints how each kit role takes its stream, for `p3-s3-checks.py
//! stream-sources` (held against the libraries' own imports).
//! `--load-deadline-s` bounds the weight load (a slower load is a harness failure, not a verdict).
//!
//! `--stage s4` (an S4 kit on the device backend): `--inputs` is the S4 inputs (`p3-s4-inputs.py`: the
//! oracle's prompts in file order with their serving ranks and the stop ids). Every prompt runs end to end
//! as the competitor served it at concurrency 1 (see `mimo::device::s4`): the prefill in 2048-row chunks,
//! SGLang's greedy sampler on the serving rank, the decode steps replayed from the S3 graph (captured at
//! the first decode step of the run, cuBLAS paths of `--arms-graph`) until a stop id or 256 tokens; the
//! dump sites are not downloaded. The serving rank writes `--out/outputs/<index>-<id>.json` (ids, the f32
//! bits of the chosen and the top-20 logprobs); rank 0 writes `--out/outputs-sha256.tsv` at the end.
//! `--decode-steps N` caps the decode steps of every prompt (rehearsals and the smoke); `--rids` selects
//! prompts by id. `--smoke` runs it on the host RoPE tables and `cublasGemmEx` unless given (the launcher
//! passes `--last-layer 1`, two prompts and a cap of 8 steps).
//!
//! `--stage s5` (an S5 kit on the device backend): `--inputs` is the S4 inputs, `--workloads` the S5 workloads
//! (`p3-s5-inputs.py`: per workload the prompts in arrival order with their output caps, concurrent or
//! serial, and the cuBLAS (op, M) pairs its plan needs). Every selected workload (`--workload`, default all)
//! runs as the competitor's DP ranks served it (see `mimo::device::s5`): SGLang's scheduler per rank, the
//! ranks in lockstep through a step block in the rendezvous directory, batched prefill (cuBLAS paths of
//! `--arms`), the decode graphs of batch sizes 1, 2, 4 and 8 (each captured at its first use, cuBLAS paths of
//! `--arms-graph`), the batch sampler, the control replays on the real rows. The serving rank writes
//! `--out/outputs/<workload>/<index>-<id>.json`; rank 0 writes `--out/outputs-sha256.tsv` at the end. `--smoke`
//! runs it on the host RoPE tables and `cublasGemmEx` unless given. `--self-test s5-plan` prints the plan of
//! each workload with no stop id sampled (the scheduler alone; it opens nothing).
//!
//! `--stage s5 --verify` (an S5 kit holding the `rope_scale_store` library, on the device backend): `--inputs`
//! is the verify inputs (`p5c-oracle-inputs.py`: per request of the competitor's MTP dump, in dump order, the
//! prompt, the serving rank and the verify steps `v1..` with their four fed tokens, positions and graph batch
//! size; the competitor's KV pool sizes, which replace `--pool-pages` and `--swa-pool-pages`). Per request,
//! on every rank: the prefill `p0` as S2 (dumps to `--out`), then each verify step (see
//! `mimo::device::s5::verify`): the eager arm (dumps to `--eager-out`), the verify graph of the step's batch
//! size (captured at first use), the control replay with the padded rows on token 151643 and the gated
//! replay (dumps to `--out`, with every layer's KV rows of the step read back from the pools, `kv.<L>.k` /
//! `kv.<L>.v`). The next step feeds the competitor's next rows (teacher forcing): the rows the competitor
//! rejected keep their KV and are written again by a later step. `--decode-steps N` caps the verify steps of
//! every request (rehearsals). After the gated part (the manifests written, the report written once without
//! timings), `--timing-bs B,..` times the verify graph of B requests on every rank (no dumps; every request
//! at `--timing-position` C, default 2048, on its own pages; `--timing-warm` untimed replays, default 3,
//! then `--timing-reps`, default 20, each followed by a sync) and the decode graph of every key up to the
//! largest B with as many requests; a timing error ends the timings, not the run.
//!
//! `--self-test load` opens and resolves everything the device backend of an S2 kit opens, with no CUDA call
//! (see `load_check`). `--self-test rendezvous` runs the collectives of the fake device over the rendezvous
//! (one gather and one combine of known buffers, checked against their host statements). `--self-test
//! moe-call` prints the fused MoE call of every EP rank for each row count, argument by argument, for the host
//! check against the competitor's sources (`p3-s2-checks.py moe-call`); it opens nothing. `--self-test
//! renorm-time` times the sampled verify's top-p renormalization in its three choices on the accept cases'
//! probabilities (see `renorm_time_test`).
//!
//! Each process prints one `MIMO26F_S2 {json}` line (also written to `--report`): verdict `WROTE` / `PASS` /
//! `LOADED`, or `REFUSED` (device, kit or setup) / `FAILED` (a rehearsal), with per-phase seconds.
//! Exit status 0 done, 2 usage, 3 refused or failed.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use mimo26f_engine::mimo::checkpoint::Checkpoint;
use mimo26f_engine::mimo::device::accept::Renorm;
use mimo26f_engine::mimo::device::backend::{host_rope_table, DeviceLayer0, Layer0Config, DEFAULT_BLAS_WORKSPACE, REFERENCE_POOL_PAGES};
use mimo26f_engine::mimo::device::cuda::{load_check, CudaDevice};
use mimo26f_engine::mimo::device::fake::{ring_reduce_host, two_shot_push_host, FakeDevice};
use mimo26f_engine::mimo::device::kit::Kit;
use mimo26f_engine::mimo::device::rdv::Rendezvous;
use mimo26f_engine::mimo::device::s2::{
    describe_moe_call, ep_combine, f32_bytes, load_moe_layer, Arms, Combine, DumpData, S2Config, S2Rank, S2Request, LAYERS,
    REFERENCE_SWA_POOL_PAGES, WORLD,
};
use mimo26f_engine::mimo::device::s3::{
    decode_arms_missing, first_difference, Collected, Feed, S3Config, S3Rank, SiteData, CONTROL_PAD_TOKEN, PAD_TOKEN,
};
use mimo26f_engine::mimo::device::s4::{chunks, prompt_record, run_prompt, Control, S4Inputs, S4Run};
use mimo26f_engine::mimo::device::s5::{
    request_record, simulate, Exchange, KvRows, S5Config, S5Rank, S5Workloads, VerifyInputs, VerifyOut, VerifyReq, DRAFT_TOKENS, GRAPH_KEYS,
    HARNESS_ROWS, MAX_ROWS, VERIFY_REQUESTS,
};
use mimo26f_engine::mimo::device::streams::{env_alloc_role, stream_sources_json, StreamPlan, CAPTURE_MODE_GLOBAL, ENGINE_STREAMS};
use mimo26f_engine::mimo::device::{cubins_served, BlasPath, Comm, Device, Entry, Stage};
use mimo26f_engine::mimo::dump::{bf16_bytes, i64_bytes, write_manifest, DumpDtype, DumpSource, DumpWriter, ForwardMeta};
use mimo26f_engine::mimo::layer0::{AttnShape, Layer0Weights, HIDDEN, VOCAB};
use mimo26f_engine::mimo::num::{bf16_to_f32, f32_to_bf16};
use serde_json::{json, Value};

struct Args {
    rank: usize,
    rdv: Option<PathBuf>,
    inputs: Option<PathBuf>,
    weights: Option<PathBuf>,
    out: PathBuf,
    backend: String,
    kit: Option<PathBuf>,
    rope_ga: Option<PathBuf>,
    rope_swa: Option<PathBuf>,
    arms: Option<PathBuf>,
    rids: Vec<String>,
    last_layer: usize,
    pool_pages: usize,
    swa_pool_pages: usize,
    workspace_bytes: usize,
    load_threads: usize,
    rdv_deadline: Duration,
    load_deadline: Duration,
    report: Option<PathBuf>,
    rows: Vec<usize>,
    self_test: Option<String>,
    stage: Stage,
    arms_graph: Option<PathBuf>,
    eager_out: Option<PathBuf>,
    decode_steps: usize,
    call_log: Option<PathBuf>,
    stream_plan: StreamPlan,
    smoke: bool,
    workloads: Option<PathBuf>,
    workload_names: Vec<String>,
    verify: bool,
    timing_bs: Vec<usize>,
    timing_position: usize,
    timing_warm: usize,
    timing_reps: usize,
    /// None: the product's choice ([`Renorm::default`]).
    accept_renorm: Option<Renorm>,
    dump_probs: Option<PathBuf>,
    /// `--self-test renorm-time`: the cases (every case with a top-p below 1 when empty), warm-up calls and
    /// timed rounds.
    renorm_cases: Vec<String>,
    renorm_warm: usize,
    renorm_rounds: usize,
}

fn usage(msg: &str) -> ExitCode {
    eprintln!("ig-mimo26f-s2: {msg}");
    eprintln!(
        "usage: ig-mimo26f-s2 --rank R --rdv DIR --inputs INPUTS.json --weights DIR --out TREE [--backend fake-device|device] \
         [--kit DIR] [--rope-ga FILE] [--rope-swa FILE] [--arms FILE] [--rids R,..] [--last-layer N] [--pool-pages N] \
         [--swa-pool-pages N] [--workspace-bytes N] [--load-threads N] [--rdv-deadline-s S] [--load-deadline-s S] [--report FILE] \
         [--stage s2|s3|s4|s5] [--arms-graph FILE] [--eager-out TREE] [--decode-steps N] [--call-log FILE | --call-log-dir DIR] [--stream-plan engine|control-per-thread|control-allocator] [--smoke] \
         [--workloads FILE] [--workload NAME,..] [--verify [--timing-bs B,..] [--timing-position C] [--timing-warm N] [--timing-reps N]]\n       \
         ig-mimo26f-s2 --self-test load --kit DIR [--stage s2|s3|s4|s5] [--rank R] [--out FILE]\n       \
         ig-mimo26f-s2 --self-test s5-plan --inputs INPUTS.json --workloads FILE [--workload NAME,..] [--out FILE]\n       \
         ig-mimo26f-s2 --self-test rendezvous --rank R --rdv DIR [--rdv-deadline-s S] [--out FILE]\n       \
         ig-mimo26f-s2 --self-test moe-call --rows M,.. [--report FILE]\n       \
         ig-mimo26f-s2 --self-test stream-sources\n       \
         ig-mimo26f-s2 --self-test accept --inputs CASES.json --out RESULT.json [--backend device --kit DIR] [--rank R] \
         [--accept-renorm top-p-competitor-det|crate|competitor|competitor-det] [--dump-probs DIR]\n       \
         ig-mimo26f-s2 --self-test renorm-time --inputs CASES.json --out RESULT.json [--backend device --kit DIR] [--rank R] \
         [--renorm-cases NAME,..] [--renorm-warm N] [--renorm-rounds N]"
    );
    ExitCode::from(2)
}

fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        rank: usize::MAX,
        rdv: None,
        inputs: None,
        weights: None,
        out: PathBuf::new(),
        backend: "fake-device".into(),
        kit: None,
        rope_ga: None,
        rope_swa: None,
        arms: None,
        rids: Vec::new(),
        last_layer: LAYERS - 1,
        pool_pages: REFERENCE_POOL_PAGES,
        swa_pool_pages: REFERENCE_SWA_POOL_PAGES,
        workspace_bytes: DEFAULT_BLAS_WORKSPACE,
        load_threads: 8,
        rdv_deadline: Duration::from_secs(600),
        load_deadline: Duration::from_secs(18 * 60),
        report: None,
        rows: Vec::new(),
        self_test: None,
        stage: Stage::S2,
        arms_graph: None,
        eager_out: None,
        decode_steps: usize::MAX,
        call_log: None,
        stream_plan: ENGINE_STREAMS,
        smoke: false,
        workloads: None,
        workload_names: Vec::new(),
        verify: false,
        timing_bs: Vec::new(),
        timing_position: 2048,
        timing_warm: 3,
        timing_reps: 20,
        accept_renorm: None,
        dump_probs: None,
        renorm_cases: Vec::new(),
        renorm_warm: RENORM_WARM,
        renorm_rounds: RENORM_ROUNDS,
    };
    let mut call_log_dir: Option<PathBuf> = None;
    let num = |flag: &str, v: String| v.parse::<usize>().map_err(|_| format!("{flag} {v}: not a number"));
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--rank" => a.rank = num(&flag, val()?)?,
            "--rdv" => a.rdv = Some(PathBuf::from(val()?)),
            "--inputs" => a.inputs = Some(PathBuf::from(val()?)),
            "--weights" => a.weights = Some(PathBuf::from(val()?)),
            "--out" => a.out = PathBuf::from(val()?),
            "--backend" => a.backend = val()?,
            "--kit" => a.kit = Some(PathBuf::from(val()?)),
            "--rope-ga" => a.rope_ga = Some(PathBuf::from(val()?)),
            "--rope-swa" => a.rope_swa = Some(PathBuf::from(val()?)),
            "--arms" => a.arms = Some(PathBuf::from(val()?)),
            "--rids" => a.rids = val()?.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect(),
            "--last-layer" => a.last_layer = num(&flag, val()?)?,
            "--pool-pages" => a.pool_pages = num(&flag, val()?)?,
            "--swa-pool-pages" => a.swa_pool_pages = num(&flag, val()?)?,
            "--workspace-bytes" => a.workspace_bytes = num(&flag, val()?)?,
            "--load-threads" => a.load_threads = num(&flag, val()?)?,
            "--rdv-deadline-s" => a.rdv_deadline = Duration::from_secs(num(&flag, val()?)? as u64),
            "--load-deadline-s" => a.load_deadline = Duration::from_secs(num(&flag, val()?)? as u64),
            "--report" => a.report = Some(PathBuf::from(val()?)),
            "--rows" => {
                a.rows = val()?.split(',').filter(|s| !s.is_empty()).map(|m| num(&flag, m.to_string())).collect::<Result<_, _>>()?
            }
            "--self-test" => a.self_test = Some(val()?),
            "--stage" => {
                a.stage = match val()?.as_str() {
                    "s2" => Stage::S2,
                    "s3" => Stage::S3,
                    "s4" => Stage::S4,
                    "s5" => Stage::S5,
                    s => return Err(format!("--stage {s}: s2, s3, s4 or s5")),
                }
            }
            "--arms-graph" => a.arms_graph = Some(PathBuf::from(val()?)),
            "--eager-out" => a.eager_out = Some(PathBuf::from(val()?)),
            "--decode-steps" => a.decode_steps = num(&flag, val()?)?,
            "--call-log" => a.call_log = Some(PathBuf::from(val()?)),
            "--call-log-dir" => call_log_dir = Some(PathBuf::from(val()?)),
            "--stream-plan" => {
                let v = val()?;
                a.stream_plan = StreamPlan::parse(&v)
                    .ok_or_else(|| format!("--stream-plan {v}: engine, control-per-thread or control-allocator"))?;
            }
            "--smoke" => a.smoke = true,
            "--workloads" => a.workloads = Some(PathBuf::from(val()?)),
            "--workload" => a.workload_names = val()?.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect(),
            "--verify" => a.verify = true,
            "--timing-bs" => {
                a.timing_bs = val()?.split(',').filter(|s| !s.is_empty()).map(|m| num(&flag, m.to_string())).collect::<Result<_, _>>()?
            }
            "--timing-position" => a.timing_position = num(&flag, val()?)?,
            "--timing-warm" => a.timing_warm = num(&flag, val()?)?,
            "--timing-reps" => a.timing_reps = num(&flag, val()?)?,
            "--accept-renorm" => {
                let v = val()?;
                let names: Vec<&str> = Renorm::ALL.iter().map(|r| r.name()).collect();
                a.accept_renorm = Some(Renorm::parse(&v).ok_or_else(|| format!("--accept-renorm {v}: one of {}", names.join(", ")))?);
            }
            "--dump-probs" => a.dump_probs = Some(PathBuf::from(val()?)),
            "--renorm-cases" => a.renorm_cases = val()?.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect(),
            "--renorm-warm" => a.renorm_warm = num(&flag, val()?)?,
            "--renorm-rounds" => a.renorm_rounds = num(&flag, val()?)?,
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    if let Some(d) = call_log_dir {
        if a.call_log.is_some() {
            return Err("--call-log and --call-log-dir together".into());
        }
        a.call_log = Some(d.join(format!("rank-{}.json", a.rank)));
    }
    if !["fake-device", "device"].contains(&a.backend.as_str()) {
        return Err(format!("--backend {}: fake-device or device", a.backend));
    }
    if (a.accept_renorm.is_some() || a.dump_probs.is_some()) && a.self_test.as_deref() != Some("accept") {
        return Err("--accept-renorm and --dump-probs are --self-test accept options".into());
    }
    let renorm_opts = !a.renorm_cases.is_empty() || a.renorm_warm != RENORM_WARM || a.renorm_rounds != RENORM_ROUNDS;
    if renorm_opts && a.self_test.as_deref() != Some("renorm-time") {
        return Err("--renorm-cases, --renorm-warm and --renorm-rounds are --self-test renorm-time options".into());
    }
    match a.self_test.as_deref() {
        Some("load") => {
            if a.kit.is_none() {
                return Err("--self-test load needs --kit".into());
            }
            return Ok(a);
        }
        Some("rendezvous") => {}
        Some("moe-call") => {
            if a.rows.is_empty() {
                return Err("--self-test moe-call needs --rows".into());
            }
            return Ok(a);
        }
        Some("stream-sources") => return Ok(a),
        Some("s5-plan") => {
            if a.inputs.is_none() || a.workloads.is_none() {
                return Err("--self-test s5-plan needs --inputs and --workloads".into());
            }
            return Ok(a);
        }
        Some("accept") => {
            if a.inputs.is_none() || a.out.as_os_str().is_empty() {
                return Err("--self-test accept needs --inputs and --out".into());
            }
            return Ok(a);
        }
        Some("renorm-time") => {
            if a.inputs.is_none() || a.out.as_os_str().is_empty() || a.renorm_rounds == 0 {
                return Err("--self-test renorm-time needs --inputs, --out and at least one round".into());
            }
            return Ok(a);
        }
        Some(t) => return Err(format!("--self-test {t}: load, rendezvous, moe-call, stream-sources, s5-plan, accept or renorm-time")),
        None => {
            if a.inputs.is_none() || a.weights.is_none() || a.out.as_os_str().is_empty() {
                return Err("--inputs, --weights and --out are required".into());
            }
            if a.smoke && !a.stage.decodes() {
                return Err("--smoke is an S3 or S4 option".into());
            }
            if a.backend == "device" && a.kit.is_none() {
                return Err("--backend device needs --kit".into());
            }
            if a.backend == "device" && !a.smoke && (a.rope_ga.is_none() || a.rope_swa.is_none() || a.arms.is_none()) {
                return Err("--backend device needs --rope-ga, --rope-swa and --arms (unless --smoke)".into());
            }
            if a.last_layer == 0 || a.last_layer >= LAYERS {
                return Err(format!("--last-layer {}: 1..{}", a.last_layer, LAYERS - 1));
            }
            if a.stage == Stage::S3 && (a.eager_out.is_none() || (a.backend == "device" && !a.smoke && a.arms_graph.is_none())) {
                return Err("--stage s3 needs --eager-out (and --arms-graph on the device backend, unless --smoke)".into());
            }
            if a.call_log.is_some() && a.backend != "fake-device" {
                return Err("--call-log is a fake-device option".into());
            }
            if a.stream_plan != ENGINE_STREAMS && a.backend != "fake-device" {
                return Err("--stream-plan is a fake-device option (the device backend runs the engine's)".into());
            }
            if a.decode_steps == 0 && a.stage == Stage::S3 {
                return Err("--decode-steps 0: run S2 instead".into());
            }
            if a.stage.samples() && a.backend == "device" && !a.smoke && a.arms_graph.is_none() {
                return Err(format!("--stage {} needs --arms-graph on the device backend (unless --smoke)", a.stage.name()));
            }
            if a.verify {
                if a.stage != Stage::S5 || a.workloads.is_some() || a.eager_out.is_none() {
                    return Err("--verify goes with --stage s5 and --eager-out, without --workloads".into());
                }
                if a.timing_bs.iter().any(|&b| b == 0 || b > VERIFY_REQUESTS) || a.timing_reps == 0 {
                    return Err(format!("--timing-bs takes 1..{VERIFY_REQUESTS}; --timing-reps at least 1"));
                }
            } else if (a.stage == Stage::S5) != a.workloads.is_some() {
                return Err("--workloads goes with --stage s5, and --stage s5 needs it (or --verify)".into());
            } else if !a.timing_bs.is_empty() {
                return Err("--timing-bs goes with --verify".into());
            }
        }
    }
    if a.rank >= WORLD || a.rdv.is_none() {
        return Err(format!("--rank (0..{}) and --rdv are required", WORLD - 1));
    }
    Ok(a)
}

fn report(a: &Args, v: &Value) {
    println!("MIMO26F_S2 {v}");
    if let Some(p) = &a.report {
        let _ = std::fs::write(p, format!("{v}\n"));
    }
}

struct Request {
    rid: String,
    rank: usize,
    ids: Vec<i64>,
    positions: Vec<i64>,
    /// Decode steps `(dN, fed token, position)` in order.
    steps: Vec<(String, i64, i64)>,
}

/// The decode steps `d1..dN` of an inputs entry: each `{fed_token, position}`, the positions following the
/// prompt one by one.
fn decode_steps(rid: &str, e: &Value, n: usize) -> Result<Vec<(String, i64, i64)>, String> {
    let Some(steps) = e.get("steps").and_then(Value::as_object) else { return Ok(Vec::new()) };
    let mut out = Vec::new();
    for i in 1.. {
        let name = format!("d{i}");
        let Some(st) = steps.get(&name) else { break };
        let int = |k: &str| st.get(k).and_then(Value::as_i64).ok_or(format!("inputs: {rid} {name} has no integer {k}"));
        let (token, position) = (int("fed_token")?, int("position")?);
        if position != (n + i - 1) as i64 {
            return Err(format!("inputs: {rid} {name} at position {position}, want {}", n + i - 1));
        }
        out.push((name, token, position));
    }
    if steps.keys().filter(|k| k.starts_with('d')).count() != out.len() {
        return Err(format!("inputs: {rid} decode steps are not d1..dN"));
    }
    Ok(out)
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
        let rank = e.get("serving_rank").and_then(Value::as_u64).ok_or(format!("inputs: {rid} has no serving_rank"))? as usize;
        let world = e.get("world").and_then(Value::as_u64).unwrap_or(WORLD as u64) as usize;
        if world != WORLD || rank >= WORLD {
            return Err(format!("inputs: {rid} serving rank {rank} of world {world}"));
        }
        let steps = decode_steps(rid, e, ids.len())?;
        out.push(Request { rid: rid.clone(), rank, ids, positions, steps });
    }
    if out.is_empty() {
        return Err("inputs: no rid selected".into());
    }
    Ok(out)
}

fn read_table(path: &PathBuf) -> Result<Vec<u16>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.is_empty() || bytes.len() % 128 != 0 {
        return Err(format!("{}: not a [rows, 64] bf16 table ({} bytes)", path.display(), bytes.len()));
    }
    Ok(bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect())
}

fn secs(t: Instant) -> f64 {
    (t.elapsed().as_secs_f64() * 1000.0).round() / 1000.0
}

/// Everything after the device is open: weights, the group, the forwards, the dumps.
fn drive<D: Device + Comm>(
    a: &Args,
    dev: D,
    rdv: &Rendezvous,
    reqs: &[Request],
    s4: Option<&S4Inputs>,
    s5: Option<&S5Workloads>,
    phases: &mut serde_json::Map<String, Value>,
) -> Result<Value, String> {
    let e = |x: mimo26f_engine::Error| x.to_string();
    if let (Some(inputs), Some(w)) = (s4, s5) {
        return drive_s5(a, dev, rdv, inputs, w, phases);
    }
    // Every position the run feeds: the prompts and, under S3, the decode steps that run; under S4 the
    // prompts and their longest decode.
    let s4_sel = match s4 {
        Some(i) => i.select(&a.rids).map_err(e)?,
        None => Vec::new(),
    };
    let max_pos = reqs
        .iter()
        .flat_map(|r| {
            let decode = if a.stage == Stage::S3 { a.decode_steps } else { 0 };
            r.positions.iter().copied().chain(r.steps.iter().take(decode).map(|s| s.2))
        })
        .chain(s4_sel.iter().map(|(_, p)| (p.ids.len() - 1 + s4.map_or(0, |i| i.max_new_tokens - 1).min(a.decode_steps)) as i64))
        .max()
        .unwrap_or(0) as usize;
    let table = |p: &Option<PathBuf>, layer: usize| -> Result<Vec<u16>, String> {
        let t = match p {
            Some(p) => read_table(p)?,
            None => host_rope_table(max_pos + 1, AttnShape::of_layer(layer).rope_theta as f64),
        };
        if t.len() / 64 <= max_pos {
            return Err(format!("a RoPE table has {} rows; position {max_pos} needs more", t.len() / 64));
        }
        Ok(t)
    };
    let (rope_ga, rope_swa) = (table(&a.rope_ga, 0)?, table(&a.rope_swa, 1)?);
    let mut rows: Vec<usize> = reqs.iter().map(|r| r.ids.len()).collect();
    if let Some(i) = s4 {
        for (_, p) in &s4_sel {
            rows.extend(chunks(p.ids.len(), i.chunk).into_iter().map(|c| c.1));
        }
        rows.sort_unstable();
        rows.dedup();
    }
    let s3 = a.stage.decodes();
    let read_arms = |p: &Option<PathBuf>, ms: &[usize]| -> Result<Arms, String> {
        match p {
            Some(p) => {
                let text = std::fs::read_to_string(p).map_err(|x| format!("read {}: {x}", p.display()))?;
                Arms::parse(&serde_json::from_str(&text).map_err(|x| format!("parse {}: {x}", p.display()))?).map_err(e)
            }
            None => Ok(Arms::single(BlasPath::GemmEx, ms)),
        }
    };
    let decode_rows = [WORLD];
    let arms = read_arms(&a.arms, &if s3 { [rows.as_slice(), &decode_rows].concat() } else { rows.clone() })?;
    let mut missing = arms.missing(&rows);
    if s3 {
        missing.extend(decode_arms_missing(&arms));
    }
    if !missing.is_empty() {
        return Err(format!("arms: no cuBLAS path for {missing:?}"));
    }
    let arms_graph = if s3 { Some(read_arms(&a.arms_graph, &decode_rows)?) } else { None };
    if let Some(g) = &arms_graph {
        let missing = decode_arms_missing(g);
        if !missing.is_empty() {
            return Err(format!("arms-graph: no cuBLAS path for {missing:?}"));
        }
    }
    // Weights: layer 0 (dense, TP 1), then the MoE layers with this rank's experts, then the head.
    let t_load = Instant::now();
    let ck = Checkpoint::open(a.weights.as_ref().expect("parsed")).map_err(e)?;
    let w0 = Layer0Weights::load(&ck).map_err(e)?;
    let cfg0 = Layer0Config { pool_pages: a.pool_pages, swa_keys: mimo26f_engine::mimo::layer0::SWA_KEYS, oproj: BlasPath::GemmEx, workspace_bytes: a.workspace_bytes, device_id: a.rank as i32, rope_table: rope_ga };
    let l0 = DeviceLayer0::new(dev, &ck, &w0, cfg0).map_err(e)?;
    drop(w0);
    let cfg = S2Config { rank: a.rank, last_layer: a.last_layer, swa_pool_pages: a.swa_pool_pages, swa_rope_table: rope_swa, arms: arms.clone() };
    let s2 = S2Rank::new(l0, cfg).map_err(e)?;
    // S3: every layer gets its own KV pool before the weights arrive.
    let mut rk = match &arms_graph {
        Some(g) => Ranks::S3(Box::new(S3Rank::new(s2, S3Config { arms_graph: g.clone(), arms_eager: arms.clone() }).map_err(e)?)),
        None => Ranks::S2(Box::new(s2)),
    };
    rk.s2().l0.sites_off = s4.is_some();
    for layer in 1..=a.last_layer {
        if t_load.elapsed() > a.load_deadline {
            return Err(format!("LOAD_DEADLINE: the weight load passed {:?} at layer {layer}", a.load_deadline));
        }
        let h = load_moe_layer(&ck, layer, a.rank, a.load_threads).map_err(e)?;
        rk.s2().upload_layer(&h).map_err(e)?;
        if layer % 8 == 0 {
            eprintln!("ig-mimo26f-s2: rank {} layer {layer} loaded ({:.0} s)", a.rank, t_load.elapsed().as_secs_f64());
        }
    }
    rk.s2().upload_head(&ck).map_err(e)?;
    rk.s2().l0.dev.sync().map_err(e)?;
    if t_load.elapsed() > a.load_deadline {
        return Err(format!("LOAD_DEADLINE: the weight load took {:.0} s", t_load.elapsed().as_secs_f64()));
    }
    phases.insert("load_s".into(), json!(secs(t_load)));
    let t = Instant::now();
    rdv.barrier("loaded").map_err(e)?;
    phases.insert("wait_loaded_s".into(), json!(secs(t)));
    let t = Instant::now();
    rk.s2().l0.dev.comm_init(rdv).map_err(e)?;
    phases.insert("comm_init_s".into(), json!(secs(t)));
    if let (Some(inputs), Ranks::S3(s3)) = (s4, &mut rk) {
        let mut v = drive_s4(a, s3, rdv, inputs, &s4_sel, phases)?;
        v["arms"] = arms.to_json();
        v["arms_graph"] = json!(arms_graph.map(|g| g.to_json()));
        return Ok(v);
    }
    // The forwards, in the order of the inputs, on every rank.
    let mut dw: Option<DumpWriter> = None;
    let mut ew: Option<DumpWriter> = None;
    let (step, source) = ("p0", DumpSource::Eager);
    let mut notes = Vec::new();
    let mut forwards = serde_json::Map::new();
    let mut written = 0usize;
    let mut decode_reports = Vec::new();
    for r in reqs {
        let t = Instant::now();
        let n = r.ids.len();
        let owner = r.rank == a.rank;
        if owner {
            if dw.is_none() {
                dw = Some(DumpWriter::create(&a.out).map_err(e)?);
            }
            let w = dw.as_mut().expect("created");
            let mut global = vec![0u64; WORLD];
            global[r.rank] = n as u64;
            w.meta(&ForwardMeta {
                rid: r.rid.clone(),
                step: step.into(),
                rank: r.rank as u32,
                source,
                batch_rids: vec![r.rid.clone()],
                n_rows: Some(n),
                graph_bs: None,
                global_num_tokens: global,
                forward_mode: "EXTEND",
            })
            .map_err(e)?;
            w.tensor(&r.rid, step, "input_ids", "all", DumpDtype::I64, &[n], &i64_bytes(&r.ids), source, r.rank as u32).map_err(e)?;
            w.tensor(&r.rid, step, "positions", "all", DumpDtype::I64, &[n], &i64_bytes(&r.positions), source, r.rank as u32).map_err(e)?;
            written += 2;
        }
        let req = S2Request { rid: &r.rid, owner: r.rank, ids: &r.ids, positions: &r.positions };
        let mut sink = |site: &str, slot: &str, d: DumpData| -> mimo26f_engine::Result<()> {
            let w = dw.as_mut().ok_or_else(|| mimo26f_engine::Error::new("s2: a non-owner rank dumped"))?;
            written += 1;
            match d {
                DumpData::Bf16(v, rows, cols) => w.tensor(&r.rid, step, site, slot, DumpDtype::Bf16, &[rows, cols], &bf16_bytes(&v), source, r.rank as u32),
                DumpData::F32(v) => w.tensor(&r.rid, step, site, slot, DumpDtype::F32, &[v.len()], &f32_bytes(&v), source, r.rank as u32),
            }
        };
        let note = rk.s2().forward(&req, &mut sink).map_err(e)?;
        rk.s2().l0.dev.sync().map_err(e)?;
        forwards.insert(r.rid.clone(), json!(secs(t)));
        notes.push(note);
        eprintln!("ig-mimo26f-s2: rank {} {} ({} rows, owner {}) done", a.rank, r.rid, n, r.rank);
        if let Ranks::S3(s3) = &mut rk {
            let t = Instant::now();
            let mut trees = DecodeTrees { graph: &mut dw, eager: &mut ew, eager_dir: a.eager_out.as_ref().expect("parsed"), out_dir: &a.out, written: 0 };
            let rep = decode(a, s3, r, &mut trees).map_err(e)?;
            written += trees.written;
            forwards.insert(format!("{}:decode", r.rid), json!(secs(t)));
            decode_reports.push(rep);
            eprintln!("ig-mimo26f-s2: rank {} {} decode done", a.rank, r.rid);
        }
    }
    phases.insert("forward_s".into(), Value::Object(forwards));
    drop(dw);
    drop(ew);
    let t = Instant::now();
    rdv.barrier("forwarded").map_err(e)?;
    phases.insert("wait_forwarded_s".into(), json!(secs(t)));
    let manifest = if a.rank == 0 { Some(write_manifest(&a.out).map_err(e)?) } else { None };
    let eager_manifest = match (&rk, a.rank, &a.eager_out) {
        (Ranks::S3(_), 0, Some(d)) => Some(write_manifest(d).map_err(e)?),
        _ => None,
    };
    // The trtllm-gen cubins the fused MoE asked for (device backend only): name, sha256, served.
    let served: Vec<Value> = cubins_served().into_iter().map(|(n, s, ok)| json!({"name": n, "sha256": s, "served": ok})).collect();
    if served.iter().any(|c| c["served"] != json!(true)) {
        return Err(format!("a cubin the fused MoE asked for was not served: {served:?}"));
    }
    if let (Some(path), Some(log)) = (&a.call_log, rk.s2().l0.dev.call_log()) {
        let v = json!({"rank": a.rank, "stage": a.stage.name(), "last_layer": a.last_layer, "calls": log});
        std::fs::write(path, format!("{v}\n")).map_err(|x| format!("write {}: {x}", path.display()))?;
    }
    let mut v = json!({"verdict": "WROTE", "tensors": written, "manifest": manifest, "arms": arms.to_json(),
                       "last_layer": a.last_layer, "requests": notes, "cubins_served": served, "stage": a.stage.name(),
                       "rope_ga": a.rope_ga, "rope_swa": a.rope_swa, "load_deadline_s": a.load_deadline.as_secs(),
                       "streams": rk.s2().l0.dev.streams_report(), "smoke": a.smoke});
    if let Ranks::S3(s3) = &rk {
        let (ga, swa) = s3.plans();
        v["decode"] = json!({"requests": decode_reports, "eager_manifest": eager_manifest, "arms_graph": arms_graph.map(|g| g.to_json()),
                             "kv_pool_bytes": s3.kv_bytes, "graph": s3.s2.l0.dev.graph_report(),
                             "fa4_splits": {"ga": {"fwd": ga.fwd.file(), "splits": ga.splits, "combine": ga.combine.map(|c| c.file())},
                                            "swa": {"fwd": swa.fwd.file(), "splits": swa.splits}},
                             "pad_token": PAD_TOKEN, "control_pad_token": CONTROL_PAD_TOKEN});
    }
    Ok(v)
}

/// The S4 loop on this rank: every selected prompt end to end, the serving rank's outputs written.
fn drive_s4<D: Device + Comm>(
    a: &Args,
    s3: &mut S3Rank<'_, D>,
    rdv: &Rendezvous,
    inputs: &S4Inputs,
    sel: &[(usize, &mimo26f_engine::mimo::device::s4::Prompt)],
    phases: &mut serde_json::Map<String, Value>,
) -> Result<Value, String> {
    let e = |x: mimo26f_engine::Error| x.to_string();
    let outdir = a.out.join("outputs");
    std::fs::create_dir_all(&outdir).map_err(|x| format!("create {}: {x}", outdir.display()))?;
    let mut ctl = Control::open(rdv, a.rdv_deadline).map_err(e)?;
    let run = S4Run { decode_cap: a.decode_steps };
    let t = Instant::now();
    let mut reports = Vec::new();
    let mut written = Vec::new();
    for &(index, p) in sel {
        let (rep, out) = run_prompt(s3, &mut ctl, inputs, index, p, &run).map_err(e)?;
        if let Some(out) = out {
            let rec = prompt_record(p, index, &out, inputs);
            let path = outdir.join(format!("{index:02}-{}.json", p.id));
            std::fs::write(&path, format!("{rec}\n")).map_err(|x| format!("write {}: {x}", path.display()))?;
            written.push(path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
            eprintln!("ig-mimo26f-s2: rank {} {} done: {} tokens, {} decode steps", a.rank, p.id, out.output_ids.len(), rep["decode_steps"]);
        }
        reports.push(rep);
    }
    phases.insert("prompts_s".into(), json!(secs(t)));
    let t = Instant::now();
    rdv.barrier("forwarded").map_err(e)?;
    phases.insert("wait_forwarded_s".into(), json!(secs(t)));
    let index = if a.rank == 0 {
        let mut names: Vec<String> = std::fs::read_dir(&outdir)
            .map_err(|x| format!("read {}: {x}", outdir.display()))?
            .filter_map(|d| d.ok().map(|d| d.file_name().to_string_lossy().into_owned()))
            .filter(|n| n.ends_with(".json"))
            .collect();
        names.sort();
        let mut tsv = String::new();
        for n in &names {
            let bytes = std::fs::read(outdir.join(n)).map_err(|x| format!("read {n}: {x}"))?;
            tsv.push_str(&format!("{}\t{n}\n", mimo26f_engine::mimo::num::sha256_hex(&bytes)));
        }
        std::fs::write(a.out.join("outputs-sha256.tsv"), &tsv).map_err(|x| format!("write outputs-sha256.tsv: {x}"))?;
        Some(names.len())
    } else {
        None
    };
    let served: Vec<Value> = cubins_served().into_iter().map(|(n, s, ok)| json!({"name": n, "sha256": s, "served": ok})).collect();
    if served.iter().any(|c| c["served"] != json!(true)) {
        return Err(format!("a cubin the fused MoE asked for was not served: {served:?}"));
    }
    if let (Some(path), Some(log)) = (&a.call_log, s3.s2.l0.dev.call_log()) {
        let v = json!({"rank": a.rank, "stage": a.stage.name(), "last_layer": a.last_layer, "calls": log});
        std::fs::write(path, format!("{v}\n")).map_err(|x| format!("write {}: {x}", path.display()))?;
    }
    let (ga, swa) = s3.plans();
    Ok(json!({"verdict": "WROTE", "stage": a.stage.name(), "smoke": a.smoke, "last_layer": a.last_layer,
              "prompts": reports, "outputs_written": written, "outputs_indexed": index, "decode_cap": a.decode_steps,
              "control_block": {"decisions": ctl.seq(), "waits": ctl.waits, "longest_wait_ms": ctl.longest_wait.as_millis() as u64},
              "prompts_sha256": inputs.prompts_sha256, "stop_ids": inputs.stop_ids, "chunk": inputs.chunk,
              "cubins_served": served, "rope_ga": a.rope_ga, "rope_swa": a.rope_swa, "load_deadline_s": a.load_deadline.as_secs(),
              "streams": s3.s2.l0.dev.streams_report(), "graph": s3.s2.l0.dev.graph_report(), "kv_pool_bytes": s3.kv_bytes,
              "fa4_splits": {"ga": {"fwd": ga.fwd.file(), "splits": ga.splits, "combine": ga.combine.map(|c| c.file())},
                             "swa": {"fwd": swa.fwd.file(), "splits": swa.splits}},
              "pad_token": PAD_TOKEN, "control_pad_token": CONTROL_PAD_TOKEN}))
}

/// The rank's S2 state, or the S3 state around it.
enum Ranks<'a, D: Device + Comm> {
    S2(Box<S2Rank<'a, D>>),
    S3(Box<S3Rank<'a, D>>),
}

impl<'a, D: Device + Comm> Ranks<'a, D> {
    fn s2(&mut self) -> &mut S2Rank<'a, D> {
        match self {
            Ranks::S2(x) => x,
            Ranks::S3(y) => &mut y.s2,
        }
    }
}

/// The two decode trees of the serving rank (opened on its first decode step).
struct DecodeTrees<'w> {
    graph: &'w mut Option<DumpWriter>,
    eager: &'w mut Option<DumpWriter>,
    eager_dir: &'w PathBuf,
    out_dir: &'w PathBuf,
    written: usize,
}

impl DecodeTrees<'_> {
    fn write(&mut self, eager: bool, r: &Request, step: &str, token: i64, position: i64, c: &Collected) -> mimo26f_engine::Result<()> {
        let (slot, dir, source) = if eager { (&mut *self.eager, self.eager_dir, DumpSource::Eager) } else { (&mut *self.graph, self.out_dir, DumpSource::Graph) };
        if slot.is_none() {
            *slot = Some(DumpWriter::create(dir)?);
        }
        let w = slot.as_mut().expect("created");
        let rank = r.rank as u32;
        let mut global = vec![0u64; WORLD];
        global[r.rank] = 1;
        w.meta(&ForwardMeta {
            rid: r.rid.clone(),
            step: step.into(),
            rank,
            source,
            batch_rids: vec![r.rid.clone()],
            n_rows: if eager { Some(1) } else { None },
            graph_bs: if eager { None } else { Some(1) },
            global_num_tokens: global,
            forward_mode: "DECODE",
        })?;
        w.tensor(&r.rid, step, "input_ids", "all", DumpDtype::I64, &[1], &i64_bytes(&[token]), source, rank)?;
        w.tensor(&r.rid, step, "positions", "all", DumpDtype::I64, &[1], &i64_bytes(&[position]), source, rank)?;
        self.written += 2;
        for (site, slot, d) in c.oracle_sites() {
            match d {
                SiteData::Bf16(v, rows, cols) => w.tensor(&r.rid, step, &site, &slot, DumpDtype::Bf16, &[rows, cols], &bf16_bytes(&v), source, rank)?,
                SiteData::F32(v) => w.tensor(&r.rid, step, &site, &slot, DumpDtype::F32, &[v.len()], &f32_bytes(&v), source, rank)?,
            }
            self.written += 1;
        }
        Ok(())
    }
}

/// The decode steps of request `r` on this rank: per step the eager arm, the graph replay (captured at the
/// first step of the run) and the control replay with the other pad token.
fn decode<D: Device + Comm>(a: &Args, s3: &mut S3Rank<'_, D>, r: &Request, trees: &mut DecodeTrees) -> mimo26f_engine::Result<Value> {
    let owner = r.rank == a.rank;
    let mut steps = Vec::new();
    let mut capture = Value::Null;
    for (name, token, position) in r.steps.iter().take(a.decode_steps) {
        let feed = if owner { Feed::serving(*token, *position) } else { Feed::idle(PAD_TOKEN) };
        s3.feed(&feed)?;
        let eager_note = s3.eager_step()?;
        let eager = s3.collect()?;
        if owner {
            trees.write(true, r, name, *token, *position, &eager)?;
        }
        if !s3.captured() {
            capture = s3.capture()?;
        }
        s3.replay()?;
        let graph = s3.collect()?;
        if owner {
            trees.write(false, r, name, *token, *position, &graph)?;
        }
        let control_feed = if owner { feed } else { Feed::idle(CONTROL_PAD_TOKEN) };
        s3.feed(&control_feed)?;
        s3.replay()?;
        let control = s3.collect()?;
        let idle_rows = first_difference(&graph, &control, r.rank, owner)?;
        let eager_vs_graph = first_difference(&eager, &graph, r.rank, owner)?;
        steps.push(json!({"step": name, "token": token, "position": position, "idle_row_dependence": idle_rows,
                          "eager_vs_graph": eager_vs_graph, "eager_launches": eager_note["launches"],
                          "eager_lt": eager_note["lt_reports"]}));
    }
    Ok(json!({"rid": r.rid, "owner": r.rank, "serving": owner, "steps": steps, "capture": capture}))
}

fn read_json(path: &PathBuf) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))
}

/// The scheduler's plan of every selected workload with no stop id sampled.
fn s5_plan(a: &Args) -> Result<Value, String> {
    let inputs = S4Inputs::parse(&read_json(a.inputs.as_ref().expect("parsed"))?).map_err(|e| e.to_string())?;
    let wls = S5Workloads::parse(&read_json(a.workloads.as_ref().expect("parsed"))?, &inputs).map_err(|e| e.to_string())?;
    let plans = wls.select(&a.workload_names).map_err(|e| e.to_string())?.into_iter().map(|w| simulate(w, &inputs)).collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    let v = json!({"verdict": "DESCRIBED", "self_test": "s5-plan", "prompts_sha256": inputs.prompts_sha256, "plans": plans});
    if !a.out.as_os_str().is_empty() {
        std::fs::write(&a.out, format!("{v}\n")).map_err(|e| format!("write {}: {e}", a.out.display()))?;
        return Ok(json!({"verdict": "DESCRIBED", "self_test": "s5-plan", "out": a.out, "workloads": v["plans"].as_array().map_or(0, Vec::len)}));
    }
    Ok(v)
}

/// The S5 run on this rank: the weights, the group, every selected workload, the serving ranks' outputs.
fn drive_s5<D: Device + Comm>(
    a: &Args,
    dev: D,
    rdv: &Rendezvous,
    inputs: &S4Inputs,
    wls: &S5Workloads,
    phases: &mut serde_json::Map<String, Value>,
) -> Result<Value, String> {
    let e = |x: mimo26f_engine::Error| x.to_string();
    let sel = wls.select(&a.workload_names).map_err(e)?;
    // The last position a request reaches: its prompt, its output cap, the step after a stop.
    let max_pos = sel
        .iter()
        .flat_map(|w| w.prompts.iter().zip(&w.max_out).map(|(&p, &m)| inputs.prompts[p].ids.len() + m - 1))
        .max()
        .unwrap_or(0);
    let table = |p: &Option<PathBuf>, layer: usize| -> Result<Vec<u16>, String> {
        let t = match p {
            Some(p) => read_table(p)?,
            None => host_rope_table(max_pos + 1, AttnShape::of_layer(layer).rope_theta as f64),
        };
        if t.len() / 64 <= max_pos {
            return Err(format!("a RoPE table has {} rows; position {max_pos} needs more", t.len() / 64));
        }
        Ok(t)
    };
    let (rope_ga, rope_swa) = (table(&a.rope_ga, 0)?, table(&a.rope_swa, 1)?);
    let read_arms = |p: &Option<PathBuf>| -> Result<Arms, String> {
        match p {
            Some(p) => Arms::parse(&read_json(p)?).map_err(e),
            None => Ok(Arms::any(BlasPath::GemmEx)),
        }
    };
    let (arms, arms_graph) = (read_arms(&a.arms)?, read_arms(&a.arms_graph)?);
    let mut missing = Vec::new();
    for w in &sel {
        for (op, m) in &w.need_eager {
            if arms.get(op, *m).is_err() {
                missing.push(format!("eager {op}@{m}"));
            }
        }
        for (op, m) in &w.need_graph {
            if arms_graph.get(op, *m).is_err() {
                missing.push(format!("graph {op}@{m}"));
            }
        }
    }
    missing.sort();
    missing.dedup();
    if !missing.is_empty() {
        return Err(format!("arms: no cuBLAS path for {missing:?}"));
    }
    // Weights: layer 0 (dense, TP 1), then the MoE layers with this rank's experts, then the head; every
    // layer gets its own KV pool and the decode buffers are allocated before the weights arrive.
    let t_load = Instant::now();
    let ck = Checkpoint::open(a.weights.as_ref().expect("parsed")).map_err(e)?;
    let w0 = Layer0Weights::load(&ck).map_err(e)?;
    let cfg0 = Layer0Config { pool_pages: a.pool_pages, swa_keys: mimo26f_engine::mimo::layer0::SWA_KEYS, oproj: BlasPath::GemmEx, workspace_bytes: a.workspace_bytes, device_id: a.rank as i32, rope_table: rope_ga };
    let l0 = DeviceLayer0::new(dev, &ck, &w0, cfg0).map_err(e)?;
    drop(w0);
    let cfg = S2Config { rank: a.rank, last_layer: a.last_layer, swa_pool_pages: a.swa_pool_pages, swa_rope_table: rope_swa, arms: arms.clone() };
    let s2 = S2Rank::new(l0, cfg).map_err(e)?;
    let mut s5 = S5Rank::new(s2, S5Config { arms_eager: arms.clone(), arms_graph: arms_graph.clone(), check_logits: true, swa_apart: false, graph_controls: true, graph_dump: true, max_rows: HARNESS_ROWS }).map_err(e)?;
    s5.s2.l0.sites_off = true;
    for layer in 1..=a.last_layer {
        if t_load.elapsed() > a.load_deadline {
            return Err(format!("LOAD_DEADLINE: the weight load passed {:?} at layer {layer}", a.load_deadline));
        }
        let h = load_moe_layer(&ck, layer, a.rank, a.load_threads).map_err(e)?;
        s5.s2.upload_layer(&h).map_err(e)?;
        if layer % 8 == 0 {
            eprintln!("ig-mimo26f-s2: rank {} layer {layer} loaded ({:.0} s)", a.rank, t_load.elapsed().as_secs_f64());
        }
    }
    s5.s2.upload_head(&ck).map_err(e)?;
    s5.s2.l0.dev.sync().map_err(e)?;
    if t_load.elapsed() > a.load_deadline {
        return Err(format!("LOAD_DEADLINE: the weight load took {:.0} s", t_load.elapsed().as_secs_f64()));
    }
    phases.insert("load_s".into(), json!(secs(t_load)));
    let t = Instant::now();
    rdv.barrier("loaded").map_err(e)?;
    phases.insert("wait_loaded_s".into(), json!(secs(t)));
    let t = Instant::now();
    s5.s2.l0.dev.comm_init(rdv).map_err(e)?;
    phases.insert("comm_init_s".into(), json!(secs(t)));
    let mut ex = Exchange::open(rdv, a.rdv_deadline).map_err(e)?;
    let outdir = a.out.join("outputs");
    let mut reports = Vec::new();
    let mut written = Vec::new();
    let mut per = serde_json::Map::new();
    for (wi, wl) in sel.iter().enumerate() {
        let t = Instant::now();
        let w = s5.run_workload(&mut ex, inputs, wl, wi).map_err(e)?;
        let dir = outdir.join(&wl.name);
        std::fs::create_dir_all(&dir).map_err(|x| format!("create {}: {x}", dir.display()))?;
        for (i, prompt, out, finish) in &w.outputs {
            let rec = request_record(wl, *i, *prompt, inputs, out, *finish);
            let name = format!("{prompt:02}-{}.json", inputs.prompts[*prompt].id);
            std::fs::write(dir.join(&name), format!("{rec}\n")).map_err(|x| format!("write {}/{name}: {x}", dir.display()))?;
            written.push(format!("{}/{name}", wl.name));
        }
        per.insert(wl.name.clone(), json!(secs(t)));
        eprintln!("ig-mimo26f-s2: rank {} workload {} done: {} steps, {} requests here", a.rank, wl.name, w.report["steps"], w.outputs.len());
        reports.push(w.report);
    }
    phases.insert("workloads_s".into(), Value::Object(per));
    let t = Instant::now();
    rdv.barrier("forwarded").map_err(e)?;
    phases.insert("wait_forwarded_s".into(), json!(secs(t)));
    let index = if a.rank == 0 {
        let mut tsv = String::new();
        let mut count = 0usize;
        for wl in &sel {
            let dir = outdir.join(&wl.name);
            let mut names: Vec<String> = std::fs::read_dir(&dir)
                .map_err(|x| format!("read {}: {x}", dir.display()))?
                .filter_map(|d| d.ok().map(|d| d.file_name().to_string_lossy().into_owned()))
                .filter(|n| n.ends_with(".json"))
                .collect();
            names.sort();
            if names.len() != wl.prompts.len() {
                return Err(format!("{}: {} outputs for {} prompts", wl.name, names.len(), wl.prompts.len()));
            }
            for n in &names {
                let bytes = std::fs::read(dir.join(n)).map_err(|x| format!("read {n}: {x}"))?;
                tsv.push_str(&format!("{}\t{}/{n}\n", mimo26f_engine::mimo::num::sha256_hex(&bytes), wl.name));
                count += 1;
            }
        }
        std::fs::write(a.out.join("outputs-sha256.tsv"), &tsv).map_err(|x| format!("write outputs-sha256.tsv: {x}"))?;
        Some(count)
    } else {
        None
    };
    let served: Vec<Value> = cubins_served().into_iter().map(|(n, s, ok)| json!({"name": n, "sha256": s, "served": ok})).collect();
    if served.iter().any(|c| c["served"] != json!(true)) {
        return Err(format!("a cubin the fused MoE asked for was not served: {served:?}"));
    }
    if let (Some(path), Some(log)) = (&a.call_log, s5.s2.l0.dev.call_log()) {
        let v = json!({"rank": a.rank, "stage": a.stage.name(), "last_layer": a.last_layer, "calls": log});
        std::fs::write(path, format!("{v}\n")).map_err(|x| format!("write {}: {x}", path.display()))?;
    }
    Ok(json!({"verdict": "WROTE", "stage": a.stage.name(), "smoke": a.smoke, "last_layer": a.last_layer,
              "workloads": reports, "outputs_written": written, "outputs_indexed": index,
              "graphs": s5.graphs_report(), "control_failures": s5.control_failures(), "graph_keys": GRAPH_KEYS.iter().filter(|&&k| k <= HARNESS_ROWS).collect::<Vec<_>>(),
              "counts": s5.counts, "blas_used": s5.blas_used_json(), "max_gathered_rows": s5.max_gathered,
              "step_block": {"rounds": ex.rounds(), "longest_wait_ms": ex.longest_wait.as_millis() as u64},
              "prompts_sha256": inputs.prompts_sha256, "stop_ids": inputs.stop_ids, "chunk": inputs.chunk,
              "cubins_served": served, "rope_ga": a.rope_ga, "rope_swa": a.rope_swa, "load_deadline_s": a.load_deadline.as_secs(),
              "streams": s5.s2.l0.dev.streams_report(), "graph": s5.s2.l0.dev.graph_report(), "kv_pool_bytes": s5.kv_bytes,
              "arms": arms.to_json(), "arms_graph": arms_graph.to_json(),
              "pad_token": PAD_TOKEN, "control_pad_token": CONTROL_PAD_TOKEN}))
}

/// The verify run on this rank: weights, then per request its prefill and verify steps (the serving rank writes
/// the gated and the eager trees), the manifests, then the timings.
fn drive_verify<D: Device + Comm>(a: &Args, dev: D, rdv: &Rendezvous, vin: &VerifyInputs, phases: &mut serde_json::Map<String, Value>) -> Result<Value, String> {
    let e = |x: mimo26f_engine::Error| x.to_string();
    let timing = !a.timing_bs.is_empty();
    let max_pos = vin.max_position().max(if timing { a.timing_position + DRAFT_TOKENS - 1 } else { 0 });
    let table = |p: &Option<PathBuf>, layer: usize| -> Result<Vec<u16>, String> {
        let t = match p {
            Some(p) => read_table(p)?,
            None => host_rope_table(max_pos + 1, AttnShape::of_layer(layer).rope_theta as f64),
        };
        if t.len() / 64 <= max_pos {
            return Err(format!("a RoPE table has {} rows; position {max_pos} needs more", t.len() / 64));
        }
        Ok(t)
    };
    let (rope_ga, rope_swa) = (table(&a.rope_ga, 0)?, table(&a.rope_swa, 1)?);
    let read_arms = |p: &Option<PathBuf>| -> Result<Arms, String> {
        match p {
            Some(p) => Arms::parse(&read_json(p)?).map_err(e),
            None => Ok(Arms::any(BlasPath::GemmEx)),
        }
    };
    let (arms, arms_graph) = (read_arms(&a.arms)?, read_arms(&a.arms_graph)?);
    // The cuBLAS (op, M) of a verify step of b requests: the gate over the 8 ranks' rows, the LM head over the
    // rank's rows, o_proj above the TGV range.
    let verify_needs = |b: usize| -> Vec<(&'static str, usize)> {
        let m = b * DRAFT_TOKENS;
        let mut v = vec![("gate", WORLD * m), ("lm_head", m)];
        if m > 16 {
            v.push(("o_proj", m));
        }
        v
    };
    let mut missing = Vec::new();
    for r in &vin.requests {
        let n = r.ids.len();
        for (op, m) in [("o_proj", n), ("gate", n), ("lm_head", 1)] {
            if arms.get(op, m).is_err() {
                missing.push(format!("eager {op}@{m}"));
            }
        }
        for s in r.steps.iter().take(a.decode_steps) {
            for (op, m) in verify_needs(s.graph_bs) {
                if arms.get(op, m).is_err() {
                    missing.push(format!("eager {op}@{m}"));
                }
                if arms_graph.get(op, m).is_err() {
                    missing.push(format!("graph {op}@{m}"));
                }
            }
        }
    }
    missing.sort();
    missing.dedup();
    if !missing.is_empty() {
        return Err(format!("arms: no cuBLAS path for {missing:?}"));
    }
    // Weights: layer 0 (dense, TP 1), the MoE layers with this rank's experts, the head; every layer gets its
    // own KV pool of the competitor's size before the weights arrive.
    let t_load = Instant::now();
    let ck = Checkpoint::open(a.weights.as_ref().expect("parsed")).map_err(e)?;
    let w0 = Layer0Weights::load(&ck).map_err(e)?;
    let cfg0 = Layer0Config { pool_pages: vin.ga_pages, swa_keys: mimo26f_engine::mimo::layer0::SWA_KEYS, oproj: BlasPath::GemmEx, workspace_bytes: a.workspace_bytes, device_id: a.rank as i32, rope_table: rope_ga };
    let l0 = DeviceLayer0::new(dev, &ck, &w0, cfg0).map_err(e)?;
    drop(w0);
    let cfg = S2Config { rank: a.rank, last_layer: a.last_layer, swa_pool_pages: vin.swa_pages, swa_rope_table: rope_swa, arms: arms.clone() };
    let s2 = S2Rank::new(l0, cfg).map_err(e)?;
    let s5cfg = S5Config {
        arms_eager: arms.clone(),
        arms_graph: arms_graph.clone(),
        check_logits: false,
        swa_apart: false,
        graph_controls: false,
        graph_dump: false,
        max_rows: if timing { MAX_ROWS } else { 1 },
    };
    let mut s5 = S5Rank::new(s2, s5cfg).map_err(e)?;
    let most = vin.requests.iter().flat_map(|r| r.steps.iter().take(a.decode_steps).map(|s| s.graph_bs)).chain(a.timing_bs.iter().copied()).max().unwrap_or(1);
    s5.verify_setup(most).map_err(e)?;
    for layer in 1..=a.last_layer {
        if t_load.elapsed() > a.load_deadline {
            return Err(format!("LOAD_DEADLINE: the weight load passed {:?} at layer {layer}", a.load_deadline));
        }
        let h = load_moe_layer(&ck, layer, a.rank, a.load_threads).map_err(e)?;
        s5.s2.upload_layer(&h).map_err(e)?;
        if layer % 8 == 0 {
            eprintln!("ig-mimo26f-s2: rank {} layer {layer} loaded ({:.0} s)", a.rank, t_load.elapsed().as_secs_f64());
        }
    }
    s5.s2.upload_head(&ck).map_err(e)?;
    s5.s2.l0.dev.sync().map_err(e)?;
    if t_load.elapsed() > a.load_deadline {
        return Err(format!("LOAD_DEADLINE: the weight load took {:.0} s", t_load.elapsed().as_secs_f64()));
    }
    phases.insert("load_s".into(), json!(secs(t_load)));
    let t = Instant::now();
    rdv.barrier("loaded").map_err(e)?;
    phases.insert("wait_loaded_s".into(), json!(secs(t)));
    let t = Instant::now();
    s5.s2.l0.dev.comm_init(rdv).map_err(e)?;
    phases.insert("comm_init_s".into(), json!(secs(t)));

    // The requests, in dump order, on every rank.
    let mut dw: Option<DumpWriter> = None;
    let mut ew: Option<DumpWriter> = None;
    let mut written = 0usize;
    let mut forwards = serde_json::Map::new();
    let mut reports = Vec::new();
    for r in &vin.requests {
        let t = Instant::now();
        let owner = r.rank == a.rank;
        let n = r.ids.len();
        let positions: Vec<i64> = (0..n as i64).collect();
        if owner {
            let w = open_tree(&mut dw, &a.out).map_err(e)?;
            let mut global = vec![0u64; WORLD];
            global[r.rank] = n as u64;
            w.meta(&ForwardMeta {
                rid: r.rid.clone(),
                step: "p0".into(),
                rank: r.rank as u32,
                source: DumpSource::Eager,
                batch_rids: vec![r.rid.clone()],
                n_rows: Some(n),
                graph_bs: None,
                global_num_tokens: global,
                forward_mode: "EXTEND",
            })
            .map_err(e)?;
            w.tensor(&r.rid, "p0", "input_ids", "all", DumpDtype::I64, &[n], &i64_bytes(&r.ids), DumpSource::Eager, r.rank as u32).map_err(e)?;
            w.tensor(&r.rid, "p0", "positions", "all", DumpDtype::I64, &[n], &i64_bytes(&positions), DumpSource::Eager, r.rank as u32).map_err(e)?;
            written += 2;
        }
        let req = S2Request { rid: &r.rid, owner: r.rank, ids: &r.ids, positions: &positions };
        let mut sink = |site: &str, slot: &str, d: DumpData| -> mimo26f_engine::Result<()> {
            let w = dw.as_mut().ok_or_else(|| mimo26f_engine::Error::new("s2: a non-owner rank dumped"))?;
            written += 1;
            match d {
                DumpData::Bf16(v, rows, cols) => w.tensor(&r.rid, "p0", site, slot, DumpDtype::Bf16, &[rows, cols], &bf16_bytes(&v), DumpSource::Eager, r.rank as u32),
                DumpData::F32(v) => w.tensor(&r.rid, "p0", site, slot, DumpDtype::F32, &[v.len()], &f32_bytes(&v), DumpSource::Eager, r.rank as u32),
            }
        };
        let p0 = s5.s2.forward(&req, &mut sink).map_err(e)?;
        s5.s2.l0.dev.sync().map_err(e)?;
        let mut steps = Vec::new();
        for st in r.steps.iter().take(a.decode_steps) {
            let reqs = if owner { vec![VerifyReq { tokens: st.fed, position: st.position, base_page: 1, req: 0 }] } else { Vec::new() };
            let mut raw = [0usize; WORLD];
            raw[r.rank] = 1;
            let out = s5.verify_step(&reqs, st.graph_bs, &raw, None).map_err(e)?;
            if owner {
                let kv = s5.verify_kv_rows(0..DRAFT_TOKENS).map_err(e)?;
                let gw = open_tree(&mut dw, &a.out).map_err(e)?;
                written += write_verify(gw, r, st, DumpSource::Graph, &out.gated, Some(&kv)).map_err(e)?;
                let ew = open_tree(&mut ew, a.eager_out.as_ref().expect("parsed")).map_err(e)?;
                written += write_verify(ew, r, st, DumpSource::Eager, &out.eager, None).map_err(e)?;
            }
            steps.push(verify_step_report(st, &out));
        }
        forwards.insert(r.rid.clone(), json!(secs(t)));
        reports.push(json!({"rid": r.rid, "owner": r.rank, "serving": owner, "p0": p0, "steps": steps}));
        eprintln!("ig-mimo26f-s2: rank {} {} ({} rows, {} verify steps, owner {}) done", a.rank, r.rid, n, steps.len(), r.rank);
    }
    phases.insert("forward_s".into(), Value::Object(forwards));
    drop(dw);
    drop(ew);
    let t = Instant::now();
    rdv.barrier("verified").map_err(e)?;
    phases.insert("wait_verified_s".into(), json!(secs(t)));
    let (manifest, eager_manifest) = if a.rank == 0 {
        (Some(write_manifest(&a.out).map_err(e)?), Some(write_manifest(a.eager_out.as_ref().expect("parsed")).map_err(e)?))
    } else {
        (None, None)
    };
    let served: Vec<Value> = cubins_served().into_iter().map(|(n, s, ok)| json!({"name": n, "sha256": s, "served": ok})).collect();
    if served.iter().any(|c| c["served"] != json!(true)) {
        return Err(format!("a cubin the fused MoE asked for was not served: {served:?}"));
    }
    if let (Some(path), Some(log)) = (&a.call_log, s5.s2.l0.dev.call_log()) {
        let v = json!({"rank": a.rank, "stage": a.stage.name(), "verify": true, "last_layer": a.last_layer, "calls": log});
        std::fs::write(path, format!("{v}\n")).map_err(|x| format!("write {}: {x}", path.display()))?;
    }
    let mut v = json!({"verdict": "WROTE", "stage": a.stage.name(), "verify": true, "tensors": written, "manifest": manifest,
                       "eager_manifest": eager_manifest, "last_layer": a.last_layer, "inputs_sha256": vin.sha256,
                       "pools": {"ga_pages": vin.ga_pages, "swa_pages": vin.swa_pages}, "requests": reports,
                       "verify_graphs": s5.verify_report(), "counts": s5.counts, "blas_used": s5.blas_used_json(),
                       "max_gathered_rows": s5.max_gathered, "cubins_served": served, "rope_ga": a.rope_ga, "rope_swa": a.rope_swa,
                       "load_deadline_s": a.load_deadline.as_secs(), "streams": s5.s2.l0.dev.streams_report(),
                       "graph": s5.s2.l0.dev.graph_report(), "kv_pool_bytes": s5.kv_bytes, "arms": arms.to_json(),
                       "arms_graph": arms_graph.to_json(), "pad_token": PAD_TOKEN, "control_pad_token": CONTROL_PAD_TOKEN,
                       "timing": if timing { json!("pending") } else { Value::Null }});
    if !timing {
        return Ok(v);
    }
    // The gated part is written; the timings follow (a failure ends them, not the run).
    let mut interim = v.clone();
    interim["rank"] = json!(a.rank);
    interim["backend"] = json!(a.backend);
    interim["phases"] = Value::Object(phases.clone());
    report(a, &interim);
    let t = Instant::now();
    v["timing"] = timings(a, &mut s5, vin, &verify_needs);
    phases.insert("timing_s".into(), json!(secs(t)));
    v["graph"] = s5.s2.l0.dev.graph_report();
    v["verify_graphs"] = s5.verify_report();
    v["blas_used"] = s5.blas_used_json();
    Ok(v)
}

/// The tree under `root`, opened on first use.
fn open_tree<'w>(slot: &'w mut Option<DumpWriter>, root: &PathBuf) -> mimo26f_engine::Result<&'w mut DumpWriter> {
    if slot.is_none() {
        *slot = Some(DumpWriter::create(root)?);
    }
    Ok(slot.as_mut().expect("created"))
}

/// One verify step of `r` into a tree: the meta line, the fed ids and positions, every oracle site of the
/// record cut to the request's rows (its own come first in the graph: rows 0..4; the logits widened to fp32,
/// `[4, vocab]`), and the KV rows when given. Returns the tensors written.
fn write_verify(w: &mut DumpWriter, r: &mimo26f_engine::mimo::device::s5::VerifyRequestIn, st: &mimo26f_engine::mimo::device::s5::VerifyStepIn, source: DumpSource, c: &Collected, kv: Option<&[KvRows]>) -> mimo26f_engine::Result<usize> {
    let rank = r.rank as u32;
    let step = st.name.as_str();
    w.meta(&ForwardMeta {
        rid: r.rid.clone(),
        step: step.into(),
        rank,
        source,
        batch_rids: vec![r.rid.clone()],
        n_rows: Some(DRAFT_TOKENS),
        graph_bs: if source == DumpSource::Graph { Some(st.graph_bs) } else { None },
        global_num_tokens: vec![(st.graph_bs * DRAFT_TOKENS) as u64; WORLD],
        forward_mode: "TARGET_VERIFY",
    })?;
    let positions: Vec<i64> = (0..DRAFT_TOKENS as i64).map(|j| st.position as i64 + j).collect();
    w.tensor(&r.rid, step, "input_ids", "all", DumpDtype::I64, &[DRAFT_TOKENS], &i64_bytes(&st.fed), source, rank)?;
    w.tensor(&r.rid, step, "positions", "all", DumpDtype::I64, &[DRAFT_TOKENS], &i64_bytes(&positions), source, rank)?;
    let mut n = 2;
    for (site, slot, d) in c.oracle_sites() {
        match d {
            SiteData::Bf16(v, rows, cols) => {
                if rows < DRAFT_TOKENS {
                    return Err(mimo26f_engine::Error::new(format!("{site}.{slot}: {rows} rows, fewer than the request's")));
                }
                let own = &v[..DRAFT_TOKENS * cols];
                w.tensor(&r.rid, step, &site, &slot, DumpDtype::Bf16, &[DRAFT_TOKENS, cols], &bf16_bytes(own), source, rank)?
            }
            SiteData::F32(v) => {
                let own = &v[..DRAFT_TOKENS * VOCAB];
                w.tensor(&r.rid, step, &site, &slot, DumpDtype::F32, &[DRAFT_TOKENS, VOCAB], &f32_bytes(own), source, rank)?
            }
        }
        n += 1;
    }
    for k in kv.unwrap_or(&[]) {
        let site = format!("kv.{}", k.layer);
        w.tensor(&r.rid, step, &site, "k", DumpDtype::Bf16, &[DRAFT_TOKENS, k.k_cols], &k.k, source, rank)?;
        w.tensor(&r.rid, step, &site, "v", DumpDtype::Bf16, &[DRAFT_TOKENS, k.v_cols], &k.v, source, rank)?;
        n += 2;
    }
    Ok(n)
}

fn verify_step_report(st: &mimo26f_engine::mimo::device::s5::VerifyStepIn, out: &VerifyOut) -> Value {
    json!({"step": st.name, "position": st.position, "fed": st.fed, "graph_bs": st.graph_bs, "capture": out.capture,
           "idle_row_dependence": out.idle_row_dependence, "eager_vs_graph": out.eager_vs_graph})
}

/// The timings after the gated part: the verify graph of every `--timing-bs` B and the decode graph of every
/// key up to the largest B, each request at `--timing-position` on its own pages.
fn timings<D: Device + Comm>(a: &Args, s5: &mut S5Rank<'_, D>, vin: &VerifyInputs, needs: &dyn Fn(usize) -> Vec<(&'static str, usize)>) -> Value {
    let c = a.timing_position;
    let stride = (c + DRAFT_TOKENS).div_ceil(128);
    let pages = vin.ga_pages.min(vin.swa_pages);
    let tokens: Vec<i64> = vin.requests[0].ids.iter().copied().take(DRAFT_TOKENS * VERIFY_REQUESTS).collect();
    let tok = |i: usize| tokens[i % tokens.len()];
    // The decode warm-up bodies run with the graph arms (the eager arms name the gated shapes only).
    s5.cfg.arms_eager = s5.cfg.arms_graph.clone();
    let mut verify = Vec::new();
    let mut decode = Vec::new();
    let mut error = Value::Null;
    let fits = |b: usize| 1 + b * stride <= pages;
    let has_arms = |s5: &S5Rank<'_, D>, ms: &[(&'static str, usize)]| ms.iter().all(|(op, m)| s5.cfg.arms_graph.get(op, *m).is_ok());
    for &b in &a.timing_bs {
        if !fits(b) || !has_arms(s5, &needs(b)) {
            verify.push(json!({"requests": b, "skipped": if fits(b) { "no graph arm" } else { "the pools are too small" }}));
            continue;
        }
        let reqs: Vec<VerifyReq> = (0..b)
            .map(|i| VerifyReq { tokens: [tok(4 * i), tok(4 * i + 1), tok(4 * i + 2), tok(4 * i + 3)], position: c, base_page: 1 + i * stride, req: i })
            .collect();
        match s5.time_verify(&reqs, a.timing_warm, a.timing_reps) {
            Ok(v) => verify.push(v),
            Err(x) => {
                error = json!(format!("verify b{b}: {x}"));
                break;
            }
        }
    }
    let top = a.timing_bs.iter().copied().max().unwrap_or(0);
    if error.is_null() {
        for key in GRAPH_KEYS.into_iter().filter(|&k| k <= top.min(MAX_ROWS)) {
            let mut ms: Vec<(&'static str, usize)> = vec![("gate", WORLD * key), ("lm_head", key)];
            if key > 16 {
                ms.push(("o_proj", key));
            }
            if !fits(key) || !has_arms(s5, &ms) {
                decode.push(json!({"key": key, "skipped": if fits(key) { "no graph arm" } else { "the pools are too small" }}));
                continue;
            }
            match s5.time_decode(key, key, &tokens, c, stride, a.timing_warm, a.timing_reps) {
                Ok(v) => decode.push(v),
                Err(x) => {
                    error = json!(format!("decode key {key}: {x}"));
                    break;
                }
            }
        }
    }
    json!({"position": c, "pages_per_request": stride, "warm": a.timing_warm, "reps": a.timing_reps,
           "verify": verify, "decode": decode, "error": error})
}

/// `--self-test accept`: the MTP accept step (`mimo::device::accept`) on the cases of `--inputs` (kind
/// `MIMO26F_P5D_ACCEPT_CASES`: per case the raw fp32 logits file of its `4 b` rows with its sha256, the
/// requests' chains and distributions; and seeds with bonus positions for the seeded coins), one device
/// (`--rank`, default 0). Writes, per case, `predict`, `accept_index` and `accept_token_num` flat and the
/// sha256 of the probabilities after the softmax and each renormalization, and the seeded coins' fp32 bits,
/// to `--out`. `--accept-renorm` chooses the renormalizations ([`Renorm`]; by default the product's: the
/// sampling crate's top-k and the competitor's AIR top-p from the kit's `flashinfer_sampling`, deterministic;
/// `crate`, `competitor` and `competitor-det` for comparison); `--dump-probs DIR` also writes those
/// probabilities raw, as
/// `DIR/<case>.<softmax|top_k|top_p>.f32`.
fn accept_test(a: &Args) -> Result<Value, String> {
    let path = a.inputs.as_ref().expect("parsed");
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let cases: Value = serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
    if cases["kind"] != "MIMO26F_P5D_ACCEPT_CASES" {
        return Err(format!("{}: not a MIMO26F_P5D_ACCEPT_CASES file", path.display()));
    }
    if cases["vocab"].as_u64() != Some(VOCAB as u64) {
        return Err(format!("{}: vocab {} is not {VOCAB}", path.display(), cases["vocab"]));
    }
    let base = path.parent().map(PathBuf::from).unwrap_or_default();
    let rank = if a.rank == usize::MAX { 0 } else { a.rank };
    let renorm = a.accept_renorm.unwrap_or_default();
    let mut v = if a.backend == "device" {
        let dir = a.kit.as_ref().ok_or("--self-test accept on the device needs --kit")?;
        let kit = Kit::open(dir).map_err(|e| e.to_string())?;
        let mut need = vec![Entry::VerifyTreeGreedy, Entry::TreeSampling];
        if renorm.competitor_top_k().is_some() || renorm.competitor_top_p().is_some() {
            need.push(Entry::FiTopPRenorm);
        }
        for entry in need {
            kit.library(&entry.role()).map_err(|x| format!("{}: the accept step needs {}: {x}", dir.display(), entry.role()))?;
        }
        let dev = CudaDevice::open(&kit, rank as i32).map_err(|e| e.to_string())?;
        accept_cases(dev, &cases, &base, renorm, a.dump_probs.as_deref())?
    } else {
        let mut dev = FakeDevice::new();
        dev.symmetric = true;
        accept_cases(dev, &cases, &base, renorm, a.dump_probs.as_deref())?
    };
    v["renorm"] = json!(renorm.name());
    v["inputs_sha256"] = json!(mimo26f_engine::mimo::num::sha256_hex(text.as_bytes()));
    v["device"] = json!(rank);
    std::fs::write(&a.out, format!("{v}\n")).map_err(|e| format!("write {}: {e}", a.out.display()))?;
    Ok(json!({"verdict": "DONE", "self_test": "accept", "out": a.out, "cases": v["cases"].as_array().map_or(0, Vec::len)}))
}

fn accept_cases<D: Device>(mut dev: D, cases: &Value, base: &std::path::Path, renorm: Renorm, dump: Option<&std::path::Path>) -> Result<Value, String> {
    use mimo26f_engine::mimo::device::accept::{accept_with, seeded_coins, AcceptTrace, CHAIN};
    use mimo26f_engine::mimo::num::sha256_hex;
    let e = |x: mimo26f_engine::Error| x.to_string();
    if let Some(d) = dump {
        std::fs::create_dir_all(d).map_err(|x| format!("create {}: {x}", d.display()))?;
    }
    let mut out = Vec::new();
    for c in cases["cases"].as_array().ok_or("cases must be a list")? {
        let (name, bytes, reqs) = accept_case(c, base)?;
        let name = name.as_str();
        let b = reqs.len();
        let mark = dev.alloc_mark();
        let logits = dev.alloc(bytes.len()).map_err(e)?;
        dev.upload(logits, &bytes).map_err(e)?;
        let mut trace = AcceptTrace::default();
        let got = accept_with(&mut dev, logits, VOCAB, &reqs, Some(&mut trace), renorm).map_err(|x| format!("{name}: {x}"))?;
        let mut sha = |stage: &str, p: Option<u64>| -> Result<Value, String> {
            let Some(p) = p else { return Ok(Value::Null) };
            let mut buf = vec![0u8; b * CHAIN * VOCAB * 4];
            dev.download(p, &mut buf).map_err(e)?;
            if let Some(d) = dump {
                let f = d.join(format!("{name}.{stage}.f32"));
                std::fs::write(&f, &buf).map_err(|x| format!("write {}: {x}", f.display()))?;
            }
            Ok(json!(sha256_hex(&buf)))
        };
        let probs = json!({"softmax": sha("softmax", trace.probs)?, "top_k": sha("top_k", trace.top_k)?, "top_p": sha("top_p", trace.top_p)?});
        out.push(json!({
            "name": name,
            "predict": got.iter().flat_map(|x| x.predict).collect::<Vec<_>>(),
            "accept_index": got.iter().flat_map(|x| x.accept_index).collect::<Vec<_>>(),
            "accept_token_num": got.iter().map(|x| x.correct).collect::<Vec<_>>(),
            "probs_sha256": probs,
        }));
        dev.release_to(mark).map_err(e)?;
    }
    let mut coins = Vec::new();
    for s in cases["seeded_coins"].as_array().map(Vec::as_slice).unwrap_or_default() {
        let (seed, seq_len) = (s["seed"].as_u64().ok_or("a seed")?, s["seq_len"].as_u64().ok_or("a seq_len")?);
        let (c, f) = seeded_coins(seed, seq_len);
        coins.push(json!({"seed": seed, "seq_len": seq_len, "coins_bits": c.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "final_bits": f.to_bits()}));
    }
    Ok(json!({"kind": "MIMO26F_P5D_ACCEPT_RESULT", "arm": "ig", "cases": out, "seeded_coins": coins}))
}

/// One case of a `MIMO26F_P5D_ACCEPT_CASES` file: its name, its fp32 logits `[4 b, VOCAB]` (checked against
/// their sha256) and its requests.
fn accept_case(c: &Value, base: &std::path::Path) -> Result<(String, Vec<u8>, Vec<mimo26f_engine::mimo::device::accept::AcceptReq>), String> {
    use mimo26f_engine::mimo::device::accept::{AcceptReq, AcceptSampling, CHAIN};
    use mimo26f_engine::mimo::num::sha256_hex;
    let name = c["name"].as_str().ok_or("a case needs a name")?;
    let file = base.join(c["logits"].as_str().ok_or("a case needs its logits file")?);
    let bytes = std::fs::read(&file).map_err(|x| format!("read {}: {x}", file.display()))?;
    if c["logits_sha256"].as_str() != Some(sha256_hex(&bytes).as_str()) {
        return Err(format!("{name}: {} does not match its sha256", file.display()));
    }
    let cand = c["candidates"].as_array().ok_or("candidates must be a list")?;
    let b = cand.len();
    if b == 0 || bytes.len() != b * CHAIN * VOCAB * 4 {
        return Err(format!("{name}: {} logits bytes for {b} requests", bytes.len()));
    }
    let samp = c["sampling"].as_array();
    let mut reqs = Vec::with_capacity(b);
    for (i, ch) in cand.iter().enumerate() {
        let ids: Vec<i64> = ch.as_array().map(|x| x.iter().filter_map(Value::as_i64).collect()).unwrap_or_default();
        let candidates: [i64; CHAIN] = ids.try_into().map_err(|_| format!("{name}: request {i} needs {CHAIN} candidates"))?;
        let s = samp.and_then(|x| x.get(i)).filter(|x| !x.is_null());
        let sampling = match s {
            None => None,
            Some(s) => {
                let f = |k: &str| s[k].as_f64().map(|x| x as f32).ok_or(format!("{name}: request {i}: {k}"));
                let coins: Vec<f32> = s["coins"].as_array().map(|x| x.iter().filter_map(Value::as_f64).map(|x| x as f32).collect()).unwrap_or_default();
                Some(AcceptSampling {
                    temperature: f("temperature")?,
                    top_k: s["top_k"].as_i64().and_then(|k| i32::try_from(k).ok()).ok_or(format!("{name}: request {i}: top_k"))?,
                    top_p: f("top_p")?,
                    // The case files of the competitor's verify have no min_p.
                    min_p: if s["min_p"].is_null() { 0.0 } else { f("min_p")? },
                    coins: coins.try_into().map_err(|_| format!("{name}: request {i} needs {CHAIN} coins"))?,
                    final_coin: f("final_coin")?,
                })
            }
        };
        reqs.push(AcceptReq { candidates, sampling, ..AcceptReq::default() });
    }
    Ok((name.to_owned(), bytes, reqs))
}

/// The device pad queued before each timed call of `--self-test renorm-time`, in clock cycles (the Python
/// timing's `torch.cuda._sleep` argument), and the default warm-up calls and timed rounds.
const RENORM_PAD_CYCLES: i64 = 4_000_000;
const RENORM_WARM: usize = 5;
const RENORM_ROUNDS: usize = 100;

/// `--self-test renorm-time`: the device time of the sampled verify's top-p renormalization in its three
/// choices, in one process on the same inputs: A the sampling crate's (FlashInfer 0.7.1's ternary search), B the
/// competitor's AIR top-p with `is_deterministic` false (as the competitor calls it), C the same call with true
/// (the default). Per case of `--inputs` (`--renorm-cases`, by default every case with a top-p below 1): the
/// softmax of its logits as the verify makes it and, when a request has a top-k, the sampling crate's top-k
/// first (the input the default's top-p gets); `--renorm-warm` untimed calls of each choice, then
/// `--renorm-rounds` rounds of one timed call of each, the order rotating by round. A call is timed with events
/// around it, queued behind a device pad ([`Device::timing_pad`]) so that the events time the device's work, not
/// the host's launch; a call whose queueing took more than 80% of the pad counts in `host_bound_calls`. Reported
/// per case and choice: the median, minimum and maximum in microseconds, and how many outputs differ bit for bit
/// from the choice's first. On the fake device the flow runs (one warm-up, two rounds) and nothing is timed.
fn renorm_time_test(a: &Args) -> Result<Value, String> {
    let path = a.inputs.as_ref().expect("parsed");
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let cases: Value = serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
    if cases["kind"] != "MIMO26F_P5D_ACCEPT_CASES" {
        return Err(format!("{}: not a MIMO26F_P5D_ACCEPT_CASES file", path.display()));
    }
    if cases["vocab"].as_u64() != Some(VOCAB as u64) {
        return Err(format!("{}: vocab {} is not {VOCAB}", path.display(), cases["vocab"]));
    }
    let base = path.parent().map(PathBuf::from).unwrap_or_default();
    let rank = if a.rank == usize::MAX { 0 } else { a.rank };
    let mut v = if a.backend == "device" {
        let dir = a.kit.as_ref().ok_or("--self-test renorm-time on the device needs --kit")?;
        let kit = Kit::open(dir).map_err(|e| e.to_string())?;
        let role = Entry::FiTopPRenorm.role();
        kit.library(&role).map_err(|x| format!("{}: choices B and C need {role}: {x}", dir.display()))?;
        let mut dev = CudaDevice::open(&kit, rank as i32).map_err(|e| e.to_string())?;
        renorm_time_cases(&mut dev, &cases, &base, &a.renorm_cases, a.renorm_warm, a.renorm_rounds)?
    } else {
        let mut dev = FakeDevice::new();
        dev.symmetric = true;
        renorm_time_cases(&mut dev, &cases, &base, &a.renorm_cases, 1, 2)?
    };
    v["inputs_sha256"] = json!(mimo26f_engine::mimo::num::sha256_hex(text.as_bytes()));
    v["device"] = json!(rank);
    v["backend"] = json!(a.backend);
    std::fs::write(&a.out, format!("{v}\n")).map_err(|e| format!("write {}: {e}", a.out.display()))?;
    Ok(json!({"verdict": "DONE", "self_test": "renorm-time", "out": a.out, "cases": v["cases"].as_array().map_or(0, Vec::len)}))
}

/// The median (the mean of the middle two for an even count), minimum and maximum of `us`; null when empty.
fn us_stats(us: &[f64]) -> Value {
    if us.is_empty() {
        return Value::Null;
    }
    let mut s = us.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let median = if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 };
    json!({"n": n, "median_us": median, "min_us": s[0], "max_us": s[n - 1]})
}

/// The cases of [`renorm_time_test`] on `dev`: `select` names them (empty: every case with a top-p below 1).
fn renorm_time_cases<D: Device>(dev: &mut D, cases: &Value, base: &std::path::Path, select: &[String], warm: usize, rounds: usize) -> Result<Value, String> {
    use mimo26f_engine::mimo::device::accept::{fi_top_p_args, fi_top_p_workspace_bytes, AcceptSampling, CHAIN, TOP_K_ALL};
    use mimo26f_engine::mimo::device::ffi::Frame;
    use mimo26f_engine::mimo::num::sha256_hex;
    let e = |x: mimo26f_engine::Error| x.to_string();
    // A, B, C: the choice of each, and `is_deterministic` of the competitor's call (none: the crate's).
    let choices = [("A", Renorm::Crate, None), ("B", Renorm::Competitor, Some(false)), ("C", Renorm::TopPCompetitorDet, Some(true))];
    let mut pad_kind = Value::Null;
    let mut measured = false;
    let mut out = Vec::new();
    for c in cases["cases"].as_array().ok_or("cases must be a list")? {
        let (name, bytes, reqs) = accept_case(c, base)?;
        let s: Vec<AcceptSampling> = reqs.iter().map(|r| r.sampling.unwrap_or_else(|| AcceptSampling::greedy([0.0; CHAIN], 0.0))).collect();
        if !(if select.is_empty() { s.iter().any(|x| x.top_p < 1.0) } else { select.contains(&name) }) {
            continue;
        }
        let rows = reqs.len() * CHAIN;
        let n = rows * VOCAB;
        let per_row = |f: &dyn Fn(&AcceptSampling) -> [u8; 4]| -> Vec<u8> { s.iter().flat_map(|x| std::iter::repeat_n(f(x), CHAIN)).flatten().collect() };
        let up = |dev: &mut D, b: &[u8]| -> Result<u64, String> {
            let p = dev.alloc(b.len()).map_err(e)?;
            dev.upload(p, b).map_err(e)?;
            Ok(p)
        };
        let mark = dev.alloc_mark();
        let logits = up(&mut *dev, &bytes)?;
        let temps = up(&mut *dev, &per_row(&|x| x.temperature.to_le_bytes()))?;
        let top_p = up(&mut *dev, &per_row(&|x| x.top_p.to_le_bytes()))?;
        let probs = dev.alloc(n * 4).map_err(e)?;
        dev.temperature_softmax(logits, temps, rows, VOCAB, probs).map_err(e)?;
        let top_k_first = s.iter().any(|x| x.top_k != TOP_K_ALL);
        let input = if top_k_first {
            let k = up(&mut *dev, &per_row(&|x| x.top_k.to_le_bytes()))?;
            let o = dev.alloc(n * 4).map_err(e)?;
            dev.top_k_renorm(probs, rows, VOCAB, k, o).map_err(e)?;
            o
        } else {
            probs
        };
        let mut outs = Vec::new();
        let mut spaces = Vec::new();
        for &(_, _, det) in &choices {
            outs.push(dev.alloc(n * 4).map_err(e)?);
            let bytes = det.map_or(0, |d| fi_top_p_workspace_bytes(rows, VOCAB, d));
            spaces.push((if bytes > 0 { dev.alloc(bytes).map_err(e)? } else { 0 }, bytes));
        }
        let call = |dev: &mut D, i: usize| -> Result<(), String> {
            match choices[i].2 {
                None => dev.top_p_renorm(input, rows, VOCAB, top_p, outs[i]).map_err(e),
                Some(det) => {
                    let args = fi_top_p_args(input, outs[i], top_p, rows, VOCAB, spaces[i].0, spaces[i].1, det);
                    dev.call(Entry::FiTopPRenorm, &mut Frame::new(args)).map_err(e)
                }
            }
        };
        for _ in 0..warm {
            for i in 0..choices.len() {
                call(&mut *dev, i)?;
            }
        }
        dev.sync().map_err(e)?;
        let m0 = dev.timing_mark().map_err(e)?;
        pad_kind = json!(dev.timing_pad(RENORM_PAD_CYCLES).map_err(e)?);
        let m1 = dev.timing_mark().map_err(e)?;
        let pad_ms = dev.timing_elapsed_ms(m0, m1).map_err(e)?;
        measured |= pad_ms.is_some();
        dev.timing_clear();
        let mut times = vec![Vec::new(); choices.len()];
        let mut first: Vec<Option<Vec<u8>>> = vec![None; choices.len()];
        let mut differ = vec![0usize; choices.len()];
        let (mut host_us_max, mut host_bound) = (0f64, 0usize);
        let mut buf = vec![0u8; n * 4];
        for r in 0..rounds {
            for j in 0..choices.len() {
                let i = (r + j) % choices.len();
                dev.timing_pad(RENORM_PAD_CYCLES).map_err(e)?;
                let h = Instant::now();
                let t0 = dev.timing_mark().map_err(e)?;
                call(&mut *dev, i)?;
                let t1 = dev.timing_mark().map_err(e)?;
                let host_us = h.elapsed().as_secs_f64() * 1e6;
                host_us_max = host_us_max.max(host_us);
                if let Some(ms) = dev.timing_elapsed_ms(t0, t1).map_err(e)? {
                    times[i].push(ms * 1000.0);
                }
                if pad_ms.is_some_and(|p| host_us > 0.8 * p * 1000.0) {
                    host_bound += 1;
                }
                dev.download(outs[i], &mut buf).map_err(e)?;
                match &first[i] {
                    None => first[i] = Some(buf.clone()),
                    Some(f) if *f != buf => differ[i] += 1,
                    Some(_) => {}
                }
            }
            dev.timing_clear();
        }
        let mut per = serde_json::Map::new();
        for (i, (key, renorm, det)) in choices.iter().enumerate() {
            let mut v = us_stats(&times[i]);
            if v.is_null() {
                v = json!({"n": 0});
            }
            v["renorm"] = json!(renorm.name());
            v["is_deterministic"] = json!(det);
            v["outputs_differ_from_first"] = json!(differ[i]);
            v["first_sha256"] = json!(first[i].as_deref().map(sha256_hex));
            per.insert((*key).into(), v);
        }
        let med = |k: &str| per[k]["median_us"].as_f64();
        let ratio = |x: &str, y: &str| match (med(x), med(y)) {
            (Some(p), Some(q)) if q > 0.0 => json!(p / q),
            _ => Value::Null,
        };
        let ratios = json!({"C_over_A": ratio("C", "A"), "C_over_B": ratio("C", "B"), "B_over_A": ratio("B", "A")});
        out.push(json!({
            "name": name, "rows": rows, "top_k_first": top_k_first, "pad_us": pad_ms.map(|p| p * 1000.0),
            "choices": per, "median_ratio": ratios, "host_queue_us_max": host_us_max,
            "host_bound_calls": if pad_ms.is_some() { json!(host_bound) } else { Value::Null },
        }));
        dev.release_to(mark).map_err(e)?;
    }
    if out.is_empty() {
        return Err("no case to time (none with a top-p below 1, or none of --renorm-cases)".into());
    }
    Ok(json!({"kind": "MIMO26F_RENORM_TIME", "measured": measured, "pad": pad_kind, "pad_cycles": RENORM_PAD_CYCLES,
              "warm": warm, "rounds": rounds, "cases": out}))
}

fn load_test(a: &Args) -> Result<Value, String> {
    let dir = a.kit.as_ref().expect("parsed");
    let kit = Kit::open(dir).map_err(|e| e.to_string())?;
    if kit.stage != a.stage {
        return Err(format!("{}: a {} kit, not an {} kit", dir.display(), kit.stage.name(), a.stage.name()));
    }
    let (opened, symbols) = load_check(&kit).map_err(|e| e.to_string())?;
    let v = json!({"verdict": "LOADED", "self_test": "load", "stage": a.stage.name(), "kit": dir, "libraries": opened.len(),
                   "opened": opened, "symbols": symbols});
    if !a.out.as_os_str().is_empty() {
        std::fs::write(&a.out, format!("{v}\n")).map_err(|e| format!("write {}: {e}", a.out.display()))?;
    }
    Ok(v)
}

/// The rank's synthetic gather input: rank 0 owns 67 rows with zeros of both signs among its values.
fn synthetic(rank: usize, rows: usize) -> Vec<u16> {
    if rank != 0 {
        return vec![0; rows * HIDDEN];
    }
    (0..rows * HIDDEN)
        .map(|i| match i % 7 {
            0 => 0x0000,
            1 => 0x8000,
            _ => f32_to_bf16(((i % 1013) as f32 - 506.0) / 64.0),
        })
        .collect()
}

fn rendezvous_test(a: &Args, rdv: &Rendezvous) -> Result<Value, String> {
    let e = |x: mimo26f_engine::Error| x.to_string();
    let rows = 67;
    let mut dev = FakeDevice::new();
    dev.comm_init(rdv).map_err(e)?;
    let inputs: Vec<Vec<u16>> = (0..WORLD).map(|r| synthetic(r, rows)).collect();
    let input = dev.alloc(rows * HIDDEN * 2).map_err(e)?;
    dev.upload(input, &bf16_bytes(&inputs[a.rank])).map_err(e)?;
    let out = dev.alloc(rows * HIDDEN * 2).map_err(e)?;
    dev.all_reduce(input, out, rows * HIDDEN).map_err(e)?;
    let gathered = dev.read(out, rows * HIDDEN * 2).map_err(e)?;
    let want = bf16_bytes(&two_shot_push_host(&inputs));
    let gather_ok = gathered == want;
    // Combine: every rank contributes its rank-scaled copy of the gathered rows; rank 0 is the only root.
    let mine: Vec<u16> = two_shot_push_host(&inputs).iter().map(|&x| f32_to_bf16(bf16_to_f32(x) * (a.rank + 1) as f32)).collect();
    let src = dev.alloc(rows * HIDDEN * 2).map_err(e)?;
    dev.upload(src, &bf16_bytes(&mine)).map_err(e)?;
    let recv = dev.alloc(rows * HIDDEN * 2).map_err(e)?;
    let mut sizes = [0usize; WORLD];
    sizes[0] = rows;
    dev.reduce_scatterv(src, recv, &sizes, HIDDEN).map_err(e)?;
    let parts: Vec<Vec<u16>> = (0..WORLD)
        .map(|r| two_shot_push_host(&inputs).iter().map(|&x| f32_to_bf16(bf16_to_f32(x) * (r + 1) as f32)).collect())
        .collect();
    let combine_ok = a.rank != 0 || dev.read(recv, rows * HIDDEN * 2).map_err(e)? == bf16_bytes(&ring_reduce_host(&parts, 0));
    // The all-reduce combine of the same partials: rank 0's rows of their 2shot_push sum.
    let mut launches = Vec::new();
    let idle = dev.alloc(256).map_err(e)?;
    let own = ep_combine(&mut dev, &mut launches, Combine::AllReduce, src, &sizes, a.rank, idle).map_err(e)?;
    let combine_all_reduce_ok = a.rank != 0 || dev.read(own, rows * HIDDEN * 2).map_err(e)? == bf16_bytes(&two_shot_push_host(&parts));
    rdv.barrier("selftestdone").map_err(e)?;
    let neg_zero_in = inputs[0].iter().filter(|&&x| x == 0x8000).count();
    let neg_zero_out = two_shot_push_host(&inputs).iter().filter(|&&x| x == 0x8000).count();
    let verdict = if gather_ok && combine_ok && combine_all_reduce_ok { "PASS" } else { "FAIL" };
    let v = json!({"verdict": verdict, "self_test": "rendezvous", "rank": a.rank, "gather_ok": gather_ok,
                   "combine_ok": combine_ok, "combine_all_reduce_ok": combine_all_reduce_ok, "algos": dev.all_reduce_algos,
                   "neg_zero_in": neg_zero_in,
                   "neg_zero_out": neg_zero_out});
    if verdict != "PASS" {
        return Err(v.to_string());
    }
    Ok(v)
}

fn run(a: &Args, phases: &mut serde_json::Map<String, Value>) -> Result<Value, String> {
    let t0 = Instant::now();
    if a.self_test.as_deref() == Some("load") {
        return load_test(a);
    }
    if a.self_test.as_deref() == Some("s5-plan") {
        return s5_plan(a);
    }
    if a.self_test.as_deref() == Some("accept") {
        return accept_test(a);
    }
    if a.self_test.as_deref() == Some("renorm-time") {
        return renorm_time_test(a);
    }
    if a.self_test.as_deref() == Some("stream-sources") {
        let mut roles: Vec<String> = Entry::of_stage(Stage::S3).into_iter().map(|e| e.role()).collect();
        roles.push("tgv".into());
        if a.stage.samples() {
            roles.push("sampler".into());
        }
        let env_alloc: Vec<&String> = roles.iter().filter(|r| env_alloc_role(r)).collect();
        return Ok(json!({"verdict": "DESCRIBED", "self_test": "stream-sources", "roles": stream_sources_json(&roles),
                         "env_alloc_roles": env_alloc, "plan": ENGINE_STREAMS.to_json(), "capture_mode": CAPTURE_MODE_GLOBAL}));
    }
    if a.self_test.as_deref() == Some("moe-call") {
        let mut calls = Vec::new();
        for &m in &a.rows {
            for r in 0..WORLD {
                calls.push(describe_moe_call(m, r).map_err(|e| e.to_string())?);
            }
        }
        return Ok(json!({"verdict": "DESCRIBED", "self_test": "moe-call", "rows": a.rows, "calls": calls}));
    }
    let rdv = Rendezvous::new(a.rdv.as_ref().expect("parsed"), a.rank, WORLD, a.rdv_deadline).map_err(|e| e.to_string())?;
    let fail = |msg: String| {
        rdv.abort(&msg);
        msg
    };
    if a.self_test.as_deref() == Some("rendezvous") {
        return rendezvous_test(a, &rdv).map_err(fail);
    }
    let result = (|| -> Result<Value, String> {
        let path = a.inputs.as_ref().expect("parsed");
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let inputs: Value = serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
        let vin = if a.verify {
            let sha = mimo26f_engine::mimo::num::sha256_hex(text.as_bytes());
            Some(VerifyInputs::parse(&inputs, &sha).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let s4 = if a.stage.samples() && !a.verify { Some(S4Inputs::parse(&inputs).map_err(|e| e.to_string())?) } else { None };
        let s5 = match (&a.workloads, &s4) {
            (Some(p), Some(i)) => Some(S5Workloads::parse(&read_json(p)?, i).map_err(|e| e.to_string())?),
            _ => None,
        };
        let reqs = if s4.is_some() || vin.is_some() { Vec::new() } else { requests(&inputs, &a.rids)? };
        if a.out.join(format!("index-{}.jsonl", std::process::id())).exists() {
            return Err(format!("{} already holds this process's index", a.out.display()));
        }
        let t = Instant::now();
        let v = if a.backend == "device" {
            let dir = a.kit.as_ref().expect("parsed");
            let kit = Kit::open(dir).map_err(|e| e.to_string())?;
            if kit.stage != a.stage {
                return Err(format!("{}: a {} kit, not an {} kit", dir.display(), kit.stage.name(), a.stage.name()));
            }
            if a.verify {
                kit.library(&Entry::RopeScaleStore.role()).map_err(|x| format!("{}: the verify path needs the fused store: {x}", dir.display()))?;
            }
            let dev = CudaDevice::open(&kit, a.rank as i32).map_err(|e| e.to_string())?;
            phases.insert("open_s".into(), json!(secs(t)));
            rdv.barrier("opened").map_err(|e| e.to_string())?;
            match &vin {
                Some(v) => drive_verify(a, dev, &rdv, v, phases)?,
                None => drive(a, dev, &rdv, &reqs, s4.as_ref(), s5.as_ref(), phases)?,
            }
        } else {
            phases.insert("open_s".into(), json!(secs(t)));
            rdv.barrier("opened").map_err(|e| e.to_string())?;
            let mut dev = FakeDevice::with_virtual_weights();
            dev.log_calls = a.call_log.is_some();
            dev.set_stream_plan(a.stream_plan);
            dev.symmetric = a.stage.samples();
            match &vin {
                Some(v) => drive_verify(a, dev, &rdv, v, phases)?,
                None => drive(a, dev, &rdv, &reqs, s4.as_ref(), s5.as_ref(), phases)?,
            }
        };
        Ok(v)
    })();
    phases.insert("total_s".into(), json!(secs(t0)));
    result.map_err(fail)
}

fn main() -> ExitCode {
    let a = match parse() {
        Ok(a) => a,
        Err(e) => return usage(&e),
    };
    let mut phases = serde_json::Map::new();
    let r = run(&a, &mut phases);
    let base = json!({"rank": a.rank, "backend": a.backend, "pid": std::process::id(), "phases": phases});
    match r {
        Ok(mut v) => {
            for (k, x) in base.as_object().expect("object") {
                v[k] = x.clone();
            }
            report(&a, &v);
            ExitCode::SUCCESS
        }
        Err(e) => {
            let detail: Value = serde_json::from_str(&e).unwrap_or(json!(e));
            let refused = a.backend == "device" || a.self_test.as_deref() == Some("load");
            let mut v = json!({"verdict": if refused { "REFUSED" } else { "FAILED" }, "error": detail});
            for (k, x) in base.as_object().expect("object") {
                v[k] = x.clone();
            }
            report(&a, &v);
            ExitCode::from(3)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimo26f_engine::mimo::device::accept::{CHAIN, TOP_K_ALL};
    use mimo26f_engine::mimo::num::sha256_hex;

    /// A MIMO26F_P5D_ACCEPT_CASES file of one request per case (temperature, top-k, top-p; none: greedy), with
    /// its logits, in a new directory under the temporary directory.
    fn cases_file(tag: &str, cases: &[(&str, Option<(f32, i32, f32)>)]) -> (Value, PathBuf) {
        let dir = std::env::temp_dir().join(format!("mimo26f-s2-renorm-time-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut list = Vec::new();
        for (i, (name, samp)) in cases.iter().enumerate() {
            let logits: Vec<u8> = (0..CHAIN * VOCAB).flat_map(|j| (((j * 7919 + i * 31) % 1009) as f32 / 97.0).to_le_bytes()).collect();
            let file = format!("{name}.f32");
            std::fs::write(dir.join(&file), &logits).unwrap();
            let coins = vec![0.5f32; CHAIN];
            let sampling = samp.map_or(Value::Null, |(t, k, p)| json!({"temperature": t, "top_k": k, "top_p": p, "coins": coins, "final_coin": 0.5}));
            list.push(json!({"name": name, "logits": file, "logits_sha256": sha256_hex(&logits), "candidates": [[1, 2, 3, 4]], "sampling": [sampling]}));
        }
        (json!({"kind": "MIMO26F_P5D_ACCEPT_CASES", "vocab": VOCAB, "cases": list}), dir)
    }

    fn fake() -> FakeDevice {
        let mut dev = FakeDevice::new();
        dev.symmetric = true;
        dev
    }

    #[test]
    fn renorm_time_runs_the_three_choices_on_the_cases_with_a_top_p() {
        let (cases, dir) = cases_file("all", &[("greedy", None), ("nucleus", Some((0.8, TOP_K_ALL, 0.9))), ("top-k", Some((1.0, 20, 0.7))), ("no-top-p", Some((1.0, TOP_K_ALL, 1.0)))]);
        let mut dev = fake();
        let v = renorm_time_cases(&mut dev, &cases, &dir, &[], 1, 2).unwrap();
        assert_eq!(v["kind"], "MIMO26F_RENORM_TIME");
        assert_eq!((v["measured"].as_bool(), v["pad"].as_str(), v["warm"].as_u64(), v["rounds"].as_u64()), (Some(false), Some("none"), Some(1), Some(2)));
        let got = v["cases"].as_array().unwrap();
        let names: Vec<&str> = got.iter().map(|c| c["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["nucleus", "top-k"], "only the cases with a top-p below 1, by default");
        assert_eq!(got.iter().map(|c| c["top_k_first"].as_bool().unwrap()).collect::<Vec<_>>(), [false, true]);
        for c in got {
            assert_eq!(c["rows"], CHAIN);
            assert!(c["pad_us"].is_null() && c["host_bound_calls"].is_null() && c["median_ratio"]["C_over_A"].is_null(), "{c}");
            let ch = &c["choices"];
            for (k, renorm, det) in [("A", "crate", Value::Null), ("B", "competitor", json!(false)), ("C", "top-p-competitor-det", json!(true))] {
                assert_eq!((ch[k]["renorm"].as_str(), &ch[k]["is_deterministic"]), (Some(renorm), &det), "{k}");
                assert_eq!((ch[k]["n"].as_u64(), ch[k]["outputs_differ_from_first"].as_u64()), (Some(0), Some(0)), "{k}: the fake times nothing");
            }
            // The fake emulates the competitor's call with the host reference the crate's choice runs.
            assert!(ch["A"]["first_sha256"].is_string());
            assert_eq!(ch["A"]["first_sha256"], ch["B"]["first_sha256"]);
            assert_eq!(ch["A"]["first_sha256"], ch["C"]["first_sha256"]);
        }
        // Two cases, one warm-up and two rounds: three calls of B and three of C each.
        let fi = Entry::FiTopPRenorm.role();
        assert_eq!(dev.calls.iter().filter(|(r, _)| *r == fi).count(), 2 * 3 * 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn renorm_time_takes_the_named_cases_and_refuses_an_empty_selection() {
        let (cases, dir) = cases_file("named", &[("nucleus", Some((0.8, TOP_K_ALL, 0.9))), ("top-k", Some((1.0, 20, 0.7)))]);
        let v = renorm_time_cases(&mut fake(), &cases, &dir, &["top-k".to_string()], 1, 1).unwrap();
        assert_eq!(v["cases"].as_array().map(|c| c.iter().map(|x| x["name"].clone()).collect::<Vec<_>>()), Some(vec![json!("top-k")]));
        let e = renorm_time_cases(&mut fake(), &cases, &dir, &["missing".to_string()], 1, 1).unwrap_err();
        assert!(e.contains("no case to time"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
