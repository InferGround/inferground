//! One rank of the mxh3 video server (moved from the `s4b_serve` bench binary, which now calls
//! [`rank`] through `mxh3_engine::serve::rank_from_args`). [`run`] is the library entry used by
//! [`super::run_rank`]. The design notes of the original binary follow.
//!
//! R1 S4b: the resident mxh3 `/v1/videos` server, 8 processes (one per rank, Ulysses 8), the request
//! path of SGLang 0.5.23 end to end:
//!   rank 0   HTTP (POST /v1/videos -> job object, GET /v1/videos (list), GET / DELETE /v1/videos/{id},
//!            GET /v1/videos/{id}/content[?variant=i], /health), the job store, and the control channel (a
//!            local unix socket) to ranks 1..7
//!   per job (R3 G3: n outputs, 1..=10, SGLang's count and seeds; rank 0 runs them one after the other, each
//!   output a whole request with seed = seeds[i], written to <id>.mp4 when n = 1, else <id>_<i>.mp4),
//!   per output, every rank:
//!     prep     tokenize, resolve the geometry, packed / local layout, CPU noise, sigmas, timestep plan
//!              (sgl_prep, gated bitwise in S4a)
//!     cache    the text encoder's conditioning cache (sgl_serve: SGLang's key fields, per-rank LRU of
//!              pinned host values, hit flag MIN-reduced over the ranks like SGLang's CPU group); a hit
//!              copies the value to the device; a miss runs the text encoder on every rank (S4c,
//!              sgl_encoder: Qwen3-VL text model, 50 layers, TP 8) and snapshots its output into pinned
//!              host memory for the cache, as `_CacheEntry.snapshot` does, logged ENCODED
//!     refine   condition_proj + token refiner + final norm into the loop's prompt rows (S4a)
//!     rope     the rank's RoPE table from the prepared fp32 positions (S4a)
//!     loop     the 50-step denoise loop (S3a), then decode + MP4 (S3b-3; rank 0 encodes)
//!   rank 0   container check of the MP4 (`_probe_minimax_h3_output_fields`), job -> completed
//! At start each rank binds itself to its GPU's NUMA node as SGLang's GPU workers do (sgl_numa, logged
//! NUMA_BIND; IG_MXH3_NUMA_BIND=0 turns it off like SGLANG_AUTO_NUMA_BIND=0).
//! After loading, each rank runs one loop step on the open-time state (R2 C5: NCCL peer connections, cuDNN
//! SDPA plans; logged WARMUP; IG_MXH3_WARMUP=0 turns it off). Outputs are unaffected (inputs and working rows
//! are rewritten per request).
//! Serves t2va at the request's resolution and duration (R3 G1) and prompt length (R3-1 varlen): aspect ratio
//! one of SGLang's six or `auto` (16:9), short_edge >= 240, duration 4..15 s, 1..=512 prompt tokens. Every
//! request runs eagerly at its own shape (packed seq = text + media rows aligned up to 64, rows = seq / 8;
//! the video tiling, the tile batches and the audio-VAE plans of its canvas and length) on buffers sized for
//! the largest accepted shape (1024x1024, 15 s, 512 tokens), as SGLang runs each request at its own shape.
//! A shape is served only when every device-side specialization it selects has bitwise evidence
//! (sgl_serve::shape_has_evidence); anything else gets HTTP 400 ({"detail": ...}, SGLang's envelope), as do
//! SGLang's own validation errors (verbatim, sgl_serve::parse_video_request) and prompts over 512 tokens.
//! With IG_MXH3_MXFP8=1 a request whose block row count has no vendored mxfp8 specialization also gets
//! HTTP 400 (no silent fallback). --open-prompt only sets the warm-up request (R1: "a cat", 16:9, 5 s).
//! R3 G4: the job record has SGLang's fields (VideoResponse); progress is SGLang's (each output's completed
//! fraction of its denoising steps, averaged, the first step makes the job in_progress, at most 99 until
//! completed), read from one event per loop step that the HTTP threads query (the loop never waits on them);
//! the list follows VIDEO_STORE.list_page; DELETE pops the record like SGLang, and a deleted job that has not
//! started is not run (SGLang runs it). inference_time_s is rank 0's job time, peak_memory_mb rank 0's peak
//! device memory in use (cudaMemGetInfo after each output, MiB). --served-model-name (default
//! MiniMaxAI/MiniMax-H3) is the record's `model` unless the request gives one.
//! R3 G6: output_quality / output_compression / x264_preset set x264's crf and preset as SGLang does;
//! output_compression outside 10..=100 gets HTTP 400 (SGLang fails such a job after generating it).
//!
//! R3 G8a: `IG_MXH3_DIT=ref2va` (with --model <Ref2VA dir>, IG_MXH3_PILLOW_LIBS and IG_MXH3_REF2VA_WORKDIR) is
//! SGLang's `--model-variant ref2va` server: only the Ref2VA DiT is loaded and only ref2va is served (SGLang's
//! pre-queue at POST, `sgl_ref2va_host::prepare_host` on every rank from the run line rank 0 sends, the vision tower
//! for the image and video calls, the text encoder up to 170,000 rows, the video VAE encoder for key frames,
//! reference images and reference videos, the audio VAE encoder on rank 0 with the rows all-gathered to every
//! rank, the ref2va denoise loop up to seq 537,280); t2va / fl2va are accepted at POST and fail in the job with
//! SGLang's partition admission error, as `MiniMaxH3PartitionAdmissionStage` fails them.
//!
//! Usage (one process per rank, MXH3_NCCL_ID_FILE set):
//!   s4b_serve --rank R --world 8 --device D --model <FL2VA dir> --ffmpeg BIN
//!             --open-prompt TEXT --ctl <socket path> --out <new dir> [--port P]
//!             [--verify-stats <S3b cases stats.bin>] [--served-model-name NAME]
//!             [--ttl-s S --max-bytes B --queue-limit N]   (rank 0, all three: the product job store of
//!             super::jobs in --out, which may then exist and is reloaded; without them --out must be new and
//!             records stay in memory like SGLang's)
//!   CPU rehearsal: add --dry-device <mp4> with CUDA_VISIBLE_DEVICES empty. Nothing touches a device; each
//!   job runs the host part (prep, cache, control round trips; a miss stores zeros) and rank 0 copies <mp4> as the
//!   output, so the HTTP, control, cache and container-check paths run end to end. Logged DRY_DEVICE.
//!   IG_MXH3_DRY_OUTPUT_MS=<ms> (dry rehearsal only) makes rank 0 hold each output that long first.
//!   Fake-device rehearsal (G2b): --fake-device on in a no-CUDA build with CUDA_VISIBLE_DEVICES empty runs the whole
//!   device path on mxh3_kernels::fake (sizes / views / ranges checked, values not, weight bytes not read); each
//!   output logs FAKE_RUN with the fake device's counters.
//! English-only code.
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::{mpsc, Arc, Mutex};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use crate::sgl_loop::device::Loop;
    use crate::sgl_prep::{prepare, tokenize, Prepared, Request};
    use crate::sgl_r1::device::{ptr, upload};
    use crate::sgl_r1::{Checkpoint, H};
    use crate::sgl_encoder::device::Encoder;
    use crate::sgl_encoder::LAYERS;
    use crate::sgl_refiner::device::Refiner;
    use crate::sgl_prep::Geometry;
    use crate::sgl_serve::device::Decoder;
    use crate::sgl_loop::device::StepEvents;
    use crate::sgl_serve::{
        cache_key, check_output, format_seconds, list_params, parse_video_job, query_get,
        query_pairs, shape_has_evidence, shape_has_evidence_for, uuid4, Lru, CACHE_MAX_BYTES,
        CACHE_MAX_ENTRIES, HIDDEN, MAX_TEXT,
    };
    use crate::sgl_decode::Encode;
    use crate::sgl_front::{admit_video_post, canvas_geometry, job_failure_message, read_keyframe_memfd,
                                 reload_keyframes, Admitted, FrontDoor, KeyframeMemfd, PostError};
    use crate::sgl_fl2va::{prepare_host, Fl2vaHost, KeyframeSet};
    use crate::sgl_ref2va_host::{Ref2vaHost, Ref2vaRun};
    use crate::sgl_reserve::{DitModel, Task};
    use crate::sgl_encoder::{token_runs, IMAGE_TOKEN_ID};
    use crate::sgl_image::Libs;
    use mxh3_kernels::ops::DeviceBuf;
    use mxh3_kernels::sgl::{aten, rt};

    const NF: usize = 16; // rope inv_freq length

    /// G2b: `IG_MXH3_FL2VA=0` serves t2va only (no vision tower / VAE encoder loaded, t2va-sized text buffers);
    /// default on. Every rank reads the same environment.
    const ENV_FL2VA: &str = "IG_MXH3_FL2VA";

    /// G8a: `IG_MXH3_DIT=ref2va` loads the Ref2VA DiT and serves ref2va only (SGLang's ref2va partition); unset or
    /// `fl2va`: the FL2VA DiT (t2va + fl2va). Every rank reads the same environment.
    const ENV_DIT: &str = "IG_MXH3_DIT";
    /// G8a: the scratch-arena phases of a Ref2VA request (ops::scratch)
    const SCRATCH_ENCODE: usize = 0;
    const SCRATCH_REFINE: usize = 1;

    /// G8b: `IG_MXH3_DIT=combined` serves t2va, fl2va and ref2va with both DiTs: FL2VA's leaves the device while
    /// ref2va runs (the R state) and comes back from a page-locked host copy (the F state). The Ref2VA partition
    /// directory (its `transformer`; every other component is FL2VA's) is `IG_MXH3_REF2VA_MODEL`.
    const ENV_REF2VA_MODEL: &str = "IG_MXH3_REF2VA_MODEL";
    /// G8b: `IG_MXH3_SWAP_VERIFY=full` checks every byte of the restored FL2VA DiT after each swap-in (SHA-256
    /// against the value at load); default: sampled windows of every rank's shard.
    const ENV_SWAP_VERIFY: &str = "IG_MXH3_SWAP_VERIFY";
    /// G8b: how long (ms) a combined server idle in R waits for another job before it swaps back to F (default
    /// 1000). A job arriving within it runs at once (a ref2va in R; a t2va / fl2va pays the whole swap-back); 0 = swap back at
    /// once. Device memory stays booked as R during the wait (the F-state margin is unchanged).
    const ENV_SWAP_IDLE_MS: &str = "IG_MXH3_SWAP_IDLE_MS";
    /// G8b: the slab regions of the two DiTs (weights and refiner, one allocation each)
    const SLAB_FL2VA: usize = mxh3_kernels::ops::scratch::SLAB0;
    const SLAB_REF2VA: usize = mxh3_kernels::ops::scratch::SLAB0 + 1;

    /// G8b: a combined server's device layout. F: both DiTs resident, encoders / refiner / loop buffers at the
    /// t2va / fl2va capacity, no scratch arena. R (every ref2va): FL2VA's DiT evicted, the encoders / refiner /
    /// loop buffers at ref2va's capacity, the arena committed, rank 0's audio encoder loaded.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum State {
        F,
        R,
    }

    impl State {
        fn name(self) -> &'static str {
            match self {
                State::F => "F",
                State::R => "R",
            }
        }

        fn parse(s: &str) -> Result<State, String> {
            match s {
                "F" => Ok(State::F),
                "R" => Ok(State::R),
                _ => Err(format!("bad state {s:?}")),
            }
        }

        fn index(self) -> usize {
            self as usize
        }
    }

    /// `MiniMaxH3ReleaseMetadata.canonical_task` of a task outside the ref2va partition (release_metadata.py),
    /// raised by `MiniMaxH3PartitionAdmissionStage` in the worker (the job fails with it).
    fn partition_error(task: &str) -> String {
        format!("task '{task}' is not served by MiniMax H3 partition 'ref2va'; supported tasks: ['ref2va']")
    }

    /// The ref2va part of a control `run` line (None for other tasks).
    fn ref2va_run_of(v: &serde_json::Value) -> Result<Option<Ref2vaRun>, String> {
        v.get("ref2va").map(Ref2vaRun::from_value).transpose()
    }

    /// G2b: what rank 0 hands every rank for an fl2va output: the canvas it resolved at POST and the key-frame
    /// files as the job reads them (`reload_keyframes`), in request order.
    struct Fl2vaRun {
        canvas: (i64, i64),
        files: Vec<Vec<u8>>,
    }

    /// The fl2va part of a control `run` line (None for t2va).
    fn fl2va_run_of(v: &serde_json::Value) -> Result<Option<Fl2vaRun>, String> {
        let Some(c) = v.get("canvas") else {
            return Ok(None);
        };
        let canvas = (c[0].as_i64().ok_or("bad canvas")?, c[1].as_i64().ok_or("bad canvas")?);
        // R4 E2: the bytes come from rank 0's memfd, not from the line
        let files = read_keyframe_memfd(v.get("keyframes_memfd").ok_or("fl2va run line without key frames")?)?;
        Ok(Some(Fl2vaRun { canvas, files }))
    }

    /// The vision patch-embed conv plan for `patches` and the SDPA plan name for (b, l), from the ledger
    /// (`sgl_vision_plans.txt`); POST admitted only shapes that have both.
    fn vision_ledger(patches: usize, b: usize, l: usize)
        -> Result<(crate::sgl_vision::device::ConvPlan, String), String> {
        let p = crate::sgl_vision::vision_plans()?;
        let (engine, knobs, _) = p.conv.get(&patches).ok_or(format!("no vision conv plan for {patches} patches"))?;
        let (sdpa, _) = p.sdpa.get(&(b, l)).ok_or(format!("no vision attention plan for {b} x {l} patches"))?;
        Ok((crate::sgl_vision::device::ConvPlan { engine: *engine, knobs: knobs.clone() }, sdpa.clone()))
    }

    fn ms(t: Instant) -> f64 {
        t.elapsed().as_secs_f64() * 1e3
    }

    fn now_s() -> u64 {
        SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
    }

    /// latents_mean / latents_std of video_vae (24) and audio_vae (32) from their config.json, as the
    /// pipeline builds them (`torch.as_tensor(list, float32)`: Python float -> f32, round to nearest).
    fn vae_stats(model: &Path) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        for (vae, ch) in [("video_vae", 24usize), ("audio_vae", 32)] {
            let path = model.join(vae).join("config.json");
            let raw = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            for key in ["latents_mean", "latents_std"] {
                let vals = extract_floats(&raw, key)?;
                if vals.len() != ch {
                    return Err(format!("{}: {key} has {} values, want {ch}", path.display(), vals.len()));
                }
                out.extend(vals.iter().flat_map(|v| (*v as f32).to_le_bytes()));
            }
        }
        Ok(out)
    }

    /// The numbers of a flat JSON float array, parsed with Rust's correctly rounded `f64` parser (the
    /// same value Python's `json` gives).
    fn extract_floats(raw: &str, key: &str) -> Result<Vec<f64>, String> {
        let pat = format!("\"{key}\"");
        let at = raw.find(&pat).ok_or(format!("no {key}"))? + pat.len();
        let open = at + raw[at..].find('[').ok_or(format!("{key}: no ["))?;
        let close = open + raw[open..].find(']').ok_or(format!("{key}: no ]"))?;
        raw[open + 1..close].split(',').map(|s| s.trim().parse::<f64>().map_err(|e| format!("{key}: {e}"))).collect()
    }

    /// A job: SGLang's VideoResponse fields (the record), plus what rank 0 runs and its progress state.
    #[derive(Clone)]
    struct Job {
        /// submission order (VIDEO_STORE keeps insertion order; its list sort is stable)
        seq: u64,
        id: String,
        model: String,
        status: String,
        progress: u32,
        created_at: u64,
        size: String,
        seconds: String,
        quality: String,
        url: Option<String>,
        urls: Option<Vec<Option<String>>>,
        completed_at: Option<u64>,
        error: Option<String>,
        file_path: Option<String>,
        file_paths: Option<Vec<String>>,
        num_outputs: Option<usize>,
        peak_memory_mb: Option<f64>,
        inference_time_s: Option<f64>,
        // not in the record
        /// the output files, one per output (`<id>.mp4` when n = 1, else `<id>_<i>.mp4`)
        outputs: Vec<String>,
        body: Vec<u8>,
        /// G2b: an fl2va job's admission (resolved canvas, key frames as validated at POST)
        fl2va: Option<Arc<Admitted>>,
        /// G8a: a ref2va job's admission (the pre-queue: conditions, probes, material copies, canvas)
        ref2va: Option<Arc<Admitted>>,
        /// G8a (ref2va server): a t2va / fl2va job fails in the worker with this error
        partition_refusal: Option<String>,
        /// outputs finished, and whether output `done_outputs` is running (its steps are the loop's events)
        done_outputs: usize,
        running: bool,
        /// when the job completed or failed (its TTL runs from here; the product store only)
        finished_at: Option<u64>,
        /// admission time, for the latency metrics
        t_admit: Instant,
        /// the job loop took it (a DELETE from here on aborts it there; before, the loop just skips it)
        started: bool,
    }

    impl Job {
        fn value(&self) -> serde_json::Value {
            serde_json::json!({
                "id": self.id, "object": "video", "model": self.model, "status": self.status,
                "progress": self.progress, "created_at": self.created_at, "size": self.size,
                "seconds": self.seconds, "quality": self.quality, "url": self.url, "urls": self.urls,
                "remixed_from_video_id": null, "completed_at": self.completed_at,
                "expires_at": job_store().and_then(|l| super::jobs::expires_at(self.finished_at, l.ttl_s)),
                "error": self.error.as_ref().map(|e| serde_json::json!({ "message": e })),
                "file_path": self.file_path, "file_paths": self.file_paths, "num_outputs": self.num_outputs,
                "peak_memory_mb": self.peak_memory_mb, "inference_time_s": self.inference_time_s,
                "revised_prompt": null, "action": null, "lidar": null,
            })
        }
        fn json(&self) -> Vec<u8> {
            serde_json::to_vec(&self.value()).unwrap()
        }
    }

    type Store = Arc<Mutex<HashMap<String, Job>>>;

    /// The product job store, set once on rank 0 from `--ttl-s` / `--max-bytes` / `--queue-limit` (super::jobs).
    /// None (no flags: the bench server) keeps SGLang's behaviour: records in memory only, no limits.
    static JOB_STORE: std::sync::OnceLock<Option<super::jobs::Limits>> = std::sync::OnceLock::new();

    fn job_store() -> Option<&'static super::jobs::Limits> {
        JOB_STORE.get().and_then(|l| l.as_ref())
    }

    /// Writes the job's record next to its outputs (product store only).
    fn persist(j: &Job) {
        if let Some(l) = job_store() {
            persist_to(&l.dir, j);
        }
    }

    fn persist_to(dir: &Path, j: &Job) {
        let s = super::jobs::Saved { record: j.value(), seq: j.seq, outputs: j.outputs.clone(), finished_at: j.finished_at };
        if let Err(e) = super::jobs::save(dir, &s) {
            println!("JOB_STORE write id={} error={e}", j.id);
        }
    }

    /// The service's stop flag (set by the launcher's SIGTERM / SIGINT), and rank 0's live job store, for the stop.
    static STOP: std::sync::OnceLock<super::Shutdown> = std::sync::OnceLock::new();
    static LIVE_STORE: std::sync::OnceLock<Store> = std::sync::OnceLock::new();

    /// The server is going down: a stop signal came, or a rank is gone (the launcher then stops every rank).
    fn stopping() -> bool {
        STOP.get().is_some_and(|s| s.is_triggered()) || backend_failure().is_some()
    }

    /// Records a job as failed with `error`. Once the server is stopping, every failure is
    /// [`super::jobs::RESTART_ERROR`]: the errors of a stop (a rank closing its control channel, CUDA shutting
    /// down under a running kernel) are not the job's and are not shown to the client.
    fn record_failure(j: &mut Job, error: String, stopping: bool, now: u64) {
        j.status = "failed".into();
        j.error = Some(if stopping { super::jobs::RESTART_ERROR.into() } else { error });
        j.url = None;
        j.urls = None;
        j.file_path = None;
        j.file_paths = None;
        j.num_outputs = None;
        j.running = false;
        j.finished_at = Some(now);
    }

    /// At the stop, on rank 0: marks the store as stopping and records every job that has not finished (queued or
    /// running) as failed with the restart error. A job that still completes before the process ends keeps its
    /// completion; a worker error that comes later is recorded as the restart error ([`record_failure`]).
    fn cut_unfinished(jobs: &mut HashMap<String, Job>, now: u64) -> Vec<String> {
        let mut cut = Vec::new();
        for j in jobs.values_mut().filter(|j| j.status != "completed" && j.status != "failed") {
            record_failure(j, String::new(), true, now);
            cut.push(j.id.clone());
        }
        cut
    }

    fn cut_on_stop() {
        let (Some(l), Some(store)) = (job_store(), LIVE_STORE.get()) else { return };
        let now = now_s();
        super::jobs::shutdown_begun(&l.dir, now);
        // the job loop may hold the lock for a moment; the launcher's SIGKILL comes 2 s after its SIGTERM
        let t0 = Instant::now();
        let mut st = loop {
            match store.try_lock() {
                Ok(g) => break g,
                Err(std::sync::TryLockError::Poisoned(p)) => break p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) if t0.elapsed() < Duration::from_millis(1000) => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    println!("JOB_STORE stop: store busy, unfinished jobs are fixed up at the next start");
                    return;
                }
            }
        };
        let cut = cut_unfinished(&mut st, now);
        for id in &cut {
            persist_to(&l.dir, &st[id]);
        }
        println!("JOB_STORE stop: {} unfinished job(s) recorded as restarted", cut.len());
    }

    /// A finished job reloaded at start (it never runs again: no body, no admission).
    fn job_of_saved(s: super::jobs::Saved) -> Job {
        let r = &s.record;
        let st = |k: &str| r.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        let u = |k: &str| r.get(k).and_then(|v| v.as_u64());
        let f = |k: &str| r.get(k).and_then(|v| v.as_f64());
        Job {
            seq: s.seq, id: st("id"), model: st("model"), status: st("status"),
            progress: u("progress").unwrap_or(0) as u32, created_at: u("created_at").unwrap_or(0),
            size: st("size"), seconds: st("seconds"), quality: st("quality"),
            url: r.get("url").and_then(|v| v.as_str()).map(String::from),
            urls: r.get("urls").and_then(|v| serde_json::from_value(v.clone()).ok()),
            completed_at: u("completed_at"),
            error: r.get("error").and_then(|e| e.get("message")).and_then(|m| m.as_str()).map(String::from),
            file_path: r.get("file_path").and_then(|v| v.as_str()).map(String::from),
            file_paths: r.get("file_paths").and_then(|v| serde_json::from_value(v.clone()).ok()),
            num_outputs: u("num_outputs").map(|n| n as usize),
            peak_memory_mb: f("peak_memory_mb"), inference_time_s: f("inference_time_s"),
            outputs: s.outputs, body: Vec::new(), fl2va: None, ref2va: None, partition_refusal: None,
            done_outputs: 0, running: false, finished_at: s.finished_at, t_admit: Instant::now(), started: false,
        }
    }

    /// Reloads the product store into `store` and starts its sweeper (expired jobs, then the oldest past
    /// max_bytes, once a minute).
    fn open_job_store(store: &Store) {
        let Some(l) = job_store() else { return };
        let (saved, bad) = super::jobs::load(&l.dir, now_s());
        for b in &bad {
            println!("JOB_STORE unreadable record {b} (left in place)");
        }
        let mut next = 0;
        let mut st = store.lock().unwrap();
        for s in saved {
            next = next.max(s.seq + 1);
            let j = job_of_saved(s);
            st.insert(j.id.clone(), j);
        }
        println!("JOB_STORE dir={} reloaded={} ttl_s={} max_bytes={} queue_limit={}", l.dir.display(), st.len(),
                 l.ttl_s, l.max_bytes, l.queue_limit);
        drop(st);
        NEXT_SEQ.fetch_max(next, std::sync::atomic::Ordering::SeqCst);
        let store = store.clone();
        std::thread::spawn(move || loop {
            sweep_job_store(&store, l, now_s());
            std::thread::sleep(Duration::from_secs(60));
        });
    }

    fn sweep_job_store(store: &Store, l: &super::jobs::Limits, now: u64) {
        let mut st = store.lock().unwrap();
        let finished: Vec<super::jobs::Finished> = st.values()
            .filter_map(|j| j.finished_at.map(|t| super::jobs::Finished {
                id: j.id.clone(), finished_at: t, bytes: super::jobs::bytes_of(&j.outputs) }))
            .collect();
        for (id, reason) in super::jobs::sweep_plan(now, l.ttl_s, l.max_bytes, &finished) {
            if let Some(j) = st.remove(&id) {
                let freed = super::jobs::remove(&l.dir, &id, &j.outputs);
                metrics().inc("inferground:mxh3_jobs_swept_total", &[("reason", reason)], 1.0);
                println!("JOB_STORE removed id={id} bytes={freed} reason={reason}");
            }
        }
    }

    /// R3 G4: where the HTTP threads read the running output's denoising progress (None in a dry rehearsal).
    /// G8b P1a diagnosis: `IG_MXH3_CACHE_TRACE` (1 / sync, `sgl_vae_enc::cache_trace_mode`) prints
    /// `CACHE_TRACE rank= job= phase= ms=` for each phase of the cache segment (wall time since the previous mark;
    /// with sync the device stream is drained first, attribution only). Off: nothing printed, no sync.
    struct CacheTrace {
        mode: u8,
        t: Instant,
    }

    impl CacheTrace {
        fn new() -> Self {
            CacheTrace { mode: crate::sgl_vae_enc::cache_trace_mode(), t: Instant::now() }
        }
        fn on(&self) -> bool {
            self.mode > 0
        }
        fn sync(&self) -> bool {
            self.mode == 2
        }
        fn mark(&mut self, rank: usize, job: &str, phase: &str) {
            if self.mode > 0 {
                println!("CACHE_TRACE rank={rank} job={job} phase={phase} ms={:.1}", self.t.elapsed().as_secs_f64() * 1e3);
                self.t = Instant::now();
            }
        }
    }

    struct Progress {
        steps: Option<Arc<StepEvents>>,
        device: i32,
    }

    /// SGLang's progress (video_progress.py) of a queued / running job, brought up to date: each output's
    /// completed fraction of its denoising steps, averaged over the outputs; the first report (a completed
    /// step) makes the job in_progress; progress only increases and stays at most 99 until completed.
    fn refresh(j: &mut Job, prog: &Progress) {
        if j.status != "queued" && j.status != "in_progress" {
            return;
        }
        let mut done = j.done_outputs as f64;
        let mut reported = j.done_outputs > 0;
        if j.running {
            if let Some(st) = &prog.steps {
                if rt::set_device(prog.device).is_ok() {
                    if let Ok((c, t)) = st.done() {
                        if t > 0 && c > 0 {
                            done += c.min(t) as f64 / t as f64;
                            reported = true;
                        }
                    }
                }
            }
        }
        if reported {
            j.status = "in_progress".into();
            let n = j.outputs.len().max(1) as f64;
            let p = (100.0 * done / n) as u32;
            j.progress = j.progress.max(p.min(99));
        }
    }

    static NEXT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// What the server serves; POST rejects anything else.
    struct Served {
        /// the record's `model` when the request gives none (SGLang's served_model_name)
        served_model_name: String,
        /// G2b: SGLang's POST surface (media sources, switches, the resident reservation)
        front: FrontDoor,
        /// G2b: whether the pipeline serves fl2va, and the most text rows (prompt + key-frame presentation) it holds
        fl2va: bool,
        text_cap: usize,
        /// G8a: the Ref2VA server (ref2va only)
        ref2va: bool,
        /// G8b: the combined server (t2va / fl2va in F, ref2va in R)
        combined: bool,
        /// the largest packed sequence the device buffers hold (largest accepted shape, 512 tokens)
        seq_cap: usize,
        world: usize,
        mxfp8: bool,
        /// IG_MXH3_FP8_ATTN (R2 experiment switch, default off)
        fp8_attn: bool,
        /// the model root (SGLang's model_path), for the discovery routes
        model_path: String,
    }

    /// SGLang's names for this pipeline in the discovery routes (MiniMaxH3PipelineConfig: TI2V, video output).
    const PIPELINE_NAME: &str = "MiniMaxH3Pipeline";
    const TASK_TYPE: &str = "TI2V";

    fn dit_precision(s: &Served) -> &'static str {
        if s.mxfp8 { "mxfp8" } else { "bf16" }
    }

    /// `DiffusionModelCard` of /v1/models (created: when the server started; owned_by names this server).
    fn model_card(s: &Served) -> serde_json::Value {
        serde_json::json!({
            "id": s.served_model_name, "object": "model", "created": started_at(), "owned_by": "inferground",
            "root": s.served_model_name, "parent": null, "max_model_len": null, "num_gpus": s.world,
            "task_type": TASK_TYPE, "supported_task_types": [TASK_TYPE], "dit_precision": dit_precision(s),
            "vae_precision": "fp32", "pipeline_name": PIPELINE_NAME, "pipeline_class": PIPELINE_NAME,
        })
    }

    static STARTED_AT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

    fn started_at() -> u64 {
        *STARTED_AT.get_or_init(now_s)
    }

    /// Set when the backend can no longer run jobs (a rank failed): /health turns 503 unhealthy and every POST
    /// gets 503 `{"error": ...}`, as SGLang's backend monitor does; GETs keep working.
    static BACKEND_FAILURE: std::sync::OnceLock<String> = std::sync::OnceLock::new();

    fn backend_failure() -> Option<&'static str> {
        BACKEND_FAILURE.get().map(String::as_str)
    }

    // ---- DELETE of an unfinished job (a difference from SGLang, whose DELETE only drops the record)

    /// Running jobs a DELETE asked to stop; the job loop stops them at the next point every rank agrees on:
    /// before an output (phase queue / encode), or at a gate of the denoise loop (phase denoise).
    static ABORTING: std::sync::OnceLock<Mutex<std::collections::HashSet<String>>> = std::sync::OnceLock::new();
    const ABORT_PREFIX: &str = "job aborted by DELETE in phase ";

    fn aborting() -> std::sync::MutexGuard<'static, std::collections::HashSet<String>> {
        ABORTING.get_or_init(Default::default).lock().unwrap()
    }

    fn abort_requested(id: &str) -> bool {
        aborting().contains(id)
    }

    fn aborted(phase: &str) -> String {
        format!("{ABORT_PREFIX}{phase}")
    }

    /// Denoise steps between abort gates (IG_MXH3_ABORT_GATE_STEPS, set alike on every rank by the launcher;
    /// unset or 0: no gate, the loop is enqueued whole as in the bench server).
    fn abort_gate_steps() -> usize {
        std::env::var("IG_MXH3_ABORT_GATE_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    }

    /// One abort gate of the denoise loop: rank 0 says go / stop, ranks 1..7 follow.
    fn abort_gate(link: &mut Link, job: &str) -> Result<bool, String> {
        match link {
            Link::Lead(p) => {
                let stop = abort_requested(job);
                p.send_all(if stop { "gate stop" } else { "gate go" })?;
                Ok(!stop)
            }
            Link::Rank(c) => match c.recv()?.as_str() {
                "gate go" => Ok(true),
                "gate stop" => Ok(false),
                l => Err(format!("unexpected control line {l:?} at an abort gate")),
            },
        }
    }

    fn count_abort(phase: &str) {
        let m = metrics();
        m.inc("inferground:mxh3_aborts_total", &[("phase", phase)], 1.0);
        m.inc("inferground:mxh3_requests_total", &[("status", "aborted")], 1.0);
        println!("JOB_ABORTED phase={phase}");
    }

    fn percent_decode(s: &str) -> String {
        let b = s.as_bytes();
        let mut out = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'%' && i + 2 < b.len() && s.is_char_boundary(i + 3) {
                if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
            out.push(b[i]);
            i += 1;
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    // ---- /metrics (on by default; names inferground:mxh3_*)

    static METRICS: std::sync::OnceLock<super::http::Metrics> = std::sync::OnceLock::new();

    fn metrics() -> &'static super::http::Metrics {
        METRICS.get_or_init(|| {
            let m = super::http::Metrics::default();
            for (n, k, h) in [
                ("inferground:mxh3_num_queue_reqs", "gauge", "Jobs waiting in the queue"),
                ("inferground:mxh3_num_running_reqs", "gauge", "Jobs running"),
                ("inferground:mxh3_requests_total", "counter", "Jobs finished, by status (completed, failed, aborted)"),
                ("inferground:mxh3_request_latency_seconds", "histogram", "Admission to completion, by status"),
                ("inferground:mxh3_queue_time_seconds", "histogram", "Admission to start"),
                ("inferground:mxh3_stage_latency_seconds", "histogram", "Rank 0 time per stage of a job"),
                ("inferground:mxh3_aborts_total", "counter", "Jobs aborted by DELETE, by phase (queue, denoise, encode)"),
                ("inferground:mxh3_rejected_requests_total", "counter", "POST /v1/videos answered with an error, by code"),
                ("inferground:mxh3_jobs_stored", "gauge", "Job records in the store"),
                ("inferground:mxh3_dit_swaps_total", "counter",
                 "DiT state switches of the combined server, by the DiT switched to (fl2va, ref2va)"),
                ("inferground:mxh3_ref2va_prefetch_total", "counter",
                 "Ref2VA reference decodes taken from the prefetch, by result (hit, miss)"),
                ("inferground:mxh3_jobs_swept_total", "counter",
                 "Finished jobs removed from the store, by reason (ttl, capacity)"),
            ] {
                m.describe(n, k, h);
            }
            // every label of the coverage counters is exported from the start, at 0
            for (n, l, vs) in [
                ("inferground:mxh3_aborts_total", "phase", &["queue", "denoise", "encode"][..]),
                ("inferground:mxh3_dit_swaps_total", "to", &["fl2va", "ref2va"][..]),
                ("inferground:mxh3_ref2va_prefetch_total", "result", &["hit", "miss"][..]),
                ("inferground:mxh3_jobs_swept_total", "reason", &[super::jobs::SWEEP_TTL, super::jobs::SWEEP_CAPACITY][..]),
            ] {
                for v in vs {
                    m.inc(n, &[(l, v)], 0.0);
                }
            }
            m
        })
    }

    fn count_rejected(code: u16) {
        metrics().inc("inferground:mxh3_rejected_requests_total", &[("code", &code.to_string())], 1.0);
    }

    fn render_metrics(store: &Store) -> String {
        let (queued, running, total) = {
            let st = store.lock().unwrap();
            (st.values().filter(|j| j.status == "queued").count(),
             st.values().filter(|j| j.status == "in_progress").count(), st.len())
        };
        let m = metrics();
        m.set("inferground:mxh3_num_queue_reqs", &[], queued as f64);
        m.set("inferground:mxh3_num_running_reqs", &[], running as f64);
        m.set("inferground:mxh3_jobs_stored", &[], total as f64);
        m.render()
    }

    /// Image + audio rows of a resolved shape (the packed sequence is text + these, aligned to 64).
    fn media_rows(g: &Geometry) -> usize {
        (g.video_latent_t * (g.latent_h / 2) * (g.latent_w / 2) + 2 * g.audio_latent_t) as usize
    }

    /// R3-1 varlen / R3 G1: why a prompt of `text_len` tokens at shape `g` cannot be served, if it cannot.
    fn refuse_length(served: &Served, g: &Geometry, text_len: usize) -> Option<String> {
        if text_len == 0 || text_len > MAX_TEXT {
            return Some(format!("prompts of 1..={MAX_TEXT} tokens are served, got {text_len}"));
        }
        let used = text_len + media_rows(g);
        let seq = crate::sgl_prep::packed_seq_len(used);
        if seq > served.seq_cap {
            return Some(format!("{}x{} / {} frames with {text_len} tokens needs seq {seq} > the capacity {}",
                                g.width, g.height, g.frame_count, served.seq_cap));
        }
        let rows = seq / served.world;
        if served.fp8_attn && seq - used == 1 {
            // a 1-row pad segment takes SGLang's FA4 fallback (sgl_r1::segment_path), not modeled under FP8
            return Some(format!("IG_MXH3_FP8_ATTN: a prompt of {text_len} tokens needs the FA4 attention fallback, \
                                 which is not modeled with FP8 attention"));
        }
        if served.mxfp8 && !mxh3_kernels::sgl::mx_table::block_rows_covered(rows as i64) {
            return Some(format!("IG_MXH3_MXFP8=1: no vendored mxfp8 specialization for {rows} rows per rank \
                                 (a prompt of {text_len} tokens)"));
        }
        None
    }

    /// G2b: why an admitted fl2va request cannot be served by this server, if it cannot.
    fn refuse_fl2va(served: &Served, adm: &Admitted) -> Option<String> {
        if !served.fl2va {
            return Some("task 'fl2va' is not served by mxh3 (t2va only)".into());
        }
        if served.mxfp8 || served.fp8_attn {
            return Some("IG_MXH3_MXFP8 / IG_MXH3_FP8_ATTN: fl2va is not modeled with these experiment switches".into());
        }
        let r = adm.rows();
        let g = &adm.geometry;
        if r.text > served.text_cap {
            return Some(format!("fl2va text of {} rows exceeds the capacity {}", r.text, served.text_cap));
        }
        if r.seq() > served.seq_cap {
            return Some(format!("{}x{} / {} frames with {} text rows and {} key frame(s) needs seq {} > the capacity {}",
                                g.width, g.height, g.frame_count, r.text, adm.materials.len(), r.seq(), served.seq_cap));
        }
        None
    }

    /// G8a: why an admitted ref2va request cannot be served by this server, if it cannot. The packed rows are
    /// not refused here on their upper bound (a request SGLang accepts must reach the worker): the worker checks
    /// the exact text rows and seq after decoding.
    fn refuse_ref2va(served: &Served, adm: &Admitted) -> Option<String> {
        if served.mxfp8 || served.fp8_attn {
            return Some("IG_MXH3_MXFP8 / IG_MXH3_FP8_ATTN: ref2va is not modeled with these experiment switches".into());
        }
        crate::sgl_serve::shape_has_evidence_for(Task::Ref2va, &adm.geometry, 0).err()
    }

    /// SGLang's (FastAPI HTTPException) error body.
    fn error_body(msg: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({ "detail": msg })).unwrap()
    }

    /// `_select_video_variant_path`: the file of `variant` (None = 0); file_paths when the job has them, else
    /// file_path for variant 0.
    fn variant_path(j: &Job, variant: Option<&str>) -> Option<String> {
        let index = match variant {
            None => Some(0i64),
            Some(v) => v.trim().parse::<i64>().ok(),
        };
        match &j.file_paths {
            Some(fp) if !fp.is_empty() => index.filter(|&i| i >= 0 && (i as usize) < fp.len()).map(|i| fp[i as usize].clone()),
            _ => if index == Some(0) { j.file_path.clone() } else { None },
        }
    }

    /// Starlette's routes of this server (a known path with another method is 405, anything else 404).
    fn known_route(p: &str) -> bool {
        matches!(p, "/health" | "/health_generate" | "/liveness" | "/v1/models" | "/models" | "/server_info"
            | "/model_info" | "/metrics" | "/v1/videos")
            || p.strip_prefix("/v1/models/").is_some_and(|r| !r.is_empty())
            || p.strip_prefix("/v1/videos/").is_some_and(|r| {
                let r = r.strip_suffix("/content").unwrap_or(r);
                !r.is_empty() && !r.contains('/')
            })
    }

    /// uvicorn's keep-alive idle timeout.
    const KEEP_ALIVE_S: u64 = 5;

    fn reply(stream: &mut std::net::TcpStream, keep: bool, status: u16, ctype: &str, body: &[u8]) -> std::io::Result<()> {
        super::http::write_response(stream, status, ctype, &[], super::http::Body::Bytes(body.to_vec()), keep)
    }

    /// One HTTP connection: requests one after another while the client keeps it open.
    #[allow(clippy::too_many_arguments)]
    fn handle(mut stream: std::net::TcpStream, store: Store, served: Arc<Served>, tok: Arc<inferground_hf_tokenizer::HfTokenizer>,
              out_dir: Arc<PathBuf>, tx: mpsc::Sender<String>, prog: Arc<Progress>) {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(KEEP_ALIVE_S)));
        let _ = stream.set_nodelay(true);
        let mut carry = Vec::new();
        loop {
            let req = match super::http::read_request(&mut stream, &mut carry) {
                Ok(Some(r)) => r,
                Ok(None) => return,
                Err(e) => {
                    if e.status != 0 {
                        let _ = reply(&mut stream, false, e.status, "application/json", &error_body(&e.detail));
                    }
                    return;
                }
            };
            // a request may take long to answer (a POST probes media): no idle timeout while it runs
            let keep = req.keep_alive();
            let ok = respond(&mut stream, &req, keep, &store, &served, &tok, &out_dir, &tx, &prog);
            if !keep || !ok {
                return;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn respond(stream: &mut std::net::TcpStream, req: &super::http::Request, keep: bool, store: &Store, served: &Served,
               tok: &inferground_hf_tokenizer::HfTokenizer, out_dir: &Path, tx: &mpsc::Sender<String>, prog: &Progress) -> bool {
        let path = req.path.split('?').next().unwrap_or("").to_string();
        let query = query_pairs(&req.path);
        let json = "application/json";
        let video_id = path.strip_prefix("/v1/videos/").filter(|r| !r.is_empty() && !r.contains('/'));
        let r = match (req.method.as_str(), path.as_str()) {
            ("POST", _) if backend_failure().is_some() => {
                reply(stream, keep, 503, json, &serde_json::to_vec(&serde_json::json!({ "error": backend_failure() })).unwrap())
            }
            ("GET", "/liveness") => reply(stream, keep, 200, json, b"{\"status\":\"ok\"}"),
            ("GET", "/health") | ("GET", "/health_generate") => match backend_failure() {
                Some(e) => reply(stream, keep, 503, json,
                    &serde_json::to_vec(&serde_json::json!({ "status": "unhealthy", "error": e })).unwrap()),
                None => reply(stream, keep, 200, json, b"{\"status\":\"ok\"}"),
            },
            ("GET", "/v1/models") => reply(stream, keep, 200, json, &serde_json::to_vec(&serde_json::json!({
                "object": "list", "data": [model_card(served)],
            })).unwrap()),
            ("GET", p) if p.starts_with("/v1/models/") => {
                let name = percent_decode(&p["/v1/models/".len()..]);
                if name == served.served_model_name {
                    reply(stream, keep, 200, json, &serde_json::to_vec(&model_card(served)).unwrap())
                } else {
                    reply(stream, keep, 404, json, &serde_json::to_vec(&serde_json::json!({ "error": {
                        "message": format!("The model '{name}' does not exist"), "type": "invalid_request_error",
                        "param": "model", "code": "model_not_found" } })).unwrap())
                }
            }
            ("GET", "/models") => reply(stream, keep, 200, json, &serde_json::to_vec(&serde_json::json!({
                "model_path": served.model_path, "num_gpus": served.world, "task_type": TASK_TYPE,
                "supported_task_types": [TASK_TYPE], "dit_precision": dit_precision(served), "vae_precision": "fp32",
                "vae_decode_precision": "fp16", "pipeline_name": PIPELINE_NAME, "pipeline_class": PIPELINE_NAME,
            })).unwrap()),
            ("GET", "/server_info") => reply(stream, keep, 200, json, &serde_json::to_vec(&serde_json::json!({
                "model_path": served.model_path, "served_model_name": served.served_model_name,
                "tp_size": 1, "dp_size": 1, "version": env!("CARGO_PKG_VERSION"), "sp_size": served.world,
            })).unwrap()),
            ("GET", "/model_info") => reply(stream, keep, 200, json, &serde_json::to_vec(&serde_json::json!({
                "model_path": served.model_path, "is_generation": true, "model_type": "diffusion",
                "architectures": [PIPELINE_NAME], "has_image_understanding": true, "has_audio_understanding": false,
                "task_type": TASK_TYPE, "supported_task_types": [TASK_TYPE], "output_types": ["VIDEO"],
                "is_image_gen": false,
            })).unwrap()),
            ("GET", "/metrics") => {
                let text = render_metrics(store);
                reply(stream, keep, 200, "text/plain; version=0.0.4; charset=utf-8", text.as_bytes())
            }
            ("POST", "/v1/videos") => 'post: {
                // SGLang's multipart surface becomes the JSON body of the same request (super::http::form_to_json)
                let multipart = req.content_type().contains("multipart/form-data");
                let post_body = if multipart {
                    let ct = req.content_type();
                    match super::http::parse_multipart(&ct, &req.body).map_err(super::http::FormError::Bad)
                        .and_then(|parts| super::http::form_to_json(&parts)) {
                        Ok(b) => b,
                        Err(super::http::FormError::Bad(d)) => {
                            count_rejected(400);
                            break 'post reply(stream, keep, 400, json, &error_body(&d));
                        }
                        Err(super::http::FormError::Unprocessable(b)) => {
                            count_rejected(422);
                            break 'post reply(stream, keep, 422, json, &b);
                        }
                    }
                } else {
                    req.body.clone()
                };
                // G2b: SGLang's POST surface for t2va and fl2va (sgl_front::admit_video_post: its checks in its
                // order, 400 / 500 verbatim), then this server's own capacity checks (400)
                let check = || -> Result<Job, PostError> {
                    let adm = admit_video_post(&post_body, &served.front, tok)?;
                    let g = adm.geometry;
                    let why = match (served.ref2va, adm.job.task) {
                        (true, Task::Ref2va) => refuse_ref2va(&served, &adm),
                        (false, Task::Ref2va) if served.combined => refuse_ref2va(&served, &adm),
                        // G8a: SGLang's ref2va server queues these; its partition admission stage fails the job
                        (true, _) => None,
                        (false, Task::Fl2va) => refuse_fl2va(&served, &adm),
                        (false, _) => refuse_length(&served, &g, adm.prompt_ids.len()),
                    };
                    if let Some(why) = why {
                        return Err(PostError::bad(why));
                    }
                    let vj = &adm.job;
                    let id = uuid4();
                    let path_of = |name: String| out_dir.join(name).to_string_lossy().into_owned();
                    let n = vj.outputs();
                    let outputs: Vec<String> = if n == 1 {
                        vec![path_of(format!("{id}.mp4"))]
                    } else {
                        (0..n).map(|i| path_of(format!("{id}_{i}.mp4"))).collect()
                    };
                    Ok(Job {
                        seq: NEXT_SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst),
                        model: vj.model.clone().unwrap_or_else(|| served.served_model_name.clone()),
                        status: "queued".into(), progress: 0, created_at: now_s(),
                        size: format!("{}x{}", g.width, g.height),
                        seconds: format_seconds(g.frame_count as f64 / 24.0),
                        quality: vj.quality_echo.clone(),
                        url: None, urls: None, completed_at: None, error: None,
                        file_path: Some(path_of(format!("{id}.mp4"))), file_paths: None, num_outputs: None,
                        peak_memory_mb: None, inference_time_s: None, finished_at: None,
                        fl2va: (!served.ref2va && vj.task == Task::Fl2va).then(|| Arc::new(adm.clone())),
                        ref2va: (vj.task == Task::Ref2va).then(|| Arc::new(adm.clone())),
                        partition_refusal: (served.ref2va && vj.task != Task::Ref2va).then(|| partition_error(
                            if vj.task == Task::Fl2va { "fl2va" } else { "t2va" })),
                        id, outputs, body: post_body.clone(), done_outputs: 0, running: false, t_admit: Instant::now(), started: false,
                    })
                };
                match check() {
                    Ok(job) => {
                        let body = job.json();
                        let mut st = store.lock().unwrap();
                        let limit = job_store().map(|l| l.queue_limit).unwrap_or(0);
                        let queued = st.values().filter(|j| j.status == "queued").count();
                        if super::jobs::queue_full(queued, limit) {
                            drop(st);
                            println!("POST 429 queued={queued}");
                            count_rejected(429);
                            reply(stream, keep, 429, json, &error_body(&super::jobs::queue_full_detail(limit)))
                        } else {
                            st.insert(job.id.clone(), job.clone());
                            drop(st);
                            persist(&job);
                            let _ = tx.send(job.id.clone());
                            reply(stream, keep, 200, json, &body)
                        }
                    }
                    Err(mut e) => {
                        if e.status != 400 {
                            println!("POST {} {}", e.status, e.detail);
                        }
                        // a multipart request builds VideoGenerationsRequest directly: pydantic's text without the
                        // JSON path's prefix
                        if multipart && e.status == 400 {
                            if let Some(rest) = e.detail.strip_prefix("Invalid request body: ") {
                                e.detail = rest.to_string();
                            }
                        }
                        count_rejected(e.status);
                        reply(stream, keep, e.status, e.content_type(), &e.body())
                    }
                }
            }
            ("GET", "/v1/videos") => match list_params(&query) {
                Err(detail) => reply(stream, keep, 422, json, &detail),
                Ok((after, limit, asc)) => {
                    let mut items: Vec<Job> = {
                        let mut st = store.lock().unwrap();
                        st.values_mut().map(|j| {
                            refresh(j, &prog);
                            j.clone()
                        }).collect()
                    };
                    items.sort_by_key(|j| j.seq);
                    if asc {
                        items.sort_by_key(|j| j.created_at);
                    } else {
                        items.sort_by(|a, b| b.created_at.cmp(&a.created_at));
                    }
                    if let Some(a) = &after {
                        items = match items.iter().position(|j| &j.id == a) {
                            Some(i) => items.split_off(i + 1),
                            None => Vec::new(),
                        };
                    }
                    let page = &items[..limit.min(items.len())];
                    let v = serde_json::json!({
                        "data": page.iter().map(Job::value).collect::<Vec<_>>(), "object": "list",
                        "first_id": page.first().map(|j| j.id.clone()), "last_id": page.last().map(|j| j.id.clone()),
                        "has_more": items.len() > limit,
                    });
                    reply(stream, keep, 200, json, &serde_json::to_vec(&v).unwrap())
                }
            },
            ("DELETE", _) if video_id.is_some() => {
                let popped = {
                    let mut st = store.lock().unwrap();
                    if let Some(j) = st.get_mut(video_id.unwrap()) {
                        refresh(j, &prog);
                    }
                    st.remove(video_id.unwrap())
                };
                match popped {
                    None => reply(stream, keep, 404, json, &error_body("Video not found")),
                    Some(mut j) => {
                        if j.status == "queued" || j.status == "in_progress" {
                            if j.started {
                                // the job loop stops it and removes its files
                                aborting().insert(j.id.clone());
                            } else {
                                count_abort("queue");
                            }
                        }
                        if let Some(l) = job_store() {
                            // a running job's files are removed again when it concludes
                            super::jobs::remove(&l.dir, &j.id, &j.outputs);
                        }
                        j.status = "deleted".into();
                        reply(stream, keep, 200, json, &j.json())
                    }
                }
            }
            ("GET", p) if p.starts_with("/v1/videos/") => {
                let rest = &p["/v1/videos/".len()..];
                let (id, content) = match rest.strip_suffix("/content") {
                    Some(id) => (id, true),
                    None => (rest, false),
                };
                let job = store.lock().unwrap().get_mut(id).map(|j| {
                    refresh(j, &prog);
                    j.clone()
                });
                let variant = query_get(&query, "variant");
                match (job, content) {
                    (None, _) => reply(stream, keep, 404, json, &error_body("Video not found")),
                    (Some(j), false) => reply(stream, keep, 200, json, &j.json()),
                    (Some(j), true) if j.status != "completed" && j.status != "failed" => {
                        reply(stream, keep, 404, json, &error_body("Generation is still in-progress"))
                    }
                    (Some(j), true) => match variant_path(&j, variant).and_then(|f| {
                        let file = std::fs::File::open(&f).ok()?;
                        let len = file.metadata().ok()?.len();
                        Some((f, file, len))
                    }) {
                        Some((f, file, len)) => {
                            let name = Path::new(&f).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                            super::http::write_response(stream, 200, "video/mp4",
                                &[("content-disposition", super::http::content_disposition(&name))],
                                super::http::Body::File(file, len), keep)
                        }
                        None => reply(stream, keep, 404, json,
                            &error_body(&format!("Video variant {} not found", variant.unwrap_or("None")))),
                    },
                }
            }
            (_, p) if known_route(p) => reply(stream, keep, 405, json, &error_body("Method Not Allowed")),
            _ => reply(stream, keep, 404, json, &error_body("Not Found")),
        };
        r.is_ok()
    }

    /// Rank 0's end of the control channel.
    struct Peers {
        conns: Vec<(UnixStream, BufReader<UnixStream>)>,
    }

    /// A broken control channel leaves the ranks out of step: the backend is failed for good (SGLang's
    /// "Scheduler worker exited" state) and the server must be restarted.
    fn peer_lost(e: String) -> String {
        if BACKEND_FAILURE.set("Scheduler worker exited; restart the server.".into()).is_ok() {
            println!("BACKEND_FAILED {e}");
        }
        e
    }

    impl Peers {
        fn send_all(&mut self, line: &str) -> Result<(), String> {
            for (w, _) in self.conns.iter_mut() {
                writeln!(w, "{line}").map_err(|e| peer_lost(format!("control send: {e}")))?;
            }
            Ok(())
        }
        fn recv_all(&mut self) -> Result<Vec<String>, String> {
            let mut out = Vec::new();
            for (_, r) in self.conns.iter_mut() {
                let mut l = String::new();
                if r.read_line(&mut l).map_err(|e| peer_lost(format!("control recv: {e}")))? == 0 {
                    return Err(peer_lost("a rank closed the control channel".into()));
                }
                out.push(l.trim_end().to_string());
            }
            Ok(out)
        }
    }

    /// A rank's end (ranks 1..7).
    struct Ctl {
        w: UnixStream,
        r: BufReader<UnixStream>,
    }

    impl Ctl {
        fn send(&mut self, line: &str) -> Result<(), String> {
            writeln!(self.w, "{line}").map_err(|e| format!("control send: {e}"))
        }
        fn recv(&mut self) -> Result<String, String> {
            let mut l = String::new();
            if self.r.read_line(&mut l).map_err(|e| format!("control recv: {e}"))? == 0 {
                return Err("rank 0 closed the control channel".into());
            }
            Ok(l.trim_end().to_string())
        }
    }

    enum Link {
        Lead(Peers),
        Rank(Ctl),
    }

    impl Link {
        /// SGLang's `dist.all_reduce(flag, MIN, cpu_group)` of the cache-hit flag, with an error state
        /// (2) that makes every rank stop before any device collective.
        fn reduce_status(&mut self, mine: u8) -> Result<u8, String> {
            match self {
                Link::Lead(p) => {
                    let mut all = vec![mine];
                    for l in p.recv_all()? {
                        all.push(l.strip_prefix("status ").and_then(|v| v.parse().ok()).ok_or(format!("bad status {l}"))?);
                    }
                    let r = if all.contains(&2) { 2 } else { *all.iter().min().unwrap() };
                    p.send_all(&format!("status {r}"))?;
                    Ok(r)
                }
                Link::Rank(c) => {
                    c.send(&format!("status {mine}"))?;
                    let l = c.recv()?;
                    l.strip_prefix("status ").and_then(|v| v.parse().ok()).ok_or(format!("bad status {l}"))
                }
            }
        }
    }

    struct Rank {
        rank: usize,
        world: usize,
        device: usize,
        tok: Arc<inferground_hf_tokenizer::HfTokenizer>,
        cache: Lru<HostVal>,
        dev: Option<Dev>,
        dry_mp4: Option<PathBuf>,
        /// R3-1 varlen: the largest packed sequence the device buffers hold (512 prompt tokens)
        seq_cap: usize,
        /// R3 G4: rank 0's peak device memory in use (cudaMemGetInfo total - free after each output)
        peak_used: usize,
        /// G2b: whether fl2va is served, the Pillow libraries its key frames decode with, and the most text rows
        /// (prompt + key-frame presentation) the buffers hold
        fl2va: bool,
        libs: Option<Libs>,
        text_cap: usize,
        /// G8a: the resident DiT (Ref2VA: ref2va only; G8b combined: FL2VA's, the F state's)
        dit: DitModel,
        /// G8b: the combined server (both DiTs, F / R states) and its R state's text / sequence capacities
        combined: bool,
        caps_r: (usize, usize),
        /// G8a job a: the jobs this rank has served (crate::seg_dump ordinals, from 1)
        seg_seq: usize,
        /// R4 S1b-1 (rank 0, IG_MXH3_PREFETCH_SHARES on): the next ref2va job's shared decodes, done ahead
        prefetch: Option<Arc<crate::sgl_prefetch::Prefetch<Prefetched>>>,
    }

    /// R4 S1b-1: rank 0's shared decodes of one ref2va job (its first output), done by the prefetch thread with the
    /// same argv / tools as `share_videos` / `share_audios` would use. A failed decode is decoded again in place.
    struct Prefetched {
        videos: Result<Vec<(usize, crate::sgl_video_share::SharedDecode)>, String>,
        audios: Result<crate::sgl_audio_share::SharedAudios, String>,
    }

    /// R4 S1b-1: the decodes `share_videos` and `share_audios` run on rank 0, for `run`.
    fn decode_shares(run: &Ref2vaRun, libs: Option<&Libs>) -> Prefetched {
        use crate::sgl_video_share as vs;
        let videos = crate::sgl_ref2va_host::video_decode_argvs(run).and_then(|argvs| {
            argvs.into_iter().map(|(i, argv)| vs::decode_to_memfd(crate::sgl_ref2va::media_ffmpeg(), &argv).map(|d| (i, d)))
                .collect::<Result<Vec<_>, String>>()
        });
        let audios = match libs {
            Some(libs) => {
                let tools = crate::sgl_ref2va_host::Tools { ffmpeg: crate::sgl_ref2va::media_ffmpeg(), libs };
                crate::sgl_ref2va_host::decode_audios_shared(run, &tools)
            }
            None => Err("ref2va needs IG_MXH3_PILLOW_LIBS".to_string()),
        };
        Prefetched { videos, audios }
    }

    /// G8b: exchanges the active encoders and refiner with the other state's.
    fn exchange_parts(d: &mut Dev, c: &mut Combined) {
        std::mem::swap(&mut d.enc, &mut c.enc);
        std::mem::swap(&mut d.vis, &mut c.vis);
        std::mem::swap(&mut d.vae, &mut c.vae);
        std::mem::swap(&mut d.refiner, &mut c.refiner);
    }

    /// G8b: the loop buffers, the text rows and the position rows at `cap` (old buffers freed first; their
    /// contents are dead between jobs: every job writes them before reading).
    fn resize_buffers(d: &mut Dev, cap: crate::sgl_loop::Capacity, world: usize) -> Result<(), String> {
        d.dits.lp.resize(cap)?;
        let ops = d.dits.lp.ops();
        d.text = ops.alloc(1)?;
        d.pos = ops.alloc(1)?;
        d.text = ops.alloc(cap.text * HIDDEN * 2)?;
        d.pos = ops.alloc(cap.seq / world * 12)?;
        Ok(())
    }

    /// G8b: the digest of a DiT slab: 1 MiB windows (start, middle and end of every rank's shard), or every byte
    /// (`full`, 256 MiB at a time); SHA-256 over each window's chunked SHA-256 and its offset.
    fn slab_digest(ops: &mxh3_kernels::ops::Ops, whole: &DeviceBuf, world: usize, shard: usize, full: bool)
                   -> Result<String, String> {
        let total = world * shard;
        let mut spans = Vec::new();
        if full {
            let mut at = 0;
            while at < total {
                let n = (total - at).min(256 << 20);
                spans.push((at, n));
                at += n;
            }
        } else {
            let w = (1usize << 20).min(shard);
            for r in 0..world {
                for off in [0, (shard - w) / 2, shard - w] {
                    spans.push((r * shard + off, w));
                }
            }
        }
        let (mut buf, mut all) = (Vec::new(), Vec::new());
        for (at, n) in spans {
            buf.resize(n, 0u8);
            ops.download(&mut buf, &whole.view(at, n)?)?;
            all.extend_from_slice(crate::sgl_ref2va_host::sha256_chunked_hex(&buf).as_bytes());
            all.extend_from_slice(&(at as u64).to_le_bytes());
        }
        Ok(crate::sgl_ref2va_host::sha256_chunked_hex(&all))
    }

    /// G8b: one control round trip after a local step of a switch: every rank learns whether all succeeded.
    fn agree(link: &mut Link, local: Result<(), String>, what: &str) -> Result<(), String> {
        let st = link.reduce_status(if local.is_ok() { 0 } else { 2 })?;
        local?;
        if st == 2 {
            return Err(format!("another rank failed to {what}"));
        }
        Ok(())
    }

    /// G8b: the switch itself (see `Rank::switch`). F -> R: FL2VA's DiT leaves (the loop runs on Ref2VA's), the
    /// R parts and buffers come in, the arena is committed, rank 0 loads its audio encoder. R -> F: the reverse,
    /// FL2VA's slab restored from every rank's page-locked shard (copy, in-place all-gather) and its digest
    /// checked against the value at load before the loop runs on it again.
    #[allow(clippy::too_many_arguments)]
    fn switch_state(d: &mut Dev, c: &mut Combined, link: &mut Link, rank: usize, world: usize, job: &str,
                    want: State) -> Result<(), String> {
        if let Some(b) = &c.broken {
            return Err(format!("combined server: an earlier state switch failed ({b})"));
        }
        if c.state == want {
            return Ok(());
        }
        let t0 = Instant::now();
        let mut tm: Vec<(&str, f64)> = Vec::new();
        match want {
            State::R => {
                let local = (|| -> Result<(), String> {
                    d.dits.lp.ops().sync()?;
                    let t = Instant::now();
                    d.dits.lp.swap_dit(&mut c.dit)?;
                    c.slab_f.evict();
                    tm.push(("evict_ms", ms(t)));
                    let t = Instant::now();
                    exchange_parts(d, c);
                    resize_buffers(d, c.caps[State::R.index()], world)?;
                    tm.push(("resize_ms", ms(t)));
                    let t = Instant::now();
                    c.arena = Some(d.dits.lp.ops().recommit_scratch()?);
                    tm.push(("arena_ms", ms(t)));
                    let t = Instant::now();
                    if let Some((bytes, aops, asgl)) = &c.audio {
                        d.aenc = Some(crate::sgl_audio_enc::device::AudioEncoder::load_bytes(aops, asgl, bytes,
                            crate::sgl_audio_enc::MAX_T)?);
                        aops.sync()?;
                    }
                    tm.push(("audio_ms", ms(t)));
                    Ok(())
                })();
                agree(link, local, "switch to R")?;
            }
            State::F => {
                let local = (|| -> Result<(), String> {
                    let t = Instant::now();
                    d.aenc = None;
                    if let Some(a) = c.arena.take() {
                        d.dits.lp.ops().release_scratch(a)?;
                    }
                    exchange_parts(d, c);
                    resize_buffers(d, c.caps[State::F.index()], world)?;
                    tm.push(("resize_ms", ms(t)));
                    let t = Instant::now();
                    c.slab_f.restore(&c.sops)?;
                    tm.push(("alloc_ms", ms(t)));
                    Ok(())
                })();
                agree(link, local, "free the R state and allocate the FL2VA slab")?;
                let n = c.shard_bytes;
                let local = (|| -> Result<(), String> {
                    let t = Instant::now();
                    let ops = d.dits.lp.ops();
                    let whole = c.slab_f.whole().ok_or("the FL2VA slab is not resident")?;
                    ops.upload(&whole.view(rank * n, n)?, c.shard.slice(n))?;
                    ops.sync()?;
                    tm.push(("swapin_ms", ms(t)));
                    Ok(())
                })();
                agree(link, local, "copy its FL2VA shard in")?;
                let local = (|| -> Result<(), String> {
                    let t = Instant::now();
                    let ops = d.dits.lp.ops();
                    let whole = c.slab_f.whole().ok_or("the FL2VA slab is not resident")?;
                    let base = whole.as_ptr() as *mut u8;
                    // in place: rank r's shard already sits at offset r * n of the receive buffer
                    d.dits.lp.exchange().all_gather_f32_async(base.wrapping_add(rank * n) as *const _, base as *mut _,
                                                               n / 4, ops.stream_ptr())?;
                    ops.sync()?;
                    tm.push(("gather_ms", ms(t)));
                    let t = Instant::now();
                    let (got, at_load) = match &c.full {
                        Some(f) => (slab_digest(ops, whole, world, n, true)?, f),
                        None => (slab_digest(ops, whole, world, n, false)?, &c.sample),
                    };
                    if &got != at_load {
                        return Err(format!("rank {rank}: the restored FL2VA DiT's digest {got} differs from the load's \
                                            {at_load}"));
                    }
                    tm.push(("verify_ms", ms(t)));
                    d.dits.lp.swap_dit(&mut c.dit)?;
                    Ok(())
                })();
                agree(link, local, "restore the FL2VA DiT")?;
            }
        }
        let from = c.state;
        c.state = want;
        d.dits.resident = if want == State::R { DitModel::Ref2va } else { DitModel::Fl2va };
        let used = d.dits.lp.ops().mem_info().map(|(free, total)| (total - free) >> 20).unwrap_or(0);
        let parts: Vec<String> = tm.iter().map(|(k, v)| format!("{k}={v:.1}")).collect();
        if rank == 0 {
            metrics().inc("inferground:mxh3_dit_swaps_total", &[("to", if want == State::R { "ref2va" } else { "fl2va" })],
                          1.0);
        }
        println!("SWAP rank={rank} job={job} from={} to={} {} total_ms={:.1} used_mib={used} verify={}", from.name(),
                 want.name(), parts.join(" "), ms(t0), if c.full.is_some() { "full" } else { "sampled" });
        Ok(())
    }

    /// The DiT handles, keyed by `DitModel`. G2 holds one, FL2VA's. The loop also
    /// owns the device context the encoders share (ops, the SGLang kernels, the Ulysses exchange), reached
    /// through `ctx`; the denoise path takes its loop through `for_task`, which refuses a task whose DiT is not
    /// resident. Releasing a handle and rebuilding it from a pinned host copy is G8b's.
    struct Dits {
        resident: DitModel,
        lp: Loop,
    }

    impl Dits {
        fn ctx(&self) -> &Loop {
            &self.lp
        }

        fn for_task(&mut self, task: Task) -> Result<&mut Loop, String> {
            if task.dit() != self.resident {
                return Err(format!("task {task:?} runs on the {} DiT, which this server has not loaded (resident: {})",
                                   task.dit().pipeline_dir(), self.resident.pipeline_dir()));
            }
            Ok(&mut self.lp)
        }
    }

    struct Dev {
        dits: Dits,
        enc: Encoder,
        refiner: Refiner,
        dec: Decoder,
        inv: DeviceBuf,
        text: DeviceBuf,
        pos: DeviceBuf,
        /// G2b (fl2va served): the Qwen3-VL vision tower, the video VAE encoder and its latents mean / std
        vis: Option<crate::sgl_vision::device::Vision>,
        vae: Option<crate::sgl_vae_enc::device::Encoder>,
        lmean: Vec<f32>,
        lstd: Vec<f32>,
        /// G8a (Ref2VA, rank 0): the audio VAE encoder (its own ops / kernel handles, leaked for the process
        /// lifetime) and the audio latents mean / std
        aenc: Option<crate::sgl_audio_enc::device::AudioEncoder<'static>>,
        astats: (Vec<f32>, Vec<f32>),
        /// G8a (Ref2VA): the scratch arena the encoders' and the refiner's working buffers live in (kept for the
        /// process lifetime; None on t2va / fl2va servers and on a combined server, which keeps it in `alt`)
        _arena: Option<mxh3_kernels::ops::DeviceBuf>,
        /// G8b: the combined server's other state (None: a single-partition server)
        alt: Option<Box<Combined>>,
    }

    /// G8b: what a combined server keeps for the state it is not in, and how it switches. The active state's
    /// encoders, refiner, text / position buffers and loop weights are `Dev`'s usual fields; a switch exchanges
    /// them with these.
    struct Combined {
        state: State,
        /// a failed switch leaves the layout unknown: every later job fails with this (no silent fallback)
        broken: Option<String>,
        /// the other state's text encoder, vision tower, VAE encoder and refiner (weights shared by content with
        /// the active ones, except the refiners, which belong to their DiTs)
        enc: Encoder,
        vis: Option<crate::sgl_vision::device::Vision>,
        vae: Option<crate::sgl_vae_enc::device::Encoder>,
        refiner: Refiner,
        /// the loop's other DiT (Ref2VA's in F, FL2VA's in R)
        dit: crate::sgl_loop::device::DitWeights,
        /// each DiT's weights and refiner in one allocation; FL2VA's is evicted in R
        slab_f: mxh3_kernels::ops::Slab,
        _slab_r: mxh3_kernels::ops::Slab,
        /// the ops the slabs allocate through (cudaMalloc / cudaFree only)
        sops: mxh3_kernels::ops::Ops,
        /// this rank's 1/world of FL2VA's slab as loaded, page-locked: [rank * shard, (rank + 1) * shard)
        shard: rt::Pinned,
        shard_bytes: usize,
        /// the slab's digests at load (sampled windows; every byte with IG_MXH3_SWAP_VERIFY=full)
        sample: String,
        full: Option<String>,
        /// loop capacity, text rows and position rows per state (index: State::index)
        caps: [crate::sgl_loop::Capacity; 2],
        /// the scratch arena while in R
        arena: Option<DeviceBuf>,
        /// rank 0: the audio VAE's safetensors bytes and the encoder's own ops / kernel handles (loaded on each
        /// switch to R, dropped on the way back)
        audio: Option<(Vec<u8>, &'static mxh3_kernels::ops::Ops, &'static mxh3_kernels::sgl::Sgl)>,
    }

    /// The host part of one output: the prepared request (t2va), or the fl2va host preparation (which holds its
    /// own `Prepared`), the conditioning-cache key and the local hit flag.
    struct HostPart {
        t2va: Option<Prepared>,
        fl2va: Option<Box<Fl2vaHost>>,
        ref2va: Option<Box<Ref2vaHost>>,
        key: String,
        hit: bool,
        encode: Encode,
    }

    impl HostPart {
        fn prep(&self) -> &Prepared {
            match (&self.t2va, &self.fl2va, &self.ref2va) {
                (Some(p), _, _) => p,
                (None, Some(h), _) => &h.prep,
                (None, None, Some(h)) => &h.prep,
                (None, None, None) => unreachable!(),
            }
        }
    }

    /// A cache value: pinned host memory on the device path, plain memory in a dry rehearsal.
    enum HostVal {
        Pinned(rt::Pinned, usize),
        Plain(Vec<u8>),
    }

    impl HostVal {
        fn bytes(&self) -> &[u8] {
            match self {
                HostVal::Pinned(p, n) => p.slice(*n),
                HostVal::Plain(v) => v,
            }
        }
    }

    struct Outcome {
        geometry: Geometry,
        cache: &'static str,
        prep_ms: f64,
        cache_ms: f64,
        refine_ms: f64,
        loop_ms: f64,
        decode_ms: f64,
        total_ms: f64,
        /// R4 S1a: the encoder close's outcome when rank 0 returned before ffmpeg exited (IG_MXH3_ASYNC_FINISH);
        /// the MP4 is complete only once it says Ok
        finish: Option<mpsc::Receiver<Result<(), String>>>,
    }

    /// Waits for the encoder closes still pending (an aborted job's files are removed only after them).
    fn drain_finishes(os: &mut [Outcome]) {
        for o in os {
            if let Some(rx) = o.finish.take() {
                let _ = rx.recv();
            }
        }
    }

    /// One output's MP4 checked against its shape, once its encoder is done (`finish`: the async close's outcome;
    /// None when ffmpeg had already exited). Returns the media fields, the read + check ms and the ms spent
    /// waiting for the close. A dry rehearsal returns the same given MP4 for every shape: the container is checked
    /// against that MP4's own size and frame count, not the request's.
    fn check_mp4(mp4: &Path, g: Geometry, finish: Option<mpsc::Receiver<Result<(), String>>>, dry: bool)
                 -> Result<((String, String), f64, f64), String> {
        let tw = Instant::now();
        if let Some(rx) = finish {
            rx.recv().map_err(|_| "the encoder close thread ended without a result".to_string())??;
        }
        let wait_ms = ms(tw);
        let tp = Instant::now();
        let bytes = std::fs::read(mp4).map_err(|e| format!("{}: {e}", mp4.display()))?;
        let (w, h, f) = if dry {
            let p = crate::sgl_serve::probe_mp4(&bytes)?;
            let v = p.tracks.iter().find(|t| t.handler == "vide").ok_or("dry MP4: no video track")?;
            (v.width, v.height, v.samples)
        } else {
            (g.width as u32, g.height as u32, g.frame_count as u64)
        };
        let fields = check_output(&bytes, w, h, f)?;
        Ok((fields, ms(tp), wait_ms))
    }

    /// A job's end: validate_final_outputs_sync (every output has output 0's media fields), the record (completed
    /// or failed) and the JOB line. `res`: the outcomes, every output's media fields, the read + check ms and
    /// (async finish) the ms waited for the encoder closes.
    #[allow(clippy::too_many_arguments)]
    fn finished_metrics(status: &str, t_admit: Instant) {
        let m = metrics();
        m.inc("inferground:mxh3_requests_total", &[("status", status)], 1.0);
        m.observe("inferground:mxh3_request_latency_seconds", &[("status", status)], t_admit.elapsed().as_secs_f64());
    }

    fn conclude_job(store: &Store, id: &str, outputs: &[String], res: Result<(Vec<Outcome>, Vec<(String, String)>, f64,
                    Option<f64>), String>, job_ms: f64, peak_mb: Option<f64>) {
        let n = outputs.len();
        let res = res.and_then(|(os, fields, probe_ms, wait_ms)| {
            for (k, f) in fields.iter().enumerate().skip(1) {
                if f != &fields[0] {
                    return Err(format!("generated MiniMax H3 outputs have inconsistent media metadata: \
                                        output 0={:?}, output {k}={:?}", fields[0], f));
                }
            }
            let first = fields.into_iter().next().ok_or("a job with no outputs")?;
            Ok((os, first, probe_ms, wait_ms))
        });
        let abort_phase = res.as_ref().err().and_then(|e| e.strip_prefix(ABORT_PREFIX)).map(String::from);
        let was_aborting = aborting().remove(id);
        if let Some(phase) = &abort_phase {
            count_abort(phase);
            println!("JOB id={id} ABORTED phase={phase}");
            if let Some(l) = job_store() {
                super::jobs::remove(&l.dir, "", outputs);
            }
            let _ = std::io::stdout().flush();
            return;
        }
        if was_aborting {
            // the DELETE came after the last abort point: the job finished, its record is gone already
            count_abort("encode");
        }
        let mut st = store.lock().unwrap();
        let rec = st.get_mut(id);
        if rec.is_none() {
            // deleted while it ran: its files go too (product store)
            if let Some(l) = job_store() {
                super::jobs::remove(&l.dir, "", outputs);
            }
        }
        match res {
            Ok((os, (size, seconds), probe_ms, wait_ms)) => {
                if let Some(j) = rec {
                    j.status = "completed".into();
                    j.progress = 100;
                    j.completed_at = Some(now_s());
                    j.url = None;
                    j.urls = Some(vec![None; n]);
                    j.file_path = Some(outputs[0].clone());
                    j.file_paths = Some(outputs.to_vec());
                    j.num_outputs = Some(n);
                    j.inference_time_s = Some(job_ms / 1e3);
                    j.peak_memory_mb = peak_mb;
                    j.size = size;
                    j.seconds = seconds;
                    j.running = false;
                    j.finished_at = Some(now_s());
                    persist(j);
                    finished_metrics("completed", j.t_admit);
                }
                let sum = |f: fn(&Outcome) -> f64| os.iter().map(f).sum::<f64>();
                let m = metrics();
                for (stage, ms) in [("prep", sum(|o| o.prep_ms)), ("cache", sum(|o| o.cache_ms)),
                                    ("refine_rope_layout", sum(|o| o.refine_ms)), ("denoise", sum(|o| o.loop_ms)),
                                    ("decode_encode", sum(|o| o.decode_ms)), ("probe", probe_ms)] {
                    m.observe("inferground:mxh3_stage_latency_seconds", &[("stage", stage)], ms / 1e3);
                }
                let caches: Vec<&str> = os.iter().map(|o| o.cache).collect();
                let finish = wait_ms.map(|w| format!(" async_finish=1 finish_wait_ms={w:.1}")).unwrap_or_default();
                println!("JOB id={id} cache={} prep_ms={:.1} cache_ms={:.2} refine_rope_layout_ms={:.2} loop_ms={:.1} \
                          decode_encode_ms={:.1} probe_ms={:.2} rank0_total_ms={:.1} job_ms={:.1} outputs={n}{finish}",
                         caches.join(","), sum(|o| o.prep_ms), sum(|o| o.cache_ms), sum(|o| o.refine_ms),
                         sum(|o| o.loop_ms), sum(|o| o.decode_ms), probe_ms, sum(|o| o.total_ms), job_ms);
            }
            Err(e) => {
                // every worker failure carries SGLang's scheduler wrapper: the
                // partition admission, the job-time key frame re-read and any runtime error alike
                let e = job_failure_message(&format!("request {id}"), &e);
                let stop = stopping();
                if let Some(j) = rec {
                    record_failure(j, e.clone(), stop, now_s());
                    persist(j);
                    finished_metrics("failed", j.t_admit);
                }
                println!("JOB id={id} FAILED {e}{}", if stop { " (server stopping: recorded as restarted)" } else { "" });
            }
        }
        drop(st);
        let _ = std::io::stdout().flush();
    }

    impl Rank {
        /// Everything before the first collective: request, prep, cache lookup. Returns the prepared
        /// request, the key and the local hit flag. G2b: an fl2va output also takes the canvas and key-frame files
        /// rank 0 sent, and runs the fl2va host preparation (sgl_fl2va, gated bitwise in g2b_host_gate).
        fn host_part(&mut self, body: &[u8], output: usize, kf: Option<&Fl2vaRun>, rv: Option<&Ref2vaRun>,
                     shared: Option<&crate::sgl_video_share::SharedVideos>,
                     audios: Option<&crate::sgl_audio_share::SharedAudios>)
            -> Result<HostPart, String> {
            let job = parse_video_job(body)?;
            if self.dit == DitModel::Ref2va && job.task != Task::Ref2va {
                // rank 0 fails such a job before any run line; a rank never gets here
                return Err(partition_error(if job.task == Task::Fl2va { "fl2va" } else { "t2va" }));
            }
            if output >= job.outputs() {
                return Err(format!("output {output} of a job with {} outputs", job.outputs()));
            }
            // R3 G3: output i is the same request with seed = seeds[i]
            let req = job.output(output);
            match job.task {
                Task::T2va => {
                    let ids = tokenize(&self.tok, &req.prompt)?;
                    let prep = prepare(&req, ids, self.world, self.rank)?;
                    shape_has_evidence(&prep.geometry)?;
                    // the HTTP front door already refused other lengths / shapes; every rank checks the same thing again
                    let seq = prep.entries["prep.img_position_ids"].len() / 12;
                    if prep.token_ids.len() > MAX_TEXT || seq > self.seq_cap || seq % self.world != 0 {
                        return Err(format!("request of {} tokens (seq {seq}) exceeds the server's capacity (seq {})",
                                           prep.token_ids.len(), self.seq_cap));
                    }
                    let key = cache_key(&prep.token_ids, self.device);
                    let hit = self.cache.contains(&key);
                    Ok(HostPart { t2va: Some(prep), fl2va: None, ref2va: None, key, hit, encode: job.encode })
                }
                Task::Fl2va if self.fl2va => {
                    let run = kf.ok_or("an fl2va output without its key frames")?;
                    let libs = self.libs.as_ref().ok_or("fl2va needs IG_MXH3_PILLOW_LIBS")?;
                    let g = canvas_geometry(job.req.short_edge, job.req.duration_seconds, run.canvas.0, run.canvas.1)?;
                    shape_has_evidence_for(Task::Fl2va, &g, run.files.len())?;
                    let fi: Vec<i64> = job.keyframes.iter().map(|k| k.frame_index).collect();
                    let host = prepare_host(&req, &g, &KeyframeSet { frame_indices: &fi, files: &run.files },
                                            job.imgvid_noise_aug, &self.tok, libs, self.world, self.rank)?;
                    let seq = host.packed.seq;
                    if host.ids.len() > self.text_cap || seq > self.seq_cap || seq % self.world != 0 {
                        return Err(format!("fl2va request of {} text rows (seq {seq}) exceeds the server's capacity \
                                            ({} rows, seq {})", host.ids.len(), self.text_cap, self.seq_cap));
                    }
                    let key = host.cache_key(self.device)?;
                    let hit = self.cache.contains(&key);
                    println!("FL2VA rank={} canvas={}x{} frames={} keyframes={} text={} seq={} cond={} patches={} \
                              noise_aug={} key={}", self.rank, g.width, g.height, g.frame_count, run.files.len(),
                             host.ids.len(), seq, host.cond_rows(), host.vision.patches, host.noise_aug, &key[..16]);
                    Ok(HostPart { t2va: None, fl2va: Some(Box::new(host)), ref2va: None, key, hit, encode: job.encode })
                }
                Task::Fl2va => Err("task 'fl2va' is not served by mxh3 (t2va only)".into()),
                Task::Ref2va if self.dit == DitModel::Ref2va || self.combined => {
                    // G8a: the ref2va host orchestration (gated bitwise in g8a3_host_gate) from rank 0's run line
                    let run = rv.ok_or("a ref2va output without its run (conditions, materials, canvas)")?;
                    let libs = self.libs.as_ref().ok_or("ref2va needs IG_MXH3_PILLOW_LIBS")?;
                    let tools = crate::sgl_ref2va_host::Tools { ffmpeg: crate::sgl_ref2va::media_ffmpeg(), libs };
                    let mut htr = crate::sgl_ref2va_host::Trace::new();
                    htr.mark("host.parse");
                    let host = crate::sgl_ref2va_host::prepare_host_shared(&req, run, job.imgvid_noise_aug,
                        job.audio_noise_aug, &self.tok, &tools, self.world, self.rank, shared, audios)?;
                    htr.mark("host.prepare");
                    let g = host.prep.geometry;
                    shape_has_evidence_for(Task::Ref2va, &g, 0)?;
                    for geom in [&host.image_geom, &host.video_geom].into_iter().flatten() {
                        if let Some(why) = crate::sgl_vision::ref2va_plan_missing(geom)? {
                            return Err(format!("ref2va: {why}"));
                        }
                    }
                    let seq = host.packed.seq;
                    // G8b: a combined server runs ref2va in its R state, at ref2va's capacity
                    let (text_cap, seq_cap) = if self.combined { self.caps_r } else { (self.text_cap, self.seq_cap) };
                    if host.ids.len() > text_cap || seq > seq_cap || seq % self.world != 0 {
                        return Err(format!("ref2va request of {} text rows (seq {seq}) exceeds the server's capacity \
                                            ({} rows, seq {})", host.ids.len(), text_cap, seq_cap));
                    }
                    htr.mark("host.checks");
                    let key = host.cache_key(self.device);
                    htr.mark("host.key");
                    let hit = self.cache.contains(&key);
                    println!("REF2VA rank={} canvas={}x{} frames={} keyframes={} images={} videos={} audios={} text={} \
                              seq={} cond={} audio_cond={} image_patches={} video_patches={} key={}", self.rank, g.width,
                             g.height, g.frame_count, host.keyframes.len(), host.ref_images.len(), host.ref_videos.len(),
                             host.ref_audios.iter().filter(|a| a.n > 0).count(), host.ids.len(), seq, host.cond_rows(),
                             host.audio_cond_rows(), host.image_geom.as_ref().map(|g| g.patches).unwrap_or(0),
                             host.video_geom.as_ref().map(|g| g.patches).unwrap_or(0), &key[..16]);
                    Ok(HostPart { t2va: None, fl2va: None, ref2va: Some(Box::new(host)), key, hit, encode: job.encode })
                }
                t => Err(format!("task {t:?} is not served by mxh3")),
            }
        }

        /// G8b: the combined server's current state (None: a single-partition server or a dry rehearsal).
        fn state(&self) -> Option<State> {
            self.dev.as_ref()?.alt.as_ref().map(|c| c.state)
        }

        /// G8b: whether a combined server's earlier switch failed (no idle swap is tried again then).
        fn broken(&self) -> bool {
            self.dev.as_ref().and_then(|d| d.alt.as_ref()).map(|c| c.broken.is_some()).unwrap_or(false)
        }

        /// G8b: brings a combined server to `want` (nothing for a single-partition server, a dry rehearsal or
        /// `None`). Every rank takes the same control round trips whatever happens locally, so a local failure
        /// stops every rank before the swap-in collective. A failed switch marks the server broken: every later
        /// job fails (no silent fallback).
        fn switch(&mut self, link: &mut Link, job: &str, want: Option<State>) -> Result<(), String> {
            let (rank, world) = (self.rank, self.world);
            let Some(want) = want else { return Ok(()) };
            let Some(d) = self.dev.as_mut() else { return Ok(()) };
            let Some(mut c) = d.alt.take() else { return Ok(()) };
            // R4 S1a: a switch reallocates device memory; the previous request's encoder close (still copying from
            // the decoder's frames on rank 0) ends first
            let r = if c.state != want { d.dec.finish_pending() } else { Ok(()) }
                .and_then(|()| switch_state(d, &mut c, link, rank, world, job, want));
            if let Err(e) = &r {
                c.broken.get_or_insert_with(|| e.clone());
            }
            d.alt = Some(c);
            r
        }

        /// G8b P1a diagnosis: drains the device stream for `IG_MXH3_CACHE_TRACE=sync` (no device: nothing).
        fn trace_sync(&self) -> Result<(), String> {
            match self.dev.as_ref() {
                Some(d) => d.dits.ctx().ops().sync(),
                None => Ok(()),
            }
        }

        /// G8a: the visual-condition rows [cond_rows, 96] in packed order (zeros in a dry rehearsal).
        fn ref2va_cond_rows(&mut self, h: &Ref2vaHost) -> Result<Vec<f32>, String> {
            use crate::sgl_vae_enc as ve;
            let rank = self.rank;
            let Some(d) = self.dev.as_mut() else {
                return Ok(vec![0f32; h.cond_rows() * 96]);
            };
            let vae = d.vae.as_mut().ok_or("ref2va: the VAE encoder is not loaded")?;
            let (ops, ex) = (d.dits.ctx().ops(), d.dits.ctx().exchange());
            let mut clean = Vec::with_capacity(h.cond_rows() * 96);
            let frame = |vae: &mut ve::device::Encoder, rgb: &[u8], w: usize, hh: usize, clean: &mut Vec<f32>|
                -> Result<(), String> {
                let plan = ve::TilePlan::new(w, hh)?;
                let (lh, lw) = plan.latent_hw();
                let canvas = ve::preprocess(rgb, w, hh)?;
                let out = vae.encode_frame(ops, ex, rank, &canvas, &plan, &ve::posterior_noise(lh, lw))?;
                clean.extend(ve::cond_rows(&out.latent, lh, lw, &d.lmean, &d.lstd)?);
                Ok(())
            };
            for k in &h.keyframes {
                frame(vae, &k.data, k.width, k.height, &mut clean)?;
            }
            // reference images and videos in request (condition index) order
            let mut order: Vec<(usize, bool, usize)> = h.ref_images.iter().enumerate().map(|(i, (c, _))| (*c, false, i))
                .chain(h.ref_videos.iter().enumerate().map(|(j, v)| (v.index, true, j))).collect();
            order.sort();
            for (_, video, i) in order {
                if video {
                    let v = &h.ref_videos[i];
                    let vp = ve::VideoPlan::new(v.width, v.height, v.used)?;
                    if vp.latent_t != v.latent_t {
                        return Err(format!("ref2va video {}: VAE latent_t {} vs the layout's {}", v.index, vp.latent_t,
                                           v.latent_t));
                    }
                    let (t, lh, lw) = vp.latent_thw();
                    let out = vae.encode_video(ops, ex, rank, &v.frames, &vp, &ve::posterior_noise_video(t, lh, lw), false)?;
                    clean.extend(ve::video_cond_rows(&out.latent, t, lh, lw, &d.lmean, &d.lstd)?);
                } else {
                    let im = &h.ref_images[i].1;
                    frame(vae, &im.data, im.width, im.height, &mut clean)?;
                }
            }
            Ok(clean)
        }

        /// G8a: the reference audio rows [audio_cond_rows, 32]: rank 0 encodes every audio-bearing condition with
        /// samples (request order), then NCCL all-gathers its rows to every rank (zeros in a dry rehearsal). A
        /// status round trip after rank 0's encode keeps the ranks out of the all-gather when it failed.
        fn ref2va_audio_rows(&mut self, link: &mut Link, h: &Ref2vaHost, ct: &mut CacheTrace, job: &str)
                             -> Result<Vec<f32>, String> {
            use crate::sgl_audio_enc as ae;
            let n = h.audio_cond_rows() * 32;
            let (rank, world) = (self.rank, self.world);
            let Some(d) = self.dev.as_mut() else {
                return Ok(vec![0f32; n]);
            };
            if n == 0 {
                return Ok(Vec::new());
            }
            let encoded = if rank == 0 {
                (|| -> Result<Vec<f32>, String> {
                    let mut rows = Vec::with_capacity(n);
                    let enc = d.aenc.as_mut().ok_or("ref2va: the audio encoder is not loaded on rank 0")?;
                    for a in h.ref_audios.iter().filter(|a| a.n > 0) {
                        let (wave, t) = ae::preprocess(&a.wave, a.n)?;
                        if t as usize != a.t {
                            return Err(format!("ref2va audio {}: T {t} vs the layout's {}", a.index, a.t));
                        }
                        enc.encode(&wave, t, None)?;
                        rows.extend(ae::rows(&enc.latent()?, a.t, &d.astats.0, &d.astats.1)?);
                    }
                    if rows.len() != n {
                        return Err(format!("ref2va audio rows: {} values, the layout has {n}", rows.len()));
                    }
                    Ok(rows)
                })()
            } else {
                Ok(vec![0f32; n])
            };
            if ct.on() {
                if ct.sync() {
                    d.dits.ctx().ops().sync()?;
                }
                ct.mark(rank, job, "audio.encode");
            }
            let st = link.reduce_status(if encoded.is_ok() { 0 } else { 2 })?;
            ct.mark(rank, job, "audio.status");
            let rows = encoded?;
            if st != 0 {
                return Err("ref2va: rank 0 failed to encode the reference audio".into());
            }
            let (ops, ex) = (d.dits.ctx().ops(), d.dits.ctx().exchange());
            let send = ops.alloc(n * 4)?;
            let recv = ops.alloc(world * n * 4)?;
            ops.upload(&send, &rows.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            ex.all_gather_f32_async(send.as_ptr() as *const _, recv.as_ptr(), n, ops.stream_ptr())?;
            ops.sync()?;
            ct.mark(rank, job, "audio.gather");
            let mut b = vec![0u8; n * 4];
            ops.download(&mut b, &recv.view(0, n * 4)?)?;
            Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        }

        /// G8b: SGLang's `_decode_reference_video_shared` for one ref2va output. Rank 0 runs ffmpeg once per
        /// reference video into a memfd and sends `vshare ok <index>:<path>:<size>,...` (or `vshare err <message>`)
        /// on the control channel; every rank (rank 0 too) maps each memfd read-only; a status round trip says
        /// every rank has mapped, and only then does rank 0 close its descriptors (the mappings keep the pages).
        /// No per-rank decode fallback: any failure fails the request on every rank, logged
        /// `VSHARE_FAIL rank=<r> job=<id> error=<message>`. Logged `VSHARE rank=<r> job=<id> videos=<n> bytes=<sum>
        /// ms=<wall>` (+ ` sha256=<index>:<hex>,...` with IG_MXH3_VSHARE_SHA=1, diagnosis and rehearsals).
        fn share_videos(&mut self, link: &mut Link, job: &str, run: &Ref2vaRun,
                        pre: Option<Vec<(usize, crate::sgl_video_share::SharedDecode)>>)
                        -> Result<crate::sgl_video_share::SharedVideos, String> {
            use crate::sgl_video_share as vs;
            let t = Instant::now();
            let map_all = |items: &[(usize, String, usize)]| -> Result<vs::SharedVideos, String> {
                let mut sv = vs::SharedVideos::default();
                for (i, path, size) in items {
                    sv.insert(*i, vs::map(path, *size)?);
                }
                Ok(sv)
            };
            // rank 0: decode (R4 S1b-1: or take the prefetched decodes), send, map its own; ranks: receive, map
            let prefetched = pre.is_some();
            let (decodes, mine) = match link {
                Link::Lead(p) => {
                    let decodes = match pre {
                        Some(v) => Ok(v),
                        None => crate::sgl_ref2va_host::video_decode_argvs(run).and_then(|argvs| {
                            argvs.into_iter().map(|(i, argv)| {
                                vs::decode_to_memfd(crate::sgl_ref2va::media_ffmpeg(), &argv).map(|d| (i, d))
                            }).collect::<Result<Vec<_>, String>>()
                        }),
                    };
                    p.send_all(&vs::encode_line(&decodes))?;
                    let mine = match &decodes {
                        Ok(v) => map_all(&v.iter().map(|(i, d)| (*i, d.proc_path(), d.size)).collect::<Vec<_>>()),
                        Err(e) => Err(e.clone()),
                    };
                    (Some(decodes), mine)
                }
                Link::Rank(c) => {
                    let line = c.recv()?;
                    let mine = match vs::decode_line(&line) {
                        Ok(Ok(items)) => map_all(&items),
                        Ok(Err(e)) => Err(e),
                        Err(e) => Err(e),
                    };
                    (None, mine)
                }
            };
            let st = link.reduce_status(if mine.is_ok() { 0 } else { 2 })?;
            // G8b C-1: rank 0's ffmpeg spawn time (posix_spawn), summed over the videos; appended after sha256
            let spawn = decodes.as_ref().and_then(|d| d.as_ref().ok())
                .map(|v| format!(" spawn_ms={:.1}", v.iter().map(|(_, d)| d.spawn_ms).sum::<f64>()))
                .unwrap_or_default();
            drop(decodes); // every rank has mapped (or failed): rank 0 closes its memfds
            let rank = self.rank;
            match (mine, st) {
                (Ok(sv), 0) => {
                    let wall = ms(t); // the share alone, before the optional sha256 below
                    let sha = if std::env::var_os("IG_MXH3_VSHARE_SHA").is_some_and(|v| v == "1") {
                        let v: Vec<String> = sv.iter().map(|(i, b)| format!("{i}:{}", crate::sha256::sha256_hex(b))).collect();
                        format!(" sha256={}", v.join(","))
                    } else {
                        String::new()
                    };
                    let pf = if prefetched { " prefetched=1" } else { "" };
                    println!("VSHARE rank={rank} job={job} videos={} bytes={} ms={wall:.1}{sha}{spawn}{pf}", sv.len(),
                             sv.total_bytes());
                    Ok(sv)
                }
                (Ok(_), _) => {
                    let e = "another rank failed to map the shared reference video".to_string();
                    println!("VSHARE_FAIL rank={rank} job={job} error={e}");
                    Err(e)
                }
                (Err(e), _) => {
                    println!("VSHARE_FAIL rank={rank} job={job} error={}", e.replace('\n', " "));
                    Err(e)
                }
            }
        }

        /// G8b: SGLang's rank-0 reference audio (`audio_encoding.py` `_encode_references_from_plan`) for one ref2va
        /// output. Rank 0 decodes every audio-bearing condition once (waveforms kept for its audio encoder) and sends
        /// `ashare ok <index>:<n>,...` (or `ashare err <message>`) on the control channel; the other ranks take the
        /// sample counts and never decode a soundtrack. A status round trip makes every rank agree. No per-rank decode
        /// fallback: any failure fails the request on every rank, logged `ASHARE_FAIL rank=<r> job=<id> error=<message>`.
        /// Logged `ASHARE rank=<r> job=<id> audios=<n> samples=<sum> ms=<wall>` (+ on rank 0 with IG_MXH3_VSHARE_SHA=1
        /// ` sha256=<index>:<hex>,...` of each waveform's f32 bytes, diagnosis and rehearsals).
        fn share_audios(&mut self, link: &mut Link, job: &str, run: &Ref2vaRun,
                        pre: Option<crate::sgl_audio_share::SharedAudios>)
                        -> Result<crate::sgl_audio_share::SharedAudios, String> {
            use crate::sgl_audio_share as sa;
            let t = Instant::now();
            let prefetched = pre.is_some();
            let mine = match link {
                Link::Lead(p) => {
                    let decoded = match (pre, self.libs.as_ref()) {
                        (Some(a), _) => Ok(a),
                        (None, Some(libs)) => {
                            let tools = crate::sgl_ref2va_host::Tools { ffmpeg: crate::sgl_ref2va::media_ffmpeg(), libs };
                            crate::sgl_ref2va_host::decode_audios_shared(run, &tools)
                        }
                        (None, None) => Err("ref2va needs IG_MXH3_PILLOW_LIBS".to_string()),
                    };
                    p.send_all(&sa::encode_line(&decoded.as_ref().map(|a| a.lengths()).map_err(|e| e.clone())))?;
                    decoded
                }
                Link::Rank(c) => {
                    let line = c.recv()?;
                    match sa::decode_line(&line) {
                        Ok(Ok(items)) => Ok(sa::SharedAudios::from_lengths(&items)),
                        Ok(Err(e)) => Err(e),
                        Err(e) => Err(e),
                    }
                }
            };
            let st = link.reduce_status(if mine.is_ok() { 0 } else { 2 })?;
            let rank = self.rank;
            match (mine, st) {
                (Ok(a), 0) => {
                    let wall = ms(t);
                    let sha = if rank == 0 && std::env::var_os("IG_MXH3_VSHARE_SHA").is_some_and(|v| v == "1") {
                        let v: Vec<String> = a.iter().map(|(i, x)| {
                            let b: Vec<u8> = x.wave.as_deref().unwrap_or(&[]).iter().flat_map(|f| f.to_le_bytes()).collect();
                            format!("{i}:{}", crate::sha256::sha256_hex(&b))
                        }).collect();
                        format!(" sha256={}", v.join(","))
                    } else {
                        String::new()
                    };
                    let pf = if prefetched { " prefetched=1" } else { "" };
                    println!("ASHARE rank={rank} job={job} audios={} samples={} ms={wall:.1}{sha}{pf}", a.len(),
                             a.total_samples());
                    Ok(a)
                }
                (Ok(_), _) => {
                    let e = "another rank failed to take the shared reference audio".to_string();
                    println!("ASHARE_FAIL rank={rank} job={job} error={e}");
                    Err(e)
                }
                (Err(e), _) => {
                    println!("ASHARE_FAIL rank={rank} job={job} error={}", e.replace('\n', " "));
                    Err(e)
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[allow(clippy::too_many_arguments)]
        fn serve(&mut self, link: &mut Link, job: &str, body: &[u8], output: usize, mp4: &Path, kf: Option<&Fl2vaRun>,
                 rv: Option<&Ref2vaRun>, want: Option<State>) -> Result<Outcome, String> {
            // G8b: a combined server first takes the job's state (its own SWAP line; not in this output's times)
            self.switch(link, job, want)?;
            let t0 = Instant::now();
            // G8a job a: opt-in stage dumps (IG_MXH3_SEGDUMP_DIR; off by default, rank 0 writes)
            self.seg_seq += 1;
            let _segdump = crate::seg_dump::Guard::begin(self.rank, self.seg_seq, job)?;
            // G8b: SGLang's shared reference-video decode (rank 0 decodes into memfds, every rank maps them)
            // G8b P1a: IG_MXH3_PREP_TRACE also splits prep_ms itself (shares, host part)
            let mut prep_tr = crate::sgl_ref2va_host::Trace::new();
            prep_tr.mark("serve.begin");
            let ref2va_here = rv.is_some() && (self.dit == DitModel::Ref2va || self.combined);
            // R4 S1b-1: rank 0 takes the decodes done ahead for a ref2va job's first output (waiting if they are
            // still running); a failed prefetched decode is decoded again in place, as without the prefetch
            let (pre_v, pre_a) = match (&self.prefetch, ref2va_here && output == 0) {
                (Some(p), true) => match p.take(job) {
                    Some((v, waited)) => {
                        metrics().inc("inferground:mxh3_ref2va_prefetch_total", &[("result", "hit")], 1.0);
                        println!("PREFETCH_TAKE rank=0 job={job} hit=1 waited_ms={waited:.1} videos_ok={} audios_ok={}",
                                 v.videos.is_ok() as u8, v.audios.is_ok() as u8);
                        (v.videos.ok(), v.audios.ok())
                    }
                    None => {
                        metrics().inc("inferground:mxh3_ref2va_prefetch_total", &[("result", "miss")], 1.0);
                        println!("PREFETCH_TAKE rank=0 job={job} hit=0");
                        (None, None)
                    }
                },
                _ => (None, None),
            };
            let shared = match rv {
                Some(run) if ref2va_here => Some(self.share_videos(link, job, run, pre_v)?),
                _ => None,
            };
            prep_tr.mark("serve.vshare");
            // G8b: SGLang's rank-0 reference audio (rank 0 decodes every soundtrack once, the ranks get the lengths)
            let audios = match rv {
                Some(run) if ref2va_here => Some(self.share_audios(link, job, run, pre_a)?),
                _ => None,
            };
            prep_tr.mark("serve.ashare");
            let host = self.host_part(body, output, kf, rv, shared.as_ref(), audios.as_ref());
            prep_tr.mark("serve.host");
            let prep_ms = ms(t0);
            let mine = match &host {
                Ok(h) => h.hit as u8,
                Err(_) => 2,
            };
            let t1 = Instant::now();
            let mut ct = CacheTrace::new();
            let status = link.reduce_status(mine)?;
            ct.mark(self.rank, job, "status");
            let mut host = host?;
            if status == 2 {
                return Err("another rank failed to prepare the request".into());
            }
            let key = host.key.clone();
            let task = if host.fl2va.is_some() {
                Task::Fl2va
            } else if host.ref2va.is_some() {
                Task::Ref2va
            } else {
                Task::T2va
            };
            let rows = host.prep().token_ids.len();
            let n = rows * HIDDEN * 2;
            // Hit: the cached host value goes back to the device (d.text). Miss: the encoder writes d.text on
            // the device and its output is snapshotted into pinned host memory for the cache (a copy queued
            // on the same stream, read only by a later job, after this job's final sync).
            let mut encoder_q_stage = 0u8;
            let origin = if status == 1 {
                "hit"
            } else {
                let val = match self.dev.as_mut() {
                    Some(d) => {
                        let ids: Vec<i64> = host.prep().token_ids.iter().map(|&v| v as i64).collect();
                        let ops = d.dits.ctx().ops();
                        encoder_q_stage = match (&host.fl2va, &host.ref2va) {
                            (None, Some(h)) => {
                                // G8a: the vision tower's image call (rows from 0) and video call (rows after the
                                // image rows), each with the ledger's conv plan and checked SDPA plans, then the
                                // text model with both kinds of visual rows
                                let vis = d.vis.as_ref().ok_or("ref2va: the vision tower is not loaded")?;
                                let plans = crate::sgl_vision::ref2va_plans()?;
                                let image_rows = h.image_geom.as_ref().map(|g| g.tokens).unwrap_or(0);
                                let video_rows = h.video_geom.as_ref().map(|g| g.tokens).unwrap_or(0);
                                for (px, geom, row) in [(&h.image_px_bf16, &h.image_geom, 0), (&h.video_px_bf16, &h.video_geom, image_rows)] {
                                    let Some(g) = geom else { continue };
                                    let (engine, knobs) = crate::sgl_vision::ref2va_conv_plan(g.patches)?
                                        .ok_or(format!("ref2va: no vision conv plan for {} patches", g.patches))?;
                                    let conv = crate::sgl_vision::device::ConvPlan { engine, knobs: knobs.to_string() };
                                    let seen = vis.run_at(ops, d.dits.ctx().sgl(), d.dits.ctx().exchange(), px, g, &conv, row, None)?;
                                    if mxh3_kernels::fake::enabled() {
                                        println!("FAKE vision SDPA plan names not checked ({} patches, {} calls)", g.patches, seen.len());
                                        continue;
                                    }
                                    let calls = g.sdpa_calls();
                                    for (i, got) in seen.iter().enumerate() {
                                        let (_, b, l) = calls[i % calls.len()];
                                        match plans.sdpa.get(&(b, l)) {
                                            Some(want) if crate::sgl_vision::plan_key(want) == crate::sgl_vision::plan_key(got) => {}
                                            want => return Err(format!("vision attention ({b} x {l}) picked cuDNN plan {got}, the ledger has {want:?}")),
                                        }
                                    }
                                }
                                if crate::seg_dump::active() {
                                    // point 1: the vision tower's output rows (image rows, then video rows) and the
                                    // three deepstack features, read before the refiner reuses their scratch phase;
                                    // the host inputs the text model gets (ids, MRoPE positions)
                                    let vrows = image_rows + video_rows;
                                    ops.sync()?;
                                    let mut b = vec![0u8; vrows * HIDDEN * 2];
                                    if vrows > 0 {
                                        let nb = b.len();
                                        ops.download(&mut b, &vis.pooler.view(0, nb)?)?;
                                        crate::seg_dump::write("vision_pooler", &b, "bf16", &[vrows, HIDDEN])?;
                                        for (k, ds) in vis.ds.iter().enumerate() {
                                            let nb = b.len();
                                            ops.download(&mut b, &ds.view(0, nb)?)?;
                                            crate::seg_dump::write(&format!("vision_ds{k}"), &b, "bf16", &[vrows, HIDDEN])?;
                                        }
                                    }
                                    crate::seg_dump::write("host_ids", &crate::seg_dump::i64_bytes(&ids), "i64", &[ids.len()])?;
                                    let pos: Vec<i64> = h.positions.iter().flatten().copied().collect();
                                    crate::seg_dump::write("host_positions", &crate::seg_dump::i64_bytes(&pos), "i64", &[3, ids.len()])?;
                                    let meta = format!("{{\"image_rows\": {image_rows}, \"video_rows\": {video_rows}}}\n");
                                    crate::seg_dump::write("vision_rows", meta.as_bytes(), "u8", &[meta.len()])?;
                                }
                                d.enc.run_ref2va(ops, d.dits.ctx().sgl(), d.dits.ctx().exchange(), &ids, &h.positions,
                                                 &vis.pooler, [&vis.ds[0], &vis.ds[1], &vis.ds[2]], image_rows,
                                                 video_rows, ptr(&d.text), None)?
                            }
                            (None, None) => d.enc.run(ops, d.dits.ctx().sgl(), d.dits.ctx().exchange(), &ids, ptr(&d.text), None)?,
                            (Some(h), _) => {
                                // G2b: the vision tower (ledger conv plan for S; the SDPA plans it picks must be
                                // the ledger's), then the text model with the visual embeddings / deepstack
                                let vis = d.vis.as_ref().ok_or("fl2va: the vision tower is not loaded")?;
                                let b = h.canvases.len();
                                let (conv, sdpa) = vision_ledger(h.vision.patches, b, h.vision.patches / b)?;
                                let seen = vis.run(ops, d.dits.ctx().sgl(), d.dits.ctx().exchange(), &h.pixel_bf16, &h.vision, &conv, None)?;
                                // the fake device returns no plan names (nothing runs); the check is a device one
                                if mxh3_kernels::fake::enabled() {
                                    println!("FAKE vision SDPA plan names not checked (ledger {sdpa}, {} calls)", seen.len());
                                } else if let Some(bad) = seen.iter().find(|p| !crate::sgl_serve::same_cudnn_plan(p, &sdpa)) {
                                    return Err(format!("vision attention picked cuDNN plan {bad}, the ledger has {sdpa}"));
                                }
                                let visual = crate::sgl_encoder::device::Visual {
                                    embeds: &vis.pooler,
                                    ds: [&vis.ds[0], &vis.ds[1], &vis.ds[2]],
                                    runs: token_runs(&ids, IMAGE_TOKEN_ID),
                                };
                                d.enc.run_fl2va(ops, d.dits.ctx().sgl(), d.dits.ctx().exchange(), &ids, &h.positions, &visual,
                                                ptr(&d.text), None)?
                            }
                        };
                        let mut pinned = rt::Pinned::new(n)?;
                        let host = unsafe { std::slice::from_raw_parts_mut(pinned.as_mut_ptr() as *mut u8, n) };
                        ops.download(host, &d.text.view(0, n)?)?;
                        HostVal::Pinned(pinned, n)
                    }
                    None => HostVal::Plain(vec![0u8; n]),
                };
                println!("ENCODED rank={} job={job} key={} rows={rows} fa4_q_stage={encoder_q_stage}", self.rank,
                         &key[..16]);
                for k in self.cache.insert(key.clone(), n, val) {
                    println!("CACHE evict rank={} key={}", self.rank, &k[..16]);
                }
                "miss"
            };
            // G2b fl2va: the key frames through the video VAE encoder (every rank, tiles round-robin), their cond
            // rows (host), the noise aug and the initial [cond | target] image rows. A dry rehearsal uses zero rows.
            if let Some(h) = host.fl2va.as_mut() {
                let g = h.prep.geometry;
                let clean = match self.dev.as_mut() {
                    Some(d) => {
                        let vae = d.vae.as_mut().ok_or("fl2va: the VAE encoder is not loaded")?;
                        let plan = crate::sgl_vae_enc::TilePlan::new(g.width as usize, g.height as usize)?;
                        let (lh, lw) = plan.latent_hw();
                        let noise = crate::sgl_vae_enc::posterior_noise(lh, lw);
                        let mut clean = Vec::with_capacity(h.cond_rows() * 96);
                        for k in 0..h.canvases.len() {
                            let canvas = h.vae_input(k)?;
                            let out = vae.encode_frame(d.dits.ctx().ops(), d.dits.ctx().exchange(), self.rank, &canvas, &plan, &noise)?;
                            clean.extend(crate::sgl_vae_enc::cond_rows(&out.latent, lh, lw, &d.lmean, &d.lstd)?);
                        }
                        clean
                    }
                    None => vec![0f32; h.cond_rows() * 96],
                };
                h.set_cond_rows(&clean)?;
            }
            // G8a ref2va: the visual conditions through the video VAE encoder in packed order (key frames on the
            // target canvas, then reference images / videos in request order), the reference audio through the
            // audio VAE encoder on rank 0 with its rows all-gathered to every rank, then the noise augs and the
            // initial rows. A dry rehearsal uses zero rows.
            if let Some(h) = host.ref2va.as_mut() {
                if ct.on() {
                    if ct.sync() {
                        self.trace_sync()?;
                    }
                    ct.mark(self.rank, job, "text");
                }
                let clean = self.ref2va_cond_rows(h)?;
                ct.mark(self.rank, job, "vae");
                h.set_cond_rows(&clean)?;
                ct.mark(self.rank, job, "noise");
                let arows = self.ref2va_audio_rows(link, h, &mut ct, job)?;
                h.set_audio_rows(&arows)?;
                ct.mark(self.rank, job, "audio.rows");
                if !h.ready() {
                    return Err("ref2va: the condition rows are not all set".into());
                }
            }
            let HostPart { t2va, fl2va, ref2va, encode, .. } = host;
            let prep: &Prepared = match (&t2va, &fl2va, &ref2va) {
                (Some(p), _, _) => p,
                (None, Some(h), _) => &h.prep,
                (None, None, Some(h)) => &h.prep,
                (None, None, None) => unreachable!(),
            };
            // this request's packed geometry (R3-1 varlen: per request)
            let pos_all = &prep.entries["prep.img_position_ids"];
            let r = pos_all.len() / 12 / self.world;
            if pos_all.len() != r * self.world * 12 {
                return Err("position grid size is not a whole number of rows per rank".into());
            }
            let Some(d) = self.dev.as_mut() else {
                // dry rehearsal: no device work; rank 0 delivers the given MP4
                if status == 1 && self.cache.get(&key).map(|v| v.bytes().len()) != Some(n) {
                    return Err("cache entry vanished or has the wrong size".into());
                }
                let cache_ms = ms(t1);
                if self.rank == 0 {
                    // R3 G4 gate C2: IG_MXH3_DRY_OUTPUT_MS holds each output that long, so a later job stays queued
                    if let Some(hold) = std::env::var("IG_MXH3_DRY_OUTPUT_MS").ok().and_then(|v| v.parse::<u64>().ok()) {
                        std::thread::sleep(Duration::from_millis(hold));
                    }
                    std::fs::copy(self.dry_mp4.as_ref().unwrap(), mp4).map_err(|e| format!("dry copy: {e}"))?;
                }
                println!("DRY_DEVICE rank={} job={job} cache={origin}", self.rank);
                return Ok(Outcome { geometry: prep.geometry, cache: origin, prep_ms, cache_ms, refine_ms: 0.0,
                                    loop_ms: 0.0, decode_ms: 0.0, total_ms: ms(t0), finish: None });
            };
            // the DiT this task denoises with (refused by name when it is not resident)
            let lp = d.dits.for_task(task)?;
            let ops = lp.ops();
            if status == 1 {
                let val = self.cache.get(&key).ok_or("conditioning cache entry vanished")?;
                if val.bytes().len() != n {
                    return Err("cache entry size mismatch".into());
                }
                ops.upload(&d.text.view(0, n)?, val.bytes())?;
            }
            if ct.on() {
                if ct.sync() {
                    ops.sync()?;
                }
                ct.mark(self.rank, job, "text.upload");
            }
            let cache_ms = ms(t1);
            let t2 = Instant::now();
            // R3-1 varlen: switch the loop to this request's geometry first, then write its prompt rows and
            // RoPE table at that geometry.
            let sv: Vec<f64> = prep.sigmas_video.iter().map(|&v| v as f64).collect();
            let sa: Vec<f64> = prep.sigmas_audio.iter().map(|&v| v as f64).collect();
            let entries = &prep.entries;
            let get = |name: &str| entries.get(name).cloned().ok_or(format!("prepared request has no {name}"));
            lp.set_request(&get, &sv, &sa)?;
            if lp.geometry().1 != r {
                return Err(format!("loop rows {} != the request's {r}", lp.geometry().1));
            }
            let ops = lp.ops();
            if lp.prompt_buf().bytes() < rows * H * 2 || d.pos.bytes() < r * 12 {
                return Err(format!("prompt of {rows} tokens / {r} rows exceeds the server's buffers"));
            }
            if crate::seg_dump::active() {
                // point 2: the text encoder's rows the refiner reads (after a cache hit's upload too)
                ops.sync()?;
                let mut b = vec![0u8; rows * HIDDEN * 2];
                let nb = b.len();
                ops.download(&mut b, &d.text.view(0, nb)?)?;
                crate::seg_dump::write("text_encoder", &b, "bf16", &[rows, HIDDEN])?;
            }
            d.refiner.run(ops, lp.sgl(), ptr(&d.text), rows, ptr(lp.prompt_buf()), None)?;
            if crate::seg_dump::active() {
                // point 3: the refiner's output rows [rows, H]
                ops.sync()?;
                let mut b = vec![0u8; rows * H * 2];
                let nb = b.len();
                ops.download(&mut b, &lp.prompt_buf().view(0, nb)?)?;
                crate::seg_dump::write("refiner", &b, "bf16", &[rows, H])?;
            }
            ops.upload(&d.pos.view(0, r * 12)?, &pos_all[self.rank * r * 12..(self.rank + 1) * r * 12])?;
            aten::rope_table(ops.stream_ptr(), ptr(lp.cos_sin_buf()), ptr(&d.pos), ptr(&d.inv), r as i32, NF as i32)?;
            let refine_ms = ms(t2);
            let every = abort_gate_steps();
            let times = if every > 0 {
                let mut gate = || abort_gate(link, job);
                d.dec.run(&mut *lp, mp4, &prep.geometry, &encode, Some((every, &mut gate)))?
            } else {
                d.dec.run(&mut *lp, mp4, &prep.geometry, &encode, None)?
            };
            let finish = d.dec.take_finish();
            lp.ops().sync()?; // the miss path's host snapshot is complete before any later job reads it
            if mxh3_kernels::fake::enabled() {
                println!("FAKE_RUN rank={} job={job} output={output} cache={origin} task={} {}", self.rank,
                         if fl2va.is_some() { "fl2va" } else if ref2va.is_some() { "ref2va" } else { "t2va" },
                         mxh3_kernels::fake::stats());
            }
            if self.rank == 0 {
                let (free, total) = lp.ops().mem_info()?;
                self.peak_used = self.peak_used.max(total.saturating_sub(free));
                if let Some(c) = &d.alt {
                    // G8b: device memory in use after each output, by state (C1's F-state line)
                    println!("MEM rank=0 job={job} output={output} state={} used_mib={}", c.state.name(),
                             total.saturating_sub(free) >> 20);
                }
            }
            Ok(Outcome { geometry: prep.geometry, cache: origin, prep_ms, cache_ms, refine_ms, loop_ms: times.loop_ms,
                         decode_ms: times.decode_ms, total_ms: ms(t0), finish })
        }
    }

    pub fn rank(get: &dyn Fn(&str) -> Option<String>) {
        let num = |flag: &str, default: Option<usize>| -> usize {
            get(flag).map(|v| v.parse().unwrap_or_else(|_| panic!("bad {flag} {v}"))).or(default)
                .unwrap_or_else(|| panic!("{flag} is required"))
        };
        let path = |flag: &str| PathBuf::from(get(flag).unwrap_or_else(|| panic!("{flag} is required")));
        let (rank, world, device) = (num("--rank", None), num("--world", Some(8)), num("--device", None));
        // First, before any thread, CUDA context or weight load: SGLang's per-worker NUMA binding (CPU mask
        // + preferred memory node of the GPU, inherited by every later thread and by rank 0's ffmpeg).
        println!("NUMA_BIND rank={rank} device={device} {}", crate::sgl_numa::bind_to_gpu_node(device));
        let lead = rank == 0;
        if std::env::var_os("MXH3_NCCL_ID_FILE").is_none() {
            panic!("MXH3_NCCL_ID_FILE must name the NCCL rendezvous file");
        }
        let model = path("--model");
        let ffmpeg = get("--ffmpeg").expect("--ffmpeg is required");
        let ctl = path("--ctl");
        let out_dir = path("--out");
        let t_start = Instant::now();

        // ---- control channel first (rank 0 binds, the others connect) so a CPU rehearsal exercises it
        let listener = if lead {
            // the product store (all three flags) reloads an existing store dir; the bench server wants a fresh one
            let limits = match (get("--ttl-s"), get("--max-bytes"), get("--queue-limit")) {
                (None, None, None) => None,
                (Some(t), Some(b), Some(q)) => Some((t.parse::<u64>().expect("bad --ttl-s"),
                    b.parse::<u64>().expect("bad --max-bytes"), q.parse::<usize>().expect("bad --queue-limit"))),
                _ => panic!("--ttl-s, --max-bytes and --queue-limit go together"),
            };
            if limits.is_none() && out_dir.exists() {
                panic!("refusing: {} exists", out_dir.display());
            }
            let abs = std::path::absolute(&out_dir).unwrap_or_else(|e| panic!("{}: {e}", out_dir.display()));
            let _ = JOB_STORE.set(limits.map(|(ttl_s, max_bytes, queue_limit)| super::jobs::Limits {
                dir: abs, ttl_s, max_bytes, queue_limit }));
            std::fs::create_dir_all(&out_dir).unwrap_or_else(|e| panic!("{}: {e}", out_dir.display()));
            Some(UnixListener::bind(&ctl).unwrap_or_else(|e| panic!("bind {}: {e}", ctl.display())))
        } else {
            None
        };
        // the job record's file paths are absolute, like SGLang's os.path.abspath
        let out_dir = std::path::absolute(&out_dir).unwrap_or_else(|e| panic!("{}: {e}", out_dir.display()));
        let mut ctl_rank = None;
        if !lead {
            let deadline = Instant::now() + Duration::from_secs(600);
            let s = loop {
                match UnixStream::connect(&ctl) {
                    Ok(s) => break s,
                    Err(e) if Instant::now() < deadline => {
                        let _ = e;
                        std::thread::sleep(Duration::from_millis(200));
                    }
                    Err(e) => panic!("connect {}: {e}", ctl.display()),
                }
            };
            let mut c = Ctl { r: BufReader::new(s.try_clone().unwrap()), w: s };
            c.send(&format!("hello {rank}")).unwrap();
            ctl_rank = Some(c);
        }

        // ---- host preflight: tokenizer, VAE stats, the opened request
        let tok = Arc::new(crate::sgl_prep::load_tokenizer(&model.join("tokenizer"))
            .unwrap_or_else(|e| panic!("tokenizer: {e}")));
        let open_prompt = get("--open-prompt").expect("--open-prompt is required (the prompt length the server serves)");
        let open_ids = tokenize(&tok, &open_prompt).unwrap_or_else(|e| panic!("--open-prompt: {e}"));
        let stats = vae_stats(&model).unwrap_or_else(|e| panic!("VAE stats: {e}"));
        if let Some(refp) = get("--verify-stats") {
            let want = std::fs::read(&refp).unwrap_or_else(|e| panic!("{refp}: {e}"));
            assert_eq!(stats, want, "VAE stats from config.json differ from {refp}");
            println!("STATS rank={rank} IDENTICAL to {refp}");
        }
        let std_req = Request {
            prompt: open_prompt.clone(), short_edge: 768, aspect_ratio: "16:9".into(), duration_seconds: 5.0, steps: 50,
            flow_shift: 12.0, audio_flow_shift: 3.0, seed: 7,
        };
        let prep = prepare(&std_req, open_ids, world, rank).unwrap_or_else(|e| panic!("prepare: {e}"));
        let g = prep.geometry;
        let seq = prep.entries["prep.img_position_ids"].len() / 12;
        let rows = seq / world;
        let text_len = prep.token_ids.len();
        assert!(text_len <= MAX_TEXT, "--open-prompt has {text_len} tokens > {MAX_TEXT}");
        // buffers for the longest prompt at the largest served shape (`sgl_serve::serve_caps`). G2b: fl2va (default
        // on, IG_MXH3_FL2VA=0 off; needs the Pillow libraries its key frames decode with) widens them.
        let fd0 = FrontDoor::from_env().unwrap_or_else(|e| panic!("front door: {e}"));
        let libs = fd0.libs;
        // G8b: `combined` (both DiTs, F / R states) runs with FL2VA's DiT in its F state
        let (dit, combined) = match std::env::var(ENV_DIT).as_deref() {
            Err(_) | Ok("fl2va") => (DitModel::Fl2va, false),
            Ok("ref2va") => (DitModel::Ref2va, false),
            Ok("combined") => (DitModel::Fl2va, true),
            Ok(v) => panic!("{ENV_DIT}={v}: fl2va, ref2va or combined"),
        };
        if (dit == DitModel::Ref2va || combined) && (libs.is_none() || fd0.ref2va.is_none()) {
            panic!("{ENV_DIT}=ref2va / combined needs IG_MXH3_PILLOW_LIBS and IG_MXH3_REF2VA_WORKDIR");
        }
        let model_r = combined.then(|| PathBuf::from(std::env::var(ENV_REF2VA_MODEL)
            .unwrap_or_else(|_| panic!("{ENV_DIT}=combined needs {ENV_REF2VA_MODEL} (the Ref2VA partition directory)"))));
        if combined && (crate::sgl_mx::enabled() || crate::sgl_fa8::enabled()) {
            // their quantized weight copies are not in the swappable slabs
            panic!("{ENV_DIT}=combined: IG_MXH3_MXFP8 / IG_MXH3_FP8_ATTN are not supported");
        }
        let fl2va_on = std::env::var(ENV_FL2VA).map(|v| v != "0").unwrap_or(true);
        if combined && !fl2va_on {
            panic!("{ENV_DIT}=combined serves fl2va: {ENV_FL2VA}=0 is not supported");
        }
        let fl2va = dit == DitModel::Fl2va && fl2va_on && libs.is_some();
        let caps_r = crate::sgl_serve::serve_caps_ref2va();
        let crate::sgl_serve::ServeCaps { text_cap, nv_cap, na_cap, seq_cap } = if dit == DitModel::Ref2va {
            crate::sgl_serve::serve_caps_ref2va()
        } else {
            crate::sgl_serve::serve_caps(fl2va).unwrap_or_else(|e| panic!("serve caps: {e}"))
        };
        println!("PREFLIGHT rank={rank} open_prompt={open_prompt:?} geometry={g:?} text_len={text_len} rows={rows} \
                  max_text={MAX_TEXT} text_cap={text_cap} nv_cap={nv_cap} na_cap={na_cap} seq_cap={seq_cap} rows_cap={} \
                  fl2va={fl2va} ({ENV_FL2VA} {}, pillow libs {}) dit={} vae_tile_batches={:?}", seq_cap / world,
                 if fl2va_on { "on" } else { "off" }, if libs.is_some() { "set" } else { "not set" },
                 if combined { "combined" } else { dit.pipeline_dir() }, crate::sgl_serve::VAE_TILE_BATCHES);
        if combined {
            println!("PREFLIGHT rank={rank} combined ref2va_model={:?} R: text_cap={} nv_cap={} na_cap={} seq_cap={} \
                      rows_cap={}", model_r.as_ref().unwrap(), caps_r.text_cap, caps_r.nv_cap, caps_r.na_cap,
                     caps_r.seq_cap, caps_r.seq_cap / world);
        }

        let dry_mp4 = get("--dry-device").map(PathBuf::from);
        if dry_mp4.is_some() && std::env::var("CUDA_VISIBLE_DEVICES").map(|v| !v.is_empty()).unwrap_or(true) {
            panic!("--dry-device is a CPU rehearsal: CUDA_VISIBLE_DEVICES must be set and empty");
        }
        // G2b: --fake-device on (no-CUDA build, CUDA_VISIBLE_DEVICES empty): the whole device path runs on
        // mxh3_kernels::fake (every allocation / upload / download / view / collective range checked, kernels
        // counted, values meaningless, weight bytes not read after their header checks); rank 0's decoder still
        // pipes its (zero) frames through ffmpeg, so the container check sees the request's real shape.
        let fake = get("--fake-device").as_deref() == Some("on");
        if fake {
            if dry_mp4.is_some() {
                panic!("--fake-device and --dry-device exclude each other");
            }
            if std::env::var("CUDA_VISIBLE_DEVICES").map(|v| !v.is_empty()).unwrap_or(true) {
                panic!("--fake-device is a CPU rehearsal: CUDA_VISIBLE_DEVICES must be set and empty");
            }
            mxh3_kernels::fake::enable().unwrap_or_else(|e| panic!("--fake-device: {e}"));
            println!("FAKE_DEVICE rank={rank}: the device path runs on the fake device (sizes, views and ranges checked; \
                      values not; weight bytes not read)");
        }
        let dev = if dry_mp4.is_some() {
            println!("DRY_DEVICE rank={rank}: no device work, rank 0 copies {:?} per job", dry_mp4.as_ref().unwrap());
            None
        } else {
            Some(match &model_r {
                Some(mr) => load_combined(rank, world, device, &model, mr, &prep, text_len, rows,
                                          crate::sgl_serve::ServeCaps { text_cap, nv_cap, na_cap, seq_cap }, caps_r,
                                          &stats, &ffmpeg),
                None => load_device(rank, world, device, &model, &prep, text_len, rows, (seq_cap, nv_cap, na_cap), &stats,
                                    &ffmpeg, fl2va, text_cap, dit),
            })
        };
        println!("LOADED rank={rank} load_s={:.1}", t_start.elapsed().as_secs_f64());
        let mut me = Rank {
            rank, world, device, tok: tok.clone(), cache: Lru::new(CACHE_MAX_BYTES, CACHE_MAX_ENTRIES),
            dev, dry_mp4, seq_cap, peak_used: 0, fl2va, libs, text_cap, dit, seg_seq: 0, combined,
            caps_r: (caps_r.text_cap, caps_r.seq_cap), prefetch: None,
        };
        rank_main(&mut me, get, lead, listener, ctl_rank, out_dir, seq_cap, t_start);
    }

    /// The text encoder, the vision tower and the video VAE encoder of a server (G2b fl2va, G8a ref2va sizes);
    /// the caller sets the scratch phase. G8b: a combined server loads them twice (F and R sizes) through the
    /// content-addressed upload sink, so the second set's weights are the first's.
    #[allow(clippy::too_many_arguments)]
    fn load_encoders(ops: &mxh3_kernels::ops::Ops, te: &Checkpoint, model: &Path, rank: usize, device: usize,
                     fl2va: bool, ref2va: bool, text_cap: usize, seq_cap: usize,
                     memline: &dyn Fn(&mxh3_kernels::ops::Ops, &str))
                     -> (Encoder, Option<crate::sgl_vision::device::Vision>,
                         Option<crate::sgl_vae_enc::device::Encoder>) {
        let enc = if fl2va || ref2va {
            Encoder::load_with_capacity(ops, &te, rank, device as i32, LAYERS, text_cap)
        } else {
            Encoder::load(ops, &te, rank, device as i32, LAYERS)
        }.unwrap_or_else(|e| panic!("text encoder: {e}"));
        memline(ops, "text_encoder");
        // G2b: the vision tower (Qwen3-VL visual, TP 8, conv workspace 512 MiB) and the video VAE encoder sized for
        // the largest fl2va canvas
        let vis = if ref2va {
            // G8a: the image and video calls of one prompt write side by side (`Vision::run_at`)
            Some(crate::sgl_vision::device::Vision::load_with_outputs(ops, &te, rank,
                crate::sgl_vision::REF2VA_MAX_PATCHES, crate::sgl_encoder::REF2VA_MAX_ROWS,
                crate::sgl_vision::REF2VA_CONV_WS_BYTES).unwrap_or_else(|e| panic!("vision tower: {e}")))
        } else {
            fl2va.then(|| crate::sgl_vision::device::Vision::load(ops, &te, rank,
                crate::sgl_vision::FL2VA_MAX_PATCHES, crate::sgl_vision::VISION_CONV_WS_BYTES).unwrap_or_else(|e| panic!("vision tower: {e}")))
        };
        memline(ops, "vision");
        let vae = if ref2va {
            // G8a: key frames (fl2va canvases), reference images up to 2048 x 8192 (short edge 2048, ratio 1:4) and
            // reference video frames of the same bound; a video's latent values per channel are at most 4 x its cond
            // rows, which the sequence capacity bounds
            let big = [(2048usize, 8192usize), (8192, 2048)].map(|(w, h)| crate::sgl_vae_enc::TilePlan::new(w, h).unwrap());
            let max_tiles = big.iter().map(|p| p.tiles()).max().unwrap();
            let max_latent = big.iter().map(|p| p.latent_hw().0 * p.latent_hw().1).max().unwrap();
            Some(crate::sgl_vae_enc::device::Encoder::load_with_video(ops,
                &model.join("video_vae/source/model.safetensors"), max_tiles, max_latent, 4 * seq_cap)
                .unwrap_or_else(|e| panic!("VAE encoder: {e}")))
        } else { fl2va.then(|| {
            let plans: Vec<crate::sgl_vae_enc::TilePlan> = crate::sgl_serve::fl2va_canvases()
                .unwrap_or_else(|e| panic!("fl2va canvases: {e}")).iter()
                .map(|&(w, h)| crate::sgl_vae_enc::TilePlan::new(w as usize, h as usize)
                    .unwrap_or_else(|e| panic!("VAE tiles of {w}x{h}: {e}"))).collect();
            let max_tiles = plans.iter().map(|p| p.tiles()).max().unwrap();
            let max_latent = plans.iter().map(|p| p.latent_hw().0 * p.latent_hw().1).max().unwrap();
            crate::sgl_vae_enc::device::Encoder::load(ops, &model.join("video_vae/source/model.safetensors"),
                                                            max_tiles, max_latent)
                .unwrap_or_else(|e| panic!("VAE encoder: {e}"))
        }) };
        (enc, vis, vae)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_device(rank: usize, world: usize, device: usize, model: &Path, prep: &Prepared, text_len: usize, rows: usize,
                   caps: (usize, usize, usize), stats: &[u8], ffmpeg: &str, fl2va: bool, text_cap: usize, dit: DitModel)
                   -> Dev {
        let ref2va = dit == DitModel::Ref2va;
        let (seq_cap, nv_cap, na_cap) = caps;
        // ---- device: loop (its communicator opens last inside), refiner, RoPE, decode
        let ck = Checkpoint::open(&model.join("transformer")).unwrap_or_else(|e| panic!("weights: {e}"));
        let zeros_prompt = vec![0u8; text_len * H * 2];
        let zeros_rope = vec![0u8; rows * 6 * NF * 2];
        let entries = &prep.entries;
        let getter = |name: &str| -> Result<Vec<u8>, String> {
            match name {
                "lay.prompt" => Ok(zeros_prompt.clone()),
                "lay.cos_sin" => Ok(zeros_rope.clone()),
                _ => entries.get(name).cloned().ok_or(format!("prepared request has no {name}")),
            }
        };
        let sv: Vec<f64> = prep.sigmas_video.iter().map(|&v| v as f64).collect();
        let sa: Vec<f64> = prep.sigmas_audio.iter().map(|&v| v as f64).collect();
        let cap = crate::sgl_loop::Capacity { seq: seq_cap, text: text_cap, nv: nv_cap, na: na_cap };
        let mut lp = Loop::open_with_capacity(rank, world, device, &getter, &sv, &sa, &ck, 50, Some(cap))
            .unwrap_or_else(|e| panic!("loop open: {e}"));
        // G8a: device memory in use after each part (total - free; the fake device counts its live allocations)
        let memline = |ops: &mxh3_kernels::ops::Ops, stage: &str| {
            if let Ok((free, total)) = ops.mem_info() {
                println!("LOADMEM rank={rank} stage={stage} used_mib={}", (total - free) >> 20);
            }
        };
        memline(lp.ops(), "loop");
        let te = Checkpoint::open(&model.join("text_encoder")).unwrap_or_else(|e| panic!("text encoder weights: {e}"));
        // G8a (Ref2VA): the working buffers of the phases of a request share one scratch arena (ops::scratch):
        // phase 0 = the encoders (vision tower, text encoder, video VAE encoder), phase 1 = the refiner. They run in
        // that order on the loop's stream, so a phase's buffers are dead before the next one writes; the arena
        // holds the larger phase. t2va / fl2va servers allocate as before.
        let phase = |p: Option<usize>| if ref2va {
            mxh3_kernels::ops::scratch::set_phase(p).unwrap_or_else(|e| panic!("{e}"));
        };
        phase(Some(SCRATCH_ENCODE));
        let (enc, vis, vae) = load_encoders(lp.ops(), &te, model, rank, device, fl2va, ref2va, text_cap, seq_cap, &memline);
        phase(None);
        memline(lp.ops(), "vae_encoder");
        // G8a: rank 0's audio VAE encoder, on its own ops / kernel handles (it borrows them for the process lifetime)
        let aenc = (ref2va && rank == 0).then(|| {
            let aops: &'static mxh3_kernels::ops::Ops = Box::leak(Box::new(mxh3_kernels::ops::Ops::open(device as i32)
                .unwrap_or_else(|e| panic!("audio encoder ops: {e}"))));
            let asgl: &'static mxh3_kernels::sgl::Sgl = Box::leak(Box::new(mxh3_kernels::sgl::Sgl::open(device as i32)
                .unwrap_or_else(|e| panic!("audio encoder kernels: {e}"))));
            crate::sgl_audio_enc::device::AudioEncoder::load(aops, asgl, &model.join("audio_vae/model.safetensors"),
                                                                   crate::sgl_audio_enc::MAX_T)
                .unwrap_or_else(|e| panic!("audio encoder: {e}"))
        });
        let astats = crate::sgl_audio_enc::latent_stats(&model.join("audio_vae/config.json"))
            .unwrap_or_else(|e| panic!("audio latent stats: {e}"));
        memline(lp.ops(), "audio_encoder");
        // video latents_mean / latents_std (the first 2 x 24 values of the stats)
        let f32s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        let (lmean, lstd) = (f32s(&stats[..24 * 4]), f32s(&stats[24 * 4..48 * 4]));
        // R2 FP8 step 1: IG_MXH3_MXFP8=1 runs SGLang's --quantization mxfp8 linears (default off).
        let mx_on = crate::sgl_mx::enabled();
        println!("PRECISION rank={rank} mxfp8={} fp8_attn={}", mx_on as u8,
                 match crate::sgl_fa8::mode() {
                     Some(crate::sgl_fa8::Mode::Shared) => "shared",
                     Some(crate::sgl_fa8::Mode::PerTensor) => "per_tensor",
                     None => "off",
                 });
        let refiner_mx = crate::sgl_mx::device::open_if_enabled(device as i32)
            .unwrap_or_else(|e| panic!("mxfp8 kernels: {e}"));
        phase(Some(SCRATCH_REFINE));
        let refiner = Refiner::load_mx(lp.ops(), &ck, text_cap, refiner_mx).unwrap_or_else(|e| panic!("refiner: {e}"));
        phase(None);
        memline(lp.ops(), "refiner");
        let inv = upload(lp.ops(), &ck.tensor("rope.inv_freq", "F32", NF).unwrap()).unwrap();
        let text = lp.ops().alloc(text_cap * HIDDEN * 2).unwrap();
        let pos = lp.ops().alloc(seq_cap / world * 12).unwrap();
        let dec = Decoder::load(rank, world, device, &model.join("video_vae/source/model.safetensors"),
                                &model.join("audio_vae/model.safetensors"), stats, ffmpeg, false)
            .unwrap_or_else(|e| panic!("decoder: {e}"));
        lp.ops().sync().unwrap();
        memline(lp.ops(), "decoder");
        // the arena, after every load and before anything runs (the warm-up included)
        let sizes = mxh3_kernels::ops::scratch::sizes();
        let arena = lp.ops().commit_scratch().unwrap_or_else(|e| panic!("scratch arena: {e}"));
        if let Some(a) = &arena {
            println!("SCRATCH rank={rank} encode_mib={} refine_mib={} arena_mib={}", sizes[SCRATCH_ENCODE] >> 20,
                     sizes[SCRATCH_REFINE] >> 20, a.bytes() >> 20);
        }
        memline(lp.ops(), "arena");
        // R2 C5: warm the loop's one-time costs at start (IG_MXH3_WARMUP=0 turns it off; all ranks agree
        // because the launcher gives every rank the same environment).
        if std::env::var("IG_MXH3_WARMUP").map(|v| v != "0").unwrap_or(true) {
            let ms = lp.warm_up().unwrap_or_else(|e| panic!("warm-up: {e}"));
            println!("WARMUP rank={rank} step0_ms={ms:.1}");
        } else {
            println!("WARMUP rank={rank} off");
        }
        memline(lp.ops(), "warmup");
        Dev { dits: Dits { resident: dit, lp }, enc, refiner, dec, inv, text, pos, vis, vae, lmean, lstd, aenc, astats,
              _arena: arena, alt: None }
    }

    /// G8b: the combined server's device, in its F state: both DiTs (each with its refiner) in their slabs, the
    /// encoders / refiner / loop buffers at the t2va / fl2va capacity, plus the R state's encoders (weights shared
    /// by content, working buffers in the scratch arena) and refiner, the arena's layout frozen off the device,
    /// this rank's page-locked shard of FL2VA's slab and its digests, and rank 0's audio VAE bytes.
    #[allow(clippy::too_many_arguments)]
    fn load_combined(rank: usize, world: usize, device: usize, model: &Path, model_r: &Path, prep: &Prepared,
                     text_len: usize, rows: usize, caps_f: crate::sgl_serve::ServeCaps,
                     caps_r: crate::sgl_serve::ServeCaps, stats: &[u8], ffmpeg: &str) -> Dev {
        use crate::sgl_r1::device::{with_sink, DedupTable, Sink};
        use mxh3_kernels::ops::{scratch, Ops, Slab};
        let ckf = Checkpoint::open(&model.join("transformer")).unwrap_or_else(|e| panic!("FL2VA weights: {e}"));
        let ckr = Checkpoint::open(&model_r.join("transformer")).unwrap_or_else(|e| panic!("Ref2VA weights: {e}"));
        // a slab holds every tensor of its DiT's checkpoint but the shared RoPE table, as stored (each 256 B
        // aligned), rounded up to `world` equal shards of whole MiB (the swap-in all-gather's unit)
        let slab_bytes = |ck: &Checkpoint| {
            let (_, b) = ck.stored_bytes(|n| n != "rope.inv_freq", scratch::ALIGN);
            b.div_ceil(world << 20) * (world << 20)
        };
        let (cap_f, cap_r) = (slab_bytes(&ckf), slab_bytes(&ckr));
        let shard_bytes = cap_f / world;
        // this rank's page-locked shard, allocated on a side thread while the weights load
        let t_pin = Instant::now();
        let pin = std::thread::spawn(move || -> Result<(rt::Pinned, f64), String> {
            rt::set_device(device as i32)?;
            let p = rt::Pinned::new(shard_bytes)?;
            Ok((p, ms(t_pin)))
        });
        let sops = Ops::open(device as i32).unwrap_or_else(|e| panic!("slab ops: {e}"));
        let mut slab_f = Slab::new(&sops, SLAB_FL2VA, cap_f).unwrap_or_else(|e| panic!("FL2VA slab: {e}"));
        let zeros_prompt = vec![0u8; text_len * H * 2];
        let zeros_rope = vec![0u8; rows * 6 * NF * 2];
        let entries = &prep.entries;
        let getter = |name: &str| -> Result<Vec<u8>, String> {
            match name {
                "lay.prompt" => Ok(zeros_prompt.clone()),
                "lay.cos_sin" => Ok(zeros_rope.clone()),
                _ => entries.get(name).cloned().ok_or(format!("prepared request has no {name}")),
            }
        };
        let sv: Vec<f64> = prep.sigmas_video.iter().map(|&v| v as f64).collect();
        let sa: Vec<f64> = prep.sigmas_audio.iter().map(|&v| v as f64).collect();
        let cap = |c: crate::sgl_serve::ServeCaps| crate::sgl_loop::Capacity {
            seq: c.seq_cap, text: c.text_cap, nv: c.nv_cap, na: c.na_cap,
        };
        // the loop on FL2VA's DiT, its weights in FL2VA's slab
        let mut lp = with_sink(&mut Sink::Slab(&mut slab_f), || {
            Loop::open_with_capacity(rank, world, device, &getter, &sv, &sa, &ckf, 50, Some(cap(caps_f)))
        }).unwrap_or_else(|e| panic!("loop open: {e}"));
        let memline = |ops: &Ops, stage: &str| {
            if let Ok((free, total)) = ops.mem_info() {
                println!("LOADMEM rank={rank} stage={stage} used_mib={}", (total - free) >> 20);
            }
        };
        memline(lp.ops(), "loop");
        let phase = |p: Option<usize>| scratch::set_phase(p).unwrap_or_else(|e| panic!("{e}"));
        let te = Checkpoint::open(&model.join("text_encoder")).unwrap_or_else(|e| panic!("text encoder weights: {e}"));
        let mut dd = DedupTable::default();
        // F: the fl2va sizes, plain allocations; R: the ref2va sizes, working buffers in the arena's encode phase
        let (enc, vis, vae) = with_sink(&mut Sink::Dedup(&mut dd), || {
            load_encoders(lp.ops(), &te, model, rank, device, true, false, caps_f.text_cap, caps_f.seq_cap, &memline)
        });
        memline(lp.ops(), "encoders_f");
        phase(Some(SCRATCH_ENCODE));
        let (enc_r, vis_r, vae_r) = with_sink(&mut Sink::Dedup(&mut dd), || {
            load_encoders(lp.ops(), &te, model, rank, device, false, true, caps_r.text_cap, caps_r.seq_cap, &memline)
        });
        phase(None);
        memline(lp.ops(), "encoders_r");
        println!("DEDUP rank={rank} hits={} hit_mib={} misses={} miss_mib={}", dd.hits, dd.hit_bytes >> 20, dd.misses,
                 dd.miss_bytes >> 20);
        // each refiner with its DiT: FL2VA's at the fl2va text capacity (plain buffers), Ref2VA's at ref2va's
        // (working buffers in the arena's refine phase)
        let refiner = with_sink(&mut Sink::Slab(&mut slab_f), || Refiner::load_mx(lp.ops(), &ckf, caps_f.text_cap, None))
            .unwrap_or_else(|e| panic!("FL2VA refiner: {e}"));
        memline(lp.ops(), "refiner_f");
        let mut slab_r = Slab::new(&sops, SLAB_REF2VA, cap_r).unwrap_or_else(|e| panic!("Ref2VA slab: {e}"));
        let dit_r = with_sink(&mut Sink::Slab(&mut slab_r), || lp.load_dit(&ckr, 50))
            .unwrap_or_else(|e| panic!("Ref2VA DiT: {e}"));
        phase(Some(SCRATCH_REFINE));
        let refiner_r = with_sink(&mut Sink::Slab(&mut slab_r), || Refiner::load_mx(lp.ops(), &ckr, caps_r.text_cap, None))
            .unwrap_or_else(|e| panic!("Ref2VA refiner: {e}"));
        phase(None);
        memline(lp.ops(), "dit_r");
        for (name, sl) in [("fl2va", &slab_f), ("ref2va", &slab_r)] {
            println!("SLAB rank={rank} dit={name} region={} cap_mib={} used_mib={}", sl.region(), sl.capacity() >> 20,
                     sl.used() >> 20);
        }
        // rank 0's audio encoder: R only (loaded on each switch from these bytes)
        let audio_path = model.join("audio_vae/model.safetensors");
        let audio = (rank == 0).then(|| {
            let aops: &'static Ops = Box::leak(Box::new(Ops::open(device as i32)
                .unwrap_or_else(|e| panic!("audio encoder ops: {e}"))));
            let asgl: &'static mxh3_kernels::sgl::Sgl = Box::leak(Box::new(mxh3_kernels::sgl::Sgl::open(device as i32)
                .unwrap_or_else(|e| panic!("audio encoder kernels: {e}"))));
            let bytes = std::fs::read(&audio_path).unwrap_or_else(|e| panic!("{}: {e}", audio_path.display()));
            (bytes, aops, asgl)
        });
        let astats = crate::sgl_audio_enc::latent_stats(&model.join("audio_vae/config.json"))
            .unwrap_or_else(|e| panic!("audio latent stats: {e}"));
        let f32s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        let (lmean, lstd) = (f32s(&stats[..24 * 4]), f32s(&stats[24 * 4..48 * 4]));
        let inv = upload(lp.ops(), &ckf.tensor("rope.inv_freq", "F32", NF).unwrap()).unwrap();
        let text = lp.ops().alloc(caps_f.text_cap * HIDDEN * 2).unwrap();
        let pos = lp.ops().alloc(caps_f.seq_cap / world * 12).unwrap();
        let dec = Decoder::load(rank, world, device, &model.join("video_vae/source/model.safetensors"),
                                &model.join("audio_vae/model.safetensors"), stats, ffmpeg, true)
            .unwrap_or_else(|e| panic!("decoder: {e}"));
        lp.ops().sync().unwrap();
        memline(lp.ops(), "decoder");
        // the arena's layout, frozen off the device (committed on each switch to R)
        let sizes = scratch::sizes();
        let arena_bytes = lp.ops().freeze_scratch().unwrap_or_else(|e| panic!("scratch arena: {e}"));
        println!("SCRATCH rank={rank} encode_mib={} refine_mib={} arena_mib={} committed=no", sizes[SCRATCH_ENCODE] >> 20,
                 sizes[SCRATCH_REFINE] >> 20, arena_bytes >> 20);
        // FL2VA's slab: this rank's shard to the page-locked copy, and the digests every swap-in is checked against
        let t = Instant::now();
        let (mut shard, pin_ms) = pin.join().unwrap_or_else(|_| panic!("pinned shard thread"))
            .unwrap_or_else(|e| panic!("pinned shard: {e}"));
        let wait_ms = ms(t);
        let t = Instant::now();
        let whole = slab_f.whole().unwrap();
        lp.ops().download(shard.slice_mut(shard_bytes), &whole.view(rank * shard_bytes, shard_bytes).unwrap())
            .unwrap_or_else(|e| panic!("shard copy: {e}"));
        let copy_ms = ms(t);
        let t = Instant::now();
        let sample = slab_digest(lp.ops(), whole, world, shard_bytes, false).unwrap_or_else(|e| panic!("digest: {e}"));
        let full = (std::env::var(ENV_SWAP_VERIFY).as_deref() == Ok("full"))
            .then(|| slab_digest(lp.ops(), whole, world, shard_bytes, true).unwrap_or_else(|e| panic!("digest: {e}")));
        println!("PIN rank={rank} shard_mib={} pin_ms={pin_ms:.1} wait_ms={wait_ms:.1} copy_ms={copy_ms:.1} \
                  digest_ms={:.1} sample={} full={}", shard_bytes >> 20, ms(t), &sample[..16],
                 full.as_deref().map(|f| &f[..16]).unwrap_or("off"));
        memline(lp.ops(), "combined_f");
        if std::env::var("IG_MXH3_WARMUP").map(|v| v != "0").unwrap_or(true) {
            let ms = lp.warm_up().unwrap_or_else(|e| panic!("warm-up: {e}"));
            println!("WARMUP rank={rank} step0_ms={ms:.1}");
        } else {
            println!("WARMUP rank={rank} off");
        }
        memline(lp.ops(), "warmup");
        let combined = Combined {
            state: State::F, broken: None, enc: enc_r, vis: vis_r, vae: vae_r, refiner: refiner_r, dit: dit_r,
            slab_f, _slab_r: slab_r, sops, shard, shard_bytes, sample, full, caps: [cap(caps_f), cap(caps_r)],
            arena: None, audio,
        };
        Dev { dits: Dits { resident: DitModel::Fl2va, lp }, enc, refiner, dec, inv, text, pos, vis, vae, lmean, lstd,
              aenc: None, astats, _arena: None, alt: Some(Box::new(combined)) }
    }

    #[allow(clippy::too_many_arguments)]
    fn rank_main(me: &mut Rank, get: &dyn Fn(&str) -> Option<String>, lead: bool, listener: Option<UnixListener>,
                 mut ctl_rank: Option<Ctl>, out_dir: PathBuf, seq_cap: usize, t_start: Instant) {
        let (rank, world) = (me.rank, me.world);
        let tok = me.tok.clone();

        // ---- rank 0: gather the ranks, then serve HTTP; the others: follow rank 0's jobs
        let mut link = if lead {
            let l = listener.unwrap();
            let mut conns = Vec::new();
            for _ in 1..world {
                let (s, _) = l.accept().unwrap_or_else(|e| panic!("accept: {e}"));
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut hello = String::new();
                r.read_line(&mut hello).unwrap();
                conns.push((hello.trim().strip_prefix("hello ").unwrap().parse::<usize>().unwrap(), s, r));
            }
            conns.sort_by_key(|c| c.0);
            assert!(conns.iter().enumerate().all(|(i, c)| c.0 == i + 1), "control channel ranks are not 1..{world}");
            Link::Lead(Peers { conns: conns.into_iter().map(|(_, s, r)| (s, r)).collect() })
        } else {
            Link::Rank(ctl_rank.take().unwrap())
        };
        // every rank loaded: a device barrier, then a control round trip
        if let Some(d) = &me.dev {
            d.dits.ctx().exchange().barrier().unwrap_or_else(|e| panic!("barrier after load: {e}"));
        }
        link.reduce_status(0).unwrap_or_else(|e| panic!("ready round trip: {e}"));
        if lead {
            let port: u16 = get("--port").expect("--port is required on rank 0").parse().expect("bad --port");
            let store: Store = Arc::new(Mutex::new(HashMap::new()));
            open_job_store(&store);
            let _ = LIVE_STORE.set(store.clone());
            // G2b: SGLang's POST surface, with this server's reservation (sgl_reserve) as the capacity check
            let fl2va = me.fl2va;
            let mut front = FrontDoor::from_env().unwrap_or_else(|e| panic!("front door: {e}"));
            let ref2va = me.dit == DitModel::Ref2va;
            let combined = me.combined;
            let reservation = crate::sgl_reserve::Reservation {
                rows_per_rank: seq_cap / world,
                encode_ws_bytes: if ref2va {
                    Task::Ref2va.encode_ws_bytes()
                } else if fl2va {
                    Task::Fl2va.encode_ws_bytes()
                } else {
                    0
                },
            };
            front.reservation = Some((reservation, world));
            // G8b: a combined server checks ref2va against its R state
            if combined {
                front.reservation_ref2va = Some(crate::sgl_reserve::Reservation {
                    rows_per_rank: me.caps_r.1 / world,
                    encode_ws_bytes: Task::Ref2va.encode_ws_bytes(),
                });
            }
            // G8a: only the Ref2VA (G8b: or combined) server runs ref2va jobs, whatever IG_MXH3_REF2VA_WORKDIR says
            if !ref2va && !combined {
                front.ref2va = None;
            }
            println!("FRONT pillow_libs={} remote_media={} local_media_root={:?} reservation={reservation:?} fl2va={fl2va}",
                     front.libs.is_some(), front.remote_media, front.local_media_root);
            println!("FRONT ref2va={ref2va} combined={combined} reservation_ref2va={:?} workdir={:?}",
                     front.reservation_ref2va, front.ref2va.as_ref().map(|t| t.workdir_root.clone()));
            let served = Arc::new(Served {
                served_model_name: get("--served-model-name").unwrap_or_else(|| "MiniMaxAI/MiniMax-H3".into()),
                front, fl2va, text_cap: me.text_cap, ref2va, combined,
                seq_cap, world,
                mxfp8: crate::sgl_mx::enabled(),
                fp8_attn: crate::sgl_fa8::enabled(),
                model_path: Path::new(&get("--model").unwrap_or_default()).parent()
                    .map(|p| p.display().to_string()).unwrap_or_default(),
            });
            started_at();
            let (tx, rx) = mpsc::channel::<String>();
            // R4 S1b-1: with IG_MXH3_PREFETCH_SHARES on the front door's queue goes through a relay that hands every
            // job id, in the same order, to the job loop and to the prefetch thread
            // (only a server that runs ref2va: the Ref2VA or the combined server; on by default on the Ref2VA server)
            let prefetch_on = crate::sgl_prefetch::on_from_env(ref2va && !combined)
                .unwrap_or_else(|e| panic!("{e}"))
                && (ref2va || combined);
            println!("PREFETCH_SHARES rank=0 on={}", prefetch_on as u8);
            let tx = if prefetch_on {
                let pf = Arc::new(crate::sgl_prefetch::Prefetch::<Prefetched>::default());
                me.prefetch = Some(pf.clone());
                let (tx_front, rx_front) = mpsc::channel::<String>();
                let (ptx, prx) = mpsc::channel::<String>();
                let to_loop = tx.clone();
                std::thread::spawn(move || {
                    for id in rx_front {
                        let _ = ptx.send(id.clone());
                        if to_loop.send(id).is_err() {
                            break;
                        }
                    }
                });
                let store = store.clone();
                std::thread::spawn(move || {
                    let libs = Libs::from_env().ok();
                    for id in prx {
                        // the admitted run, as the job loop builds it; anything else is not prefetched
                        let run = store.lock().unwrap().get(&id).and_then(|j| j.ref2va.clone())
                            .map(|adm| adm.ref2va.as_ref().ok_or_else(|| "ref2va job without its pre-queue".to_string())
                                .and_then(Ref2vaRun::from_pre));
                        let Some(run) = run else {
                            pf.forget(&id);
                            continue;
                        };
                        if !pf.begin(&id) {
                            continue;
                        }
                        let t = Instant::now();
                        let v = match &run {
                            Ok(r) => decode_shares(r, libs.as_ref()),
                            Err(e) => Prefetched { videos: Err(e.clone()), audios: Err(e.clone()) },
                        };
                        let bytes: usize = v.videos.as_ref().map(|d| d.iter().map(|(_, x)| x.size).sum()).unwrap_or(0);
                        println!("PREFETCH rank=0 job={id} videos={} bytes={bytes} audios={} ms={:.1}{}",
                                 v.videos.as_ref().map(|d| d.len()).unwrap_or(0),
                                 v.audios.as_ref().map(|a| a.len()).unwrap_or(0), ms(t),
                                 match (&v.videos, &v.audios) {
                                     (Err(e), _) | (_, Err(e)) => format!(" error={}", e.replace('\n', " ")),
                                     _ => String::new(),
                                 });
                        let _ = std::io::stdout().flush();
                        pf.finish(&id, v);
                    }
                });
                tx_front
            } else {
                tx
            };
            let out = Arc::new(out_dir.clone());
            let steps = me.dev.as_ref().map(|d| d.dits.ctx().step_events());
            let prog = Arc::new(Progress { steps: steps.clone(), device: me.device as i32 });
            // --host: the launcher passes server.host; the bench harness keeps the loopback default
            let host = get("--host").unwrap_or_else(|| "127.0.0.1".into());
            let http = TcpListener::bind((host.as_str(), port)).unwrap_or_else(|e| panic!("bind {host}:{port}: {e}"));
            {
                let (store, served, tok, out, prog) = (store.clone(), served.clone(), tok.clone(), out.clone(), prog.clone());
                std::thread::spawn(move || {
                    for s in http.incoming().flatten() {
                        let (store, served, tok, out, tx, prog) =
                            (store.clone(), served.clone(), tok.clone(), out.clone(), tx.clone(), prog.clone());
                        std::thread::spawn(move || handle(s, store, served, tok, out, tx, prog));
                    }
                });
            }
            println!("SERVING port={port} after_s={:.1}", t_start.elapsed().as_secs_f64());
            // G8b: the jobs queued behind the current one (a combined server looks at them after a ref2va)
            let mut pending: std::collections::VecDeque<String> = std::collections::VecDeque::new();
            let idle_ms: u64 = match std::env::var(ENV_SWAP_IDLE_MS) {
                Ok(v) => v.parse().unwrap_or_else(|_| panic!("{ENV_SWAP_IDLE_MS}={v:?}: milliseconds")),
                Err(_) => 1000,
            };
            if combined {
                println!("SWAP_IDLE_MS {idle_ms}");
            }
            // R4 S1a: rank 0's encoder closes and MP4 checks on their own threads (a dry rehearsal runs the same
            // threads around its copied MP4)
            let async_finish = crate::sgl_serve::device::async_finish_from_env()
                .unwrap_or_else(|e| panic!("{e}"));
            if let Some(d) = me.dev.as_mut() {
                d.dec.set_async_finish(async_finish);
            }
            println!("ASYNC_FINISH rank=0 on={}", async_finish as u8);
            let mut finishing: Vec<std::thread::JoinHandle<()>> = Vec::new();
            loop {
                finishing.retain(|h| !h.is_finished());
                if pending.is_empty() {
                    pending.extend(rx.try_iter());
                }
                // G8b: back to F when a combined server is idle in R after the grace
                // IG_MXH3_SWAP_IDLE_MS: a job arriving within it runs at once (a ref2va stays in R); one arriving
                // during the swap-back waits for it
                if pending.is_empty() && me.state() == Some(State::R) && !me.broken() && idle_ms > 0 {
                    let t = Instant::now();
                    match rx.recv_timeout(std::time::Duration::from_millis(idle_ms)) {
                        Ok(id) => {
                            pending.push_back(id);
                            println!("SWAP_GRACE rank=0 arrived_ms={:.1}", t.elapsed().as_secs_f64() * 1e3);
                            let _ = std::io::stdout().flush();
                            continue;
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                    pending.extend(rx.try_iter());
                }
                if pending.is_empty() && me.state() == Some(State::R) && !me.broken() {
                    // C1 posts its "during the swap-back" ref2va on this line
                    println!("SWAP_IDLE_BEGIN rank=0");
                    let _ = std::io::stdout().flush();
                    let line = serde_json::json!({ "state": State::F.name() }).to_string();
                    let r = (|| -> Result<(), String> {
                        if let Link::Lead(p) = &mut link {
                            p.send_all(&format!("swap {line}"))?;
                        }
                        let mine = me.switch(&mut link, "idle", Some(State::F));
                        let others = if let Link::Lead(p) = &mut link { p.recv_all()? } else { vec![] };
                        mine?;
                        if let Some(bad) = others.iter().find(|l| !l.starts_with("done ok")) {
                            return Err(format!("a rank failed: {bad}"));
                        }
                        Ok(())
                    })();
                    // the jobs that arrived while it ran (C1: a ref2va posted during the swap-back)
                    pending.extend(rx.try_iter());
                    match r {
                        Ok(()) => println!("SWAP_IDLE rank=0 ok queued={}", pending.len()),
                        Err(e) => println!("SWAP_IDLE rank=0 FAILED queued={} {e}", pending.len()),
                    }
                    let _ = std::io::stdout().flush();
                    continue;
                }
                let id = match pending.pop_front() {
                    Some(id) => id,
                    None => match rx.recv() {
                        Ok(id) => id,
                        Err(_) => break,
                    },
                };
                // R3 G4: a job deleted while queued is not run (SGLang runs it; the record is gone either way)
                let picked = store.lock().unwrap().get_mut(&id).map(|j| {
                    j.started = true;
                    j.clone()
                });
                let Some(job) = picked else {
                    if let Some(p) = &me.prefetch {
                        p.release(&id);
                    }
                    println!("JOB id={id} SKIPPED deleted before it started");
                    let _ = std::io::stdout().flush();
                    continue;
                };
                let body = String::from_utf8_lossy(&job.body).into_owned();
                let n = job.outputs.len();
                let t = Instant::now();
                let dry = me.dry_mp4.is_some();
                let res = (|| -> Result<(Vec<Outcome>, Vec<(String, String)>, f64), String> {
                    // G8a: on the Ref2VA server a t2va / fl2va job fails in the worker's partition admission stage
                    if let Some(why) = &job.partition_refusal {
                        return Err(why.clone());
                    }
                    // G8a ref2va: the run (conditions, material copies, canvas) every rank prepares from
                    let rv = match &job.ref2va {
                        None => None,
                        Some(adm) => Some(Ref2vaRun::from_pre(adm.ref2va.as_ref().ok_or("ref2va job without its pre-queue")?)?),
                    };
                    let rv_value = rv.as_ref().map(|r| r.to_value());
                    // G2b fl2va: the key frames as the job reads them (local files re-checked, fetched bytes kept from
                    // the POST), once per job; every rank gets them with the canvas resolved at POST
                    let kf = match &job.fl2va {
                        None => None,
                        Some(adm) => {
                            let libs = me.libs.as_ref().ok_or("fl2va needs IG_MXH3_PILLOW_LIBS")?;
                            let files = reload_keyframes(&adm.materials, libs)?;
                            Some(Fl2vaRun { canvas: (adm.geometry.width, adm.geometry.height), files })
                        }
                    };
                    // R4 E2: one memfd per job, held until every output has run (the ranks read it per run line)
                    let kf_share = kf.as_ref().map(|k| KeyframeMemfd::new(&k.files)).transpose()?;
                    let mut outcomes = Vec::with_capacity(n);
                    let mut fields: Vec<(String, String)> = Vec::with_capacity(n);
                    let mut probe_ms = 0.0;
                    // G8b: the state a combined server runs this job in (ref2va: R; t2va / fl2va: F)
                    let want = combined.then(|| if job.ref2va.is_some() { State::R } else { State::F });
                    for i in 0..n {
                        // R3 G3: output i, a whole request (prep, cache, loop, decode, encode) on every rank
                        if let Some(st) = &steps {
                            st.clear();
                        }
                        if abort_requested(&id) {
                            drain_finishes(&mut outcomes);
                            return Err(aborted(if i == 0 { "queue" } else { "encode" }));
                        }
                        if let Some(j) = store.lock().unwrap().get_mut(&id) {
                            if i == 0 {
                                metrics().observe("inferground:mxh3_queue_time_seconds", &[], j.t_admit.elapsed().as_secs_f64());
                            }
                            j.done_outputs = i;
                            j.running = true;
                        }
                        let mut v = serde_json::json!({ "job": id, "body": body, "output": i });
                        if let (Some(k), Some(m)) = (&kf, &kf_share) {
                            v["canvas"] = serde_json::json!([k.canvas.0, k.canvas.1]);
                            v["keyframes_memfd"] = m.value();
                        }
                        if let Some(r) = &rv_value {
                            v["ref2va"] = r.clone();
                        }
                        if let Some(w) = want {
                            v["state"] = serde_json::json!(w.name());
                        }
                        let line = serde_json::to_string(&v).unwrap();
                        if let Link::Lead(p) = &mut link {
                            p.send_all(&format!("run {line}"))?;
                        }
                        let mp4 = PathBuf::from(&job.outputs[i]);
                        let mine = me.serve(&mut link, &id, &job.body, i, &mp4, kf.as_ref(), rv.as_ref(), want);
                        let others = if let Link::Lead(p) = &mut link { p.recv_all()? } else { vec![] };
                        let mut o = match mine {
                            Err(e) if e == crate::sgl_serve::ABORTED_DENOISE => {
                                drain_finishes(&mut outcomes);
                                return Err(aborted("denoise"));
                            }
                            r => r?,
                        };
                        if let Some(bad) = others.iter().find(|l| !l.starts_with("done ok")) {
                            return Err(format!("a rank failed: {bad}"));
                        }
                        if abort_requested(&id) {
                            // the output is decoded; the rest of the job is not run (its encoder closes first, so
                            // no file is written after the job's files are removed)
                            if let Some(rx) = o.finish.take() {
                                let _ = rx.recv();
                            }
                            drain_finishes(&mut outcomes);
                            return Err(aborted("encode"));
                        }
                        if let Some(j) = store.lock().unwrap().get_mut(&id) {
                            j.done_outputs = i + 1;
                            j.running = false;
                        }
                        if !async_finish {
                            let (f, p_ms, _) = check_mp4(&mp4, o.geometry, None, dry)?;
                            fields.push(f);
                            probe_ms += p_ms;
                        }
                        if n > 1 {
                            println!("OUTPUT id={id} index={i} of={n} cache={} loop_ms={:.1} decode_encode_ms={:.1} \
                                      rank0_total_ms={:.1}", o.cache, o.loop_ms, o.decode_ms, o.total_ms);
                        }
                        outcomes.push(o);
                    }
                    Ok((outcomes, fields, probe_ms))
                })();
                let peak_mb = me.dev.as_ref().map(|_| me.peak_used as f64 / (1u64 << 20) as f64);
                // R4 S1b-1: a ref2va job that failed before its first output took its decodes frees them here
                if let (Some(p), Some(_)) = (&me.prefetch, &job.ref2va) {
                    p.release(&id);
                }
                if async_finish {
                    // R4 S1a: the next job starts now; this thread waits for every output's encoder close, checks
                    // the MP4s in output order and concludes the job (a failed run concludes at once)
                    let (store, id, outputs) = (store.clone(), id.clone(), job.outputs.clone());
                    finishing.push(std::thread::spawn(move || {
                        let res = res.and_then(|(mut os, _, _)| {
                            let (mut fields, mut probe_ms, mut wait_ms) = (Vec::with_capacity(n), 0.0, 0.0);
                            for (o, mp4) in os.iter_mut().zip(&outputs) {
                                let (f, p_ms, w_ms) = check_mp4(Path::new(mp4), o.geometry, o.finish.take(), dry)?;
                                fields.push(f);
                                probe_ms += p_ms;
                                wait_ms += w_ms;
                            }
                            Ok((os, fields, probe_ms, Some(wait_ms)))
                        });
                        conclude_job(&store, &id, &outputs, res, ms(t), peak_mb);
                    }));
                } else {
                    conclude_job(&store, &id, &job.outputs, res.map(|(os, f, p)| (os, f, p, None)), ms(t), peak_mb);
                }
            }
            for h in finishing {
                let _ = h.join();
            }
            if let Some(d) = me.dev.as_mut() {
                if let Err(e) = d.dec.finish_pending() {
                    println!("ASYNC_FINISH rank=0 at exit: {e}");
                }
            }
        } else {
            let Link::Rank(_) = &link else { unreachable!() };
            loop {
                let line = match &mut link {
                    Link::Rank(c) => c.recv(),
                    _ => unreachable!(),
                };
                let line = match line {
                    Ok(l) => l,
                    Err(e) => {
                        println!("CONTROL rank={rank} closed: {e}");
                        std::process::exit(0);
                    }
                };
                // G8b: rank 0's idle swap-back on a combined server
                if let Some(msg) = line.strip_prefix("swap ") {
                    let v: serde_json::Value = serde_json::from_str(msg).unwrap();
                    let r = State::parse(v["state"].as_str().unwrap_or("")).and_then(|w| me.switch(&mut link, "idle", Some(w)));
                    let reply = match &r {
                        Ok(()) => "done ok swap".to_string(),
                        Err(e) => format!("done err {e}"),
                    };
                    if let Link::Rank(c) = &mut link {
                        c.send(&reply).unwrap();
                    }
                    continue;
                }
                let Some(msg) = line.strip_prefix("run ") else {
                    panic!("unexpected control line {line}");
                };
                let v: serde_json::Value = serde_json::from_str(msg).unwrap();
                let id = v["job"].as_str().unwrap().to_string();
                let body = v["body"].as_str().unwrap().as_bytes().to_vec();
                let output = v["output"].as_u64().unwrap_or(0) as usize;
                let dummy = out_dir.join(format!("rank{rank}-unused.mp4"));
                // a bad fl2va part still takes part in the status round trip (host_part fails, status 2)
                let kf = fl2va_run_of(&v);
                let rv = ref2va_run_of(&v);
                // G8b: the state rank 0 runs the job in (a bad part of the line still takes the switch's round trips,
                // so the ranks stay in step)
                let want = v.get("state").and_then(|s| s.as_str())
                    .map(|s| State::parse(s).unwrap_or_else(|e| panic!("control line: {e}")));
                let r = match (&kf, &rv) {
                    (Ok(k), Ok(r)) => me.serve(&mut link, &id, &body, output, &dummy, k.as_ref(), r.as_ref(), want),
                    (Err(e), _) | (_, Err(e)) => match me.switch(&mut link, &id, want) {
                        Err(se) => Err(se),
                        Ok(()) => link.reduce_status(2).and_then(|_| Err(format!("control line: {e}"))),
                    },
                };
                let reply = match &r {
                    Ok(o) => format!("done ok cache={} total_ms={:.1}", o.cache, o.total_ms),
                    Err(e) => format!("done err {e}"),
                };
                if let Ok(o) = &r {
                    println!("JOB id={id} rank={rank} cache={} prep_ms={:.1} cache_ms={:.2} refine_rope_layout_ms={:.2} \
                              loop_ms={:.1} decode_ms={:.1} total_ms={:.1}", o.cache, o.prep_ms, o.cache_ms, o.refine_ms,
                             o.loop_ms, o.decode_ms, o.total_ms);
                } else {
                    println!("JOB id={id} rank={rank} {reply}");
                }
                if let Link::Rank(c) = &mut link {
                    c.send(&reply).unwrap();
                }
            }
        }
    }

/// The library entry: runs [`rank`] and turns a start-up panic into a [`super::ServeError`].
pub(super) fn run(get: &dyn Fn(&str) -> Option<String>, stop: &super::Shutdown) -> Result<(), super::ServeError> {
    // shutdown (SIGTERM / SIGINT to the launcher, which passes it on): the rank leaves at once. Rank 0 first records
    // its unfinished jobs as failed with the restart error (cut_on_stop); the next start fixes up whatever it could
    // not (super::jobs::load). Finished jobs stay in the store.
    let _ = STOP.set(stop.clone());
    let watched = stop.clone();
    std::thread::spawn(move || {
        while !watched.is_triggered() {
            std::thread::sleep(Duration::from_millis(50));
        }
        println!("SHUTDOWN signal");
        cut_on_stop();
        let _ = std::io::stdout().flush();
        std::process::exit(0);
    });
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rank(get))).map_err(|p| {
        let msg = p.downcast_ref::<String>().cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "rank panicked".into());
        super::ServeError::Load(msg)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(dir: &Path, id: &str, status: &str, seq: u64, finished_at: Option<u64>) -> Job {
        let out = dir.join(format!("{id}.mp4"));
        std::fs::write(&out, b"partial").unwrap();
        let record = serde_json::json!({ "id": id, "object": "video", "model": "MiniMaxAI/MiniMax-H3", "status": status,
                                         "progress": 40, "created_at": 900, "size": "1280x720", "seconds": "5",
                                         "quality": "lossless", "file_path": out });
        job_of_saved(super::super::jobs::Saved { record, seq, outputs: vec![out.to_string_lossy().into_owned()],
                                                 finished_at })
    }

    fn on_disk(dir: &Path, id: &str) -> serde_json::Value {
        let b = std::fs::read(dir.join(format!("{id}.job.json"))).unwrap();
        serde_json::from_slice::<super::super::jobs::Saved>(&b).unwrap().record
    }

    /// testkit video.restart: a stop with a running job whose worker then reports the stop's own error.
    #[test]
    fn jobs_cut_by_a_stop_read_as_restarted_on_disk_and_after_the_restart() {
        use super::super::jobs::{load, shutdown_begun, RESTART_ERROR};
        let d = std::env::temp_dir().join(format!("mxh3-rank-stop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let mut st: HashMap<String, Job> = HashMap::new();
        for j in [job(&d, "r1", "in_progress", 1, None), job(&d, "q2", "queued", 2, None),
                  job(&d, "c3", "completed", 3, Some(950)), job(&d, "x4", "in_progress", 4, None)] {
            persist_to(&d, &j);
            st.insert(j.id.clone(), j);
        }
        // the stop: rank 0 marks the store and cuts what has not finished
        shutdown_begun(&d, 1000);
        let mut cut = cut_unfinished(&mut st, 1000);
        cut.sort();
        assert_eq!(cut, ["q2", "r1", "x4"]);
        for id in &cut {
            persist_to(&d, &st[id]);
        }
        // then the running job's worker fails with the stop's CUDA error
        let internal = job_failure_message("request r1", "sdpa: execute failed with message: err 4 driver shutting \
                                            down != cudaSuccess, and code: CUDNN_STATUS_EXECUTION_FAILED_CUDART");
        record_failure(st.get_mut("r1").unwrap(), internal.clone(), true, 1001);
        persist_to(&d, &st["r1"]);
        // a failure written as the stop began, before rank 0 saw the signal, keeps its text on disk until the restart
        let peer = job_failure_message("request x4", "a rank closed the control channel");
        record_failure(st.get_mut("x4").unwrap(), peer.clone(), false, 1000);
        persist_to(&d, &st["x4"]);
        assert_eq!(on_disk(&d, "x4")["error"]["message"], peer.as_str());
        for id in ["r1", "q2"] {
            let r = on_disk(&d, id);
            assert_eq!((r["status"].as_str(), r["error"]["message"].as_str()), (Some("failed"), Some(RESTART_ERROR)), "{id}");
            assert_eq!(r["file_path"], serde_json::Value::Null);
        }
        assert_eq!(on_disk(&d, "c3")["status"], "completed");
        // the restart: GET replies are the reloaded records
        let (saved, bad) = load(&d, 2000);
        assert!(bad.is_empty());
        let got: HashMap<String, serde_json::Value> =
            saved.into_iter().map(|s| { let j = job_of_saved(s); (j.id.clone(), j.value()) }).collect();
        for id in ["r1", "q2", "x4"] {
            let v = &got[id];
            assert_eq!(v["status"], "failed", "{id}");
            assert_eq!(v["error"], serde_json::json!({ "message": RESTART_ERROR }), "{id}");
            assert_eq!((&v["url"], &v["file_path"]), (&serde_json::Value::Null, &serde_json::Value::Null), "{id}");
            assert!(!d.join(format!("{id}.mp4")).exists(), "{id}: partial output removed");
        }
        assert_eq!(got["c3"]["status"], "completed");
        assert!(d.join("c3.mp4").exists());
        // outside a stop, a worker error keeps SGLang's scheduler text
        let mut j = job(&d, "e5", "in_progress", 5, None);
        record_failure(&mut j, internal.clone(), false, 3000);
        assert_eq!(j.value()["error"]["message"], internal.as_str());
        let _ = std::fs::remove_dir_all(&d);
    }
}
