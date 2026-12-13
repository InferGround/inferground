# MiniMax-H3 video API (8x B200)

This page describes the HTTP API of `inferground serve` for MiniMax-H3. It follows the SGLang 0.5.23
multimodal video server (`/v1/videos`); every difference is listed in
[Differences from SGLang](#6-differences-from-sglang-0523). To build and start the server, see
[quickstart-mxh3.md](quickstart-mxh3.md).

One server on one 8-GPU node serves all three MiniMax-H3 tasks: `t2va` (text to video and audio),
`fl2va` (first / last key frames) and `ref2va` (reference images, videos and audio). The default
merged service keeps the FL2VA DiT resident and swaps to the Ref2VA DiT for `ref2va` jobs. Jobs run
one at a time, in arrival order.

## 1. Routes

| Method | Path | What it does |
|---|---|---|
| POST | `/v1/videos` | Create a job (JSON or `multipart/form-data`); answers at once with the job object, `status: "queued"` |
| GET | `/v1/videos` | List jobs: `after`, `limit` (default 20, 1..100), `order` (`asc` / `desc`, default `desc`) |
| GET | `/v1/videos/{id}` | Get a job |
| DELETE | `/v1/videos/{id}` | Delete a job; **aborts it if it has not finished** (see [Differences from SGLang](#6-differences-from-sglang-0523)) |
| GET | `/v1/videos/{id}/content` | Download the MP4; `?variant=i` (default 0) picks output `i` of an `n > 1` job |
| GET | `/v1/models`, `/v1/models/{model}` | The model card (OpenAI-compatible, with SGLang's diffusion fields) |
| GET | `/health`, `/health_generate` | Readiness: 200 `{"status":"ok"}`; 503 `{"status":"unhealthy","error":...}` once the backend has failed |
| GET | `/liveness` | 200 `{"status":"ok"}` while HTTP answers |
| GET | `/server_info`, `/model_info`, `/models` | Discovery fields, as in SGLang (`/models` is deprecated there too) |
| GET | `/metrics` | Prometheus metrics, **on by default** (see [Metrics](#5-metrics)) |

An unknown path gets 404 `{"detail":"Not Found"}`. A known path with the wrong method gets 405
`{"detail":"Method Not Allowed"}`. HTTP/1.1 keep-alive is supported (the idle timeout is 5 s, as in
uvicorn), and so are `Expect: 100-continue` and chunked request bodies. A request body may be up to
64 MiB (413 above that).

## 2. Creating a job

The request fields, their checks, their order and the error texts are SGLang 0.5.23's MiniMax-H3
ones:

```json
{
  "prompt": "A lighthouse at dusk, waves breaking, gulls calling",
  "task": "t2va",
  "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5},
  "conditions": [],
  "seed": 42,
  "n": 1
}
```

- `task` is required: `t2va`, `fl2va` or `ref2va`.
- `target.duration_seconds` must be in [4, 15]. Output is 24 fps, and the frame count is aligned up
  to 17n + 5 (5 s gives 124 frames).
- `target.aspect_ratio`:
  - `t2va` / `ref2va`: `auto` (= 16:9), `21:9`, `16:9`, `4:3`, `1:1`, `3:4` or `9:16`;
  - `fl2va`: any integer `W:H` from 1:4 to 4:1, or `auto` (from the key frame).
- `conditions` carries the media:
  - `fl2va`: 1–2 `{"role":"keyframe","type":"image","uri":...,"frame_index":0|-1}`;
  - `ref2va`: references (`image`, `video`, `video_audio`, `audio`), optionally with key frames.
    At most 12 files in all, of which at most 9 images (key frames included), 3 videos (`video` or
    `video_audio`) and 3 audio clips, the limits of the MiniMax-H3 model card. A request over any of
    them gets 400 before it is queued and before any media is read, naming the kind, its limit and
    the count, for example `{"detail": "ref2va accepts at most 9 image references (model card limit), got 10"}`.
- A `uri` may be a local path, `file://`, `http(s)://`, `data:<mime>;base64,...`, `base64://` or
  `tar+offset://`. Images: JPEG, PNG or WEBP. Containers: mov, mp4, m4a, 3gp, 3g2, mj2, matroska,
  webm, wav, mp3, flac, ogg.
- `n`: 1..10 outputs, with seeds `seed`, `seed+1`, ...
- Fields the model refuses (`num_frames`, `fps`, `guidance_scale`, `negative_prompt`, ...) get 400
  with SGLang's text.

Errors at admission:
- 400 `{"detail": "<text>"}`: a bad field or unusable media;
- 422 `{"detail": [...]}`: a multipart field of the wrong type;
- 429: the queue is full (see [Differences from SGLang](#6-differences-from-sglang-0523));
- 503 `{"error": ...}`: the backend has failed.

A failure inside the job leaves the job `failed`, with `error.message` in SGLang's form
`Model generation failed. Error from scheduler: Error executing request <id>: <message>`.

**Multipart.** It follows SGLang's surface. The typed form fields (`n`, `seed`, `width`, ...) are
parsed as FastAPI would. `task`, `target`, `conditions` and the other model fields are JSON text.
`extra_body` / `extra_params` are merged in, and undeclared fields are dropped. Uploaded files
(`input_reference`, `video_reference`) are not read, and neither is `reference_url`: MiniMax-H3
takes media only from `conditions[i].uri`, as in SGLang.

## 3. The job object

SGLang's `VideoResponse`: `id`, `object: "video"`, `model`, `status`
(`queued` → `in_progress` → `completed` | `failed`; `deleted` in a DELETE answer), `progress` (0..100,
at most 99 until completed), `created_at`, `completed_at`, `expires_at`, `size` (`WxH`), `seconds`,
`quality`, `file_path`, `file_paths`, `num_outputs`, `peak_memory_mb`, `inference_time_s`, `error`.

The output is H.264 + AAC MP4 (yuv420p, 24 fps, 32 kHz stereo).

## 4. Configuration that changes the API

`[jobs]` in the configuration file (`inferground serve --config FILE.toml`; `serve --print-config` prints
the merged values):

| Key | Default | Meaning |
|---|---|---|
| `store_dir` | `outputs` | Job records and MP4s |
| `input_dir` | `inputs/uploads` | Copies of reference media for `ref2va` |
| `ttl_s` | 86400 | A finished job is kept this long (seconds), then removed; 0 keeps jobs forever |
| `max_bytes` | 100 GiB | Finished jobs whose files exceed this in total are removed, oldest first; 0 = no cap |
| `queue_limit` | 256 | Queued jobs at most; a POST beyond it gets 429; 0 = no limit |

## 5. Metrics

`GET /metrics` uses the Prometheus text format, on by default. The names start with
`inferground:mxh3_`. The SGLang counterparts are only present with `--enable-metrics`:

| inferground | Type | Labels | SGLang 0.5.23 counterpart |
|---|---|---|---|
| `inferground:mxh3_num_queue_reqs` | gauge | | `sglang:diffusion_num_queue_reqs` |
| `inferground:mxh3_num_running_reqs` | gauge | | `sglang:diffusion_num_running_reqs` |
| `inferground:mxh3_requests_total` | counter | `status` = completed, failed, aborted | `sglang:diffusion_requests_total` |
| `inferground:mxh3_request_latency_seconds` | histogram | `status` | `sglang:diffusion_request_latency_seconds` |
| `inferground:mxh3_queue_time_seconds` | histogram | | `sglang:diffusion_queue_time_seconds` |
| `inferground:mxh3_stage_latency_seconds` | histogram | `stage` = prep, cache, refine_rope_layout, denoise, decode_encode, probe | `sglang:diffusion_stage_host_latency_seconds` |
| `inferground:mxh3_aborts_total` | counter | `phase` = queue, denoise, encode | none |
| `inferground:mxh3_rejected_requests_total` | counter | `code` = 400, 422, 429, 500, 503 | none |
| `inferground:mxh3_jobs_stored` | gauge | | none |
| `inferground:mxh3_dit_swaps_total` | counter | `to` = fl2va, ref2va | none (an SGLang server holds one DiT) |
| `inferground:mxh3_ref2va_prefetch_total` | counter | `result` = hit, miss | none |
| `inferground:mxh3_jobs_swept_total` | counter | `reason` = ttl, capacity | none |

The histogram buckets run from 10 ms to 1200 s.

- `dit_swaps_total` counts DiT state switches of the combined server (`server.task = "all"`): one per
  switch, including the switch back to FL2VA after the idle time (`mxh3.swap_idle_ms`).
- `ref2va_prefetch_total` counts the first output of each ref2va job while `mxh3.ref2va_prefetch` is on:
  `hit` when the reference decodes came from the prefetch, `miss` when they were decoded in place.
- `jobs_swept_total` counts finished jobs the store removed: `ttl` when the job outlived `ttl_s`,
  `capacity` when the oldest jobs went to bring the store under `max_bytes`. Jobs removed by DELETE are not
  counted here.
- Every label value of `aborts_total`, `dit_swaps_total`, `ref2va_prefetch_total` and `jobs_swept_total` is
  exported from start-up, at 0.

## 6. Differences from SGLang 0.5.23

| Topic | SGLang 0.5.23 | inferground |
|---|---|---|
| DELETE | Drops the record only. A running job keeps running and its files stay. | **Unlike SGLang, DELETE aborts a job that has not finished and frees the GPUs.** A queued job never starts. A denoising job stops within two gates of its loop (a gate every 5 of the 50 steps). A job in decode / encode stops after the current output. The job's files are removed. The response body is SGLang's (`status: "deleted"`). Aborts are counted per phase in `/metrics`. There is no separate cancel route. |
| Job store | In memory: lost on restart, outputs kept forever, `expires_at` never set | Records saved next to the outputs in `store_dir`, reloaded on restart. A job that had not finished when the server stopped becomes `failed` with `server restarted before the job finished`. TTL and byte cap (see [Configuration that changes the API](#4-configuration-that-changes-the-api)), `expires_at` set. DELETE removes the files. |
| Queue limit | None | `queue_limit` (default 256), 429 `{"detail": ...}` beyond it |
| `/metrics` | Only with `--enable-metrics` | On by default, names in [Metrics](#5-metrics) |
| Model card | `owned_by: "sglang"` | `owned_by: "inferground"`; `/server_info` reports this server's version and `sp_size` 8 |
| Start-up | HTTP answers during warm-up (`/health` 503, other requests wait) | HTTP opens after loading and warm-up. Until then connections are refused, so use a start-up probe that tolerates refused connections. |
| Multipart uploads | Saved to the uploads directory (not read by MiniMax-H3) | Not saved |
| Request body | No limit | 64 MiB |
| `ref2va` reference files | No limit (a request with 15 files is served) | The model card's limits: at most 12 files, of which at most 9 images, 3 videos and 3 audio clips; 400 beyond them (vLLM-Omni 0.34.0 checks the same limits) |
| `target.short_edge` | Any value (100 gives a 192x96 job). The server logs a warning for any value other than 768, the only short edge MiniMax publishes recipes and reference outputs for: quality at other sizes is not covered by any MiniMax or SGLang measurement | 240 or more (see [Limits](#8-limits)); 400 below it, with a text naming the limit. Below 240 a canvas side is under the 256 px video-VAE tile, a path not checked byte for byte against SGLang |
| Output encoder | The ffmpeg found at run time | The pinned imageio-ffmpeg 4.2.2 build. With another ffmpeg configured, the server logs that the output is not guaranteed to be byte-identical to the reference. |
| Reference media tools (`ref2va`) | `ffprobe` / `ffmpeg` from `PATH` | Same by default, or `media.ffprobe` / `media.media_ffmpeg`. Checked at start for version 6.0 or newer (default and `ref2va` services only). A build other than the validated Ubuntu `6.1.1-3ubuntu5` is accepted with a start-up `WARN`: reference decoding is then not guaranteed to be byte-identical. |
| Remote media | Fetched without restriction | Same by default. `mxh3.remote_media = false` refuses `http(s)` URIs, and `local_media_root` confines local paths. Turn both on if untrusted clients can reach the server. |

## 7. Status codes and error bodies

| Code | When | Body |
|---|---|---|
| 200 | A successful GET or DELETE; a POST that created a job | The job object, list or document of the route |
| 400 | A bad field, a field MiniMax-H3 refuses, or media that cannot be used | `{"detail": "<text>"}` (SGLang's text) |
| 404 | An unknown path, or an unknown job id | `{"detail": "Not Found"}` for a path; `{"detail": "<text>"}` for a job |
| 405 | A known path with the wrong method | `{"detail": "Method Not Allowed"}` |
| 413 | A request body above 64 MiB | `{"detail": "request body exceeds 67108864 bytes"}` |
| 422 | A multipart field of the wrong type | `{"detail": [ ... ]}` (FastAPI's validation list) |
| 429 | The job queue is full (`jobs.queue_limit`) | `{"detail": "Too many queued video jobs: the queue holds <n> (jobs.queue_limit); retry later"}` |
| 503 | The backend has failed (a rank exited); `/health` answers the same | `{"status": "unhealthy", "error": "<text>"}` on `/health`; `{"error": ...}` on a POST |

A job that fails after it was accepted is not an HTTP error: `GET /v1/videos/{id}` returns it with
`status: "failed"` and `error.message` (see [Creating a job](#2-creating-a-job)).

## 8. Limits

| Limit | Value |
|---|---|
| GPUs | One server on all 8 GPUs of one node; jobs run one at a time, in arrival order |
| Request body | 64 MiB |
| `ref2va` reference files | 12 in all: 9 images, 3 videos and 3 audio clips at most |
| Queued jobs | `jobs.queue_limit`, default 256 (0 = no limit) |
| Outputs per request | `n` (or `num_outputs_per_prompt`) 1..10 |
| Duration | 4..15 s, 24 fps |
| Smallest short edge | 240 px |
| Job list page | `limit` 1..100, default 20 |
| Finished jobs kept | `jobs.ttl_s` (default 24 h) and `jobs.max_bytes` (default 100 GiB) |
| Keep-alive idle timeout | 5 s |

## 9. Not applicable to MiniMax-H3

The cache features of the language models served by InferGround do not exist for MiniMax-H3: there
is no prefix cache, no host-memory or disk KV cache tier, no `/flush_cache` route and none of the
`--kv-*` options. The text encoder's conditioning cache works as in SGLang (the same key fields, so
a repeated prompt with the same media skips the text encoder); it has no route or setting.
Streaming, the OpenAI chat and completions routes and the Anthropic messages route are not served.
