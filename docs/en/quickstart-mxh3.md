# Quick start: MiniMax-H3 on 8x B200

This guide takes you from a clean host to a running MiniMax-H3 video server. One server on one
8-GPU node serves all three MiniMax-H3 tasks: `t2va` (text to video with audio), `fl2va` (video
with audio from a first and / or last key frame) and `ref2va` (video with audio from reference
images, videos and audio). The API follows SGLang 0.5.23's `/v1/videos` server; see
[api-mxh3.md](api-mxh3.md) for every route, field and difference.

## 1. Requirements

| Item | Requirement |
|---|---|
| GPUs | 8x NVIDIA B200 (183 GiB each), one node. The server always uses all eight GPUs; there is no smaller layout |
| Driver | Validated with NVIDIA driver 580.159.04 (CUDA 13.0). Building needs the CUDA 13.0 toolkit; see [build.md](build.md) for the dependency matrix |
| Host memory | About 92 GiB resident for the whole server (the launcher and its eight rank processes) at its peak, measured during start-up and the four example requests below; the host's available memory dropped by up to 103 GiB. Add what the operating system and other processes use, plus 10% headroom |
| Disk | Weights about 210 GB for the default service (`FL2VA/` and the Ref2VA transformer). The build tree takes about 3 GB (`inferground-kernels/` next to the binary alone about 2.3 GB) and the download cache under `~/.cache/inferground/downloads` about 1.9 GB |
| Weights | The MiniMax-H3 checkpoint in diffusers format: [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), under the MiniMax H3 Community License Agreement on its model card. InferGround does not distribute the weights |
| `ffprobe` / `ffmpeg` | Version 6.0 or newer, on `PATH` or set with `media.ffprobe` / `media.media_ffmpeg`. Validated with Ubuntu's `ffmpeg` 6.1.1 (package version `6.1.1-3ubuntu5`). Used to read the reference videos and audio of `ref2va` requests, as SGLang does; see below |

**License of the weights.** MiniMax licenses the weights under the [MiniMax H3 Community License Agreement](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) (copy: [LICENSES/MiniMax-H3.LICENSE](../../LICENSES/MiniMax-H3.LICENSE)). It is not an open-source license, and using the model in any way means accepting it. InferGround does not distribute the weights. Read the whole license, including its acceptable use policy (Exhibit A), before you download or deploy the model. This summary does not replace it:

- **Territory.** The license covers the whole world except the European Union, the United Kingdom, the Republic of Korea and the United States of America. It does not allow using the model or its outputs in those places; MiniMax asks anyone there to contact it about a separate license.
- **Commercial use.** If your commercial products and services generate more than 20 million US dollars (or the equivalent) in yearly revenue, you need separate, prior written authorization from MiniMax. A commercial product or service that uses the model must prominently display "MiniMax H3" in its user interface.
- **Other AI models.** You may not use the model or its outputs to improve any AI model other than MiniMax H3 and its derivatives.
- **Serving other people.** Before you give others access, you must bind them to terms at least as protective as section V and Exhibit A, and tell them those terms apply. You must also run safeguards against prohibited uses and outputs, and give people a way to report violations. This server does not filter prompts or outputs, so these are yours to add.

The license notes that the model's text encoder is Qwen3-VL-32B, under Apache-2.0.

Download about 210 GB, which is all the default service needs:

```bash
hf download MiniMaxAI/MiniMax-H3 --include "FL2VA/*" --local-dir MiniMax-H3
hf download MiniMaxAI/MiniMax-H3 --include "Ref2VA/transformer/*" --local-dir MiniMax-H3
```

A server started with `--task ref2va` needs all of `Ref2VA/` instead (`--include "Ref2VA/*"`), which repeats the shared text encoder and VAEs; `FL2VA/` and `Ref2VA/` together are about 288 GB.

### Run-time host prerequisites

- The NVIDIA driver (`libcuda.so.1`), found by the dynamic loader. No CUDA toolkit is needed at
  run time: cuDNN, cuBLAS, NVRTC, NCCL and the other GPU libraries come from the pinned wheels the build unpacks
  into `inferground-kernels/runtime/`, and the binary finds them there.
- `ffprobe` and `ffmpeg` 6.0 or newer, the first ones on `PATH` unless the configuration file sets
  `media.ffprobe` / `media.media_ffmpeg`. The server reads `ref2va` reference videos and audio with them,
  the same way SGLang does, and runs them without `LD_LIBRARY_PATH` / `LD_PRELOAD`. The default service
  (and a `ref2va`-only service) checks at start that both run and report 6.0 or newer, and refuses to
  start otherwise; a `t2va` or `fl2va` service does not need them. Byte-identical `ref2va` outputs were
  validated with Ubuntu 24.04's `ffmpeg` 6.1.1-3ubuntu5. With any other build (or after a security update
  of that package) the server still starts, and logs one line `WARN media tools differ from the validated
  Ubuntu ffmpeg 6.1.1-3ubuntu5 (...)`: reference video / audio decoding is then not guaranteed to be
  byte-identical to SGLang.
- The MP4 output is encoded by a pinned static `ffmpeg` 4.2.2 (the build of the `imageio-ffmpeg`
  0.5.1 wheel that SGLang uses), which the build downloads into `inferground-kernels/runtime/`.
  The server runs it as a separate process. That `ffmpeg` is licensed under GPL-3.0-or-later.
  InferGround does not distribute it; if you pass on a build directory or an image made from it, you
  distribute that `ffmpeg` and must meet its license. Remove the NVIDIA CuTe DSL runtime
  (`inferground-kernels/runtime/cutlass-dsl/`) first: it must not be redistributed. You can point `media.ffmpeg` in the configuration
  file at another `ffmpeg`, but then the output is **not guaranteed to be byte-identical** to
  SGLang's, and the server logs a warning at start.

## 2. Build

```bash
git clone https://github.com/InferGround/inferground.git
cd inferground
./build.sh --model mxh3 --hw b200x8
./target/release/inferground info
```

From a clean clone, the build took about 2 minutes on our host, restricted to 32 cores. The first
build downloads about 1.9 GB of pinned third-party inputs (the runtime wheels and the mxh3 kernel
release asset), checks each by SHA-256 and needs network access; a later build reuses the download
cache under `~/.cache/inferground/downloads`. Some inputs are under NVIDIA's own license terms,
which you accept by downloading them. The build needs `nvcc` from CUDA 13.0 or newer (validated
with 13.0.88; found on `PATH`, under `CUDA_HOME` or at `/usr/local/cuda/bin/nvcc`) and a C++
compiler (validated with GCC 13.3).

`inferground info` prints the compiled-in model, hardware profile, CUDA architecture, the
capabilities of the build (`tasks`, `world`, `merged_service`, `api`) and whether
`inferground-kernels/` next to the binary is complete (`kernels ok`); `info --check` exits
non-zero when it is not.

- For an offline build, put the release assets in a directory and pass `--mirror DIR` (or set
  `INFERGROUND_ARTIFACT_MIRROR`) together with `--offline`; see
  [build.md](build.md#third-party-build-inputs).
- When building from a source tarball rather than a git checkout, set `INFERGROUND_GIT_SHA` to
  the 40-digit release commit.

## 3. Serve

```bash
./target/release/inferground serve --model-path /path/to/MiniMax-H3 --port 30000
```

`--model-path` is the checkpoint root, the directory that holds `FL2VA/` and `Ref2VA/`. The
launcher starts eight rank processes (one per GPU); rank 0 serves HTTP. The server listens on
`127.0.0.1:30000` by default; `--host 0.0.0.0` accepts remote clients.

Start-up takes about 2 to 3 minutes (130 to 161 s measured): the server loads both diffusion transformers, warms up, and
only then opens its port. Until then connections are **refused** (not answered with 503), so a
start-up probe must tolerate refused connections. The server is ready when
`curl http://127.0.0.1:30000/health` returns 200.

The default configuration is the release one:

| Setting | Default | Meaning |
|---|---|---|
| `server.task` (`--task`) | `all` | One merged service for every task. The FL2VA transformer serves `t2va` and `fl2va`; the server switches to the Ref2VA transformer for `ref2va` jobs and back after `mxh3.swap_idle_ms` (1000 ms) without another `ref2va` job. `t2va`, `fl2va` or `ref2va` serves one task only |
| `mxh3.ref2va_prefetch` | `true` | While a job runs, rank 0 decodes the next queued `ref2va` job's reference media |
| `mxh3.async_finish` | `true` | Rank 0 finishes the MP4 (encoder wait, file check) on a separate thread while the next job starts |
| `jobs.store_dir` | `outputs` | Job records and output MP4s; kept across restarts |
| `jobs.ttl_s` | `86400` | A finished job is removed after this many seconds; `0` keeps jobs |
| `jobs.max_bytes` | 100 GiB | The oldest finished jobs are removed when the store grows beyond this; `0` = no cap |
| `jobs.queue_limit` | `256` | Queued jobs at most; more get 429 |

Jobs run one at a time on all eight GPUs, in arrival order. Every option can be set in a TOML file
passed with `--config` (tables `[server]`, `[jobs]`, `[mxh3]`, `[media]`);
`inferground serve --print-config` prints the merged configuration, and with `--model-path` also
checks it without starting anything:

```bash
./target/release/inferground serve --print-config --model-path /path/to/MiniMax-H3
```

### Stopping

Press Ctrl-C, or send SIGTERM or SIGINT to the `inferground serve` process. The launcher passes
the signal on to every rank; each rank stops at once and the launcher exits 0 once all eight have
exited (about 10 s measured, most of it the GPUs releasing their memory). If one rank exits on its
own, the launcher stops the others. Jobs that had not finished are marked `failed` with
`server restarted before the job finished` at the next start; finished jobs stay in the store.

## 4. Send requests

A request creates a job and returns at once with `status: "queued"`. Poll the job until it is
`completed` (or `failed`), then download the MP4. The examples write the request to `req.json`
and use `jq`.

```bash
id=$(curl -s http://127.0.0.1:30000/v1/videos -H 'Content-Type: application/json' -d @req.json | jq -r .id)
until s=$(curl -s http://127.0.0.1:30000/v1/videos/$id | jq -r .status); [ "$s" = completed ] || [ "$s" = failed ]; do sleep 2; done
curl -s -o out.mp4 http://127.0.0.1:30000/v1/videos/$id/content
```

The output is an H.264 + AAC MP4 at 24 fps (32 kHz stereo audio). Unless a request sets them, the
server uses SGLang's defaults: 50 denoising steps, seed 42, quality `lossless`.

### Text to video (`t2va`)

```json
{
  "prompt": "A red fox walks through a snowy pine forest at dusk, snow crunching under its paws",
  "task": "t2va",
  "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5},
  "seed": 1000
}
```

### Key frames to video (`fl2va`)

The first frame (`frame_index: 0`), the last frame (`-1`) or both:

```json
{
  "prompt": "The lighthouse keeper opens the door and steps out into the wind",
  "task": "fl2va",
  "conditions": [
    {"type": "image", "role": "keyframe", "frame_index": 0, "uri": "/path/to/first_frame.png"}
  ],
  "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5}
}
```

### Reference video and audio (`ref2va`)

```json
{
  "prompt": "Follow the motion and appearance of <Video 1> while moving the scene to a quiet moonlit room, and use <Audio 1> as the sound reference with coherent timing.",
  "task": "ref2va",
  "conditions": [
    {"type": "video_audio", "role": "reference", "uri": "/path/to/reference.mp4"}
  ],
  "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 4},
  "num_inference_steps": 8
}
```

### Several references (`ref2va`)

Images, videos and audio can be combined; the prompt refers to them as `<Picture n>`,
`<Video n>` and `<Audio n>` in the order they appear. As on the model card, a request takes at
most 12 files: up to 9 images, 3 videos and 3 audio clips. The server answers 400 to a request
over any of these limits:

```json
{
  "prompt": "<Subject 1> is the woman in <Picture 1>. She walks across the market of <Picture 2>; the camera moves as in <Video 1>, and her voice follows <Audio 1>. She says: <d>[English] The festival starts at sunset.</d>",
  "task": "ref2va",
  "conditions": [
    {"type": "image", "role": "reference", "uri": "/path/to/person.png"},
    {"type": "image", "role": "reference", "uri": "/path/to/market.png"},
    {"type": "video", "role": "reference", "uri": "/path/to/camera_move.mp4"},
    {"type": "audio", "role": "reference", "uri": "/path/to/voice.wav"}
  ],
  "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5}
}
```

A `uri` may be a path on the server host, `file://`, `http(s)://`, or a `data:` URL. Remote URLs
are fetched by default; if untrusted clients can reach the server, set `mxh3.remote_media = false`
and `mxh3.local_media_root` (see [api-mxh3.md](api-mxh3.md#6-differences-from-sglang-0523)).

### Outputs on another machine

The same request gives the same MP4, byte for byte, when it is repeated on one machine in the same state. For
requests with image or video inputs (`fl2va`, `ref2va`), do not count on that on another machine, or after the
number of active NVLink links per GPU has changed: the content of the video and its sound can drift.
Text-to-video requests (`t2va`) were not affected in our tests.

The number of links per GPU decides how many channels NCCL uses: 32 with 18 links and 34 with 17 links on our
node. The channels decide in which order the values of the 8 GPUs are added up, and in floating point another
order gives slightly different sums. SGLang uses NCCL in the same way, and its outputs change too.

We saw this on one of our own nodes, where one link of each GPU was turned off between 2026-12-13 and
2026-12-25. After that, all outputs with image or video inputs differed from the earlier ones, with the
2026.12.14 build as well as the 2026.12.28 one; the frames we looked at were of normal quality. SGLang
0.5.23 changed on the same requests, and its new outputs equal ours byte for byte. When NCCL chose its
channels as for 18 links again, our outputs of all eight `ref2va` test cases were the earlier files, byte for
byte. We did not repeat that check for `fl2va`. To compare two servers, run both on the same machine in the
same state.

## 5. Check the installation

```bash
./target/release/inferground info --check
```

`info --check` exits 0 when the binary and `inferground-kernels/` match and nothing is missing.
Then send the `t2va` request of [Send requests](#4-send-requests): it should complete with an MP4 of 124 frames (5 s at
24 fps) with an AAC soundtrack. The testkit suites of the other models do not cover MiniMax-H3 in
this release.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `curl: (7) Failed to connect` right after start | The server opens its port only after loading and warm-up (2 to 3 minutes); wait |
| `kernel artifacts ... have stamp ... but this binary expects ...` | The binary and `inferground-kernels/` come from different builds; rebuild with `./build.sh --model mxh3 --hw b200x8` |
| `inferground-kernels/STAMP missing` | `inferground-kernels/` next to the binary is missing or incomplete; rebuild |
| `this binary was built without the mxh3 service` | The binary was built without the `serve` feature (a CPU-only build); build with `./build.sh --model mxh3 --hw b200x8` |
| A start-up error beginning `media.ffprobe:` or `media.media_ffmpeg:` that says `ref2va needs ffprobe >= 6.0` (or `ffmpeg`) | No `ffprobe` / `ffmpeg` on `PATH`, or the one found is older than 6.0 or a snapshot build without a version number. Install `ffmpeg` 6.0 or newer (`apt install ffmpeg` on Ubuntu 24.04), or set `media.ffprobe` / `media.media_ffmpeg` to a released 6.0 or newer build |
| `WARN media tools differ from the validated Ubuntu ffmpeg 6.1.1-3ubuntu5` at start | The server runs; `ref2va` reference decoding is not guaranteed to be byte-identical to SGLang. Expected with any `ffmpeg` other than Ubuntu 24.04's `6.1.1-3ubuntu5` |
| 400 `ref2va accepts at most ... (model card limit), got ...` | The request has more `ref2va` reference files than the model card allows (12 in all; 9 images, 3 videos, 3 audio clips). Split the references across requests or drop some |
| A `ref2va` job fails reading its reference media | Check that the configured `ffprobe` / `ffmpeg` can read the file (`ffprobe <file>`) |
| `media.ffmpeg = ... is not the pinned imageio-ffmpeg 4.2.2 build` at start | The configuration points `media.ffmpeg` at another encoder; outputs are not guaranteed to be byte-identical to SGLang's |
| 429 responses | The job queue is full (`jobs.queue_limit`) |
| `rank N exited with ...` | A rank process failed; the launcher stops the others. Its output is in the launcher's log, each line prefixed with `rank=N` |
