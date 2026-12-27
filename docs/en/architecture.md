# Architecture overview

This page describes how a request flows through InferGround and where each
part lives in the source tree.

## One binary per model and hardware profile

The model and the hardware are Cargo features, chosen at build time
(`model-*` and `hw-*`, exactly one of each). The selection happens in a
single place, `crates/inferground/src/select.rs`, which aliases the chosen
model backend. Everything else, including the HTTP front end, the scheduler
interface and the cache framework, is generic over that backend and is
dispatched statically. There is no runtime model switch.

The official serving configuration of each model and hardware pair is
compiled in as its default. `--config FILE.toml` and the documented
command-line options override deployment settings only.

## Processes

```
inferground serve
  front end (HTTP, tokenizer, chat template, parsers, routing, cache index)
    |-- <model>-worker worker --rank 0   (GPU 0)
    |-- <model>-worker worker --rank 1   (GPU 1)
    ...
    `-- <model>-worker worker --rank 7   (GPU 7)
```

- Workers are named after the model the binary serves: `glm53-worker`,
  `dsv4pro-worker` or `dsv41f-worker`. `ps`, `top`, `pgrep` and
  `nvidia-smi` show that name (for example `pgrep -x dsv41f-worker`); the
  front end stays `inferground`.
- The front end re-executes its own binary once per GPU, so the front end and
  the workers always come from the same build.
- Workers exit when the front end dies. On SIGTERM the front end stops
  accepting requests, drains in-flight requests up to `--shutdown-timeout`,
  then stops the workers.
- If a worker fails, in-flight requests finish with `finish_reason=error`,
  `/health` turns to 503 and the process exits with a non-zero status so that
  a supervisor can restart it.

## Request path

1. **Front end** (`crates/inferground-server`): OpenAI and Anthropic protocol
   types, SSE streaming, validation, overload control (bounded queue, 503),
   metrics.
2. **Tokenizer and formats** (`crates/inferground-tokenizer`): Hugging Face
   tokenizer, chat template rendering, tool-call and reasoning parsers per
   model family.
3. **Structured output** (`crates/inferground-grammar`): grammar-constrained
   token masks (JSON schema, JSON object, regex), applied in the model's
   sampling step and compatible with speculative decoding.
4. **Model backend** (`models/<model>/`): the `ModelBackend` implementation
   of each model: batching, prefill and decode steps, speculative decoding,
   on-device sampling, logprobs. Device kernels are ported from mature
   open-source implementations (see THIRD_PARTY_NOTICES) and generated for
   the actual shapes of each model.
5. **Cross-request cache** (`crates/inferground-cache`): a radix tree over page
   hashes shared by all models, a host-memory tier with write-through and
   layer-by-layer reload overlapped with the forward pass, and a disk tier.
   Each model contributes only its pool components (which tensors make up
   one cached page and how they are copied).

## Runtime artifacts

`inferground prepare` (or the first `inferground serve`) turns the official
weights into the layouts the kernels expect and caches them under
`~/.cache/inferground/artifacts/<model>/<hw>/<weights-hash>-<layout-version>/`
with a manifest of checksums. Three classes of artifacts exist:

| Class | Depends on | Produced by |
|---|---|---|
| Kernel images | Source, kernel shapes, CUDA arch | `cargo build` |
| Weight layouts | Weights, layout version, hardware | `prepare` |
| Runtime tuning | Hardware, shapes | last step of `prepare` (optional) |

Nothing is compiled at run time.

## Device code lives with its hardware target

The shared crates under `crates/` hold only device-independent code: the
front end, the backend interface, the cache framework, tokenizers and
grammars. Everything tied to a device (CUDA sources, the nvcc invocation, the
target architecture, kernel shapes tuned for a GPU) lives in the hardware
layer of the model that uses it, `models/<model>/<hw>/`. A kernel library that
several models use, such as device sampling or the host/device KV transfer
kernels, is copied into each of those models (for example
`models/glm53/b200x8/glm53-sampling-cuda`). Adding a hardware target therefore
adds a directory and never changes the build or the tests of an existing one.
The `devicefree` CPU gate (`scripts/oss/check-crates-device-free.py`) fails on
a CUDA source, an nvcc call or an architecture setting under `crates/`.

## Source layout

| Path | Contents |
|---|---|
| `crates/inferground` | The `inferground` binary: subcommands, model selection |
| `crates/inferground-server` | HTTP front end |
| `crates/inferground-engine` | Shared engine interfaces |
| `crates/inferground-tokenizer`, `crates/inferground-grammar` | Tokenizer, templates, parsers, grammar masks |
| `crates/inferground-cache` | Cross-request cache framework |
| `models/<model>/b200x8` (`glm53`, `glm53f`, `dsv4`, `dsv41f`, `hy4`, `hy4f`, `mimo26f`, `mxh3`) | Model backends and all their device code: CUDA kernels, device sampling, host/device KV transfer |
| `testkit/` | Black-box test system (correctness, accuracy, stability, performance) |
| `scripts/oss/` | Release tooling and CPU gates |
