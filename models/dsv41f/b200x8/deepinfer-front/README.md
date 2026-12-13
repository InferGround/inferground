# DeepInfer front

An OpenAI-compatible HTTP front for DeepInfer's offline engine. Every DeepInfer number in
[PERFORMANCE-v2026.12.7.md](../PERFORMANCE-v2026.12.7.md) was measured through it.

DeepInfer ([deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer)) has no HTTP server.
`serve.py` only forwards; it computes nothing itself:

- It starts one process per data-parallel rank (8). Each process builds DeepInfer's `LLMEngine` with
  `examples/_config.create_llm` and loops: it takes new requests and aborts from its queue, calls
  `step()` while any rank has work, and returns each step's tokens to the front process that owns the
  request.
- It then starts 8 HTTP front processes that share one port (`SO_REUSEPORT`). Each new request goes to
  the rank with the fewest requests in flight.
- It serves `/v1/completions`, `/v1/chat/completions` (streaming or not, `json_schema` output through
  DeepInfer's structured output, client disconnects abort the request), `/flush_cache` (a no-op:
  DeepInfer has no cross-request prefix cache), `/health` and `/v1/models`.

## Files

| File | What it is |
|---|---|
| `serve.py` | the front |
| `engram_nvlink.py` | NVLink transport for DeepInfer's Engram fetch (see [Changes made to run DeepInfer](#changes-made-to-run-deepinfer)) |
| `dp8ep8-dspark5.json` | the engine configuration of the DeepInfer rows in PERFORMANCE-v2026.12.7.md |
| `dp8ep8-dspark3.json` | the same with DSpark depth 3 |

## Requirements

What the measured runs used:

- **DeepInfer:** commit `774ce244`.
- **DeepInfer's kernel packages:** DeepGEMM, DeepEP, FlashMLA, DeepSelect, TileLang (0.1.15) and NCCL.
  They were built from source for DeepInfer `774ce244` and installed into one directory.
- **Python packages:** Python 3.12 with the packages of DeepInfer's `requirements.txt`, except two
  versions:
  - torch 2.14.1 where DeepInfer pins 2.13 (the shims in `serve.py` cover the one difference);
  - transformers 5.19.0 where it pins 4.50.0. The front's tokenizer and DeepInfer's loader both run
    with it.
- **CUDA:** CUDA 13.2, used for the kernels DeepInfer compiles at run time.
- **Environment variables:**
  - `PYTHONPATH=<kernel package directory>:<DeepInfer>/src`;
  - `LD_PRELOAD` and `LD_LIBRARY_PATH`: the NCCL library of the package directory;
  - `CUDA_HOME`;
  - `MASTER_ADDR=127.0.0.1` and a free `MASTER_PORT`;
  - `EP_SUPPRESS_NCCL_CHECK=1`;
  - `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`;
  - `TOKENIZERS_PARALLELISM=false`;
  - optionally, cache directories for the run-time compilers (`DG_JIT_CACHE_DIR`, `EP_JIT_CACHE_DIR`,
    `TRITON_CACHE_DIR` and similar). These only choose where files are written.
- **Model directory:**
  - `config.json` and the weight shards are the checkpoint's own.
  - `tokenizer.json` is the one of the checkpoint's earlier 0731 release, which DeepInfer's reference
    setup used for its Engram vocabulary. It has the same base vocabulary, merges, normalizer and
    pre-tokenizer as the 1017 checkpoint's `tokenizer.json`. Nine added special tokens have different
    names but the same ids.
  - DeepInfer was not run with the 1017 `tokenizer.json` in its model directory.
  - The front itself encodes prompts with the 1017 checkpoint's tokenizer and encoder (`--tokenizer`,
    `--encoding`). The official throughput method sends token ids, which go to the engine unchanged.

## Launch

```
python serve.py --config dp8ep8-dspark5.json \
  --model <DeepInfer model directory> --tokenizer <checkpoint> --encoding <checkpoint>/encoding \
  --deepinfer <DeepInfer>/src --port 30731
```

- **GPUs:** the 8 visible GPUs (`CUDA_VISIBLE_DEVICES`, or `--gpus`), one per rank.
- **Start-up:** loading takes about 90 s per rank. The front prints `DEEPINFER_FRONT_READY` once
  `/health` answers.
- **Logs:** `--log-dir` receives each rank's step trace (`steps-rank<i>.jsonl`) and each front
  process's CPU time once per second (`front-<i>.jsonl`).
- **CPU rehearsal:** `--fake` replaces DeepInfer with a stand-in engine, to try the front on a machine
  without GPUs.

Run the test kit against the running front with `--base-url`, as in PERFORMANCE-v2026.12.7.md's
[how to reproduce](../PERFORMANCE-v2026.12.7.md#4-how-to-reproduce).

The front is started outside the test kit for one reason. While loading, one of DeepInfer's kernel
packages logs a recoverable traceback from a helper process: "MLOPart is unavailable; localization
has been disabled". The test kit's start-up check treats a traceback together with an exiting child
process as a failed start.

## Changes made to run DeepInfer

None of these changes a computed value.

- **Tokenizer placeholder.** The checkpoint's tokenizer spells the image placeholder differently from
  the list DeepInfer's multimodal processor expects, so that spelling is added to the list
  (`install_mm_shim`).
- **Weight tensors cloned.** With torch 2.14, storages created by `frombuffer` cannot be resized, so
  weight tensors are cloned when read and before DeepInfer converts the MoE weights in place
  (`install_weights_shim`, `install_convert_shim`).
- **Engram transport over NVLink.** DeepEP-V2 fetches Engram rows with RDMA gets, intra-node
  included.
  - On the node used, the GPU-attached NICs are down. A 32,768-token prefill step then waits 5.3 s
    for its Engram reads.
  - `engram_nvlink.py` keeps each rank's shard of the Engram tables in torch symmetric memory and
    gathers rows over NVLink with a Triton kernel. It produces DeepEP's exact output layouts with the
    same values.
  - It is enabled by `"engram_nvlink": true` in the configuration and needs
    `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE=1`.

## License

Apache-2.0, like the rest of this repository. The front imports DeepInfer (Apache-2.0) and calls its
public classes; it contains no DeepInfer or DeepEP source code. `engram_nvlink.py` is a new
implementation of the transport that follows DeepEP's documented buffer layouts.
