#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible HTTP front for DeepInfer's offline engine (DeepSeek-V4.1-Flash, one node).

DeepInfer (deepseek-ai/DeepInfer) ships an offline entry point only. Its LLMEngine takes requests one
at a time (add_request), steps (step: one collective scheduling point of the data-parallel group;
has_unfinished_requests: an all-reduce over the group) and aborts (abort_request), which is all an
online server needs. This front adds nothing to the engine; it only moves requests and tokens:

  1. it starts one process per data-parallel rank (8 by default). Each builds the engine the way
     DeepInfer's own examples do (examples/_config.create_llm, with the environment of the config
     file) and runs an online loop: take new requests and aborts from its queue, step while any rank
     has work, send each step's tokens to the front process that owns the request;
  2. after every rank has loaded, it starts the HTTP front processes (8 by default) on one port
     (SO_REUSEPORT), so one Python process does not limit the load. A request goes to the rank with
     the fewest requests in flight (counters shared by all front processes);
  3. it serves:
       POST /v1/completions       a prompt of token ids goes to the engine as it is; a text prompt is
                                  encoded with the checkpoint's tokenizer, no special tokens;
       POST /v1/chat/completions  messages encoded with the checkpoint's own encoder (encoding.py,
                                  thinking off unless chat_template_kwargs.thinking); `tools` and a
                                  json_schema `response_format` ride on a leading system message, and a
                                  json_schema request is constrained by DeepInfer's structured output;
       POST /flush_cache          a no-op: DeepInfer has no cross-request prefix cache;
       GET  /health, /v1/models   (any other GET answers with the model list).
     Streams send the tokens that arrived since the last chunk, each chunk decoded on its own. A client
     that disconnects aborts its request. Tool calls are not parsed.

Each rank writes its step trace (steps-rank<i>.jsonl: step start, host time inside step(), tokens,
requests in flight) and each front process its CPU time once per second (front-<i>.jsonl) to --log-dir,
so that a run limited by this front rather than by DeepInfer can be recognised (see README.md).

--fake replaces DeepInfer with a stand-in engine with the same calls (CPU rehearsal of the front only).

Usage: python serve.py --config CONFIG.json --model CHECKPOINT --deepinfer DEEPINFER_SRC --port PORT
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------------------------------
# Environment shims. None changes a computed value:
# - the tokenizer shipped with the checkpoint spells the image placeholder differently from the list
#   DeepInfer's multimodal processor expects, so that spelling is added to the list;
# - with torch 2.14 (DeepInfer pins 2.13) storages created by frombuffer are not resizable, so weight
#   tensors are cloned when read and before DeepInfer converts the MoE weights in place.
def install_mm_shim(model_path, tokenizer_path):
    from transformers import AutoTokenizer

    cfg = json.loads(Path(model_path, "config.json").read_text())
    image_id = cfg.get("image_token_id")
    info = dict(image_token_id=image_id)
    if image_id is None:
        return info
    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    token = tok.convert_ids_to_tokens(int(image_id))
    import deepinfer.ve.multimodal_processor as mmp

    candidates = tuple(mmp.CANDIDATE_IMAGE_PLACEHOLDER_TOKENS)
    if token and token not in candidates:
        mmp.CANDIDATE_IMAGE_PLACEHOLDER_TOKENS = (token, *candidates)
    info.update(image_token=token, candidates=list(mmp.CANDIDATE_IMAGE_PLACEHOLDER_TOKENS))
    return info


def install_weights_shim():
    import deepinfer.hugging_face.weights as W

    orig = W._TensorReader.read

    def read(self, name, device):
        return orig(self, name, device).clone()

    W._TensorReader.read = read
    return dict(weights_clone=True)


def install_convert_shim():
    import deepinfer.model_executor.models.v4_modules.mlp as M

    orig = M._convert_mega_moe_weight

    def make_resizable(t):
        if t is not None and not t.untyped_storage().resizable():
            t.data = t.data.clone()

    def guarded(src_l1, src_l2):
        for owner in (src_l1, src_l2):
            make_resizable(owner)
            make_resizable(getattr(owner, "sf", None))
        return orig(src_l1, src_l2)

    M._convert_mega_moe_weight = guarded
    return dict(convert_shim=True)


def resolved_envs():
    from deepinfer import envs

    keys = ("DEEPINFER_USE_NEXTN_DECODE", "DEEPINFER_ENABLE_MTP_VARLEN", "DEEPINFER_BATCH_INVARIANT",
            "DEEPINFER_ZERO_OVERHEAD_SCHEDULING", "DEEPINFER_ENFORCE_EAGER",
            "DEEPINFER_DFLASH_ENFORCE_EAGER", "DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE",
            "DEEPINFER_YOCO_PREFILL_KEEP_TOKENS", "DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS",
            "DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL", "DEEPINFER_EXPERT_COUNT_WINDOW_SIZE",
            "DEEPINFER_MAX_BACKTRACKING_TOKENS", "DEEPINFER_SAMPLER_FORCE_TOPK",
            "DEEPINFER_PREFILL_ATTEMPT_INTERVAL", "DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL",
            "DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL", "DEEPINFER_PREFILL_STORE_EXTRA_STATE")
    out = {}
    for key in keys:
        try:
            value = getattr(envs, key)
        except Exception as error:  # noqa: BLE001 - recorded, not fatal
            value = f"<{type(error).__name__}: {error}>"
        out[key] = value if isinstance(value, (bool, int, float, str, type(None))) else repr(value)
    return out


# ---------------------------------------------------------------------------------------------------
def rank_serve(args, config, rank, world, gpus, inq, outqs, ready):
    """One data-parallel rank: DeepInfer's engine set-up, then the online loop."""
    record = dict(rank=rank, status="starting")
    log_dir = Path(args.log_dir)
    steps = log_dir / f"steps-rank{rank}.jsonl"
    if args.fake:
        ready.put((rank, "loaded", 0.0))
        online_loop(_FakeLLM(), rank, inq, outqs, steps, fake=True)
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus[rank]
        os.environ.update({k: str(v) for k, v in config.get("env", {}).items()})
        sys.path.insert(0, str(Path(args.deepinfer) / "examples"))
        import _config as ecfg

        ecfg.get_actual_num_gpus = lambda: world
        ecfg.setup_cuda_visible_devices = lambda *a: None
        common = config.get("common_env", {})
        ecfg.setup_common_env(model_name=args.model,
                              sampler_force_topk=int(common.get("sampler_force_topk", 1024)),
                              set_override_experts=bool(common.get("override_experts", True)),
                              enable_eplb=bool(common.get("enable_eplb", False)))
        os.environ.update({k: str(v) for k, v in config.get("env", {}).items()})
        tokenizer = args.tokenizer or args.model
        record["shims"] = dict(mm=install_mm_shim(args.model, tokenizer),
                               weights=install_weights_shim(), convert=install_convert_shim())
        if config.get("engram_nvlink"):
            sys.path.insert(0, str(HERE))
            import engram_nvlink

            record["shims"]["engram_nvlink"] = engram_nvlink.install()
        t_load = time.time()
        nextn = int(os.environ.get("DEEPINFER_USE_NEXTN_DECODE", "5"))
        kwargs = dict(config.get("llm", {}))
        kwargs.setdefault("tokenizer", tokenizer)
        kwargs.setdefault("lookahead_tokens", min(1, nextn))
        llm = ecfg.create_llm(args.model, rank, ep_size=world, cp_size=1, env={},
                              data_parallel_size=world, **kwargs)
        record.update(load_s=time.time() - t_load, resolved_env=resolved_envs(), status="loaded")
        (log_dir / f"rank{rank}.json").write_text(json.dumps(record) + "\n")
        ready.put((rank, "loaded", record["load_s"]))
        online_loop(llm, rank, inq, outqs, steps)
    except Exception as error:  # noqa: BLE001
        record.update(status="error", error=repr(error), traceback=traceback.format_exc()[-6000:])
        (log_dir / f"rank{rank}.json").write_text(json.dumps(record) + "\n")
        ready.put((rank, "error", repr(error)))
    sys.stdout.flush()
    os._exit(1)


class _FakeOut:
    """--fake: the fields of DeepInfer's RequestOutput the loop reads."""

    def __init__(self, rid, token, finished):
        self.request_id, self.token_id, self.finished = rid, token, finished
        self.finish_reason = "length" if finished else None

    @staticmethod
    def clone(raw):
        return raw


class _FakeEngine:
    multi_modal_processor = None

    def __init__(self):
        self.live = {}

    def add_request(self, user_id, request_id, sampling_params, prompt_token_ids, multi_modal_data):
        self.live[request_id] = [0, int(sampling_params["max_tokens"])]

    def abort_request(self, request_id):
        self.live.pop(request_id, None)

    def has_unfinished_requests(self):
        return bool(self.live)

    def flush_inflight_reqs(self):
        return []

    def step(self):
        time.sleep(0.01)
        outs = []
        for rid, state in list(self.live.items()):
            for _ in range(3):
                state[0] += 1
                done = state[0] >= state[1]
                outs.append(_FakeOut(rid, 300 + state[0] % 500, done))
                if done:
                    del self.live[rid]
                    break
        return outs


class _FakeLLM:
    def __init__(self):
        self.llm_engine = _FakeEngine()


def online_loop(llm, rank, inq, outqs, steps_path, fake=False):
    if fake:
        np, RequestOutput, SamplingParams = None, _FakeOut, dict
    else:
        import numpy as np
        from deepinfer._C.engine import RequestOutput
        from deepinfer.sampling_params import SamplingParams

    engine = llm.llm_engine
    mm = dict(image_bytes=[], image_sizes=[]) if engine.multi_modal_processor is not None else None
    inflight = set()
    trace = steps_path.open("w", buffering=1 << 20)
    last_flush = time.monotonic()
    owner = lambda rid: int(rid.split(":", 1)[0])
    while True:
        while True:
            try:
                msg = inq.get_nowait()
            except queue.Empty:
                break
            if msg[0] == "add":
                _, rid, ids, params = msg
                try:
                    engine.add_request(user_id="0", request_id=rid, sampling_params=SamplingParams(**params),
                                       prompt_token_ids=ids if fake else np.asarray(ids, dtype=np.int32),
                                       multi_modal_data=None if mm is None else dict(mm))
                    inflight.add(rid)
                except Exception as error:  # noqa: BLE001 - the request fails, the rank goes on
                    outqs[owner(rid)].put([(rid, [], "error:" + repr(error)[:300])])
            elif msg[0] == "abort":
                rid = msg[1]
                if rid in inflight:
                    engine.abort_request(rid)
                    inflight.discard(rid)
        unfinished = engine.has_unfinished_requests()
        t0 = time.monotonic_ns()
        outputs = engine.step() if unfinished else engine.flush_inflight_reqs()
        t1 = time.monotonic_ns()
        batch = {}
        for raw in outputs:
            out = RequestOutput.clone(raw)
            rid = out.request_id
            if rid not in inflight:
                continue
            entry = batch.setdefault(rid, [[], None])
            entry[0].append(int(out.token_id))
            if out.finished:
                entry[1] = str(out.finish_reason)
                inflight.discard(rid)
        groups = {}
        for rid, (toks, fin) in batch.items():
            groups.setdefault(owner(rid), []).append((rid, toks, fin))
        for front, items in groups.items():
            outqs[front].put(items)
        if unfinished:
            trace.write(json.dumps(dict(t=t1, dur=t1 - t0, out=sum(len(v[0]) for v in batch.values()),
                                        inflight=len(inflight), step=1)) + "\n")
        elif not batch:
            time.sleep(0.0005)
        if time.monotonic() - last_flush > 5:
            trace.flush()
            last_flush = time.monotonic()


class Frontend:
    """One front process: encodes, routes requests to ranks and tokens back to its handlers."""

    def __init__(self, index, args, inqs, outq, load):
        sys.path.insert(0, str(args.encoding or Path(args.model) / "encoding"))
        import encoding as dsenc
        from transformers import AutoTokenizer

        self.dsenc = dsenc
        self.served = args.served_model_name
        self.tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
        self.index, self.inqs, self.outq, self.load = index, inqs, outq, load
        self.lock = threading.Lock()
        self.routes = {}
        self.serial = 0
        self.chunks = 0
        self.inflight = 0
        threading.Thread(target=self.dispatch, daemon=True).start()

    def dispatch(self):
        while True:
            for rid, toks, fin in self.outq.get():
                route = self.routes.get(rid)
                if route is not None:
                    route.put((toks, fin))

    def encode(self, body):
        messages = [dict(m) for m in body["messages"]]
        tools = body.get("tools") or []
        rf = body.get("response_format") or {}
        schema = (rf.get("json_schema") or {}).get("schema") if rf.get("type") == "json_schema" else None
        if (tools or schema is not None) and messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": ""})
        if tools:
            messages[0]["tools"] = tools
        if schema is not None:
            messages[0]["response_format"] = schema
        thinking = bool((body.get("chat_template_kwargs") or {}).get("thinking", False))
        prompt = self.dsenc.encode_messages(messages, thinking_mode="thinking" if thinking else "chat")
        return self.tok.encode(prompt, add_special_tokens=False), schema

    def completion_ids(self, body):
        """/v1/completions: a prompt of token ids goes to the engine as it is; a text prompt is
        encoded without special tokens."""
        prompt = body["prompt"]
        if isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt):
            return list(prompt)
        if isinstance(prompt, str):
            return self.tok.encode(prompt, add_special_tokens=False)
        raise ValueError("prompt must be a string or a list of token ids")

    def submit(self, ids, params):
        with self.load.get_lock():
            rank = min(range(len(self.load)), key=lambda r: self.load[r])
            self.load[rank] += 1
        with self.lock:
            self.serial += 1
            rid = f"{self.index}:{self.serial}"
            route = queue.Queue()
            self.routes[rid] = route
            self.inflight += 1
        self.inqs[rank].put(("add", rid, ids, params))
        return rid, rank, route

    def release(self, rid, rank, abort):
        if abort:
            self.inqs[rank].put(("abort", rid))
        with self.load.get_lock():
            self.load[rank] -= 1
        with self.lock:
            self.routes.pop(rid, None)
            self.inflight -= 1


def make_handler(front):
    served = front.served

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            body = json.dumps({"status": "ok"} if self.path == "/health" else
                              {"data": [{"id": served, "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def reply(self, status, obj):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if path == "/flush_cache":
                    # DeepInfer has no prefix cache, so there is nothing to flush; responses never
                    # carry cached_tokens.
                    return self.reply(200, {"status": "ok", "flushed": False, "message": "no prefix cache"})
                completion = path == "/v1/completions"
                if completion:
                    ids, schema = front.completion_ids(body), None
                else:
                    ids, schema = front.encode(body)
            except Exception as error:  # noqa: BLE001
                return self.reply(400, {"error": {"message": repr(error)[:300]}})
            params = dict(temperature=float(body.get("temperature", 1.0)), top_p=float(body.get("top_p", 1.0)),
                          top_k=int(body.get("top_k", -1)), max_tokens=int(body.get("max_tokens") or 1024))
            if body.get("ignore_eos"):
                params["ignore_eos"] = True
            if schema is not None:
                params["so_args"] = {"schema_type": "json", "schema": json.dumps(schema)}
            kind = "text_completion" if completion else "chat.completion"

            def piece(text, finish):
                if completion:
                    return {"index": 0, "text": text, "finish_reason": finish}
                return {"index": 0, "delta": {"content": text} if text else {}, "finish_reason": finish}
            stream = bool(body.get("stream"))
            usage_wanted = bool((body.get("stream_options") or {}).get("include_usage"))
            rid, rank, route = front.submit(ids, params)
            generated, finish, aborted = [], None, False
            try:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                while finish is None:
                    toks, fin = route.get(timeout=1800)
                    fresh = list(toks)
                    finish = fin
                    while finish is None:
                        try:
                            toks, fin = route.get_nowait()
                        except queue.Empty:
                            break
                        fresh.extend(toks)
                        finish = fin
                    generated.extend(fresh)
                    if stream and fresh:
                        delta = front.tok.decode(fresh, skip_special_tokens=True) or " "
                        chunk = {"id": rid, "object": kind if completion else "chat.completion.chunk", "model": served,
                                 "choices": [piece(delta, None)]}
                        self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                        self.wfile.flush()
                        front.chunks += 1
                reason = "error" if finish.startswith("error") else (
                    "length" if len(generated) >= params["max_tokens"] else "stop")
                usage = {"prompt_tokens": len(ids), "completion_tokens": len(generated),
                         "total_tokens": len(ids) + len(generated)}
                if stream:
                    final = {"id": rid, "object": kind if completion else "chat.completion.chunk", "model": served,
                             "choices": [piece("", reason)]}
                    self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\n")
                    if usage_wanted:
                        tail = {"id": rid, "object": kind if completion else "chat.completion.chunk", "model": served,
                                "choices": [], "usage": usage}
                        self.wfile.write(b"data: " + json.dumps(tail).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    text = front.tok.decode(generated, skip_special_tokens=True)
                    choice = ({"index": 0, "text": text, "finish_reason": reason} if completion else
                              {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason})
                    self.reply(200, {"id": rid, "object": kind, "model": served, "choices": [choice], "usage": usage})
            except (BrokenPipeError, ConnectionResetError, OSError, queue.Empty):
                aborted = True
            finally:
                front.release(rid, rank, abort=aborted or finish is None)

    return Handler


class Server(ThreadingHTTPServer):
    allow_reuse_port = True
    daemon_threads = True
    request_queue_size = 1024


def frontend_main(index, args, inqs, outq, load, up):
    front = Frontend(index, args, inqs, outq, load)
    server = Server((args.host, args.port), make_handler(front))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    up.put(index)
    with (Path(args.log_dir) / f"front-{index}.jsonl").open("w") as handle:
        while True:
            times = os.times()
            handle.write(json.dumps(dict(t=time.monotonic(), cpu=times.user + times.system,
                                         chunks=front.chunks, inflight=front.inflight)) + "\n")
            handle.flush()
            time.sleep(1.0)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    p.add_argument("--config", required=True, type=Path,
                   help="engine configuration: JSON with env, common_env, llm (and engram_nvlink)")
    p.add_argument("--model", required=True, help="checkpoint directory (Hugging Face format)")
    p.add_argument("--deepinfer", default=None, help="DeepInfer source directory (holds examples/_config.py)")
    p.add_argument("--tokenizer", default=None, help="tokenizer directory (default: --model)")
    p.add_argument("--encoding", default=None, help="directory of the checkpoint's encoding.py (default: MODEL/encoding)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", required=True, type=int)
    p.add_argument("--served-model-name", default="deepseek-v4.1-flash")
    p.add_argument("--world", type=int, default=8, help="data-parallel ranks, one GPU each")
    p.add_argument("--frontends", type=int, default=8, help="HTTP front processes sharing the port")
    p.add_argument("--gpus", default=None, help="comma-separated GPU ids (default: CUDA_VISIBLE_DEVICES or 0..world-1)")
    p.add_argument("--log-dir", default="deepinfer-front-logs", help="step traces and front CPU samples")
    p.add_argument("--load-timeout", type=float, default=1200.0)
    p.add_argument("--fake", action="store_true", help="stand-in engine instead of DeepInfer (CPU rehearsal)")
    args = p.parse_args(argv)
    if not args.fake and not args.deepinfer:
        p.error("--deepinfer is required unless --fake")
    return args


def main(argv=None):
    args = parse_args(argv)
    config = json.loads(args.config.read_text())
    world, fronts = args.world, args.frontends
    gpus = [g for g in (args.gpus or os.environ.get("CUDA_VISIBLE_DEVICES") or ",".join(map(str, range(world))))
            .replace(" ", ",").split(",") if g]
    if not args.fake and len(gpus) != world:
        raise SystemExit(f"{world} ranks need {world} GPUs, got {gpus}")
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    ctx = mp.get_context("spawn")
    inqs = [ctx.Queue() for _ in range(world)]
    outqs = [ctx.Queue() for _ in range(fronts)]
    ready, up = ctx.Queue(), ctx.Queue()
    load = ctx.Array("i", world)
    procs = [ctx.Process(target=rank_serve, args=(args, config, r, world, gpus, inqs[r], outqs, ready), daemon=False)
             for r in range(world)]
    for proc in procs:
        proc.start()
    loaded = []
    deadline = time.time() + args.load_timeout
    while len(loaded) < world:
        try:
            rank, status, info = ready.get(timeout=max(1.0, deadline - time.time()))
        except queue.Empty:
            print("DEEPINFER_FRONT_FAIL load timeout", flush=True)
            os._exit(2)
        if status != "loaded":
            print(f"DEEPINFER_FRONT_FAIL rank {rank} {info}", flush=True)
            os._exit(2)
        loaded.append((rank, info))
    print(f"DEEPINFER_FRONT_LOADED {json.dumps(sorted(loaded))}", flush=True)
    frontends = [ctx.Process(target=frontend_main, args=(i, args, inqs, outqs[i], load, up), daemon=False)
                 for i in range(fronts)]
    for proc in frontends:
        proc.start()
    for _ in range(fronts):
        up.get(timeout=600)
    print(f"DEEPINFER_FRONT_READY http://{args.host}:{args.port} ranks={world} frontends={fronts}", flush=True)

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        while all(p.is_alive() for p in procs + frontends):
            time.sleep(1.0)
        dead = [p.pid for p in procs + frontends if not p.is_alive()]
        print(f"DEEPINFER_FRONT_FAIL a child process ended: {dead}", flush=True)
        code = 3
    except KeyboardInterrupt:
        code = 0
    for proc in frontends + procs:
        proc.terminate()
    sys.stdout.flush()
    os._exit(code)


if __name__ == "__main__":
    sys.exit(main())
