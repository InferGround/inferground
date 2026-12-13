"""The helper of Hy4's 8-GPU pooled prefill job (scripts/hy4/cp4.sh; criteria: cp4_gate.py, fixed before any data).

Test only (a measuring tool: not in the engine, not in a release asset). Steps:

  --step prompts   CPU: the job's token-id prompts from the official C256 corpus (--corpus, its sha256 pinned by
                   --corpus-sha256; 512 prompts of 8,192 tokens): the main prompts P0..P7 (corpus prompts 0..7, first
                   2,240 tokens, prompt j pinned to rank j), and the long prompts cut from consecutive corpus prompts
                   joined: A (12,288 tokens), M (16,384, the most a prompt may pool), X (9,000), Y (5,000), A2
                   (12,288), and the short decoders D1..D7 (256) -> prompts.json.
  --step workload  the requests of one arm against a started server (--port), case after case, each group sent at
                   once and the next only after it has finished:
                     main  ROUNDS_MAIN rounds of P0..P7, all eight at once (an even load: every rank fills its rows);
                     solo  ROUNDS_SOLO rounds of A alone on rank 0 (the other seven ranks idle);
                     max   ROUNDS_MAX rounds of M alone on rank 7;
                     pair  ROUNDS_PAIR rounds of X on rank 2 and Y on rank 5 at once;
                     busy  ROUNDS_BUSY rounds of D1..D7 on ranks 1..7 (DECODE_TOKENS tokens each) and, BUSY_DELAY_S
                           later while they decode, A2 on rank 0.
                   Every request greedy, ignore_eos, top-20 logprobs, MAX_TOKENS tokens unless named -> requests.jsonl.
  --step record    CPU: the arm's actor logs (--run-dir: the server's control directory) and requests.jsonl
                   -> record.json: each request tied to its life (r10e8_lease.tie: the response's logprobs against
                   the step items', as float32), its token ids, float32 logprobs and top-20, the steps on its rank
                   from its admission to its first token and how many of them were pooled, how many of its tokens
                   came from pooled steps; every pooled step of the
                   arm (the planner's estimates, and per rank its foreign and received rows, step GPU time and, with
                   the timing knob, its exchange time); the worker logs' HY4_POOLED_PREFILL,
                   HY4_POOLED_PREFILL_EXCHANGE and HY4_POOLED_PREFILL_FALLBACK lines.
  --step lines     CPU: an arm's worker logs alone (--run-dir), whether or not its server became ready
                   -> lines.json: per rank its HY4_POOLED_PREFILL, HY4_POOLED_PREFILL_EXCHANGE and
                   HY4_POOLED_PREFILL_FALLBACK (a start that fell back to pooled steps off) fields and, when
                   the startup bound refused the rank, the free and bound bytes of its NOT_RESIDENT line.

The worker writes a pooled step's record into its step event (hy4-engine capacity_service.rs: "pooled":{"foreign",
"received", "prompt_rows", "local_rows", "model_ms":[pooled, local, exchange], "moved", "deferred", "shed"} and, with
HY4_DEBUG_POOLED_EXCHANGE_TIMING=1 on a rank that moved KV, "exchange_ms" and "exchange_layers").
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import hashlib
import json
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "r10e"))
import r10e8_lease as base  # noqa: E402  (the 8-GPU bitwise job's request, tie and float32 helpers)

RANKS = 8
MAIN_ROWS = 2240
MAX_TOKENS = 16
DECODE_TOKENS = 128
TOP = 20
ROUNDS_MAIN = 3
ROUNDS_SOLO = 3
ROUNDS_MAX = 2
ROUNDS_PAIR = 3
ROUNDS_BUSY = 3
BUSY_DELAY_S = 0.3
# name: (first corpus prompt, tokens) of the joined corpus prompts.
LONG = {"A": (20, 12_288), "M": (22, 16_384), "X": (24, 9_000), "Y": (26, 5_000), "A2": (27, 12_288)}
SHORT = {f"D{k}": (30 + k, 256) for k in range(1, RANKS)}
# Cases whose long requests must have a pooled step on the pooled arms (cp4_gate.py R3).
POOL_REQUIRED = ("solo", "max")
LINES = ("HY4_POOLED_PREFILL", "HY4_POOLED_PREFILL_EXCHANGE", "HY4_POOLED_PREFILL_FALLBACK", "HY4_POOLED_PREFILL_RETIRE")


def build_prompts(corpus):
    prompts = {}
    for j in range(RANKS):
        ids = corpus[j]
        if len(ids) < MAIN_ROWS:
            raise ValueError(f"corpus prompt {j} has fewer than {MAIN_ROWS} token ids")
        prompts[f"P{j}"] = ids[:MAIN_ROWS]
    for name, (first, n) in {**LONG, **SHORT}.items():
        joined = []
        j = first
        while len(joined) < n:
            joined += corpus[j]
            j += 1
        prompts[name] = joined[:n]
    for name, ids in prompts.items():
        if not all(isinstance(t, int) for t in ids):
            raise ValueError(f"prompt {name} has a non-integer token id")
    return prompts


def step_prompts(a):
    if base.sha256_file(a.corpus) != a.corpus_sha256:
        print(f"CP4_PROMPTS FAIL corpus sha256 is not {a.corpus_sha256[:16]}")
        return 1
    corpus = json.loads(Path(a.corpus).read_text())
    corpus = corpus["prompts"] if isinstance(corpus, dict) else corpus
    prompts = build_prompts(corpus)
    rec = {"schema": "hy4-cp4-prompts/1", "corpus_sha256": a.corpus_sha256, "prompts": prompts,
           "lengths": {k: len(v) for k, v in prompts.items()},
           "sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()}
    base.write_json(a.out, rec)
    print(f"CP4_PROMPTS OK lengths={rec['lengths']} sha256={rec['sha256'][:16]}")
    return 0


def plan(rounds=None):
    """Every request of an arm in send order: (kind, round, rank, group, prompt, max_tokens, delay_s); the requests of
    one group are sent at once (each after its delay), groups one after another."""
    n = {"main": ROUNDS_MAIN, "solo": ROUNDS_SOLO, "max": ROUNDS_MAX, "pair": ROUNDS_PAIR, "busy": ROUNDS_BUSY}
    if rounds is not None:
        n = {k: min(v, rounds) for k, v in n.items()}
    rows, g = [], 0
    for r in range(1, n["main"] + 1):
        g += 1
        rows += [("main", r, k, g, f"P{k}", MAX_TOKENS, 0.0) for k in range(RANKS)]
    for r in range(1, n["solo"] + 1):
        g += 1
        rows.append(("solo", r, 0, g, "A", MAX_TOKENS, 0.0))
    for r in range(1, n["max"] + 1):
        g += 1
        rows.append(("max", r, 7, g, "M", MAX_TOKENS, 0.0))
    for r in range(1, n["pair"] + 1):
        g += 1
        rows += [("pair", r, 2, g, "X", MAX_TOKENS, 0.0), ("pair", r, 5, g, "Y", MAX_TOKENS, 0.0)]
    for r in range(1, n["busy"] + 1):
        g += 1
        rows += [("busy", r, k, g, f"D{k}", DECODE_TOKENS, 0.0) for k in range(1, RANKS)]
        rows.append(("busy", r, 0, g, "A2", MAX_TOKENS, BUSY_DELAY_S))
    return rows


def step_workload(a):
    prompts = json.loads(Path(a.prompts).read_text())["prompts"]
    rows = plan(a.rounds)
    out = Path(a.out)
    lines, lock = [], threading.Lock()
    deadline = time.monotonic() + a.budget_s
    t0 = time.monotonic()

    def one(row):
        kind, rnd, rank, group, name, max_tokens, delay = row
        if delay:
            time.sleep(delay)
        body = {"model": "hy4", "prompt": prompts[name], "max_tokens": max_tokens, "temperature": 0, "top_p": 1.0,
                "logprobs": TOP, "ignore_eos": True, "routed_dp_rank": rank}
        sent = time.monotonic()
        status, resp, raw = base.completion(a.port, body, a.timeout)
        choice = (resp or {}).get("choices", [None])[0] if isinstance(resp, dict) else None
        rec = {"kind": kind, "round": rnd, "rank": rank, "group": group, "prompt": name,
               "prompt_tokens": len(prompts[name]), "max_tokens": max_tokens, "status": status,
               "sent_s": round(sent - t0, 4), "done_s": round(time.monotonic() - t0, 4), "choice": choice,
               "usage": (resp or {}).get("usage") if isinstance(resp, dict) else None,
               "error": None if status == 200 and choice else raw}
        with lock:
            lines.append(rec)

    by_group = {}
    for row in rows:
        by_group.setdefault(row[3], []).append(row)
    stopped = None
    for group in sorted(by_group):
        if time.monotonic() > deadline:
            stopped = f"the workload's budget of {a.budget_s} s ran out before group {group}"
            break
        threads = [threading.Thread(target=one, args=(row,)) for row in by_group[group]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    order = {(r[0], r[1], r[2], r[4]): i for i, r in enumerate(rows)}
    lines.sort(key=lambda x: order[(x["kind"], x["round"], x["rank"], x["prompt"])])
    with open(out / "requests.jsonl", "w") as f:
        for rec in lines:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    bad = [x for x in lines if x["error"]]
    base.write_json(out / "workload.json", {"schema": "hy4-cp4-workload/1", "planned": len(rows), "sent": len(lines),
                                            "failed": len(bad), "stopped": stopped,
                                            "wall_s": round(time.monotonic() - t0, 2),
                                            "first_errors": [x["error"] for x in bad[:3]]})
    ok = not bad and not stopped and len(lines) == len(rows)
    print(f"CP4_WORKLOAD {'OK' if ok else 'FAIL'} sent={len(lines)}/{len(rows)} failed={len(bad)} "
          f"wall={time.monotonic() - t0:.1f}s {stopped or ''}")
    return 0 if ok else 3


def actor(path):
    """One rank's actor log -> its lives in admission order ({key, admitted, retired, items: [[epoch, item]], waits:
    the epochs from its admission to its first item}), its steps ({epoch: {rows, mode, keys, failed, gpu_ms,
    pooled}}) and the log's problems."""
    lives, live, steps, problems = [], {}, {}, []
    name = Path(path).name
    for n, line in enumerate(Path(path).read_text().splitlines()):
        try:
            e = json.loads(line)
        except ValueError:
            problems.append(f"{name}:{n + 1} is not JSON")
            continue
        ev = e.get("event")
        if ev == "admitted":
            for k in e.get("keys", []):
                if k in live:
                    problems.append(f"{name}:{n + 1} key {k} admitted while live")
                life = {"key": k, "admitted": n, "retired": None, "items": [], "waits": []}
                live[k] = life
                lives.append(life)
        elif ev == "retired":
            for k in e.get("keys", []):
                life = live.pop(k, None)
                if life is not None:
                    life["retired"] = n
        elif ev == "step":
            epoch = e["epoch"]
            if epoch in steps:
                problems.append(f"{name}:{n + 1} epoch {epoch} twice")
            steps[epoch] = {"rows": e.get("rows"), "mode": e.get("mode"),
                            "keys": sorted({it[0] for it in e.get("items", [])}), "failed": e.get("failed"),
                            "gpu_ms": e.get("gpu_ms"), "pooled": e.get("pooled")}
            for life in live.values():
                if not life["items"]:
                    life["waits"].append(epoch)
            for it in e.get("items", []):
                life = live.get(it[0])
                if life is None:
                    problems.append(f"{name}:{n + 1} item of key {it[0]} not admitted")
                    continue
                life["items"].append([epoch, it])
    return lives, steps, problems


def worker_lines(control):
    """Per rank the pooled prefill lines of its worker log: {name: {field: value}} (the last of each name)."""
    out = {}
    for r in range(RANKS):
        p = Path(control) / f"actor-{r}.stderr"
        seen = {}
        if p.exists():
            for line in p.read_text(errors="replace").splitlines():
                head = line.split(" ", 1)[0]
                if head in LINES:
                    seen[head] = dict(f.split("=", 1) for f in line.split()[1:] if "=" in f)
        out[str(r)] = seen
    return out


def pooled_steps(steps_by_rank):
    """Every pooled epoch of the arm: {epoch: {model_ms, ranks: {rank: {foreign, received, gpu_ms, exchange_ms,
    exchange_layers}}, missing: ranks without a pooled record in that epoch}}."""
    epochs = sorted({ep for steps in steps_by_rank.values() for ep, s in steps.items() if s.get("pooled")})
    out = {}
    for ep in epochs:
        ranks, model, missing = {}, None, []
        for r in range(RANKS):
            s = steps_by_rank.get(r, {}).get(ep)
            p = (s or {}).get("pooled")
            if not p:
                missing.append(r)
                continue
            model = model or p.get("model_ms")
            ranks[str(r)] = {"foreign": p.get("foreign"), "received": p.get("received"), "gpu_ms": s.get("gpu_ms"),
                             "exchange_ms": p.get("exchange_ms"), "exchange_layers": p.get("exchange_layers"),
                             "prompt_rows": p.get("prompt_rows"), "local_rows": p.get("local_rows")}
        out[str(ep)] = {"model_ms": model, "ranks": ranks, "missing": missing}
    return out


def step_record(a):
    control = Path(a.run_dir)
    requests = [json.loads(x) for x in Path(a.requests).read_text().splitlines() if x.strip()]
    lives_by_rank, steps_by_rank, problems = {}, {}, []
    for r in range(RANKS):
        p = control / f"actor-{r}.jsonl"
        if not p.exists():
            problems.append(f"actor-{r}.jsonl missing")
            continue
        lives, steps, probs = actor(p)
        lives_by_rank[r], steps_by_rank[r] = lives, steps
        problems += probs
    ties, tie_problems = base.tie(requests, lives_by_rank)
    problems += tie_problems
    out_rows = []
    for i, rq in enumerate(requests):
        life = ties.get(i)
        row = {k: rq[k] for k in ("kind", "round", "rank", "group", "prompt", "prompt_tokens", "max_tokens", "status")}
        row["http_error"] = rq["error"]
        row["latency_s"] = round(rq["done_s"] - rq["sent_s"], 4)
        if life is None:
            row["tied"] = False
            out_rows.append(row)
            continue
        ids, lps, tops, odd = base.life_tokens(life)
        steps = steps_by_rank[rq["rank"]]
        waits = life["waits"]
        row.update({"tied": True, "key": life["key"], "ids": ids, "logprobs": lps, "top": tops, "odd_items": odd,
                    "retired": life["retired"] is not None, "waits": len(waits),
                    "pooled_waits": sum(1 for ep in waits if (steps.get(ep) or {}).get("pooled")),
                    "pooled_items": sum(1 for ep, _ in life["items"] if (steps.get(ep) or {}).get("pooled"))})
        out_rows.append(row)
    rec = {"schema": "hy4-cp4-record/1", "arm": a.arm, "requests": out_rows, "problems": problems,
           "lines": worker_lines(control), "pooled": pooled_steps(steps_by_rank),
           "extend_steps": sum(1 for s in steps_by_rank.get(0, {}).values() if s.get("mode") == "e"),
           "lives": {str(r): len(v) for r, v in lives_by_rank.items()}}
    base.write_json(Path(a.out), rec)
    tied = sum(1 for x in out_rows if x.get("tied"))
    print(f"CP4_RECORD {'OK' if not problems and tied == len(out_rows) else 'PROBLEMS'} arm={a.arm} "
          f"tied={tied}/{len(out_rows)} pooled_steps={len(rec['pooled'])} problems={problems[:3]}")
    return 0 if not problems and tied == len(out_rows) else 3


NOT_RESIDENT = re.compile(r"NOT_RESIDENT: free=(\d+), cache_upper_bound=(\d+)")


def step_lines(a):
    control = Path(a.run_dir)
    lines = worker_lines(control)
    refused = {}
    for r in range(RANKS):
        p = control / f"actor-{r}.stderr"
        if p.exists():
            m = NOT_RESIDENT.search(p.read_text(errors="replace"))
            if m:
                refused[str(r)] = {"free": int(m.group(1)), "bound": int(m.group(2))}
    base.write_json(Path(a.out), {"schema": "hy4-cp4-lines/1", "lines": lines, "not_resident": refused})
    print(f"CP4_LINES ranks={sum(1 for v in lines.values() if v)} not_resident={len(refused)}")
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step", required=True, choices=["prompts", "workload", "record", "lines"])
    p.add_argument("--corpus")
    p.add_argument("--corpus-sha256")
    p.add_argument("--prompts")
    p.add_argument("--port", type=int)
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--budget-s", type=float, default=240.0)
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--run-dir")
    p.add_argument("--requests")
    p.add_argument("--arm")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    return {"prompts": step_prompts, "workload": step_workload, "record": step_record, "lines": step_lines}[a.step](a)


if __name__ == "__main__":
    sys.exit(main())
