"""The helper of Hy4's 8-GPU bitwise job for the opt-in switches (scripts/hy4/r10e8.sh; criteria:
r10e8_gate.py, fixed before any data).

Test only (a measuring tool: not in the engine, not in a release asset). Steps:

  --step prompts   CPU: the job's token-id prompts for one shape (--shape 2240 | 4096) from the official C256
                   corpus (--corpus, its sha256 pinned by --corpus-sha256): main prompt j (j = 0..7, pinned to
                   rank j) is corpus prompt j's first SHAPE tokens; the batch-composition part's target T and
                   filler F are corpus prompts 8 and 9 cut to SHAPE / 2 - 16 and SHAPE / 2 + 16 tokens (one
                   forward of both is SHAPE rows), its blocker B corpus prompt 10's first SHAPE tokens
                   -> prompts-<shape>.json.
  --step workload  the requests of one arm against a started server (--port): ROUNDS rounds of the main prompts,
                   each prompt pinned to its rank (routed_dp_rank), all eight at once for 2240 (8 x 2240 rows
                   are the step's 17,920) and four at once for 4096 (ranks 0-3, then 4-7: four prompt ranks
                   with four decoding ones keep 4,096 rows each under the 17,920-row step), every round after
                   the one before has finished; then the batch-composition part on rank 0: T alone, then
                   BI_MIXED attempts of B (one token) followed, BLOCK_S later, by T and F sent at once, so
                   that both queue behind B's forward and share the next one. Every request greedy,
                   MAX_TOKENS tokens (ignore_eos), top-20 logprobs -> requests.jsonl (one line a request:
                   kind, round, rank, group, prompt, the HTTP status and the choice).
  --step record    CPU: the arm's actor logs (--run-dir: the server's control directory) and requests.jsonl
                   -> record.json: per rank the requests' lives (admitted key to retired), each request tied
                   to its life by its emitted tokens' logprobs (the response's against the step items', as
                   float32), and per request its token ids, float32 logprobs and top-20 (the items'), the
                   step that emitted its first token (epoch, mode, rows, the keys with items in it), and the
                   per-rank switch lines of the worker logs.

Requests are /v1/completions with token-id prompts (the release front's completions API: routed_dp_rank,
logprobs, ignore_eos). With logprobs the worker writes each emitted token as a step item [key, token, done,
[logprob, [[id, logprob], ..]]] (hy4-engine capacity_service.rs, the worker -> front events), so token ids
and logprobs are read from the actor logs, not from decoded text.
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import hashlib
import http.client
import json
import struct
import sys
import threading
import time
from pathlib import Path

RANKS = 8
ROUNDS = 21
MAX_TOKENS = 16
TOP = 20
BI_ALONE = 3
BI_MIXED = 6
BLOCK_S = 0.12
SHAPES = (2240, 4096)
SWITCH_LINES = ("HY4_STATIC_SPARSE_DECODE", "HY4_SHARE_QKV_GATE_QUANT", "HY4_IHC_HPC")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def f32(x):
    """A JSON number as the float32 it was written from, as 8 hex digits (exact comparison)."""
    return struct.pack("<f", float(x)).hex()


def write_json(path, value):
    tmp = Path(str(path) + ".part")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def build_prompts(corpus, shape):
    if shape not in SHAPES:
        raise ValueError(f"shape {shape} is not one of {SHAPES}")
    half = shape // 2
    need = {**{f"P{j}": (j, shape) for j in range(RANKS)}, "T": (8, half - 16), "F": (9, half + 16),
            "B": (10, shape)}
    prompts = {}
    for name, (j, n) in need.items():
        ids = corpus[j]
        if not isinstance(ids, list) or len(ids) < n or not all(isinstance(t, int) for t in ids[:n]):
            raise ValueError(f"corpus prompt {j} has fewer than {n} token ids")
        prompts[name] = ids[:n]
    assert len(prompts["T"]) + len(prompts["F"]) == shape
    return prompts


def step_prompts(a):
    if sha256_file(a.corpus) != a.corpus_sha256:
        print(f"R10E8_PROMPTS FAIL corpus sha256 is not {a.corpus_sha256[:16]}")
        return 1
    corpus = json.loads(Path(a.corpus).read_text())
    corpus = corpus["prompts"] if isinstance(corpus, dict) else corpus
    prompts = build_prompts(corpus, a.shape)
    rec = {"schema": "hy4-r10e8-prompts/1", "shape": a.shape, "corpus_sha256": a.corpus_sha256,
           "prompts": prompts, "lengths": {k: len(v) for k, v in prompts.items()},
           "sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()}
    write_json(a.out, rec)
    print(f"R10E8_PROMPTS OK shape={a.shape} lengths={rec['lengths']} sha256={rec['sha256'][:16]}")
    return 0


def completion(port, body, timeout):
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        conn.request("POST", "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode(errors="replace")
        conn.close()
    except (OSError, http.client.HTTPException) as e:
        return None, None, f"{type(e).__name__}: {e}"
    try:
        return resp.status, json.loads(raw), raw[:300]
    except ValueError:
        return resp.status, None, raw[:300]


def groups_of(shape):
    """The main rounds' groups of ranks sent at once."""
    return [list(range(RANKS))] if shape == 2240 else [[0, 1, 2, 3], [4, 5, 6, 7]]


def plan(shape, rounds=ROUNDS, bi_alone=BI_ALONE, bi_mixed=BI_MIXED):
    """Every request of an arm in send order: (kind, round, rank, group, prompt name, max_tokens, delay_s);
    requests of one group are sent at once (each after its delay), groups one after another."""
    rows, g = [], 0
    for r in range(1, rounds + 1):
        for ranks in groups_of(shape):
            g += 1
            rows += [("main", r, k, g, f"P{k}", MAX_TOKENS, 0.0) for k in ranks]
    for r in range(1, bi_alone + 1):
        g += 1
        rows.append(("bi-alone", r, 0, g, "T", MAX_TOKENS, 0.0))
    for r in range(1, bi_mixed + 1):
        g += 1
        rows += [("bi-block", r, 0, g, "B", 1, 0.0), ("bi-mixed", r, 0, g, "T", MAX_TOKENS, BLOCK_S),
                 ("bi-mixed", r, 0, g, "F", MAX_TOKENS, BLOCK_S)]
    return rows


def step_workload(a):
    prompts = json.loads(Path(a.prompts).read_text())
    shape = prompts["shape"]
    rows = plan(shape, a.rounds, a.bi_alone, a.bi_mixed)
    out = Path(a.out)
    lines, lock = [], threading.Lock()
    deadline = time.monotonic() + a.budget_s
    t0 = time.monotonic()

    def one(row):
        kind, rnd, rank, group, name, max_tokens, delay = row
        if delay:
            time.sleep(delay)
        body = {"model": "hy4", "prompt": prompts["prompts"][name], "max_tokens": max_tokens, "temperature": 0,
                "top_p": 1.0, "logprobs": TOP, "ignore_eos": True, "routed_dp_rank": rank}
        sent = time.monotonic()
        status, resp, raw = completion(a.port, body, a.timeout)
        choice = (resp or {}).get("choices", [None])[0] if isinstance(resp, dict) else None
        rec = {"kind": kind, "round": rnd, "rank": rank, "group": group, "prompt": name,
               "prompt_tokens": len(prompts["prompts"][name]), "max_tokens": max_tokens, "status": status,
               "sent_s": round(sent - t0, 4), "done_s": round(time.monotonic() - t0, 4),
               "choice": choice, "usage": (resp or {}).get("usage") if isinstance(resp, dict) else None,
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
    write_json(out / "workload.json", {"schema": "hy4-r10e8-workload/1", "shape": shape, "planned": len(rows),
                                       "sent": len(lines), "failed": len(bad), "stopped": stopped,
                                       "wall_s": round(time.monotonic() - t0, 2),
                                       "first_errors": [x["error"] for x in bad[:3]]})
    ok = not bad and not stopped and len(lines) == len(rows)
    print(f"R10E8_WORKLOAD {'OK' if ok else 'FAIL'} sent={len(lines)}/{len(rows)} failed={len(bad)} "
          f"wall={time.monotonic() - t0:.1f}s {stopped or ''}")
    return 0 if ok else 3


def actor_lives(path):
    """One rank's actor log -> its lives in admission order: {key, admitted (event index), retired (index or
    None), items: [[epoch, item]], steps: {epoch: {rows, mode, keys}}} and the log's problems."""
    lives, live, steps, problems = [], {}, {}, []
    for n, line in enumerate(Path(path).read_text().splitlines()):
        try:
            e = json.loads(line)
        except ValueError:
            problems.append(f"{Path(path).name}:{n + 1} is not JSON")
            continue
        ev = e.get("event")
        if ev == "admitted":
            for k in e.get("keys", []):
                if k in live:
                    problems.append(f"{Path(path).name}:{n + 1} key {k} admitted while live")
                life = {"key": k, "admitted": n, "retired": None, "items": []}
                live[k] = life
                lives.append(life)
        elif ev == "retired":
            for k in e.get("keys", []):
                life = live.pop(k, None)
                if life is not None:
                    life["retired"] = n
        elif ev == "step":
            keys = sorted({it[0] for it in e.get("items", [])})
            steps[e["epoch"]] = {"rows": e.get("rows"), "mode": e.get("mode"), "keys": keys,
                                 "failed": e.get("failed")}
            for it in e.get("items", []):
                life = live.get(it[0])
                if life is None:
                    problems.append(f"{Path(path).name}:{n + 1} item of key {it[0]} not admitted")
                    continue
                life["items"].append([e["epoch"], it])
    return lives, steps, problems


def life_tokens(life):
    """(token ids, float32 logprobs, top-20 [[id, float32]]) of a life's items; an item without logprobs
    or a stop item (not output) is kept out of the logprobs and named."""
    ids, lps, tops, odd = [], [], [], []
    for epoch, it in life["items"]:
        if len(it) >= 4 and isinstance(it[3], list) and len(it[3]) == 2:
            ids.append(it[1])
            lps.append(f32(it[3][0]))
            tops.append([[t[0], f32(t[1])] for t in it[3][1]])
        else:
            odd.append([epoch, it])
    return ids, lps, tops, odd


def response_logprobs(choice):
    lp = (choice or {}).get("logprobs") or {}
    return [f32(x) for x in lp.get("token_logprobs") or []]


def tie(requests, lives_by_rank):
    """Each request to its life: per rank, the requests' groups in send order take the rank's next lives, a
    group's requests matched to them by their logprobs (the response's == the items'). Lives before the first
    tied one (the front's warmup) are skipped; a life left over or skipped later is a problem."""
    problems, ties = [], {}
    by_rank = {}
    for i, rq in enumerate(requests):
        by_rank.setdefault(rq["rank"], []).append(i)
    for rank, idx in sorted(by_rank.items()):
        lives = lives_by_rank.get(rank, [])
        groups = []
        for i in idx:
            if groups and requests[groups[-1][0]]["group"] == requests[i]["group"]:
                groups[-1].append(i)
            else:
                groups.append([i])
        pos, started = 0, False
        for grp in groups:
            want = {i: response_logprobs(requests[i]["choice"]) for i in grp}
            matched = None
            while pos + len(grp) <= len(lives):
                window = lives[pos:pos + len(grp)]
                got = [life_tokens(life)[1] for life in window]
                assign, free = {}, list(range(len(window)))
                for i in grp:
                    hit = next((w for w in free if got[w] == want[i] and want[i]), None)
                    if hit is None:
                        break
                    assign[i] = window[hit]
                    free.remove(hit)
                if len(assign) == len(grp):
                    matched = assign
                    break
                if started:
                    break
                pos += 1
            if matched is None:
                problems.append(f"rank {rank}: group {requests[grp[0]]['group']} ({[requests[i]['prompt'] for i in grp]}) "
                                f"ties to no lives at position {pos} of {len(lives)}")
                break
            started = True
            ties.update(matched)
            pos += len(grp)
        if started and pos < len(lives):
            problems.append(f"rank {rank}: {len(lives) - pos} lives after the last tied request")
    return ties, problems


def switch_lines(control):
    """Per rank the switch lines of its worker log: {name: on}."""
    out = {}
    for r in range(RANKS):
        p = Path(control) / f"actor-{r}.stderr"
        seen = {}
        if p.exists():
            for line in p.read_text(errors="replace").splitlines():
                for name in SWITCH_LINES:
                    if line.startswith(name + " "):
                        fields = dict(f.split("=", 1) for f in line.split()[1:] if "=" in f)
                        seen[name] = fields.get("on")
        out[str(r)] = seen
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
        lives, steps, probs = actor_lives(p)
        lives_by_rank[r], steps_by_rank[r] = lives, steps
        problems += probs
    ties, tie_problems = tie(requests, lives_by_rank)
    problems += tie_problems
    out_rows = []
    for i, rq in enumerate(requests):
        life = ties.get(i)
        row = {k: rq[k] for k in ("kind", "round", "rank", "group", "prompt", "prompt_tokens", "max_tokens", "status")}
        row["http_error"] = rq["error"]
        if life is None:
            row["tied"] = False
            out_rows.append(row)
            continue
        ids, lps, tops, odd = life_tokens(life)
        first = life["items"][0][0] if life["items"] else None
        step = steps_by_rank[rq["rank"]].get(first) if first is not None else None
        row.update({"tied": True, "key": life["key"], "ids": ids, "logprobs": lps, "top": tops, "odd_items": odd,
                    "retired": life["retired"] is not None, "first_epoch": first, "first_step": step,
                    "text_sha256": hashlib.sha256(json.dumps((rq["choice"] or {}).get("text")).encode()).hexdigest()})
        out_rows.append(row)
    rec = {"schema": "hy4-r10e8-record/1", "arm": a.arm, "shape": a.shape, "requests": out_rows,
           "problems": problems, "switches": switch_lines(control),
           "lives": {str(r): len(v) for r, v in lives_by_rank.items()}}
    write_json(Path(a.out), rec)
    tied = sum(1 for x in out_rows if x.get("tied"))
    print(f"R10E8_RECORD {'OK' if not problems and tied == len(out_rows) else 'PROBLEMS'} arm={a.arm} "
          f"tied={tied}/{len(out_rows)} problems={problems[:3]}")
    return 0 if not problems and tied == len(out_rows) else 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step", required=True, choices=["prompts", "workload", "record"])
    p.add_argument("--corpus")
    p.add_argument("--corpus-sha256")
    p.add_argument("--shape", type=int)
    p.add_argument("--prompts")
    p.add_argument("--port", type=int)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--budget-s", type=float, default=240.0)
    p.add_argument("--rounds", type=int, default=ROUNDS)
    p.add_argument("--bi-alone", type=int, default=BI_ALONE)
    p.add_argument("--bi-mixed", type=int, default=BI_MIXED)
    p.add_argument("--run-dir")
    p.add_argument("--requests")
    p.add_argument("--arm")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    return {"prompts": step_prompts, "workload": step_workload, "record": step_record}[a.step](a)


if __name__ == "__main__":
    sys.exit(main())
