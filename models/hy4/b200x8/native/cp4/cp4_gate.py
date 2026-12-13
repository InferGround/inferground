"""Criteria of Hy4's 8-GPU pooled prefill job (scripts/hy4/cp4.sh), fixed before any data.

The job answers two questions about pooled prefill ([scheduler] pooled_prefill, off by default): is it bitwise (the
same outputs as without it, and the switch's code off changes nothing against the head it was built on), and what does
its per-layer KV exchange cost against the planner's model of it.

One lease, four arms, each its own server start of the release form, in this order:
  O    the head's release binary, as built (it has no pooled prefill);
  N0   the candidate binary with the switch off (as served: no key);
  NP   the candidate with [scheduler] pooled_prefill = true;
  NPT  NP with HY4_DEBUG_POOLED_EXCHANGE_TIMING=1 (timing events around every layer's exchange: they copy and order
       nothing, so NPT is held to N0's bits as NP is).
Each arm runs the same requests (cp4_lease.py workload): main (P0..P7 on ranks 0..7 at once, an even load), solo
(A, 12,288 tokens, alone on rank 0), max (M, 16,384, alone on rank 7), pair (X 9,000 on rank 2 and Y 5,000 on rank 5
at once), busy (D1..D7 decoding 128 tokens on ranks 1..7 while A2, 12,288, arrives on rank 0). Greedy, top-20 logprobs.

Record requirements (an arm that misses one is incomplete; any incomplete arm without a difference is NO_RESULT):
  R1  record.json present with its schema and arm; no record problems (actor logs complete, every request tied to its
      life by its logprobs).
  R2  every planned request: HTTP 200, tied, retired, max_tokens token ids, float32 logprobs and top-20 lists.
  R3  pooling took effect where it must and nowhere else: on NP and NPT every solo, max and busy A2 request had a
      pooled step on its rank between its admission and its first token, and in every busy round at least one of
      D1..D7 got a token from a pooled step (decoders shared a pooled step); on O and N0 no step of any rank is
      pooled. Every pooled epoch has a pooled record on all eight ranks.
  R4  the worker log lines: on N0 every rank's HY4_POOLED_PREFILL has on=0 and there is no HY4_POOLED_PREFILL_EXCHANGE;
      on FB (the switch on, a start that fell back at the startup bound; used by cp4s_gate.py) every rank's has on=0
      and fell_back=1, its HY4_POOLED_PREFILL_EXCHANGE has communicator_bytes, its HY4_POOLED_PREFILL_FALLBACK
      has short_max above 0 and its HY4_POOLED_PREFILL_RETIRE says outcome=continue with the five readings
      (free_before_retire, free_before_barrier, free_after_barrier, returned, global_short) as integers; FB is judged as N0 for R3 (no step pooled) and R5;
      on NP and NPT every rank's has on=1 and its HY4_POOLED_PREFILL_EXCHANGE has communicator_bytes, with timing=0 on
      NP and timing=1 on NPT; on O neither line (the head has no pooled prefill).
  R5  the exchange timing: on NPT every pooled epoch has exchange_ms on at least one rank; on NP none has it.

Comparisons (requests that meet their requirements only; a request's output = its token ids, float32 logprobs and
top-20 ids with float32 logprobs, compared exactly):
  C1 repeat  within each arm, every round of a (case, prompt) is identical (a race shows as a round that differs);
  C3 cross   every arm's requests against N0's, request by request: O (the switch's code off changes nothing), NP and
             NPT (pooled prefill is bitwise).
Verdict: FAIL when any comparison differs; else NO_RESULT when an arm is incomplete; else PASS.

Exchange cost (reported with its own verdict, from NPT's pooled epochs whose ranks reported exchange_ms): per epoch
the median over the reporting ranks of exchange_ms (each rank's sum of its layers' exchange spans on its stream, waits
for peers included) against the planner's exchange term model_ms[2]; k = sum of the medians / sum of the model terms
(also reported with the minimum and the maximum in place of the median). COST_OK k <= 2, COST_REVIEW 2 < k <= 3,
COST_STOP k > 3 (a prior off by three times stops); COST_NO_RESULT without such an epoch. Reported, never judged: each
pooled arm's communicator bytes per rank (against the pool's give-up of 640 tokens x 47,832 B less the exchange
buffers, plus the startup bound's 128 MiB margin), and per case the median request latency of each arm.

Under rehearsal (MOCK) the verdicts are MOCK_PASS / MOCK_FAIL / MOCK_NO_RESULT and MOCK_COST_*.
Exit: 0 PASS with cost OK or REVIEW, 1 FAIL, 3 NO_RESULT, 6 PASS with COST_STOP or COST_NO_RESULT.
English-only code (gate: scripts/check-code-english.sh).
"""
import copy
import json
import statistics
import sys
import tempfile
from pathlib import Path

SCHEMA = "hy4-cp4-record/1"
VERDICT_SCHEMA = "hy4-cp4-verdict/1"
ARMS = ("O", "N0", "NP", "NPT")
REFERENCE = "N0"
EXACT = ("O", "NP", "NPT")
POOLED_ARMS = ("NP", "NPT")
POOL_REQUIRED = {("solo", "A"), ("max", "M"), ("busy", "A2")}
DECODE_TOKENS = 128
RANKS = 8
TOP = 20
# The five readings of a start that fell back (HY4_POOLED_PREFILL_RETIRE).
RETIRE_READINGS = ("free_before_retire", "free_before_barrier", "free_after_barrier", "returned", "global_short")
# The planned requests: (kind, prompt) -> (rounds, max_tokens); one request each per round.
PLANNED = {**{("main", f"P{k}"): (3, 16) for k in range(RANKS)}, ("solo", "A"): (3, 16), ("max", "M"): (2, 16),
           ("pair", "X"): (3, 16), ("pair", "Y"): (3, 16), **{("busy", f"D{k}"): (3, DECODE_TOKENS) for k in range(1, RANKS)},
           ("busy", "A2"): (3, 16)}
EXCHANGE_TOKENS = 640
KV_BYTES_PER_TOKEN = 47_832
POOL_MARGIN = 128 << 20
COST_OK, COST_STOP = 2.0, 3.0


def output(rq):
    return (rq.get("ids"), rq.get("logprobs"), rq.get("top"))


def requirements(arm, rec):
    """The arm's record problems (empty: complete) and its usable requests {(kind, prompt, round): request}."""
    problems, usable = [], {}
    if rec is None:
        return [f"{arm}: no record"], usable
    if rec.get("schema") != SCHEMA or rec.get("arm") != arm:
        return [f"{arm}: record schema or arm differs"], usable
    problems += [f"{arm}: {p}" for p in rec.get("problems", [])]
    seen = {}
    for rq in rec.get("requests", []):
        k = (rq.get("kind"), rq.get("prompt"))
        seen.setdefault(k, []).append(rq)
        want = PLANNED.get(k)
        name = f"{arm}: {k[0]} {k[1]} round {rq.get('round')}"
        if want is None:
            problems.append(f"{name}: not planned")
            continue
        n = want[1]
        bad = []
        if rq.get("status") != 200:
            bad.append(f"HTTP {rq.get('status')}")
        if not rq.get("tied"):
            bad.append("not tied")
        else:
            if not rq.get("retired"):
                bad.append("not retired")
            if len(rq.get("ids") or []) != n or len(rq.get("logprobs") or []) != n or len(rq.get("top") or []) != n:
                bad.append("token count")
            if any(len(t) != TOP for t in rq.get("top") or []):
                bad.append("top-20 lists")
            if rq.get("odd_items"):
                bad.append("items without logprobs")
            if arm in POOLED_ARMS and k in POOL_REQUIRED and not rq.get("pooled_waits"):
                bad.append("no pooled step before its first token (R3)")
        if bad:
            problems.append(f"{name}: {', '.join(bad)}")
        else:
            usable[(k[0], k[1], rq.get("round"))] = rq
    for k, (rounds, _) in PLANNED.items():
        if len(seen.get(k, [])) != rounds:
            problems.append(f"{arm}: {k[0]} {k[1]} has {len(seen.get(k, []))} of {rounds} requests")
    if arm in POOLED_ARMS:
        rounds = {rq.get("round") for rq in seen.get(("busy", "A2"), [])}
        for rnd in sorted(rounds, key=str):
            if not any(rq.get("pooled_items") for k in range(1, RANKS) for rq in seen.get(("busy", f"D{k}"), [])
                       if rq.get("round") == rnd):
                problems.append(f"{arm}: busy round {rnd}: no decoder got a token from a pooled step (R3)")
    pooled = rec.get("pooled", {})
    if arm in POOLED_ARMS:
        for ep, s in pooled.items():
            if s.get("missing"):
                problems.append(f"{arm}: pooled epoch {ep} lacks the record on ranks {s['missing']} (R3)")
    elif pooled:
        problems.append(f"{arm}: {len(pooled)} pooled steps with the switch off (R3)")
    lines = rec.get("lines", {})
    for r in range(RANKS):
        got = lines.get(str(r), {})
        on = got.get("HY4_POOLED_PREFILL", {}).get("on")
        ex = got.get("HY4_POOLED_PREFILL_EXCHANGE")
        if arm == "O":
            if got.get("HY4_POOLED_PREFILL") or ex:
                problems.append(f"O: rank {r} logs a pooled prefill line (R4)")
        elif arm == "N0":
            if on != "0" or ex:
                problems.append(f"N0: rank {r} pooled prefill lines on={on} exchange={ex is not None} (R4)")
        elif arm == "FB":
            back = got.get("HY4_POOLED_PREFILL", {}).get("fell_back")
            fb = got.get("HY4_POOLED_PREFILL_FALLBACK") or {}
            ret = got.get("HY4_POOLED_PREFILL_RETIRE") or {}
            readings = all(str(ret.get(k, "")).lstrip("-").isdigit() for k in RETIRE_READINGS)
            if on != "0" or back != "1" or not ex or "communicator_bytes" not in ex or not int(fb.get("short_max", 0) or 0) > 0:
                problems.append(f"FB: rank {r} pooled prefill lines on={on} fell_back={back} exchange={ex is not None} "
                                f"fallback={fb or None} (R4)")
            if ret.get("outcome") != "continue" or not readings:
                problems.append(f"FB: rank {r} retire line {ret or None} (R4)")
        else:
            timing = "1" if arm == "NPT" else "0"
            if on != "1" or not ex or "communicator_bytes" not in ex or ex.get("timing") != timing:
                problems.append(f"{arm}: rank {r} pooled prefill lines on={on} exchange={ex} (R4)")
    timed = {ep: any(v.get("exchange_ms") is not None for v in s.get("ranks", {}).values()) for ep, s in pooled.items()}
    if arm == "NPT" and not all(timed.values()):
        problems.append(f"NPT: pooled epochs without exchange_ms: {[ep for ep, t in timed.items() if not t][:5]} (R5)")
    if arm == "NP" and any(timed.values()):
        problems.append("NP: exchange_ms without the timing knob (R5)")
    return problems, usable


def cost(rec):
    """The exchange cost from NPT's record: k by the median, minimum and maximum over the reporting ranks."""
    sums = {"median": 0.0, "min": 0.0, "max": 0.0}
    model, epochs = 0.0, 0
    for s in (rec or {}).get("pooled", {}).values():
        values = [v["exchange_ms"] for v in s.get("ranks", {}).values() if v.get("exchange_ms") is not None]
        m = (s.get("model_ms") or [None, None, None])[2]
        if not values or not m:
            continue
        epochs += 1
        model += m
        sums["median"] += statistics.median(values)
        sums["min"] += min(values)
        sums["max"] += max(values)
    if epochs == 0:
        return {"verdict": "COST_NO_RESULT", "epochs": 0}
    k = {name: round(v / model, 4) for name, v in sums.items()}
    verdict = "COST_OK" if k["median"] <= COST_OK else ("COST_REVIEW" if k["median"] <= COST_STOP else "COST_STOP")
    return {"verdict": verdict, "epochs": epochs, "k": k, "model_ms": round(model, 3),
            "measured_ms": {name: round(v, 3) for name, v in sums.items()}}


def memory(records, buffer_bytes=None):
    out = {}
    for arm in POOLED_ARMS:
        rec = records.get(arm) or {}
        per = {}
        for r, got in rec.get("lines", {}).items():
            ex = got.get("HY4_POOLED_PREFILL_EXCHANGE") or {}
            if "communicator_bytes" in ex:
                per[r] = int(ex["communicator_bytes"])
                buffer_bytes = buffer_bytes or int(ex.get("buffer_bytes", 0))
        if per:
            room = EXCHANGE_TOKENS * KV_BYTES_PER_TOKEN - (buffer_bytes or 0)
            out[arm] = {"communicator_bytes": per, "max": max(per.values()), "pool_room": room,
                        "over_room": max(per.values()) > room, "over_room_and_margin": max(per.values()) > room + POOL_MARGIN}
    return out


def latency(records):
    out = {}
    for arm, rec in records.items():
        by = {}
        for rq in (rec or {}).get("requests", []):
            if rq.get("latency_s") is not None:
                by.setdefault(f"{rq['kind']}/{rq['prompt']}", []).append(rq["latency_s"])
        out[arm] = {k: round(statistics.median(v), 3) for k, v in sorted(by.items())}
    return out


def judge(records):
    problems, usable = [], {}
    for arm in ARMS:
        p, u = requirements(arm, records.get(arm))
        problems += p
        usable[arm] = u
    differences = []
    for arm in ARMS:
        groups = {}
        for (kind, prompt, rnd), rq in usable[arm].items():
            groups.setdefault((kind, prompt), []).append((rnd, rq))
        for (kind, prompt), rows in sorted(groups.items()):
            rows.sort(key=lambda x: x[0])
            first = output(rows[0][1])
            for rnd, rq in rows[1:]:
                if output(rq) != first:
                    differences.append(f"C1 {arm}: {kind} {prompt} round {rnd} differs from round {rows[0][0]}")
    ref = usable[REFERENCE]
    compared = {}
    for arm in EXACT:
        n = 0
        for key, rq in sorted(usable[arm].items()):
            if key in ref:
                n += 1
                if output(rq) != output(ref[key]):
                    differences.append(f"C3 {arm}: {key[0]} {key[1]} round {key[2]} differs from N0")
        compared[arm] = n
    verdict = "FAIL" if differences else ("NO_RESULT" if problems else "PASS")
    return {"verdict": verdict, "differences": differences, "problems": problems, "compared": compared,
            "cost": cost(records.get("NPT")), "memory": memory(records), "latency": latency(records)}


def exit_code(v):
    if v["verdict"] == "FAIL":
        return 1
    if v["verdict"] == "NO_RESULT":
        return 3
    return 0 if v["cost"]["verdict"] in ("COST_OK", "COST_REVIEW") else 6


def selftest():
    def request(kind, prompt, rnd, rank, n, pooled, pooled_items=0):
        ids = [hash((prompt, i)) % 1000 for i in range(n)]
        return {"kind": kind, "prompt": prompt, "round": rnd, "rank": rank, "status": 200, "tied": True,
                "retired": True, "ids": ids, "logprobs": [f"{i:08x}" for i in ids],
                "top": [[[i, "00000000"]] * TOP for i in ids], "odd_items": [], "pooled_waits": pooled,
                "pooled_items": pooled_items,
                "latency_s": 1.0}

    def record(arm):
        pooled = arm in POOLED_ARMS
        reqs = []
        for (kind, prompt), (rounds, n) in PLANNED.items():
            for rnd in range(1, rounds + 1):
                shares = pooled and kind == "busy" and prompt != "A2"
                reqs.append(request(kind, prompt, rnd, 0, n, 1 if pooled and kind != "main" else 0, 5 if shares else 0))
        lines = {}
        for r in range(RANKS):
            if arm == "O":
                lines[str(r)] = {}
            elif arm == "N0":
                lines[str(r)] = {"HY4_POOLED_PREFILL": {"on": "0"}}
            else:
                lines[str(r)] = {"HY4_POOLED_PREFILL": {"on": "1"},
                                 "HY4_POOLED_PREFILL_EXCHANGE": {"communicator_bytes": "1000", "buffer_bytes": "25000000",
                                                                 "timing": "1" if arm == "NPT" else "0"}}
        steps = {}
        if pooled:
            for ep in (10, 20):
                steps[str(ep)] = {"model_ms": [50.0, 80.0, 20.0], "missing": [],
                                  "ranks": {str(r): {"exchange_ms": (30.0 + r) if arm == "NPT" else None}
                                            for r in range(RANKS)}}
        return {"schema": SCHEMA, "arm": arm, "requests": reqs, "problems": [], "lines": lines, "pooled": steps}

    clean = {arm: record(arm) for arm in ARMS}
    v = judge(clean)
    assert v["verdict"] == "PASS" and v["cost"]["verdict"] == "COST_OK", v
    assert abs(v["cost"]["k"]["median"] - 33.5 / 20.0) < 1e-3, v["cost"]
    assert exit_code(v) == 0
    # A repeat difference in NP, a cross difference in O.
    bad = copy.deepcopy(clean)
    next(r for r in bad["NP"]["requests"] if r["kind"] == "solo" and r["round"] == 2)["logprobs"][0] = "ffffffff"
    v = judge(bad)
    assert v["verdict"] == "FAIL" and any(d.startswith("C1 NP") for d in v["differences"]), v
    bad = copy.deepcopy(clean)
    next(r for r in bad["O"]["requests"] if r["prompt"] == "P3")["top"][2][0] = [7, "00000001"]
    v = judge(bad)
    assert v["verdict"] == "FAIL" and any(d.startswith("C3 O") for d in v["differences"]), v
    # No pooled step on a required request; pooled steps with the switch off; wrong lines; no timing.
    for mutate, needle in [
        (lambda r: next(q for q in r["NP"]["requests"] if q["kind"] == "max").update(pooled_waits=0), "R3"),
        (lambda r: next(q for q in r["NPT"]["requests"] if q["prompt"] == "A2").update(pooled_waits=0), "R3"),
        (lambda r: [q.update(pooled_items=0) for q in r["NP"]["requests"] if q["kind"] == "busy" and q["round"] == 2],
         "busy round 2"),
        (lambda r: r["N0"].update(pooled={"5": {"model_ms": [1, 1, 1], "ranks": {}, "missing": []}}), "R3"),
        (lambda r: r["NPT"]["lines"]["3"]["HY4_POOLED_PREFILL_EXCHANGE"].update(timing="0"), "R4"),
        (lambda r: r["O"]["lines"]["0"].update(HY4_POOLED_PREFILL={"on": "0"}), "R4"),
        (lambda r: [s["ranks"][k].update(exchange_ms=None) for s in r["NPT"]["pooled"].values() for k in s["ranks"]], "R5"),
        (lambda r: r["NP"]["requests"].pop(), "requests"),
        (lambda r: r.pop("NPT"), "no record"),
    ]:
        bad = copy.deepcopy(clean)
        mutate(bad)
        v = judge(bad)
        assert v["verdict"] == "NO_RESULT" and any(needle in p for p in v["problems"]), (needle, v["problems"][:3])
    # FB: a start that fell back is held to N0's R3 and its own R4.
    fb = copy.deepcopy(clean["N0"])
    fb["arm"] = "FB"
    fb["lines"] = {str(r): {"HY4_POOLED_PREFILL": {"on": "0", "fell_back": "1"},
                            "HY4_POOLED_PREFILL_EXCHANGE": {"communicator_bytes": "3305193468", "timing": "1"},
                            "HY4_POOLED_PREFILL_FALLBACK": {"short_bytes": "2288471044", "short_max": "2288471044"},
                            "HY4_POOLED_PREFILL_RETIRE": {"outcome": "continue", "free_before_retire": "52967440384",
                                                          "free_before_barrier": "56006213632",
                                                          "free_after_barrier": "56006213632", "returned": "3038773248",
                                                          "global_short": "0"}}
                   for r in range(RANKS)}
    p, usable = requirements("FB", fb)
    assert not p and len(usable) == len(requirements("N0", clean["N0"])[1]), p
    for mutate, needle in [
        (lambda r: r["lines"]["2"]["HY4_POOLED_PREFILL"].update(fell_back="0"), "R4"),
        (lambda r: r["lines"]["5"].pop("HY4_POOLED_PREFILL_FALLBACK"), "R4"),
        (lambda r: r["lines"]["3"].pop("HY4_POOLED_PREFILL_RETIRE"), "retire line"),
        (lambda r: r["lines"]["4"]["HY4_POOLED_PREFILL_RETIRE"].update(outcome="refuse"), "retire line"),
        (lambda r: r["lines"]["1"]["HY4_POOLED_PREFILL_RETIRE"].update(global_short="none"), "retire line"),
        (lambda r: r["lines"]["0"]["HY4_POOLED_PREFILL"].update(on="1"), "R4"),
        (lambda r: r.update(pooled={"5": {"model_ms": [1, 1, 1], "ranks": {}, "missing": []}}), "R3"),
    ]:
        bad = copy.deepcopy(fb)
        mutate(bad)
        p, _ = requirements("FB", bad)
        assert any(needle in x for x in p), (needle, p[:3])
    # The cost bands.
    slow = copy.deepcopy(clean)
    for s in slow["NPT"]["pooled"].values():
        for x in s["ranks"].values():
            x["exchange_ms"] = 120.0
    v = judge(slow)
    assert v["verdict"] == "PASS" and v["cost"]["verdict"] == "COST_STOP" and exit_code(v) == 6, v["cost"]
    for x in slow["NPT"]["pooled"].values():
        for y in x["ranks"].values():
            y["exchange_ms"] = 60.0
    assert judge(slow)["cost"]["verdict"] == "COST_REVIEW"
    m = judge(clean)["memory"]["NP"]
    assert m["max"] == 1000 and m["pool_room"] == EXCHANGE_TOKENS * KV_BYTES_PER_TOKEN - 25_000_000
    with tempfile.TemporaryDirectory() as d:
        for arm, rec in clean.items():
            Path(d, arm).mkdir()
            Path(d, arm, "record.json").write_text(json.dumps(rec))
        assert main([d]) == 0 and json.loads(Path(d, "cp4-verdict.json").read_text())["verdict"] == "PASS"
        assert main([d, "--rehearsal"]) == 0
        assert json.loads(Path(d, "cp4-verdict.json").read_text())["verdict"] == "MOCK_PASS"
    print("CP4_GATE_SELFTEST OK")
    return 0


def main(argv):
    if argv[:1] == ["--selftest"]:
        return selftest()
    out = Path(argv[0])
    rehearsal = "--rehearsal" in argv
    records = {}
    for arm in ARMS:
        p = out / arm / "record.json"
        records[arm] = json.loads(p.read_text()) if p.exists() else None
    v = judge(records)
    code = exit_code(v)
    if rehearsal:
        v["verdict"] = "MOCK_" + v["verdict"]
        v["cost"]["verdict"] = "MOCK_" + v["cost"]["verdict"]
    v["schema"] = VERDICT_SCHEMA
    (out / "cp4-verdict.json").write_text(json.dumps(v, indent=1, sort_keys=True) + "\n")
    print(f"CP4_VERDICT {v['verdict']} {v['cost']['verdict']} k={v['cost'].get('k')} compared={v['compared']} "
          f"differences={len(v['differences'])} problems={len(v['problems'])} {v['problems'][:3]}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
