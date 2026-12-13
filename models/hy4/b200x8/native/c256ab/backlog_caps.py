"""Hy4's backlog cap count of one server start (reported, never judged): how many decoding requests verified only the
prefill drafts because their rank's queued prompt tokens exceeded `speculative_backlog_tokens`.

The engine has no counter of its own, so the count comes from the eight ranks' step events (actor-<r>.jsonl: mode,
rows, decodes, t) and the arm's print-config (speculative_drafts K, speculative_prefill_drafts p, chunk_rows B, the
backlog). A decoding request verifies 1 + K rows uncapped and 1 + p rows capped; every decode-mode step has rows
(1 + K) * decodes (checked).

Upper bound (every segment between flushes, and every level's timed part): a capped step has more queued prompt tokens
than the backlog, and the backlog is larger than the row budget B, so the step's prompt rows fill the budget and its
rows equal B (the sequence limit cannot stop that here: an active request is a sequence, and a rank never has more
active requests than the limit). A step with decodes and fewer than B rows was therefore not capped, and the capped
verifications are at most the decodes of the extend-mode steps with exactly B rows. Zero proves no cap.

Levels: testkit runs each level as an untimed warmup, a cache flush, then the timed round; the next level's warmup
follows the timed round in the same segment (between two flushes). A level `NAME SEG GLOB` names the segment its timed
round is in and its testkit records (loadgen files, GLOB relative to RUN_DIR). The timed round is the segment's first n
admissions (n = its records): each admission is timed by the start of the rank's next step, the admissions of all ranks
are ordered by that time, and the (n + 1)-th one (the next warmup's first) starts the rest. Steps that start before it
are the timed round's (a later warmup admission on any rank is seen by a step that starts at or after it).
Exact count over the timed round, all ranks: R = the rows of its extend-mode steps, D = their decodes, P = the prompt
rows of its requests (testkit's n_in, less the cached tokens the admissions report). The capped verifications are
C = ((1 + K) * D - (R - P)) / (K - p); it must be an integer in 0..D and at most the upper bound, the admissions must
equal the records, all records ok, no decode-mode step off the model, else NO_RESULT.

Usage: backlog_caps.py RUN_DIR PRINT_CONFIG --level NAME SEG GLOB [--level NAME SEG GLOB ...] --out FILE
       e.g. official: --level c256 -1 'testkit/artifacts/official.*/loadgen.*.jsonl'  (SEG -1: the last segment)
            lowc:     --level c1 1 'testkit/artifacts/lat.c1/loadgen.*.jsonl' --level c16 2 ... --level c64 3 ...
       backlog_caps.py --selftest
Exit 0 (also when a number is NO_RESULT: the file says why), 2 usage or unreadable input.
English-only code (gate: scripts/check-code-english.sh).
"""
import json
import sys
from pathlib import Path

RANKS = 8


def read_events(path):
    out = []
    for line in Path(path).read_text().splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def segments(events):
    """The events split at each flushed event (the flush itself in neither part)."""
    parts, cur = [], []
    for d in events:
        if d.get("event") == "flushed":
            parts.append(cur)
            cur = []
        else:
            cur.append(d)
    parts.append(cur)
    return parts


def start(d):
    t = d.get("t")
    return t[0] if isinstance(t, list) and t else None


def tally(events, k, budget, before=None):
    """Counts over a segment's events; with `before`, only the steps that start before it and the admissions seen by
    those steps."""
    t = {"extend_steps": 0, "extend_rows": 0, "extend_decodes": 0, "extend_steps_with_decodes": 0,
         "full_steps_with_decodes": 0, "capped_upper_bound": 0, "decode_steps_off_model": 0, "admitted": 0, "cached": 0}
    pend_keys = pend_cached = 0
    for d in events:
        e = d.get("event")
        if e == "admitted":
            pend_keys += len(d.get("keys") or [])
            pend_cached += sum(int(c[1]) for c in (d.get("cached") or []))
        elif e == "step":
            s = start(d)
            if before is not None and (s is None or s >= before):
                break
            t["admitted"] += pend_keys
            t["cached"] += pend_cached
            pend_keys = pend_cached = 0
            rows, dec = int(d.get("rows") or 0), int(d.get("decodes") or 0)
            if d.get("mode") == "e":
                if rows == 0 and dec == 0:
                    continue
                t["extend_steps"] += 1
                t["extend_rows"] += rows
                t["extend_decodes"] += dec
                if dec:
                    t["extend_steps_with_decodes"] += 1
                    if rows == budget:
                        t["full_steps_with_decodes"] += 1
                        t["capped_upper_bound"] += dec
            elif d.get("mode") == "d" and dec and rows != (1 + k) * dec:
                t["decode_steps_off_model"] += 1
    if before is None:
        t["admitted"] += pend_keys
        t["cached"] += pend_cached
    return t


def admission_times(events):
    """Each admitted key's time: the start of the rank's next step (None when no step follows)."""
    out, pend = [], 0
    for d in events:
        e = d.get("event")
        if e == "admitted":
            pend += len(d.get("keys") or [])
        elif e == "step" and pend:
            out += [start(d)] * pend
            pend = 0
    return out + [None] * pend


def add(a, b):
    return {key: a.get(key, 0) + b[key] for key in b}


def exact(part, records, k, p):
    ex = {"status": "NO_RESULT", "problems": []}
    ok = [x for x in records if x.get("ok")]
    prompt = sum(int(x.get("n_in") or 0) for x in ok) - part["cached"]
    num = (1 + k) * part["extend_decodes"] - (part["extend_rows"] - prompt)
    ex.update(records=len(records), records_ok=len(ok), prompt_rows=prompt, extend_rows=part["extend_rows"],
              extend_decodes=part["extend_decodes"], upper_bound=part["capped_upper_bound"])
    if not records:
        ex["problems"].append("no testkit records")
    if len(ok) != len(records):
        ex["problems"].append(f"{len(records) - len(ok)} records not ok")
    if part["admitted"] != len(records):
        ex["problems"].append(f"{part['admitted']} admissions in the timed round, {len(records)} records")
    if part["decode_steps_off_model"]:
        ex["problems"].append(f"{part['decode_steps_off_model']} decode-mode steps without (1 + K) rows a decode")
    if k <= p:
        ex["problems"].append("no cap exists (drafts not above prefill drafts)")
    elif num < 0 or num % (k - p) or num // (k - p) > part["extend_decodes"]:
        ex["problems"].append(f"the accounting gives {num}/{k - p} capped verifications of {part['extend_decodes']}")
    else:
        ex["capped"] = num // (k - p)
        if ex["capped"] > part["capped_upper_bound"]:
            ex["problems"].append(f"exact {ex['capped']} above the upper bound {part['capped_upper_bound']}")
    if not ex["problems"]:
        ex["status"] = "EXACT"
    return ex


def count(per_rank_events, cfg, levels):
    """per_rank_events: {rank: [events]}; cfg: the print-config's scheduler table; levels: [(name, seg, records)]."""
    k, p = int(cfg["speculative_drafts"]), int(cfg["speculative_prefill_drafts"])
    budget, backlog = int(cfg["chunk_rows"]), int(cfg["speculative_backlog_tokens"])
    res = {"drafts": k, "prefill_drafts": p, "budget": budget, "backlog_tokens": backlog, "segments": [],
           "levels": {}, "problems": []}
    if backlog <= budget:
        res["problems"].append(f"backlog {backlog} not above the row budget {budget}: the upper bound does not hold")
    counts = {}
    for r, ev in per_rank_events.items():
        counts.setdefault(len(segments(ev)), []).append(r)
    if len(counts) != 1:
        res["problems"].append(f"ranks differ in their flush counts: {counts}")
        return res
    n = next(iter(counts))
    split = {r: segments(ev) for r, ev in per_rank_events.items()}
    for i in range(n):
        tot = {}
        for r in sorted(split):
            tot = add(tot, tally(split[r][i], k, budget))
        tot["index"] = i
        res["segments"].append(tot)
    res["capped_upper_bound"] = sum(s["capped_upper_bound"] for s in res["segments"])
    for name, seg, records in levels:
        lv = {"segment": seg, "records": len(records)}
        if not -n <= seg < n:
            lv.update(status="NO_RESULT", problems=[f"segment {seg} of {n}"])
            res["levels"][name] = lv
            continue
        times = sorted((t for r in split for t in admission_times(split[r][seg]) if t is not None))
        unseen = sum(1 for r in split for t in admission_times(split[r][seg]) if t is None)
        before, problems = None, []
        if len(times) + unseen > len(records):
            if len(times) <= len(records):
                problems.append("the next warmup's admissions have no step after them")
            else:
                before = times[len(records)]
                if len(records) and times[len(records) - 1] >= before:
                    problems.append("the timed round's last admission and the next warmup's first share a step start")
        lv["rest_starts_at"] = before
        part = {}
        for r in sorted(split):
            part = add(part, tally(split[r][seg], k, budget, before))
        lv["timed_round"] = part
        lv["exact"] = exact(part, records, k, p)
        lv["exact"]["problems"] = problems + lv["exact"]["problems"]
        if problems:
            lv["exact"]["status"] = "NO_RESULT"
        res["levels"][name] = lv
    return res


def selftest():
    cfg = {"speculative_drafts": 5, "speculative_prefill_drafts": 0, "chunk_rows": 100, "speculative_backlog_tokens": 400}
    clock = [0]

    def step(mode, rows, dec):
        clock[0] += 10
        return {"event": "step", "mode": mode, "rows": rows, "decodes": dec, "t": [clock[0], 0, 0, clock[0] + 5]}
    fl = {"event": "flushed"}
    # rank 0: a warmup segment, then the timed segment: a capped full step (3 decodes verify 1 row each, 97 prompt
    # rows), an uncapped short step (2 decodes = 12 rows, 50 prompt rows), an uncapped full step (4 decodes = 24 rows,
    # 76 prompt rows: in the bound, not capped), a decode step and an uncapped step of one decode alone (6 rows).
    # Prompt rows 97 + 50 + 76 = 223 = the records' n_in 150 + 73; capped exactly 3, at most 3 + 4 = 7.
    r0 = [step("e", 60, 0), fl, {"event": "admitted", "keys": [1, 2]}, step("e", 100, 3), step("e", 62, 2),
          step("e", 100, 4), step("d", 18, 3), step("e", 6, 1)]
    others = {r: [step("e", 10, 0), fl] for r in range(1, RANKS)}
    recs = [{"ok": True, "n_in": 150}, {"ok": True, "n_in": 73}]
    res = count({0: r0, **others}, cfg, [("t", -1, recs)])
    ex = res["levels"]["t"]["exact"]
    assert ex["status"] == "EXACT" and ex["capped"] == 3, ex
    assert res["segments"][1]["capped_upper_bound"] == 7 and res["capped_upper_bound"] == 7, res["segments"][1]
    # the same timed round followed by the next level's warmup in the same segment (a full step with 5 decodes and a
    # new admission on rank 1): the timed round is unchanged, the segment's bound grows by 5
    clock[0] = 0
    r0 = [step("e", 60, 0), fl, {"event": "admitted", "keys": [1, 2]}, step("e", 100, 3), step("e", 62, 2),
          step("e", 100, 4), step("d", 18, 3), step("e", 6, 1)]
    r1 = [step("e", 10, 0), fl, step("d", 0, 0), {"event": "admitted", "keys": [7]}]
    clock[0] += 100
    r1 += [step("e", 100, 5)]
    res = count({0: r0, 1: r1, **{r: [step("e", 10, 0), fl] for r in range(2, RANKS)}}, cfg, [("t", 1, recs)])
    lv = res["levels"]["t"]
    assert lv["exact"]["status"] == "EXACT" and lv["exact"]["capped"] == 3 and lv["timed_round"]["admitted"] == 2, lv
    assert res["segments"][1]["capped_upper_bound"] == 12, res["segments"][1]
    # nothing capped and no full step with decodes: bound 0, exact 0
    r0z = [step("e", 60, 0), fl, {"event": "admitted", "keys": [1, 2]}, step("e", 62, 2), step("e", 30, 0),
           step("d", 12, 2)]
    z = count({0: r0z, **others}, cfg, [("t", -1, [{"ok": True, "n_in": 50}, {"ok": True, "n_in": 30}])])
    assert z["capped_upper_bound"] == 0 and z["levels"]["t"]["exact"]["capped"] == 0, z
    # cached tokens reported at admission are not prompt rows
    r0c = [fl, {"event": "admitted", "keys": [1], "cached": [[1, 20]]}, step("e", 62, 2)]
    c = count({0: r0c, **others}, cfg, [("t", -1, [{"ok": True, "n_in": 70}])])
    assert c["levels"]["t"]["exact"]["status"] == "EXACT" and c["levels"]["t"]["exact"]["capped"] == 0, c
    # a decode step off the model; a record missing; ranks with different flush counts
    bad = count({0: r0 + [step("d", 17, 3)], **others}, cfg, [("t", -1, recs)])
    assert bad["levels"]["t"]["exact"]["status"] == "NO_RESULT"
    miss = count({0: r0, **others}, cfg, [("t", -1, recs[:1] + [{"ok": False, "n_in": 73}])])
    assert miss["levels"]["t"]["exact"]["status"] == "NO_RESULT"
    odd = count({0: r0 + [fl], **others}, cfg, [("t", -1, recs)])
    assert odd["problems"] and not odd["segments"]
    print("backlog_caps selftest OK")


def main(argv):
    if argv[:1] == ["--selftest"]:
        selftest()
        return 0
    try:
        run, pc = Path(argv[0]), Path(argv[1])
        levels, out, i = [], None, 2
        while i < len(argv):
            if argv[i] == "--level":
                levels.append((argv[i + 1], int(argv[i + 2]), argv[i + 3]))
                i += 4
            elif argv[i] == "--out":
                out = Path(argv[i + 1])
                i += 2
            else:
                raise ValueError(argv[i])
        if out is None or not levels:
            raise ValueError("--out and a --level are needed")
    except (IndexError, ValueError) as e:
        print(f"usage: {e}\n" + __doc__.split("Usage:")[1].split("Exit")[0], file=sys.stderr)
        return 2
    try:
        cfg = json.load(open(pc))["scheduler"]
    except (OSError, ValueError, KeyError) as e:
        print(f"print-config {pc}: {e}", file=sys.stderr)
        return 2
    controls = sorted(run.glob("tmp/inferground-hy4-*/control"))
    if len(controls) != 1:
        res = {"problems": [f"{len(controls)} control directories"], "segments": [], "levels": {}}
    else:
        per_rank = {r: read_events(controls[0] / f"actor-{r}.jsonl") for r in range(RANKS)
                    if (controls[0] / f"actor-{r}.jsonl").is_file()}
        if len(per_rank) != RANKS:
            res = {"problems": [f"{len(per_rank)} actor logs of {RANKS}"], "segments": [], "levels": {}}
        else:
            lv = []
            for name, seg, pattern in levels:
                records = []
                for f in sorted(run.glob(pattern)):
                    records += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
                lv.append((name, seg, records))
            res = count(per_rank, cfg, lv)
    res["schema"] = "hy4-backlog-caps/1"
    json.dump(res, open(out, "w"), indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
