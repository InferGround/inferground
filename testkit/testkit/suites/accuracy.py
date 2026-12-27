"""accuracy: eval-set scores vs the reference engine within noise.

Gate: |acc - ref| <= accuracy_tolerance_sigma * sqrt(se^2 + se_ref^2), with
binomial standard errors on both sides. Prompt builders and scorers are the
SGLang simple-evals / few_shot_gsm8k ports in testkit/evals.
"""

from __future__ import annotations

import math

import numpy as np

from testkit.core import InfraError, Skip, case, check
from testkit.evals import mmmu as mm
from testkit.evals import simple_evals as se
from testkit.suites.common import always_thinks, chat_item, failed, run_items, thinking_kwargs


def _max_tokens(ctx) -> int:
    """Generation budget: the profile's accuracy.max_tokens, or --set accuracy.max_tokens=N."""
    return int(ctx.options.get("accuracy.max_tokens") or ctx.model.get("accuracy.max_tokens", 4096))


def _tier(ctx) -> str:
    """Baseline metric suffix of a non-default budget ('' or '@65536'): tiers live side by side."""
    mt = _max_tokens(ctx)
    return "" if mt == int(ctx.model.get("accuracy.max_tokens", 4096)) else f"@{mt}"


# Per-request read timeout of a generation budget: the slowest request seen at C128 decoded ~40
# tokens/s (B2g, 65536 tier, timed out at the 900 s default); half of that plus start-up slack.
SLOWEST_TOK_PER_S = 20.0


def _timeout(ctx) -> float:
    return max(float(ctx.client.timeout), _max_tokens(ctx) / SLOWEST_TOK_PER_S + 600.0)


def _decoding(ctx) -> dict:
    """Chat accuracy decoding. accuracy.decoding = "recommended" (for thinking
    models: greedy decoding loops until max_tokens) takes temperature / top_p from the
    profile's [sampling] (the model's generation_config); otherwise greedy, or an explicit
    accuracy.temperature / accuracy.top_p."""
    if ctx.model.get("accuracy.decoding") == "recommended":
        t, p = ctx.model.get("sampling.temperature"), ctx.model.get("sampling.top_p")
        if t is None or p is None:
            raise InfraError("accuracy.decoding = recommended needs [sampling] temperature and top_p")
        return {"name": "sampled", "temperature": float(t), "top_p": float(p)}
    t = float(ctx.model.get("accuracy.temperature", 0.0))
    if t > 0:
        return {"name": "sampled", "temperature": t,
                "top_p": float(ctx.model.get("accuracy.top_p", ctx.model.get("sampling.top_p", 1.0)))}
    return {"name": "greedy", "temperature": 0.0}


def _suffix(ctx, chat: bool = True) -> str:
    """Baseline metric suffix: budget tier, then '.sampled' for sampled chat decoding; greedy
    readings keep the plain names, so the two decodings never compare with each other. A case with
    its own budget (ctx.shared["accuracy_case_tier"]) names that one instead of the profile's."""
    own = ctx.shared.get("accuracy_case_tier")
    if own:
        return own
    return _tier(ctx) + (".sampled" if chat and _decoding(ctx)["name"] == "sampled" else "")


def _chat_kw(ctx, thinking: bool | None = None) -> dict:
    dec = _decoding(ctx)
    kw = {"max_tokens": _max_tokens(ctx), "temperature": dec["temperature"]}
    if dec["name"] == "sampled":
        kw["top_p"] = dec["top_p"]
    if thinking is None:
        thinking = bool(ctx.model.get("accuracy.thinking", False))
    tk = thinking_kwargs(ctx, thinking)
    kw.update(tk)
    return kw


def _content(text: str | None, ctx=None) -> str:
    """The answer to score: after the think block, whichever field the engine put it in."""
    from testkit.client import answer_part
    from testkit.suites.common import always_thinks

    return answer_part(text, always_thinks(ctx) if ctx is not None else False)


def gsm8k_preds(records: list, *, thinks: bool) -> list:
    """The scored value of each GSM8K reply (INVALID for a failed request). The rescoring of a
    reference from its recorded outputs uses this too."""
    from testkit.client import answer_part

    return [se.gsm8k_answer(answer_part(r.get("text"), thinks)) if r.get("ok") else se.INVALID for r in records]


def _looping(text: str, probe: int = 200, window: int = 30000) -> bool:
    """The reply's last `probe` characters occur 3+ times in its last `window` characters."""
    t = (text or "").rstrip("\x00")
    return len(t) >= probe and t[-window:].count(t[-probe:]) >= 3


def _truncation(ctx, records: list, *, thinking: bool, chat: bool = True) -> None:
    """Report only: replies cut at max_tokens with no answer yet (still
    reasoning for a thinking model), and whether that rate is significantly above the
    reference's (one-sided Fisher p; not a gate until the first InferGround round) or below it (the
    other side: fewer cut replies than the reference also moves the accuracy,
    upwards, and points at a different output-length distribution)."""
    from testkit.suites.api import fisher_lower

    n = len(records)
    cut = sum(1 for r in records if r.get("ok") and r.get("finish") == "length"
              and (not thinking or not _content(r.get("text"), ctx).strip()))
    loops = sum(1 for r in records if r.get("ok") and r.get("finish") == "length" and _looping(r.get("text")))
    ctx.rec.metric("truncated", f"{cut}/{n}")
    ctx.rec.metric("truncated_rate", round(cut / n, 4) if n else None)
    ctx.rec.metric("looping", f"{loops}/{n}")   # report only: cut replies whose tail repeats (3+ times)
    ctx.emit_baseline("truncated" + _suffix(ctx, chat), cut / n if n else 0.0, n=n,
                      extra={"decoding": _decoding(ctx)["name"] if chat else "greedy"})
    if ctx.mode in ("baseline", "prewarm"):
        return
    ref = ctx.baselines.find(ctx.rec.case_id, "truncated" + _suffix(ctx, chat))
    if ref is None:
        ctx.rec.metric("truncated_vs_reference", "no reference truncation baseline")
        return
    k_ref = round(ref["mean"] * ref["n"])
    ctx.rec.metric("ref_truncated", f"{k_ref}/{ref['n']}")
    # p that the reference's truncation rate is this much lower than ours by chance
    ctx.rec.metric("truncated_fisher_p_higher", round(fisher_lower(k_ref, ref["n"], cut, n), 6))
    # p that our rate is this much lower than the reference's by chance
    ctx.rec.metric("truncated_fisher_p_lower", round(fisher_lower(cut, n, k_ref, ref["n"]), 6))


def _score_and_gate(ctx, name: str, scores: list[float], ids: list, *, chat: bool = True,
                    scoring: str | None = None):
    """scoring: the case's scoring rule, recorded with a reference and required of the one compared with."""
    n = len(scores)
    acc = float(np.mean(scores)) if n else 0.0
    stderr = math.sqrt(max(acc * (1 - acc), 1e-12) / n) if n else None
    ctx.rec.metric("acc", round(acc, 4))
    ctx.rec.metric("stderr", round(stderr, 4) if stderr else None)
    ctx.rec.metric("n", n)
    ctx.artifact(f"{name}.scores.json", {str(i): s for i, s in zip(ids, scores)})
    dec = _decoding(ctx) if chat else {"name": "greedy", "temperature": 0.0}
    ctx.rec.metric("decoding", dec)
    extra = {"decoding": dec["name"]}
    if scoring:
        ctx.rec.metric("scoring", scoring)
        extra["scoring"] = scoring
    ctx.emit_baseline("acc" + _suffix(ctx, chat), acc, stderr=stderr, n=n,
                      artifact_obj={str(i): s for i, s in zip(ids, scores)}, extra=extra)
    if _tier(ctx):
        ctx.rec.metric("max_tokens_tier", _max_tokens(ctx))
    ctx.median(f"{name}.acc", round(acc, 4))
    if ctx.mode in ("baseline", "prewarm"):
        return
    ref = ctx.baselines.find(ctx.rec.case_id, "acc" + _suffix(ctx, chat))
    if ref is None and _suffix(ctx, chat):
        raise InfraError(f"no reference baseline {ctx.rec.case_id}/acc{_suffix(ctx, chat)} (tier / decoding)")
    if ref is None:
        # Fallback: the reference cannot run this case (e.g. its context is too
        # short); a published number with its source stands in, and the result says so.
        pub = ctx.model.get(f"public_report.{ctx.rec.case_id.split('.', 1)[1]}")
        if not pub:
            raise InfraError(f"no reference baseline {ctx.rec.case_id}/acc and no [public_report] entry")
        for k in ("mean", "n", "source"):
            if pub.get(k) in (None, ""):
                raise InfraError(f"[public_report.{ctx.rec.case_id.split('.', 1)[1]}] lacks {k}")
        ref = {"mean": float(pub["mean"]), "stderr": pub.get("stderr"), "n": int(pub["n"]),
               "provenance": {"engine": "public_report", "source": pub["source"]}}
        ctx.rec.metric("baseline", "public_report")
        ctx.rec.metric("public_report_source", pub["source"])
    elif scoring and ref["provenance"].get("scoring") != scoring:
        raise InfraError(f"reference {ctx.rec.case_id}/acc ({ref['provenance']['engine']}) was scored "
                         f"with {ref['provenance'].get('scoring') or 'an earlier rule'!r}, not {scoring!r}: "
                         "rescore it from its recorded outputs")
    ref_se = ref.get("stderr") or math.sqrt(max(ref["mean"] * (1 - ref["mean"]), 1e-12) / ref["n"])
    combined = math.sqrt(stderr ** 2 + ref_se ** 2)
    z = abs(acc - ref["mean"]) / combined if combined > 0 else float("inf")
    ctx.rec.baseline_ref = f"{ref['provenance']['engine']}:{ref['mean']:.4f}"
    ctx.rec.metric("ref_acc", ref["mean"])
    ctx.rec.metric("delta", round(acc - ref["mean"], 4))
    ctx.rec.metric("z", round(z, 3))
    try:
        ref_scores = ctx.baselines.artifact(ref)
        d = [scores[k] - ref_scores[str(i)] for k, i in enumerate(ids) if str(i) in ref_scores]
        if len(d) > 1:
            ctx.rec.metric("paired_delta_se", round(float(np.std(d, ddof=1) / math.sqrt(len(d))), 4))
    except InfraError:
        pass
    ctx.rec.gate("accuracy_tolerance_sigma", z, metric="z")


def _run_chat_eval(ctx, name, prompts: list[tuple], scorer, *, concurrency=None, greedy_tokens=None,
                   thinking: bool | None = None, template_kw: dict | None = None):
    """prompts: [(id, user_content, answer)]; user_content is a string or a list of content parts.
    greedy_tokens: the case's own fixed decoding (greedy, that budget) instead of the profile's;
    it is then recorded as greedy, as a completion case is. thinking: the case's own reasoning
    switch instead of the profile's accuracy.thinking."""
    if thinking is None:
        thinking = bool(ctx.model.get("accuracy.thinking", False))
    kw = _chat_kw(ctx, thinking)
    if greedy_tokens:
        kw = {**{k: v for k, v in kw.items() if k != "top_p"}, "max_tokens": greedy_tokens, "temperature": 0.0}
    if template_kw:
        kw["chat_template_kwargs"] = {**(kw.get("chat_template_kwargs") or {}), **template_kw}
    chat = not greedy_tokens
    items = [chat_item(ctx, [{"role": "user", "content": p}], **kw) for _, p, _ in prompts]
    res = run_items(ctx, items, name=name, concurrency=concurrency or int(ctx.model.get("accuracy.concurrency", 128)),
                    timeout=_timeout(ctx))
    ctx.rec.metric("request_timeout_s", round(_timeout(ctx)))
    bad = failed(res)
    check(len(bad) <= 0.01 * len(items), f"{len(bad)}/{len(items)} requests failed: {str(bad[0].get('err'))[:160] if bad else ''}")
    scores = [scorer(_content(r.get("text"), ctx), ans) if r.get("ok") else 0.0 for r, (_, _, ans) in zip(res["records"], prompts)]
    ctx.rec.metric("failed_requests", len(bad))
    _truncation(ctx, res["records"], thinking=thinking, chat=chat)
    _score_and_gate(ctx, name, scores, [i for i, _, _ in prompts], chat=chat)


@case("accuracy.gsm8k")
def gsm8k(ctx):
    """GSM8K, all 1319 items, 5-shot completion prompt (SGLang few_shot_gsm8k)."""
    lines = ctx.data.jsonl("gsm8k-test")
    n = ctx.n(len(lines), 32)
    prompts = se.gsm8k_prompts(lines, n, num_shots=5)
    items = []
    for p, _ in prompts:
        body = ctx.client.completion_body(p, max_tokens=512, temperature=0, stop=se.GSM8K_STOP)
        items.append({"path": "/v1/completions", "body": body, "keep_text": True})
    res = run_items(ctx, items, name="gsm8k", concurrency=int(ctx.model.get("accuracy.concurrency", 128)))
    bad = failed(res)
    check(len(bad) <= 0.01 * len(items), f"{len(bad)} requests failed")
    preds = gsm8k_preds(res["records"], thinks=False)
    scores = [1.0 if p == lab else 0.0 for p, (_, lab) in zip(preds, prompts)]
    ctx.rec.metric("invalid", round(float(np.mean([p == se.INVALID for p in preds])), 4))
    _truncation(ctx, res["records"], thinking=False, chat=False)
    _score_and_gate(ctx, "gsm8k", scores, list(range(n)), chat=False, scoring=se.GSM8K_SCORING)   # 5-shot completion, greedy (SGLang few_shot_gsm8k)


@case("accuracy.gsm8k_chat", requires=("accuracy.gsm8k_chat",))
def gsm8k_chat(ctx):
    """GSM8K beside accuracy.gsm8k (which is unchanged), for a model whose completion output does
    not follow the 5-shot format (profile accuracy.gsm8k_chat = true; decided 2026-11-24): the same
    5-shot prompt as one user message on the chat path, reasoning off with the template's switch,
    greedy, 512 tokens, the same stops and answer extraction."""
    lines = ctx.data.jsonl("gsm8k-test")
    n = ctx.n(len(lines), 32)
    prompts = se.gsm8k_prompts(lines, n, num_shots=5)
    kw = {"max_tokens": 512, "temperature": 0.0, "stop": se.GSM8K_STOP, **thinking_kwargs(ctx, False)}
    items = [chat_item(ctx, [{"role": "user", "content": p}], **kw) for p, _ in prompts]
    res = run_items(ctx, items, name="gsm8k_chat", concurrency=int(ctx.model.get("accuracy.concurrency", 128)))
    bad = failed(res)
    check(len(bad) <= 0.01 * len(items), f"{len(bad)} requests failed")
    preds = gsm8k_preds(res["records"], thinks=always_thinks(ctx))
    scores = [1.0 if p == lab else 0.0 for p, (_, lab) in zip(preds, prompts)]
    ctx.rec.metric("invalid", round(float(np.mean([p == se.INVALID for p in preds])), 4))
    _truncation(ctx, res["records"], thinking=False, chat=False)
    _score_and_gate(ctx, "gsm8k_chat", scores, list(range(n)), chat=False, scoring=se.GSM8K_SCORING)   # greedy: plain metric names


@case("accuracy.mmlu_pro")
def mmlu_pro(ctx):
    """MMLU-Pro fixed subset (100 per category, seeded), chat, 'Answer: $LETTER'."""
    rows = ctx.data.jsonl("mmlu-pro-1400")
    rows = rows[: ctx.n(len(rows), 28)]
    prompts = []
    for r in rows:
        p, ans = se.mmlu_pro_prompt(r)
        prompts.append((r["question_id"], p, ans))
    _run_chat_eval(ctx, "mmlu_pro", prompts,
                   lambda text, ans: se.score_multichoice(text, ans, se.ANSWER_PATTERN_MULTICHOICE10))


@case("accuracy.gpqa_diamond")
def gpqa_diamond(ctx):
    """GPQA-Diamond (198), SGLang/simple-evals permutation and scoring."""
    path = ctx.data.require("gpqa-diamond")
    repeats = int(ctx.model.get("accuracy.gpqa_repeats", 1))
    ex = se.gpqa_examples(str(path), n_repeats=repeats)
    ex = ex[: ctx.n(len(ex), 16)]
    prompts = []
    for k, row in enumerate(ex):
        p, ans = se.gpqa_prompt(row)
        prompts.append((k, p, ans))
    _run_chat_eval(ctx, "gpqa_diamond", prompts, se.score_multichoice)


@case("accuracy.longbench_v2")
def longbench_v2(ctx):
    """LongBench-v2 'short' subset that fits the context window (official template)."""
    rows = ctx.data.jsonl("longbench-v2-short")
    # Item selection must not depend on the engine under test, so it is a character
    # budget from the profile (set per tokenizer), not a server-side token count.
    max_chars = int(ctx.model.get("accuracy.longbench_max_chars", 0) or
                    3 * (int(ctx.model.get("model.max_model_len")) - _max_tokens(ctx)))
    prompts = [(r["_id"], p, r["answer"]) for r in rows
               if len(p := se.format_longbench_v2_question(r)) <= max_chars]
    skipped = len(rows) - len(prompts)
    prompts = prompts[: ctx.n(len(prompts), 4)]
    if not prompts:
        raise Skip("no LongBench-v2 item fits the profile character budget")
    ctx.rec.metric("skipped_too_long", skipped)
    ctx.rec.metric("max_chars", max_chars)
    _run_chat_eval(ctx, "longbench_v2", prompts, lambda text, ans: 1.0 if se.extract_longbench_v2_answer(text) == ans else 0.0,
                   concurrency=int(ctx.model.get("accuracy.long_concurrency", 16)))


# The MMMU subset shared with the vision release gate (the reference engine ran the same
# items): 512 of the 900 validation items, seeded, in data order.
MMMU_SEED, MMMU_COUNT, MMMU_MAX_TOKENS = 20261122, 512, 256
MMMU_CUT_MAX = 0.05   # a case budget (accuracy.mmmu_max_tokens): share of replies cut before an answer


def mmmu_subset(rows: list[dict]) -> list[dict]:
    import random

    if len(rows) != 900:
        raise InfraError(f"mmmu-validation has {len(rows)} rows, not 900")
    return [rows[i] for i in sorted(random.Random(MMMU_SEED).sample(range(len(rows)), MMMU_COUNT))]


@case("accuracy.mmmu", requires=("model.vision",))
def mmmu(ctx):
    """MMMU validation, the shared seeded 512-item subset; SGLang benchmark/mmmu prompt, image_1
    only (at the prompt's first <...> tag), greedy, 256 tokens, reasoning off with the template's
    switch whatever accuracy.thinking says (as SGLang benchmark/mmmu; decided 2026-11-24: a model
    that reasons first left about 70% of the replies cut at 256 tokens), SGLang / MMMU scoring.

    A model whose template has no such switch sets accuracy.mmmu_max_tokens (and may set
    accuracy.mmmu_chat_template_kwargs, e.g. a low effort): that budget on both sides, recorded under
    its own metric name (acc@N), so it never meets a 256-token reading. There, more than
    MMMU_CUT_MAX of the replies cut before an answer, on either side, makes the score invalid (ERROR)."""
    import random

    own = int(ctx.model.get("accuracy.mmmu_max_tokens", 0) or 0)

    rows = mmmu_subset(ctx.data.jsonl("mmmu-validation"))
    rows = rows[: ctx.n(len(rows), 16)]
    ctx.rec.metric("multiple_choice", sum(r["question_type"] == "multiple-choice" for r in rows))
    ctx.rec.metric("extra_images_dropped", sum(1 for r in rows if r["extra_images"]))
    prompts = [(r["id"], mm.message_content(mm.construct_prompt(r)[0], r["image_1"]), r) for r in rows]
    rng = random.Random(42)  # the parser's last-resort choice, drawn in item order
    if not own:
        _run_chat_eval(ctx, "mmmu", prompts, lambda text, row: mm.score(text, row, rng),
                       greedy_tokens=MMMU_MAX_TOKENS, thinking=False)
        return
    ctx.rec.metric("max_tokens", own)
    ctx.shared["accuracy_case_tier"] = f"@{own}"
    try:
        _run_chat_eval(ctx, "mmmu", prompts, lambda text, row: mm.score(text, row, rng), greedy_tokens=own,
                       thinking=True, template_kw=dict(ctx.model.get("accuracy.mmmu_chat_template_kwargs") or {}))
        ref = None if ctx.mode in ("baseline", "prewarm") else ctx.baselines.find(ctx.rec.case_id, f"truncated@{own}")
    finally:
        ctx.shared.pop("accuracy_case_tier", None)
    for who, rate in (("this run", ctx.rec.metrics["truncated_rate"]), ("the reference", ref["mean"] if ref else 0.0)):
        if rate > MMMU_CUT_MAX:
            raise InfraError(f"{who} was cut before an answer in {rate:.1%} of the replies (at most {MMMU_CUT_MAX:.0%}): "
                             "not a valid score for either side")
