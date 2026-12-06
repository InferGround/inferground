"""cache_equiv.generated's reply ids (_reply_ids): the response's own ids, else the whole reply through
/tokenize, else each logprobs token through /tokenize (a model that generated "." and "\\n" as two
tokens where the text tokenizes to one ".\\n"); a byte-level token cut inside a character, or any other
mismatch, is None with the reason (no result, never a guess)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.suites.correctness import _reply_ids  # noqa: E402

VOCAB = {"words": 1, ".": 2, "\n": 3, ".\n": 4, "We": 5, "�": 6}
INV = {v: k for k, v in VOCAB.items()}


class _Client:
    """Greedy longest-match tokenizer over VOCAB: ".\\n" in a text becomes one id."""

    def tokenize(self, text):
        out, i = [], 0
        while i < len(text):
            for n in (2, 1, 5):
                if text[i:i + n] in VOCAB:
                    out.append(VOCAB[text[i:i + n]])
                    i += n
                    break
            else:
                raise ValueError(text[i:])
        return out

    def detokenize(self, ids):
        return "".join(INV[i] for i in ids)


class _Ctx:
    client = _Client()


def _choice(tokens, **extra):
    return {"text": "".join(tokens), "logprobs": {"tokens": tokens}, **extra}


def test_response_ids_first():
    ids, src = _reply_ids(_Ctx(), _choice(["words"], token_ids=[1]), "words", 1)
    assert (ids, src) == ([1], "response")


def test_whole_text_when_it_matches():
    ids, src = _reply_ids(_Ctx(), _choice(["words", "We"]), "wordsWe", 2)
    assert (ids, src) == ([1, 5], "tokenize")


def test_logprobs_tokens_when_the_text_merges():
    toks = ["words", ".", "\n", "We"]
    ids, src = _reply_ids(_Ctx(), _choice(toks), "".join(toks), 4)
    assert (ids, src) == ([1, 2, 3, 5], "logprobs")


def test_partial_character_is_no_result():
    toks = ["words", ".", "\n", "�"]
    ids, why = _reply_ids(_Ctx(), _choice(toks), "words.\n�", 4)
    assert ids is None and "U+FFFD" in why and why.startswith("tokenize: 3 ids for 4"), why


def test_missing_logprobs_is_no_result():
    ids, why = _reply_ids(_Ctx(), {"text": "words.\nWe"}, "words.\nWe", 4)
    assert ids is None and "logprobs: 0 tokens" in why, why
