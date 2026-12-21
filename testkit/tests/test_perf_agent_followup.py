"""perf.agent session stickiness: follow-up turns within a few seconds must find the previous prompt cached."""

from testkit.suites import perf_agent as pa


def _rec(conv, turn, start_s, end_s, prompt, cached):
    return {"metadata": {"conversation_id": conv, "turn_index": turn, "request_start_ns": int(start_s * 1e9),
                         "request_end_ns": int(end_s * 1e9)},
            "metrics": {"usage_prompt_tokens": {"value": prompt}, "usage_prompt_cache_read_tokens": {"value": cached}}}


def test_followup_hits_counts_only_close_consecutive_turns():
    rs = [_rec("a", 0, 0, 1, 1000, 0), _rec("a", 1, 2, 3, 1200, 990),     # close, hit
          _rec("a", 2, 4, 5, 1400, 100),                                   # close, miss
          _rec("a", 3, 30, 31, 1500, 0),                                   # 25 s later: not counted
          _rec("b", 0, 0, 1, 800, 0), _rec("b", 2, 2, 3, 900, 0)]          # not consecutive: not counted
    assert pa.followup_hits(rs) == {"gap_s": 5.0, "n": 2, "hit": 1, "share": 0.5}


def test_followup_unhealthy_judges_only_with_enough_turns():
    assert pa.followup_unhealthy({"gap_s": 5.0, "n": 49, "hit": 0, "share": 0.0}, 0.9) is None
    assert pa.followup_unhealthy({"gap_s": 5.0, "n": 100, "hit": 95, "share": 0.95}, 0.9) is None
    why = pa.followup_unhealthy({"gap_s": 5.0, "n": 100, "hit": 71, "share": 0.71}, 0.9)
    assert why and "71 of 100" in why and "no conclusion" in why
    assert pa.followup_unhealthy(None, 0.9) is None and pa.followup_unhealthy({"share": None, "n": 0}, 0.9) is None


class _Resp:
    def __init__(self, prompt, cached, code=200):
        self.status_code, self._j = code, {"usage": {"prompt_tokens": prompt, "prompt_tokens_details": {"cached_tokens": cached}}}

    def json(self):
        return self._j


class _Ctx:
    served_name = "m"

    def __init__(self, cached):
        self.cached, self.sent = list(cached), []
        ctx = self

        class C:
            def post(self, path, body, headers=None, timeout=None):
                ctx.sent.append((path, body["messages"][0]["content"], headers["X-SMG-Routing-Key"]))
                return _Resp(1000, ctx.cached.pop(0))
        self.client = C()


def test_start_check_sends_one_prompt_with_one_key_and_needs_every_repeat_to_hit():
    ok = _Ctx([0] + [990] * 8)
    r = pa.start_check(ok, 9, words=20)
    assert r["ok"] and len(ok.sent) == 9 and len({s[1] for s in ok.sent}) == 1 and len({s[2] for s in ok.sent}) == 1
    assert ok.sent[0][0] == "/v1/chat/completions"
    assert not pa.start_check(_Ctx([0, 990, 0, 990, 990]), 5, words=20)["ok"]
