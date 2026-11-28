"""LLM 연결과 소스 응답 보관. 네트워크 없이 가짜 SDK 응답과 가짜 전송으로 돈다."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from litharness.llm import anthropic_slots as AS
from litharness.llm import schemas
from litharness.llm.anthropic_slots import (COUNT_TIMEOUT, INPUT_TOKEN_GUARD, SCHEMA_TOKENS, SLOT_CONFIG,
                                            AnthropicSlots, CostMeter, cost_of, estimate_tokens)
from litharness.llm.render import render
from litharness.llm_gate import LLMCallError, LLMGate, UsageLog
from litharness.slots import (ExtractionRequest, ReviseRequest, QueryRequest, RelevanceRequest, S1Request, S3Request, S5Request,
                              S6Request, SlotOutputError, TermsRequest, call_slot)
from litharness.sources import OpenAlexClient
from litharness.sources.cache import LIMIT_STATUS, CachingTransport, CallLedger, cache_key, openalex_remaining_usd
from tests.helpers import nosleep

MEMO = {"branch": "bridge", "question": "질문", "target": "연안 산호초", "data_and_representation": "수온 관측값",
        "research_question": "물음", "boundary": "경계 문장", "answer_scope": "답한다의 뜻",
        "seeds_ko": ["산호초"], "seeds_en": ["coral reef"], "target_field": "해양 생태학"}


class FakeMessages:
    def __init__(self, outputs, stop="end_turn", tokens=(1000, 200), count=None, stops=None):
        self.outputs = list(outputs)
        self.stop = stop
        self.stops = list(stops or [])
        self.tokens = tokens
        self.count = count
        self.calls: list[dict] = []
        self.count_calls: list[dict] = []

    def create(self, **params):
        self.calls.append(params)
        out = self.outputs.pop(0) if self.outputs else "{}"
        text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        stop = self.stops.pop(0) if self.stops else self.stop
        return SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking=""),
                                        SimpleNamespace(type="text", text=text)],
                               usage=SimpleNamespace(input_tokens=self.tokens[0], output_tokens=self.tokens[1]),
                               stop_reason=stop, model="claude-haiku-5-5")

    def count_tokens(self, **params):
        self.count_calls.append(params)
        n = self.count(params) if callable(self.count) else self.count
        return SimpleNamespace(input_tokens=n)


def slots(outputs, cap=10.0, secrets=None, clock=None, **kw):
    msgs = FakeMessages(outputs, **kw)
    meter = CostMeter(cap)
    extra = {"clock": clock} if clock else {}
    return AnthropicSlots(SimpleNamespace(messages=msgs), meter, secrets=secrets, **extra), msgs, meter


def paper(i, abstract="첫 문장이다. 둘째 문장이다."):
    return {"paper_id": f"kci:ART{i}", "title": f"제목 {i}", "titles": {"original": f"제목 {i}"},
            "abstracts": {"original": abstract}, "keywords": ["열쇠말"]}


S6_REQ = S6Request({"no": "2.1", "item": "2", "text": "t"}, [])


class TestBuild(unittest.TestCase):
    def test_every_slot_has_prompt_schema_effort_timeout_and_json_user(self):
        s, _, _ = slots([])
        reqs = {
            "s1_split": S1Request({"target": "대상", "question": "q"}),
            "s2_queries": QueryRequest("bridge", MEMO, [{"entries": [{"term": "t", "aliases": ["a"]}]}], 5),
            "s2_relevance": RelevanceRequest("bridge", "q", [paper(1)], MEMO),
            "s2_extract": ExtractionRequest("premise", "", ["전제 하나"], paper(1), MEMO),
            "s2_terms": TermsRequest("method", "q", [paper(1)]),
            "s3_judge": S3Request(MEMO, {"evidence_id": "ev-1", "branch": "bridge", "quotes": ["q"], "paraphrase": "p",
                                         "bibliography": {"title": "T", "authors": ["홍길동"], "year": "2020"},
                                         "raw": "<record/>", "abstracts": {"original": "a"}}),
            "s5_write": S5Request({"target": "x"}, {"method": {"question": "q"}},
                                  [{"evidence_id": "ev-1", "branch": "method", "quotes": ["q"], "paraphrase": "p",
                                    "bibliography": {"title": "T", "authors": ["홍길동"]}}], {"2": []}),
            "s6_check": S6Request({"no": "1.1", "item": "1", "text": "t"}, [{"no": "2.1", "text": "s"}]),
            "s5_revise": ReviseRequest([{"no": "3.1", "item": "3", "text": "t", "cites": ["ev-1"], "verdict": "일부만",
                                         "reason": "r", "supports": [{"evidence_id": "ev-1", "quotes": ["q"]}]}]),
        }
        for name, req in reqs.items():
            p = s.build(name, req)
            self.assertEqual(p["model"], "claude-sonnet-5-5" if name == "s6_check" else "claude-haiku-5-5")
            self.assertTrue(p["system"].strip(), name)
            self.assertEqual(p["output_config"]["format"]["type"], "json_schema")
            self.assertEqual(p["output_config"]["effort"], SLOT_CONFIG[name][0])
            self.assertEqual((p["max_tokens"], p["timeout"]), SLOT_CONFIG[name][1:3])
            self.assertIsInstance(json.loads(p["messages"][0]["content"]), dict)
            text = p["messages"][0]["content"]
            self.assertNotIn("홍길동", text, name)        # 저자 이름은 보내지 않음
            self.assertNotIn("<record/>", text, name)     # 원자료는 보내지 않음
        self.assertEqual(s.build("s6_check", reqs["s6_check"])["output_config"]["format"]["schema"], schemas.S6_FOLLOW)
        self.assertEqual(s.build("s6_check", S6_REQ)["output_config"]["format"]["schema"], schemas.S6_SUPPORT)
        self.assertEqual({k: v[0] for k, v in SLOT_CONFIG.items()},
                         {"s1_split": "medium", "s5_write": "medium", "s5_revise": "medium",
                          **{k: "low" for k in SLOT_CONFIG if k not in ("s1_split", "s5_write", "s5_revise")}})

    def test_schemas_strict(self):
        def walk(node, path="$"):
            if isinstance(node, dict):
                if node.get("type") == "object":
                    self.assertIs(node.get("additionalProperties"), False, path)
                    self.assertEqual(set(node["required"]), set(node["properties"]), path)
                for bad in ("minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum"):
                    self.assertNotIn(bad, node, path)
                for k, v in node.items():
                    walk(v, f"{path}.{k}")
            elif isinstance(node, list):
                for v in node:
                    walk(v, path)
        for name in ("S1_SPLIT", "S2_QUERIES", "S2_RELEVANCE", "S2_EXTRACT", "S2_TERMS", "S3_JUDGE", "S5_WRITE",
                     "S5_REVISE", "S6_SUPPORT", "S6_FOLLOW"):
            walk(getattr(schemas, name), name)

    def test_terms_send_full_abstracts(self):
        text = render("s2_terms", TermsRequest("method", "q", [paper(1, "가" * 5000)]))
        self.assertIn("가" * 5000, text)


class TestCalls(unittest.TestCase):
    def test_extract_has_evidence_false_is_none(self):
        s, _, meter = slots([{"has_evidence": False, "quotes": [], "paraphrase": "", "premise_numbers": []},
                             {"has_evidence": True, "quotes": ["첫 문장이다."], "paraphrase": "요지",
                              "premise_numbers": []}])
        log = UsageLog()
        req = ExtractionRequest("method", "q", [], paper(1), MEMO)
        self.assertIsNone(call_slot(s, "s2_extract", req, log=log, stage="method").value)
        self.assertEqual(call_slot(s, "s2_extract", req, log=log, stage="method").value.quotes, ["첫 문장이다."])
        self.assertEqual([e["input_tokens"] for e in log.entries], [1000, 1000])
        self.assertAlmostEqual(meter.entries[0]["cost_usd"], cost_of(1000, 200))

    def test_unreadable_output_keeps_raw_in_call_log(self):
        s, _, meter = slots(["이건 JSON이 아님"])
        log = UsageLog()
        with self.assertRaises(SlotOutputError):
            call_slot(s, "s3_judge", S3Request(MEMO, {"evidence_id": "e"}), log=log, stage="S3")
        self.assertFalse(log.entries[0]["ok"])
        self.assertEqual(log.entries[0]["raw_output"], "이건 JSON이 아님")
        self.assertEqual(len(meter.entries), 1)      # 비용은 남음

    def test_value_rule_violation_is_slot_failure(self):
        s, _, _ = slots([{"paraphrase_supported": "모름", "answers_question": "예", "reasons": ""}])
        with self.assertRaises(SlotOutputError):
            call_slot(s, "s3_judge", S3Request(MEMO, {"evidence_id": "e"}))

    def test_truncation_retried_once_with_double_max_tokens(self):
        s, msgs, meter = slots([{"verdict": "받쳐짐", "reason": ""}] * 2, stops=["max_tokens", "end_turn"])
        c = call_slot(s, "s6_check", S6_REQ)
        self.assertEqual(c.value.verdict, "받쳐짐")
        self.assertEqual([p["max_tokens"] for p in msgs.calls], [1500, 3000])
        self.assertEqual(c.usage["input_tokens"], 2000)
        self.assertEqual([e["retry_of_truncated"] for e in meter.entries], [False, True])

    def test_truncated_twice_fails_with_message_and_raw(self):
        s, msgs, meter = slots(['{"verdict": "받쳐', '{"verdict": "받쳐짐", "re'], stop="max_tokens")
        log = UsageLog()
        with self.assertRaises(SlotOutputError) as cm:
            call_slot(s, "s6_check", S6_REQ, log=log, stage="S6")
        self.assertIn("잘림(두 번)", str(cm.exception))
        self.assertEqual(len(msgs.calls), 2)
        self.assertEqual(len(meter.entries), 2)
        self.assertEqual(log.entries[0]["raw_output"], '{"verdict": "받쳐짐", "re')

    def test_refusal_not_retried_and_reason_kept(self):
        s, msgs, _ = slots([{"verdict": "받쳐짐", "reason": ""}], stop="refusal")
        log = UsageLog()
        with self.assertRaises(SlotOutputError):
            call_slot(s, "s6_check", S6_REQ, log=log, stage="S6")
        self.assertEqual(len(msgs.calls), 1)
        self.assertIn("stop_reason=refusal", log.entries[0]["error"])

    def test_input_over_guard_never_sent(self):
        s, msgs, meter = slots([], count=150_000)
        with self.assertRaises(SlotOutputError):
            call_slot(s, "s3_judge", S3Request(MEMO, {"evidence_id": "e", "abstracts": {"o": "가" * 60_000}}))
        self.assertEqual(len(msgs.count_calls), 1)
        self.assertEqual(msgs.calls, [])
        self.assertEqual(meter.entries, [])

    def test_count_tokens_only_when_large_and_with_timeout(self):
        s, msgs, _ = slots([{"scores": []}])
        call_slot(s, "s2_relevance", RelevanceRequest("method", "q", [paper(1)], MEMO))
        self.assertEqual(msgs.count_calls, [])
        s, msgs, _ = slots([{"paraphrase_supported": "예", "answers_question": "예", "reasons": ""}], count=70_000)
        call_slot(s, "s3_judge", S3Request(MEMO, {"evidence_id": "e", "abstracts": {"o": "가" * 45_000}}))
        self.assertEqual(len(msgs.count_calls), 1)
        self.assertLessEqual(msgs.count_calls[0]["timeout"], COUNT_TIMEOUT)

    def test_estimate_is_upper_bound_on_observed(self):
        # 실제 호출 한 번(s6_check, 한글 458자·ASCII 529자, 스키마 포함 실제 입력 1,183 토큰)
        self.assertGreater(estimate_tokens("가" * 458 + "a" * 529) + SCHEMA_TOKENS, 1183)
        # 한국어 초록 2,721자가 2,768 토큰이었다
        self.assertGreater(estimate_tokens("가" * 2721), 2768)
        self.assertGreater(INPUT_TOKEN_GUARD, 0)

    def test_budget_cap_stops_calls(self):
        out = {"paraphrase_supported": "예", "answers_question": "예", "reasons": ""}
        req = S3Request(MEMO, {"evidence_id": "e"})
        s, msgs, _ = slots([out] * 3, cap=cost_of(1000, 200) * 1.5)
        call_slot(s, "s3_judge", req)
        call_slot(s, "s3_judge", req)
        with self.assertRaises(SlotOutputError):
            call_slot(s, "s3_judge", req)
        self.assertEqual(len(msgs.calls), 2)

    def test_cap_is_per_run_and_ledger_accumulates(self):
        with tempfile.TemporaryDirectory() as d:
            led = Path(d) / "spend.jsonl"
            CostMeter(1.0, led).add({"slot": "x", "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.9, "ok": True})
            m2 = CostMeter(1.0, led)
            m2.check()                                    # 앞 실행의 비용은 이 실행의 상한에 세지 않음
            m2.add({"slot": "x", "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.5, "ok": True})
            self.assertAlmostEqual(m2.summary()["ledger_before_this_run_usd"], 0.9)
            self.assertEqual(len(led.read_text().splitlines()), 2)

    def test_ledger_lines_equal_requests_under_threads(self):
        with tempfile.TemporaryDirectory() as d:
            led = Path(d) / "spend.jsonl"
            m = CostMeter(100.0, led)
            ts = [threading.Thread(target=lambda: [m.add({"slot": "x", "cost_usd": 0.0001, "ok": True})
                                                   for _ in range(50)]) for _ in range(8)]
            [t.start() for t in ts]
            [t.join() for t in ts]
            lines = led.read_text().splitlines()
            self.assertEqual(len(lines), 400)
            self.assertTrue(all(json.loads(x)["slot"] == "x" for x in lines))

    def test_over_100k_priced_five_times(self):
        self.assertAlmostEqual(cost_of(100_000, 0), 0.01)
        self.assertAlmostEqual(cost_of(100_001, 0), 100_001 * 0.5 / 1e6)

    def test_request_log_has_ids_branch_stop_and_content_types(self):
        s, _, meter = slots([{"scores": []}])
        call_slot(s, "s2_relevance", RelevanceRequest("bridge", "q", [paper(1), paper(2)], MEMO))
        e = meter.entries[0]
        self.assertEqual((e["ids"], e["branch"], e["stop_reason"]), (["kci:ART1", "kci:ART2"], "bridge", "end_turn"))
        self.assertEqual(e["content_types"], ["thinking", "text"])

    def test_sdk_error_logged_redacted_and_gate_message_kept(self):
        key = "sk-ant-FAKE-KEY-123"

        class Boom(FakeMessages):
            def create(self, **params):
                raise RuntimeError(f"connection reset key={key}")
        meter = CostMeter(10.0)
        s = AnthropicSlots(SimpleNamespace(messages=Boom([])), meter, secrets=[key])
        log = UsageLog()
        with self.assertRaises(SlotOutputError) as cm:
            call_slot(s, "s6_check", S6_REQ, gate=LLMGate(secrets=[key]), log=log, stage="S6")
        self.assertIn("RuntimeError: connection reset", str(cm.exception))
        self.assertNotIn(key, str(cm.exception))
        self.assertNotIn(key, json.dumps(meter.entries))
        self.assertNotIn(key, json.dumps(log.entries))

    def test_gate_waits_longer_than_sdk_worst_case(self):
        s, _, _ = slots([])
        for slot, (_, _, sdk, budget) in SLOT_CONFIG.items():
            self.assertGreaterEqual(budget, COUNT_TIMEOUT + 2 * sdk, slot)       # 셈 + 요청 + 잘림 다시 부르기
            self.assertGreater(s.gate_timeout(slot), budget, slot)

    def test_out_of_time_not_sent(self):
        t = {"now": 0.0}

        class Slow(FakeMessages):
            def create(self, **params):
                t["now"] += 205.0          # 첫 요청이 시간 예산을 거의 다 씀
                return super().create(**params)
        msgs = Slow([{"verdict": "받쳐짐", "reason": ""}] * 2, stops=["max_tokens"])
        s = AnthropicSlots(SimpleNamespace(messages=msgs), CostMeter(10.0), clock=lambda: t["now"])
        with self.assertRaises(SlotOutputError) as cm:
            call_slot(s, "s6_check", S6_REQ)
        self.assertIn("시간 예산", str(cm.exception))
        self.assertEqual(len(msgs.calls), 1)

    def test_sdk_timeout_shrinks_to_remaining_budget(self):
        t = {"now": 0.0}
        s, msgs, _ = slots([{"verdict": "받쳐짐", "reason": ""}], clock=lambda: t["now"])
        call_slot(s, "s6_check", S6_REQ)
        self.assertEqual(msgs.calls[0]["timeout"], SLOT_CONFIG["s6_check"][2])


class TestSplit(unittest.TestCase):
    def test_relevance_split_under_limit_and_merged(self):
        big = [paper(i, "가" * 3000) for i in range(30)]
        s, msgs, meter = slots([])
        msgs.create = (lambda orig: (lambda **p: (msgs.outputs.append(
            {"scores": [{"paper_id": q["paper_id"], "score": 2, "proximity": ""}
                        for q in json.loads(p["messages"][0]["content"])["논문 묶음"]]}), orig(**p))[1]))(msgs.create)
        with mock.patch.object(AS, "SPLIT_ABOVE", 40_000):
            c = call_slot(s, "s2_relevance", RelevanceRequest("method", "q", big, MEMO))
            for p in msgs.calls:
                self.assertLessEqual(s.estimate(p), 40_000)
        self.assertGreater(len(msgs.calls), 1)
        self.assertEqual(len(c.value.scores), 30)
        self.assertEqual(c.usage["requests"], len(msgs.calls))

    def test_terms_split_merges_entries(self):
        outs = [{"entries": [{"term": "산호", "aliases": ["coral"], "paper_ids": ["kci:ART0"]}]},
                {"entries": [{"term": "산호", "aliases": ["corals"], "paper_ids": ["kci:ART29"]},
                             {"term": "수온", "aliases": [], "paper_ids": []}]}]
        req = TermsRequest("method", "q", [paper(i, "가" * 3000) for i in range(30)])
        s, msgs, _ = slots([])
        with mock.patch.object(AS, "SPLIT_ABOVE", 40_000):
            n = len(s._split_papers("s2_terms", req))
            msgs.outputs = [outs[0]] + [{"entries": []}] * (n - 2) + [outs[1]]
            c = call_slot(s, "s2_terms", req)
        self.assertGreater(n, 1)
        self.assertEqual(len(msgs.calls), n)
        coral = next(e for e in c.value.entries if e["term"] == "산호")
        self.assertEqual((coral["aliases"], coral["paper_ids"]), (["coral", "corals"], ["kci:ART0", "kci:ART29"]))

    def test_s5_split_when_too_large(self):
        ev_items = ("2", "3", "4", "5", "6")

        def out_for(item_keys):
            return {"items": {k: ([{"key": "k1", "text": f"{k}항 문장", "cites": [f"ev-{k}"]}] if k in item_keys else [])
                              for k in ev_items} | {"1": [], "7": []}}
        outputs = [out_for({"2", "3"}), out_for({"3"}), out_for({"4"}), out_for({"5"}), out_for({"6"}),
                   {"items": {"1": [{"text": "답", "cites": ["i2k1"]}], "2": [{"key": "x", "text": "버릴 것", "cites": []}],
                              "3": [], "4": [], "5": [], "6": [], "7": [{"text": "정할 것"}]}}]
        s, msgs, meter = slots(outputs, count=lambda p: len(p["messages"][0]["content"]) // 2)
        big = "가" * 15000
        ev = [{"evidence_id": f"ev-{b}-{i}", "branch": b, "quotes": [big], "paraphrase": "p",
               "bibliography": {"title": "T"}}
              for b in ("target_theory", "method", "bridge", "premise", "criteria") for i in range(4)]
        v = call_slot(s, "s5_write", S5Request({"target": "x"}, {}, ev, {k: [] for k in ev_items})).value
        self.assertEqual(len(msgs.calls), 6)
        self.assertEqual([x["text"] for x in v.items["2"]], ["2항 문장"])     # 2항 호출의 2항만, 끝 호출의 2항은 버림
        self.assertEqual([x["key"] for x in v.items["3"]], ["i3k1"])
        self.assertEqual(v.items["1"][0]["cites"], ["i2k1"])
        self.assertEqual([x["text"] for x in v.items["7"]], ["정할 것"])
        self.assertEqual(len(meter.entries), 6)
        first = json.loads(msgs.calls[0]["messages"][0]["content"])
        self.assertEqual(first["이번에 쓸 항"], "2")
        self.assertTrue(all(e["branch"] == "target_theory" for e in first["통과한 근거"]))
        last = json.loads(msgs.calls[-1]["messages"][0]["content"])
        self.assertEqual((last["통과한 근거"], last["이번에 쓸 항"]), ([], ["1", "7"]))
        self.assertTrue(last["이미 쓴 근거 항 문장"])


class TestSourceCache(unittest.TestCase):
    KEY = "OAKEY-xyz-123"

    def make(self, d, inner, limit=50, source="OpenAlex", secrets=None):
        led = CallLedger(Path(d) / "l.json", {source: limit})
        waits = []
        t = CachingTransport(source, Path(d) / "c", led, secrets if secrets is not None else [self.KEY], inner=inner,
                             sleep=waits.append)
        return t, led, waits

    def test_cache_hit_key_masked_and_per_run_limit(self):
        key = "SECRETKEY123"
        calls = []

        def inner(url):
            calls.append(url)
            if "bad" in url:
                return 500, b"err"
            return 200, f"<MetaData><inputData><key>{key}</key></inputData><outputData/></MetaData>".encode()

        with tempfile.TemporaryDirectory() as d:
            t, led, _ = self.make(d, inner, limit=2, source="KCI", secrets=[key])
            u = f"https://x/?apiCode=articleSearch&title=a&key={key}"
            self.assertEqual((t(u)[0], t(u)[0], len(calls)), (200, 200, 1))
            for f in Path(d).rglob("*"):
                if f.is_file():
                    self.assertNotIn(key.encode(), f.read_bytes())
            self.assertEqual(t(f"https://x/?bad=1&key={key}")[0], 500)        # 실패는 보관 안 함
            self.assertEqual(t(f"https://x/?bad=1&key={key}")[0], LIMIT_STATUS)   # 이 실행의 상한(2번) 넘음
            self.assertEqual(t(u)[0], 200)                                     # 보관본은 상한과 무관
            led2 = CallLedger(Path(d) / "l.json", {"KCI": 2})
            self.assertEqual((led2.total["KCI"], led2.this_run), (2, {}))     # 누적은 기록, 상한은 실행마다

    def test_cache_key_ignores_key_and_param_order(self):
        self.assertEqual(cache_key("https://a/b?x=1&key=A&y=2"), cache_key("https://a/b?y=2&x=1&key=B"))
        self.assertEqual(cache_key("https://a/b?x=1&api_key=A"), cache_key("https://a/b?x=1"))

    def test_daily_budget_stops_sending(self):
        sent = []

        def inner(url):
            sent.append(url)
            return 429, b'{"error":"Rate limit exceeded","message":"Insufficient budget. ..."}'
        with tempfile.TemporaryDirectory() as d:
            t, led, waits = self.make(d, inner)
            for i in range(5):
                self.assertEqual(t(f"https://x/?search=t{i}")[0], 429)
            self.assertEqual((len(sent), led.this_run["OpenAlex"], t.skipped_exhausted, waits), (1, 1, 4, []))

    def test_daily_budget_through_client_is_lookup_failure_without_retry(self):
        seen = []

        def inner(url):
            seen.append(url)
            return 429, b'{"error": "Rate limit exceeded", "reason": "daily_budget"}'
        with tempfile.TemporaryDirectory() as d:
            t, _, _ = self.make(d, inner)
            c = OpenAlexClient(api_key=self.KEY, transport=t, raw_dir=Path(d) / "raw", sleep=nosleep, pause=0)
            r1, r2 = c.search_page("search", "x", 1), c.search_page("search", "y", 1)
            self.assertTrue(r1.failed and r2.failed)
            self.assertIn("예산 소진", r1.error)
            self.assertEqual(len(seen), 1)
            self.assertEqual([e["attempt"] for e in c.caller.log], [1, 1])    # 소스 연결도 다시 보내지 않음
            for p in Path(d).rglob("*"):
                if p.is_file():
                    self.assertNotIn(self.KEY.encode(), p.read_bytes())

    def test_per_second_429_waits_retry_after_or_backoff(self):
        seq = [(429, b'{"error":"Rate limit exceeded"}', {"Retry-After": "3"}),
               (429, b'{"error":"Rate limit exceeded"}', {}), (200, b'{"results": []}', {})]
        with tempfile.TemporaryDirectory() as d:
            t, led, waits = self.make(d, lambda url: seq.pop(0))
            self.assertEqual(t(f"https://x/works?search=a&api_key={self.KEY}")[0], 200)
            self.assertEqual((waits, t.rate_limited_retries, led.this_run["OpenAlex"]), ([3.0, 2.0], 2, 3))

    def test_unreadable_200_not_cached_and_bad_cache_dropped(self):
        bodies = [(200, b'{"results": [ {"id": "W1", "title": "tru'), (200, b'{"results": []}')]
        with tempfile.TemporaryDirectory() as d:
            t, _, _ = self.make(d, lambda url: bodies.pop(0))
            u = f"https://x/works?search=a&api_key={self.KEY}"
            self.assertEqual(t(u)[1][:5], b'{"res')
            self.assertEqual(list((Path(d) / "c").rglob("*.bin")), [])
            self.assertEqual(t(u)[1], b'{"results": []}')
            cached = list((Path(d) / "c").rglob("*.bin"))
            self.assertEqual(len(cached), 1)
            cached[0].write_bytes(b'{"bro')
            bodies.append((200, b'{"results": [1]}'))
            self.assertEqual(t(u)[1], b'{"results": [1]}')
            self.assertEqual(t.dropped_unreadable, 1)

    def test_remaining_budget(self):
        seen = []

        def inner(url):
            seen.append(url)
            return 200, b'{"rate_limit": {"daily_remaining_usd": 0.873}}'
        self.assertEqual(openalex_remaining_usd(self.KEY, inner), 0.873)
        self.assertIn("rate-limit", seen[0])
        self.assertIsNone(openalex_remaining_usd(self.KEY, lambda url: (403, b"no")))

        def boom(url):
            raise OSError(f"failed {url}")
        self.assertIsNone(openalex_remaining_usd(self.KEY, boom))


class TestGate(unittest.TestCase):
    def test_transient_errors_retried_and_message_kept(self):
        class InternalServerError(Exception):
            status_code = 500
        state = {"n": 0}

        def fn():
            state["n"] += 1
            if state["n"] == 1:
                raise InternalServerError("busy")
            return {"ok": 1}
        out, usage = LLMGate(sleep=lambda s: None).call(fn)
        self.assertEqual((out, usage["retries"]), ({"ok": 1}, 1))

        def bad():
            raise RuntimeError("stop_reason=refusal")
        with self.assertRaises(LLMCallError) as cm:
            LLMGate(sleep=lambda s: None).call(bad)
        self.assertEqual(str(cm.exception), "RuntimeError: stop_reason=refusal")

    def test_per_call_timeout_overrides_default(self):
        import time

        def slow():
            time.sleep(0.3)
            return {}
        with self.assertRaises(LLMCallError):
            LLMGate(timeout_sec=10).call(slow, timeout=0.05)
        self.assertEqual(LLMGate(timeout_sec=0.05).call(slow, timeout=5)[0], {})


if __name__ == "__main__":
    unittest.main()
