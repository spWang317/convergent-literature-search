"""경계 사례의 재현 시험: S3·S5 시간 초과, LLM 출력 형식 오류, 사용량 기록, 동시 기록, LLM 호출 바깥 규칙."""
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from litharness import answer_rules as ar
from litharness.llm_gate import LLMCallError, LLMGate, LLMReply, UsageLog, parse_json_text
from litharness.pool import (ANSWER, BRIDGE, CHECK, DONE, EVIDENCE, INPUT_CARD, METHOD, PREMISE, S3, S5, S6, SKELETON,
                             ST_FAILED, ST_OK, ST_TIMEOUT, TARGET, TERMS, DocumentPool)
from litharness.runlog import RunRecorder
from litharness.runner import Runner
from litharness.s1_rules import seed_input_card, seed_memos
from litharness.slots import (QueryRequest, S5Request, SlotOutputError, TermsRequest, call_slot, parse_s1_split,
                              parse_s2_terms, parse_s5_write)
from litharness.sources.transport import Caller, Verdict
from litharness.stages import DEFAULT_HANDLERS, run_branch
from tests.helpers import CARD, FAKE_KEY, FIXTURES, FakeLLM, UsageFakeLLM, memos
from tests.test_end_to_end import make_ctx, result_of


def run(ctx, handlers=None):
    return Runner(ctx, handlers, poll_sec=0.005).run(wall_limit_sec=30)


class TestS3Unchecked(unittest.TestCase):
    def test_no_false_zero_when_s3_times_out(self):
        ctx = make_ctx()
        ctx.pool.time_limits[S3] = 0.05
        orig = ctx.llm.s3_judge

        def slow(req):
            if req.evidence["branch"] in (BRIDGE, TARGET):
                time.sleep(0.2)
            return orig(req)
        ctx.llm.s3_judge = slow
        run(ctx)
        s3 = ctx.pool.done_of(S3).content
        self.assertEqual(s3["status"], ST_TIMEOUT)
        self.assertGreater(s3["counts"]["unchecked_by_branch"][BRIDGE], 0)
        r = result_of(ctx)
        texts4 = [s["text"] for s in r["items"]["4"]]
        self.assertFalse(any("통과한 근거 0편" in t for t in texts4), texts4)
        n = s3["counts"]["evidence_by_branch"][BRIDGE]
        m = s3["counts"]["unchecked_by_branch"][BRIDGE]
        self.assertIn(f"다리 갈래: 근거 {n}편 가운데 {m}편을 판정하지 못함(S3 시간 초과)", texts4)
        texts8 = [s["text"] for s in r["items"]["8"]]
        self.assertTrue(any(t.startswith("S3가 판정하지 못한 근거(시간 초과)") for t in texts8))
        texts2 = [s["text"] for s in r["items"]["2"]]           # 대상 이론은 2항에(비어 있는 곳 항이 아님)
        self.assertTrue(any(t.startswith("대상 이론 갈래: 근거") and "판정하지 못함" in t for t in texts2))
        self.assertFalse(any("통과한 근거 0편" in t for t in texts2))


class TestSlotErrorsStaySmall(unittest.TestCase):
    def test_parse_exception_is_slot_failure_not_branch_failure(self):
        class IntPremise(FakeLLM):
            def s2_extract(self, req):
                out = super().s2_extract(req)
                if req.branch == PREMISE:
                    out["premise_numbers"] = 1           # 목록 대신 정수
                return out

            def s2_terms(self, req):
                return {"entries": [{"term": "x", "paper_ids": [{"id": 1}]}, {"term": "y", "aliases": []}]}
        ctx = make_ctx(IntPremise())
        run(ctx)
        prem = ctx.pool.done_of(PREMISE).content
        self.assertNotEqual(prem["status"], ST_FAILED)
        self.assertGreater(prem["counts"]["extraction_failed"], 0)
        self.assertEqual(ctx.pool.done_of(METHOD).content["status"], ST_OK)
        t = ctx.pool.find(f"{TERMS}·{METHOD}")[0].content
        self.assertEqual([e["term"] for e in t["entries"]], ["y"])   # 틀린 항목만 버림

    def test_call_slot_wraps_any_parse_exception(self):
        class Weird:
            def s2_queries(self, req):
                return {"terms": None}
        with self.assertRaises(SlotOutputError):
            call_slot(Weird(), "s2_queries", QueryRequest(METHOD, {}, []))

    def test_string_where_list_expected(self):
        out = {m["branch"]: dict(m) for m in memos()}
        out[METHOD]["seeds_ko"] = "산문시"
        with self.assertRaises(SlotOutputError):
            parse_s1_split(out)
        with self.assertRaises(SlotOutputError):
            parse_s5_write({"items": {"2": [{"key": "a", "text": "x", "cites": "ev-method-001"}]}},
                           S5Request({}, {}, [], {}))
        t = parse_s2_terms({"entries": [{"term": "a", "aliases": "abc"}, {"term": "b", "aliases": ["c"]}]},
                           TermsRequest(METHOD, "q", []))
        self.assertEqual(([e["term"] for e in t.entries], t.bad_items), (["b"], 1))


class TestS5(unittest.TestCase):
    def test_key_in_sentence_number_form_is_dropped(self):
        out = parse_s5_write({"items": {"1": [{"text": "답", "cites": ["2.1"]}],
                                        "2": [{"key": "2.1", "text": "LLM 문장", "cites": ["E1"]}]}},
                             S5Request({}, {}, [], {}))
        self.assertEqual(out.items["2"][0]["key"], "")
        self.assertTrue(out.warnings)
        rules = {"2": [{"text": "규칙 문장", "cites": ["done-S3-001"], "rule": True, "flag": ""}]}
        items = ar.number_items(rules, out.items)
        self.assertEqual(items["1"][0]["cites"], ["2.1"])        # 규칙 문장을 그대로 가리킴
        self.assertTrue(items["2"][0]["rule"])
        # key가 번호 꼴이 아니어도 규칙 문장 번호와 겹치면 번호가 먼저다
        items = ar.number_items(rules, {"1": [{"text": "답", "cites": ["2.1"]}],
                                        "2": [{"key": "2.1x", "text": "L", "cites": ["E1"]}]})
        self.assertEqual(items["1"][0]["cites"], ["2.1"])

    def test_format_error_retried_once(self):
        class DupKeyFirst(FakeLLM):
            def s5_write(self, req):
                out = super().s5_write(req)
                if self.calls["s5_write"] == 1:
                    out["items"]["2"] += [{"key": "dup", "text": "a", "cites": []}, {"key": "dup", "text": "b"}]
                return out
        llm = DupKeyFirst()
        ctx = make_ctx(llm)
        run(ctx)
        self.assertEqual(llm.calls["s5_write"], 2)
        d = ctx.pool.done_of(S5).content
        self.assertEqual(d["status"], ST_OK)
        self.assertTrue(result_of(ctx)["items"]["1"])

    def test_retry_failure_marks_s5_not_ok(self):
        class BadThenRaise(FakeLLM):
            def s5_write(self, req):
                if req.previous is not None:
                    raise RuntimeError("down")
                return super().s5_write(req)
        ctx = make_ctx(BadThenRaise(bad_first=True))
        run(ctx)
        d = ctx.pool.done_of(S5).content
        self.assertEqual(d["status"], ST_FAILED)
        self.assertEqual(d["slot_failures"][0]["slot"], "s5_write")
        final = [a for a in ctx.pool.find(ANSWER) if a.content["final"]][-1].content
        self.assertTrue(any(s["flag"] == "근거 없음" for s in final["items"]["3"]))

    def test_s5_timeout_result_keeps_rule_sentences_from_skeleton(self):
        class Slow(FakeLLM):
            def s5_write(self, req):
                time.sleep(1.0)
                return super().s5_write(req)
        ctx = make_ctx(Slow(tamper=True))       # 근거가 없어 2~5항이 규칙 문장
        ctx.pool.time_limits[S5] = 0.1
        run(ctx)
        self.assertEqual(ctx.pool.done_of(S5).content["status"], ST_TIMEOUT)
        self.assertEqual(len(ctx.pool.find(SKELETON)), 1)
        r = result_of(ctx)
        self.assertIsNone(r["answer_id"])
        self.assertTrue(any("통과한 근거 0편" in s["text"] for s in r["items"]["3"]))
        self.assertEqual(r["items"]["6"][0]["text"], "판정 갈래 해당 없음: 탐색형 물음")
        texts8 = [s["text"] for s in r["items"]["8"]]
        self.assertIn("다루지 않은 분야: 한국 고전문학", texts8)
        self.assertTrue(any(t.startswith("최종 답 없음") for t in texts8))

    def test_s6_skips_flagged_sentences(self):
        llm = FakeLLM(bad_always=True)
        ctx = make_ctx(llm)
        run(ctx)
        chk = ctx.pool.find("answer_check")[0].content["verdicts"]
        flagged = [v for v in chk if v["verdict"] == "대조 안 함"]
        self.assertEqual(len(flagged), 1)
        self.assertEqual(llm.calls["s6_check"], len(chk) - 1)


class TestMemoAndSearchRecord(unittest.TestCase):
    def test_memo_copies_card_target_data_question(self):
        p = DocumentPool()
        seed_input_card(p, CARD)
        seed_memos(p, memos())
        m = p.find("memo·bridge")[0].content
        self.assertEqual((m["target"], m["data_and_representation"], m["research_question"]),
                         (CARD["target"], CARD["data_and_representation"], CARD["question"]))


class TestUsageAndRecords(unittest.TestCase):
    def test_usage_in_meta_and_run_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = RunRecorder(Path(tmp), secrets=[FAKE_KEY, "LLM-API-KEY-XYZ"])
            ctx = make_ctx(UsageFakeLLM())
            rec.attach(ctx.pool, ctx.usage)
            run(ctx)
            bad = rec.finish(ctx.pool, {}, ctx.clients, ctx.usage)
            self.assertEqual(bad, [])
            ev = ctx.pool.find(f"{EVIDENCE}·{METHOD}")[0]
            self.assertEqual(len(ev.meta["llm_calls"]), 2)          # 관련도 + 추출
            self.assertEqual((ev.meta["model"], ev.meta["input_tokens"]), (["fake-model"], 200))
            chk = ctx.pool.find(CHECK)[0]
            self.assertEqual(len(chk.meta["llm_calls"]), 1)
            lines = (rec.dir / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()
            entries = [json.loads(x) for x in lines]
            self.assertEqual(len(entries), len(ctx.usage.entries))
            summary = json.loads((rec.dir / "llm_usage_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["total"]["calls"], len(entries))
            self.assertEqual(summary["total"]["input_tokens"], 100 * len(entries))
            self.assertIn(S3, summary["by_stage"])
            self.assertEqual(summary["models"], ["fake-model"])

    def test_finish_scans_client_secrets(self):
        from litharness.sources.openalex import OpenAlexClient
        with tempfile.TemporaryDirectory() as tmp:
            rec = RunRecorder(Path(tmp))
            (rec.dir / "leak.txt").write_text("OAKEY-SECRET-9", encoding="utf-8")
            bad = rec.finish(DocumentPool(), {}, {"OpenAlex": OpenAlexClient(api_key="OAKEY-SECRET-9")})
            self.assertEqual([Path(b).name for b in bad], ["leak.txt"])

    def test_concurrent_pool_lines_not_mixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = RunRecorder(Path(tmp))
            p = DocumentPool()
            rec.attach(p)
            seed_input_card(p, CARD)
            seed_memos(p, memos())
            big = "가" * 20000

            def post(b):
                for i in range(20):
                    p.post(EVIDENCE, b, {"i": i, "x": big}, tag=b)
            ts = [threading.Thread(target=post, args=(b,)) for b in (METHOD, TARGET, PREMISE)]
            [t.start() for t in ts]
            [t.join() for t in ts]
            lines = (rec.dir / "pool.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len([json.loads(x) for x in lines]), len(p.all()))

    def test_raw_files_not_overwritten_under_concurrency(self):
        with tempfile.TemporaryDirectory() as tmp:
            callers = [Caller("KCI", transport=lambda u: (200, b"x"), raw_dir=Path(tmp)) for _ in range(6)]

            def go(c):
                for _ in range(60):
                    c.get("https://x/?q=1", "same_tag", lambda st, b: Verdict())
            ts = [threading.Thread(target=go, args=(c,)) for c in callers]
            [t.start() for t in ts]
            [t.join() for t in ts]
            self.assertEqual(len(list(Path(tmp).iterdir())), 360)

    def test_rule_done_counted_inside_lock(self):
        p = DocumentPool()
        seed_input_card(p, CARD)
        seed_memos(p, memos())
        p.post(EVIDENCE, METHOD, {"x": 1}, tag=METHOD)
        d = p.post_done("rule", ST_TIMEOUT, of=METHOD, fields_fn=lambda: p.rule_done_fields(METHOD))
        self.assertEqual(d.content["counts"]["evidence_posted"], 1)

    def test_bibliographic_kci_fixtures_are_marked_real(self):
        for f in FIXTURES.glob("kci_*.xml"):
            if not f.name.startswith("kci_real_"):
                self.assertNotIn(b"<record", f.read_bytes(), f.name)


class TestGate(unittest.TestCase):
    def test_parse_json_text(self):
        self.assertEqual(parse_json_text('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json_text('설명입니다. {"a": [1, 2]} 끝'), {"a": [1, 2]})
        with self.assertRaises(ValueError):
            parse_json_text("JSON 없음")

    def test_text_output_goes_through_parser(self):
        class TextLLM:
            def s2_queries(self, req):
                return '```json\n{"terms": [{"term": "산문시"}]}\n```'
        out = call_slot(TextLLM(), "s2_queries", QueryRequest(METHOD, {}, []))
        self.assertEqual(out.value.terms, [{"term": "산문시", "lang": "ko"}])

    def test_timeout_and_usage_log(self):
        log = UsageLog()

        class Slow:
            def s2_queries(self, req):
                time.sleep(0.5)
                return {"terms": []}
        gate = LLMGate(timeout_sec=0.05)
        with self.assertRaises(SlotOutputError) as cm:
            call_slot(Slow(), "s2_queries", QueryRequest(METHOD, {}, []), gate=gate, log=log, stage=METHOD)
        self.assertIn("시간 상한", str(cm.exception))
        self.assertEqual((log.entries[0]["ok"], log.entries[0]["call_id"]), (False, cm.exception.call_id))

    def test_rate_limit_retry(self):
        class RateLimitError(Exception):
            status_code = 429
        state = {"n": 0}

        def fn():
            state["n"] += 1
            if state["n"] < 3:
                raise RateLimitError()
            return LLMReply({"ok": 1}, {"model": "m"})
        sleeps = []
        gate = LLMGate(rate_limit_retries=3, backoff_sec=1.0, sleep=sleeps.append)
        out, usage = gate.call(fn)
        self.assertEqual((out, usage["retries"], usage["model"], sleeps), ({"ok": 1}, 2, "m", [1.0, 2.0]))
        state["n"] = -10
        with self.assertRaises(LLMCallError):
            LLMGate(rate_limit_retries=1, sleep=lambda s: None).call(fn)

    def test_max_concurrent(self):
        gate = LLMGate(max_concurrent=2)

        def fn():
            time.sleep(0.05)
            return {}
        ts = [threading.Thread(target=gate.call, args=(fn,)) for _ in range(6)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(gate.peak_concurrent, 2)


if __name__ == "__main__":
    unittest.main()
