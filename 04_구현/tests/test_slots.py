import unittest

from litharness.pool import BRIDGE, METHOD, PREMISE, S1, ST_FAILED, DocumentPool
from litharness.runner import Runner
from litharness.s1_rules import run_s1, seed_input_card
from litharness.slots import (SLOTS, ExtractionRequest, QueryRequest, RelevanceRequest, S6Request, SlotOutputError,
                              call_slot, parse_s2_extract, parse_s2_relevance, parse_s6_check)
from litharness.stages import Context
from tests.helpers import CARD, FakeLLM, memos


class TestSlots(unittest.TestCase):
    def test_every_slot_has_request_output_and_parse(self):
        for name, spec in SLOTS.items():
            self.assertTrue(callable(spec.parse), name)
            self.assertTrue(hasattr(FakeLLM, name), name)

    def test_relevance_missing_and_bad_values(self):
        req = RelevanceRequest(BRIDGE, "q", [{"paper_id": "a"}, {"paper_id": "b"}])
        out = parse_s2_relevance({"scores": [{"paper_id": "a", "score": 1}]}, req)
        self.assertEqual(out.missing, ["b"])
        # 틀린 항목은 그 항목만 버린다(묶음 밖 ID, 범위 밖, 문자열 점수, 다리 2점 이상인데 가까움 없음)
        out = parse_s2_relevance({"scores": [{"paper_id": "c", "score": 1}, {"paper_id": "a", "score": 4},
                                             {"paper_id": "a", "score": "3"}, {"paper_id": "b", "score": 3},
                                             {"paper_id": "a", "score": 2, "proximity": "먼 대상"}]}, req)
        self.assertEqual((out.scores, out.missing, out.bad_items), ({"a": 2}, ["b"], 4))
        with self.assertRaises(SlotOutputError):
            parse_s2_relevance({"scores": "a"}, req)

    def test_extract(self):
        req = ExtractionRequest(PREMISE, "q", ["p1", "p2"], {"paper_id": "a"})
        self.assertIsNone(parse_s2_extract(None, req))
        self.assertEqual(parse_s2_extract({"quotes": ["x"], "paraphrase": "y", "premise_numbers": [2, 2]}, req)
                         .premise_numbers, [2])
        for bad in ({"quotes": [], "paraphrase": "y"}, {"quotes": ["a", "b", "c"], "paraphrase": "y"},
                    {"quotes": ["x"], "paraphrase": " "}, {"quotes": ["x"], "paraphrase": "y", "premise_numbers": [3]}):
            with self.assertRaises(SlotOutputError):
                parse_s2_extract(bad, req)

    def test_s6_values_by_item(self):
        self.assertEqual(parse_s6_check({"verdict": "따라 나옴"}, S6Request({"item": "1"}, [])).verdict, "따라 나옴")
        with self.assertRaises(SlotOutputError):
            parse_s6_check({"verdict": "받쳐짐"}, S6Request({"item": "1"}, []))

    def test_call_slot_wraps_errors_and_checks_request_type(self):
        class Boom:
            def s2_queries(self, req):
                raise RuntimeError("network")
        with self.assertRaises(SlotOutputError):
            call_slot(Boom(), "s2_queries", QueryRequest(METHOD, {}, []))
        with self.assertRaises(TypeError):
            call_slot(Boom(), "s2_queries", {"memo": {}})

    def test_s1_bad_output_posts_failed_done(self):
        class BadS1(FakeLLM):
            def s1_split(self, req):
                ms = {m["branch"]: m for m in memos()}
                ms[BRIDGE] = {**ms[BRIDGE], "not_applicable": "필요 없음"}
                return ms
        pool = DocumentPool()
        seed_input_card(pool, CARD)
        run_s1(Context(pool, BadS1()), S1)
        self.assertEqual(pool.done_of(S1).content["status"], ST_FAILED)
        self.assertEqual(pool.find("memo·*"), [])

    def test_handler_without_done_gets_failed_done(self):
        pool = DocumentPool()
        seed_input_card(pool, CARD)
        out = Runner(Context(pool, FakeLLM()), {S1: lambda ctx, st: None}, poll_sec=0.005).run(wall_limit_sec=5)
        d = pool.done_of(S1)
        self.assertEqual((d.content["status"], d.content["error"]), (ST_FAILED, "완료 없이 끝남"))
        self.assertFalse(out.finished)


if __name__ == "__main__":
    unittest.main()
