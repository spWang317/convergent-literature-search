import unittest

from litharness.pool import (ANSWER, BRANCHES, BRIDGE, CHECK, CRITERIA, DONE, EVIDENCE, INPUT_CARD, MEMO, METHOD,
                             PREMISE, RULE, S0, S1, S3, S5, S6, ST_FAILED, ST_NA, ST_OK, ST_TIMEOUT, TARGET, TERMS,
                             DocumentPool, PoolError, StageClosedError)
from litharness.s1_rules import seed_input_card, seed_memos
from litharness.s3_rules import is_passed
from litharness.slots import MemoDraft, SlotOutputError
from tests.helpers import CARD, memos


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def seeded(clock=None, na=False):
    p = DocumentPool(clock=clock) if clock else DocumentPool()
    seed_input_card(p, CARD)
    seed_memos(p, memos(na_criteria=na))
    return p


class TestPool(unittest.TestCase):
    def test_document_immutable(self):
        p = DocumentPool()
        d = p.post(INPUT_CARD, S0, {"a": [1]})
        c = d.content
        c["a"].append(2)
        self.assertEqual(p.get(d.doc_id).content, {"a": [1]})
        with self.assertRaises(Exception):
            d.kind = "x"

    def test_post_table_enforced(self):
        p = DocumentPool()
        with self.assertRaises(PoolError):
            p.post(EVIDENCE, S1, {}, tag=METHOD)          # S1은 근거를 올리지 않음
        with self.assertRaises(PoolError):
            p.post(EVIDENCE, S3, {}, tag=METHOD)          # S3도
        with self.assertRaises(PoolError):
            p.post(EVIDENCE, BRIDGE, {}, tag=METHOD)      # 다른 갈래 표시
        with self.assertRaises(PoolError):
            p.post(EVIDENCE, RULE, {}, tag=METHOD)        # 규칙이 대신 올릴 수 있는 것은 완료뿐
        with self.assertRaises(PoolError):
            p.post_done(METHOD, "없는 상태")
        with self.assertRaises(PoolError):
            p.post_done(S1, ST_OK, of=METHOD)             # S1은 해당 없음 완료만
        with self.assertRaises(PoolError):
            p.post_done(S3, ST_OK, of=S5)

    def test_closed_stage_rejects(self):
        p = DocumentPool()
        p.post_done(METHOD, ST_OK)
        with self.assertRaises(StageClosedError):
            p.post(EVIDENCE, METHOD, {}, tag=METHOD)
        with self.assertRaises(StageClosedError):
            p.post_done(RULE, ST_TIMEOUT, of=METHOD)
        self.assertEqual(len(p.rejected), 2)

    def test_subscriptions_and_final_only(self):
        p = seeded()
        p.post(TERMS, METHOD, {"entries": []}, tag=METHOD)
        p.post(TERMS, PREMISE, {"entries": []}, tag=PREMISE)
        self.assertEqual({d.label for d in p.subscribed(BRIDGE)}, {"memo·bridge", "terms·method"})
        self.assertEqual({d.label for d in p.subscribed(METHOD)}, {"memo·method"})
        p.post(ANSWER, S5, {"final": False})
        p.post(ANSWER, S5, {"final": True})
        self.assertEqual([d.content["final"] for d in p.subscribed(S6) if d.kind == ANSWER], [True])
        self.assertEqual(len([d for d in p.subscribed(S5) if d.kind == INPUT_CARD]), 1)

    def test_start_conditions(self):
        p = DocumentPool()
        self.assertFalse(p.is_ready(S1))
        seed_input_card(p, CARD)
        self.assertTrue(p.is_ready(S1))
        seed_memos(p, memos())
        self.assertTrue(p.is_ready(METHOD))
        self.assertFalse(p.is_ready(BRIDGE))
        self.assertFalse(p.is_ready(S3))
        p.post(EVIDENCE, METHOD, {"x": 1}, tag=METHOD)
        self.assertTrue(p.is_ready(S3))                   # 근거가 올라오는 대로
        p.post_done(METHOD, ST_OK)
        self.assertFalse(p.is_ready(BRIDGE))
        p.post_done(RULE, ST_FAILED, of=TARGET)
        self.assertTrue(p.is_ready(BRIDGE))               # 선행 단계가 실패여도 진행

    def test_na_done_before_s1_done(self):
        p = seeded(na=True)
        dones = [d.tag for d in p.all() if d.kind == DONE]
        self.assertLess(dones.index(CRITERIA), dones.index(S1))
        d = p.done_of(CRITERIA)
        self.assertEqual((d.content["status"], d.content["reason"], d.stage), (ST_NA, "탐색형 물음", S1))

    def test_memo_rules(self):
        with self.assertRaises(SlotOutputError):
            MemoDraft(BRIDGE, not_applicable="x").validate()
        with self.assertRaises(SlotOutputError):
            MemoDraft(TARGET, not_applicable="x").validate()
        with self.assertRaises(SlotOutputError):
            MemoDraft(METHOD, question="q", field_natures=["예술"]).validate()
        p = DocumentPool()
        seed_input_card(p, {**CARD, "conditions": "원문 공개 불가"})
        seed_memos(p, memos())
        m = p.find("memo·premise")[0].content
        self.assertEqual((m["target_field"], m["conditions"], [x["no"] for x in m["premises"]]),
                         ("한국 현대문학", "원문 공개 불가", [1, 2]))
        self.assertTrue(m["boundary"])

    def test_timeout_strictly_greater(self):
        clock = Clock()
        p = seeded(clock)
        p.post(EVIDENCE, METHOD, {"x": 1}, tag=METHOD)
        clock.t += 600
        self.assertEqual(p.enforce_timeouts(), [])         # 정확히 상한이면 아직 넘기지 않음
        clock.t += 0.001
        tags = {d.tag for d in p.enforce_timeouts()}
        self.assertTrue({METHOD, TARGET, PREMISE} <= tags)
        d = p.done_of(METHOD)
        self.assertEqual((d.content["status"], d.content["counts"]["evidence_posted"], d.stage),
                         (ST_TIMEOUT, 1, RULE))

    def test_timeout_does_not_cascade_in_one_call(self):
        clock = Clock()
        p = seeded(clock)
        clock.t += 10_000
        tags = {d.tag for d in p.enforce_timeouts()}
        self.assertNotIn(BRIDGE, tags)                    # 같은 판정에서 뒤 단계까지 넘기지 않음

    def test_s3_timer_and_timeout_counts_passed(self):
        clock = Clock()
        p = seeded(clock)
        e = p.post(EVIDENCE, METHOD, {"paper_id": "p"}, tag=METHOD)
        p.post(CHECK, S3, {"evidence_id": e.doc_id, "paraphrase_supported": "예", "answers_question": "예",
                           "passed": is_passed("예", "예")})
        for b in (METHOD, TARGET, PREMISE):
            p.post_done(b, ST_OK, counts={"evidence_posted": 1 if b == METHOD else 0})
        clock.t += 1000
        for b in (BRIDGE, CRITERIA):
            p.post_done(b, ST_OK, counts={"evidence_posted": 1})
        self.assertEqual(p.timer_started_at(S3), clock.t)
        clock.t += 300.5
        self.assertIn(S3, [d.tag for d in p.enforce_timeouts()])
        c = p.done_of(S3).content
        self.assertEqual((c["status"], c["counts"]["passed_by_branch"][METHOD]), (ST_TIMEOUT, 1))

    def test_inject_keeps_ids_and_validates(self):
        p = seeded()
        dumped = [d for d in p.dump() if d["kind"] in (INPUT_CARD, MEMO) or d["tag"] in (S0, S1)]
        q = DocumentPool()
        q.inject(list(reversed(dumped)))                  # 완료가 앞에 와도 마지막에 넣는다
        self.assertTrue(q.is_ready(METHOD))
        self.assertEqual({d.doc_id for d in q.all()}, {d["doc_id"] for d in dumped})
        self.assertTrue(all(d.meta.get("injected") for d in q.all()))
        with self.assertRaises(PoolError):
            q.inject([dumped[0]])                          # 같은 ID
        with self.assertRaises(PoolError):
            DocumentPool().inject([{"kind": DONE, "stage": S0, "tag": S0, "content": {"status": "좋음"}}])
        with self.assertRaises(PoolError):
            DocumentPool().inject([{"kind": EVIDENCE, "stage": S1, "tag": METHOD, "content": {}}])

    def test_all_stages_have_limits_except_s0(self):
        p = DocumentPool()
        self.assertEqual(set(p.time_limits), set(BRANCHES) | {S1, S3, "S4", S5, S6, "assemble"})


if __name__ == "__main__":
    unittest.main()
