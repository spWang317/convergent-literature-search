import unittest

from litharness import answer_rules as ar
from litharness import s3_rules
from litharness.pool import (BRIDGE, CHECK, CRITERIA, DONE, EVIDENCE, INPUT_CARD, METHOD, PREMISE, RULE, S3, ST_EMPTY,
                             ST_OK, TARGET, DocumentPool)
from litharness.s1_rules import seed_input_card, seed_memos
from litharness.slots import S5Request, SlotOutputError, parse_s5_write
from tests.helpers import CARD, memos


def check(pool, ev_id, a="예", b="예"):
    return pool.post(CHECK, S3, {"evidence_id": ev_id, "paraphrase_supported": a, "answers_question": b,
                                 "passed": s3_rules.is_passed(a, b)})


def ev(pool, branch, **extra):
    return pool.post(EVIDENCE, branch, {"paper_id": "p", "quotes": ["q"], "paraphrase": "x",
                                        "bibliography": {"title": "제목"}, **extra}, tag=branch)


def dones(pool):
    return {d.tag: d for d in pool.find(f"{DONE}·*")}


def memo_map(pool):
    return {d.tag: d.content for d in pool.find("memo·*")}


class TestS3Rules(unittest.TestCase):
    def setUp(self):
        self.p = DocumentPool()
        seed_input_card(self.p, CARD)
        seed_memos(self.p, memos(na_criteria=True))

    def test_pass_rule(self):
        self.assertTrue(s3_rules.is_passed("예", "예"))
        for a, b in (("예", "초록으로 판단 불가"), ("아니오", "예"), ("판정 실패", "판정 실패")):
            self.assertFalse(s3_rules.is_passed(a, b))

    def test_finished_and_counts(self):
        e1, e2 = ev(self.p, METHOD), ev(self.p, PREMISE, premise_numbers=[1, 2])
        e3 = ev(self.p, BRIDGE, proximity="가까운 대상")
        self.p.post_done(METHOD, ST_OK, counts={"evidence_posted": 1})
        self.p.post_done(TARGET, ST_EMPTY, counts={"evidence_posted": 0})
        self.p.post_done(PREMISE, ST_OK, counts={"evidence_posted": 1})
        branch_dones = lambda: [d for d in self.p.find("done·*")]
        self.assertFalse(s3_rules.is_finished(branch_dones(), self.p.find(CHECK)))
        self.p.post_done(BRIDGE, ST_OK, counts={"evidence_posted": 1})
        self.assertEqual(s3_rules.expected_evidence(branch_dones()), 3)
        check(self.p, e1.doc_id)
        check(self.p, e2.doc_id)
        self.assertFalse(s3_rules.is_finished(branch_dones(), self.p.find(CHECK)))
        check(self.p, e3.doc_id, b="초록으로 판단 불가")
        self.assertTrue(s3_rules.is_finished(branch_dones(), self.p.find(CHECK)))
        c = s3_rules.done_counts(self.p)
        self.assertEqual((c["passed_by_branch"][METHOD], c["passed_by_premise"], c["blocked"]),
                         (1, {"1": 1, "2": 1}, 1))
        self.assertEqual(c["passed_by_proximity"]["가까운 대상"], 0)
        self.assertEqual([u["evidence_id"] for u in c["undecidable"]], [e3.doc_id])


class TestS5Rules(unittest.TestCase):
    def setUp(self):
        p = self.p = DocumentPool()
        seed_input_card(p, {**CARD, "excluded_fields": ["한국 고전문학"]})
        seed_memos(p, memos(na_criteria=True))
        self.e1 = ev(p, METHOD)
        self.e2 = ev(p, PREMISE, premise_numbers=[2])
        self.et = ev(p, TARGET)
        q = {"quotas": {"OpenAlex": 100, "KCI": 50}}
        p.post_done(METHOD, ST_OK, counts={"evidence_posted": 1, "no_abstract": {"OpenAlex": 4}},
                    terms_used=[{"term": "a"}], allocation=q)
        p.post_done(TARGET, ST_OK, counts={"evidence_posted": 1}, terms_used=[{"term": "a"}], allocation=q,
                    lookup_failures=[{"source": "KCI", "term": "산문시", "field": "title", "error": "HTTP 503"}])
        p.post_done(PREMISE, ST_OK, counts={"evidence_posted": 1, "evidence_dropped": 2, "quotes_dropped": 3},
                    terms_used=[{"term": "a"}, {"term": "b"}], allocation=q, unconnected_sources=["KCI"])
        p.post_done(BRIDGE, ST_EMPTY, counts={"evidence_posted": 0}, terms_used=[{"term": "x"}] * 6, allocation=q,
                    unconnected_sources=["KCI"])
        check(p, self.e1.doc_id)
        check(p, self.e2.doc_id)
        check(p, self.et.doc_id, b="아니오")            # 대상 이론은 근거가 있지만 통과 0편
        p.post_done(S3, ST_OK, counts=s3_rules.done_counts(p))

    def test_rule_sentences(self):
        memo_ids = {d.tag: d.doc_id for d in self.p.find("memo·*")}
        r = ar.rule_sentences(dones(self.p), memo_map(self.p), memo_ids)
        s3_id, prem_id = self.p.done_of(S3).doc_id, self.p.done_of(PREMISE).doc_id
        # 2항(대상 이론): 근거는 있으나 통과 0편
        self.assertEqual([s["text"] for s in r["2"]],
                         ["대상 이론 갈래: 검색어 1개(a), OpenAlex와 KCI(KCI 조회 실패 1건), 통과한 근거 0편"])
        self.assertEqual(r["3"], [])                                    # 방법은 통과 근거가 있음
        # 4항(선례): 가까움별 0편 문장 대신 늘 조사 기록 한 줄
        self.assertEqual([s["text"] for s in r["4"]],
                         ["다리 갈래: 검색어 6개(x, x, x, x, x, x), OpenAlex와 KCI, 통과한 근거 0편"])
        # 5항(전제): 맨 앞에 전제 목록, 그다음 통과 근거가 없는 전제의 0편 문장
        self.assertEqual([s["text"] for s in r["5"]],
                         ["전제 1: 문장 임베딩이 뜻을 담는가", "전제 2: 문장 단위가 구조 단위와 맞는가",
                          "전제 1: 검색어 2개(a, b), OpenAlex와 KCI, 통과한 근거 0편"])
        self.assertEqual(r["5"][0]["cites"], [memo_ids[PREMISE]])
        self.assertEqual(r["5"][2]["cites"], [s3_id, prem_id])
        self.assertEqual(r["6"][0]["text"], "판정 갈래 해당 없음: 탐색형 물음")
        self.assertEqual(r["7"], [])                                    # 대상 이론 통과 0편이면 잇는 줄 없음
        self.assertTrue(all(s["rule"] for v in r.values() for s in v))

    def test_decide_line_when_target_passed(self):
        p = DocumentPool()
        seed_input_card(p, CARD)
        seed_memos(p, memos())
        e = ev(p, TARGET)
        for b in (METHOD, TARGET, BRIDGE, PREMISE, CRITERIA):
            p.post_done(b, ST_OK, counts={"evidence_posted": 1 if b == TARGET else 0})
        check(p, e.doc_id)
        p.post_done(S3, ST_OK, counts=s3_rules.done_counts(p))
        r = ar.rule_sentences(dones(p), memo_map(p))
        self.assertEqual([s["text"] for s in r["7"]], [ar.DECIDE_LINK_TARGET])
        self.assertEqual(r["2"], [])

    def test_gap_sentences(self):
        texts = [s["text"] for s in ar.gap_sentences(list(dones(self.p).values()), self.p.find(INPUT_CARD)[0])]
        joined = "\n".join(texts)
        for want in ("다리: 결과 없음", "대상 이론: KCI 조회 실패 1건(산문시)", "초록이 없어 넘긴 후보 4건(방법 OpenAlex 4)",
                     "글자 일치 검사에서 버린 근거 2건(버린 근거 문장 3개)", ar.NOT_SEARCHED,
                     "연결하지 않은 후보 소스(PubMed, arXiv, Semantic Scholar, RISS)", "다루지 않은 분야: 한국 고전문학"):
            self.assertIn(want, joined)
        self.assertNotIn("대상 이론 갈래:", joined)                     # 대상 이론은 2항에 쓴다
        self.assertEqual(sum(1 for t in texts if t.startswith("연결 안 된 소스")), 1)   # 소스마다 한 번
        self.assertNotIn("재검색 불가", joined)

    def test_no_abstract_one_line_and_unimplemented_stage_skipped(self):
        p = DocumentPool()
        a = p.post_done(METHOD, ST_OK, counts={"no_abstract": {"OpenAlex": 34}})
        b = p.post_done(TARGET, ST_OK, counts={"no_abstract": {"KCI": 13, "OpenAlex": 21}})
        s4 = p.post_done("S4", "실패", error="게재지 조사는 구현하지 않음", implemented=False)
        got = ar.gap_sentences([a, b, s4], None)
        lines = [s for s in got if s["kind"] == "초록 없음"]
        self.assertEqual([s["text"] for s in lines], ["초록이 없어 넘긴 후보 68건(방법 OpenAlex 34, 대상 이론 KCI 13·OpenAlex 21)"])
        self.assertEqual(lines[0]["cites"], [a.doc_id, b.doc_id])
        self.assertFalse(any("S4" in s["text"] for s in got))

    def test_numbering_and_key_citations(self):
        rules = ar.rule_sentences(dones(self.p), memo_map(self.p))
        req = S5Request({}, {}, [], {})
        out = parse_s5_write({"items": {
            "1": [{"text": "답", "cites": ["m1", "5.1"]}, {"text": "답2", "cites": [self.e1.doc_id]}],
            "3": [{"key": "m1", "text": "방법", "cites": [self.e1.doc_id]}, {"key": "m2", "text": "x", "cites": []}],
            "5": [{"key": "p1", "text": "전제", "cites": ["ev-premise-999"]}],
            "7": [{"text": "방법을 m1~m2 가운데 고를 것", "cites": ["무시"]}],
            "8": [{"text": "버림"}]}}, req)
        items = ar.number_items(rules, out.items)
        self.assertEqual([s["no"] for s in items["3"]], ["3.1", "3.2"])
        self.assertEqual([s["no"] for s in items["5"]], ["5.1", "5.2", "5.3", "5.4"])   # 규칙 문장이 앞
        self.assertEqual(items["1"][0]["cites"], ["3.1", "5.1"])
        self.assertEqual(items["7"][0]["cites"], [])
        self.assertEqual(items["7"][0]["text"], "방법을 3.1~3.2 가운데 고를 것")      # 글 속의 key도 번호로
        self.assertNotIn("8", items)
        v = ar.check_citations(items, ar.passed_evidence_ids(self.p.find(CHECK)))
        self.assertEqual({(x["no"], x["problem"]) for x in v},
                         {("1.2", "근거 항 문장 번호가 아닌 인용"), ("3.2", "인용 없음"), ("5.4", "통과한 근거가 아닌 인용")})
        marked = ar.mark_unsupported(items, v)
        flags = {s["no"]: s["flag"] for k in marked for s in marked[k]}
        self.assertEqual((flags["3.2"], flags["3.1"], flags["5.1"]), ("근거 없음", "", ""))

    def test_key_replacement_keeps_unknown_and_counts_leftovers(self):
        items = ar.number_items({}, {"3": [{"key": "m1", "text": "a", "cites": ["E"]}],
                                     "7": [{"text": "m1과 m9을 비교하고 ev-method-003은 빼고 DTW-2는 둠"}]})
        self.assertEqual(items["7"][0]["text"], "3.1과 m9을 비교하고 ev-method-003은 빼고 DTW-2는 둠")
        left = ar.leftover_symbols(items)
        self.assertEqual(left, [{"no": "7.1", "symbols": ["ev-method-003", "m9"]}])

    def test_absence_in_item1_needs_zero_record(self):
        items = {"3": [{"no": "3.1", "rule": True, "zero": True, "cites": ["done"]}, {"no": "3.2", "cites": ["E1"]}],
                 "4": [{"no": "4.1", "rule": True, "zero": False, "cites": ["done"]}, {"no": "4.2", "cites": ["E1"]}],
                 "1": [{"no": "1.1", "text": "선례는 통과 근거에서 찾지 못했다.", "cites": ["3.2"]},
                       {"no": "1.2", "text": "이번 조사의 통과 근거에는 선례가 없다.", "cites": ["3.1"]},
                       {"no": "1.3", "text": "방법은 있다.", "cites": ["3.2"]},
                       {"no": "1.4", "text": "그 대상을 분석한 선례가 없다.", "cites": ["4.1"]}]}
        v = ar.check_citations(items, {"E1"})
        self.assertEqual([x["no"] for x in v], ["1.1", "1.4"])     # 통과 1편 이상인 조사 기록(4.1)은 근거가 아님
        self.assertTrue(all(x["problem"] == "없다는 주장에 통과 0편 조사 기록(규칙 문장) 인용 없음" for x in v))

    def test_zero_flag_on_rule_sentences(self):
        r = ar.rule_sentences(dones(self.p), memo_map(self.p))
        self.assertTrue(r["2"][0]["zero"])                         # 대상 이론 통과 0편
        self.assertTrue(r["4"][0]["zero"])                         # 다리 통과 0편인 조사 기록
        self.assertFalse(any(s.get("zero") for s in r["5"][:2]))   # 전제 목록은 조사 기록이 아님

    def test_id_fragments_counted_not_years_or_amounts(self):
        items = {"6": [{"no": "6.1", "rule": False,
                        "text": "낮으면 상한을 제한하고(021), 함께 보장되지 않는다(009, 012). 2016년 연구(2016), (5,133편), (30)"}]}
        self.assertEqual(ar.leftover_symbols(items), [{"no": "6.1", "symbols": ["(021)", "(009, 012)"]}])

    def test_item_with_passed_evidence_must_not_be_empty(self):
        items = {"2": [{"no": "2.1", "rule": True, "cites": []}], "3": [{"no": "3.1", "cites": ["E1"]}]}
        v = ar.check_citations(items, {"E1"}, {"2", "3"})
        self.assertEqual([(x["item"], x["no"]) for x in v], [("2", None)])

    def test_over_limits_counted_not_cut(self):
        from litharness.config import Settings
        items = {"1": [{"no": f"1.{i}", "rule": False} for i in range(7)],
                 "5": [{"no": "5.1", "rule": True}] + [{"no": f"5.{i}", "rule": False} for i in range(2, 7)]}
        lim = ar.sentence_limits(Settings(), 2)
        self.assertEqual((lim["1"], lim["5"], lim["3"], lim["7"]), (5, 4, 6, 6))
        self.assertEqual(ar.over_limits(items, lim), [{"item": "1", "sentences": 7, "limit": 5},
                                                     {"item": "5", "sentences": 5, "limit": 4}])
        self.assertEqual(len(items["1"]), 7)

    def test_duplicate_key_rejected(self):
        with self.assertRaises(SlotOutputError):
            parse_s5_write({"items": {"2": [{"key": "a", "text": "x"}, {"key": "a", "text": "y"}]}},
                           S5Request({}, {}, [], {}))

    def test_citation_table(self):
        """규칙 문장, 인용 없음, 통과하지 않은 근거, 1항의 번호 인용."""
        P = {"E1"}
        items = {"2": [{"no": "2.a", "rule": True, "cites": []}, {"no": "2.b", "cites": ["E1"]},
                       {"no": "2.c", "cites": []}, {"no": "2.d", "cites": ["E1", "E9"]}],
                 "4": [{"no": "4.a", "rule": True, "cites": ["done-S3"]}],
                 "1": [{"no": "1.a", "cites": ["4.a"]}, {"no": "1.b", "cites": ["E1"]}, {"no": "1.c", "cites": []},
                       {"no": "1.d", "cites": ["2.b", "9.9"]}],
                 "7": [{"no": "7.a", "cites": ["E9"]}], "5": [{"no": "5.a", "cites": ["E1"]}],
                 "3": [{"no": "3.a", "cites": ["4.a"]}]}
        bad = sorted({x["no"] for x in ar.check_citations(items, P)})
        self.assertEqual(bad, ["1.b", "1.c", "1.d", "2.c", "2.d", "3.a"])


if __name__ == "__main__":
    unittest.main()
