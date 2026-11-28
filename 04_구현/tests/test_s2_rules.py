import unittest

from litharness.config import Settings
from litharness.pool import BRIDGE, METHOD, TARGET
from litharness.records import Paper
from litharness.s2_rules import (Candidate, CollectReport, Deduper, academy_text, allocate, check_quotes, collect, dedup_keys,
                                 detail_targets, new_terms, split_by_abstract, split_keyword, term_origin)
from litharness.slots import SlotOutputError, parse_s2_queries
from litharness.sources.kci import KciClient
from litharness.sources.openalex import OpenAlexClient
from tests.helpers import FAKE_KEY, FakeKci, FakeOpenAlex, kci_record, nosleep, oa_work

S = Settings()


def paper(pid, title="t", year="2020", doi="", abstract="a", keywords=None, titles=None, loaded=True):
    src = "KCI" if pid.startswith("kci:") else "OpenAlex"
    return Paper(pid, src, pid.split(":", 1)[1], title, titles=titles or {}, year=year, doi=doi,
                 abstracts={"original": abstract} if abstract else {}, keywords=keywords or [], detail_loaded=loaded)


def oa_client(hits, **kw):
    return OpenAlexClient(transport=FakeOpenAlex(hits, **kw), sleep=nosleep, pause=0)


class TestAllocate(unittest.TestCase):
    """소스 몫."""

    def q(self, branch, tf, cap=150, available=None):
        return allocate(branch, tf, available=available, settings=S, cap=cap).quotas

    def test_target_branch_academy_words(self):
        for tf in ("한국 현대문학", "국어국문학", "국내 문학", "국문학", "대한민국 헌법", "(한국) 문학", "현대·국문학",
                   "일ㆍ한국 비교", "북한-한국", "주제: 한국", "Korean poetry", "south korea"):
            self.assertEqual(self.q(TARGET, tf), {"KCI": 100, "OpenAlex": 50}, tf)
            self.assertEqual(allocate(TARGET, tf, settings=S, cap=150).skipped, [], tf)

    def test_no_academy_word_skips_academy_source(self):
        # 표시 말이 낱말 첫머리에 없으면 KCI는 찾지 않는다('외국문학'의 '국문', '중국어'의 '국어'는 세지 않음)
        for tf in ("영국 소설", "한문학", "외국문학", "중국어 교육", "색채 심리학", "", "x", "NorthKorea"):
            for b in (TARGET, METHOD, BRIDGE):
                a = allocate(b, tf, settings=S, cap=150)
                self.assertEqual((a.quotas, a.skipped, a.unconnected), ({"OpenAlex": 150}, ["KCI"], []), (tf, b))

    def test_skip_falls_back_when_global_source_down(self):
        a = allocate(TARGET, "색채 심리학", available=["KCI"], settings=S)
        self.assertEqual((a.quotas, a.skipped, a.unconnected), ({"KCI": S.branch_cap}, [], ["OpenAlex"]))

    def test_llm_judgment(self):
        # 표시 말이 없을 때 S1의 LLM 판정: 관련이면 표시 말이 있을 때와 같고, 무관이면 빼고, 실패면 예전처럼 보조
        for judged, target, method, skipped in (
                ({"KCI": True}, {"KCI": 100, "OpenAlex": 50}, {"OpenAlex": 100, "KCI": 50}, []),
                ({"KCI": False}, {"OpenAlex": 150}, {"OpenAlex": 150}, ["KCI"]),
                ({"KCI": None}, {"OpenAlex": 100, "KCI": 50}, {"OpenAlex": 100, "KCI": 50}, [])):
            a = allocate(TARGET, "판소리 음원", settings=S, cap=150, judged=judged)
            self.assertEqual((a.quotas, a.skipped), (target, skipped), judged)
            self.assertEqual(allocate(METHOD, "판소리 음원", settings=S, cap=150, judged=judged).quotas, method)
        # 표시 말이 있으면 LLM 판정과 상관없이 관련
        self.assertEqual(self.q(TARGET, "한국 판소리") , {"KCI": 100, "OpenAlex": 50})
        self.assertEqual(allocate(TARGET, "한국 판소리", settings=S, cap=150, judged={"KCI": False}).quotas,
                         {"KCI": 100, "OpenAlex": 50})

    def test_academy_text_reads_target_field_and_data(self):
        memo = {"target": "한국 대법원 판례", "target_field": "법학", "data_and_representation": "판결문",
                "conditions": "국내 판례만", "question": "q"}
        self.assertEqual(academy_text(memo), "한국 대법원 판례 법학 판결문")
        self.assertEqual(self.q(TARGET, academy_text(memo)), {"KCI": 100, "OpenAlex": 50})
        self.assertEqual(self.q(TARGET, academy_text({"target_field": "법학", "conditions": "국내 판례만"})),
                         {"OpenAlex": 150})
        self.assertEqual(academy_text({}), "  ")

    def test_other_branches_global_main(self):
        self.assertEqual(self.q(METHOD, "한국 현대문학"), {"OpenAlex": 100, "KCI": 50})

    def test_rounding_and_small_caps(self):
        self.assertEqual(self.q(BRIDGE, "한국 현대문학", 151), {"OpenAlex": 101, "KCI": 50})
        self.assertEqual(self.q(BRIDGE, "한국 현대문학", 7), {"OpenAlex": 5, "KCI": 2})
        self.assertEqual(self.q(TARGET, "한국 현대문학", 1), {"KCI": 1, "OpenAlex": 0})
        for cap in (150, 151, 7, 1):
            self.assertEqual(sum(self.q(BRIDGE, "x", cap).values()), cap)

    def test_no_unconnected_line_when_all_connected(self):
        self.assertEqual(allocate(METHOD, "한국", settings=S).unconnected, [])

    def test_broken_source_share_moves(self):
        a = allocate(TARGET, "한국 현대문학", available=["OpenAlex"], settings=S)
        self.assertEqual((a.quotas, a.unconnected), ({"OpenAlex": S.branch_cap}, ["KCI"]))


class TestDedupe(unittest.TestCase):
    """중복 제거 규칙."""

    def run_seq(self, papers):
        d, kept = Deduper(), []
        for p in papers:
            same = d.match(p)
            if same is None:
                c = Candidate(p, p.source, "t", "씨앗", "f")
                d.add(p, c)
                kept.append(c)
        return [c.paper.paper_id for c in kept]

    def test_rules(self):
        self.assertEqual(self.run_seq([paper("kci:ART1", "가"), paper("kci:ART1", "다른")]), ["kci:ART1"])
        self.assertEqual(self.run_seq([paper("kci:ART2", doi="http://dx.doi.org/10.1/AbC"),
                                       paper("openalex:W2", "x", doi="https://doi.org/10.1/abc")]), ["kci:ART2"])
        self.assertEqual(self.run_seq([paper("kci:ART3", "한국어", titles={"english": "Prose Poems in Korea"}),
                                       paper("openalex:W3", "Prose poems in Korea!")]), ["kci:ART3"])
        self.assertEqual(self.run_seq([paper("kci:ART4", "산문시 연구"), paper("openalex:W4", "산문시 연구", "2021")]),
                         ["kci:ART4", "openalex:W4"])
        self.assertEqual(self.run_seq([paper("kci:ART6", "산문시  연구:"), paper("openalex:W6", "산문시 연구")]),
                         ["kci:ART6"])

    def test_no_year_no_title_match(self):
        self.assertEqual(self.run_seq([paper("kci:ART5", "산문시 연구", ""), paper("openalex:W5", "산문시 연구", "")]),
                         ["kci:ART5", "openalex:W5"])
        self.assertFalse(any(k.startswith("title:") for k in dedup_keys(paper("kci:X", "t", ""))))

    def test_record_with_abstract_replaces_one_without(self):
        oa = oa_work("W7", "Same Title", "")
        rec = kci_record("ART000000007", "Same Title", "초록 있음.")
        d = Deduper()
        rep = collect(oa_client({"q": [oa]}), [("q", "씨앗")], 10, ("search",), d)
        kc = KciClient(FAKE_KEY, transport=FakeKci({("title", "q"): [rec]}), sleep=nosleep, pause=0)
        rep = collect(kc, [("q", "씨앗")], 10, ("title",), d, rep)
        self.assertEqual(len(rep.candidates), 1)
        c = rep.candidates[0]
        self.assertEqual((c.paper.paper_id, c.source, c.duplicates), ("kci:ART000000007", "KCI", ["openalex:W7"]))
        self.assertEqual(rep.replaced_for_abstract, 1)


class TestCollect(unittest.TestCase):
    """검색어마다 같은 수."""

    def counts(self, caps, quota):
        hits = {f"t{i}": [oa_work(f"W{i}x{j}", f"t{i}-{j}", "x") for j in range(c)] for i, c in enumerate(caps)}
        rep = collect(oa_client(hits), [(t, "씨앗") for t in hits], quota, ("search",), Deduper())
        return [sum(1 for c in rep.candidates if c.term == f"t{i}") for i in range(len(caps))]

    def test_table(self):
        self.assertEqual(self.counts([100, 100, 3], 31), [14, 14, 3])
        self.assertEqual(self.counts([5] * 7, 31), [5, 5, 5, 4, 4, 4, 4])
        self.assertEqual(self.counts([10, 10], 150), [10, 10])
        self.assertEqual(self.counts([0, 50, 50], 10), [0, 5, 5])
        self.assertEqual(self.counts([200, 200, 200], 100), [34, 33, 33])

    def test_duplicates_not_counted(self):
        same = [oa_work(f"W{i}", f"t{i}", "x") for i in range(10)]
        rep = collect(oa_client({"a": same, "b": same}), [("a", "씨앗"), ("b", "씨앗")], 6, ("search",), Deduper())
        self.assertEqual(len({c.paper.paper_id for c in rep.candidates}), 6)
        self.assertGreater(rep.duplicates_dropped, 0)

    def test_kci_uses_title_and_keyword_fields(self):
        t = [kci_record(f"ART1{i:08d}", f"t{i}", "초록.") for i in range(5)]
        k = [kci_record(f"ART2{i:08d}", f"k{i}", "초록.") for i in range(5)]
        c = KciClient(FAKE_KEY, transport=FakeKci({("title", "산문시"): t, ("keyword", "산문시"): k}), sleep=nosleep,
                      pause=0)
        rep = collect(c, [("산문시", "씨앗")], 6, ("title", "keyword"), Deduper())
        self.assertEqual(sorted(x.field for x in rep.candidates), ["keyword"] * 3 + ["title"] * 3)

    def test_failure_recorded_separately_from_zero(self):
        c = oa_client({"ok": [oa_work("W1", "t", "x")]}, fail_terms={"bad"})
        rep = collect(c, [("ok", "씨앗"), ("bad", "씨앗"), ("none", "씨앗")], 10, ("search",), Deduper())
        self.assertEqual(len(rep.candidates), 1)
        self.assertEqual([f.term for f in rep.failures], ["bad"])

    def test_second_round_excludes_cross_source_duplicate(self):
        d = Deduper()
        kc = KciClient(FAKE_KEY, transport=FakeKci({("title", "a"): [kci_record("ART000000001", "가", "초록.",
                                                                                   doi="10.1/x")]}),
                       sleep=nosleep, pause=0)
        rep = collect(kc, [("a", "씨앗")], 10, ("title",), d, round_no=1)
        rep = collect(oa_client({"b": [oa_work("W1", "Title", "abs", doi="https://doi.org/10.1/X")]}),
                      [("b", "재검색")], 10, ("search",), d, rep, round_no=2)
        self.assertEqual([c.paper.paper_id for c in rep.candidates], ["kci:ART000000001"])


class TestFilterQuotesOrigins(unittest.TestCase):
    def test_split_by_abstract(self):
        cs = [Candidate(paper("openalex:W1"), "OpenAlex", "a", "씨앗", "s"),
              Candidate(paper("openalex:W2", abstract=""), "OpenAlex", "a", "씨앗", "s"),
              Candidate(paper("kci:ART3", abstract=""), "KCI", "a", "씨앗", "t")]
        keep, missing = split_by_abstract(cs)
        self.assertEqual((len(keep), missing), (1, {"OpenAlex": 1, "KCI": 1}))

    def test_quote_check_original_or_english_only(self):
        p = Paper("kci:ART1", "KCI", "ART1", "t", abstracts={"original": "한국어 초록이다. 둘째다.",
                                                            "english": "English one. Two.",
                                                            "foreign": "Texte étranger. Deux."})
        ok, bad = check_quotes(["English one.", "Texte étranger.", "없음."], p)
        self.assertEqual((ok, [b["quote"] for b in bad]), (["English one."], ["Texte étranger.", "없음."]))

    def test_quote_length_rules(self):
        ab = "첫째 문장이다. 둘째 문장이다. 셋째 문장이다. 넷째 문장이다."
        p = Paper("openalex:W1", "OpenAlex", "W1", "t", abstracts={"original": ab})
        ok, bad = check_quotes([ab, "첫째 문장이다. 둘째 문장이다. 셋째 문장이다.", "첫째 문장이다. 둘째 문장이다."], p)
        self.assertEqual(ok, ["첫째 문장이다. 둘째 문장이다."])
        self.assertEqual([b["reason"] for b in bad], ["초록 전체", "두 문장 초과"])
        short = Paper("openalex:W2", "OpenAlex", "W2", "t", abstracts={"original": "한 문장 초록."})
        self.assertEqual(check_quotes(["한 문장 초록."], short)[1][0]["reason"], "초록 전체")

    def test_replaced_record_keeps_its_own_search(self):
        oa = oa_work("W8", "Same Title 8", "")
        rec = kci_record("ART000000008", "Same Title 8", "초록 있음.")
        d = Deduper()
        rep = collect(oa_client({"prose poem": [oa]}), [("prose poem", "씨앗")], 10, ("search",), d)
        kc = KciClient(FAKE_KEY, transport=FakeKci({("keyword", "산문시"): [rec]}), sleep=nosleep, pause=0)
        rep = collect(kc, [("산문시", "용어표")], 10, ("title", "keyword"), d, rep)
        c = rep.candidates[0]
        self.assertEqual((c.source, c.term, c.term_origin, c.field), ("KCI", "산문시", "용어표", "keyword"))
        self.assertEqual(c.also_found_by[0]["term"], "prose poem")
        self.assertEqual(c.also_found_by[0]["field"], "search")

    def test_term_origin_by_rule(self):
        memo = {"seeds_ko": ["산문시"], "seeds_en": ["Prose Poetry"]}
        tables = [{"entries": [{"term": "lyric", "aliases": ["poème en prose"]}]}]
        self.assertEqual(term_origin("prose  poetry", memo, tables), "씨앗")
        self.assertEqual(term_origin("Poème en prose", memo, tables), "용어표")
        self.assertEqual(term_origin("임베딩", memo, tables), "새로 씀")

    def test_query_word_and_count_rules(self):
        out = parse_s2_queries({"terms": [{"term": "dynamic time warping", "lang": "en"},
                                          {"term": "a b c d", "lang": "en"},
                                          *({"term": f"t{i}", "lang": "en"} for i in range(9)),
                                          {"term": "T0", "lang": "en"}]})
        self.assertIn("dynamic time warping", [t["term"] for t in out.terms])
        reasons = {d["term"]: d["reason"] for d in out.dropped}
        self.assertEqual(reasons["a b c d"], "3낱말 초과")
        self.assertEqual(reasons["T0"], "중복")
        self.assertEqual(sum(1 for t in out.terms if t["lang"] == "en"), 8)
        # 언어는 규칙이 글자로 정한다(LLM 표시 무시), 형식이 틀린 검색어는 그것만 뺀다
        out = parse_s2_queries({"terms": [{"term": "산문시", "lang": "en"}, {"term": "lyric", "lang": "kr"},
                                          {"term": 3}, 7, "임베딩"]})
        self.assertEqual(out.terms, [{"term": "산문시", "lang": "ko"}, {"term": "lyric", "lang": "en"},
                                     {"term": "임베딩", "lang": "ko"}])
        self.assertEqual([d["reason"] for d in out.dropped], ["형식 오류", "형식 오류"])
        with self.assertRaises(SlotOutputError):
            parse_s2_queries({"terms": "산문시"})            # 목록 자리에 문자열


class TestRecheck(unittest.TestCase):
    """재검색 새 용어."""

    def test_table(self):
        kws = [["Prose Poetry", "lyric", "한국어 교사(Korean language teacher)"],
               ["prose poetry", "산문시", "dynamic time warping"], ["Lyric", "시적 산문"]]
        got = new_terms(kws, ["산문시"], S)
        self.assertEqual([t for t, _ in got],
                         ["Prose Poetry", "lyric", "한국어 교사", "Korean language teacher", "dynamic time warping",
                          "시적 산문"])

    def test_split_and_word_limit(self):
        self.assertEqual(split_keyword("토픽 모델링(Topic Modeling)"), ["토픽 모델링", "Topic Modeling"])
        self.assertEqual(new_terms([["아주 긴 네 낱말 용어"]], [], S), [])
        self.assertEqual(new_terms([["토픽 모델링(Topic Modeling)"]], ["topic modeling"], S), [("토픽 모델링", "ko")])

    def test_per_language_cap(self):
        kws = [[f"en{i}" for i in range(12)] + [f"한{i}" for i in range(12)]]
        got = new_terms(kws, [], S)
        n = S.max_terms_per_lang
        self.assertEqual((sum(l == "en" for _, l in got), sum(l == "ko" for _, l in got)), (n, n))

    def test_detail_targets_score_order_and_cap(self):
        scored = [(Candidate(paper(f"kci:ART{i}", loaded=False), "KCI", "a", "씨앗", "t"), i % 4) for i in range(80)]
        scored.append((Candidate(paper("openalex:W1"), "OpenAlex", "a", "씨앗", "s"), 3))
        got = detail_targets(scored, S)
        self.assertEqual(len(got), 30)
        self.assertTrue(all(not c.paper.detail_loaded for c in got))
        self.assertEqual({dict((c.paper.paper_id, s) for c, s in scored)[c.paper.paper_id] for c in got}, {3, 2})


if __name__ == "__main__":
    unittest.main()
