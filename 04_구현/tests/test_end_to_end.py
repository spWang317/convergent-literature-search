"""가짜 소스와 가짜 LLM 출력으로 S2부터 결과 조립까지 규칙 부분이 끝까지 도는지."""
import json
import tempfile
import time
import unittest
from pathlib import Path

from litharness.config import Settings
from litharness.pool import (ANSWER, ASSEMBLE, BRANCHES, BRIDGE, CHECK, CRITERIA, METHOD, PREMISE, RESULT, RULE, S0,
                             S1, S3, S4, S5, S6, ST_EMPTY, ST_FAILED, ST_NA, ST_OK, ST_TIMEOUT, TARGET, DocumentPool,
                             default_time_limits)
from litharness.runlog import RunRecorder, scan_for_secrets
from litharness.runner import Runner
from litharness.s1_rules import seed_input_card, seed_memos
from litharness.sources.kci import KciClient
from litharness.sources.openalex import OpenAlexClient
from litharness.stages import DEFAULT_HANDLERS, Context, run_branch
from tests.helpers import CARD, FAKE_KEY, FakeKci, FakeLLM, FakeOpenAlex, h, kci_record, memos, nosleep, oa_work

TERMS = ("산문시", "prose poetry", "임베딩", "embedding", "문장 단위", "sentence unit")


def corpus(landing: str = ""):
    kci = {}
    for term in TERMS:
        recs = [kci_record(f"ART{h(term, i) % 10**9:09d}", f"{term} 연구 {i}",
                           f"이 논문은 {term}의 구조를 다룬다. 둘째 문장이다.",
                           eng_abstract=f"This paper studies {term}. Second.") for i in range(4)]
        recs.append(kci_record(f"ART9{h(term) % 10**8:08d}", f"{term} 초록 없음", ""))
        kci[("title", term)] = recs
        kci[("keyword", term)] = recs[:2]
    oa = {}
    for term in TERMS + ("method-term", "target_theory-term", "lyric form"):
        oa[term] = [oa_work(f"W{h(term, i) % 10**9}", f"{term} paper {i}",
                            f"We examine {term} in prose. Second sentence here.", keywords=["lyric form"],
                            landing=landing) for i in range(3)]
    return kci, oa


def make_ctx(llm=None, kci_fail=None, time_limits=None, recorder=None, card_extra=None, na=True, landing=""):
    kci_hits, oa_hits = corpus(landing)
    pool = DocumentPool(time_limits=time_limits)
    if recorder:
        recorder.attach(pool)
    raw = recorder.raw_dir if recorder else None
    clients = {"KCI": KciClient(FAKE_KEY, transport=FakeKci(kci_hits, fail_terms=kci_fail), raw_dir=raw,
                                sleep=nosleep, pause=0),
               "OpenAlex": OpenAlexClient(transport=FakeOpenAlex(oa_hits), raw_dir=raw, sleep=nosleep, pause=0)}
    seed_input_card(pool, {**CARD, "excluded_fields": ["한국 고전문학"], **(card_extra or {})})
    seed_memos(pool, memos(na_criteria=na))
    return Context(pool, llm or FakeLLM(), clients, Settings(), poll_sec=0.005)


def result_of(ctx):
    return ctx.pool.find(RESULT)[0].content


class TestEndToEnd(unittest.TestCase):
    def test_full_run(self):
        ctx = make_ctx()
        out = Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        self.assertTrue(out.finished, out)
        pool = ctx.pool
        for st in BRANCHES + (S3, S4, S5, S6, ASSEMBLE):
            self.assertTrue(pool.is_closed(st), st)
        self.assertEqual(pool.done_of(CRITERIA).content["status"], ST_NA)
        self.assertEqual(pool.done_of(S4).content["status"], ST_FAILED)
        m = pool.done_of(METHOD).content
        self.assertEqual((m["status"], m["allocation"]["quotas"]), (ST_OK, {"OpenAlex": 200, "KCI": 100}))
        self.assertEqual(pool.done_of(TARGET).content["allocation"]["quotas"], {"KCI": 200, "OpenAlex": 100})
        self.assertEqual(m["allocation"]["recheck_quotas"], {"OpenAlex": 100, "KCI": 50})
        self.assertGreater(m["counts"]["no_abstract"].get("KCI", 0), 0)
        self.assertEqual({t["origin"] for t in m["terms_used"]}, {"씨앗"})
        self.assertEqual(len(pool.find(CHECK)), len(pool.find("evidence·*")))
        r = result_of(ctx)
        self.assertTrue(r["items"]["1"])
        self.assertEqual(r["items"]["1"][0]["cites"][0], "2.1")          # key 인용이 번호로 바뀜
        self.assertEqual(r["items"]["6"][0]["text"], "판정 갈래 해당 없음: 탐색형 물음")
        texts8 = [s["text"] for s in r["items"]["8"]]
        self.assertIn("다루지 않은 분야: 한국 고전문학", texts8)
        self.assertFalse(any(t.startswith("S4") for t in texts8))          # 구현하지 않은 게재지 조사는 싣지 않음
        self.assertNotIn("9", r["items"])
        self.assertTrue(r["attribution"])
        self.assertIn("용어표", {t["origin"] for t in pool.done_of(BRIDGE).content["terms_used"]})
        self.assertIn("check", r["items"]["2"][0])

    def test_s3_starts_before_all_branches_done(self):
        def slow(ctx, stage):
            if stage == BRIDGE:
                time.sleep(0.3)
            run_branch(ctx, stage)
        ctx = make_ctx()
        Runner(ctx, {**DEFAULT_HANDLERS, BRIDGE: slow}, poll_sec=0.005).run(wall_limit_sec=30)
        bridge_done = ctx.pool.done_of(BRIDGE).created_at
        early = [d for d in ctx.pool.find(CHECK) if d.created_at < bridge_done]
        self.assertTrue(early)                                          # 근거가 올라오는 대로 판정
        self.assertEqual(ctx.pool.done_of(S3).content["status"], ST_OK)

    def test_tampered_quotes_dropped_and_recheck(self):
        ctx = make_ctx(FakeLLM(tamper=True))
        self.assertTrue(Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30).finished)
        m = ctx.pool.done_of(METHOD).content
        self.assertEqual((m["counts"]["evidence_posted"], m["status"]), (0, ST_EMPTY))
        self.assertEqual(len(m["dropped_quotes"]), m["counts"]["quotes_dropped"])
        self.assertTrue(m["recheck"]["done"])
        self.assertIn("재검색", {t["origin"] for t in m["terms_used"]})
        self.assertTrue(any("통과한 근거 0편" in s["text"] for s in result_of(ctx)["items"]["3"]))

    def test_recheck_kci_detail_capped(self):
        ctx = make_ctx(FakeLLM(tamper=True))
        ctx.settings.recheck_detail_max = 2
        Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        fake = ctx.clients["KCI"].caller.transport
        details = [u for u in fake.urls if "articleDetail" in u]
        # 갈래 넷(판정은 해당 없음)이 재검색하며 갈래마다 상세 조회 2번까지
        self.assertLessEqual(len(details), 2 * 4)
        self.assertGreater(len(details), 0)

    def test_s5_retry_and_final_mark(self):
        llm = FakeLLM(bad_first=True)
        ctx = make_ctx(llm)
        Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        answers = ctx.pool.find(ANSWER)
        self.assertEqual([a.content["final"] for a in answers], [False, True])
        self.assertEqual((llm.calls["s5_write"], answers[-1].content["violations"]), (2, []))

    def test_s5_violation_left_marked(self):
        ctx = make_ctx(FakeLLM(bad_always=True))
        Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        final = [a for a in ctx.pool.find(ANSWER) if a.content["final"]][-1].content
        bad = [s for s in final["items"]["3"] if s["text"] == "근거 없는 주장"][0]
        self.assertEqual(bad["flag"], "근거 없음")

    def test_s5_llm_failure_still_posts_rule_only_answer(self):
        ctx = make_ctx(FakeLLM(s5_raises=True))
        out = Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        self.assertTrue(out.finished)
        self.assertEqual(ctx.pool.done_of(S5).content["status"], ST_FAILED)
        r = result_of(ctx)
        self.assertEqual(r["items"]["6"][0]["text"], "판정 갈래 해당 없음: 탐색형 물음")
        self.assertTrue(any("S5 답 작성 실패" in s["text"] for s in r["items"]["8"]))
        self.assertEqual(ctx.pool.done_of(S6).content["status"], ST_OK)

    def test_s6_one_bad_sentence_only_that_fails(self):
        ctx = make_ctx(FakeLLM(s6_bad_nos={"2.1"}))
        Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        r = result_of(ctx)
        verdicts = {s["no"]: s.get("check", {}).get("verdict") for k in ("1", "2") for s in r["items"][k]}
        self.assertEqual(verdicts["2.1"], "판정 실패")
        self.assertEqual(verdicts["2.2"], "받쳐짐")
        self.assertTrue(any(s["text"] == "S6 판정 실패 문장 1개" for s in r["items"]["8"]))

    def test_relevance_bad_batch_only_that_batch(self):
        ctx = make_ctx(FakeLLM(relevance_bad_batches=1))
        Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        all_counts = [ctx.pool.done_of(b).content.get("counts", {}) for b in BRANCHES]
        bad = [c for c in all_counts if c.get("relevance_bad_items", 0) > 0]
        self.assertEqual(len(bad), 1)                       # 틀린 항목 하나만 버림
        self.assertGreater(bad[0]["relevance_missing"], 0)  # 그 묶음의 논문은 판정 실패로 셈
        self.assertFalse(any(ctx.pool.done_of(b).content["status"] == ST_FAILED for b in BRANCHES))

    def test_source_failure_recorded_not_zero(self):
        ctx = make_ctx(kci_fail={"산문시", "prose poetry"})
        Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        t = ctx.pool.done_of(TARGET).content
        self.assertIn(("KCI", "산문시"), {(f["source"], f["term"]) for f in t["lookup_failures"]})
        self.assertEqual(t["status"], ST_OK)
        self.assertTrue(any("KCI 조회 실패" in s["text"] for s in result_of(ctx)["items"]["8"]))

    def test_s3_llm_failure_becomes_judge_failed(self):
        ctx = make_ctx(FakeLLM(s3_raises=True))
        self.assertTrue(Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30).finished)
        c = ctx.pool.done_of(S3).content["counts"]
        self.assertEqual((c["judge_failed"], sum(c["passed_by_branch"].values())),
                         (len(ctx.pool.find("evidence·*")), 0))

    def test_branch_exception_posts_failed_done(self):
        def boom(ctx, stage):
            if stage == METHOD:
                raise RuntimeError(f"갈래 처리 오류 key={FAKE_KEY}")
            run_branch(ctx, stage)
        ctx = make_ctx()
        runner = Runner(ctx, {**DEFAULT_HANDLERS, METHOD: boom}, poll_sec=0.005)
        self.assertTrue(runner.run(wall_limit_sec=30).finished)
        d = ctx.pool.done_of(METHOD)
        self.assertEqual((d.content["status"], d.stage, d.meta["posted_by"]), (ST_FAILED, RULE, "runner"))
        self.assertNotIn(FAKE_KEY, d.content["error"])
        self.assertTrue(ctx.pool.is_closed(BRIDGE))

    def test_timeout_stops_late_work_and_runner_does_not_wait(self):
        def slow(ctx, stage):
            if stage == PREMISE:
                time.sleep(1.5)
            run_branch(ctx, stage)
        limits = {**default_time_limits(), **{b: 0.2 for b in BRANCHES}}
        ctx = make_ctx(time_limits=limits)
        t0 = time.time()
        out = Runner(ctx, {**DEFAULT_HANDLERS, PREMISE: slow}, poll_sec=0.005).run(wall_limit_sec=30)
        self.assertLess(time.time() - t0, 1.4)                         # 시간 초과한 스레드를 기다리지 않음
        self.assertTrue(out.finished)
        self.assertEqual(ctx.pool.done_of(PREMISE).content["status"], ST_TIMEOUT)
        n_calls = len(ctx.clients["KCI"].caller.transport.urls)
        time.sleep(1.6)
        self.assertEqual(ctx.pool.find("evidence·premise"), [])
        self.assertEqual(len(ctx.clients["KCI"].caller.transport.urls), n_calls)

    def test_s3_timeout_keeps_passed_counts(self):
        ctx = make_ctx()
        ctx.pool.time_limits[S3] = 0.05
        llm = ctx.llm
        orig = llm.s3_judge

        def slow_judge(req):
            if req.evidence["branch"] == BRIDGE:
                time.sleep(0.2)
            return orig(req)
        llm.s3_judge = slow_judge
        Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        s3 = ctx.pool.done_of(S3).content
        self.assertEqual(s3["status"], ST_TIMEOUT)
        self.assertGreater(s3["counts"]["passed_by_branch"][METHOD], 0)
        texts3 = [s["text"] for s in result_of(ctx)["items"]["3"]]
        self.assertFalse(any("통과한 근거 0편" in t for t in texts3))

    def test_s0_not_ok_stops(self):
        pool = DocumentPool()
        pool.post_done(S0, ST_FAILED, reason="필수 칸이 빔")
        runner = Runner(Context(pool, FakeLLM()), poll_sec=0.005)
        out = runner.run(wall_limit_sec=5)
        self.assertFalse(out.finished)
        self.assertEqual(runner.events[-1]["event"], "멈춤")

    def test_s1_handler_runs_when_not_seeded(self):
        pool = DocumentPool()
        seed_input_card(pool, CARD)
        kci_hits, oa_hits = corpus()
        ctx = Context(pool, FakeLLM(), {"OpenAlex": OpenAlexClient(transport=FakeOpenAlex(oa_hits), sleep=nosleep,
                                                                   pause=0)}, poll_sec=0.005)
        out = Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        self.assertTrue(out.finished)
        self.assertEqual(len(pool.find("memo·*")), 5)
        # KCI 연결이 없으므로 대상 이론 갈래의 KCI 몫은 OpenAlex로 넘어가고 "연결 안 된 소스"가 한 번 적힌다
        self.assertEqual(pool.done_of(TARGET).content["allocation"]["quotas"], {"OpenAlex": 300})
        texts8 = [s["text"] for s in result_of(ctx)["items"]["8"]]
        self.assertEqual(texts8.count("연결 안 된 소스: KCI"), 1)

    def test_no_korea_word_skips_kci_everywhere(self):
        # 대상·대상 분야·자료 칸에 한국을 가리키는 말이 없으면 다섯 갈래 모두 KCI를 찾지 않고, 8항에 한 번 적는다
        ctx = make_ctx(card_extra={"target": "단어의 색 연상", "target_field": "색채 심리학",
                                   "data_and_representation": "웹 이미지 검색 결과, 이미지의 색 분포"})
        out = Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        self.assertTrue(out.finished)
        for b in (METHOD, TARGET, BRIDGE, PREMISE):
            c = ctx.pool.done_of(b).content
            self.assertEqual((c["allocation"]["quotas"], c["skipped_sources"], c["unconnected_sources"]),
                             ({"OpenAlex": 300}, ["KCI"], []), b)
            self.assertNotIn("KCI", c["counts"]["calls"], b)
        texts8 = [s["text"] for s in result_of(ctx)["items"]["8"]]
        self.assertEqual([t for t in texts8 if t.startswith("찾지 않은 소스")],
                         ["찾지 않은 소스: KCI(대상, 대상 분야, 자료와 표현 칸에 한국·대한민국·Korea·국내·국어·국문 같은 말이 없음)"])

    def test_korea_word_in_target_keeps_kci(self):
        ctx = make_ctx(card_extra={"target": "한국 대법원 판례", "target_field": "법학",
                                   "data_and_representation": "판결문"})
        Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        c = ctx.pool.done_of(TARGET).content
        self.assertEqual((c["allocation"]["quotas"], c["skipped_sources"]), ({"KCI": 200, "OpenAlex": 100}, []))
        texts8 = [s["text"] for s in result_of(ctx)["items"]["8"]]
        self.assertFalse(any(t.startswith("찾지 않은 소스") for t in texts8))

    def run_s1_card(self, llm):
        pool = DocumentPool()
        seed_input_card(pool, {"target": "판소리 녹음", "target_field": "음악학", "data_and_representation": "음원",
                               "question": "q"})
        kci_hits, oa_hits = corpus()
        ctx = Context(pool, llm, {"KCI": KciClient(FAKE_KEY, transport=FakeKci(kci_hits), sleep=nosleep, pause=0),
                                  "OpenAlex": OpenAlexClient(transport=FakeOpenAlex(oa_hits), sleep=nosleep, pause=0)},
                      poll_sec=0.005)
        Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        return ctx

    def test_llm_source_judgment_when_no_marker(self):
        # 표시 말이 없으면 S1이 소스 판정을 한 번 부르고, 그 값이 다섯 갈래의 몫과 8항에 이어진다
        cases = (("예", None, {"KCI": 200, "OpenAlex": 100}, None),
                 ("아니오", None, {"OpenAlex": 300}, "찾지 않은 소스: KCI(한국 관련 물음이 아니라고 판정: 가짜 판정)"),
                 ("예", 2, {"OpenAlex": 200, "KCI": 100}, None))          # 두 번 다 형식 실패 → 예전처럼 보조
        for related, bad, want, line in cases:
            llm = FakeLLM(sources_related=related, sources_bad=bad or 0)
            ctx = self.run_s1_card(llm)
            self.assertEqual(llm.calls.get("s1_sources"), 2 if bad else 1, related)
            j = ctx.pool.done_of(S1).content["academy_judgment"]["KCI"]
            self.assertEqual(j["by"], "LLM 실패" if bad else "LLM")
            self.assertEqual(ctx.pool.done_of(TARGET).content["allocation"]["quotas"], want, (related, bad))
            texts8 = [s["text"] for s in result_of(ctx)["items"]["8"]]
            got = [t for t in texts8 if t.startswith("찾지 않은 소스")]
            self.assertEqual(got, [line] if line else [], (related, bad))
            if bad:
                self.assertEqual(len(ctx.pool.done_of(S1).content["slot_failures"]), 2)
                self.assertNotIn("slot_retries", ctx.pool.done_of(S1).content)
                self.assertEqual(texts8.count("KCI를 찾을지 판정하지 못해 보조 소스로 찾음"), 1)

    def test_marker_skips_llm_source_judgment(self):
        pool = DocumentPool()
        seed_input_card(pool, CARD)                                      # 대상 분야 "한국 현대문학"
        llm = FakeLLM()
        ctx = Context(pool, llm, {}, poll_sec=0.005)
        Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
        self.assertNotIn("s1_sources", llm.calls)
        self.assertEqual(pool.done_of(S1).content["academy_judgment"]["KCI"]["by"], "규칙")

    def test_run_folder_records_json_intact_and_no_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = RunRecorder(Path(tmp), config={"settings": Settings().as_dict(), "kci_api_key": FAKE_KEY},
                              secrets=[FAKE_KEY])
            ctx = make_ctx(recorder=rec, landing="http://www.riss.kr/thesis-view.asp?key=3664981")
            out = Runner(ctx, poll_sec=0.005).run(wall_limit_sec=30)
            bad = rec.finish(ctx.pool, {"finished": out.finished}, ctx.clients)
            self.assertEqual(bad, [])
            files = {p.name for p in rec.dir.iterdir()}
            for name in ("environment.json", "pool.jsonl", "input_card.json", "result.json", "pool_final.json",
                         "outcome.json", "source_calls.json", "raw"):
                self.assertIn(name, files)
            env = json.loads((rec.dir / "environment.json").read_text(encoding="utf-8"))
            self.assertNotIn("kci_api_key", env["config"])
            self.assertTrue(env["script_sha256"])
            lines = (rec.dir / "pool.jsonl").read_text(encoding="utf-8").splitlines()
            docs = [json.loads(x) for x in lines]                       # 모든 줄이 JSON으로 읽힘
            self.assertEqual(len(docs), len(ctx.pool.all()))
            self.assertIn("thesis-view.asp?key=3664981", "\n".join(lines))
            self.assertEqual(scan_for_secrets(rec.dir, [FAKE_KEY]), [])
            self.assertTrue(any(FAKE_KEY not in json.dumps(e) for e in ctx.clients["KCI"].caller.log))


if __name__ == "__main__":
    unittest.main()
