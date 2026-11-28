"""LLM 연결을 붙이며 정한 규칙: 답한다의 뜻, 다시 부르기(S1·검색어), 판정하지 못한 근거, 후보 상한과 재검색,
빈 결과 문장, 멈추는 시계와 중단 감지, 갈래 안 동시 호출, S3 동시 판정, 지시문의 금지어, 가짜 SDK로 끝까지."""
import json
import re
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from litharness import answer_rules as ar
from litharness import s1_rules
from litharness.benchmarks import check_run, load_doi_list
from litharness.config import Settings
from litharness.llm import schemas
from litharness.llm.anthropic_slots import PROMPT_DIR, AnthropicSlots, CostMeter, load_prompts
from litharness.llm.render import render
from litharness.llm_gate import LLMGate
from litharness.pool import (BRANCHES, BRIDGE, CHECK, CRITERIA, DONE, EVIDENCE, METHOD, PREMISE, RESULT, S1, S3,
                             ST_FAILED, ST_OK, ST_TIMEOUT, TARGET, DocumentPool, PoolError, default_time_limits)
from litharness.report import to_markdown, write_reports
from litharness.runlog import RunRecorder
from litharness.runner import Runner
from litharness.s1_rules import ANSWER_SCOPE, BOUNDARY, build_memo, run_s1, seed_input_card
from litharness.slots import SLOTS, ExtractionRequest, MemoDraft, RelevanceRequest, S1Request, S3Request
from litharness.sources import KciClient, OpenAlexClient
from litharness.sources.cache import CachingTransport, CallLedger
from litharness.stages import DEFAULT_HANDLERS, Context, run_branch
from tests.helpers import CARD, FAKE_KEY, FakeKci, FakeLLM, FakeOpenAlex, memos, nosleep
from tests.test_end_to_end import corpus, make_ctx, result_of

ROOT = Path(__file__).resolve().parents[1]


def run(ctx, handlers=None, **kw):
    return Runner(ctx, handlers, poll_sec=0.005, **kw).run(wall_limit_sec=30)


# 지시문·고정 문장·출력 예시에 나오면 안 되는 말: 개발 예시와 평가 물음 다섯의 대상·자료·방법·분야, 기준 문헌
FORBIDDEN = ("dynamic time warping", "시계열 군집", "trajectory clustering", "trajectory", "time series", "시계열",
             "군집", "cluster", "산문시", "초단편", "짧은 소설", "임베딩", "embedding", "궤적", "벡터열", "놀람값",
             "surprisal", "색 연상", "색채", "색 분포", "color", "colour", "웹 이미지", "소재", "모티프", "motif", "토픽",
             "topic", "비평", "문학", "literary", "literature", "장르", "genre", "서사", "narrative", "시인", "poem",
             "poetry", "prose", "fiction", "유형화", "유형론", "typology", "작품", "생성 시", "5,133", "4,623", "7,926",
             "2,636", "4,642", "Wang", "Physica", "Kinetic", "Resonant", "Information dynamics", "8722451", "132224")


class TestForbiddenWords(unittest.TestCase):
    def texts(self):
        out = {f"prompts/{p.name}": p.read_text(encoding="utf-8") for p in sorted(PROMPT_DIR.glob("*.md"))}
        out.update({f"ANSWER_SCOPE.{k}": v for k, v in ANSWER_SCOPE.items()})
        out.update({f"BOUNDARY.{k}": v for k, v in BOUNDARY.items()})
        out.update({f"SLOTS.{k}.example": json.dumps(v.example, ensure_ascii=False) for k, v in SLOTS.items()})
        out.update({f"schemas.{k}": json.dumps(getattr(schemas, k), ensure_ascii=False)
                    for k in dir(schemas) if k.isupper()})
        return out

    def test_no_dev_example_or_eval_words(self):
        texts = self.texts()
        self.assertEqual(len([k for k in texts if k.startswith("prompts/")]), 10)
        for name, text in texts.items():
            low = text.lower()
            for w in FORBIDDEN:
                self.assertNotIn(w.lower(), low, f"{name}: {w}")

    def test_example_term_is_far_field(self):
        q = (PROMPT_DIR / "s2_queries.md").read_text(encoding="utf-8")
        self.assertIn("coral reef bleaching", q)


class TestAnswerScope(unittest.TestCase):
    def test_memo_has_fixed_scope_for_every_branch(self):
        pool = DocumentPool()
        seed_input_card(pool, CARD)
        s1_rules.seed_memos(pool, memos())
        for b in BRANCHES:
            self.assertEqual(pool.find(f"memo·{b}")[0].content["answer_scope"], ANSWER_SCOPE[b])
        self.assertIn("대상이 멀다는 이유로 거르지 않는다", ANSWER_SCOPE[BRIDGE])
        self.assertIn(s1_rules.TARGET_OTHER_ACADEMIES, ANSWER_SCOPE[TARGET])

    def test_s3_input_drops_card_target_and_question(self):
        for b in BRANCHES:
            memo = build_memo({**CARD, "conditions": "조건"}, MemoDraft(
                b, question="" if b == PREMISE else "q", premises=["전제"] if b == PREMISE else []))
            body = json.loads(render("s3_judge", S3Request(memo, {"evidence_id": "e", "branch": b})))["위임메모"]
            self.assertEqual(body["answer_scope"], ANSWER_SCOPE[b])
            for k in ("target", "research_question", "target_field", "conditions"):
                self.assertNotIn(k, body, (b, k))
            self.assertEqual("data_and_representation" in body, b == METHOD, b)

    def test_relevance_extract_and_s1_see_scope(self):
        memo = build_memo(CARD, MemoDraft(BRIDGE, question="q"))
        for slot, req in (("s2_relevance", RelevanceRequest(BRIDGE, "q", [], memo)),
                          ("s2_extract", ExtractionRequest(BRIDGE, "q", [], {"paper_id": "p"}, memo))):
            self.assertEqual(json.loads(render(slot, req))["위임메모"]["answer_scope"], ANSWER_SCOPE[BRIDGE])
        s1 = json.loads(render("s1_split", S1Request(CARD)))
        self.assertEqual(s1["갈래별 답한다의 뜻(answer_scope)"], ANSWER_SCOPE)

    def test_scope_off_in_one_place(self):
        with mock.patch.dict(s1_rules.ANSWER_SCOPE, clear=True):
            memo = build_memo(CARD, MemoDraft(BRIDGE, question="q"))
            self.assertEqual(memo["answer_scope"], "")
            self.assertNotIn("answer_scope", json.loads(render("s2_relevance", RelevanceRequest(BRIDGE, "q", [], memo)))
                             ["위임메모"])
            self.assertNotIn("갈래별 답한다의 뜻(answer_scope)", json.loads(render("s1_split", S1Request(CARD))))


class TestS1Retry(unittest.TestCase):
    def ctx(self, llm):
        pool = DocumentPool()
        seed_input_card(pool, CARD)
        return Context(pool, llm)

    def test_second_call_rescues_empty_branch(self):
        class EmptyFirst(FakeLLM):
            def s1_split(self, req):
                out = super().s1_split(req)
                if self.calls["s1_split"] == 1:
                    out[BRIDGE] = {**out[BRIDGE], "question": ""}
                return out
        llm = EmptyFirst()
        ctx = self.ctx(llm)
        run_s1(ctx, S1)
        d = ctx.pool.done_of(S1)
        self.assertEqual((d.content["status"], len(ctx.pool.find("memo·*")), llm.calls["s1_split"]), (ST_OK, 5, 2))
        self.assertEqual(len(d.content["slot_retries"]), 1)
        self.assertEqual(len(d.meta["llm_calls"]), 2)

    def test_two_failures_post_failed_done_with_both_ids(self):
        class AlwaysEmpty(FakeLLM):
            def s1_split(self, req):
                out = super().s1_split(req)
                out[TARGET] = {**out[TARGET], "question": ""}
                return out
        llm = AlwaysEmpty()
        ctx = self.ctx(llm)
        run_s1(ctx, S1)
        d = ctx.pool.done_of(S1).content
        self.assertEqual((d["status"], llm.calls["s1_split"]), (ST_FAILED, 2))
        ids = [f["call_id"] for f in d["slot_failures"]]
        self.assertEqual((len(ids), len(set(ids))), (2, 2))
        self.assertEqual(ctx.pool.find("memo·*"), [])


class TestQueryRetry(unittest.TestCase):
    def test_format_failure_called_again(self):
        class BadFirst(FakeLLM):
            seen: set = set()

            def s2_queries(self, req):
                if req.branch not in self.seen:
                    self.seen = self.seen | {req.branch}
                    return {"terms": "검색어 목록이 아님"}
                return super().s2_queries(req)
        ctx = make_ctx(BadFirst(), na=False)
        run(ctx)
        for b in BRANCHES:
            d = ctx.pool.done_of(b).content
            self.assertNotEqual(d["status"], ST_FAILED, b)
            self.assertEqual(len(d["slot_retries"]), 1, b)

    def test_two_failures_fail_branch_with_both_attempts(self):
        class Bad(FakeLLM):
            def s2_queries(self, req):
                self._count("s2_queries")
                if req.branch == METHOD:
                    raise RuntimeError("down")
                return super().s2_queries(req)
        ctx = make_ctx(Bad())
        run(ctx)
        d = ctx.pool.done_of(METHOD).content
        self.assertEqual((d["status"], len(d["slot_failures"])), (ST_FAILED, 2))
        self.assertTrue(d["error"].startswith("검색어 만들기 실패"))

    def test_retries_setting_zero(self):
        class Bad(FakeLLM):
            def s2_queries(self, req):
                self._count("s2_queries")
                raise RuntimeError("down")
        ctx = make_ctx(Bad())
        ctx.settings = Settings(query_retries=0)
        run_branch(ctx, METHOD)
        self.assertEqual(len(ctx.pool.done_of(METHOD).content["slot_failures"]), 1)


class TestJudgeFailedCounted(unittest.TestCase):
    def test_judge_failures_are_not_zero_passed(self):
        ctx = make_ctx(FakeLLM(s3_raises=True))
        run(ctx)
        c = ctx.pool.done_of(S3).content["counts"]
        n = c["evidence_by_branch"][METHOD]
        self.assertGreater(n, 0)
        self.assertEqual(c["judge_failed_by_branch"][METHOD], n)
        r = result_of(ctx)
        texts3 = [s["text"] for s in r["items"]["3"]]
        self.assertIn(f"방법 갈래: 근거 {n}편 가운데 {n}편을 판정하지 못함(판정 실패)", texts3)
        for k in ("2", "3", "4", "5"):
            self.assertFalse(any("통과한 근거 0편" in s["text"] for s in r["items"][k]), k)

    def test_sentence_with_both_causes(self):
        pool = DocumentPool()
        d = pool.post_done(S3, ST_TIMEOUT, counts={"evidence_by_branch": {METHOD: 5},
                                                   "unchecked_by_branch": {METHOD: 2},
                                                   "judge_failed_by_branch": {METHOD: 1}})
        self.assertEqual(ar.unchecked_sentence(METHOD, d)["text"],
                         "방법 갈래: 근거 5편 가운데 3편을 판정하지 못함(판정 실패 1편, S3 시간 초과 2편)")


class TestCapsAndRecheck(unittest.TestCase):
    def test_defaults(self):
        s = Settings()
        self.assertEqual((s.branch_cap, s.recheck_cap, s.max_terms_per_lang, s.recheck_term_min_score,
                          s.query_retries), (300, 150, 5, 2, 1))

    def test_query_limit_sent_and_enforced(self):
        class Many(FakeLLM):
            limits: list = []

            def s2_queries(self, req):
                self.limits.append(req.max_per_lang)
                return {"terms": [{"term": f"word{i}"} for i in range(8)]}
        llm = Many()
        ctx = make_ctx(llm)
        run_branch(ctx, METHOD)
        d = ctx.pool.done_of(METHOD).content
        # 영어 다섯 개 + 한국어가 없어 한국어 씨앗 하나를 규칙이 보충
        self.assertEqual((llm.limits, len(d["terms_used"])), ([5], 6))
        self.assertEqual(d["terms_used"][-1]["origin"], "씨앗(보충)")
        self.assertEqual(sum(1 for t in d["terms_dropped"] if "5개 초과" in t["reason"]), 3)

    def test_recheck_round_has_own_cap(self):
        ctx = make_ctx(FakeLLM(tamper=True))
        ctx.settings = Settings(branch_cap=6, recheck_cap=3)
        run_branch(ctx, METHOD)
        d = ctx.pool.done_of(METHOD).content
        self.assertEqual(d["allocation"]["quotas"], {"OpenAlex": 4, "KCI": 2})
        self.assertEqual(d["allocation"]["recheck_quotas"], {"OpenAlex": 2, "KCI": 1})
        self.assertTrue(d["recheck"]["done"])
        self.assertLessEqual(sum(d["counts"]["candidates"].values()), 6 + 3)
        self.assertGreater(sum(d["counts"]["candidates"].values()), 6)

    def test_new_terms_only_from_score_two_or_more(self):
        def branch_done(min_score):
            ctx = make_ctx(FakeLLM(relevant_words=()))          # 모든 후보가 1점
            ctx.settings = Settings(recheck_term_min_score=min_score)
            run_branch(ctx, METHOD)
            return ctx.pool.done_of(METHOD).content["recheck"]
        self.assertTrue(branch_done(2)["impossible"])
        self.assertIn("lyric form", [t["term"] for t in branch_done(1)["new_terms"]])


class TestZeroSentence(unittest.TestCase):
    def done(self, **content):
        pool = DocumentPool()
        return pool.post_done(BRIDGE, ST_OK, **content)

    def test_failures_shown_and_only_succeeded_sources(self):
        d = self.done(terms_used=[{"term": "a"}, {"term": "b"}], allocation={"quotas": {"OpenAlex": 200, "KCI": 100}},
                      counts={"lookups_ok": {"OpenAlex": 0, "KCI": 3}},
                      lookup_failures=[{"source": "OpenAlex", "term": "a"}, {"source": "OpenAlex", "term": "b"}])
        self.assertEqual(ar.zero_sentence("다리 갈래 같은 대상", d, None)["text"],
                         "다리 갈래 같은 대상: 검색어 2개(a, b), KCI(OpenAlex 조회 실패 2건), 통과한 근거 0편")
        with mock.patch.object(ar, "ZERO_SENTENCE_SHOWS_FAILURES", False):
            self.assertEqual(ar.zero_sentence("x", d, None)["text"],
                             "x: 검색어 2개(a, b), OpenAlex와 KCI, 통과한 근거 0편")

    def test_all_failed(self):
        d = self.done(terms_used=[{"term": "a"}], allocation={"quotas": {"OpenAlex": 200, "KCI": 100}},
                      counts={"lookups_ok": {}}, lookup_failures=[{"source": "KCI"}, {"source": "OpenAlex"}])
        self.assertIn("조회에 성공한 소스 없음(KCI 조회 실패 1건, OpenAlex 조회 실패 1건)",
                      ar.zero_sentence("x", d, None)["text"])

    def test_no_search_info(self):
        self.assertEqual(ar.zero_sentence("x", None, None)["text"], "x: 검색 정보 없음, 통과한 근거 0편")

    def test_timed_out_branch_keeps_search_info(self):
        class SlowMethod(FakeLLM):
            def s2_relevance(self, req):
                if req.branch == METHOD:
                    time.sleep(0.5)
                return super().s2_relevance(req)
        ctx = make_ctx(SlowMethod())
        ctx.pool.time_limits[METHOD] = 0.15
        run(ctx)
        d = ctx.pool.done_of(METHOD).content
        self.assertEqual(d["status"], ST_TIMEOUT)
        self.assertTrue(d["terms_used"])
        text = next(s["text"] for s in result_of(ctx)["items"]["3"] if s["text"].startswith("방법 갈래"))
        self.assertIn(f"검색어 {len(d['terms_used'])}개(", text)
        self.assertIn("OpenAlex와 KCI", text)
        self.assertNotIn("검색 정보 없음", text)


class TestClocks(unittest.TestCase):
    def test_timer_uses_monotonic_by_default(self):
        self.assertIs(DocumentPool().timer_clock, time.monotonic)
        fake = lambda: 1.0  # noqa: E731
        self.assertIs(DocumentPool(clock=fake).timer_clock, fake)

    def test_wall_jump_does_not_time_out_but_monotonic_does(self):
        wall, mono = {"t": 0.0}, {"t": 0.0}
        p = DocumentPool(clock=lambda: wall["t"], timer_clock=lambda: mono["t"])
        seed_input_card(p, CARD)
        s1_rules.seed_memos(p, memos())
        wall["t"] += 10_000
        self.assertEqual(p.enforce_timeouts(), [])
        mono["t"] += 600.5
        self.assertTrue({METHOD, TARGET, PREMISE} <= {d.tag for d in p.enforce_timeouts()})

    def test_suspension_detected_and_marked_invalid(self):
        offset = {"s": 0.0}

        def s1_sleeps(ctx, stage):
            offset["s"] += 1000.0                       # 벽시계만 1,000초 건너뜀(잠자기)
            time.sleep(0.05)
            run_s1(ctx, stage)
        ctx = make_ctx()
        pool = DocumentPool()
        seed_input_card(pool, CARD)
        ctx.pool = pool
        out = Runner(ctx, {**DEFAULT_HANDLERS, S1: s1_sleeps}, poll_sec=0.005,
                     wall_clock=lambda: time.time() + offset["s"]).run(wall_limit_sec=30)
        self.assertTrue(out.finished)
        self.assertGreaterEqual(out.suspended_sec, 1000)
        self.assertFalse(out.valid)
        self.assertTrue(any(e["event"] == "프로세스 중단" for e in out.events))
        self.assertFalse([d for d in pool.find(DONE) if d.content["status"] == ST_TIMEOUT])
        self.assertIn("무효 실행", to_markdown(result_of(ctx), CARD, "r", out.as_dict()))

    def test_normal_run_valid(self):
        out = run(make_ctx())
        self.assertTrue(out.valid)
        self.assertEqual(out.suspended_sec, 0.0)


class TestBranchConcurrency(unittest.TestCase):
    def test_parallel_extraction_faster_same_order(self):
        class Slow(FakeLLM):
            def __init__(self):
                super().__init__()
                self.active = self.peak = 0
                self.lock = threading.Lock()

            def s2_extract(self, req):
                with self.lock:
                    self.active += 1
                    self.peak = max(self.peak, self.active)
                time.sleep(0.05)
                with self.lock:
                    self.active -= 1
                return super().s2_extract(req)

        def one(workers):
            llm = Slow()
            ctx = make_ctx(llm)
            ctx.settings = Settings(branch_workers=workers)
            ctx.gate = LLMGate(max_concurrent=8)
            t0 = time.monotonic()
            run_branch(ctx, METHOD)
            ids = [d.content["paper_id"] for d in ctx.pool.find("evidence·method")]
            return time.monotonic() - t0, ids, llm.peak, [d.doc_id for d in ctx.pool.find("evidence·method")]
        t1, ids1, peak1, docs1 = one(1)
        t4, ids4, peak4, docs4 = one(4)
        self.assertGreater(len(ids1), 8)
        self.assertEqual((ids1, docs1), (ids4, docs4))     # 올린 순서와 문서 ID가 같다
        self.assertEqual(peak1, 1)
        self.assertGreater(peak4, 1)
        self.assertLess(t4, t1)


class TestS3Parallel(unittest.TestCase):
    def test_same_result_as_serial_and_concurrent(self):
        class SlowS3(FakeLLM):
            def s3_judge(self, req):
                time.sleep(0.03)
                return super().s3_judge(req)
        llm = SlowS3()
        ctx = make_ctx(llm)
        ctx.gate = LLMGate(max_concurrent=4)
        self.assertTrue(run(ctx).finished)
        evs = ctx.pool.find("evidence·*")
        self.assertEqual(sorted(c.content["evidence_id"] for c in ctx.pool.find(CHECK)), sorted(e.doc_id for e in evs))
        self.assertEqual(llm.calls["s3_judge"], len(evs))              # 근거마다 한 번
        self.assertGreater(ctx.gate.peak_concurrent, 1)

    def test_unexpected_error_fails_s3_without_recalling(self):
        ctx = make_ctx()
        orig = ctx.pool.post

        def post(kind, stage, *a, **kw):
            if kind == CHECK:
                raise PoolError("문서 풀 오류")
            return orig(kind, stage, *a, **kw)
        ctx.pool.post = post
        out = run(ctx)
        self.assertTrue(out.finished)
        d = ctx.pool.done_of(S3).content
        self.assertEqual(d["status"], ST_FAILED)
        self.assertIn("PoolError", d["error"])
        self.assertLessEqual(ctx.llm.calls["s3_judge"], len(ctx.pool.find("evidence·*")))


class FakeSDK:
    """messages.create의 가짜. 지시문으로 자리를 알아내고 입력 JSON에서 형식에 맞는 출력을 만든다."""

    def __init__(self):
        self.by_prompt = {v: k for k, v in load_prompts().items()}
        self.requests = []
        self._lock = threading.Lock()

    def create(self, **kw):
        with self._lock:
            self.requests.append(kw)
        slot = self.by_prompt[kw["system"]]
        d = json.loads(kw["messages"][0]["content"])
        out = getattr(self, slot)(d)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(out, ensure_ascii=False))],
                               model="claude-haiku-5-5", stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=100))

    def count_tokens(self, **kw):
        return SimpleNamespace(input_tokens=1000)

    @staticmethod
    def s1_split(d):
        out = {b: {"question": f"{b} 질문", "premises": [], "seeds_ko": ["산문시"], "seeds_en": ["prose poetry"],
                   "field_natures": ["인문"], "not_applicable": ""} for b in BRANCHES}
        out[PREMISE].update(question="", premises=["전제 하나"], seeds_ko=["임베딩"], seeds_en=["embedding"])
        return out

    @staticmethod
    def s2_queries(d):
        m = d["위임메모"]
        return {"terms": [{"term": s} for s in m.get("seeds_ko", []) + m.get("seeds_en", [])]}

    @staticmethod
    def s2_relevance(d):
        return {"scores": [{"paper_id": p["paper_id"], "score": 3,
                            "proximity": "같은 대상" if d["갈래"] == BRIDGE else ""} for p in d["논문 묶음"]]}

    @staticmethod
    def s2_extract(d):
        ab = next(iter(d["논문"]["abstracts"].values()))
        first = re.split(r"(?<=[.다])\s+", ab.strip())[0]
        return {"has_evidence": True, "quotes": [first], "paraphrase": "요지",
                "premise_numbers": [1] if d["갈래"] == PREMISE else []}

    @staticmethod
    def s2_terms(d):
        return {"entries": [{"term": f"{d['갈래']}-term", "aliases": [], "paper_ids": [d["논문들"][0]["paper_id"]]}]}

    @staticmethod
    def s3_judge(d):
        return {"paraphrase_supported": "예", "answers_question": "예", "reasons": "가짜"}

    @staticmethod
    def s5_write(d):
        items = {k: [] for k in "1234567"}
        where = {"target_theory": "2", "method": "3", "bridge": "4", "premise": "5", "criteria": "6"}
        for i, e in enumerate(d["통과한 근거"]):
            if e["branch"] in where:
                items[where[e["branch"]]].append({"key": f"k{i}", "text": e["paraphrase"], "cites": [e["evidence_id"]]})
        first = next((s["key"] for k in "23456" for s in items[k]), None)
        items["1"].append({"text": "조건이 맞으면 된다", "cites": [first] if first else []})
        items["7"].append({"text": "정할 것"})
        return {"items": items}

    @staticmethod
    def s5_revise(d):
        return {"revised": [{"no": s["no"], "text": s["text"], "cites": s["cites"]} for s in d["고칠 문장"]]}

    @staticmethod
    def s6_check(d):
        return {"verdict": "따라 나옴" if d["문장"]["item"] == "1" else "받쳐짐", "reason": "가짜"}


class TestEndToEndWithFakeSDK(unittest.TestCase):
    LLM_KEY = "sk-ant-FAKE-0000"

    def test_full_run_offline(self):
        kci_hits, oa_hits = corpus()
        sdk = FakeSDK()
        with tempfile.TemporaryDirectory() as td:
            rec = RunRecorder(Path(td) / "runs", {"llm": "fake"}, secrets=[FAKE_KEY, self.LLM_KEY], run_id="r")
            ledger = CallLedger(Path(td) / "ledger.json", {"KCI": 400, "OpenAlex": 300})
            kt = CachingTransport("KCI", Path(td) / "cache", ledger, [FAKE_KEY], inner=FakeKci(kci_hits))
            ot = CachingTransport("OpenAlex", Path(td) / "cache", ledger, [], inner=FakeOpenAlex(oa_hits))
            clients = {"KCI": KciClient(FAKE_KEY, transport=kt, raw_dir=rec.raw_dir, sleep=nosleep, pause=0),
                       "OpenAlex": OpenAlexClient(transport=ot, raw_dir=rec.raw_dir, sleep=nosleep, pause=0)}
            meter = CostMeter(10.0, on_entry=lambda e: rec._append_line("llm_requests.jsonl", e))
            llm = AnthropicSlots(SimpleNamespace(messages=sdk), meter, secrets=[self.LLM_KEY])
            pool = DocumentPool()
            ctx = Context(pool, llm, clients, poll_sec=0.005,
                          gate=LLMGate(max_concurrent=8, secrets=[FAKE_KEY, self.LLM_KEY]))
            rec.attach(pool, ctx.usage)
            seed_input_card(pool, CARD)
            out = Runner(ctx, poll_sec=0.005).run(wall_limit_sec=60)
            self.assertTrue(out.finished, out.errors)
            outcome = out.as_dict()
            self.assertEqual(rec.finish(pool, outcome, clients, ctx.usage), [])
            summary = write_reports(rec.dir, CARD, list(meter.entries), {}, outcome, redact=rec._text)
            md = (rec.dir / "결과.md").read_text(encoding="utf-8")
            for k in range(1, 9):
                self.assertIn(f"## {k}.", md)
            self.assertTrue(pool.find(RESULT))
            self.assertEqual(summary["llm_total"]["requests"], len(sdk.requests))
            self.assertIn("S6", summary["llm_by_stage"])
            self.assertTrue(summary["valid"])
            self.assertTrue(all(r["max_tokens"] and r["timeout"] for r in sdk.requests))
            self.assertEqual(len((rec.dir / "llm_requests.jsonl").read_text().splitlines()), len(sdk.requests))
            self.assertTrue(all(json.loads(x)["ids"] is not None
                                for x in (rec.dir / "llm_requests.jsonl").read_text().splitlines()))
            env = json.loads((rec.dir / "environment.json").read_text(encoding="utf-8"))
            # 하네스 지시문 9개(갈래 없는 판의 지시문은 prompts/baseline/ 아래에 따로 있어 함께 해시된다)
            self.assertEqual(len([k for k in env["prompt_sha256"] if "/baseline/" not in k]), 10)
            for p in Path(td).rglob("*"):
                if p.is_file():
                    self.assertNotIn(FAKE_KEY.encode(), p.read_bytes())
                    self.assertNotIn(self.LLM_KEY.encode(), p.read_bytes())


class TestResultRevision(unittest.TestCase):
    """한 번 실제로 돌린 뒤 고친 결과 구성: 대상 이름 검색어, 항 구성, 경고, 부록."""

    def test_s1_target_terms_parsed_and_copied(self):
        from litharness.slots import parse_s1_split
        out = {m["branch"]: {**m, "premises": m.get("premises", []), "seeds_ko": m["seeds_ko"],
                             "seeds_en": m["seeds_en"], "not_applicable": m.get("not_applicable", "")}
               for m in memos()}
        out["target_terms"] = {"ko": " 연안  산호초 ", "en": "coastal coral reef"}
        drafts = parse_s1_split(out)
        memo = build_memo(CARD, drafts[BRIDGE])
        self.assertEqual(memo["target_terms"], {"ko": "연안 산호초", "en": "coastal coral reef"})
        self.assertIn("target_terms", schemas.S1_SPLIT["properties"])
        self.assertEqual(parse_s1_split({k: v for k, v in out.items() if k != "target_terms"})[METHOD].target_terms, {})

    def test_fixed_target_terms_and_language_fill(self):
        from litharness.s2_rules import complete_terms
        memo = {"target_terms": {"ko": "산문시", "en": "lyric form"}, "seeds_ko": ["씨앗"], "seeds_en": ["seed"]}
        llm_terms = [{"term": "산문시", "lang": "ko", "origin": "씨앗"}, {"term": "다른 말", "lang": "ko", "origin": "새로 씀"}]
        got, dropped = complete_terms(TARGET, memo, llm_terms, 3)
        self.assertEqual([(t["term"], t["origin"]) for t in got],
                         [("산문시", "고정"), ("lyric form", "고정"), ("다른 말", "새로 씀")])
        got, _ = complete_terms(METHOD, memo, llm_terms, 3)          # 방법 갈래는 고정 없이, 영어 씨앗 보충
        self.assertEqual([(t["term"], t["origin"]) for t in got],
                         [("산문시", "씨앗"), ("다른 말", "새로 씀"), ("seed", "씨앗(보충)")])
        got, dropped = complete_terms(BRIDGE, {"target_terms": {"en": "a b c d"}}, [], 3)
        self.assertEqual((got, dropped[0]["reason"]), ([], "3낱말 초과(고정)"))

    def test_fixed_terms_in_branch_run_outside_cap(self):
        class Fixed(FakeLLM):
            def s2_queries(self, req):
                return {"terms": [{"term": f"w{i}"} for i in range(5)]}
        llm = Fixed()
        ctx = make_ctx(llm)
        pool = DocumentPool()
        seed_input_card(pool, CARD)
        ms = memos()
        for m in ms:
            m["target_terms"] = {"ko": "산문시", "en": "lyric form"}
        s1_rules.seed_memos(pool, ms)
        ctx.pool = pool
        run_branch(ctx, TARGET)
        run_branch(ctx, METHOD)
        t, m = pool.done_of(TARGET).content, pool.done_of(METHOD).content
        self.assertEqual([x["term"] for x in t["terms_used"][:2]], ["산문시", "lyric form"])
        self.assertEqual(len(t["terms_used"]), 7)                     # 고정 2개는 언어별 상한(5) 밖
        self.assertEqual({x["term"] for x in t["fixed_terms"]}, {"산문시", "lyric form"})
        self.assertGreater(sum(x["candidates"] for x in t["fixed_terms"]), 0)
        self.assertFalse([x for x in m["terms_used"] if x["origin"] == "고정"])

    def test_premise_evidence_carries_s3_reasons_into_s5(self):
        class Capture(FakeLLM):
            seen: list = []

            def s5_write(self, req):
                self.seen.extend(req.passed_evidence)
                return super().s5_write(req)
        llm = Capture()
        run(make_ctx(llm))
        prem = [e for e in llm.seen if e["branch"] == PREMISE]
        self.assertTrue(prem and all(e["s3_reasons"] == "가짜 판정" for e in prem))
        self.assertFalse([e for e in llm.seen if e["branch"] != PREMISE and "s3_reasons" in e])
        from litharness.llm.render import evidence_view
        self.assertEqual(evidence_view(prem[0])["s3_reasons"], "가짜 판정")

    def test_result_layout_appendix_and_warnings(self):
        class Wordy(FakeLLM):
            def s5_write(self, req):
                out = super().s5_write(req)
                out["items"]["1"] += [{"text": f"추가 {i}", "cites": out["items"]["1"][0]["cites"]} for i in range(6)]
                out["items"]["7"].append({"text": "ev-method-001과 zz9를 볼 것"})
                # 방법 근거 하나만 인용해 나머지 통과 근거를 부록으로 보낸다
                m = out["items"]["3"]
                out["items"]["3"] = m[:1]
                return out
        ctx = make_ctx(Wordy())
        run(ctx)
        r = result_of(ctx)
        self.assertEqual([k for k in r["items"]], ["1", "2", "3", "4", "5", "6", "7", "8"])   # 게재지 항 없음
        self.assertTrue(r["items"]["4"][0]["rule"] and r["items"]["4"][0]["text"].startswith("다리 갈래: 검색어"))
        self.assertTrue(r["items"]["5"][0]["text"].startswith("전제 1: "))
        self.assertIn(METHOD, r["unused_passed"])
        md = to_markdown(r, CARD, "r")
        self.assertNotIn("## 9.", md)
        self.assertIn("## 통과했지만 답에 인용하지 않은 근거", md)
        self.assertIn("### 방법", md)
        d5 = ctx.pool.done_of(S3.replace("3", "5")).content
        self.assertIn({"item": "1", "sentences": 7, "limit": 5}, d5["counts"]["over_limit"])
        self.assertEqual(d5["counts"]["leftover_symbols"], 2)
        self.assertTrue(any("남은 내부 기호" in w for w in d5["warnings"]))

    def test_s5_ceiling(self):
        from litharness.llm.anthropic_slots import SLOT_CONFIG
        self.assertEqual(SLOT_CONFIG["s5_write"][1], 32000)


class TestFinalRevision(unittest.TestCase):
    """평가 전 마지막 수정: 다른 갈래로 옮기기, 1항 판정 입력, 걸린 문장 고쳐 쓰기·빼기, S6 모델, 내부 기호."""

    class Mover(FakeLLM):
        """대상 이론 근거를 모두 "아니오, 다른 갈래(to)에 답함"으로 판정한다."""

        def __init__(self, to=BRIDGE, **kw):
            super().__init__(**kw)
            self.to, self.requests = to, []

        def s3_judge(self, req):
            self.requests.append(req)
            out = super().s3_judge(req)
            if req.evidence["branch"] == TARGET:
                out = {**out, "answers_question": "아니오", "other_branch": self.to, "other_proximity": "먼 대상",
                       "other_premise_numbers": [2]}
            return out

    @staticmethod
    def ctx_with_distinct_bridge(llm):
        """다리 갈래가 대상 이론과 다른 논문을 찾도록 씨앗을 바꾼 실행."""
        ctx = make_ctx(llm)
        pool = DocumentPool()
        seed_input_card(pool, CARD)
        ms = memos(na_criteria=True)
        for m in ms:
            if m["branch"] == BRIDGE:
                m["seeds_ko"], m["seeds_en"] = [], ["lyric form"]
        s1_rules.seed_memos(pool, ms)
        ctx.pool = pool
        return ctx

    def test_evidence_moved_once_and_counted(self):
        llm = self.Mover()
        ctx = self.ctx_with_distinct_bridge(llm)
        run(ctx)
        pool = ctx.pool
        target_checks = [d.content for d in pool.find(CHECK) if d.content["branch"] == TARGET]
        moved_checks = [c for c in target_checks if c.get("moved_to")]
        self.assertTrue(moved_checks)
        for c in target_checks:            # 옮기지 않은 것은 같은 논문이 다리 갈래에 이미 있던 것
            if not c.get("moved_to"):
                pid = pool.get(c["evidence_id"]).content["paper_id"]
                self.assertTrue(any(d.content["paper_id"] == pid and not d.content.get("moved_from")
                                    for d in pool.find("evidence·bridge")))
        chk = moved_checks[0]
        src = chk["evidence_id"]
        self.assertEqual(chk["moved_to"]["branch"], BRIDGE)
        moved = pool.get(chk["moved_to"]["evidence_id"])
        self.assertEqual((moved.tag, moved.stage, moved.content["moved_from"]),
                         (BRIDGE, S3, {"branch": TARGET, "evidence_id": src}))
        self.assertEqual(moved.content["proximity"], "먼 대상")
        # 옮긴 근거는 다리 기준으로 한 번 더 판정되고, 다시 옮기지 않는다(다른 갈래를 보내지 않음)
        reqs = [r for r in llm.requests if r.evidence["evidence_id"] == moved.doc_id]
        self.assertEqual(len(reqs), 1)
        self.assertEqual((reqs[0].memo["branch"], reqs[0].other_memos), (BRIDGE, {}))
        self.assertEqual(len(pool.find(CHECK)), len(pool.find("evidence·*")))
        c = pool.done_of(S3).content["counts"]
        n = len(moved_checks)
        self.assertEqual((c["moved_out_by_branch"], c["moved_in_by_branch"]), ({TARGET: n}, {BRIDGE: n}))
        n_bridge = sum(1 for d in pool.find(CHECK) if d.content["branch"] == BRIDGE and d.content["passed"])
        self.assertEqual(c["passed_by_branch"][BRIDGE], n_bridge)
        self.assertEqual(c["passed_by_proximity"]["먼 대상"], n)
        line = result_of(ctx)["items"]["4"][0]["text"]
        self.assertTrue(line.endswith(f"통과한 근거 {n_bridge}편"), line)
        self.assertIn(moved.doc_id, [e for s in result_of(ctx)["items"]["4"] for e in s.get("cites", [])])

    def test_s3_sees_other_branches_but_not_na(self):
        llm = self.Mover()
        run(make_ctx(llm))
        first = next(r for r in llm.requests if r.evidence["branch"] == METHOD)
        self.assertEqual(set(first.other_memos), {TARGET, BRIDGE, PREMISE})     # 판정 갈래는 해당 없음
        self.assertIn("target", first.other_memos[BRIDGE])
        self.assertIn("answer_scope", first.other_memos[TARGET])

    def test_not_moved_when_same_paper_already_there(self):
        from litharness.stages import _move_target
        pool = DocumentPool()
        pool.post(EVIDENCE, BRIDGE, {"paper_id": "P"}, tag=BRIDGE)
        ev = pool.post(EVIDENCE, TARGET, {"paper_id": "P"}, tag=TARGET)
        out = SimpleNamespace(other_branch=BRIDGE)
        self.assertEqual(_move_target(pool, ev, {"paraphrase_supported": "예"}, out), "")
        ev2 = pool.post(EVIDENCE, TARGET, {"paper_id": "Q"}, tag=TARGET)
        self.assertEqual(_move_target(pool, ev2, {"paraphrase_supported": "예"}, out), BRIDGE)
        self.assertEqual(_move_target(pool, ev2, {"paraphrase_supported": "아니오"}, out), "")

    def test_moved_to_premise_keeps_numbers(self):
        llm = self.Mover(to=PREMISE)
        ctx = make_ctx(llm)
        run(ctx)
        moved = [d for d in ctx.pool.find("evidence·premise") if d.content.get("moved_from")]
        self.assertTrue(moved)
        self.assertTrue(all(d.content["premise_numbers"] == [2] for d in moved))

    def test_other_branch_ignored_unless_no_and_allowed(self):
        from litharness.slots import parse_s3_judge
        req = S3Request({}, {"branch": TARGET}, {BRIDGE: {}, PREMISE: {"premises": [{"no": 1}, {"no": 2}]}})
        base = {"paraphrase_supported": "예", "reasons": ""}
        self.assertEqual(parse_s3_judge({**base, "answers_question": "예", "other_branch": BRIDGE}, req).other_branch, "")
        self.assertEqual(parse_s3_judge({**base, "answers_question": "아니오", "other_branch": METHOD}, req)
                         .other_branch, "")
        out = parse_s3_judge({**base, "answers_question": "아니오", "other_branch": PREMISE,
                              "other_premise_numbers": [5]}, req)
        self.assertEqual(out.other_branch, "")                     # 없는 전제 번호면 옮기지 않음

    def test_item1_judged_with_cited_sentences_and_their_quotes(self):
        class Capture(FakeLLM):
            reqs: list = []

            def s6_check(self, req):
                self.reqs.append(req)
                return super().s6_check(req)
        llm = Capture()
        run(make_ctx(llm))
        r1 = next(r for r in llm.reqs if r.sentence["item"] == "1")
        cited = [x for x in r1.supports if x["no"] == "2.1"][0]
        self.assertTrue(cited["quotes"])

    def test_flagged_sentence_revised_then_kept(self):
        llm = FakeLLM(s6_partial_nos={"3.1"})
        ctx = make_ctx(llm)
        run(ctx)
        s = next(x for x in result_of(ctx)["items"]["3"] if x["no"] == "3.1")
        self.assertTrue(s["text"].endswith("(고침)") and s["revised"])
        self.assertEqual(s["check"]["verdict"], "받쳐짐")
        c = ctx.pool.done_of("S6").content["counts"]
        self.assertEqual((c["flagged_first"], c["revised"], c["dropped"], llm.calls["s5_revise"]), (1, 1, 0, 1))

    def test_still_flagged_sentence_dropped_and_item1_cleaned(self):
        class OnlyCites21(FakeLLM):
            def s5_write(self, req):
                out = super().s5_write(req)
                out["items"]["1"] = [{"text": "그 구분이 있다.", "cites": [out["items"]["2"][0]["key"]]},
                                     {"text": "방법도 있다.", "cites": [out["items"]["2"][0]["key"],
                                                                      out["items"]["3"][0]["key"]]}]
                return out
        llm = OnlyCites21(s6_partial_nos={"2.1"}, s6_partial_always=True)
        ctx = make_ctx(llm)
        run(ctx)
        r = result_of(ctx)
        self.assertNotIn("2.1", [x["no"] for x in r["items"]["2"]])
        self.assertEqual([x["no"] for x in r["items"]["1"]], ["1.2"])     # 1.1은 인용이 다 없어져 빠짐
        self.assertEqual(r["items"]["1"][0]["cites"], ["3.1"])
        self.assertEqual({d["no"] for d in r["dropped_sentences"]}, {"2.1", "1.1"})
        self.assertIn("확인에서 빠진 문장 2개", [x["text"] for x in r["items"]["8"]])
        md = to_markdown(r, CARD, "r")
        dropped_text = next(d["text"] for d in r["dropped_sentences"] if d["no"] == "2.1")
        self.assertNotIn(dropped_text, md.split("## 인용된 근거")[0])
        self.assertEqual(llm.calls["s5_revise"], 1)                        # 고쳐 쓰기는 한 번

    def test_revise_empty_text_drops_without_recheck(self):
        llm = FakeLLM(s6_partial_nos={"3.1"}, revise_drop_nos={"3.1"})
        ctx = make_ctx(llm)
        run(ctx)
        d = ctx.pool.done_of("S6").content["counts"]
        self.assertEqual((d["revised"], d["dropped"]), (0, 1))

    def test_stage_names_and_ids_are_violations(self):
        items = {"5": [{"no": "5.6", "rule": False, "text": "전제 2는 ev-premise-003이 반박 방향이라고 S3가 판정했다."},
                       {"no": "5.7", "rule": False, "text": "S35 모형과 HS3를 비교했다."}],
                 "5x": [{"no": "5.1", "rule": True, "text": "done-S3-001"}]}
        v = ar.symbol_violations(items)
        self.assertEqual([(x["no"], x["problem"]) for x in v], [("5.6", "글에 내부 기호: ev-premise-003, S3")])

    def test_symbol_violation_triggers_s5_retry(self):
        class Leaky(FakeLLM):
            def s5_write(self, req):
                out = super().s5_write(req)
                if req.previous is None:
                    out["items"]["3"][0] = {**out["items"]["3"][0], "text": "S3가 판정했다"}
                return out
        llm = Leaky()
        ctx = make_ctx(llm)
        run(ctx)
        self.assertEqual(llm.calls["s5_write"], 2)
        self.assertEqual(ctx.pool.done_of("S5").content["counts"]["violations_left"], 0)

    def test_s6_model_and_price(self):
        from litharness.llm.anthropic_slots import PRICES, SLOT_MODEL, cost_of
        self.assertEqual(SLOT_MODEL, {"s6_check": "claude-sonnet-5-5"})
        self.assertAlmostEqual(cost_of(1000, 100, "claude-sonnet-5-5"), (1000 * 2.0 + 100 * 10.0) / 1_000_000)
        self.assertAlmostEqual(cost_of(200_000, 100, "claude-sonnet-5-5"), (200_000 * 2.0 + 100 * 10.0) / 1_000_000)
        meter = CostMeter(10.0)
        sdk = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"verdict": "받쳐짐", "reason": ""}')], model=kw["model"],
            stop_reason="end_turn", usage=SimpleNamespace(input_tokens=1000, output_tokens=100))))
        from litharness.slots import S6Request, call_slot
        call_slot(AnthropicSlots(sdk, meter), "s6_check", S6Request({"no": "3.1", "item": "3", "text": "t"}, []))
        e = meter.entries[0]
        self.assertEqual(e["model"], "claude-sonnet-5-5")
        self.assertAlmostEqual(e["cost_usd"], 0.003)

    def test_unpriced_model_cost_is_none(self):
        from litharness.llm import anthropic_slots
        with unittest.mock.patch.dict(anthropic_slots.PRICES, {"unpriced-model": None}):
            self.assertIsNone(anthropic_slots.cost_of(1000, 100, "unpriced-model"))


class TestRunScript(unittest.TestCase):
    def test_no_keys_exit_2_before_anything(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_script", ROOT / "run.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as td:
            env = Path(td) / ".env"
            env.write_text("ANTHROPIC_API_KEY=x\nKCI_API_KEY=\n", encoding="utf-8")
            with mock.patch("builtins.print"):
                self.assertEqual(mod.main(["없는카드.json"], env_path=env), 2)
        self.assertEqual(mod.missing_keys({"ANTHROPIC_API_KEY": "a", "KCI_API_KEY": "b"}), ["OPENALEX_API_KEY"])


class TestQuota(unittest.TestCase):
    def test_default_quota_split_per_term(self):
        from litharness.s2_rules import CollectReport, Deduper, allocate, collect
        from tests.helpers import oa_work
        a = allocate(METHOD, "한국 현대문학", settings=Settings())
        self.assertEqual(a.quotas, {"OpenAlex": 200, "KCI": 100})
        terms = [f"t{i}" for i in range(10)]
        hits = {t: [oa_work(f"W{t}{j}", f"{t} {j}", "a b") for j in range(100)] for t in terms}
        client = OpenAlexClient(transport=FakeOpenAlex(hits), sleep=nosleep, pause=0)
        rep = collect(client, [(t, "씨앗") for t in terms], a.quotas["OpenAlex"], client.fields, Deduper(), CollectReport())
        per = {t: sum(1 for c in rep.candidates if c.term == t) for t in terms}
        self.assertEqual(set(per.values()), {20})

    def test_budget_exhaustion_counted_in_item7(self):
        pool = DocumentPool()
        d = pool.post_done(BRIDGE, ST_OK, counts={}, lookup_failures=[
            {"source": "OpenAlex", "term": "a", "error": "예산 소진: HTTP 429"},
            {"source": "OpenAlex", "term": "b", "error": "HTTP 500"}])
        texts = [s["text"] for s in ar.gap_sentences([d], None)]
        self.assertIn("다리: OpenAlex 조회 실패 2건(a, b), 그 가운데 하루 예산 소진 1건", texts)


class TestBenchmarks(unittest.TestCase):
    def test_verdict_from_run_folder(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            (run_dir / "raw").mkdir()
            works = [{"id": f"https://openalex.org/W{i}", "doi": f"https://doi.org/10.1/x{i}",
                      "abstract_inverted_index": {"a": [0]}} for i in range(20)]
            (run_dir / "raw" / "00001_OpenAlex_search_a1_200.json").write_text(json.dumps({"results": works}))
            (run_dir / "pool.jsonl").write_text("")
            (run_dir / "llm_requests.jsonl").write_text(json.dumps({"slot": "s2_relevance", "ids": ["openalex:W3"]})
                                                        + "\n")
            rep = check_run(run_dir, [{"doi": "10.1/x17", "label": "a"}, {"doi": "10.1/x3", "label": "b"},
                                      {"doi": "10.9/none", "label": "c"}])
            self.assertEqual(rep[0]["ranks"][0]["rank_on_page"], 18)
            self.assertIn("후보가 되지 못함", rep[0]["verdict"])
            self.assertIn("떨어짐", rep[1]["verdict"])
            self.assertIn("어느 검색 응답에도 없음", rep[2]["verdict"])

    def test_dev_list_reads_two(self):
        path = ROOT.parent / "03_평가" / "개발용_예시입력과_기준문헌_2026-11-20.md"
        if not path.exists():
            self.skipTest("평가 폴더 없음")
        self.assertEqual(len(load_doi_list(path)), 2)


if __name__ == "__main__":
    unittest.main()
