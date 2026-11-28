"""갈래 없는 판(비교 기준선). 하네스 동결 파일이 그대로인지, 갈래 나누기 말고는 같은지, 끝까지 도는지."""
import contextlib
import hashlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from litharness import baseline as B
from litharness.config import Settings
from litharness.items import EVIDENCE_ITEMS
from litharness.llm.anthropic_slots import PROMPT_DIR, CostMeter, load_prompts
from litharness.llm_gate import LLMGate
from litharness.pool import BRANCHES, CHECK, MEMO, METHOD, RESULT, ST_NA, ST_OK, DocumentPool
from litharness.runner import Runner
from litharness.s1_rules import seed_input_card
from litharness.s2_rules import academy_text, allocate
from litharness.sources import KciClient, OpenAlexClient
from litharness.stages import Context
from tests.helpers import CARD, FAKE_KEY, FakeKci, FakeLLM, FakeOpenAlex, nosleep
from tests.test_end_to_end import corpus
from tests.test_merged import FORBIDDEN

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "archive" / "동결_2026-11-23b" / "00_동결목록.md"
COLOR = {"target": "단어의 색 연상", "data_and_representation": "웹 이미지 검색 결과, 이미지의 색 분포",
         "question": "색 연상을 재현 가능하게 측정할 수 있는가", "target_field": "색채 심리학"}


class TestFrozenHarness(unittest.TestCase):
    def test_frozen_files_unchanged(self):
        if not FREEZE.exists():
            self.skipTest("동결 목록 없음")
        rows = re.findall(r"^\| (\S+) \| ([0-9a-f]{32}) \|$", FREEZE.read_text(encoding="utf-8"), re.M)
        self.assertGreater(len(rows), 30)
        changed = [f for f, h in rows if hashlib.md5((ROOT / f).read_bytes()).hexdigest() != h]
        self.assertEqual(changed, [])


class TestBudget(unittest.TestCase):
    def test_llm_judgment_passed_to_baseline(self):
        # 표시 말이 없는 카드: 짝이 되는 하네스 실행의 S1 판정을 받으면 갈래 없는 판의 몫이 하네스 합과 같다
        card = {"target": "판소리 녹음", "target_field": "음악학", "data_and_representation": "음원", "question": "q"}
        run = TestRunScript().load()
        self.assertTrue(B.needs_judgment(card))
        for related, want in ((True, {"OpenAlex": 900, "KCI": 600}), (False, {"OpenAlex": 1500}),
                              (None, {"OpenAlex": 1000, "KCI": 500})):
            judgment = {"KCI": {"related": related, "by": "LLM", "reason": ""}}
            _, _, detail = run.plan(card, judgment)
            self.assertEqual((detail["quotas"], detail["harness_quotas_sum"]), (want, want), related)
        with tempfile.TemporaryDirectory() as td:
            line = {"kind": "done", "tag": "S1", "content": {"academy_judgment": {"KCI": {"related": True}}}}
            (Path(td) / "pool.jsonl").write_text(json.dumps({"kind": "memo"}) + "\n" + json.dumps(line) + "\n",
                                                 encoding="utf-8")
            self.assertEqual(B.judgment_from_run(Path(td)), {"KCI": {"related": True}})
            # 짝 실행의 입력 카드가 다르면 쓰지 않는다
            cardline = {"kind": "input_card", "content": card}
            (Path(td) / "pool.jsonl").write_text(json.dumps(cardline, ensure_ascii=False) + "\n" + json.dumps(line)
                                                 + "\n", encoding="utf-8")
            self.assertEqual(B.judgment_from_run(Path(td), card), {"KCI": {"related": True}})
            with self.assertRaises(ValueError):
                B.judgment_from_run(Path(td), {**card, "question": "다른 물음"})

    def test_baseline_refuses_without_pair_judgment(self):
        with tempfile.TemporaryDirectory() as td:
            env = Path(td) / ".env"
            env.write_text("ANTHROPIC_API_KEY=a\nKCI_API_KEY=b\nOPENALEX_API_KEY=c\n", encoding="utf-8")
            card = Path(td) / "c.json"
            card.write_text(json.dumps({"target": "판소리 녹음", "target_field": "음악학",
                                        "data_and_representation": "음원", "question": "q"}, ensure_ascii=False),
                            encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(TestRunScript().load().main([str(card)], env_path=env), 2)

    def test_korea_word_only_in_target_matches_harness(self):
        # 하네스와 같은 세 칸으로 정한다: 대상에만 '한국'이 있어도 갈래 없는 판의 몫이 하네스 다섯 갈래 합과 같다
        card = {"target": "한국 근대시", "target_field": "문학", "data_and_representation": "시 텍스트", "question": "q"}
        want = {"OpenAlex": 900, "KCI": 600}
        settings, _, detail = TestRunScript().load().plan(card)
        self.assertEqual((detail["quotas"], detail["harness_quotas_sum"]), (want, want))
        self.assertEqual(allocate(B.UNIFIED, academy_text(card), settings=settings).quotas, want)

    def test_quotas_are_sum_of_harness_branches(self):
        base = Settings()
        for field, want in (("색채 심리학", {"OpenAlex": 1500}),
                            ("한국 현대문학", {"OpenAlex": 900, "KCI": 600})):
            self.assertEqual(B.harness_quotas(field, base), want)
            s = B.baseline_settings(field, base)
            self.assertEqual(allocate(B.UNIFIED, field, settings=s).quotas, want)
            self.assertEqual(allocate(B.UNIFIED, field, settings=s, cap=s.recheck_cap).quotas,
                             B.harness_quotas(field, base, cap=base.recheck_cap))
            n = len(BRANCHES)
            self.assertEqual((s.branch_cap, s.recheck_cap, s.max_terms_per_lang, s.max_term_words, s.recheck_detail_max,
                              s.recheck_min_papers),
                             (base.branch_cap * n, base.recheck_cap * n, base.max_terms_per_lang * n,
                              base.max_term_words, base.recheck_detail_max * n, base.recheck_min_papers * n))
            # 총량 밖의 설정은 하네스와 같다
            for k in ("relevance_batch", "relevance_keep", "recheck_term_min_score",
                      "query_retries", "max_sentences_answer", "academy_markers"):
                self.assertEqual(getattr(s, k), getattr(base, k), k)

    def test_time_limits(self):
        s = Settings()
        lim = B.baseline_time_limits(s)
        self.assertEqual(lim[B.UNIFIED], s.branch_timeout_sec * 2)
        self.assertEqual((lim["S5"], lim["S6"], lim["S3"]), (s.s5_timeout_sec, s.s6_timeout_sec, s.other_timeout_sec))


class TestPrompt(unittest.TestCase):
    def test_baseline_prompt_has_no_forbidden_words(self):
        texts = {"baseline/s5_write.md": B.PROMPT_PATH.read_text(encoding="utf-8"),
                 "baseline/target_terms.md": B.NAMES_PROMPT_PATH.read_text(encoding="utf-8"),
                 "BASELINE_SCOPE": B.BASELINE_SCOPE,
                 "NA_REASON": B.NA_REASON}
        for name, text in texts.items():
            for w in FORBIDDEN:
                self.assertNotIn(w.lower(), text.lower(), f"{name}: {w}")

    def test_harness_sentence_rules_carried_over(self):
        harness = (PROMPT_DIR / "s5_write.md").read_text(encoding="utf-8")
        base = B.PROMPT_PATH.read_text(encoding="utf-8")
        for line in ("근거 ID는 cites에만 쓴다.", "근거가 다룬 대상의 언어·지역·시기·종류는 근거 문장에 적힌 대로만 쓴다.",
                     "한 문장에 주장 하나.", "통과한 근거가 1편 이상인 조사 기록은 없다는 말의 근거가 되지 않는다.",
                     "뜻풀이에만 있는 내용을 문장에 옮기지 않는다", "하네스의 단계 이름(S1~S6 같은)과 문서 ID도 글에 쓰지 않는다."):
            self.assertIn(line, harness)
            self.assertIn(line, base)

    def test_slots_use_baseline_prompt_only_for_answer(self):
        s = B.BaselineSlots(SimpleNamespace(messages=None), CostMeter(1.0))
        harness = load_prompts()
        self.assertEqual(s.prompts["s5_write"], B.PROMPT_PATH.read_text(encoding="utf-8").strip())
        self.assertEqual({k: v for k, v in s.prompts.items() if k not in ("s5_write", B.NAMES_SLOT)},
                         {k: v for k, v in harness.items() if k != "s5_write"})
        self.assertEqual(s.prompts[B.NAMES_SLOT], B.NAMES_PROMPT_PATH.read_text(encoding="utf-8").strip())
        self.assertNotIn("baseline", [p.parent.name for p in PROMPT_DIR.glob("*.md")])   # 하네스는 읽지 않음


class BaselineFake(FakeLLM):
    """검색어를 직접 내고(위임메모에 씨앗이 없음), 답은 통과 근거를 모두 2에 쓴다."""

    def __init__(self, names_fail_first=False, **kw):
        super().__init__(**kw)
        self.query_reqs, self.s3_reqs, self.s5_reqs = [], [], []
        self.names_fail_first = names_fail_first

    def baseline_names(self, card):
        self._count("baseline_names")
        if self.names_fail_first and self.calls["baseline_names"] == 1:
            return "이건 JSON이 아님"
        return {"target_terms": {"ko": "산문시", "en": "lyric form"}, "seeds_ko": ["산문시"], "seeds_en": ["prose poetry"]}

    def s2_queries(self, req):
        self._count("s2_queries")
        self.query_reqs.append(req)
        return {"terms": [{"term": t} for t in ("산문시", "임베딩", "prose poetry", "embedding")]}

    def s3_judge(self, req):
        self.s3_reqs.append(req)
        return super().s3_judge(req)

    def s5_write(self, req):
        self._count("s5_write")
        self.s5_reqs.append(req)
        two = [{"key": f"k{i}", "text": e["paraphrase"], "cites": [e["evidence_id"]]}
               for i, e in enumerate(req.passed_evidence)]
        rule = [s["no"] for s in req.rule_sentences.get("2", [])][:1]
        return {"items": {"1": [{"text": "조건이 맞으면 된다.", "cites": [two[0]["key"]] + rule if two else rule}],
                          "2": two, "3": [], "4": [], "5": [], "6": [], "7": [{"text": "문장 단위를 정할 것"}]}}


def baseline_ctx(llm, card=CARD):
    kci_hits, oa_hits = corpus()
    settings = B.baseline_settings(academy_text(card))
    pool = DocumentPool(time_limits=B.baseline_time_limits(settings))
    clients = {"KCI": KciClient(FAKE_KEY, transport=FakeKci(kci_hits), sleep=nosleep, pause=0),
               "OpenAlex": OpenAlexClient(transport=FakeOpenAlex(oa_hits), sleep=nosleep, pause=0)}
    seed_input_card(pool, card)
    return Context(pool, llm, clients, settings, poll_sec=0.005, gate=LLMGate(max_concurrent=8))


class TestEndToEnd(unittest.TestCase):
    def test_runs_with_one_inquiry(self):
        llm = BaselineFake()
        ctx = baseline_ctx(llm)
        out = Runner(ctx, B.baseline_handlers(), poll_sec=0.005).run(wall_limit_sec=60)
        self.assertTrue(out.finished, out.errors)
        pool = ctx.pool
        memos = pool.find(f"{MEMO}·*")
        self.assertEqual([m.tag for m in memos], [B.UNIFIED])
        m = memos[0].content
        self.assertEqual((m["answer_scope"], m["boundary"], m["seeds_ko"], m["seeds_en"], m["target_terms"]),
                         (B.BASELINE_SCOPE, "", ["산문시"], ["prose poetry"], {"ko": "산문시", "en": "lyric form"}))
        self.assertIn(CARD["target"], m["question"])
        self.assertIn(CARD["data_and_representation"], m["question"])
        for b in BRANCHES:
            if b != B.UNIFIED:
                self.assertEqual(pool.done_of(b).content["status"], ST_NA)
        self.assertEqual(llm.calls.get("s1_split", 0), 0)                            # S1 없음
        self.assertEqual([r.max_per_lang for r in llm.query_reqs], [25])               # 검색어 만들기 한 번
        self.assertTrue(all(r.other_memos == {} for r in llm.s3_reqs))                 # 옮기기 없음
        d = pool.done_of(B.UNIFIED).content
        self.assertEqual(d["allocation"]["quotas"], {"KCI": 600, "OpenAlex": 900})
        # 대상 이름이 고정 검색어로 맨 앞에(언어별 상한 밖), 나머지는 검색어 만들기가 낸 것
        self.assertEqual([(t["term"], t["origin"]) for t in d["terms_used"][:2]], [("산문시", "고정"), ("lyric form", "고정")])
        self.assertEqual([t["term"] for t in d["terms_used"]], ["산문시", "lyric form", "임베딩", "prose poetry", "embedding"])
        self.assertEqual(llm.calls["baseline_names"], 1)
        r = pool.find(RESULT)[0].content
        self.assertEqual(list(r["items"]), ["1", "2", "3", "4"])
        first = r["items"]["2"][0]
        self.assertTrue(first["rule"] and first["text"].startswith(
            "검색: 검색어 5개(산문시, lyric form, 임베딩, prose poetry, embedding)"), first["text"])
        self.assertTrue(r["items"]["1"][0]["cites"])
        self.assertTrue(all(s["no"].startswith("3.") for s in r["items"]["3"]))
        self.assertTrue(all(s["no"].startswith("4.") for s in r["items"]["4"]))
        joined = "\n".join(s["text"] for p in r["items"].values() for s in p)
        self.assertNotIn("대상 이론", joined)                                         # 빌려 쓴 갈래 이름이 결과에 없음
        self.assertTrue(r["items"]["2"][1:] and all(s.get("check") for s in r["items"]["2"][1:]))
        self.assertEqual(len(pool.find(CHECK)), len(pool.find("evidence·*")))
        md = B.baseline_markdown(r, CARD, "r")
        for t in ("## 1. 물음에 대한 답", "## 2. 근거로 받친 문장", "## 3. 연구자가 정할 것", "## 4. 비어 있는 곳"):
            self.assertIn(t, md)
        self.assertNotIn("## 5.", md)
        self.assertEqual(pool.done_of("S5").content["variant"], B.VARIANT)

    def test_names_retried_once_on_format_failure(self):
        llm = BaselineFake(names_fail_first=True)
        ctx = baseline_ctx(llm)
        B.run_s1_baseline(ctx)
        d = ctx.pool.done_of("S1").content
        self.assertEqual((llm.calls["baseline_names"], len(d["slot_retries"])), (2, 1))
        self.assertEqual(ctx.pool.find(f"{MEMO}·*")[0].content["target_terms"]["en"], "lyric form")
        names = [e for e in ctx.usage.entries if e["slot"] == B.NAMES_SLOT]
        self.assertEqual([e["ok"] for e in names], [False, True])

    def test_names_call_through_sdk_slot(self):
        sent = []

        def create(**kw):
            sent.append(kw)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(
                {"target_terms": {"ko": "한국어 산호초", "en": "Korean coral reef"}, "seeds_ko": ["a", "b", "c", "d"],
                 "seeds_en": []}))], model="claude-haiku-5-5", stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=10, output_tokens=10))
        s = B.BaselineSlots(SimpleNamespace(messages=SimpleNamespace(create=create)), CostMeter(1.0))
        out = B.parse_names(json.loads(s.baseline_names(COLOR).output))
        self.assertEqual(out, {"target_terms": {"ko": "한국어 산호초", "en": "Korean coral reef"},
                               "seeds_ko": ["a", "b", "c"], "seeds_en": []})
        self.assertEqual(sent[0]["system"], B.NAMES_PROMPT_PATH.read_text(encoding="utf-8").strip())
        self.assertEqual(sent[0]["model"], "claude-haiku-5-5")
        self.assertIn("단어의 색 연상", sent[0]["messages"][0]["content"])

    def test_limits_and_absence_rule(self):
        s = Settings()
        lim = B.baseline_limits(s)
        self.assertEqual(lim, {"1": 5, EVIDENCE_ITEMS[0]: 30, "7": 6})
        pool = DocumentPool()
        d = pool.post_done(B.UNIFIED, ST_OK, terms_used=[{"term": "a"}], allocation={"quotas": {"OpenAlex": 1}},
                           counts={"lookups_ok": {"OpenAlex": 1}})
        s3 = pool.post_done("S3", ST_OK, counts={"passed_by_branch": {B.UNIFIED: 0}})
        r = B.baseline_rule_sentences({B.UNIFIED: d}, s3)["2"]
        self.assertEqual(r[0]["text"], "검색: 검색어 1개(a), OpenAlex, 통과한 근거 0편")
        self.assertTrue(r[0]["zero"])

    def test_split_writes_all_evidence_into_part_2(self):
        from litharness.slots import S5Request, call_slot
        outputs = [{"items": {k: [] for k in "1234567"} | {"2": [{"key": "a", "text": "앞", "cites": ["ev-1"]}],
                                                           "3": [{"key": "x", "text": "버림", "cites": []}]}},
                   {"items": {k: [] for k in "1234567"} | {"2": [{"key": "a", "text": "뒤", "cites": ["ev-2"]}]}},
                   {"items": {k: [] for k in "1234567"} | {"1": [{"text": "답", "cites": ["eaa"]}],
                                                           "7": [{"text": "정할 것"}]}}]
        calls = []

        def create(**kw):
            calls.append(kw)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(outputs[len(calls) - 1]))],
                                   model="claude-haiku-5-5", stop_reason="end_turn",
                                   usage=SimpleNamespace(input_tokens=10, output_tokens=10))
        sdk = SimpleNamespace(messages=SimpleNamespace(
            create=create, count_tokens=lambda **kw: SimpleNamespace(input_tokens=len(kw["messages"][0]["content"]) // 2)))
        s = B.BaselineSlots(sdk, CostMeter(10.0))
        ev = [{"evidence_id": f"ev-{i}", "branch": METHOD, "quotes": ["가" * 120000], "paraphrase": "p",
               "bibliography": {"title": "T"}} for i in (1, 2)]
        v = call_slot(s, "s5_write", S5Request({}, {}, ev, {})).value
        self.assertEqual(len(calls), 3)
        self.assertEqual([x["text"] for x in v.items["2"]], ["앞", "뒤"])
        self.assertEqual(v.items["3"], [])
        self.assertEqual(json.loads(calls[0]["messages"][0]["content"])["이번에 쓸 항"], "2")
        self.assertEqual(calls[0]["system"], B.PROMPT_PATH.read_text(encoding="utf-8").strip())


class TestRunScript(unittest.TestCase):
    def load(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_baseline", ROOT / "run_baseline.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_dry_prints_quotas_and_terms(self):
        mod = self.load()
        with tempfile.TemporaryDirectory() as td:
            env = Path(td) / ".env"
            env.write_text("ANTHROPIC_API_KEY=a\nKCI_API_KEY=b\nOPENALEX_API_KEY=c\n", encoding="utf-8")
            card = Path(td) / "c.json"
            card.write_text(json.dumps(COLOR, ensure_ascii=False), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(mod.main([str(card), "--dry"], env_path=env), 0)
            out = buf.getvalue()
            self.assertIn('소스 몫 {"OpenAlex": 1500}', out)
            self.assertIn("검색어 언어별 25개", out)
            env.write_text("ANTHROPIC_API_KEY=a\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(mod.main([str(card)], env_path=env), 2)


if __name__ == "__main__":
    unittest.main()
