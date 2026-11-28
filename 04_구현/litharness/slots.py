"""LLM이 하는 자리: 자리마다 입력 자료형, 출력 자료형, 출력 검사 함수, 출력 예시를 한곳(SLOTS)에 둔다.

이 모듈은 LLM을 부르지 않는다. LLM 구현(LLMSlots)은 자리 이름과 같은 메서드를 갖고, 입력 자료형을 받아
dict(이미 읽은 출력), str(모델의 글자 출력) 또는 llm_gate.LLMReply(출력과 사용량)를 돌려준다.
규칙은 call_slot으로 부른다. call_slot은 LLMGate(시간 상한, 동시 호출 수, 제한 초과 시 다시 부르기)를 거쳐
부르고, 글자 출력을 dict로 바꾸고, 그 자리의 검사 함수에 통과시키고, 사용량을 UsageLog에 남긴다.
호출 실패와 검사 함수가 낸 모든 예외는 SlotOutputError가 되어 그 자리의 실패로 센다.

형식 오류는 가장 작은 단위로 버린다: 검색어 하나, 관련도 항목 하나, 키 하나. 목록이 와야 할 자리에 다른
자료형이 오면 쪼개지 않고 형식 오류로 본다.

자리 목록:
  s1_split      S1 갈래 질문·씨앗·분야 성격     입력카드 → 갈래마다 MemoDraft
  s2_queries    S2 a 검색어                     위임메모, 구독한 용어표 → 검색어 목록
  s2_relevance  S2 e 관련도(30편 이하 묶음)      위임메모, 논문들 → 논문마다 0~3점(다리는 가까움)
  s2_extract    S2 f 근거 추출                  위임메모, 논문 하나 → 근거 문장 1~2, 뜻풀이, 전제 번호 / 없음
  s2_terms      S2 h 용어표                     갈래 질문, 남은 논문들 → 용어와 다른 이름들
  s3_judge      S3 근거 판정                    위임메모, 근거, 다른 갈래 → 두 판정과 이유, 답하는 다른 갈래
  s5_write      S5 답 작성                      입력카드, 위임메모, 통과한 근거, 규칙 문장 → 1~7항 문장
  s5_revise     S6에서 걸린 문장 고쳐 쓰기       걸린 문장, 판정 이유, 받치는 글 → 고친 문장(빈 글이면 뺌)
  s6_check      S6 답 문장 대조                 문장, 단 근거 문장들(1항은 단 문장들) → 판정
S0(칸 뽑기, 범위 판정)는 첫 구현에서 부르지 않는다. 평가는 InputCard를 직접 넣는다.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Protocol

from .llm_gate import LLMCallError, LLMGate, UsageLog, parse_json_text
from .items import ANSWER_ITEM, DECIDE_ITEM, LLM_ITEMS
from .pool import BRANCHES, BRIDGE, NA_FORBIDDEN, PREMISE

FIELD_NATURES = ("인문", "사회", "생명·의학", "자연과학·수리", "공학·컴퓨터")
PROXIMITIES = ("같은 대상", "가까운 대상", "먼 대상")
MAX_SEED_PER_LANG = 3
MAX_PREMISES = 3

YES, NO, UNDECIDABLE, JUDGE_FAILED = "예", "아니오", "초록으로 판단 불가", "판정 실패"
SUPPORT_VALUES = ("받쳐짐", "일부만", "안 받쳐짐")
FOLLOW_VALUES = ("따라 나옴", "일부만", "안 따라 나옴")
SENTENCE_NO = re.compile(r"^\s*\d+\s*\.\s*(r?\d+)\s*$")   # 문장 번호 꼴(2.1, 7.3)


class SlotOutputError(ValueError):
    """LLM 출력이 형식에 맞지 않거나 호출이 실패함. call_id는 사용량 기록의 호출 ID."""

    def __init__(self, msg: str, call_id: str | None = None):
        super().__init__(msg)
        self.call_id = call_id


def _need(cond: Any, msg: str) -> None:
    if not cond:
        raise SlotOutputError(msg)


def _str_list(v: Any, what: str, allow_none: bool = True) -> list[str]:
    """문자열 목록만 받는다. 문자열 하나나 다른 자료형은 형식 오류(글자로 쪼개지 않음)."""
    if v is None and allow_none:
        return []
    _need(isinstance(v, list) and all(isinstance(x, str) for x in v), f"{what}는 문자열 목록")
    return list(v)


def _int_list(v: Any, what: str) -> list[int]:
    if v is None:
        return []
    _need(isinstance(v, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in v),
          f"{what}는 정수 목록")
    return list(v)


# S0 ------------------------------------------------------------------------
@dataclass
class InputCard:
    target: str                    # 대상(필수)
    data_and_representation: str   # 자료와 표현(필수)
    question: str                  # 물음(필수)
    target_field: str              # 대상 분야(LLM이 적고 사용자가 확인)
    conditions: str = ""
    intended_method: str = ""
    excluded_fields: list[str] = field(default_factory=list)   # 다루지 않은 분야
    out_of_scope_reason: str = ""

    def validate(self) -> "InputCard":
        missing = [k for k in ("target", "data_and_representation", "question", "target_field")
                   if not (getattr(self, k) or "").strip()]
        _need(not missing, f"입력 카드 필수 칸이 빔: {missing}")
        return self

    def to_dict(self) -> dict:
        return asdict(self)


# S1 ------------------------------------------------------------------------
@dataclass
class S1Request:
    card: dict


@dataclass
class MemoDraft:
    branch: str
    question: str = ""
    premises: list[str] = field(default_factory=list)
    seeds_ko: list[str] = field(default_factory=list)
    seeds_en: list[str] = field(default_factory=list)
    field_natures: list[str] = field(default_factory=list)
    not_applicable: str = ""
    target_terms: dict = field(default_factory=dict)   # 입력 카드 '대상'의 검색용 이름 {"ko", "en"}

    def validate(self) -> "MemoDraft":
        _need(self.branch in BRANCHES, f"모르는 갈래: {self.branch}")
        _need(isinstance(self.target_terms, dict) and set(self.target_terms) <= {"ko", "en"}
              and all(isinstance(v, str) for v in self.target_terms.values()), "target_terms는 {ko, en} 문자열")
        for name in ("premises", "seeds_ko", "seeds_en", "field_natures"):
            _str_list(getattr(self, name), name, allow_none=False)
        if self.not_applicable:
            _need(self.branch not in NA_FORBIDDEN, f"{self.branch} 갈래는 해당 없음으로 둘 수 없음")
            return self
        bad = [f for f in self.field_natures if f not in FIELD_NATURES]
        _need(not bad, f"목록 밖 분야 성격: {bad}")
        if self.branch == PREMISE:
            _need(1 <= len(self.premises) <= MAX_PREMISES, "전제는 한 개에서 세 개까지")
            _need(len(self.seeds_ko) <= len(self.premises) and len(self.seeds_en) <= len(self.premises),
                  "전제 갈래 씨앗은 언어마다 전제당 하나")
        else:
            _need(self.question.strip(), "갈래 질문이 빔")
            _need(not self.premises, "전제 목록은 전제 갈래만")
            _need(len(self.seeds_ko) <= MAX_SEED_PER_LANG and len(self.seeds_en) <= MAX_SEED_PER_LANG,
                  "씨앗 검색어는 언어마다 세 개 이내")
        return self


def parse_s1_split(out: Any, request: S1Request | None = None) -> dict[str, MemoDraft]:
    _need(isinstance(out, dict), "S1 출력은 갈래별 객체")
    _need(set(out) - {"target_terms"} == set(BRANCHES), f"갈래는 {BRANCHES} 다섯")
    tt = out.get("target_terms") or {}
    _need(isinstance(tt, dict) and all(isinstance(tt.get(k, ""), str) for k in ("ko", "en")),
          "target_terms는 {ko, en} 문자열")
    target_terms = {k: " ".join(tt[k].split()) for k in ("ko", "en") if (tt.get(k) or "").strip()}
    res = {}
    for b in BRANCHES:
        m = out[b]
        _need(isinstance(m, dict), f"{b}: 객체가 아님")
        q, na = m.get("question") or "", m.get("not_applicable") or ""
        _need(isinstance(q, str) and isinstance(na, str), f"{b}: 질문·해당 없음은 문자열")
        res[b] = MemoDraft(b, q, _str_list(m.get("premises"), "premises"), _str_list(m.get("seeds_ko"), "seeds_ko"),
                           _str_list(m.get("seeds_en"), "seeds_en"),
                           _str_list(m.get("field_natures"), "field_natures"), na, dict(target_terms)).validate()
    return res


# S1 소스 판정 -------------------------------------------------------------------
@dataclass
class SourcesRequest:
    card: dict


@dataclass
class SourcesOutput:
    related: bool                  # 한국 학계(KCI) 문헌이 도움이 될 만한 물음인가
    reason: str = ""


def parse_s1_sources(out: Any, request: SourcesRequest | None = None) -> SourcesOutput:
    _need(isinstance(out, dict), "소스 판정 출력은 객체")
    _need(out.get("korea_related") in (YES, NO), f"korea_related 값은 {YES} 또는 {NO}")
    return SourcesOutput(out["korea_related"] == YES, str(out.get("reason") or "").strip())


# S2 a ----------------------------------------------------------------------
@dataclass
class QueryRequest:
    branch: str
    memo: dict
    term_tables: list[dict]
    max_per_lang: int = 8          # 언어별 검색어 상한(Settings.max_terms_per_lang). LLM에도 이 수를 알린다


@dataclass
class QueryOutput:
    terms: list[dict]              # [{"term", "lang"}] 규칙 검사를 통과한 것. 언어는 규칙이 글자로 정함
    dropped: list[dict]            # [{"term", "reason"}] 규칙이 뺀 것(완료에 적음)


def parse_s2_queries(out: Any, request: QueryRequest | None = None, max_per_lang: int = 8,
                     max_words: int = 3) -> QueryOutput:
    """{"terms": [{"term"} 또는 문자열]}. 형식이 틀린 검색어, 세 낱말 초과, 언어별 8개 초과, 중복은 그 검색어만
    빼고 적는다. 언어는 LLM 표시가 아니라 한글 유무로 규칙이 정하고, 출처는 s2_rules.term_origin이 정한다."""
    from .textnorm import term_key, term_language, word_count
    _need(isinstance(out, dict) and isinstance(out.get("terms"), list), "검색어 출력은 {'terms': [...]}")
    kept, dropped, seen = [], [], set()
    per_lang = {"ko": 0, "en": 0}
    for t in out["terms"]:
        raw = t.get("term") if isinstance(t, dict) else t
        if not isinstance(raw, str):
            dropped.append({"term": str(raw)[:80], "reason": "형식 오류"})
            continue
        term = " ".join(raw.split())
        if not term:
            continue
        lang = term_language(term)
        if term_key(term) in seen:
            dropped.append({"term": term, "reason": "중복"})
        elif word_count(term) > max_words:
            dropped.append({"term": term, "reason": f"{max_words}낱말 초과"})
        elif per_lang[lang] >= max_per_lang:
            dropped.append({"term": term, "reason": f"언어별 {max_per_lang}개 초과"})
        else:
            seen.add(term_key(term))
            per_lang[lang] += 1
            kept.append({"term": term, "lang": lang})
    return QueryOutput(kept, dropped)


# S2 e ----------------------------------------------------------------------
@dataclass
class RelevanceRequest:
    branch: str
    question: str
    papers: list[dict]             # [{"paper_id", "title", "abstracts", "keywords"}], 30편 이하
    memo: dict = field(default_factory=dict)   # 대상·자료와 표현(다리 갈래 가까움의 기준) 포함


@dataclass
class RelevanceOutput:
    scores: dict[str, int]
    proximity: dict[str, str]      # 다리 갈래, 2점 이상
    missing: list[str]             # 점수가 빠지거나 항목이 틀린 논문(판정 실패로 셈)
    bad_items: int = 0


def parse_s2_relevance(out: Any, request: RelevanceRequest) -> RelevanceOutput:
    """{"scores": [{"paper_id", "score": 0~3, "proximity"(다리 갈래 2점 이상)}]}. 틀린 항목은 그 항목만 버린다."""
    _need(isinstance(out, dict) and isinstance(out.get("scores"), list), "관련도 출력은 {'scores': [...]}")
    ids = [p["paper_id"] for p in request.papers]
    scores, prox, bad = {}, {}, 0
    for r in out["scores"]:
        if not isinstance(r, dict) or r.get("paper_id") not in ids or r["paper_id"] in scores:
            bad += 1
            continue
        s = r.get("score")
        if not (isinstance(s, int) and not isinstance(s, bool) and 0 <= s <= 3):
            bad += 1
            continue
        if request.branch == BRIDGE and s >= 2:
            if r.get("proximity") not in PROXIMITIES:
                bad += 1
                continue
            prox[r["paper_id"]] = r["proximity"]
        scores[r["paper_id"]] = s
    return RelevanceOutput(scores, prox, [i for i in ids if i not in scores], bad)


# S2 f ----------------------------------------------------------------------
@dataclass
class ExtractionRequest:
    branch: str
    question: str
    premises: list[str]
    paper: dict                    # {"paper_id", "title", "abstracts"}. KCI는 원어·영어 초록만 보인다
    memo: dict = field(default_factory=dict)


@dataclass
class ExtractionOutput:
    quotes: list[str]
    paraphrase: str
    premise_numbers: list[int] = field(default_factory=list)


def parse_s2_extract(out: Any, request: ExtractionRequest) -> ExtractionOutput | None:
    """{"quotes": [1~2], "paraphrase", "premise_numbers"(전제 갈래)} 또는 null(근거 없음).
    구조화 출력 꼴 {"has_evidence": false, ...}도 근거 없음으로 읽는다."""
    if out is None:
        return None
    _need(isinstance(out, dict), "근거 추출 출력은 객체")
    if out.get("has_evidence") is False:
        return None
    quotes = _str_list(out.get("quotes"), "근거 문장", allow_none=False)
    _need(1 <= len(quotes) <= 2 and all(q.strip() for q in quotes), "근거 문장은 한두 개")
    para = out.get("paraphrase")
    _need(isinstance(para, str) and para.strip(), "뜻풀이가 빔")
    nums: list[int] = []
    if request.branch == PREMISE:
        nums = _int_list(out.get("premise_numbers"), "전제 번호")
        n = len(request.premises)
        _need(nums and all(1 <= x <= n for x in nums), f"전제 번호는 1~{n}")
        nums = sorted(set(nums))
    return ExtractionOutput(quotes, para.strip(), nums)


# S2 h ----------------------------------------------------------------------
@dataclass
class TermsRequest:
    branch: str
    question: str
    papers: list[dict]


@dataclass
class TermsOutput:
    entries: list[dict]            # [{"term", "aliases", "paper_ids"}]
    bad_items: int = 0


def parse_s2_terms(out: Any, request: TermsRequest) -> TermsOutput:
    """{"entries": [{"term", "aliases": [...], "paper_ids": [...]}]}. 틀린 항목은 그 항목만 버린다."""
    _need(isinstance(out, dict) and isinstance(out.get("entries"), list), "용어표 출력은 {'entries': [...]}")
    ids = {p["paper_id"] for p in request.papers}
    entries, bad = [], 0
    for e in out["entries"]:
        try:
            _need(isinstance(e, dict) and isinstance(e.get("term"), str) and e["term"].strip(), "용어가 빔")
            aliases = _str_list(e.get("aliases"), "aliases")
            pids = _str_list(e.get("paper_ids"), "paper_ids")
        except SlotOutputError:
            bad += 1
            continue
        entries.append({"term": e["term"].strip(), "aliases": [a for a in aliases if a.strip()],
                        "paper_ids": [p for p in pids if p in ids]})
    return TermsOutput(entries, bad)


# S3 ------------------------------------------------------------------------
@dataclass
class S3Request:
    memo: dict
    evidence: dict                 # {"evidence_id", "branch", "quotes", "paraphrase", "premise_numbers", "abstracts", ...}
    other_memos: dict = field(default_factory=dict)   # 다른 갈래 → {question, premises, answer_scope, target}


@dataclass
class S3Output:
    paraphrase_supported: str      # 예 / 아니오
    answers_question: str          # 예 / 아니오 / 초록으로 판단 불가
    reasons: str = ""
    other_branch: str = ""         # "아니오"일 때 이 근거가 답하는 다른 갈래(하나), 없으면 빈 문자열
    other_proximity: str = ""      # other_branch가 다리면 가까움
    other_premise_numbers: list[int] = field(default_factory=list)   # other_branch가 전제면 전제 번호


def parse_s3_judge(out: Any, request: S3Request) -> S3Output:
    """두 판정은 엄격히 검사한다. 다른 갈래 칸은 쓸 수 있는 값일 때만 받고 그 밖에는 비운다(판정을 버리지 않음)."""
    _need(isinstance(out, dict), "판정 출력은 객체")
    _need(out.get("paraphrase_supported") in (YES, NO), "뜻풀이 판정은 예/아니오")
    _need(out.get("answers_question") in (YES, NO, UNDECIDABLE), "갈래 질문 판정 값")
    other = out.get("other_branch") or ""
    own = (request.evidence or {}).get("branch") if request else None
    allowed = set(request.other_memos) if request else set()
    if out["answers_question"] != NO or other not in allowed or other == own:
        other = ""
    prox = out.get("other_proximity") or ""
    prox = prox if other == BRIDGE and prox in PROXIMITIES else ""
    nums = out.get("other_premise_numbers") or []
    n_prem = len((request.other_memos.get(PREMISE) or {}).get("premises") or []) if request else 0
    nums = sorted({x for x in nums if isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= n_prem}) \
        if other == PREMISE and isinstance(nums, list) else []
    if other == PREMISE and not nums:
        other = ""
    return S3Output(out["paraphrase_supported"], out["answers_question"], str(out.get("reasons") or ""),
                    other, prox, nums)


# S5 ------------------------------------------------------------------------
@dataclass
class S5Request:
    input_card: dict
    memos: dict
    passed_evidence: list[dict]
    rule_sentences: dict           # 항 → [{"no", "text", "cites"}] 규칙이 번호를 매긴 빈 결과 문장
    previous: dict | None = None   # 다시 부를 때 앞 출력
    violations: list[dict] = field(default_factory=list)   # 인용 위반 또는 형식 오류


@dataclass
class S5Output:
    items: dict[str, list[dict]]   # 1항, 근거 항(2~6), 정할 것(7) → [{"key", "text", "cites"}]
    warnings: list[str] = field(default_factory=list)


def parse_s5_write(out: Any, request: S5Request) -> S5Output:
    """{"items": {"1": [{"text", "cites": [문장 번호 또는 key]}],
                  근거 항(items.EVIDENCE_ITEMS): [{"key", "text", "cites": [근거 ID]}], 정할 것: [{"text"}]}}
    근거 항 문장의 key는 LLM이 붙이는 임시 이름이다. 문장 번호 꼴(예: 2.1)의 key는 받지 않고 그 key만 버린다
    (1항의 번호 인용과 섞이지 않게). 최종 번호는 규칙이 매긴다. 표에 없는 항은 버린다."""
    _need(isinstance(out, dict) and isinstance(out.get("items"), dict), "답 출력은 {'items': {...}}")
    items: dict[str, list[dict]] = {}
    keys: set[str] = set()
    warnings: list[str] = []
    for k in LLM_ITEMS:
        sents = out["items"].get(k)
        sents = [] if sents is None else sents
        _need(isinstance(sents, list), f"{k}항은 목록")
        clean = []
        for s in sents:
            _need(isinstance(s, dict) and isinstance(s.get("text"), str), f"{k}항 문장 형식")
            key = s.get("key") or ""
            _need(isinstance(key, str), f"{k}항 key는 문자열")
            if key and SENTENCE_NO.match(key):
                warnings.append(f"문장 번호 꼴의 key를 버림: {key}")
                key = ""
            if key:
                _need(key not in keys, f"key 중복: {key}")
                keys.add(key)
            cites = _str_list(s.get("cites"), f"{k}항 cites") if k != DECIDE_ITEM else []
            clean.append({"key": key, "text": s["text"], "cites": cites})
        items[k] = clean
    return S5Output(items, warnings)


# S6 뒤 고쳐 쓰기 ----------------------------------------------------------------
@dataclass
class ReviseRequest:
    sentences: list[dict]          # [{"no", "item", "text", "cites", "verdict", "reason", "supports"}]


@dataclass
class ReviseOutput:
    revised: dict[str, dict]       # 문장 번호 → {"text", "cites"}. text가 비면 그 문장을 뺀다


def parse_s5_revise(out: Any, request: ReviseRequest) -> ReviseOutput:
    """{"revised": [{"no", "text", "cites"}]}. 요청에 없는 번호는 버리고, cites는 원래 인용 가운데 것만 남긴다."""
    _need(isinstance(out, dict) and isinstance(out.get("revised"), list), "고쳐 쓰기 출력은 {'revised': [...]}")
    want = {s["no"]: s for s in request.sentences}
    res: dict[str, dict] = {}
    for r in out["revised"]:
        if not isinstance(r, dict) or r.get("no") not in want or not isinstance(r.get("text"), str):
            continue
        cites = r.get("cites") if isinstance(r.get("cites"), list) else []
        res[r["no"]] = {"text": r["text"].strip(), "cites": [c for c in cites if c in want[r["no"]]["cites"]]}
    return ReviseOutput(res)


# S6 ------------------------------------------------------------------------
@dataclass
class S6Request:
    sentence: dict                 # {"no", "item", "text"}
    supports: list[dict]           # 2~5항: [{"evidence_id", "quotes"}], 1항: [{"no", "text"}]


@dataclass
class S6Output:
    verdict: str
    reason: str = ""


def parse_s6_check(out: Any, request: S6Request) -> S6Output:
    _need(isinstance(out, dict), "대조 출력은 객체")
    allowed = FOLLOW_VALUES if request.sentence.get("item") == ANSWER_ITEM else SUPPORT_VALUES
    _need(out.get("verdict") in allowed, f"판정 값은 {allowed}")
    return S6Output(out["verdict"], str(out.get("reason") or ""))


# 자리 등록표 -------------------------------------------------------------------
@dataclass(frozen=True)
class SlotSpec:
    name: str
    request_type: type
    output_type: type
    parse: Callable
    example: Any                   # 출력 예시(형식 확인용)


# 출력 예시는 형식만 보이며 지시문에 붙이지 않는다. 내용은 하네스의 물음들과 먼 분야에서 든다.
SLOTS = {
    "s1_split": SlotSpec("s1_split", S1Request, MemoDraft, parse_s1_split, {
        "method": {"question": "연안 수온 관측 자료를 다루는 방법이 어느 분야들에 있는가", "premises": [],
                   "seeds_ko": ["수온 관측"], "seeds_en": ["sea temperature"],
                   "field_natures": ["자연과학·수리"], "not_applicable": ""},
        "...": "target_theory, bridge, premise, criteria도 같은 꼴"}),
    "s1_sources": SlotSpec("s1_sources", SourcesRequest, SourcesOutput, parse_s1_sources,
                           {"korea_related": "아니오", "reason": "대상과 자료가 한국과 관계없다"}),
    "s2_queries": SlotSpec("s2_queries", QueryRequest, QueryOutput, parse_s2_queries,
                           {"terms": [{"term": "산호초"}, {"term": "coral reef bleaching"}]}),
    "s2_relevance": SlotSpec("s2_relevance", RelevanceRequest, RelevanceOutput, parse_s2_relevance,
                             {"scores": [{"paper_id": "openalex:W0000000001", "score": 2, "proximity": "가까운 대상"}]}),
    "s2_extract": SlotSpec("s2_extract", ExtractionRequest, ExtractionOutput, parse_s2_extract,
                           {"quotes": ["초록에서 그대로 옮긴 문장."], "paraphrase": "이 논문이 갈래 질문에 말해 주는 것 한 줄",
                            "premise_numbers": [1]}),
    "s2_terms": SlotSpec("s2_terms", TermsRequest, TermsOutput, parse_s2_terms,
                         {"entries": [{"term": "교통 신호 제어", "aliases": ["traffic signal control"],
                                       "paper_ids": ["openalex:W0000000001"]}]}),
    "s3_judge": SlotSpec("s3_judge", S3Request, S3Output, parse_s3_judge,
                         {"paraphrase_supported": "예", "answers_question": "초록으로 판단 불가", "reasons": "이유"}),
    "s5_write": SlotSpec("s5_write", S5Request, S5Output, parse_s5_write, {"items": {
        "1": [{"text": "조건이 맞으면 가능하다.", "cites": ["m1", "4.1"]}],
        "2": [], "3": [{"key": "m1", "text": "방법 문장", "cites": ["ev-method-001"]}], "4": [], "5": [], "6": [],
        "7": [{"text": "연구자가 정할 것"}]}}),
    "s5_revise": SlotSpec("s5_revise", ReviseRequest, ReviseOutput, parse_s5_revise,
                          {"revised": [{"no": "3.2", "text": "근거 문장에 있는 것만 남긴 문장", "cites": ["ev-method-001"]}]}),
    "s6_check": SlotSpec("s6_check", S6Request, S6Output, parse_s6_check, {"verdict": "받쳐짐", "reason": "이유"}),
}


class LLMSlots(Protocol):
    """LLM 구현. 메서드 이름은 SLOTS의 자리 이름과 같고, 입력 자료형을 받아 dict, str 또는 LLMReply를 돌려준다."""

    def s1_split(self, req: S1Request) -> Any: ...
    def s1_sources(self, req: SourcesRequest) -> Any: ...
    def s2_queries(self, req: QueryRequest) -> Any: ...
    def s2_relevance(self, req: RelevanceRequest) -> Any: ...
    def s2_extract(self, req: ExtractionRequest) -> Any: ...
    def s2_terms(self, req: TermsRequest) -> Any: ...
    def s3_judge(self, req: S3Request) -> Any: ...
    def s5_write(self, req: S5Request) -> Any: ...
    def s5_revise(self, req: ReviseRequest) -> Any: ...
    def s6_check(self, req: S6Request) -> Any: ...


@dataclass
class SlotCall:
    value: Any
    call_id: str | None
    usage: dict
    retried: list[dict] = field(default_factory=list)   # 형식 실패로 다시 부르기 전의 실패한 호출들


_DEFAULT_GATE = LLMGate()


def call_slot(llm: Any, name: str, request: Any, *, gate: LLMGate | None = None, log: UsageLog | None = None,
              stage: str = "", **parse_kw) -> SlotCall:
    """자리를 부르고 출력을 검사한다. 호출 실패와 검사 함수의 모든 예외는 SlotOutputError로 올린다."""
    spec = SLOTS[name]
    if not isinstance(request, spec.request_type):
        raise TypeError(f"{name}의 입력은 {spec.request_type.__name__}")
    gate = gate or _DEFAULT_GATE
    # 구현이 자리마다 자기 안의 시간 상한(요청 시간·다시 부르기 포함)을 알려 주면 게이트는 그보다 길게 기다린다
    timeout_of = getattr(llm, "gate_timeout", None)
    timeout = timeout_of(name) if callable(timeout_of) else None
    raw, usage, err = None, {}, ""
    try:
        raw, usage = gate.call(lambda: getattr(llm, name)(request), timeout=timeout)
        out = parse_json_text(raw) if isinstance(raw, str) else raw
        value = spec.parse(out, request, **parse_kw)
    except LLMCallError as e:
        usage, err = getattr(e, "usage", {}), f"호출 실패: {e}"
        raw = getattr(e, "raw_output", None)
    except SlotOutputError as e:
        err = str(e)
    except Exception as e:  # noqa: BLE001 검사 함수의 예상 못 한 예외도 그 자리의 실패
        err = f"형식 오류: {type(e).__name__}"
    if err:
        call_id = log.record(stage, name, usage, False, err[:300], _shorten(raw)) if log else None
        raise SlotOutputError(err, call_id)
    call_id = log.record(stage, name, usage, True, "", _shorten(raw)) if log else None
    return SlotCall(value, call_id, usage)


def call_slot_retry(llm: Any, name: str, request: Any, *, retries: int = 1, **kw) -> SlotCall:
    """형식 실패(SlotOutputError)면 같은 요청으로 retries번까지 더 부른다. 버릴 단위가 단계나 갈래 전체인 자리
    (S1 쪼개기, 검색어 만들기)에 쓴다. 성공하면 앞의 실패를 SlotCall.retried에, 끝내 실패하면 모든 시도를
    예외의 attempts에 담는다."""
    attempts: list[dict] = []
    for _ in range(retries + 1):
        try:
            call = call_slot(llm, name, request, **kw)
        except SlotOutputError as e:
            attempts.append({"call_id": e.call_id, "error": str(e)[:200]})
            last = e
            continue
        call.retried = attempts
        return call
    last.attempts = attempts
    raise last


def _shorten(raw: Any, limit: int = 4000) -> Any:
    if raw is None:
        return None
    text = raw if isinstance(raw, str) else repr(raw)
    return text if len(text) <= limit else text[:limit] + "…"
