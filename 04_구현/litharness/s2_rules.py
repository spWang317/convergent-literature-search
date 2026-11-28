"""S2 갈래 조사의 규칙 부분.

- 소스 고르기와 몫(b)
- 검색어마다 같은 수 받기와 받으면서 중복 건너뛰기(c)
- 초록 없는 후보 세기(d)
- 글자 일치 검사(f의 규칙 부분)
- 재검색 판단과 새 용어(g)
- 검색어 출처 정하기
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

from .config import Settings
from .pool import BRIDGE, TARGET
from .records import KCI, OK, OPENALEX, Paper
from .textnorm import doi_key, normalize, quote_in, term_key, term_language, title_key, word_count

ORIGIN_SEED, ORIGIN_TERMS, ORIGIN_NEW, ORIGIN_RECHECK = "씨앗", "용어표", "새로 씀", "재검색"
ORIGIN_FIXED, ORIGIN_SEED_FILL = "고정", "씨앗(보충)"   # 규칙이 넣은 대상 이름, 언어가 빈 자리를 채운 씨앗
FIXED_TERM_BRANCHES = (TARGET, BRIDGE)                  # 대상 이름을 검색어에 넣는 갈래


# 소스 고르기 -------------------------------------------------------------------
@dataclass(frozen=True)
class SourceSpec:
    name: str
    language: str
    academy: bool        # 특정 학계의 소스(학계를 가리키는 말은 Settings.academy_markers)


# 첫 구현의 고르기 목록: 연결한 소스만. 후보 소스는 연결할 때 여기에 넣는다.
SOURCE_REGISTRY: tuple[SourceSpec, ...] = (SourceSpec(OPENALEX, "en", False), SourceSpec(KCI, "ko", True))
# 연결하지 않은 후보 소스. 7항 "찾지 않은 것"에 한 줄로 늘 적는다.
NOT_CONNECTED_CANDIDATES = ("PubMed", "arXiv", "Semantic Scholar", "RISS")


@dataclass
class Allocation:
    branch: str
    quotas: dict[str, int]           # 연결된 소스 → 후보 상한
    main: list[str]
    aux: list[str]
    unconnected: list[str]           # 목록에 있으나 연결이 끊긴 소스(7항 "연결 안 된 소스")
    skipped: list[str] = field(default_factory=list)   # 학계를 가리키는 말이 없어 찾지 않은 학계 소스(7항)


def _split_equal(total: int, names: list[str]) -> dict[str, int]:
    if not names:
        return {}
    base, rem = divmod(total, len(names))
    return {n: base + (1 if i < rem else 0) for i, n in enumerate(names)}


# 학계 소스를 정할 때 보는 입력 카드 칸
ACADEMY_FIELDS = ("target", "target_field", "data_and_representation")
# 표시 말 앞에 올 수 있는 것: 글 처음, 빈칸, 여는 괄호·따옴표(전각 포함), 가운뎃점(ㆍ 포함), 쉼표, 빗금, 줄표, 쌍점, 쌍반점
_MARK_START = r"(?:^|(?<=[\s(\[{「『〈《【（\"'“‘·ㆍ,，/\-:;]))"


def academy_text(memo: dict) -> str:
    """위임메모(입력 카드 칸을 복사해 둠)에서 학계 소스를 정할 때 보는 칸을 한 줄로 잇는다."""
    return " ".join(str(memo.get(k) or "") for k in ACADEMY_FIELDS)


def academy_sources(text: str, settings: Settings) -> list[str]:
    """표시 말이 낱말 첫머리에 있는 학계 소스. '외국문학'의 '국문', '중국어'의 '국어'는 세지 않는다."""
    tf = text or ""
    return [src for src, words in settings.academy_markers.items()
            if any(re.search(_MARK_START + re.escape(w), tf, re.IGNORECASE) for w in words)]


def allocate(branch: str, target_field: str, available: Iterable[str] | None = None,
             settings: Settings | None = None, cap: int | None = None,
             registry: tuple[SourceSpec, ...] = SOURCE_REGISTRY, judged: dict | None = None) -> Allocation:
    """갈래의 후보 상한을 소스별로 나눈다. target_field: 학계를 가리키는 말을 찾을 글(academy_text).
    judged: 표시 말이 없을 때 S1이 LLM으로 판정한 학계 소스별 값(True 관련, False 무관, None 판정 실패).

    학계 소스는 글에 그 학계를 가리키는 말이 있거나 judged가 True면 맞는 학계 소스다. 맞지 않는 학계 소스는
    찾지 않는다(skipped). 다만 판정이 실패(None)했으면 빼지 않고 보조로 두며, 남은 소스가 하나도 연결되어
    있지 않아도 빼지 않는다. 대상 이론 갈래는 대상 분야 학계의 소스가 주, 그 밖 갈래는 전 세계 소스가 주. 주 몫은
    round(상한 × 2/3), 보조 몫은 나머지. 무리 안에서는 똑같이 나누고(나머지는 앞 소스부터), 연결이 끊긴
    소스(available에 없는 것)의 몫은 같은 무리의 연결된 소스로, 없으면 다른 무리로 넘긴다. 한 무리가 비면
    상한 전부가 다른 무리로 간다.
    """
    settings = settings or Settings()
    cap = settings.branch_cap if cap is None else cap
    avail = set(available) if available is not None else {s.name for s in registry}
    judged = judged or {}
    academy = set(academy_sources(target_field, settings)) | {s for s, v in judged.items() if v is True}
    unmatched = [s.name for s in registry
                 if s.academy and s.name not in academy and judged.get(s.name, False) is not None]
    kept = tuple(s for s in registry if s.name not in unmatched)
    skipped: list[str] = []
    if unmatched and any(s.name in avail for s in kept):
        registry, skipped = kept, unmatched
    if branch == TARGET and any(s.name in academy for s in registry):
        main = [s.name for s in registry if s.name in academy]
    else:
        main = [s.name for s in registry if not s.academy]
    aux = [s.name for s in registry if s.name not in main]
    if main and aux:
        main_total = round(cap * settings.main_share)
    else:
        main_total = cap if main else 0
    raw = {**_split_equal(main_total, main), **_split_equal(cap - main_total, aux)}
    quotas = {n: raw[n] for n in main + aux if n in avail}
    groups = [main, aux]
    for gi, group in enumerate(groups):
        lost = sum(raw[n] for n in group if n not in avail)
        if not lost:
            continue
        receivers = [n for n in group if n in avail] or [n for n in groups[1 - gi] if n in avail]
        for name, extra in _split_equal(lost, receivers).items():
            quotas[name] += extra
    return Allocation(branch, quotas, main, aux, [n for n in main + aux if n not in avail], skipped)


# 중복 제거 -------------------------------------------------------------------------
def dedup_keys(p: Paper) -> list[str]:
    """KCI ID → DOI → 정리한 제목과 연도. 연도가 없으면 제목 열쇠를 쓰지 않는다."""
    keys = []
    if p.source == KCI and p.source_id:
        keys.append(f"kci:{p.source_id}")
    d = doi_key(p.doi)
    if d:
        keys.append(f"doi:{d}")
    if p.year:
        for t in sorted({title_key(t) for t in [p.title, *p.titles.values()] if t}):
            if t:
                keys.append(f"title:{t}|{p.year}")
    return keys


@dataclass
class Candidate:
    paper: Paper
    source: str
    term: str
    term_origin: str                 # 씨앗 / 용어표 / 새로 씀 / 재검색
    field: str
    round: int = 1
    duplicates: list[str] = field(default_factory=list)   # 하나로 합친 다른 레코드 ID
    also_found_by: list[dict] = field(default_factory=list)   # 바꾸기 전 레코드를 찾은 검색


class Deduper:
    """갈래 하나(재검색 차례 포함)에 하나. 같은 논문이면 이미 받은 후보를 돌려준다."""

    def __init__(self):
        self._index: dict[str, Candidate] = {}

    def match(self, p: Paper) -> Candidate | None:
        for k in dedup_keys(p):
            if k in self._index:
                return self._index[k]
        return None

    def add(self, p: Paper, cand: Candidate) -> None:
        for k in dedup_keys(p):
            self._index.setdefault(k, cand)


@dataclass
class LookupFailure:
    source: str
    term: str
    field: str
    error: str


@dataclass
class CollectReport:
    candidates: list[Candidate] = field(default_factory=list)
    totals: dict[str, int] = field(default_factory=dict)       # "소스|필드|검색어" → 소스가 알려 준 전체 건수
    failures: list[LookupFailure] = field(default_factory=list)
    duplicates_dropped: int = 0
    replaced_for_abstract: int = 0
    broken_records: int = 0          # 소스 응답에서 읽을 수 없어 버린 레코드
    calls: int = 0
    succeeded_lookups: int = 0


class TermStream:
    """검색어 하나(한 소스)의 결과를 쪽 단위로 필요할 때 받는다. 여러 필드는 번갈아 낸다."""

    def __init__(self, client, term: str, origin: str, fields: tuple[str, ...], report: CollectReport):
        self.client, self.term, self.origin, self.report = client, term, origin, report
        self._iters = [(f, client.iter_search(f, term)) for f in fields]
        self._buf: dict[str, list[Paper]] = {f: [] for f in fields}
        self._alive = {f: True for f in fields}
        self._turn = 0

    def _refill(self, f: str, it: Iterator) -> None:
        while self._alive[f] and not self._buf[f]:
            try:
                res = next(it)
            except StopIteration:
                self._alive[f] = False
                return
            self.report.calls += res.calls
            if res.failed:
                self.report.failures.append(LookupFailure(res.source, self.term, f, res.error))
                self._alive[f] = False
                return
            self.report.succeeded_lookups += 1
            self.report.broken_records += getattr(res, "broken_records", 0)
            self.report.totals[f"{res.source}|{f}|{self.term}"] = res.total
            self._buf[f].extend(res.papers)
            if res.status != OK:
                self._alive[f] = False

    def next(self) -> tuple[Paper, str] | None:
        n = len(self._iters)
        for k in range(n):
            f, it = self._iters[(self._turn + k) % n]
            self._refill(f, it)
            if self._buf[f]:
                self._turn = (self._turn + k + 1) % n
                return self._buf[f].pop(0), f
        return None


def collect(client, terms: list[tuple[str, str]], quota: int, fields: tuple[str, ...], deduper: Deduper,
            report: CollectReport | None = None, round_no: int = 1,
            stop: Callable[[], None] | None = None) -> CollectReport:
    """검색어를 돌아가며 한 건씩 새 논문을 받아 quota까지 모은다.

    검색어마다 같은 수를 받고, 나누어떨어지지 않는 몇 건은 앞 검색어부터 하나씩 더 받는다. 결과가 모자란
    검색어의 몫은 남은 검색어가 채운다. 이미 받은 논문(다른 검색어·다른 소스·앞 차례)은 수에 세지 않는다.
    이미 받은 후보에 초록이 없고 새 레코드에 있으면 새 레코드로 바꾼다. terms: [(검색어, 출처)]
    """
    report = report or CollectReport()
    if quota <= 0 or not terms:
        return report
    streams = [TermStream(client, t, o, fields, report) for t, o in terms]
    taken, active = 0, list(streams)
    while taken < quota and active:
        nxt = []
        for s in active:
            if taken >= quota:
                break
            if stop:
                stop()
            while True:
                got = s.next()
                if got is None:
                    break
                paper, f = got
                same = deduper.match(paper)
                if same is not None:
                    report.duplicates_dropped += 1
                    if paper.paper_id != same.paper.paper_id:
                        if same.round == round_no and not same.paper.has_abstract() and paper.has_abstract():
                            # 근거의 "소스와 검색어"가 실제로 이 레코드를 찾은 검색이 되도록 검색 기록도 바꾼다
                            same.duplicates.append(same.paper.paper_id)
                            same.also_found_by.append({"source": same.source, "term": same.term,
                                                       "origin": same.term_origin, "field": same.field,
                                                       "paper_id": same.paper.paper_id})
                            same.paper, same.source, same.term = paper, client.name, s.term
                            same.term_origin, same.field = s.origin, f
                            report.replaced_for_abstract += 1
                        else:
                            same.duplicates.append(paper.paper_id)
                        deduper.add(paper, same)
                    continue
                c = Candidate(paper, client.name, s.term, s.origin, f, round_no)
                deduper.add(paper, c)
                report.candidates.append(c)
                taken += 1
                nxt.append(s)
                break
        active = nxt
    return report


# 거르기 --------------------------------------------------------------------------
def split_by_abstract(cands: list[Candidate]) -> tuple[list[Candidate], dict[str, int]]:
    """초록 있는 후보와, 소스별 초록 없는 후보 수. KCI는 원어·영어 초록만 센다."""
    keep, missing = [], Counter()
    for c in cands:
        if c.paper.has_abstract():
            keep.append(c)
        else:
            missing[c.source] += 1
    return keep, dict(missing)


# 글자 일치 검사 -------------------------------------------------------------------
MAX_QUOTE_SENTENCES = 2
_SENT_END = re.compile(r"(?<!\d)[.?!。？！](?=\s|$|[\"'”’)\]])")


def sentence_count(text: str) -> int:
    """문장 끝 표시(. ? ! 。)의 수. 숫자 사이의 점(3.5)은 세지 않는다. 끝 표시가 없으면 한 문장."""
    t = normalize(text)
    return max(1, len(_SENT_END.findall(t)))


def check_quotes(quotes: list[str], paper: Paper) -> tuple[list[str], list[dict]]:
    """(통과한 근거 문장, 버린 문장과 이유). KCI는 원어 또는 영어 초록과 대조한다.
    버리는 경우: 초록에 글자 그대로 없음, 두 문장 초과("한두 문장"), 초록 전체를 통째로 옮김."""
    abstracts = paper.match_abstracts()
    whole = {normalize(a) for a in abstracts}
    ok, bad = [], []
    for q in quotes:
        if not quote_in(q, abstracts):
            bad.append({"quote": q, "reason": "초록에 없음"})
        elif normalize(q) in whole:
            bad.append({"quote": q, "reason": "초록 전체"})
        elif sentence_count(q) > MAX_QUOTE_SENTENCES:
            bad.append({"quote": q, "reason": "두 문장 초과"})
        else:
            ok.append(q)
    return ok, bad


# 검색어 출처 --------------------------------------------------------------------
def complete_terms(branch: str, memo: dict, terms: list[dict], max_words: int) -> tuple[list[dict], list[dict]]:
    """LLM 검색어(출처를 정한 것)에 규칙이 더한다. (검색어, 뺀 것)
    - 대상 이론·다리 갈래: 위임메모의 target_terms(입력 카드 '대상'의 검색용 이름)를 맨 앞에 출처 "고정"으로.
      같은 말이 LLM 검색어에 있으면 하나로 둔다. 언어별 상한에 세지 않는다.
    - 모든 갈래: 한 언어의 검색어가 하나도 없으면 그 언어 씨앗의 첫 번째(낱말 수 규칙을 지키는 것)를
      출처 "씨앗(보충)"으로 더한다."""
    fixed, dropped = [], []
    if branch in FIXED_TERM_BRANCHES:
        for lang in ("ko", "en"):
            t = " ".join(((memo.get("target_terms") or {}).get(lang) or "").split())
            if not t:
                continue
            if word_count(t) > max_words:
                dropped.append({"term": t, "reason": f"{max_words}낱말 초과(고정)"})
                continue
            fixed.append({"term": t, "lang": term_language(t), "origin": ORIGIN_FIXED})
    keys = {term_key(t["term"]) for t in fixed}
    out = fixed + [t for t in terms if term_key(t["term"]) not in keys]
    for lang, seeds in (("ko", memo.get("seeds_ko") or []), ("en", memo.get("seeds_en") or [])):
        if any(t["lang"] == lang for t in out):
            continue
        for s in seeds:
            s = " ".join(s.split())
            if s and word_count(s) <= max_words and term_language(s) == lang:
                out.append({"term": s, "lang": lang, "origin": ORIGIN_SEED_FILL})
                break
    return out, dropped


def term_origin(term: str, memo: dict, term_tables: list[dict]) -> str:
    """규칙이 정한다: 씨앗과 같으면 씨앗, 구독한 용어표의 용어·다른 이름과 같으면 용어표, 아니면 새로 씀."""
    k = term_key(term)
    seeds = {term_key(s) for s in list(memo.get("seeds_ko") or []) + list(memo.get("seeds_en") or [])}
    if k in seeds:
        return ORIGIN_SEED
    table = {term_key(x) for t in term_tables for e in t.get("entries", [])
             for x in [e.get("term", "")] + list(e.get("aliases") or [])}
    return ORIGIN_TERMS if k in table else ORIGIN_NEW


# 재검색 -------------------------------------------------------------------------
def needs_recheck(n_evidence_papers: int, settings: Settings) -> bool:
    return n_evidence_papers < settings.recheck_min_papers


_PAREN = re.compile(r"^(?P<a>[^()（）]+)[(（](?P<b>[^()（）]+)[)）]\s*$")


def split_keyword(kw: str) -> list[str]:
    """KCI 키워드 "한국어 교사(Korean language teacher)"는 두 말로 나눈다."""
    kw = (kw or "").strip()
    m = _PAREN.match(kw)
    parts = [m.group("a"), m.group("b")] if m else [kw]
    return [" ".join(x.split()) for x in parts if x.strip()]


def new_terms(keyword_lists: list[list[str]], used_terms: Iterable[str], settings: Settings) -> list[tuple[str, str]]:
    """관련도 1점 이상 후보들의 키워드에서 새 용어: 이미 쓴 검색어를 빼고, 낱말 수 상한 이하만,
    여러 후보에 나온 순(같으면 먼저 나온 순)으로 언어별 상한까지. [(용어, 언어)]"""
    used = {term_key(t) for t in used_terms}
    counts: Counter = Counter()
    first: dict[str, int] = {}
    shown: dict[str, str] = {}
    for kws in keyword_lists:
        here = set()
        for kw in kws:
            for part in split_keyword(kw):
                k = term_key(part)
                if not k or k in used or k in here or word_count(part) > settings.max_term_words:
                    continue
                here.add(k)
                counts[k] += 1
                first.setdefault(k, len(first))
                shown.setdefault(k, part)
    out, per_lang = [], Counter()
    for k in sorted(counts, key=lambda x: (-counts[x], first[x])):
        lang = term_language(shown[k])
        if per_lang[lang] < settings.max_terms_per_lang:
            per_lang[lang] += 1
            out.append((shown[k], lang))
    return out


def detail_targets(scored: list[tuple[Candidate, int]], settings: Settings) -> list[Candidate]:
    """키워드를 상세 조회로 받아야 하는 후보: 관련도 1점 이상, 키워드가 채워지지 않은 것,
    관련도 높은 순(같으면 받은 순)으로 상한까지."""
    need = [(c, s) for c, s in scored if s >= settings.recheck_term_min_score and not c.paper.detail_loaded]
    need.sort(key=lambda cs: -cs[1])
    return [c for c, _ in need[:settings.recheck_detail_max]]
