"""KCI Open API 연결: 제목·키워드 검색, 상세 조회, 참고문헌 조회.

- 검색(articleSearch)은 title, keyword 필드를 쓴다. 초록 필드는 소스가 오류를 낸다.
- 검색 응답에는 키워드와 ISSN이 없고 연구분야는 맨 아래 분류만 온다. 상세(articleDetail)에는 키워드,
  ISSN, journal-id, 등재 구분, 연구분야 전체, 칸이 나뉜 참고문헌(referenceInfo)이 있다.
- 0건은 total 없이 resultMsg "No Data"로 온다. 다른 resultMsg는 요청 오류라 다시 시도하지 않는다.
- 한 번에 받는 건수(displayCount)는 10보다 작게 줄 수 없어 늘 100으로 받는다.
- 응답의 <inputData><key>에 요청한 키가 되돌아온다. 본문은 Caller가 가린 뒤 읽고, 원자료로는 <record>만 남긴다.
"""
from __future__ import annotations

import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

from ..records import EMPTY, FAILED, KCI, OK, Journal, LookupResult, Paper, Reference, SearchResult
from .transport import Caller, Transport, Verdict

ENDPOINT = "https://open.kci.go.kr/po/openapi/openApiSearch.kci"
PAGE_SIZE = 100
FIELDS = ("title", "keyword")
NO_DATA = "no data"


def load_key(env_path: Path | None = None) -> str:
    """KCI_API_KEY를 환경변수 또는 .env에서 읽는다. 값을 출력하지 않는다."""
    key = os.environ.get("KCI_API_KEY", "").strip()
    if not key and env_path and Path(env_path).exists():
        m = re.search(r"^KCI_API_KEY=(.*)$", Path(env_path).read_text(encoding="utf-8"), re.M)
        key = m.group(1).strip().strip("\"'") if m else ""
    if not key:
        raise RuntimeError("KCI_API_KEY가 없습니다.")
    return key


def _t(el: ET.Element | None, path: str) -> str:
    if el is None:
        return ""
    return (el.findtext(path) or "").strip()


def check(status: int, body: bytes) -> Verdict:
    if status != 200:
        return Verdict(f"HTTP {status}")
    try:
        root = ET.fromstring(body)
    except ET.ParseError as e:
        return Verdict(f"XML 해석 실패: {e}")
    out = root.find("outputData")
    if out is None:
        return Verdict("outputData 없음")
    if out.find("record") is not None or out.find("result/total") is not None:
        return Verdict()
    msg = _t(out, "result/resultMsg")
    if msg.lower() == NO_DATA:
        return Verdict()
    if msg:
        return Verdict(f"소스 오류: {msg[:200]}", retry=False)
    return Verdict("레코드도 결과 메시지도 없음")


def _authors(ai: ET.Element) -> list[str]:
    out = []
    for a in ai.findall("author-group/author"):
        name = (a.findtext("name") or "").strip() if a.find("name") is not None else (a.text or "").strip()
        if name:
            out.append(name)
    return out


def parse_reference(ref: ET.Element) -> Reference:
    return Reference(title=_t(ref, "title"), authors=_t(ref, "author"), journal=_t(ref, "journal-name"),
                     year=_t(ref, "pubi-year") or _t(ref, "pub-year"), doi=_t(ref, "doi"),
                     kci_id=ref.get("arti-id") or "", type_name=ref.get("type-name") or "")


def parse_record(rec: ET.Element) -> Paper:
    ji, ai = rec.find("journalInfo"), rec.find("articleInfo")
    if ai is None:
        raise ValueError("record에 articleInfo가 없음")
    art_id = ai.get("article-id") or ""
    titles = {t.get("lang") or "": (t.text or "").strip() for t in ai.findall("title-group/article-title")}
    titles = {k: v for k, v in titles.items() if v}
    abstracts = {a.get("lang") or "": (a.text or "").strip() for a in ai.findall("abstract-group/abstract")}
    abstracts = {k: v for k, v in abstracts.items() if v}
    detail = ai.find("keyword-group") is not None or (ji is not None and ji.find("issn") is not None)
    keywords = [(k.text or "").strip() for k in ai.findall("keyword-group/keyword") if (k.text or "").strip()]
    cat = _t(ai, "article-categories")
    fpage, lpage = _t(ai, "fpage"), _t(ai, "lpage")
    cc = _t(ai, "citation-count")
    return Paper(
        paper_id=f"kci:{art_id}", source=KCI, source_id=art_id,
        title=titles.get("original") or titles.get("foreign") or titles.get("english") or "",
        titles=titles, authors=_authors(ai), year=_t(ji, "pub-year"), volume=_t(ji, "volume"),
        issue=_t(ji, "issue"), pages=f"{fpage}-{lpage}" if fpage and lpage else fpage,
        doi=_t(ai, "doi"), url=_t(ai, "url"), abstracts=abstracts, keywords=keywords,
        journal=Journal(name=_t(ji, "journal-name"), publisher=_t(ji, "publisher-name"),
                        issns=[i for i in [_t(ji, "issn")] if i],
                        source_journal_id=(ji.get("journal-id") or "") if ji is not None else "",
                        registration=_t(ji, "kci-registration"), categories=[cat] if cat else []),
        language=_t(ai, "article-language"), citation_count=int(cc) if cc.isdigit() else None,
        references=[parse_reference(r) for r in rec.findall("referenceInfo/reference")],
        detail_loaded=detail, raw=ET.tostring(rec, encoding="unicode"),
    )


def parse_records(recs: list[ET.Element]) -> tuple[list[Paper], int]:
    """레코드마다 읽고, 읽을 수 없는 레코드는 버리고 센다(쪽 전체를 버리지 않음)."""
    papers, broken = [], 0
    for r in recs:
        try:
            papers.append(parse_record(r))
        except (ValueError, AttributeError, TypeError):
            broken += 1
    return papers, broken


class KciClient:
    """KCI 연결. transport와 sleep을 바꿔 넣으면 네트워크 없이 시험할 수 있다."""

    name = KCI
    fields = FIELDS

    def __init__(self, key: str, transport: Transport | None = None, raw_dir: Path | None = None,
                 max_calls: int | None = None, pause: float = 0.4, **caller_kw):
        self._key = key
        self.caller = Caller(KCI, transport=transport, secrets=[key], raw_dir=raw_dir, max_calls=max_calls,
                             pause=pause, ext=".xml", **caller_kw)

    def __repr__(self) -> str:
        return f"KciClient(calls={self.caller.calls})"

    @property
    def secrets(self) -> list[str]:
        return [self._key]

    def _get(self, tag: str, **params) -> tuple[ET.Element | None, int, str]:
        url = ENDPOINT + "?" + urllib.parse.urlencode({**params, "key": self._key})
        body, calls, err = self.caller.get(url, tag, check)
        if body is None:
            return None, calls, err
        return ET.fromstring(body).find("outputData"), calls, ""

    # 검색 -----------------------------------------------------------------
    def search_page(self, field: str, term: str, page: int = 1, size: int = PAGE_SIZE) -> SearchResult:
        if field not in FIELDS:
            raise ValueError(f"KCI 검색 필드는 {FIELDS}")
        out, calls, err = self._get(f"search_{field}_{term}_p{page}", apiCode="articleSearch", **{field: term},
                                    displayCount=str(size), page=str(page))
        if out is None:
            return SearchResult(KCI, term, field, FAILED, calls=calls, error=err)
        papers, broken = parse_records(out.findall("record"))
        total = int(_t(out, "result/total") or 0)
        return SearchResult(KCI, term, field, OK if papers or broken else EMPTY, total=total,
                            papers=papers, calls=calls, broken_records=broken)

    def iter_search(self, field: str, term: str) -> Iterator[SearchResult]:
        """쪽을 하나씩 넘긴다. 실패한 쪽은 그 결과를 내고 끝난다."""
        page, got = 1, 0
        while True:
            res = self.search_page(field, term, page)
            yield res
            if res.status != OK:
                return
            got += len(res.papers) + res.broken_records
            if got >= res.total:
                return
            page += 1

    def search(self, field: str, term: str, max_records: int) -> SearchResult:
        """max_records건까지. 쪽을 넘기다 실패하면 받은 쪽까지 두고 조회 실패로 적는다."""
        total = SearchResult(KCI, term, field, EMPTY)
        for res in self.iter_search(field, term):
            total.calls += res.calls
            if res.failed:
                total.status, total.error = FAILED, res.error
                break
            if res.papers:
                total.status, total.total = OK, res.total
                total.papers += res.papers
            if len(total.papers) >= max_records:
                break
        total.papers = total.papers[:max_records]
        return total

    # 상세·참고문헌 ---------------------------------------------------------
    def detail(self, article_id: str) -> LookupResult:
        """상세 조회. items[0]은 키워드·ISSN·등재·연구분야·참고문헌이 채워진 Paper."""
        out, calls, err = self._get(f"detail_{article_id}", apiCode="articleDetail", id=article_id)
        if out is None:
            return LookupResult(KCI, "detail", article_id, FAILED, calls=calls, error=err)
        papers, broken = parse_records(out.findall("record"))
        if broken and not papers:
            return LookupResult(KCI, "detail", article_id, FAILED, calls=calls, error="레코드를 읽을 수 없음")
        for p in papers:
            p.detail_loaded = True
        return LookupResult(KCI, "detail", article_id, OK if papers else EMPTY, items=papers, total=len(papers),
                            calls=calls)

    def references(self, article_id: str, max_records: int = 1000) -> LookupResult:
        """참고문헌 조회(referenceSearch). 한 줄 문자열만 주므로 S4는 상세 조회의 참고문헌을 쓴다."""
        res = LookupResult(KCI, "references", article_id, EMPTY)
        page = 1
        while True:
            out, calls, err = self._get(f"refs_{article_id}_p{page}", apiCode="referenceSearch", id=article_id,
                                        displayCount=str(PAGE_SIZE), page=str(page))
            res.calls += calls
            if out is None:
                res.status, res.error = FAILED, err if page == 1 else f"{page}쪽: {err}"
                return res
            res.total = int(_t(out, "result/total") or 0)
            recs = out.findall("record")
            res.items += [Reference(text=(r.text or "").strip()) for r in recs]
            if res.items:
                res.status = OK
            if not recs or len(res.items) >= min(res.total, max_records):
                break
            page += 1
        res.items = res.items[:max_records]
        return res

    def enrich(self, paper: Paper) -> tuple[Paper, LookupResult]:
        """검색 레코드에 상세의 키워드·ISSN·등재·연구분야·참고문헌을 붙인다. 제목·초록은 검색 것을 둔다."""
        res = self.detail(paper.source_id)
        if res.status != OK:
            return paper, res
        d = res.items[0]
        merged = Paper.from_dict({**paper.to_dict(), "raw": None})
        merged.raw = paper.raw
        merged.keywords, merged.journal, merged.references = d.keywords, d.journal, d.references
        merged.language = d.language or merged.language
        merged.detail_loaded = True
        for k, v in d.abstracts.items():
            merged.abstracts.setdefault(k, v)
        return merged, res
