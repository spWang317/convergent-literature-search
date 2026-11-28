"""OpenAlex 연결: 검색, 초록 복원, 키워드, 학술지 정보, 인용한·인용된 논문 조회.

요청에 이메일·이름을 넣지 않는다. 키가 있으면 api_key 매개변수로 붙이고 기록에서는 가린다.
받는 필드는 쓰는 것만 고른다(select). 전체 레코드는 위치 목록이 길어 한 쪽이 수 MB가 된다.
"""
from __future__ import annotations

import json
import urllib.parse
from pathlib import Path
from typing import Iterator

from ..records import EMPTY, FAILED, OK, OPENALEX, Journal, LookupResult, Paper, Reference, SearchResult
from .transport import Caller, Transport, Verdict

BASE = "https://api.openalex.org/"
PAGE_SIZE = 50          # 큰 쪽(100건, 수백 KB)은 중간에 잘린 채 오는 일이 있어 줄인다
FIELDS = ("search",)   # 제목·초록·본문을 함께 보는 search 하나
IDS_PER_FILTER = 50
SELECT = ",".join([
    "id", "doi", "title", "display_name", "publication_year", "language", "type", "authorships",
    "primary_location", "biblio", "abstract_inverted_index", "keywords", "topics", "cited_by_count",
    "referenced_works",
])


def restore_abstract(inv: dict | None) -> str:
    """abstract_inverted_index(낱말 → 위치 목록)를 원래 순서의 문장으로 되돌린다."""
    if not inv:
        return ""
    pos: dict[int, str] = {}
    for word, idxs in inv.items():
        for i in idxs or []:
            pos[int(i)] = word
    return " ".join(pos[i] for i in sorted(pos))


def short_id(oa_id: str | None) -> str:
    if not oa_id:
        return ""
    return oa_id.rstrip("/").rsplit("/", 1)[-1]


def parse_work(w: dict) -> Paper:
    wid = short_id(w.get("id"))
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    issns = list(src.get("issn") or [])
    if src.get("issn_l") and src["issn_l"] not in issns:
        issns.insert(0, src["issn_l"])
    cats = []
    for t in (w.get("topics") or [])[:1]:
        parts = [((t.get(k) or {}).get("display_name") or "") for k in ("domain", "field", "subfield")]
        if any(parts):
            cats.append(" > ".join(p for p in parts if p))
    biblio = w.get("biblio") or {}
    fp, lp = biblio.get("first_page") or "", biblio.get("last_page") or ""
    abstract = restore_abstract(w.get("abstract_inverted_index"))
    return Paper(
        paper_id=f"openalex:{wid}", source=OPENALEX, source_id=wid,
        title=w.get("title") or w.get("display_name") or "",
        authors=[((a.get("author") or {}).get("display_name") or "") for a in (w.get("authorships") or [])
                 if (a.get("author") or {}).get("display_name")],
        year=str(w.get("publication_year") or ""), volume=biblio.get("volume") or "",
        issue=biblio.get("issue") or "", pages=f"{fp}-{lp}" if fp and lp else fp,
        doi=w.get("doi") or "", url=loc.get("landing_page_url") or w.get("id") or "",
        abstracts={"original": abstract} if abstract else {},
        keywords=[k.get("display_name") for k in (w.get("keywords") or []) if k.get("display_name")],
        journal=Journal(name=src.get("display_name") or "", publisher=src.get("host_organization_name") or "",
                        issns=issns, source_journal_id=short_id(src.get("id")), categories=cats),
        language=w.get("language") or "", citation_count=w.get("cited_by_count"),
        referenced_ids=[short_id(x) for x in (w.get("referenced_works") or [])],
        detail_loaded=True, raw=w,
    )


DAILY_BUDGET_MARKERS = (b"daily_budget", b"Insufficient budget")


def is_daily_budget(status: int, body: bytes) -> bool:
    """하루 예산이 다 됐다는 429(본문 reason "daily_budget" 또는 "Insufficient budget"). 초당 제한 429와 다르다."""
    return status == 429 and any(m in (body or b"") for m in DAILY_BUDGET_MARKERS)


def check(status: int, body: bytes) -> Verdict:
    if is_daily_budget(status, body):
        # 같은 날에는 다시 보내도 같은 답이다. 다시 시도하지 않고 조회 실패(예산 소진)로 적는다
        return Verdict(f"예산 소진: HTTP 429: {body[:200].decode('utf-8', 'replace')}", retry=False)
    if status != 200:
        return Verdict(f"HTTP {status}: {body[:200].decode('utf-8', 'replace')}")
    try:
        d = json.loads(body)
    except ValueError as e:
        return Verdict(f"JSON 해석 실패: {e}")
    if not isinstance(d, dict) or ("results" not in d and "id" not in d):
        return Verdict("results도 id도 없음")
    return Verdict()


class OpenAlexClient:
    name = OPENALEX
    fields = FIELDS

    def __init__(self, api_key: str = "", transport: Transport | None = None, raw_dir: Path | None = None,
                 max_calls: int | None = None, pause: float = 0.2, **caller_kw):
        self._key = api_key
        self.caller = Caller(OPENALEX, transport=transport, secrets=[api_key] if api_key else [], raw_dir=raw_dir,
                             max_calls=max_calls, pause=pause, ext=".json", **caller_kw)

    def __repr__(self) -> str:
        return f"OpenAlexClient(calls={self.caller.calls})"

    @property
    def secrets(self) -> list[str]:
        return [self._key] if self._key else []

    def _get(self, path: str, tag: str, **params) -> tuple[dict | None, int, str]:
        if self._key:
            params["api_key"] = self._key
        url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
        body, calls, err = self.caller.get(url, tag, check)
        return (json.loads(body) if body is not None else None), calls, err

    # 검색 -----------------------------------------------------------------
    def search_page(self, field: str, term: str, page: int = 1, size: int = PAGE_SIZE) -> SearchResult:
        if field not in FIELDS:
            raise ValueError(f"OpenAlex 검색 필드는 {FIELDS}")
        d, calls, err = self._get("works", f"search_{term}_p{page}", search=term, **{"per-page": str(size)},
                                  page=str(page), select=SELECT)
        if d is None:
            return SearchResult(OPENALEX, term, field, FAILED, calls=calls, error=err)
        papers = [parse_work(w) for w in d.get("results") or []]
        total = int((d.get("meta") or {}).get("count") or 0)
        return SearchResult(OPENALEX, term, field, OK if papers else EMPTY, total=total if papers else 0,
                            papers=papers, calls=calls)

    def iter_search(self, field: str, term: str) -> Iterator[SearchResult]:
        page, got = 1, 0
        while True:
            res = self.search_page(field, term, page)
            yield res
            if res.status != OK:
                return
            got += len(res.papers)
            if got >= res.total:
                return
            page += 1

    def search(self, field: str, term: str, max_records: int) -> SearchResult:
        total = SearchResult(OPENALEX, term, field, EMPTY)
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

    # 조회 -----------------------------------------------------------------
    def detail(self, work_id: str) -> LookupResult:
        wid = short_id(work_id)
        d, calls, err = self._get(f"works/{wid}", f"work_{wid}", select=SELECT)
        if d is None:
            return LookupResult(OPENALEX, "detail", wid, FAILED, calls=calls, error=err)
        return LookupResult(OPENALEX, "detail", wid, OK, items=[parse_work(d)], total=1, calls=calls)

    def works_by_ids(self, ids: list[str]) -> LookupResult:
        res = LookupResult(OPENALEX, "works", ",".join(ids[:3]), EMPTY)
        for i in range(0, len(ids), IDS_PER_FILTER):
            chunk = [short_id(x) for x in ids[i:i + IDS_PER_FILTER]]
            d, calls, err = self._get("works", f"ids_{i}", filter="openalex_id:" + "|".join(chunk),
                                      **{"per-page": str(len(chunk))}, select=SELECT)
            res.calls += calls
            if d is None:
                res.status, res.error = FAILED, err
                return res
            res.items += [parse_work(w) for w in d.get("results") or []]
        res.total = len(res.items)
        if res.items:
            res.status = OK
        return res

    def referenced(self, work_id: str, limit: int = 50, referenced_ids: list[str] | None = None) -> LookupResult:
        """이 논문이 인용한 논문(limit건까지). referenced_ids를 주면 논문 조회를 건너뛴다."""
        wid = short_id(work_id)
        calls = 0
        if referenced_ids is None:
            det = self.detail(wid)
            calls = det.calls
            if det.status != OK:
                return LookupResult(OPENALEX, "referenced", wid, FAILED, calls=calls, error=det.error)
            referenced_ids = det.items[0].referenced_ids
        if not referenced_ids:
            return LookupResult(OPENALEX, "referenced", wid, EMPTY, calls=calls)
        got = self.works_by_ids(referenced_ids[:limit])
        got.kind, got.target, got.calls = "referenced", wid, got.calls + calls
        got.total = len(referenced_ids)
        return got

    def citing(self, work_id: str, limit: int = 50) -> LookupResult:
        """이 논문을 인용한 논문(limit건까지)."""
        wid = short_id(work_id)
        d, calls, err = self._get("works", f"citing_{wid}", filter=f"cites:{wid}",
                                  **{"per-page": str(min(limit, 200))}, select=SELECT)
        if d is None:
            return LookupResult(OPENALEX, "citing", wid, FAILED, calls=calls, error=err)
        items = [parse_work(w) for w in (d.get("results") or [])][:limit]
        return LookupResult(OPENALEX, "citing", wid, OK if items else EMPTY, items=items,
                            total=int((d.get("meta") or {}).get("count") or 0), calls=calls)

    def journal(self, source_id: str) -> LookupResult:
        """학술지 정보: 이름, ISSN, 발행처, 홈페이지, 논문 수, 연도별 수, 주제 분포."""
        sid = short_id(source_id)
        d, calls, err = self._get(f"sources/{sid}", f"source_{sid}")
        if d is None:
            return LookupResult(OPENALEX, "journal", sid, FAILED, calls=calls, error=err)
        info = {"source_journal_id": short_id(d.get("id")), "name": d.get("display_name") or "",
                "issn_l": d.get("issn_l") or "", "issns": d.get("issn") or [],
                "publisher": d.get("host_organization_name") or "", "homepage_url": d.get("homepage_url") or "",
                "type": d.get("type") or "", "works_count": d.get("works_count"),
                "counts_by_year": d.get("counts_by_year") or [],
                "topics": [{"name": t.get("display_name"), "count": t.get("count"),
                            "field": (t.get("field") or {}).get("display_name"),
                            "domain": (t.get("domain") or {}).get("display_name")} for t in (d.get("topics") or [])]}
        return LookupResult(OPENALEX, "journal", sid, OK, items=[info], total=1, calls=calls)


def as_references(papers: list[Paper]) -> list[Reference]:
    return [Reference(title=p.title, authors=", ".join(p.authors[:3]), journal=p.journal.name, year=p.year,
                      doi=p.doi, openalex_id=p.source_id) for p in papers]
