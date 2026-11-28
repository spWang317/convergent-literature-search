"""학술 문헌 검색을 MCP 도구로 내놓는 서버.

하네스가 쓰는 KCI·OpenAlex 연결(litharness.sources)을 그대로 감싼다. 에이전트(Claude Code, Claude Desktop 등)가
도구로 불러 논문을 찾고 상세 정보를 볼 수 있다. stdio로 돈다.

    .venv-mcp/bin/python mcp_server.py

키는 .env의 KCI_API_KEY, OPENALEX_API_KEY(선택). 응답과 오류에서 키는 가린다.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Literal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from litharness.records import Paper  # noqa: E402
from litharness.sources import KciClient, OpenAlexClient  # noqa: E402

MAX_CALLS = 200          # 서버 한 번 켜는 동안 소스마다 실제 호출 상한
MAX_LIMIT = 25           # 검색 한 번에 돌려주는 최대 건수
ABSTRACT_CHARS = 600     # 검색 결과에 붙이는 초록 길이


def read_env(path: Path) -> dict[str, str]:
    out = dict(os.environ)
    if path.exists():
        for m in re.finditer(r"^([A-Z_]+)=(.*)$", path.read_text(encoding="utf-8"), re.M):
            out.setdefault(m.group(1), m.group(2).strip().strip("\"'"))
    return out


ENV = read_env(HERE / ".env")
_kci: KciClient | None = None
_oa: OpenAlexClient | None = None


def kci() -> KciClient:
    global _kci
    if _kci is None:
        key = ENV.get("KCI_API_KEY", "")
        if not key:
            raise RuntimeError("KCI_API_KEY가 없습니다(.env).")
        _kci = KciClient(key, max_calls=MAX_CALLS, pause=0.2)
    return _kci


def openalex() -> OpenAlexClient:
    global _oa
    if _oa is None:
        _oa = OpenAlexClient(ENV.get("OPENALEX_API_KEY", ""), max_calls=MAX_CALLS)
    return _oa


def summary(p: Paper, abstract_chars: int | None = ABSTRACT_CHARS) -> dict:
    abstract = next((a for a in p.abstracts.values() if a), "")
    if abstract_chars and len(abstract) > abstract_chars:
        abstract = abstract[:abstract_chars] + "…"
    out = {
        "paper_id": p.paper_id,
        "title": p.title,
        "authors": p.authors[:8],
        "year": p.year,
        "journal": p.journal.name if p.journal else "",
        "doi": p.doi,
        "url": p.url,
        "abstract": abstract,
    }
    if p.source == "KCI":
        out["source"] = "KCI(한국학술지인용색인)"
    else:
        out["source"] = "OpenAlex"
    return out


mcp = FastMCP("scholarly-search")


@mcp.tool()
def search_papers(query: str, source: Literal["openalex", "kci"] = "openalex",
                  field: Literal["title", "keyword"] = "title", limit: int = 10) -> dict:
    """학술 논문을 검색한다.

    source: "openalex"(전 세계, 주로 영어) 또는 "kci"(국내 학술지, 한국어).
    field: KCI에서만 쓴다. "title"은 제목 검색, "keyword"는 저자 키워드 검색.
    결과마다 paper_id가 있고, get_paper에 넘기면 전체 초록과 키워드를 볼 수 있다.
    """
    limit = max(1, min(limit, MAX_LIMIT))
    if source == "kci":
        res = kci().search(field, query, limit)
    else:
        res = openalex().search("search", query, limit)
    if res.failed:
        return {"status": "failed", "error": res.error, "papers": []}
    return {"status": res.status, "total": res.total, "papers": [summary(p) for p in res.papers[:limit]]}


@mcp.tool()
def get_paper(paper_id: str) -> dict:
    """논문 하나의 상세 정보(전체 초록, 키워드, 학술지)를 가져온다.

    paper_id는 search_papers가 돌려준 값("kci:ART…" 또는 "openalex:W…").
    """
    src, _, sid = paper_id.partition(":")
    if src == "kci":
        res = kci().detail(sid)
    elif src == "openalex":
        res = openalex().detail(sid)
    else:
        return {"status": "failed", "error": "paper_id는 kci:ART… 또는 openalex:W… 형식이어야 합니다."}
    if res.failed or not res.items:
        return {"status": "failed", "error": res.error or "찾지 못함"}
    p: Paper = res.items[0]
    out = summary(p, abstract_chars=None)
    out["keywords"] = p.keywords
    out["language"] = p.language
    out["citation_count"] = p.citation_count
    return {"status": "ok", "paper": out}


if __name__ == "__main__":
    mcp.run()
