"""하네스를 MCP 도구로 내놓는 서버.

조사 도구(하네스 방식): prepare_survey, find_evidence(harness_tools.py). 검색 부품: search_papers, get_paper.

하네스가 쓰는 KCI·OpenAlex 연결(litharness.sources)을 그대로 감싼다. 에이전트(Claude Code, Claude Desktop 등)가
도구로 불러 논문을 찾고 상세 정보를 볼 수 있다. stdio로 돈다.

    .venv-mcp/bin/python mcp/server.py

키는 .env의 KCI_API_KEY, OPENALEX_API_KEY(선택). 응답과 오류에서 키는 가린다.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Literal

HERE = Path(__file__).resolve().parent.parent   # 04_구현
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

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
            out[m.group(1)] = m.group(2).strip().strip("\"'")  # .env가 환경변수보다 앞선다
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


@mcp.tool()
def prepare_survey(target: str = "", target_field: str = "", data_and_representation: str = "", question: str = "",
                   intended_method: str = "", conditions: str = "", no_method_in_mind: bool = False) -> dict:
    """융합 연구 물음의 선행연구 조사를 준비한다(하네스 방식).

    입력 칸: target(대상), target_field(대상 분야), data_and_representation(자료와 표현), question(물음)은 필수,
    intended_method(염두에 둔 방법)와 conditions(조건)는 선택. 사용자의 첫 요청이 모호하면 아는 칸만 채워 부른다.
    빈 칸이 있으면 조사를 시작하지 않고 status="needs_input"과 사용자에게 물을 질문(ask_user)을 돌려준다.
    그때는 추측해 채우지 말고 사용자에게 그대로 물어 답을 받은 뒤 다시 부른다.
    칸이 다 차면 물음을 다섯 갈래(방법, 대상 이론, 다리, 전제, 판정)의 질문으로 나누고 survey_id를 돌려준다.
    """
    from harness_tools import prepare_survey as _p
    return _p(target, target_field, data_and_representation, question, intended_method, conditions, no_method_in_mind)


@mcp.tool()
def find_evidence(survey_id: str, branch: Literal["method", "target_theory", "bridge", "premise", "criteria"],
                  max_items: int = 12) -> dict:
    """prepare_survey로 나눈 갈래 하나를 조사해, 근거 확인을 통과한 근거만 돌려준다(한 갈래에 1~3분).

    근거는 논문 초록에서 글자 그대로 옮긴 문장(quotes)과 그 논문 서지다. bridge(다리)와 criteria(판정)는
    method와 target_theory가 끝난 뒤에 돌고, 아직이면 먼저 돌린다.
    """
    from harness_tools import find_evidence as _f
    return _f(survey_id, branch, max_items)


if __name__ == "__main__":
    mcp.run()
