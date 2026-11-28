"""자리의 입력 자료형을 LLM에 보내는 사용자 메시지(JSON 글)로 바꾼다.

보내는 것은 입력 카드의 내용, 규칙이 붙인 고정 문장(경계, 답한다의 뜻), 검색 결과(서지, 초록, 키워드)뿐이다.
원자료(raw), 소스의 검색 기록, 저자 이름은 보내지 않는다(판정에 필요 없고 입력을 키우기 때문).
S3에는 입력 카드의 대상·물음을 보내지 않는다(방법 갈래만 "자료와 표현"을 남김). "이 연구의 자료에 쓰인 것이
아님"으로 좁게 판정하지 않게 하려는 것이다.
"""
from __future__ import annotations

import json
from typing import Any

from ..pool import METHOD
from ..s1_rules import ANSWER_SCOPE

MEMO_KEYS = ("branch", "question", "premises", "seeds_ko", "seeds_en", "boundary", "answer_scope", "target",
             "data_and_representation", "research_question", "target_field", "conditions", "intended_method")
S3_MEMO_KEYS = ("branch", "question", "premises", "boundary", "answer_scope")
# 용어표 자리에 넣는 초록의 글자 수(None이면 초록 전체). 입력이 크면 자리 구현이 논문 묶음을 나눠 부른다.
TERMS_ABSTRACT_CHARS: int | None = None
TERM_TABLE_MAX_ENTRIES = 40     # 검색어 자리에 넣는 다른 갈래 용어 수 상한


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if v not in (None, "", [])}


def memo_view(memo: dict, keys=MEMO_KEYS) -> dict:
    return {k: memo[k] for k in keys if memo.get(k) not in (None, "", [])}


def paper_view(p: dict, abstract_chars: int | None = None) -> dict:
    out = {"paper_id": p.get("paper_id"), "title": p.get("title")}
    other = {k: v for k, v in (p.get("titles") or {}).items() if v and v != p.get("title")}
    if other:
        out["other_titles"] = other
    abstracts = p.get("abstracts") or {}
    if abstract_chars is not None:
        out["abstracts"] = {k: v[:abstract_chars] for k, v in abstracts.items() if v}
    else:
        out["abstracts"] = abstracts
    if p.get("keywords"):
        out["keywords"] = p["keywords"]
    return out


def evidence_view(ev: dict) -> dict:
    """S3·S5에 보내는 근거: 서지(저자 제외), 근거 문장, 뜻풀이, 갈래별 표시."""
    bib = ev.get("bibliography") or {}
    journal = bib.get("journal")
    out = {"evidence_id": ev.get("evidence_id"), "branch": ev.get("branch"),
           "title": bib.get("title"), "year": bib.get("year"),
           "journal": journal.get("name") if isinstance(journal, dict) else journal,
           "quotes": ev.get("quotes"), "paraphrase": ev.get("paraphrase")}
    if ev.get("proximity"):
        out["proximity"] = ev["proximity"]
    if ev.get("premise_numbers"):
        out["premise_numbers"] = ev["premise_numbers"]
    if ev.get("s3_reasons"):
        out["s3_reasons"] = ev["s3_reasons"]          # 전제 근거: 지지·반박과 근거가 다룬 대상을 쓰기 위해
    return _clean(out)


def s3_memo_view(memo: dict) -> dict:
    out = memo_view(memo, S3_MEMO_KEYS)
    if memo.get("branch") == METHOD and memo.get("data_and_representation"):
        out["data_and_representation"] = memo["data_and_representation"]
    return out


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)


def render(slot: str, req: Any) -> str:
    if slot == "s1_split":
        body = {"입력 카드": _clean(dict(req.card))}
        if ANSWER_SCOPE:
            body["갈래별 답한다의 뜻(answer_scope)"] = dict(ANSWER_SCOPE)
        return _dump(body)
    if slot == "s1_sources":
        return _dump({"입력 카드": _clean(dict(req.card))})
    if slot == "s2_queries":
        tables = []
        for t in req.term_tables:
            for e in (t.get("entries") or [])[:TERM_TABLE_MAX_ENTRIES]:
                tables.append({"term": e.get("term"), "aliases": e.get("aliases") or []})
        return _dump({"갈래": req.branch, "언어별 상한": req.max_per_lang, "위임메모": memo_view(req.memo),
                      "다른 갈래의 용어표": tables})
    if slot == "s2_relevance":
        return _dump({"갈래": req.branch, "갈래 질문": req.question, "위임메모": memo_view(req.memo),
                      "논문 묶음": [paper_view(p) for p in req.papers]})
    if slot == "s2_extract":
        prem = [{"no": i, "text": t} for i, t in enumerate(req.premises, 1)]
        p = req.paper
        return _dump({"갈래": req.branch, "갈래 질문": req.question, "전제": prem, "위임메모": memo_view(req.memo),
                      "논문": {"paper_id": p.get("paper_id"), "title": p.get("title"),
                               "abstracts": p.get("abstracts") or {}}})
    if slot == "s2_terms":
        papers = [paper_view(p, TERMS_ABSTRACT_CHARS) for p in req.papers]
        return _dump({"갈래": req.branch, "갈래 질문": req.question, "논문들": papers})
    if slot == "s3_judge":
        ev = req.evidence
        view = evidence_view(ev)
        view["abstracts"] = ev.get("abstracts") or {}
        body = {"위임메모": s3_memo_view(req.memo), "근거": view}
        if req.other_memos:
            body["다른 갈래"] = [{"branch": b, **_clean(dict(m))} for b, m in req.other_memos.items()]
        return _dump(body)
    if slot == "s5_write":
        memos = {b: {k: m.get(k) for k in ("question", "premises", "not_applicable") if m.get(k)}
                 for b, m in req.memos.items()}
        body = {"입력 카드": _clean(dict(req.input_card)), "위임메모": memos,
                "통과한 근거": [evidence_view(e) for e in req.passed_evidence],
                "규칙이 만든 빈 결과 문장": req.rule_sentences}
        if req.previous is not None or req.violations:
            body["앞 출력"] = req.previous
            body["어긴 것(violations)"] = req.violations
        return _dump(body)
    if slot == "s5_revise":
        return _dump({"고칠 문장": req.sentences})
    if slot == "s6_check":
        return _dump({"문장": req.sentence, "근거": req.supports})
    raise KeyError(slot)


def request_ids(slot: str, req: Any) -> list[str]:
    """요청에 든 논문·근거·문장 ID(요청 기록용: 어느 후보가 어느 요청에서 판정됐는지 실행 뒤에 가리려고)."""
    if slot in ("s2_relevance", "s2_terms"):
        return [p.get("paper_id") for p in req.papers]
    if slot == "s2_extract":
        return [req.paper.get("paper_id")]
    if slot == "s3_judge":
        return [req.evidence.get("evidence_id")]
    if slot == "s5_write":
        return [e.get("evidence_id") for e in req.passed_evidence]
    if slot == "s6_check":
        return [req.sentence.get("no")]
    if slot == "s5_revise":
        return [s.get("no") for s in req.sentences]
    return []


def request_branch(slot: str, req: Any) -> str:
    if slot == "s3_judge":
        return req.evidence.get("branch") or ""
    return getattr(req, "branch", "") or ""
