"""실행 폴더의 기록에서 사람이 읽는 결과(결과.md)와 수치 요약(summary.json)을 만든다. LLM을 부르지 않는다."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .items import DECIDE_ITEM, ITEMS, LLM_ITEMS, VENUE_ITEM
from .pool import BRANCH_KO, BRANCHES, CHECK, DONE, EVIDENCE, RESULT, S1, S3, S5, S6, STAGE_KO
CARD_LABELS = (("target", "대상"), ("data_and_representation", "자료와 표현"), ("question", "물음"),
               ("target_field", "대상 분야"), ("conditions", "조건"), ("intended_method", "염두에 둔 방법"))


def _bib(e: dict) -> str:
    b = e.get("bibliography") or {}
    authors = ", ".join((b.get("authors") or [])[:3])
    journal = b.get("journal")
    journal = journal.get("name") if isinstance(journal, dict) else journal
    parts = [p for p in (authors, f"({b.get('year')})" if b.get("year") else "", b.get("title", ""), journal or "")
             if p]
    doi = f" DOI {b['doi']}" if b.get("doi") else ""
    return ". ".join(parts) + doi + f" [소스: {e.get('source')}]"


def to_markdown(result: dict, card: dict, run_id: str, outcome: dict | None = None) -> str:
    """결과 문서를 항 표(items.ITEMS) 순서로. 게재지 항은 결과에 있을 때만(S4가 정상일 때). 문장마다 근거 ID 옆에
    서지와 소스, 끝에 인용된 근거 목록과 통과했지만 답에 인용하지 않은 근거(갈래별)."""
    ev = result.get("evidence") or {}
    lines = [f"# 결과 ({run_id})", ""]
    if outcome is not None and not outcome.get("valid", True):
        lines += [f"> 무효 실행: 프로세스가 {outcome.get('suspended_sec')}초 멈춰 있었다(잠자기 등).", ""]
    lines += ["## 입력 카드", ""]
    for k, label in CARD_LABELS:
        if card.get(k):
            lines.append(f"- {label}: {card[k]}")
    for item, title, _ in ITEMS:
        if item == VENUE_ITEM and item not in result["items"]:
            continue
        lines += ["", f"## {item}. {title}", ""]
        sents = result["items"].get(item) or []
        if not sents:
            lines.append("(없음)")
            continue
        for s in sents:
            tag = []
            if s.get("rule"):
                tag.append("규칙 문장")
            if s.get("flag"):
                tag.append(s["flag"])
            chk = s.get("check")
            if chk:
                tag.append(f"S6: {chk['verdict']}")
            lines.append(f"- **{s.get('no', '')}** {s.get('text', '')}" + (f" _({'; '.join(tag)})_" if tag else ""))
            for c in s.get("cites") or []:
                if c in ev:
                    lines.append(f"  - `{c}`: {_bib(ev[c])}")
                elif item != DECIDE_ITEM:
                    lines.append(f"  - `{c}`")
    lines += ["", "## 인용된 근거", ""]
    for eid in sorted(ev):
        e = ev[eid]
        lines.append(f"- **{eid}** ({BRANCH_KO.get(e.get('branch'), e.get('branch'))}) {_bib(e)}")
        for q in e.get("quotes") or []:
            lines.append(f"  - 근거 문장: “{q}”")
        lines.append(f"  - 뜻풀이: {e.get('paraphrase', '')}")
        c = e.get("check") or {}
        if c:
            lines.append(f"  - 확인: 뜻풀이 {c.get('paraphrase_supported')}, 갈래 질문 {c.get('answers_question')}"
                         f" — {c.get('reasons', '')}")
    unused = result.get("unused_passed") or {}
    n_unused = sum(len(v) for v in unused.values())
    if n_unused:
        lines += ["", f"## 통과했지만 답에 인용하지 않은 근거 {n_unused}건", ""]
        for b, by in unused.items():
            lines += [f"### {BRANCH_KO.get(b, b)} {len(by)}건", ""]
            for eid in sorted(by):
                e = by[eid]
                lines.append(f"- **{eid}** {_bib(e)}")
                lines.append(f"  - 뜻풀이: {e.get('paraphrase', '')}")
            lines.append("")
    if result.get("attribution"):
        lines += ["", result["attribution"]]
    return "\n".join(lines) + "\n"


def _stage_of_request(r: dict) -> str:
    slot = r.get("slot", "")
    if slot in ("s1_split", "s1_sources"):
        return S1
    if slot.startswith("s2_"):
        return r.get("branch") or "S2"
    return {"s3_judge": S3, "s5_write": S5, "s6_check": S6}.get(slot, slot)


def llm_by_stage(requests: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for r in requests:
        a = out.setdefault(_stage_of_request(r), {"requests": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0,
                                                  "cost_usd": 0.0, "seconds": 0.0, "max_input_tokens": 0,
                                                  "over_100k": 0, "truncated": 0})
        a["requests"] += 1
        a["failed"] += 0 if r.get("ok") else 1
        a["input_tokens"] += r.get("input_tokens") or 0
        a["output_tokens"] += r.get("output_tokens") or 0
        a["cost_usd"] = round(a["cost_usd"] + (r.get("cost_usd") or 0), 6)
        a["seconds"] = round(a["seconds"] + (r.get("seconds") or 0), 3)
        a["max_input_tokens"] = max(a["max_input_tokens"], r.get("input_tokens") or 0)
        a["over_100k"] += 1 if (r.get("input_tokens") or 0) > 100_000 else 0
        a["truncated"] += 1 if r.get("stop_reason") == "max_tokens" else 0
    return out


def summarize(pool_docs: list[dict], requests: list[dict], usage_summary: dict, sources: dict,
              outcome: dict | None = None) -> dict:
    """단계 상태, 갈래별 수(후보, 초록 없음, 관련도, 추출, 근거, 글자 불일치, S3), 재검색, 답의 문장과 S6 판정,
    LLM 요청(단계별), 소스 호출. 수치는 모두 실행 폴더의 기록에서 센다."""
    dones = {d["tag"]: d for d in pool_docs if d["kind"] == DONE}
    ev_by_branch = Counter(d["tag"] for d in pool_docs if d["kind"] == EVIDENCE)
    check_by_branch: dict[str, Counter] = defaultdict(Counter)
    for d in pool_docs:
        if d["kind"] != CHECK:
            continue
        c = d["content"]
        key = ("통과" if c.get("passed") else
               "판정 실패" if "판정 실패" in (c.get("paraphrase_supported"), c.get("answers_question")) else
               "초록으로 판단 불가" if c.get("answers_question") == "초록으로 판단 불가" else "막음")
        check_by_branch[c.get("branch")][key] += 1
    branches = {}
    for b in BRANCHES:
        c = (dones.get(b) or {}).get("content", {})
        k = c.get("counts") or {}
        branches[b] = {"status": c.get("status"), "candidates": k.get("candidates"), "no_abstract": k.get("no_abstract"),
                       "relevance_judged": k.get("relevance_judged"), "relevance_kept": k.get("relevance_kept"),
                       "relevance_failed": k.get("relevance_failed"), "relevance_missing": k.get("relevance_missing"),
                       "relevance_bad_items": k.get("relevance_bad_items"), "extraction_none": k.get("extraction_none"),
                       "extraction_failed": k.get("extraction_failed"), "evidence_posted": k.get("evidence_posted"),
                       "evidence_in_pool": ev_by_branch.get(b, 0), "evidence_dropped": k.get("evidence_dropped"),
                       "quotes_dropped_by_reason": k.get("quotes_dropped_by_reason"),
                       "s3": dict(check_by_branch.get(b, {})), "recheck": c.get("recheck"),
                       "terms_used": len(c.get("terms_used") or []), "terms_dropped": c.get("terms_dropped"),
                       "lookup_failures": len(c.get("lookup_failures") or []), "lookups_ok": k.get("lookups_ok"),
                       "slot_failures": len(c.get("slot_failures") or []),
                       "slot_retries": len(c.get("slot_retries") or []), "calls": k.get("calls"),
                       "error": c.get("error"), "reason": c.get("reason"), "elapsed_sec": c.get("elapsed_sec")}
    res = next((d["content"] for d in pool_docs if d["kind"] == RESULT), None)
    sentences, s6 = Counter(), Counter()
    for k, v in ((res or {}).get("items") or {}).items():
        sentences[k] = len(v)
        for s in v:
            if (s.get("check") or {}).get("verdict"):
                s6[s["check"]["verdict"]] += 1
    llm_sentences = {k: sum(1 for s in ((res or {}).get("items") or {}).get(k, []) if not s.get("rule"))
                     for k in LLM_ITEMS}
    status_counts = Counter(d["content"].get("status") for d in dones.values())
    return {"valid": (outcome or {}).get("valid", True), "suspended_sec": (outcome or {}).get("suspended_sec", 0),
            "stage_status": {STAGE_KO.get(t, t): d["content"].get("status") for t, d in dones.items()},
            "stage_status_counts": dict(status_counts), "branches": branches,
            "s3_done": (dones.get(S3) or {}).get("content", {}).get("counts"),
            "s5_done": (dones.get(S5) or {}).get("content"), "s6_done": (dones.get(S6) or {}).get("content"),
            "answer_sentences": dict(sentences), "answer_llm_sentences": llm_sentences, "s6_verdicts": dict(s6),
            "unused_passed": {b: len(v) for b, v in ((res or {}).get("unused_passed") or {}).items()},
            "llm_by_stage": llm_by_stage(requests),
            "llm_total": {"requests": len(requests), "failed": sum(1 for r in requests if not r.get("ok")),
                          "input_tokens": sum(r.get("input_tokens") or 0 for r in requests),
                          "output_tokens": sum(r.get("output_tokens") or 0 for r in requests),
                          "cost_usd": round(sum(r.get("cost_usd") or 0 for r in requests), 6),
                          "over_100k": sum(1 for r in requests if (r.get("input_tokens") or 0) > 100_000)},
            "slot_calls": usage_summary, "sources": sources}


def write_reports(run_dir: Path, card: dict, requests: list[dict], sources: dict, outcome: dict | None = None,
                  redact=lambda t: t) -> dict:
    run_dir = Path(run_dir)
    docs = [json.loads(line) for line in (run_dir / "pool.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    usage_path = run_dir / "llm_usage_summary.json"
    usage = json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else {}
    summary = summarize(docs, requests, usage, sources, outcome)
    (run_dir / "summary.json").write_text(redact(json.dumps(summary, ensure_ascii=False, indent=1)), encoding="utf-8")
    res = next((d["content"] for d in docs if d["kind"] == RESULT), None)
    if res is not None:
        (run_dir / "결과.md").write_text(redact(to_markdown(res, card, run_dir.name, outcome)), encoding="utf-8")
    return summary
