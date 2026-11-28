"""기준 문헌이 결과에 나왔는지, 안 나왔으면 어디서 빠졌는지를 실행 기록으로 가린다. LLM을 부르지 않고,
기준 문헌 목록은 LLM이나 소스로 보내지 않는다.

빠진 까닭: 소스에 없음 / 소스에 있지만 초록이 없음 / 검색 응답에 있었으나 후보가 되지 못함(검색어당 몫 밖이거나
중복) / 후보였으나 관련도·추출·글자 일치·S3에서 떨어짐 / 어느 검색 응답에도 없음.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

_DOI = re.compile(r"DOI (10\.\S+)")


def load_doi_list(path: Path) -> list[dict]:
    """표의 줄에서 "DOI 10.…"을 읽는다(개발용 예시의 기준 문헌 파일 형식). [{"doi", "label"}]"""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = _DOI.search(line)
        if m and line.startswith("|"):
            out.append({"doi": m.group(1).strip().rstrip("|").strip(), "label": line.split("|")[1].strip()[:90]})
    return out


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _doi_match(w: dict, doi: str) -> bool:
    return (w.get("doi") or "").lower().endswith(doi)


def check_run(run_dir: Path, benchmarks: list[dict], lookup: Callable[[str], dict] | None = None) -> list[dict]:
    """lookup(doi) → {"found", "has_abstract"}을 주면 소스에 있는지도 본다(실제 호출이므로 기본은 쓰지 않음)."""
    run = Path(run_dir)
    docs = _jsonl(run / "pool.jsonl")
    calls = _jsonl(run / "llm_calls.jsonl")
    reqs = _jsonl(run / "llm_requests.jsonl")
    checks = {d["content"]["evidence_id"]: d["content"] for d in docs if d["kind"] == "check"}
    raw_files = sorted((run / "raw").glob("*.json")) if (run / "raw").exists() else []
    report = []
    for b in benchmarks:
        doi = b["doi"].lower()
        r = {"benchmark": b["label"], "doi": doi}
        ev = [d for d in docs if d["kind"] == "evidence"
              and (d["content"]["bibliography"].get("doi") or "").lower().endswith(doi)]
        r["evidence"] = [{"id": d["doc_id"], "branch": d["tag"], "passed": (checks.get(d["doc_id"]) or {}).get("passed")}
                         for d in ev]
        ids, ranks = set(), []
        for p in raw_files:
            text = p.read_text(encoding="utf-8", errors="replace")
            if doi not in text.lower():
                continue
            try:
                data = json.loads(text)
            except ValueError:
                continue
            res = data.get("results") or ([data] if data.get("id") else [])
            for i, w in enumerate(res, 1):
                if _doi_match(w, doi):
                    ids.add("openalex:" + w["id"].rsplit("/", 1)[-1])
                    r["abstract_in_record"] = bool(w.get("abstract_inverted_index"))
                    ranks.append({"file": p.name, "rank_on_page": i, "page_size": len(res)})
        r["paper_ids"] = sorted(ids)
        r["ranks"] = ranks
        r["llm_requests_with_paper"] = [{"slot": q["slot"], "branch": q.get("branch")} for q in reqs
                                        if any(i in (q.get("ids") or []) for i in ids)]
        r["llm_calls_mentioning"] = [{"call_id": c["call_id"], "stage": c["stage"], "slot": c["slot"]}
                                     for c in calls if any(i in str(c.get("raw_output")) for i in ids)]
        if lookup is not None:
            r["source_lookup"] = lookup(doi)
        look = r.get("source_lookup")
        if any(e["passed"] for e in r["evidence"]):
            r["verdict"] = "나옴"
        elif look and not look.get("found"):
            r["verdict"] = "소스에 없음"
        elif look and not look.get("has_abstract"):
            r["verdict"] = "소스에 있지만 초록이 없음"
        elif not ranks:
            r["verdict"] = "어느 검색 응답에도 없음" + ("" if look else "(소스에 있는지는 확인하지 않음)")
        elif r.get("abstract_in_record") is False:
            r["verdict"] = "검색 응답에 있었으나 초록이 없어 넘김"
        elif not r["llm_requests_with_paper"] and not r["llm_calls_mentioning"]:
            r["verdict"] = "검색 응답에 있었으나 후보가 되지 못함(검색어당 몫 밖이거나 중복)"
        else:
            r["verdict"] = "후보였으나 관련도·추출·글자 일치·S3에서 떨어짐(위 기록)"
        report.append(r)
    return report
