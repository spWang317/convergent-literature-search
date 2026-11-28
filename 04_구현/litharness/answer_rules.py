"""S5 묶기의 규칙 부분: 규칙 문장, 문장 번호, 인용 규칙 검사, "근거 없음" 표시, 비어 있는 곳 모으기,
문장 수와 남은 내부 기호 세기. 항 구성은 items.py 한 곳에 있다.

문장 형식: {"no": "3.1", "text": str, "cites": [...], "rule": bool, "flag": "" | "근거 없음"}
문장 번호는 규칙이 매긴다: 항마다 규칙 문장을 먼저, LLM 문장을 뒤에 두고 "항.순번".
LLM은 근거 항 문장에 임시 key를 붙이고, 1항의 cites와 모든 문장의 글에서 그 key로 다른 문장을 가리킨다.
규칙이 cites와 글 속의 key를 문장 번호로 바꾼다.
"""
from __future__ import annotations

import re

from .items import ANSWER_ITEM, DECIDE_ITEM, EVIDENCE_ITEMS, GAPS_ITEM, ITEM_OF_BRANCH, LLM_ITEMS
from .pool import (BRANCH_KO, BRIDGE, CHECK, DONE, PREMISE, S0, S3, ST_EMPTY, ST_FAILED, ST_NA, ST_OK, ST_TIMEOUT,
                   STAGE_KO, STAGES, TARGET, Document)
from .config import Settings
from .s2_rules import NOT_CONNECTED_CANDIDATES
from .slots import UNDECIDABLE

UNSUPPORTED = "근거 없음"
NOT_SEARCHED = "찾지 않은 것: 단행본과 학위논문"
# 대상 이론 근거가 통과했을 때 정할 것 항에 규칙이 쓰는 한 줄(2항의 구분과 판정을 잇는 일은 연구자가 정한다)
DECIDE_LINK_TARGET = "계산으로 얻은 결과를 2항의 구분과 대조할지 정할 것"
# 1항에서 무엇이 없다고 말하는 표현. 이런 문장은 규칙 문장(조사 기록)을 인용할 때만 쓸 수 있다
ABSENCE = re.compile(r"찾지 못|없다|없었|확인되지 않|확인하지 못")
# 글에 남으면 안 되는 내부 기호: 근거·완료·근거확인 ID, key 꼴(영문 소문자 1~3자 + 숫자),
# 근거 ID에서 떼어 낸 번호 조각(괄호 안의 세 자리 숫자, 여럿이면 쉼표로). 연도(네 자리)와 단위가 붙은 수는 잡지 않는다
INTERNAL_ID = re.compile(r"(?<![A-Za-z0-9_])(?:ev|done|chk|memo|terms|card|ans|skel|anschk|venue|result)"
                         r"-[A-Za-z0-9_]+(?:-\d+)?(?![A-Za-z0-9_])")
# 하네스의 단계 이름(S0~S6). 글에 남으면 위반이다
STAGE_NAME = re.compile(r"(?<![A-Za-z0-9_])S[0-6](?![A-Za-z0-9_])")
ID_FRAGMENT = re.compile(r"\(\s*\d{3}(?:\s*,\s*\d{3})*\s*\)")
KEY_LIKE = re.compile(r"(?<![A-Za-z0-9_.])[a-z]{1,3}\d+(?![A-Za-z0-9_.])")
_KEY_EDGE = r"(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])"
# 빈 결과 문장에 조회 실패를 함께 적는다(소스는 조회에 성공한 것만). False면 몫을 받은 소스를 모두 적는다.
ZERO_SENTENCE_SHOWS_FAILURES = True


def passed_evidence_ids(checks: list[Document]) -> set[str]:
    return {d.content["evidence_id"] for d in checks if d.kind == CHECK and d.content.get("passed")}


def _search_summary(done_content: dict) -> str:
    """검색 정보: 검색어 목록과 소스. 규칙이 시간 초과로 대신 올린 완료는 갈래가 남긴 진행 기록을 옮겨 쓰고,
    그것도 없으면 검색 정보가 없다고 적는다."""
    if "terms_used" not in done_content and "allocation" not in done_content:
        return "검색 정보 없음"
    terms = [t.get("term", "") for t in done_content.get("terms_used") or []]
    quotas = (done_content.get("allocation") or {}).get("quotas") or {}
    sources = [s for s, q in quotas.items() if q > 0]
    fails: dict[str, int] = {}
    if ZERO_SENTENCE_SHOWS_FAILURES:
        for f in done_content.get("lookup_failures") or []:
            fails[f["source"]] = fails.get(f["source"], 0) + 1
        ok = (done_content.get("counts") or {}).get("lookups_ok")
        if ok is not None:
            sources = [s for s in sources if ok.get(s, 0) > 0]
    shown = "와 ".join(sources) if sources else ("조회에 성공한 소스 없음" if fails else "소스 없음")
    if fails:
        shown += "(" + ", ".join(f"{s} 조회 실패 {n}건" for s, n in fails.items()) + ")"
    listed = f"({', '.join(t for t in terms if t)})" if terms else ""
    return f"검색어 {len(terms)}개{listed}, {shown}"


def zero_sentence(label: str, branch_done: Document | None, s3_done: Document | None) -> dict:
    c = branch_done.content if branch_done else {}
    text = f"{label}: {_search_summary(c)}, 통과한 근거 0편"
    if c.get("status") not in (None, ST_OK, ST_EMPTY):
        text += f" (갈래 상태: {c['status']})"
    return {"text": text, "cites": [d.doc_id for d in (s3_done, branch_done) if d is not None], "rule": True,
            "flag": "", "zero": True}


def bridge_sentence(branch_done: Document | None, s3_done: Document | None) -> dict:
    """선례 항 맨 앞에 늘 두는 조사 기록: 검색어 목록, 소스, 통과한 근거 수(판정하지 못한 근거가 있으면 그 수도)."""
    c = branch_done.content if branch_done else {}
    sc = (s3_done.content.get("counts") or {}) if s3_done else {}
    passed = (sc.get("passed_by_branch") or {}).get(BRIDGE, 0)
    unjudged = (sc.get("unchecked_by_branch") or {}).get(BRIDGE, 0) + (sc.get("judge_failed_by_branch") or {}).get(BRIDGE, 0)
    # 판정하지 못한 근거가 있으면 "통과한 근거 0편"으로 쓰지 않는다
    shown = f"통과한 근거 {passed}편" if not unjudged else f"판정한 근거 가운데 통과 {passed}편(판정하지 못함 {unjudged}편)"
    text = f"다리 갈래: {_search_summary(c)}, {shown}"
    if c.get("status") not in (None, ST_OK, ST_EMPTY):
        text += f" (갈래 상태: {c['status']})"
    return {"text": text, "cites": [d.doc_id for d in (branch_done, s3_done) if d is not None], "rule": True,
            "flag": "", "zero": passed == 0 and not unjudged}


def unchecked_sentence(branch: str, s3_done: Document) -> dict | None:
    """판정하지 못한 근거(S3가 시간 초과·실패로 판정하지 않은 것 + 판정 실패)가 있는 갈래의 문장. 없으면 None."""
    c = s3_done.content.get("counts") or {}
    j = (c.get("unchecked_by_branch") or {}).get(branch, 0)
    k = (c.get("judge_failed_by_branch") or {}).get(branch, 0)
    m = j + k
    if not m:
        return None
    n = (c.get("evidence_by_branch") or {}).get(branch, m)
    stage_why = f"S3 {s3_done.content.get('status')}"
    if j and k:
        why = f"판정 실패 {k}편, {stage_why} {j}편"
    else:
        why = "판정 실패" if k else stage_why
    return {"text": f"{BRANCH_KO[branch]} 갈래: 근거 {n}편 가운데 {m}편을 판정하지 못함({why})",
            "cites": [s3_done.doc_id], "rule": True, "flag": ""}


def rule_sentences(dones: dict[str, Document], memos: dict[str, dict],
                   memo_ids: dict[str, str] | None = None) -> dict[str, list[dict]]:
    """근거 항과 정할 것 항의 규칙 문장(LLM이 쓰지 않음). 번호는 number_items가 매긴다.
    - 선례 항: 맨 앞에 늘 조사 기록 한 줄(검색어 목록, 소스, 통과한 근거 수).
    - 전제 항: 맨 앞에 전제 목록(전제마다 한 줄), 그다음 통과 근거가 없는 전제의 0편 문장.
    - 해당 없음 갈래는 그 이유, 판정하지 못한 근거가 있는 갈래는 그 수, 근거가 모두 판정되고 통과 0편이면 0편 문장.
    - 정할 것 항: 대상 이론 근거가 통과했으면 2항의 구분과 결과를 대조할지 정하라는 한 줄."""
    memo_ids = memo_ids or {}
    s3 = dones.get(S3)
    counts = ((s3.content.get("counts") if s3 else None) or {})
    by_branch = counts.get("passed_by_branch") or {}
    by_premise = counts.get("passed_by_premise") or {}
    out: dict[str, list[dict]] = {k: [] for k in (*EVIDENCE_ITEMS, DECIDE_ITEM)}
    for b, item in ITEM_OF_BRANCH.items():
        d = dones.get(b)
        if b == BRIDGE:
            out[item].append(bridge_sentence(d, s3))
        if b == PREMISE:
            for prem in (memos.get(PREMISE) or {}).get("premises") or []:
                out[item].append({"text": f"전제 {prem['no']}: {prem['text']}",
                                  "cites": [x for x in (memo_ids.get(PREMISE),) if x], "rule": True, "flag": ""})
        if d is not None and d.content.get("status") == ST_NA:
            out[item].append({"text": f"{BRANCH_KO[b]} 갈래 해당 없음: {d.content.get('reason', '')}",
                              "cites": [d.doc_id], "rule": True, "flag": ""})
            continue
        u = unchecked_sentence(b, s3) if s3 is not None else None
        if u is not None:
            out[item].append(u)
            continue
        if b == PREMISE:
            for prem in (memos.get(PREMISE) or {}).get("premises") or []:
                if not by_premise.get(str(prem["no"])):
                    out[item].append(zero_sentence(f"전제 {prem['no']}", d, s3))
        elif b != BRIDGE and not by_branch.get(b):
            out[item].append(zero_sentence(f"{BRANCH_KO[b]} 갈래", d, s3))
    if by_branch.get(TARGET) and s3 is not None:
        out[DECIDE_ITEM].append({"text": DECIDE_LINK_TARGET, "cites": [s3.doc_id], "rule": True, "flag": ""})
    return out


def number_items(rules: dict[str, list[dict]], llm_items: dict[str, list[dict]] | None = None) -> dict:
    """항마다 규칙 문장을 먼저, LLM 문장을 뒤에 두고 "항.순번"을 매긴다. 1항 cites의 key와 LLM 문장 글 속의 key
    (이 답의 key만)를 문장 번호로 바꾼다. "m1~m8" 같은 범위는 양 끝이 각각 바뀐다."""
    llm_items = llm_items or {}
    items: dict[str, list[dict]] = {}
    key_to_no: dict[str, str] = {}
    rule_nos: set[str] = set()
    for k in LLM_ITEMS:
        sents = [dict(s) for s in rules.get(k, [])]
        for s in llm_items.get(k, []) or []:
            sents.append({"text": s.get("text", ""), "cites": list(s.get("cites") or []), "rule": False, "flag": "",
                          "key": s.get("key", "")})
        for i, s in enumerate(sents, 1):
            s["no"] = f"{k}.{i}"
            if s.get("rule"):
                rule_nos.add(s["no"])
            elif s.get("key") and k in EVIDENCE_ITEMS:
                key_to_no.setdefault(s["key"], s["no"])   # key는 규칙 문장 번호와 다른 이름 공간
        items[k] = sents
    for s in items[ANSWER_ITEM]:
        s["cites"] = [c if c in rule_nos else key_to_no.get(c, c) for c in s["cites"]]
    if key_to_no:
        pattern = re.compile("|".join(_KEY_EDGE.format(re.escape(k)) for k in sorted(key_to_no, key=len,
                                                                                         reverse=True)))
        for sents in items.values():
            for s in sents:
                if not s.get("rule") and s.get("text"):
                    s["text"] = pattern.sub(lambda m: key_to_no[m.group(0)], s["text"])
    return items


def check_citations(items: dict[str, list[dict]], passed_ids: set[str],
                    items_with_evidence: set[str] | None = None) -> list[dict]:
    """인용 규칙 검사. 하나라도 어기면 위반.
    - 규칙 문장을 뺀 근거 항 문장: 통과한 근거 ID만, 하나 이상.
    - 1항 문장: 근거 항 문장 번호(규칙 문장 포함)만, 하나 이상. 무엇이 없다고 말하면 "통과한 근거 0편"인 조사 기록
      (규칙 문장 가운데 zero 표시가 있는 것)을 하나 이상. 통과가 1편 이상인 조사 기록은 없음의 근거가 아니다.
    - items_with_evidence의 항(통과 근거가 있는 갈래의 항)에 LLM 문장이 하나도 없으면 위반."""
    nos = {s["no"] for k in EVIDENCE_ITEMS for s in items.get(k, [])}
    zero_nos = {s["no"] for k in EVIDENCE_ITEMS for s in items.get(k, []) if s.get("rule") and s.get("zero")}
    bad = []
    for k in EVIDENCE_ITEMS:
        for s in items.get(k, []):
            if s.get("rule"):
                continue
            cites = s.get("cites") or []
            wrong = [c for c in cites if c not in passed_ids]
            if not cites or wrong:
                bad.append({"no": s["no"], "item": k,
                            "problem": "인용 없음" if not cites else "통과한 근거가 아닌 인용", "cites": wrong})
    for s in items.get(ANSWER_ITEM, []):
        cites = s.get("cites") or []
        wrong = [c for c in cites if c not in nos]
        if not cites or wrong:
            bad.append({"no": s["no"], "item": ANSWER_ITEM,
                        "problem": "인용 없음" if not cites else "근거 항 문장 번호가 아닌 인용", "cites": wrong})
        elif ABSENCE.search(s.get("text") or "") and not set(cites) & zero_nos:
            bad.append({"no": s["no"], "item": ANSWER_ITEM,
                        "problem": "없다는 주장에 통과 0편 조사 기록(규칙 문장) 인용 없음", "cites": []})
    for k in sorted(items_with_evidence or ()):
        if not any(not s.get("rule") for s in items.get(k, [])):
            bad.append({"no": None, "item": k, "problem": "통과한 근거가 있는데 이 항에 쓴 문장이 없음", "cites": []})
    return bad


def mark_unsupported(items: dict[str, list[dict]], violations: list[dict]) -> dict:
    """다시 부른 뒤에도 어긴 문장을 지우지 않고 "근거 없음"으로 표시한다."""
    bad = {v["no"] for v in violations if v.get("no")}
    return {k: [dict(s, flag=UNSUPPORTED) if s["no"] in bad and not s.get("rule") else s for s in v]
            for k, v in items.items()}


def sentence_limits(settings, n_premises: int) -> dict[str, int]:
    """항별 문장 수 상한(지시문에 적은 것과 같은 값). 전제 항은 전제마다 상한."""
    out = {ANSWER_ITEM: settings.max_sentences_answer, DECIDE_ITEM: settings.max_sentences_decide}
    for k in EVIDENCE_ITEMS:
        out[k] = settings.max_sentences_evidence
    out[ITEM_OF_BRANCH[PREMISE]] = settings.max_sentences_per_premise * max(1, n_premises)
    return out


def over_limits(items: dict[str, list[dict]], limits: dict[str, int]) -> list[dict]:
    """LLM 문장 수가 상한을 넘은 항: [{"item", "sentences", "limit"}]. 자르지 않고 세기만 한다."""
    out = []
    for k, limit in limits.items():
        n = sum(1 for s in items.get(k, []) if not s.get("rule"))
        if n > limit:
            out.append({"item": k, "sentences": n, "limit": limit})
    return out


def leftover_symbols(items: dict[str, list[dict]]) -> list[dict]:
    """번호로 바꾼 뒤에도 LLM 문장 글에 남은 내부 기호(근거·완료 ID, key 꼴, 근거 번호 조각): [{"no", "symbols"}]."""
    out = []
    for sents in items.values():
        for s in sents:
            if s.get("rule"):
                continue
            text = s.get("text") or ""
            found = (INTERNAL_ID.findall(text) + STAGE_NAME.findall(text) + KEY_LIKE.findall(text)
                     + ID_FRAGMENT.findall(text))
            if found:
                out.append({"no": s["no"], "symbols": found})
    return out


def symbol_violations(items: dict[str, list[dict]]) -> list[dict]:
    """LLM 문장 글에 문서 ID 꼴(근거·완료 ID 등)이나 단계 이름이 남은 문장. S5를 다시 부르는 위반이다.
    key 꼴과 번호 조각은 세기만 한다(leftover_symbols)."""
    bad = []
    for k, sents in items.items():
        for s in sents:
            if s.get("rule"):
                continue
            text = s.get("text") or ""
            found = INTERNAL_ID.findall(text) + STAGE_NAME.findall(text)
            if found:
                bad.append({"no": s["no"], "item": k, "problem": "글에 내부 기호: " + ", ".join(found), "cites": []})
    return bad


def gap_sentences(dones: list[Document], card: Document | None, checks: list[Document] | None = None) -> list[dict]:
    """비어 있는 곳 항. 완료 문서들에서 규칙이 모은다. 문장마다 완료 문서 ID(다루지 않은 분야는 입력카드).
    구현하지 않은 단계(완료에 implemented=False)는 싣지 않는다. 초록이 없어 넘긴 후보는 한 줄로 묶는다."""
    out: list[dict] = []

    def add(kind: str, text: str, cites: list):
        out.append({"kind": kind, "text": text, "cites": [c for c in cites if c], "rule": True, "flag": ""})

    by_stage = {d.tag: d for d in dones if d.kind == DONE}
    unconnected: dict[str, list[str]] = {}
    skipped: dict[str, list[str]] = {}
    skip_reason: dict[str, str] = {}     # LLM이 무관하다고 본 소스의 이유
    judge_failed: dict[str, list[str]] = {}   # 찾을지 판정이 실패해 보조로 찾은 소스
    no_abstract: list[tuple[str, dict, str]] = []
    for st in STAGES:
        d = by_stage.get(st)
        if d is None or d.content.get("implemented") is False:
            continue
        c = d.content
        name = STAGE_KO.get(st, st)
        if c.get("status") in (ST_EMPTY, ST_FAILED, ST_TIMEOUT):
            why = c.get("error") or c.get("reason") or ""
            add(c["status"], f"{name}: {c['status']}" + (f" ({why})" if why else ""), [d.doc_id])
        fails: dict[str, list[str]] = {}
        budget: dict[str, int] = {}
        for f in c.get("lookup_failures") or []:
            fails.setdefault(f["source"], []).append(f.get("term") or f.get("target") or "")
            if str(f.get("error") or "").startswith("예산 소진"):
                budget[f["source"]] = budget.get(f["source"], 0) + 1
        for src, terms in fails.items():
            shown = ", ".join(t for t in terms[:5] if t)
            add("조회 실패", f"{name}: {src} 조회 실패 {len(terms)}건" + (f"({shown})" if shown else "")
                + (f", 그 가운데 하루 예산 소진 {budget[src]}건" if budget.get(src) else ""), [d.doc_id])
        counts = c.get("counts") or {}
        by_src = {s: n for s, n in (counts.get("no_abstract") or {}).items() if n}
        if by_src:
            no_abstract.append((name, by_src, d.doc_id))
        if counts.get("evidence_dropped"):
            add("버린 근거", f"{name}: 글자 일치 검사에서 버린 근거 {counts['evidence_dropped']}건"
                f"(버린 근거 문장 {counts.get('quotes_dropped', 0)}개)", [d.doc_id])
        for src in c.get("unconnected_sources") or []:
            unconnected.setdefault(src, []).append(d.doc_id)
        for src in c.get("skipped_sources") or []:
            skipped.setdefault(src, []).append(d.doc_id)
            j = (c.get("academy_judgment") or {}).get(src) or {}
            if j.get("by") == "LLM":
                skip_reason.setdefault(src, j.get("reason") or "")
        for src, j in (c.get("academy_judgment") or {}).items():
            if (j or {}).get("by") == "LLM 실패":
                judge_failed.setdefault(src, []).append(d.doc_id)
        if st == S3:
            for u in counts.get("undecidable") or []:
                add("판단 불가", f"본문을 봐야 함(초록으로 판단 불가): {u.get('title') or u['paper_id']} "
                    f"({BRANCH_KO.get(u['branch'], u['branch'])})", [d.doc_id, u["evidence_id"]])
            if counts.get("judge_failed"):
                add("판정 실패", f"S3 판정 실패 근거 {counts['judge_failed']}건", [d.doc_id])
    if no_abstract:
        total = sum(n for _, by, _ in no_abstract for n in by.values())
        parts = [f"{name} " + "·".join(f"{s} {n}" for s, n in by.items()) for name, by, _ in no_abstract]
        add("초록 없음", f"초록이 없어 넘긴 후보 {total}건({', '.join(parts)})", [i for _, _, i in no_abstract])
    s3 = by_stage.get(S3)
    if s3 is not None:
        un = (s3.content.get("counts") or {}).get("unchecked_by_branch") or {}
        parts = [f"{BRANCH_KO[b]} {n}편" for b, n in un.items() if n]
        if parts:
            add("판정 못 함", f"S3가 판정하지 못한 근거({s3.content.get('status')}): " + ", ".join(parts), [s3.doc_id])
    s0 = by_stage.get(S0)
    add("찾지 않음", NOT_SEARCHED, [s0.doc_id if s0 else None])
    add("찾지 않음", "찾지 않은 것: 연결하지 않은 후보 소스(" + ", ".join(NOT_CONNECTED_CANDIDATES) + ")",
        [s0.doc_id if s0 else None])
    markers = Settings().academy_markers
    for src, cites in skipped.items():
        if src in skip_reason:
            why = "한국 관련 물음이 아니라고 판정" + (f": {skip_reason[src]}" if skip_reason[src] else "")
        else:
            why = f"대상, 대상 분야, 자료와 표현 칸에 {'·'.join(markers.get(src, []))} 같은 말이 없음"
        add("찾지 않음", f"찾지 않은 소스: {src}({why})", sorted(set(cites)))
    for src, cites in judge_failed.items():
        add("소스 판정 실패", f"{src}를 찾을지 판정하지 못해 보조 소스로 찾음", sorted(set(cites)))
    for src, cites in unconnected.items():
        add("연결 안 된 소스", f"연결 안 된 소스: {src}", sorted(set(cites)))
    if card is not None:
        for f in card.content.get("excluded_fields") or []:
            add("다루지 않은 분야", f"다루지 않은 분야: {f}", [card.doc_id])
    return out


def number_gaps(sents: list[dict]) -> list[dict]:
    return [dict(s, no=f"{GAPS_ITEM}.{i}") for i, s in enumerate(sents, 1)]


__all__ = ["symbol_violations", "passed_evidence_ids", "rule_sentences", "number_items", "check_citations", "mark_unsupported",
           "gap_sentences", "number_gaps", "over_limits", "leftover_symbols", "sentence_limits", "UNDECIDABLE"]
