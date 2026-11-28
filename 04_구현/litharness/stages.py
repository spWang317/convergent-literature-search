"""단계 처리기: 규칙 부분을 돌리고 LLM 자리는 slots.call_slot으로 부른다.

처리기는 (ctx, stage)를 받아 구독한 문서만 가져가고(pool.subscribed), 문서를 올린 뒤 마지막에 완료를 올린다.
소스나 LLM을 부르기 전에 자기 완료가 올라갔는지 보고, 올라갔으면(시간 초과) 멈춘다.
처리기가 예외로 끝나면 Runner가 "실패" 완료를 대신 올린다.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from . import answer_rules as ar
from . import s3_rules
from .config import Settings
from .items import ANSWER_ITEM, DECIDE_ITEM, EVIDENCE_ITEMS, GAPS_ITEM, ITEM_OF_BRANCH, LLM_ITEMS, VENUE_ITEM
from .llm_gate import LLMGate, UsageLog
from .pool import (ANSWER, ANSWER_CHECK, ASSEMBLE, BRANCHES, BRIDGE, CHECK, DONE, EVIDENCE, INPUT_CARD, MEMO, PREMISE,
                   RESULT, S3, S4, S5, S6, SKELETON, ST_EMPTY, ST_FAILED, ST_OK, STAGE_KO, TERMS, VENUE, DocumentPool,
                   StageClosedError)
from .s1_rules import llm_meta
from .records import KCI
from .s2_rules import (ORIGIN_FIXED, ORIGIN_RECHECK, Candidate, complete_terms, CollectReport, Deduper, LookupFailure, academy_text, allocate, check_quotes, collect,
                       detail_targets, needs_recheck, new_terms, split_by_abstract, term_origin)
from .slots import (FOLLOW_VALUES, JUDGE_FAILED, SUPPORT_VALUES, YES, ReviseRequest, ExtractionRequest, QueryRequest, RelevanceRequest, S3Request, S5Request, S6Request,
                    SlotCall, SlotOutputError, TermsRequest, call_slot, call_slot_retry)

KCI_ATTRIBUTION = "출처: 한국학술지인용색인(KCI) Open API, 한국연구재단"


@dataclass
class Context:
    pool: DocumentPool
    llm: Any
    clients: dict[str, Any] = field(default_factory=dict)   # 소스 이름 → 연결(KciClient, OpenAlexClient)
    settings: Settings = field(default_factory=Settings)
    poll_sec: float = 0.02
    gate: LLMGate = field(default_factory=LLMGate)       # 호출 하나의 시간 상한, 동시 호출 수, 제한 초과 시 다시 부르기
    usage: UsageLog = field(default_factory=UsageLog)    # LLM 호출 기록

    def ask(self, name: str, request: Any, stage: str, retries: int = 0, **kw) -> SlotCall:
        """자리를 부른다. retries를 주면 형식 실패 때 같은 요청으로 그만큼 더 부른다."""
        if retries:
            return call_slot_retry(self.llm, name, request, retries=retries, gate=self.gate, log=self.usage,
                                   stage=stage, **kw)
        return call_slot(self.llm, name, request, gate=self.gate, log=self.usage, stage=stage, **kw)


def stop_if_closed(pool: DocumentPool, stage: str) -> None:
    """시간 초과로 규칙이 완료를 대신 올렸으면 더 부르지 않고 멈춘다."""
    if pool.is_closed(stage):
        raise StageClosedError(f"{stage}는 이미 완료가 올라감")


def _paper_view(c: Candidate) -> dict:
    p = c.paper
    shown = p.match_abstracts()
    return {"paper_id": p.paper_id, "title": p.title, "titles": p.titles,
            "abstracts": {k: v for k, v in p.abstracts.items() if v in shown}, "keywords": p.keywords}


# S2 ------------------------------------------------------------------------
def _parallel(fn, items: list, workers: int) -> list:
    """items마다 fn을 동시에 부르고 결과를 items 순서대로 돌려준다(올리는 순서와 문서 ID가 실행마다 같도록).
    예외는 순서상 첫 번째 것을 그대로 올리고, 아직 시작하지 않은 일은 취소한다."""
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    ex = ThreadPoolExecutor(max_workers=min(workers, len(items)), thread_name_prefix="branch")
    try:
        futures = [ex.submit(fn, x) for x in items]
        return [f.result() for f in futures]
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def run_branch(ctx: Context, branch: str) -> None:
    """S2 a~i. 관련도 묶음과 논문별 근거 추출은 갈래 안에서 동시에 부르고(Settings.branch_workers, 전체는
    LLMGate가 막음), 근거는 후보 순서대로 올린다. 검색어와 몫을 정한 뒤와 검색 차례마다 진행 기록을 남겨
    시간 초과 완료에도 검색 정보가 남게 한다."""
    pool, st = ctx.pool, ctx.settings
    docs = pool.subscribed(branch)
    memos = [d.content for d in docs if d.kind == MEMO]
    if not memos:
        pool.post_done(branch, ST_FAILED, error="위임메모 없음", counts={"evidence_posted": 0})
        return
    memo = memos[-1]
    if memo.get("not_applicable"):
        return  # S1 규칙이 완료(해당 없음)를 올렸다
    tables = [d.content for d in docs if d.kind == TERMS]
    premises = [p["text"] for p in memo.get("premises") or []]
    question = memo.get("question") or " / ".join(f"{p['no']}. {p['text']}" for p in memo.get("premises") or [])

    def stop() -> None:
        stop_if_closed(pool, branch)

    counts = {"candidates": {}, "no_abstract": {}, "relevance_judged": 0, "relevance_kept": 0,
              "relevance_missing": 0, "relevance_failed": 0, "extraction_failed": 0, "extraction_none": 0,
              "evidence_posted": 0, "evidence_dropped": 0, "quotes_dropped": 0, "quotes_dropped_by_reason": {},
              "duplicates_dropped": 0, "replaced_for_abstract": 0, "broken_records": 0, "relevance_bad_items": 0,
              "calls": {}, "lookups_ok": {}}
    slot_failures: list[dict] = []
    dropped_quotes: list[dict] = []
    scored: list[tuple[Candidate, int]] = []
    evidence_papers: set[str] = set()

    # a. 검색어(낱말 수·개수 규칙은 parse가 적용) → 출처는 규칙이 정함. 형식 실패면 같은 요청으로 다시 부른다
    stop()
    try:
        q_call = ctx.ask("s2_queries", QueryRequest(branch, memo, tables, st.max_terms_per_lang), branch,
                         retries=st.query_retries, max_per_lang=st.max_terms_per_lang, max_words=st.max_term_words)
        q = q_call.value
    except SlotOutputError as e:
        attempts = getattr(e, "attempts", None) or [{"call_id": e.call_id, "error": str(e)[:200]}]
        pool.post_done(branch, ST_FAILED, error=f"검색어 만들기 실패: {e}"[:300], counts=counts,
                       slot_failures=[{"slot": "s2_queries", **a} for a in attempts])
        return
    slot_retries = [{"slot": "s2_queries", **a} for a in q_call.retried]
    terms_used = [{**t, "origin": term_origin(t["term"], memo, tables)} for t in q.terms]
    terms_used, fixed_dropped = complete_terms(branch, memo, terms_used, st.max_term_words)

    # b. 소스 고르기와 몫(재검색 차례는 따로 recheck_cap)
    judgment = memo.get("academy_judgment") or {}
    judged = {s: v.get("related") for s, v in judgment.items()}
    alloc = allocate(branch, academy_text(memo), available=ctx.clients.keys(), settings=st, judged=judged)
    alloc_recheck = allocate(branch, academy_text(memo), available=ctx.clients.keys(), settings=st, judged=judged,
                             cap=st.recheck_cap)
    deduper = Deduper()
    report = CollectReport()
    allocation = {"quotas": alloc.quotas, "main": alloc.main, "aux": alloc.aux,
                  "recheck_quotas": alloc_recheck.quotas, "skipped": alloc.skipped}

    def note_progress() -> None:
        pool.set_progress(branch, terms_used=terms_used, allocation=allocation,
                          lookup_failures=[f.__dict__ for f in report.failures],
                          counts={"lookups_ok": dict(counts["lookups_ok"])})

    note_progress()

    def search_round(terms: list[tuple[str, str]], round_no: int, a) -> list[Candidate]:
        start = len(report.candidates)
        for src in [s for s in a.main + a.aux if s in a.quotas]:
            stop()
            client = ctx.clients[src]
            before, ok_before = report.calls, report.succeeded_lookups
            collect(client, terms, a.quotas[src], client.fields, deduper, report, round_no, stop)
            counts["calls"][src] = counts["calls"].get(src, 0) + report.calls - before
            counts["lookups_ok"][src] = counts["lookups_ok"].get(src, 0) + report.succeeded_lookups - ok_before
            note_progress()
        new = report.candidates[start:]
        for c in new:
            counts["candidates"][c.source] = counts["candidates"].get(c.source, 0) + 1
        return new

    def relevance(batch: list[Candidate]):
        stop()
        try:
            return ctx.ask("s2_relevance",
                           RelevanceRequest(branch, question, [_paper_view(c) for c in batch], memo), branch), None
        except SlotOutputError as e:
            return None, e

    def extraction(c: Candidate):
        stop()
        try:
            return ctx.ask("s2_extract", ExtractionRequest(branch, question, premises, _paper_view(c), memo),
                           branch), None
        except SlotOutputError as e:
            return None, e

    def judge_and_extract(cands: list[Candidate]) -> None:
        keep, missing = split_by_abstract(cands)                       # d
        for src, n in missing.items():
            counts["no_abstract"][src] = counts["no_abstract"].get(src, 0) + n
        batches = [keep[i:i + st.relevance_batch] for i in range(0, len(keep), st.relevance_batch)]
        to_extract = []
        for batch, (rel_call, err) in zip(batches, _parallel(relevance, batches, st.branch_workers)):   # e
            if err is not None:
                counts["relevance_failed"] += len(batch)
                slot_failures.append({"slot": "s2_relevance", "call_id": err.call_id, "papers": len(batch),
                                      "error": str(err)[:200]})
                continue
            out = rel_call.value
            counts["relevance_missing"] += len(out.missing)
            counts["relevance_bad_items"] += out.bad_items
            for c in batch:
                s = out.scores.get(c.paper.paper_id)
                if s is None:
                    continue
                counts["relevance_judged"] += 1
                scored.append((c, s))
                if s >= st.relevance_keep:
                    counts["relevance_kept"] += 1
                    to_extract.append((c, s, rel_call, out))
        results = _parallel(extraction, [c for c, *_ in to_extract], st.branch_workers)      # f
        for (c, s, rel_call, out), (ex_call, err) in zip(to_extract, results):
            if err is not None:
                counts["extraction_failed"] += 1
                slot_failures.append({"slot": "s2_extract", "call_id": err.call_id, "paper_id": c.paper.paper_id,
                                      "error": str(err)[:200]})
                continue
            ex = ex_call.value
            if ex is None:
                counts["extraction_none"] += 1
                continue
            ok, bad = check_quotes(ex.quotes, c.paper)
            counts["quotes_dropped"] += len(bad)
            for x in bad:
                by = counts["quotes_dropped_by_reason"]
                by[x["reason"]] = by.get(x["reason"], 0) + 1
                dropped_quotes.append({"paper_id": c.paper.paper_id, **x})
            if not ok:
                counts["evidence_dropped"] += 1
                continue
            content = {"paper_id": c.paper.paper_id, "bibliography": c.paper.bibliography(), "source": c.source,
                       "query": {"term": c.term, "origin": c.term_origin, "field": c.field, "round": c.round},
                       "duplicates": c.duplicates, "also_found_by": c.also_found_by, "quotes": ok,
                       "paraphrase": ex.paraphrase, "relevance": s,
                       "abstracts": {k: v for k, v in c.paper.abstracts.items() if v in c.paper.match_abstracts()},
                       "keywords": c.paper.keywords, "raw": c.paper.raw}
            if branch == BRIDGE:
                content["proximity"] = out.proximity.get(c.paper.paper_id, "")
            if branch == PREMISE:
                content["premise_numbers"] = ex.premise_numbers
            pool.post(EVIDENCE, branch, content, tag=branch, meta=llm_meta([rel_call, ex_call]))
            counts["evidence_posted"] += 1
            evidence_papers.add(c.paper.paper_id)

    judge_and_extract(search_round([(t["term"], t["origin"]) for t in terms_used], 1, alloc))   # c~f

    # g. 재검색 판단
    recheck = {"needed": False, "done": False, "impossible": False, "new_terms": [], "detail_calls": 0}
    if needs_recheck(len(evidence_papers), st):
        recheck["needed"] = True
        for c in detail_targets(scored, st):
            client = ctx.clients.get(c.source)
            if c.source != KCI or client is None:
                continue
            stop()
            merged, res = client.enrich(c.paper)
            recheck["detail_calls"] += res.calls
            counts["calls"][c.source] = counts["calls"].get(c.source, 0) + res.calls
            if res.failed:
                report.failures.append(LookupFailure(c.source, c.paper.source_id, "detail", res.error))
            else:
                c.paper = merged
        kw_lists = [c.paper.keywords for c, s in scored if s >= st.recheck_term_min_score]
        found = new_terms(kw_lists, [t["term"] for t in terms_used], st)
        recheck["new_terms"] = [{"term": t, "lang": l} for t, l in found]
        if found:
            terms_used += [{"term": t, "lang": l, "origin": ORIGIN_RECHECK} for t, l in found]
            note_progress()
            judge_and_extract(search_round([(t, ORIGIN_RECHECK) for t, _ in found], 2, alloc_recheck))
            recheck["done"] = True
        else:
            recheck["impossible"] = True

    # h. 용어표(재검색까지 끝난 뒤 2점 이상 남은 논문 전부로 한 번)
    kept_views = [_paper_view(c) for c, s in scored if s >= st.relevance_keep]
    term_doc = None
    if kept_views:
        stop()
        try:
            tt_call = ctx.ask("s2_terms", TermsRequest(branch, question, kept_views), branch)
            term_doc = pool.post(TERMS, branch, {"entries": tt_call.value.entries}, tag=branch,
                                 meta=llm_meta([tt_call]))
        except SlotOutputError as e:
            slot_failures.append({"slot": "s2_terms", "call_id": e.call_id, "error": str(e)[:200]})

    # i. 완료
    counts["duplicates_dropped"] = report.duplicates_dropped
    counts["replaced_for_abstract"] = report.replaced_for_abstract
    counts["broken_records"] = report.broken_records
    if counts["evidence_posted"]:
        status = ST_OK
    elif report.failures and report.succeeded_lookups == 0:
        status = ST_FAILED
    else:
        status = ST_EMPTY
    meta = llm_meta([q_call])
    if slot_retries:
        meta["llm_calls"] = [a["call_id"] for a in slot_retries if a["call_id"]] + meta.get("llm_calls", [])
    fixed_terms = [{"term": t["term"], "lang": t["lang"],
                    "candidates": sum(1 for c in report.candidates if c.term == t["term"])}
                   for t in terms_used if t["origin"] == ORIGIN_FIXED]
    pool.post_done(branch, status, counts=counts, terms_used=terms_used, terms_dropped=q.dropped + fixed_dropped,
                   fixed_terms=fixed_terms,
                   lookup_failures=[f.__dict__ for f in report.failures], recheck=recheck,
                   dropped_quotes=dropped_quotes, slot_failures=slot_failures, slot_retries=slot_retries,
                   unconnected_sources=alloc.unconnected, skipped_sources=alloc.skipped, allocation=allocation,
                   academy_judgment=judgment,
                   evidence_papers=len(evidence_papers), term_table=term_doc.doc_id if term_doc else None,
                   meta=meta)


# S3 ------------------------------------------------------------------------
def other_branch_views(memos: dict[str, dict], own: str) -> dict[str, dict]:
    """S3가 함께 보는 다른 갈래의 기준: 질문(전제 갈래는 전제 목록), 답한다의 뜻, 다리 갈래는 대상(가까움의 기준).
    해당 없음 갈래는 넣지 않는다."""
    out = {}
    for b, m in memos.items():
        if b == own or m.get("not_applicable"):
            continue
        v = {k: m[k] for k in ("question", "premises", "answer_scope") if m.get(k) not in (None, "", [])}
        if b == BRIDGE and m.get("target"):
            v["target"] = m["target"]
        out[b] = v
    return out


def _judge_one(ctx: Context, memos: dict, ev):
    """근거 하나를 판정한다(문서는 올리지 않음). (근거, 근거확인 내용, meta, 판정 출력 또는 None)"""
    stop_if_closed(ctx.pool, S3)
    others = {} if ev.content.get("moved_from") else other_branch_views(memos, ev.tag)
    try:
        call = ctx.ask("s3_judge", S3Request(memos.get(ev.tag, {}),
                                             {"evidence_id": ev.doc_id, "branch": ev.tag,
                                              **{k: x for k, x in ev.content.items() if k != "raw"}}, others), S3)
        out = call.value
        a, b, why = out.paraphrase_supported, out.answers_question, out.reasons
        meta = llm_meta([call])
    except SlotOutputError as e:
        out = None
        a, b, why = JUDGE_FAILED, JUDGE_FAILED, str(e)[:200]
        meta = {"llm_calls": [e.call_id] if e.call_id else []}
    content = {"evidence_id": ev.doc_id, "branch": ev.tag, "paraphrase_supported": a, "answers_question": b,
               "reasons": why, "passed": s3_rules.is_passed(a, b)}
    return ev, content, meta, out


def _move_target(pool: DocumentPool, ev, content: dict, out) -> str:
    """판정이 "아니오"이고 다른 갈래 질문에 답한다고 했으면 그 갈래. 옮기지 않는 경우: 뜻풀이가 받쳐지지 않음,
    이미 옮긴 근거, 같은 논문이 그 갈래에 이미 있음."""
    if out is None or not out.other_branch or content["paraphrase_supported"] != YES:
        return ""
    if ev.content.get("moved_from"):
        return ""
    pid = ev.content.get("paper_id")
    if any(d.content.get("paper_id") == pid for d in pool.find(f"{EVIDENCE}·{out.other_branch}")):
        return ""
    return out.other_branch


def run_s3(ctx: Context, stage: str = S3) -> None:
    """근거가 올라오는 대로 판정하고, 모든 근거(옮긴 근거 포함)의 근거확인이 오르고 다섯 갈래의 완료에 적힌 근거
    수에 닿으면 끝난다. 판정은 동시에 부르되 게이트 자리의 절반만 쓴다. 근거마다 한 번만 부른다.
    판정이 "아니오"인데 다른 갈래의 질문에 답한다고 하면 그 근거를 그 갈래의 근거로 한 번 옮기고(moved_from),
    그 갈래의 기준으로 다시 판정한다. 원래 근거의 근거확인에는 옮긴 곳(moved_to)을 적는다. 다리 갈래로 옮긴 근거의
    가까움과 전제 갈래로 옮긴 근거의 전제 번호는 같은 판정 호출의 출력에서 가져온다.
    판정 함수가 SlotOutputError 밖의 예외를 내면(예: 문서 풀 오류) 그 예외를 올려 S3 실패로 끝낸다."""
    pool = ctx.pool
    workers = max(1, ctx.gate.max_concurrent // 2)
    submitted: set[str] = set()
    futures: list = []
    ex = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="s3")
    try:
        while not pool.is_closed(S3):
            docs = pool.subscribed(S3)
            memos = {d.tag: d.content for d in docs if d.kind == MEMO}
            judged = {d.content["evidence_id"] for d in pool.find(CHECK)}
            for ev in docs:
                if ev.kind == EVIDENCE and ev.doc_id not in judged and ev.doc_id not in submitted:
                    submitted.add(ev.doc_id)
                    futures.append(ex.submit(_judge_one, ctx, memos, ev))
            for f in [f for f in futures if f.done()]:
                futures.remove(f)
                err = f.exception()
                if isinstance(err, StageClosedError):
                    return
                if err is not None:
                    raise err
                ev, content, meta, out = f.result()
                target = _move_target(pool, ev, content, out)
                if target:
                    moved = {**ev.content, "moved_from": {"branch": ev.tag, "evidence_id": ev.doc_id}}
                    moved.pop("proximity", None)
                    moved.pop("premise_numbers", None)
                    if target == BRIDGE:
                        moved["proximity"] = out.other_proximity
                    if target == PREMISE:
                        moved["premise_numbers"] = out.other_premise_numbers
                    mdoc = pool.post(EVIDENCE, S3, moved, tag=target, meta={"moved_by": "s3_rule"})
                    content["moved_to"] = {"branch": target, "evidence_id": mdoc.doc_id}
                pool.post(CHECK, S3, content, meta=meta)
            docs = pool.subscribed(S3)
            dones = [d for d in docs if d.kind == DONE]
            checks = pool.find(CHECK)
            judged = {d.content["evidence_id"] for d in checks}
            pending = [d for d in docs if d.kind == EVIDENCE and d.doc_id not in judged]
            if not futures and not pending and s3_rules.is_finished(dones, checks):
                pool.post_done(S3, ST_OK, counts=s3_rules.counts_from(
                    [d for d in docs if d.kind == EVIDENCE], checks),
                    expected=s3_rules.expected_evidence(dones))
                return
            time.sleep(ctx.poll_sec)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


# S4 (이번 범위 밖) -----------------------------------------------------------------
def run_s4_not_implemented(ctx: Context, stage: str = S4) -> None:
    """게재지 조사는 아직 구현하지 않았다. 완료에 implemented=False를 적어 결과와 비어 있는 곳 항에 싣지 않는다."""
    ctx.pool.post_done(S4, ST_FAILED, error="게재지 조사는 구현하지 않음", implemented=False)


# S5 ------------------------------------------------------------------------
def run_s5(ctx: Context, stage: str = S5) -> None:
    """규칙 부분(근거 항과 정할 것 항의 규칙 문장, 비어 있는 곳 항)을 먼저 답뼈대로 올리고 LLM을 부른다.
    인용 위반이나 형식 오류가 있으면 한 번 다시 부른다. 다시 불러도 실패하면 완료·S5는 실패다.
    전제 근거에는 S3의 판정 이유를 함께 보낸다(전제 문장에 지지·반박과 근거가 다룬 대상을 쓰도록).
    항별 문장 수가 상한을 넘거나 글에 내부 기호가 남으면 완료·S5의 warnings에 센다(자르지 않음)."""
    pool = ctx.pool
    docs = pool.subscribed(S5)
    cards = [d for d in docs if d.kind == INPUT_CARD]
    card = cards[-1] if cards else None
    memo_docs = {d.tag: d for d in docs if d.kind == MEMO}
    memos = {t: d.content for t, d in memo_docs.items()}
    dones = {d.tag: d for d in docs if d.kind == DONE}
    checks = [d for d in docs if d.kind == CHECK]
    check_of = {d.content["evidence_id"]: d.content for d in checks}
    evidence = {d.doc_id: d for d in docs if d.kind == EVIDENCE}
    passed = ar.passed_evidence_ids(checks) & set(evidence)
    passed_view = []
    for i in sorted(passed):
        v = {"evidence_id": i, "branch": evidence[i].tag,
             **{k: x for k, x in evidence[i].content.items() if k not in ("raw", "abstracts")}}
        if evidence[i].tag == PREMISE:
            v["s3_reasons"] = (check_of.get(i) or {}).get("reasons", "")
        passed_view.append(v)
    items_with_evidence = {ITEM_OF_BRANCH[evidence[i].tag] for i in passed}
    rules = ar.rule_sentences(dones, memos, {t: d.doc_id for t, d in memo_docs.items()})
    numbered_rules = ar.number_items(rules)
    gaps = ar.gap_sentences(list(dones.values()), card, checks)
    skeleton_items = {**{k: numbered_rules[k] for k in (*EVIDENCE_ITEMS, DECIDE_ITEM)},
                      GAPS_ITEM: ar.number_gaps(gaps)}
    stop_if_closed(pool, S5)
    skel = pool.post(SKELETON, S5, {"items": skeleton_items})
    req = S5Request(card.content if card else {}, memos, passed_view,
                    {k: [{"no": s["no"], "text": s["text"], "cites": s["cites"]} for s in v]
                     for k, v in numbered_rules.items() if v})
    limits = ar.sentence_limits(ctx.settings, len((memos.get(PREMISE) or {}).get("premises") or []))
    calls: list[SlotCall] = []
    failures: list[dict] = []

    def ask() -> dict | None:
        stop_if_closed(pool, S5)
        try:
            call = ctx.ask("s5_write", req, S5)
        except SlotOutputError as e:
            failures.append({"slot": "s5_write", "call_id": e.call_id, "error": str(e)[:300]})
            return None
        calls.append(call)
        return call.value.items

    def publish(items: dict, final: bool, attempt: int, violations: list[dict], extra_gaps: list[dict] = ()):
        stop_if_closed(pool, S5)
        return pool.post(ANSWER, S5, {"items": {**items, GAPS_ITEM: ar.number_gaps([*gaps, *extra_gaps])},
                                      "final": final, "attempt": attempt, "violations": violations,
                                      "skeleton": skel.doc_id}, meta=llm_meta(calls))

    first = ask()
    if first is None:
        # 형식 오류·호출 실패도 한 번 다시 부른다
        req.violations = [{"problem": "형식 오류", "error": failures[-1]["error"]}]
        first = ask()
    if first is None:
        note = {"kind": ST_FAILED, "text": "S5 답 작성 실패: 규칙이 만든 문장만 실음", "cites": [], "rule": True,
                "flag": ""}
        doc = publish(numbered_rules, True, 2, [], [note])
        pool.post_done(S5, ST_FAILED, error=failures[-1]["error"], slot_failures=failures, final_answer=doc.doc_id,
                       counts={"llm_calls": len(failures)})
        return
    items = ar.number_items(rules, first)
    violations = ar.check_citations(items, passed, items_with_evidence) + ar.symbol_violations(items)
    attempts = len(failures) + len(calls)
    status = ST_OK
    if violations:
        publish(items, False, attempts, violations)
        req.previous, req.violations = {"items": first}, violations
        second = ask()
        attempts += 1
        if second is not None:
            items = ar.number_items(rules, second)
        else:
            status = ST_FAILED   # 다시 부르기가 실패: 첫 답을 검사 결과대로 표시해 최종으로 둔다
        violations = ar.check_citations(items, passed, items_with_evidence) + ar.symbol_violations(items)
        items = ar.mark_unsupported(items, violations)
    warnings = [w for c in calls for w in c.value.warnings]
    over = ar.over_limits(items, limits)
    leftover = ar.leftover_symbols(items)
    warnings += [f"{o['item']}항 문장 {o['sentences']}개(상한 {o['limit']})" for o in over]
    warnings += [f"{x['no']} 글에 남은 내부 기호: {', '.join(x['symbols'])}" for x in leftover]
    doc = publish(items, True, attempts, violations)
    pool.post_done(S5, status, counts={"llm_calls": attempts, "violations_left": len(violations),
                                       "over_limit": over, "leftover_symbols": sum(len(x["symbols"]) for x in leftover),
                                       "sentences": {k: sum(1 for x in items.get(k, []) if not x.get("rule"))
                                                     for k in LLM_ITEMS}},
                   final_answer=doc.doc_id, slot_failures=failures, warnings=warnings,
                   **({"error": "다시 부르기 실패"} if status != ST_OK else {}))


# S6 ------------------------------------------------------------------------
def final_answer(docs) -> Any:
    finals = [d for d in docs if d.kind == ANSWER and d.content.get("final") is True]
    return finals[-1] if finals else None


NOT_CHECKED = "대조 안 함"


FLAGGED = (SUPPORT_VALUES[1], SUPPORT_VALUES[2], FOLLOW_VALUES[2])   # 일부만, 안 받쳐짐, 안 따라 나옴
ACCEPTED = (SUPPORT_VALUES[0], FOLLOW_VALUES[0])                    # 받쳐짐, 따라 나옴


def run_s6(ctx: Context, stage: str = S6) -> None:
    """규칙 문장을 뺀 1~6항 문장을 대조한다. "근거 없음"으로 표시된 문장은 부르지 않고 "대조 안 함"으로 둔다.
    1항 문장은 인용한 문장과 그 문장들이 단 근거 문장을 함께 보고 판정한다. 판정은 동시에 부른다.
    "일부만", "안 받쳐짐", "안 따라 나옴"인 문장은 판정 이유를 주고 한 번 고쳐 쓰게 한 뒤(s5_revise) 다시 판정한다.
    그래도 받쳐짐·따라 나옴이 아니면(고쳐 쓴 글이 비거나 인용이 없어진 경우 포함) 답에서 뺀다. 1항 문장이 뺀
    문장을 인용했으면 그 인용을 지우고, 인용이 모두 없어진 1항 문장도 뺀다. 첫 판정 뒤와 끝에 답확인을 올린다
    (고쳐 쓰는 중에 시간이 다 되면 첫 판정이 남는다)."""
    pool = ctx.pool
    docs = pool.subscribed(S6)
    ans = final_answer(docs)
    if ans is None:
        pool.post_done(S6, ST_EMPTY, reason="최종 답이 없음")
        return
    items = ans.content["items"]
    ev = {d.doc_id: d.content for d in docs if d.kind == EVIDENCE}
    sent = {s["no"]: dict(s, item=k) for k in (ANSWER_ITEM, *EVIDENCE_ITEMS) for s in items.get(k, [])}

    def supports(s: dict) -> list[dict]:
        if s["item"] == ANSWER_ITEM:
            out = []
            for n in s.get("cites", []):
                if n in sent:
                    t = sent[n]
                    out.append({"no": n, "text": t["text"],
                                "quotes": [q for e in t.get("cites", []) if e in ev for q in ev[e]["quotes"]]})
            return out
        return [{"evidence_id": e, "quotes": ev[e]["quotes"]} for e in s.get("cites", []) if e in ev]

    def judge(s: dict) -> dict:
        stop_if_closed(pool, S6)
        try:
            call = ctx.ask("s6_check", S6Request({"no": s["no"], "item": s["item"], "text": s["text"]},
                                                 supports(s)), S6)
            return {"no": s["no"], "item": s["item"], "verdict": call.value.verdict, "reason": call.value.reason,
                    "call_id": call.call_id, "_call": call}
        except SlotOutputError as e:
            return {"no": s["no"], "item": s["item"], "verdict": JUDGE_FAILED, "reason": str(e)[:200],
                    "call_id": e.call_id}

    targets = [s for s in sent.values() if not s.get("rule") and not s.get("flag")]
    skipped = [{"no": s["no"], "item": s["item"], "verdict": NOT_CHECKED, "reason": s["flag"]}
               for s in sent.values() if not s.get("rule") and s.get("flag")]
    workers = max(1, ctx.gate.max_concurrent)
    first = _parallel(judge, targets, workers)
    calls = [v.pop("_call") for v in first if "_call" in v]
    verdicts = {v["no"]: v for v in [*first, *skipped]}
    order = [s["no"] for s in sent.values() if not s.get("rule")]
    pool.post(ANSWER_CHECK, S6, {"answer_id": ans.doc_id, "round": 1, "verdicts": [verdicts[n] for n in order]},
              meta=llm_meta(calls))

    bad = [v for v in first if v["verdict"] in FLAGGED]
    revised, dropped, cites_removed, revise_failed = {}, [], {}, ""
    if bad:
        stop_if_closed(pool, S6)
        req = ReviseRequest([{"no": v["no"], "item": v["item"], "text": sent[v["no"]]["text"],
                              "cites": list(sent[v["no"]].get("cites", [])), "verdict": v["verdict"],
                              "reason": v["reason"], "supports": supports(sent[v["no"]])} for v in bad])
        try:
            rcall = ctx.ask("s5_revise", req, S6)
            calls.append(rcall)
            new_text = rcall.value.revised
        except SlotOutputError as e:
            new_text, revise_failed = {}, str(e)[:200]
        recheck = []
        for v in bad:
            r = new_text.get(v["no"])
            if r and r["text"] and r["cites"]:
                sent[v["no"]] = dict(sent[v["no"]], text=r["text"], cites=r["cites"])
                revised[v["no"]] = {"text": r["text"], "cites": r["cites"]}
                recheck.append(sent[v["no"]])
            else:
                dropped.append({**{k: sent[v["no"]].get(k) for k in ("no", "item", "text", "cites")},
                                "verdict": v["verdict"], "reason": v["reason"],
                                "why": "고쳐 쓰기 실패" if revise_failed else "고쳐 쓴 글이 없음"})
        second = _parallel(judge, recheck, workers)
        calls += [v.pop("_call") for v in second if "_call" in v]
        for v in second:
            v["revised"] = True
            verdicts[v["no"]] = v
            if v["verdict"] not in ACCEPTED:
                dropped.append({**{k: sent[v["no"]].get(k) for k in ("no", "item", "text", "cites")},
                                "verdict": v["verdict"], "reason": v["reason"], "why": "고친 뒤에도 받쳐지지 않음"})
        gone = {d["no"] for d in dropped}
        for s in items.get(ANSWER_ITEM, []):
            if s["no"] in gone or s.get("rule"):
                continue
            cites = revised.get(s["no"], {}).get("cites", s.get("cites", []))
            lost = [c for c in cites if c in gone]
            if lost:
                cites_removed[s["no"]] = lost
                if not [c for c in cites if c not in gone]:
                    dropped.append({"no": s["no"], "item": ANSWER_ITEM, "text": sent[s["no"]]["text"], "cites": cites,
                                    "verdict": verdicts.get(s["no"], {}).get("verdict"), "reason": "",
                                    "why": "인용한 문장이 모두 빠짐"})
    final = [verdicts[n] for n in order]
    doc = pool.post(ANSWER_CHECK, S6, {"answer_id": ans.doc_id, "round": 2, "verdicts": final, "revised": revised,
                                       "dropped": dropped, "cites_removed": cites_removed}, meta=llm_meta(calls))
    tally: dict[str, int] = {}
    for v in final:
        tally[v["verdict"]] = tally.get(v["verdict"], 0) + 1
    pool.post_done(S6, ST_OK, counts={"sentences": len(final), "verdicts": tally,
                                      "judge_failed": tally.get(JUDGE_FAILED, 0), "flagged_first": len(bad),
                                      "revised": len(revised), "dropped": len(dropped)},
                   answer_check=doc.doc_id, **({"revise_error": revise_failed} if revise_failed else {}))


# 결과 조립 ---------------------------------------------------------------------
def assemble(docs) -> dict:
    """답(최종), 답뼈대, 답확인, 게재지후보, 완료, 근거, 근거확인을 합친다.
    최종 답이 없으면(S5 시간 초과 등) 답뼈대의 규칙 문장과 비어 있는 곳 항으로 만든다. 비어 있는 곳 끝에
    S5·S4·S6의 문제를 싣는다(구현하지 않은 단계는 싣지 않음). 게재지 항은 S4가 정상일 때만 둔다.
    통과했지만 어느 문장에도 인용되지 않은 근거는 갈래별로 따로 모은다."""
    ans = final_answer(docs)
    skels = [d for d in docs if d.kind == SKELETON]
    skel = skels[-1] if skels else None
    checks_of_answer = [d for d in docs if d.kind == ANSWER_CHECK and ans is not None
                        and d.content.get("answer_id") == ans.doc_id]
    last_check = checks_of_answer[-1].content if checks_of_answer else {}   # 고쳐 쓰기까지 끝난 마지막 답확인
    verdict_by_no = {v["no"]: v for v in last_check.get("verdicts", [])}
    revised = last_check.get("revised") or {}
    dropped = last_check.get("dropped") or []
    gone = {d["no"] for d in dropped}
    cites_removed = last_check.get("cites_removed") or {}
    items: dict[str, list[dict]] = {k: [] for k in LLM_ITEMS}
    source_items = ans.content["items"] if ans is not None else (skel.content["items"] if skel else {})
    for k, sents in source_items.items():
        if k == GAPS_ITEM or k not in items:
            continue
        for s in sents:
            if s["no"] in gone:
                continue
            s = dict(s)
            if s["no"] in revised:
                s.update(text=revised[s["no"]]["text"], cites=revised[s["no"]]["cites"], revised=True)
            if s["no"] in cites_removed:
                s["cites"] = [c for c in s.get("cites", []) if c not in cites_removed[s["no"]]]
            if s["no"] in verdict_by_no:
                s["check"] = {"verdict": verdict_by_no[s["no"]]["verdict"], "reason": verdict_by_no[s["no"]]["reason"]}
            items[k].append(s)
    dones = {d.tag: d for d in docs if d.kind == DONE}
    gaps = list(source_items[GAPS_ITEM]) if GAPS_ITEM in source_items else ar.gap_sentences(list(dones.values()), None)
    if ans is None:
        gaps.append({"kind": ST_FAILED, "text": "최종 답 없음(답뼈대의 규칙 문장만 실음)" if skel else "최종 답 없음",
                     "cites": [skel.doc_id] if skel else [], "rule": True, "flag": ""})
    known = {s.get("text") for s in gaps}
    for st in (S5, S4, S6):
        d = dones.get(st)
        if d is not None and d.content.get("status") != ST_OK and d.content.get("implemented") is not False:
            why = d.content.get("error") or d.content.get("reason") or ""
            text = f"{STAGE_KO[st]}: {d.content['status']}" + (f" ({why})" if why else "")
            if text not in known:
                gaps.append({"kind": d.content["status"], "text": text, "cites": [d.doc_id], "rule": True, "flag": ""})
    if dropped:
        gaps.append({"kind": "확인에서 빠짐", "text": f"확인에서 빠진 문장 {len(dropped)}개",
                     "cites": [checks_of_answer[-1].doc_id], "rule": True, "flag": ""})
    s6 = dones.get(S6)
    n_s6_failed = ((s6.content.get("counts") or {}).get("judge_failed") or 0) if s6 else 0
    if n_s6_failed:
        gaps.append({"kind": "판정 실패", "text": f"S6 판정 실패 문장 {n_s6_failed}개", "cites": [s6.doc_id],
                     "rule": True, "flag": ""})
    items[GAPS_ITEM] = ar.number_gaps(gaps)
    s4 = dones.get(S4)
    if s4 is not None and s4.content.get("status") == ST_OK:
        venues = [{**d.content, "venue_id": d.doc_id} for d in docs if d.kind == VENUE]
        items[VENUE_ITEM] = [{"no": f"{VENUE_ITEM}.{i}", "text": v.get("journal", ""), "cites": [v["venue_id"]],
                              "rule": True, "venue": v} for i, v in enumerate(venues, 1)]
    checks_by_ev = {d.content["evidence_id"]: d.content for d in docs if d.kind == CHECK}
    cited = {c for k in EVIDENCE_ITEMS for s in items.get(k, []) for c in s.get("cites", [])}

    def card(d, chk):
        c = d.content
        return {"branch": d.tag, "source": c["source"], "bibliography": c["bibliography"], "query": c.get("query"),
                "quotes": c["quotes"], "paraphrase": c["paraphrase"],
                "check": {k: chk.get(k) for k in ("paraphrase_supported", "answers_question", "reasons", "passed")}
                if chk else None, "attribution": KCI_ATTRIBUTION if c["source"] == KCI else ""}

    evidence, unused = {}, {}
    for d in docs:
        if d.kind != EVIDENCE:
            continue
        chk = checks_by_ev.get(d.doc_id) or {}
        if d.doc_id in cited:
            evidence[d.doc_id] = card(d, chk)
        elif chk.get("passed"):
            unused.setdefault(d.tag, {})[d.doc_id] = card(d, chk)
    unused = {b: unused[b] for b in BRANCHES if b in unused}
    every = list(evidence.values()) + [e for by in unused.values() for e in by.values()]
    return {"answer_id": ans.doc_id if ans else None, "skeleton_id": skel.doc_id if skel else None, "items": items,
            "evidence": evidence, "unused_passed": unused,
            "dropped_sentences": dropped,   # 결과 기록(result.json)에만 남기고 결과.md에는 싣지 않는다
            "stage_status": {k: v.content.get("status") for k, v in dones.items()},
            "attribution": KCI_ATTRIBUTION if any(e["source"] == KCI for e in every) else ""}


def run_assemble(ctx: Context, stage: str = ASSEMBLE) -> None:
    result = assemble(ctx.pool.subscribed(ASSEMBLE))
    doc = ctx.pool.post(RESULT, ASSEMBLE, result)
    ctx.pool.post_done(ASSEMBLE, ST_OK, result=doc.doc_id)


DEFAULT_HANDLERS = {**{b: run_branch for b in BRANCHES}, S3: run_s3, S4: run_s4_not_implemented, S5: run_s5,
                    S6: run_s6, ASSEMBLE: run_assemble}
