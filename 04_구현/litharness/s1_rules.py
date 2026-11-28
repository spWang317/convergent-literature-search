"""S0·S1의 규칙 부분과, 평가용으로 앞 단계를 건너뛰는 문서 넣기.

- 입력카드와 완료·S0를 직접 넣어 S0를 건너뛴다.
- 위임메모와 완료·S1을 직접 넣어 S2부터 돌린다.
- S1 규칙: 갈래 틀 고정, 입력 카드 칸 복사, 경계 문장, 답한다의 뜻, 해당 없음 갈래의 완료 올리기.
  해당 없음 완료를 완료·S1보다 먼저 올려, 갈래가 시작될 때 이미 닫혀 있게 한다.
"""
from __future__ import annotations

from .pool import (BRANCHES, BRIDGE, CRITERIA, INPUT_CARD, MEMO, METHOD, PREMISE, S0, S1, ST_FAILED, ST_NA, ST_OK,
                   TARGET, Document, DocumentPool)
from concurrent.futures import ThreadPoolExecutor

from .config import Settings
from .s2_rules import SOURCE_REGISTRY, academy_sources, academy_text
from .slots import InputCard, MemoDraft, S1Request, SlotCall, SlotOutputError, SourcesRequest, call_slot_retry

LLM_JUDGED_SOURCES = ("KCI",)   # 표시 말이 없을 때 LLM에 묻는 학계 소스(지시문 s1_sources.md가 한국 학계를 묻는다)
BY_RULE, BY_LLM, BY_LLM_FAILED, BY_UNCONNECTED = "규칙", "LLM", "LLM 실패", "연결 안 됨"


def llm_meta(calls: list[SlotCall]) -> dict:
    """그 문서를 만든 LLM 호출의 ID와 사용량(문서 meta에 단다)."""
    calls = [c for c in calls if c is not None]
    if not calls:
        return {}
    def total(k):
        vals = [c.usage.get(k) for c in calls if c.usage.get(k) is not None]
        return sum(vals) if vals else None
    return {"llm_calls": [c.call_id for c in calls if c.call_id],
            "model": sorted({c.usage.get("model") for c in calls if c.usage.get("model")}),
            "input_tokens": total("input_tokens"), "output_tokens": total("output_tokens"),
            "seconds": round(total("seconds") or 0, 3)}

BOUNDARY = {
    METHOD: "대상 분야의 이론, 두 분야를 이은 선례, 조합의 전제, 판정 기준은 다른 갈래가 맡는다.",
    TARGET: "자료를 다루는 방법, 두 분야를 이은 선례, 조합의 전제, 판정 기준은 다른 갈래가 맡는다.",
    BRIDGE: "방법 자체와 대상 분야의 이론은 방법·대상 이론 갈래가 맡는다. 여기서는 둘을 이은 선례만 찾는다.",
    PREMISE: "방법 목록과 선례 목록은 다른 갈래가 맡는다. 여기서는 조합이 성립하려면 참이어야 하는 것만 본다.",
    CRITERIA: "대상 분야가 대상에 대해 세운 이론 자체는 대상 이론 갈래가 맡는다. 여기서는 결과를 대조·판정하는 방법을 찾는다.",
}

# 갈래마다 "질문에 답한다"의 뜻. 규칙이 위임메모의 answer_scope 칸에 복사하고, S1(질문을 이보다 좁게 쓰지 않음),
# S2 관련도·근거 추출, S3가 같은 문장을 읽는다. 칸을 두지 않으려면 ANSWER_SCOPE를 빈 사전으로 둔다.
TARGET_OTHER_ACADEMIES = "다른 나라·다른 언어권의 학계가 같은 대상을 논한 것도 포함한다."
ANSWER_SCOPE = {
    METHOD: "위임메모의 '자료와 표현'과 같은 형태의 자료를 비교하거나 나누거나 모형화하는 방법을 제시하거나 쓴 근거. "
            "그 방법이 어느 분야의 자료에 쓰였는지는 묻지 않는다.",
    TARGET: "대상 분야의 논의가 그 대상이나 그 대상이 속한 더 큰 범위의 성질·구조·형식에 대해 말한 것. "
            "한 사례만 다룬 연구도 포함하고, 체계적인 이론을 세웠는지는 묻지 않는다. " + TARGET_OTHER_ACADEMIES,
    BRIDGE: "대상 분야 자료에 방법 분야의 방법을 쓴 선례. 가까움은 따로 적으므로 대상이 멀다는 이유로 거르지 않는다. "
            "그 선례가 어떤 결과를 얻었는지는 묻지 않는다.",
    PREMISE: "근거에 적힌 번호의 전제를 지지하거나 반박하는 근거. 반박도 답이다.",
    CRITERIA: "결과를 검증하거나 대조하거나 판정하는 방법(내부 지표, 외부 기준과의 대조, 사람 판정과의 비교 등). "
              "그 방법이 쓰인 분야는 묻지 않는다.",
}


def seed_input_card(pool: DocumentPool, card: InputCard | dict) -> tuple[Document, Document]:
    """평가용: 입력카드와 완료·S0를 직접 넣는다."""
    card = InputCard(**card) if isinstance(card, dict) else card
    card.validate()
    d1 = pool.post(INPUT_CARD, S0, card.to_dict(), meta={"seeded": True})
    d2 = pool.post_done(S0, ST_OK, meta={"seeded": True}, counts={"input_card": 1})
    return d1, d2


def build_memo(card: dict, draft: MemoDraft, academy_judgment: dict | None = None) -> dict:
    """LLM 출력에 규칙이 입력 카드 칸과 경계 문장을 붙인다. academy_judgment가 있으면 그대로 싣는다."""
    draft.validate()
    extra = {"academy_judgment": academy_judgment} if academy_judgment else {}
    return {**extra, "branch": draft.branch, "question": draft.question,
            "premises": [{"no": i + 1, "text": p} for i, p in enumerate(draft.premises)],
            "seeds_ko": list(draft.seeds_ko), "seeds_en": list(draft.seeds_en),
            "field_natures": list(draft.field_natures),
            # 입력 카드에서 규칙이 복사하는 칸(다리 갈래의 가까움 판정과 갈래 질문의 맥락)
            "target": card.get("target", ""), "data_and_representation": card.get("data_and_representation", ""),
            "research_question": card.get("question", ""), "target_field": card.get("target_field", ""),
            "conditions": card.get("conditions", ""), "intended_method": card.get("intended_method", ""),
            # 입력 카드 '대상'의 검색용 이름(S1이 씀). 대상 이론·다리 갈래의 검색어에 규칙이 넣는다
            "target_terms": dict(draft.target_terms),
            "boundary": BOUNDARY[draft.branch], "answer_scope": ANSWER_SCOPE.get(draft.branch, ""),
            "not_applicable": draft.not_applicable}


def post_s1_outputs(pool: DocumentPool, card: dict, drafts: dict[str, MemoDraft] | list[MemoDraft],
                    seeded: bool = False, meta: dict | None = None, academy_judgment: dict | None = None,
                    **done_fields) -> list[Document]:
    """위임메모 다섯 장, 해당 없음 갈래의 완료, 완료·S1 순서로 올린다."""
    by_branch = drafts if isinstance(drafts, dict) else {d.branch: d for d in drafts}
    if set(by_branch) != set(BRANCHES):
        raise SlotOutputError("위임메모는 다섯 갈래마다 한 장")
    meta = {**({"seeded": True} if seeded else {}), **(meta or {})}
    posted = [pool.post(MEMO, S1, build_memo(card, by_branch[b], academy_judgment), tag=b,
                     meta=meta) for b in BRANCHES]
    na = [b for b in BRANCHES if by_branch[b].not_applicable]
    for b in na:
        posted.append(pool.post_done(S1, ST_NA, of=b, meta={**meta, "posted_by": "s1_rule"},
                                     reason=by_branch[b].not_applicable))
    if academy_judgment:
        done_fields["academy_judgment"] = academy_judgment
    posted.append(pool.post_done(S1, ST_OK, meta=meta, counts={"memos": len(BRANCHES), "not_applicable": na},
                                 **done_fields))
    return posted


def seed_memos(pool: DocumentPool, memos: list[dict]) -> list[Document]:
    """평가용: 저장한 위임메모(build_memo 형식)를 넣는다. 입력카드가 먼저 있어야 한다."""
    cards = pool.find(INPUT_CARD)
    card = cards[0].content if cards else {}
    drafts = [MemoDraft(branch=m["branch"], question=m.get("question", ""),
                        premises=[p["text"] if isinstance(p, dict) else p for p in m.get("premises", [])],
                        seeds_ko=m.get("seeds_ko", []), seeds_en=m.get("seeds_en", []),
                        field_natures=m.get("field_natures", []), not_applicable=m.get("not_applicable", ""),
                        target_terms=dict(m.get("target_terms") or {}))
              for m in memos]
    return post_s1_outputs(pool, card, drafts, seeded=True)


S1_RETRIES = 1   # S1은 버릴 단위가 실행 전체라 형식 실패면 같은 요청으로 한 번 더 부른다


def judge_sources(ctx, card: dict) -> tuple[dict, list[SlotCall], list[dict], list[dict]]:
    """학계 소스마다 찾을지의 판정: ({소스: {"related", "by", "reason"}}, 성공한 호출, 성공 전 다시 부른 기록,
    끝내 실패한 기록).

    입력 카드의 대상·대상 분야·자료와 표현에 표시 말이 있으면 규칙으로 관련(LLM을 부르지 않음). 없으면 LLM에
    한 번 묻고(형식 실패면 한 번 더), 끝내 실패하면 related=None(몫 함수는 그 소스를 빼지 않고 보조로 둔다).
    소스가 연결되어 있지 않으면 묻지 않고 related=None(몫 함수가 "연결 안 된 소스"로 적는다).
    """
    settings = getattr(ctx, "settings", None) or Settings()
    matched = set(academy_sources(academy_text(card), settings))
    out: dict[str, dict] = {}
    calls: list[SlotCall] = []
    retried: list[dict] = []
    failures: list[dict] = []
    connected = getattr(ctx, "clients", None)
    for spec in SOURCE_REGISTRY:
        if not spec.academy:
            continue
        if spec.name in matched:
            out[spec.name] = {"related": True, "by": BY_RULE, "reason": ""}
        elif connected and spec.name not in connected:
            out[spec.name] = {"related": None, "by": BY_UNCONNECTED, "reason": ""}
        elif spec.name in LLM_JUDGED_SOURCES:
            try:
                call = call_slot_retry(ctx.llm, "s1_sources", SourcesRequest(card), retries=S1_RETRIES,
                                       gate=ctx.gate, log=ctx.usage, stage=S1)
            except SlotOutputError as e:
                failures += [{"slot": "s1_sources", **a} for a in getattr(e, "attempts", [])]
                out[spec.name] = {"related": None, "by": BY_LLM_FAILED, "reason": str(e)[:200]}
                continue
            retried += [{"slot": "s1_sources", **a} for a in call.retried]
            calls.append(call)
            out[spec.name] = {"related": call.value.related, "by": BY_LLM, "reason": call.value.reason[:300]}
        else:
            out[spec.name] = {"related": False, "by": BY_RULE, "reason": ""}
    return out, calls, retried, failures


def run_s1(ctx, stage: str = S1) -> None:
    """S1 처리기: LLM이 쓴 갈래별 메모를 검사하고 올린다. 형식에 어긋나면 한 번 더 부르고, 두 번째도 어긋나면
    완료·S1을 실패로 올린다(두 호출 ID를 모두 적음)."""
    pool = ctx.pool
    cards = pool.subscribed(S1)
    card = cards[-1].content if cards else {}
    # 소스 판정은 물음 쪼개기와 동시에 부른다(차례로 부르면 S1 시간 상한을 둘이 나눠 쓰게 된다)
    with ThreadPoolExecutor(max_workers=1) as ex:
        judging = ex.submit(judge_sources, ctx, card)
        try:
            call = call_slot_retry(ctx.llm, "s1_split", S1Request(card), retries=S1_RETRIES, gate=ctx.gate,
                                   log=ctx.usage, stage=S1)
            split_error = None
        except SlotOutputError as e:
            split_error = e
        judgment, source_calls, source_retried, source_failures = judging.result()
    if split_error is not None:
        e = split_error
        pool.post_done(S1, ST_FAILED, error=str(e)[:300],
                       slot_failures=[{"slot": "s1_split", **a} for a in getattr(e, "attempts", [])])
        return
    retried = [{"slot": "s1_split", **a} for a in call.retried] + source_retried
    extra = {"slot_retries": retried} if retried else {}
    if source_failures:
        extra["slot_failures"] = source_failures
    meta = llm_meta([call, *source_calls])
    failed_ids = [a["call_id"] for a in retried + source_failures if a.get("call_id")]
    if failed_ids:
        meta["llm_calls"] = failed_ids + meta.get("llm_calls", [])
    post_s1_outputs(pool, card, call.value, meta=meta, academy_judgment=judgment, **extra)
