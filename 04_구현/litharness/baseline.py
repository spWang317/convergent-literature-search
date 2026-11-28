"""갈래 없는 판(비교 기준선). 하네스에서 물음을 다섯 갈래로 나누는 것 하나만 빼고 나머지를 같게 둔다.

하네스의 함수를 그대로 불러 쓴다. 다른 것은 다음뿐이다.
- S1이 없다. 규칙이 위임메모 한 장을 만든다(질문 = 입력 카드의 물음에 대상과 자료와 표현을 붙인 한 문장,
  답한다의 뜻 = BASELINE_SCOPE, 경계 없음). 대상 이름(한·영)과 씨앗 검색어는 작은 LLM 호출 한 번
  (baseline_names, 지시문 prompts/baseline/target_terms.md)으로 받는다. 형식 실패면 한 번 더 부른다.
  다른 네 갈래는 규칙이 "해당 없음" 완료를 올린다.
  하나뿐인 조사는 문서 풀의 갈래 자리 하나(UNIFIED, 대상 이론 갈래 자리)를 빌려 쓴다. 이 자리는 하네스에서
  대상 이름을 고정 검색어로 넣는 자리라, 기준선의 검색어에도 대상 이름이 고정으로 들어가고 언어가 빈 자리는
  씨앗으로 채워진다. 결과에는 갈래 이름을 내지 않는다.
- 검색 예산의 총량을 하네스 한 실행과 같게 둔다: 검색어 언어별 상한, 후보 상한, 재검색 상한, KCI 상세 조회 상한,
  재검색 문턱(근거 논문 수)은 하네스 값 × 갈래 수. 소스 몫은 하네스의 몫 함수(allocate)를 다섯 갈래에 대해 불러 더한 것과 같게 한다.
- 답은 1 물음에 대한 답, 2 근거로 받친 문장, 3 연구자가 정할 것, 4 비어 있는 곳으로 쓴다(S5 지시문
  prompts/baseline/s5_write.md). 2의 맨 앞에 조사 기록 규칙 문장(검색어 목록, 소스, 통과 수)을 둔다.
- 갈래가 하나라 전제 번호, 가까움 표시, 다른 갈래로 옮기기가 생기지 않는다.
S2, S3, S6의 절차와 지시문, 모델, 소스는 하네스와 같다.
"""
from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

from . import answer_rules as ar
from .config import Settings
from .items import ANSWER_ITEM, DECIDE_ITEM, EVIDENCE_ITEMS, GAPS_ITEM, LLM_ITEMS
from .llm.anthropic_slots import INPUT_TOKEN_GUARD, AnthropicSlots
from .llm.render import render
from .llm_gate import LLMCallError, LLMReply, parse_json_text
from .pool import (ASSEMBLE, BRANCH_KO, BRANCHES, CHECK, DONE, EVIDENCE, INPUT_CARD, MEMO, RESULT, S1, S5, TARGET,
                   SKELETON, ANSWER, ST_FAILED, ST_NA, ST_OK)
from .report import _bib
from .s2_rules import academy_sources, academy_text, allocate
from .stages import (DEFAULT_HANDLERS, Context, assemble, llm_meta, run_branch, stop_if_closed)
from .slots import S5Request, SlotCall, SlotOutputError

VARIANT = "baseline"
UNIFIED = TARGET                       # 하나뿐인 조사가 빌려 쓰는 갈래 자리(결과에는 이 이름을 내지 않는다)
UNIFIED_LABEL = "검색"
BASELINE_SCOPE = ("물음에 답하는 데 쓸 수 있는 근거(방법, 같은 대상이나 가까운 대상의 선행 연구, 대상에 대한 논의, "
                  "물음이 딛고 선 전제, 결과를 검증하는 방법 가운데 무엇이든)")
NA_REASON = "갈래 없는 판: 조사는 하나만 한다"
PROMPT_PATH = Path(__file__).resolve().parent / "llm" / "prompts" / "baseline" / "s5_write.md"
EVIDENCE_ITEM = EVIDENCE_ITEMS[0]      # 근거로 받친 문장을 쓰는 항(답의 2)
_STR = {"type": "string"}
NAMES_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["target_terms", "seeds_ko", "seeds_en"],
                "properties": {"target_terms": {"type": "object", "additionalProperties": False, "required": ["ko", "en"],
                                                "properties": {"ko": _STR, "en": _STR}},
                               "seeds_ko": {"type": "array", "items": _STR},
                               "seeds_en": {"type": "array", "items": _STR}}}
# 답의 항 번호 → 결과의 부분 번호와 제목
PARTS = {ANSWER_ITEM: ("1", "물음에 대한 답"), EVIDENCE_ITEM: ("2", "근거로 받친 문장"),
         DECIDE_ITEM: ("3", "연구자가 정할 것"), GAPS_ITEM: ("4", "비어 있는 곳")}


# 설정 ---------------------------------------------------------------------------
PAIR_CARD_KEYS = ("target", "target_field", "data_and_representation", "question")


def judgment_from_run(run_dir: Path, card: dict | None = None) -> dict:
    """짝이 되는 하네스 실행 폴더의 pool.jsonl에서 완료·S1의 학계 소스 판정을 읽는다(없으면 {}).
    card를 주면 그 실행의 입력 카드와 PAIR_CARD_KEYS가 같은지 보고, 다르면 ValueError."""
    judgment, run_card = {}, None
    for line in (Path(run_dir) / "pool.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d.get("kind") == INPUT_CARD and run_card is None:
            run_card = d.get("content") or {}
        if d.get("kind") == DONE and d.get("tag") == S1 and d.get("content", {}).get("academy_judgment"):
            judgment = d["content"]["academy_judgment"]
    if card is not None:
        diff = [k for k in PAIR_CARD_KEYS if (run_card or {}).get(k, "") != card.get(k, "")]
        if diff:
            raise ValueError(f"짝 실행의 입력 카드와 다름: {diff}")
    return judgment


def needs_judgment(card: dict, base: Settings | None = None) -> bool:
    """표시 말이 없어 하네스가 S1에서 LLM에 물었을 카드인가."""
    return not academy_sources(academy_text(card), base or Settings())


def harness_quotas(target_field: str, base: Settings, available=("OpenAlex", "KCI"), cap: int | None = None,
                   judged: dict | None = None) -> dict:
    """하네스의 다섯 갈래가 실제로 나누는 소스 몫의 합(하네스의 몫 함수를 갈래마다 불러 더함).
    judged: 하네스 S1의 학계 소스 판정({소스: True/False/None}). 짝이 되는 하네스 실행과 같은 값을 넣는다."""
    total: dict[str, int] = {}
    for b in BRANCHES:
        for src, q in allocate(b, target_field, available=available, settings=base, cap=cap,
                               judged=judged).quotas.items():
            total[src] = total.get(src, 0) + q
    return total


def baseline_settings(target_field: str, base: Settings | None = None, available=("OpenAlex", "KCI"),
                      judged: dict | None = None) -> Settings:
    """하네스 한 실행과 같은 총량의 설정. 소스 몫은 갈래 자리 하나의 몫 함수가 다섯 갈래 합과 같게 나오도록
    주 소스 몫의 비율(main_share)을 정하고, 두 차례(첫 차례, 재검색) 모두 합과 같은지 확인한다."""
    base = base or Settings()
    n = len(BRANCHES)
    want = harness_quotas(target_field, base, available, judged=judged)
    want_recheck = harness_quotas(target_field, base, available, cap=base.recheck_cap, judged=judged)
    probe = allocate(UNIFIED, target_field, available=available, settings=base, judged=judged)
    main_total = sum(want.get(s, 0) for s in probe.main)
    s = replace(base, branch_cap=base.branch_cap * n, recheck_cap=base.recheck_cap * n,
                max_terms_per_lang=base.max_terms_per_lang * n, recheck_detail_max=base.recheck_detail_max * n,
                recheck_min_papers=base.recheck_min_papers * n,
                main_share=main_total / (base.branch_cap * n))
    got = allocate(UNIFIED, target_field, available=available, settings=s, judged=judged).quotas
    got_recheck = allocate(UNIFIED, target_field, available=available, settings=s, cap=s.recheck_cap,
                           judged=judged).quotas
    if got != want or got_recheck != want_recheck:
        raise ValueError(f"소스 몫이 하네스 합과 다름: {got} != {want} 또는 {got_recheck} != {want_recheck}")
    return s


def baseline_time_limits(settings: Settings) -> dict[str, float]:
    """하네스의 단계 상한. 하나뿐인 조사는 하네스의 갈래 두 차례(방법·대상 이론·전제 → 다리·판정)에 해당하는
    시간을 준다."""
    from .pool import default_time_limits
    limits = default_time_limits(settings.branch_timeout_sec, settings.other_timeout_sec)
    limits["S5"] = settings.s5_timeout_sec
    limits["S6"] = settings.s6_timeout_sec
    limits[UNIFIED] = settings.branch_timeout_sec * 2
    return limits


# S1 대신 ------------------------------------------------------------------------
def baseline_question(card: dict) -> str:
    return f"{card.get('question', '').strip()} (대상: {card.get('target', '').strip()}, " \
           f"자료와 표현: {card.get('data_and_representation', '').strip()})"


NAMES_SLOT = "baseline_names"
NAMES_PROMPT_PATH = PROMPT_PATH.parent / "target_terms.md"
NAMES_RETRIES = 1


def parse_names(out) -> dict:
    """{"target_terms": {"ko", "en"}, "seeds_ko": [...], "seeds_en": [...]}. 대상 이름은 문자열이어야 하고(형식 실패),
    씨앗은 문자열만 언어마다 앞에서 셋까지 받는다."""
    if not isinstance(out, dict) or not isinstance(out.get("target_terms"), dict):
        raise SlotOutputError("대상 이름 출력은 {'target_terms': {...}}")
    tt = out["target_terms"]
    if not all(isinstance(tt.get(k, ""), str) for k in ("ko", "en")):
        raise SlotOutputError("target_terms는 {ko, en} 문자열")
    names = {k: " ".join(tt[k].split()) for k in ("ko", "en") if (tt.get(k) or "").strip()}
    seeds = {}
    for k in ("seeds_ko", "seeds_en"):
        v = out.get(k) if isinstance(out.get(k), list) else []
        seeds[k] = [" ".join(x.split()) for x in v if isinstance(x, str) and x.strip()][:3]
    return {"target_terms": names, **seeds}


def ask_names(ctx: Context, card: dict) -> tuple[dict, list[dict], list[str]]:
    """대상 이름과 씨앗을 받는 호출(형식 실패면 한 번 더). (출력, 실패한 시도, 호출 ID). 끝내 실패하면 빈 출력."""
    fn = getattr(ctx.llm, NAMES_SLOT)
    timeout_of = getattr(ctx.llm, "gate_timeout", None)
    failures, ids = [], []
    for _ in range(NAMES_RETRIES + 1):
        raw, usage, err = None, {}, ""
        try:
            raw, usage = ctx.gate.call(lambda: fn(card), timeout=timeout_of(NAMES_SLOT) if callable(timeout_of) else None)
            value = parse_names(parse_json_text(raw) if isinstance(raw, str) else raw)
        except LLMCallError as e:
            usage, err, raw = getattr(e, "usage", {}), f"호출 실패: {e}", getattr(e, "raw_output", None)
        except ValueError as e:            # 읽을 수 없는 글, 형식 오류(SlotOutputError 포함)
            err = str(e) or "형식 오류"
        cid = ctx.usage.record(S1, NAMES_SLOT, usage, not err, err[:300], raw if isinstance(raw, str) else None)
        ids.append(cid)
        if not err:
            return value, failures, ids
        failures.append({"slot": NAMES_SLOT, "call_id": cid, "error": err[:200]})
    return {"target_terms": {}, "seeds_ko": [], "seeds_en": []}, failures, ids


def baseline_memo(card: dict, names: dict | None = None) -> dict:
    """규칙이 만드는 위임메모 한 장. 경계는 두지 않는다. 대상 이름과 씨앗은 ask_names가 받은 것."""
    names = names or {}
    return {"branch": UNIFIED, "question": baseline_question(card), "premises": [],
            "seeds_ko": list(names.get("seeds_ko") or []), "seeds_en": list(names.get("seeds_en") or []),
            "field_natures": [], "target": card.get("target", ""),
            "data_and_representation": card.get("data_and_representation", ""),
            "research_question": card.get("question", ""), "target_field": card.get("target_field", ""),
            "conditions": card.get("conditions", ""), "intended_method": card.get("intended_method", ""),
            "target_terms": dict(names.get("target_terms") or {}), "boundary": "", "answer_scope": BASELINE_SCOPE,
            "not_applicable": ""}


def run_s1_baseline(ctx: Context, stage: str = S1, judgment: dict | None = None) -> None:
    """judgment: 짝이 되는 하네스 실행 S1의 학계 소스 판정(academy_judgment). 있으면 메모에 실어 몫이 하네스와 같게."""
    pool = ctx.pool
    cards = pool.subscribed(S1)
    card = cards[-1].content if cards else {}
    names, failures, ids = ask_names(ctx, card)
    stop_if_closed(pool, S1)
    memo = baseline_memo(card, names)
    if judgment:
        memo["academy_judgment"] = judgment
    pool.post(MEMO, S1, memo, tag=UNIFIED, meta={"posted_by": "baseline_rule", "llm_calls": ids})
    others = [b for b in BRANCHES if b != UNIFIED]
    for b in others:
        pool.post_done(S1, ST_NA, of=b, meta={"posted_by": "baseline_rule"}, reason=NA_REASON)
    pool.post_done(S1, ST_OK, meta={"posted_by": "baseline_rule", "llm_calls": ids},
                   counts={"memos": 1, "not_applicable": others}, variant=VARIANT,
                   **({"academy_judgment": judgment} if judgment else {}),
                   **({"slot_failures" if len(failures) > NAMES_RETRIES else "slot_retries": failures}
                      if failures else {}))


# S5 ------------------------------------------------------------------------------
def _relabel(text: str) -> str:
    """하네스 규칙 문장에 붙는 갈래 이름(빌려 쓴 자리)을 조사 이름으로."""
    k = BRANCH_KO[UNIFIED]
    text = re.sub(rf"^{k} 갈래: ", "", text)
    text = re.sub(rf"^{k}: ", f"{UNIFIED_LABEL}: ", text)
    return text.replace(f"({k} ", f"({UNIFIED_LABEL} ").replace(f"({k})", f"({UNIFIED_LABEL})")


def baseline_rule_sentences(dones: dict, s3_done) -> dict[str, list[dict]]:
    """근거로 받친 문장 항 맨 앞에 조사 기록 한 줄(검색어 목록, 소스, 통과 수). 판정하지 못한 근거가 있으면 그 줄."""
    d = dones.get(UNIFIED)
    c = d.content if d else {}
    sc = (s3_done.content.get("counts") or {}) if s3_done else {}
    passed = (sc.get("passed_by_branch") or {}).get(UNIFIED, 0)
    unjudged = (sc.get("unchecked_by_branch") or {}).get(UNIFIED, 0) + \
        (sc.get("judge_failed_by_branch") or {}).get(UNIFIED, 0)
    shown = f"통과한 근거 {passed}편" if not unjudged else f"판정한 근거 가운데 통과 {passed}편(판정하지 못함 {unjudged}편)"
    text = f"{UNIFIED_LABEL}: {ar._search_summary(c)}, {shown}"
    if c.get("status") not in (None, ST_OK, "결과 없음"):
        text += f" (조사 상태: {c['status']})"
    out = [{"text": text, "cites": [x.doc_id for x in (d, s3_done) if x is not None], "rule": True, "flag": "",
            "zero": passed == 0 and not unjudged}]
    u = ar.unchecked_sentence(UNIFIED, s3_done) if s3_done is not None else None
    if u is not None:
        out.append({**u, "text": _relabel(u["text"])})
    return {EVIDENCE_ITEM: out}


def baseline_limits(settings: Settings) -> dict[str, int]:
    """답 1은 하네스 1항과 같게, 답 2는 하네스 근거 항 상한의 합, 답 3은 하네스 정할 것과 같게."""
    return {ANSWER_ITEM: settings.max_sentences_answer,
            EVIDENCE_ITEM: settings.max_sentences_evidence * len(EVIDENCE_ITEMS),
            DECIDE_ITEM: settings.max_sentences_decide}


def run_s5_baseline(ctx: Context, stage: str = S5) -> None:
    """하네스 S5와 같은 흐름(답뼈대 → LLM → 인용·내부 기호 검사 → 한 번 다시 부르기 → "근거 없음" 표시)을
    갈래 없는 답 구성으로 한다."""
    pool = ctx.pool
    docs = pool.subscribed(S5)
    cards = [d for d in docs if d.kind == INPUT_CARD]
    card = cards[-1] if cards else None
    memos = {d.tag: d.content for d in docs if d.kind == MEMO}
    dones = {d.tag: d for d in docs if d.kind == DONE}
    checks = [d for d in docs if d.kind == CHECK]
    evidence = {d.doc_id: d for d in docs if d.kind == EVIDENCE}
    passed = ar.passed_evidence_ids(checks) & set(evidence)
    passed_view = [{"evidence_id": i, "branch": evidence[i].tag,
                    **{k: x for k, x in evidence[i].content.items() if k not in ("raw", "abstracts")}}
                   for i in sorted(passed)]
    rules = baseline_rule_sentences(dones, dones.get("S3"))
    numbered_rules = ar.number_items(rules)
    gaps = [{**g, "text": _relabel(g["text"])} for g in ar.gap_sentences(list(dones.values()), card, checks)]
    stop_if_closed(pool, S5)
    skel = pool.post(SKELETON, S5, {"items": {EVIDENCE_ITEM: numbered_rules[EVIDENCE_ITEM],
                                              GAPS_ITEM: ar.number_gaps(gaps)}})
    req = S5Request(card.content if card else {}, memos, passed_view,
                    {k: [{"no": s["no"], "text": s["text"], "cites": s["cites"]} for s in v]
                     for k, v in numbered_rules.items() if v})
    with_evidence = {EVIDENCE_ITEM} if passed else set()
    calls: list[SlotCall] = []
    failures: list[dict] = []

    def ask():
        stop_if_closed(pool, S5)
        try:
            call = ctx.ask("s5_write", req, S5)
        except SlotOutputError as e:
            failures.append({"slot": "s5_write", "call_id": e.call_id, "error": str(e)[:300]})
            return None
        calls.append(call)
        return {k: v for k, v in call.value.items.items() if k in (ANSWER_ITEM, EVIDENCE_ITEM, DECIDE_ITEM)}

    def publish(items, final, attempt, violations, extra_gaps=()):
        stop_if_closed(pool, S5)
        return pool.post(ANSWER, S5, {"items": {**items, GAPS_ITEM: ar.number_gaps([*gaps, *extra_gaps])},
                                      "final": final, "attempt": attempt, "violations": violations,
                                      "skeleton": skel.doc_id, "variant": VARIANT}, meta=llm_meta(calls))

    def check(items):
        return ar.check_citations(items, passed, with_evidence) + ar.symbol_violations(items)

    first = ask()
    if first is None:
        req.violations = [{"problem": "형식 오류", "error": failures[-1]["error"]}]
        first = ask()
    if first is None:
        note = {"kind": ST_FAILED, "text": "답 작성 실패: 규칙이 만든 문장만 실음", "cites": [], "rule": True, "flag": ""}
        doc = publish(numbered_rules, True, 2, [], [note])
        pool.post_done(S5, ST_FAILED, error=failures[-1]["error"], slot_failures=failures, final_answer=doc.doc_id,
                       counts={"llm_calls": len(failures)})
        return
    items = ar.number_items(rules, first)
    violations = check(items)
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
            status = ST_FAILED
        violations = check(items)
        items = ar.mark_unsupported(items, violations)
    warnings = [w for c in calls for w in c.value.warnings]
    over = ar.over_limits(items, baseline_limits(ctx.settings))
    leftover = ar.leftover_symbols(items)
    warnings += [f"{o['item']}항 문장 {o['sentences']}개(상한 {o['limit']})" for o in over]
    warnings += [f"{x['no']} 글에 남은 내부 기호: {', '.join(x['symbols'])}" for x in leftover]
    doc = publish(items, True, attempts, violations)
    pool.post_done(S5, status, counts={"llm_calls": attempts, "violations_left": len(violations), "over_limit": over,
                                       "leftover_symbols": sum(len(x["symbols"]) for x in leftover),
                                       "sentences": {k: sum(1 for x in items.get(k, []) if not x.get("rule"))
                                                     for k in LLM_ITEMS}},
                   final_answer=doc.doc_id, slot_failures=failures, warnings=warnings, variant=VARIANT,
                   **({"error": "다시 부르기 실패"} if status != ST_OK else {}))


# 결과 조립 --------------------------------------------------------------------------
def baseline_result(result: dict) -> dict:
    """하네스 결과 조립의 결과를 갈래 없는 답 구성으로 옮긴다: 쓰지 않은 항을 빼고 항 번호를 부분 번호로
    (2의 문장 번호는 1의 인용과 글이 가리키므로 그대로 둔다), 비어 있는 곳과 부록의 갈래 이름을 조사 이름으로."""
    items = {}
    for k, (part, _) in PARTS.items():
        sents = result["items"].get(k) or []
        if k in (DECIDE_ITEM, GAPS_ITEM):
            sents = [{**s, "no": f"{part}.{s['no'].split('.', 1)[1]}",
                      "text": _relabel(s["text"]) if k == GAPS_ITEM else s["text"]} for s in sents]
        items[part] = sents
    merged = {}
    for v in (result.get("unused_passed") or {}).values():
        merged.update(v)
    return {**result, "items": items, "unused_passed": {UNIFIED_LABEL: merged} if merged else {},
            "parts": {p: t for p, t in PARTS.values()}, "variant": VARIANT}


def run_assemble_baseline(ctx: Context, stage: str = ASSEMBLE) -> None:
    result = baseline_result(assemble(ctx.pool.subscribed(ASSEMBLE)))
    doc = ctx.pool.post(RESULT, ASSEMBLE, result)
    ctx.pool.post_done(ASSEMBLE, ST_OK, result=doc.doc_id, variant=VARIANT)


def baseline_handlers(judgment: dict | None = None) -> dict:
    def s1(ctx, stage=S1):
        run_s1_baseline(ctx, stage, judgment)
    return {S1: s1, UNIFIED: run_branch, "S3": DEFAULT_HANDLERS["S3"], "S4": DEFAULT_HANDLERS["S4"],
            S5: run_s5_baseline, "S6": DEFAULT_HANDLERS["S6"], ASSEMBLE: run_assemble_baseline}


# 결과.md ----------------------------------------------------------------------------
def baseline_markdown(result: dict, card: dict, run_id: str, outcome: dict | None = None) -> str:
    ev = result.get("evidence") or {}
    lines = [f"# 결과 ({run_id}, 갈래 없는 판)", ""]
    if outcome is not None and not outcome.get("valid", True):
        lines += [f"> 무효 실행: 프로세스가 {outcome.get('suspended_sec')}초 멈춰 있었다(잠자기 등).", ""]
    lines += ["## 입력 카드", ""]
    for k, label in (("target", "대상"), ("data_and_representation", "자료와 표현"), ("question", "물음"),
                     ("target_field", "대상 분야"), ("conditions", "조건"), ("intended_method", "염두에 둔 방법")):
        if card.get(k):
            lines.append(f"- {label}: {card[k]}")
    for part, title in result["parts"].items():
        lines += ["", f"## {part}. {title}", ""]
        sents = result["items"].get(part) or []
        if not sents:
            lines.append("(없음)")
            continue
        for s in sents:
            tag = (["규칙 문장"] if s.get("rule") else []) + ([s["flag"]] if s.get("flag") else []) + \
                ([f"S6: {s['check']['verdict']}"] if s.get("check") else [])
            lines.append(f"- **{s.get('no', '')}** {s.get('text', '')}" + (f" _({'; '.join(tag)})_" if tag else ""))
            for c in s.get("cites") or []:
                if c in ev:
                    lines.append(f"  - `{c}`: {_bib(ev[c])}")
                elif part != "3":
                    lines.append(f"  - `{c}`")
    lines += ["", "## 인용된 근거", ""]
    for eid in sorted(ev):
        e = ev[eid]
        lines.append(f"- **{eid}** {_bib(e)}")
        for q in e.get("quotes") or []:
            lines.append(f"  - 근거 문장: “{q}”")
        lines.append(f"  - 뜻풀이: {e.get('paraphrase', '')}")
        c = e.get("check") or {}
        if c:
            lines.append(f"  - 확인: 뜻풀이 {c.get('paraphrase_supported')}, 질문 {c.get('answers_question')}"
                         f" — {c.get('reasons', '')}")
    unused = result.get("unused_passed") or {}
    n = sum(len(v) for v in unused.values())
    if n:
        lines += ["", f"## 통과했지만 답에 인용하지 않은 근거 {n}건", ""]
        for by in unused.values():
            for eid in sorted(by):
                lines.append(f"- **{eid}** {_bib(by[eid])}")
                lines.append(f"  - 뜻풀이: {by[eid].get('paraphrase', '')}")
    if result.get("attribution"):
        lines += ["", result["attribution"]]
    return "\n".join(lines) + "\n"


def write_baseline_reports(run_dir: Path, card: dict, requests: list[dict], sources: dict, outcome: dict | None = None,
                           redact=lambda t: t) -> dict:
    """하네스와 같은 summary.json에 결과.md는 갈래 없는 답 구성으로."""
    from .report import summarize
    run_dir = Path(run_dir)
    docs = [json.loads(x) for x in (run_dir / "pool.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    usage_path = run_dir / "llm_usage_summary.json"
    usage = json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else {}
    summary = {**summarize(docs, requests, usage, sources, outcome), "variant": VARIANT}
    (run_dir / "summary.json").write_text(redact(json.dumps(summary, ensure_ascii=False, indent=1)), encoding="utf-8")
    res = next((d["content"] for d in docs if d["kind"] == RESULT), None)
    if res is not None:
        (run_dir / "결과.md").write_text(redact(baseline_markdown(res, card, run_dir.name, outcome)), encoding="utf-8")
    return summary


# LLM 자리 ---------------------------------------------------------------------------
class BaselineSlots(AnthropicSlots):
    """하네스 자리 구현과 같고, 답 쓰기 지시문만 갈래 없는 판의 것을 쓴다. 근거가 많아 한 번에 보낼 수 없으면
    근거를 나눠 답 2를 차례로 쓰고, 끝에 답 1과 답 3을 쓴다(하네스의 나누어 쓰기와 같은 방식)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prompts["s5_write"] = PROMPT_PATH.read_text(encoding="utf-8").strip()
        self.prompts[NAMES_SLOT] = NAMES_PROMPT_PATH.read_text(encoding="utf-8").strip()
        self.slot_config[NAMES_SLOT] = ("low", 2000, 90, 210)

    def baseline_names(self, card: dict) -> LLMReply:
        """대상 이름(한·영)과 씨앗 검색어. 입력은 입력 카드뿐."""
        effort, max_tokens, timeout, budget = self.slot_config[NAMES_SLOT]
        params = {"model": self.slot_model(NAMES_SLOT), "max_tokens": max_tokens, "system": self.prompts[NAMES_SLOT],
                  "messages": [{"role": "user", "content": json.dumps(
                      {"입력 카드": {k: v for k, v in card.items() if v not in (None, "", [])}},
                      ensure_ascii=False, indent=1)}],
                  "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": NAMES_SCHEMA}},
                  "timeout": timeout}
        text, usage = self._request(NAMES_SLOT, params, self.clock() + budget, {"branch": "", "ids": []})
        return LLMReply(text, usage)

    def _s5_split(self, req, deadline: float) -> LLMReply:
        items = {k: [] for k in LLM_ITEMS}
        usage = {"model": self.model, "input_tokens": 0, "output_tokens": 0, "requests": 0}

        def run(extra: dict, evidence: list[dict], tag: str) -> None:
            sub = replace(req, passed_evidence=evidence)
            body = json.loads(render("s5_write", sub))
            body.update(extra)
            params = self.build("s5_write", sub, text=json.dumps(body, ensure_ascii=False, indent=1))
            text, u = self._request("s5_write", params, deadline, self._info("s5_write", sub))
            for k in ("input_tokens", "output_tokens"):
                usage[k] += u[k]
            usage["requests"] += 1
            out = self._parse(text)
            got = out.get("items") if isinstance(out, dict) and isinstance(out.get("items"), dict) else {}
            for k, sents in got.items():
                for sent in sents if isinstance(sents, list) else []:
                    if isinstance(sent, dict) and sent.get("key"):
                        sent = {**sent, "key": f"{tag}{sent['key']}"}
                    items.setdefault(k, []).append(sent)

        def write_part(evidence: list[dict], tag: str) -> None:
            n, _ = self.input_tokens(self.build("s5_write", replace(req, passed_evidence=evidence)), deadline)
            if n > INPUT_TOKEN_GUARD and len(evidence) > 1:
                half = len(evidence) // 2
                write_part(evidence[:half], tag + "a")
                write_part(evidence[half:], tag + "b")
                return
            before = {kk: len(v) for kk, v in items.items()}
            run({"이번에 쓸 항": EVIDENCE_ITEM}, evidence, tag)
            for kk in items:
                if kk != EVIDENCE_ITEM:
                    items[kk] = items[kk][:before.get(kk, 0)]

        write_part(list(req.passed_evidence), "e")
        written = [{"key": s.get("key"), "item": EVIDENCE_ITEM, "text": s.get("text")}
                   for s in items[EVIDENCE_ITEM] if s.get("key")]
        before = {kk: len(v) for kk, v in items.items()}
        run({"이번에 쓸 항": [ANSWER_ITEM, DECIDE_ITEM], "이미 쓴 근거 항 문장": written}, [], "f")
        items[EVIDENCE_ITEM] = items[EVIDENCE_ITEM][:before.get(EVIDENCE_ITEM, 0)]
        return LLMReply({"items": items}, usage)
