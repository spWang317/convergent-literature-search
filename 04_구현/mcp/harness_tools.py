"""하네스 방식의 조사를 MCP 도구로 부를 수 있게 하는 부분.

prepare_survey: 입력 카드 칸을 검사하고, 빈 칸이 있으면 조사를 시작하지 않고 되물을 질문을 돌려준다.
               칸이 다 차면 S1(물음을 다섯 갈래로 쪼개기, KCI를 찾을지 판정)을 돌리고 갈래별 질문을 돌려준다.
find_evidence: 갈래 하나를 조사(S2)하고, 나온 근거마다 근거 확인(S3 판정)을 해서 통과한 근거만 돌려준다.
               다리·판정 갈래는 하네스와 같이 방법·대상 이론 갈래가 끝난 뒤에만 돈다(없으면 먼저 돌린다).

조사 하나의 상태(문서 풀)는 서버가 켜져 있는 동안 메모리에 둔다.
"""
from __future__ import annotations

import re
import secrets as _secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from litharness.config import Settings
from litharness.llm.anthropic_slots import AnthropicSlots, CostMeter
from litharness.llm_gate import LLMGate
from litharness.pool import (BRANCH_KO, BRANCHES, BRIDGE, CRITERIA, EVIDENCE, MEMO, METHOD, START, TARGET,
                             DocumentPool, default_time_limits)
from litharness.s1_rules import run_s1, seed_input_card
from litharness.s3_rules import is_passed
from litharness.sources import KciClient, OpenAlexClient
from litharness.stages import Context, _judge_one, run_branch

HERE = Path(__file__).resolve().parent.parent   # 04_구현(.env, ledger)
CAP_USD = 1.0            # 조사 하나의 LLM 비용 상한(달러)
REQUIRED = {
    "target": "무엇을 연구하나요? (대상, 예: 한국 대법원 판례)",
    "target_field": "그 대상은 원래 어느 분야에서 다뤄 왔나요? (대상 분야, 예: 법학)",
    "data_and_representation": "어떤 자료를 어떤 형태로 바꿔 볼 건가요? (자료와 표현, 예: 대법원 판결문, 판례)",
    "question": "무엇을 알고 싶나요? 한 문장 물음으로 적어 주세요. (물음, 예: 판례 인용 네트워크로 법리가 바뀌는 시점을 찾을 수 있는가)",
}
METHOD_Q = ("염두에 둔 방법이 있나요? (예: 네트워크 분석, 커뮤니티 탐지) 방법에 따라 찾는 선례가 크게 달라집니다. "
            "아직 정하지 않았다면 no_method_in_mind=true로 다시 부르면, 물음에 맞는 방법을 에이전트가 추정해 찾고 "
            "추정했다는 사실을 결과에 적습니다.")
BROAD = re.compile(r"모든|전부|다 찾아|관련된 것 전체")

_surveys: dict[str, dict] = {}
_lock = threading.Lock()


def _read_env() -> dict[str, str]:
    import os
    out = dict(os.environ)
    p = HERE / ".env"
    if p.exists():
        for m in re.finditer(r"^([A-Z_]+)=(.*)$", p.read_text(encoding="utf-8"), re.M):
            out[m.group(1)] = m.group(2).strip().strip("\"'")  # .env가 환경변수보다 앞선다
    return out


def _context() -> Context:
    env = _read_env()
    llm_key, kci_key, oa_key = env.get("ANTHROPIC_API_KEY", ""), env.get("KCI_API_KEY", ""), env.get("OPENALEX_API_KEY", "")
    if not llm_key or not kci_key:
        raise RuntimeError("ANTHROPIC_API_KEY와 KCI_API_KEY가 필요합니다(.env).")
    keys = [k for k in (llm_key, kci_key, oa_key) if k]
    import anthropic
    meter = CostMeter(CAP_USD, HERE / "ledger" / "mcp_llm_spend.jsonl")
    llm = AnthropicSlots(anthropic.Anthropic(api_key=llm_key, max_retries=0), meter, secrets=keys)
    settings = Settings()
    pool = DocumentPool(time_limits=default_time_limits(settings.branch_timeout_sec, settings.other_timeout_sec))
    clients = {"KCI": KciClient(kci_key), "OpenAlex": OpenAlexClient(api_key=oa_key)}
    ctx = Context(pool, llm, clients, settings=settings, gate=LLMGate(timeout_sec=600, max_concurrent=4, secrets=keys))
    ctx._meter = meter  # 비용 보고용
    return ctx


def _memo(pool: DocumentPool, branch: str) -> dict:
    docs = [d.content for d in pool.subscribed(branch) if d.kind == MEMO]
    return docs[-1] if docs else {}


def _cost(ctx: Context) -> float:
    return round(sum(e.get("cost_usd") or 0 for e in ctx._meter.entries), 4)


def prepare_survey(target: str = "", target_field: str = "", data_and_representation: str = "", question: str = "",
                   intended_method: str = "", conditions: str = "", no_method_in_mind: bool = False) -> dict:
    card = {"target": target.strip(), "target_field": target_field.strip(),
            "data_and_representation": data_and_representation.strip(), "question": question.strip(),
            "intended_method": intended_method.strip(), "conditions": conditions.strip()}
    ask = [q for k, q in REQUIRED.items() if not card[k]]
    if not card["intended_method"] and not no_method_in_mind:
        ask.append(METHOD_Q)
    if card["question"] and BROAD.search(card["question"]):
        ask.append("물음이 넓습니다. 이 연구에서 가장 먼저 알고 싶은 것 하나로 좁혀 주세요.")
    if ask:
        return {"status": "needs_input", "ask_user": ask,
                "note": "조사를 시작하지 않았습니다. 사용자에게 위 질문을 물어 칸을 채운 뒤 다시 부르세요."}
    if no_method_in_mind and not card["intended_method"]:
        card["conditions"] = (card["conditions"] + " " if card["conditions"] else "") + "(방법은 정하지 않음: 물음에 맞는 방법을 추정)"
    ctx = _context()
    seed_input_card(ctx.pool, card)
    run_s1(ctx)
    done = ctx.pool.done_of("S1")
    if done is None or done.content.get("status") != "정상":
        return {"status": "failed", "error": (done.content.get("error") if done else "S1이 끝나지 않음")}
    sid = _secrets.token_hex(4)
    with _lock:
        _surveys[sid] = {"ctx": ctx, "judged": {}}
    branches = []
    for b in BRANCHES:
        m = _memo(ctx.pool, b)
        branches.append({"branch": b, "name": BRANCH_KO[b], "not_applicable": bool(m.get("not_applicable")),
                         "question": m.get("question", ""),
                         "premises": [p["text"] for p in m.get("premises") or []],
                         "answers_if": m.get("answer_scope", "")})
    judge = (_memo(ctx.pool, METHOD).get("academy_judgment") or {}).get("KCI") or {}
    return {"status": "ok", "survey_id": sid, "input_card": card, "branches": branches,
            "korean_journals": {"search_kci": judge.get("related"), "by": judge.get("by"), "reason": judge.get("reason")},
            "llm_cost_usd": _cost(ctx),
            "next": "find_evidence(survey_id, branch)로 갈래를 하나씩 조사하세요. 다리·판정은 방법·대상 이론 뒤에 돕니다."}


def _run_branch(ctx: Context, branch: str) -> None:
    if not ctx.pool.is_closed(branch):
        run_branch(ctx, branch)


def find_evidence(survey_id: str, branch: str, max_items: int = 12) -> dict:
    s = _surveys.get(survey_id)
    if s is None:
        return {"status": "failed", "error": "survey_id를 찾지 못했습니다. prepare_survey부터 다시 부르세요."}
    if branch not in BRANCHES:
        return {"status": "failed", "error": f"branch는 {', '.join(BRANCHES)} 가운데 하나"}
    ctx: Context = s["ctx"]
    pool = ctx.pool
    if _memo(pool, branch).get("not_applicable"):
        return {"status": "not_applicable", "branch": branch, "note": "S1이 이 물음에는 해당 없는 갈래로 판정했습니다."}
    ran_first = []
    if branch in (BRIDGE, CRITERIA):
        for pre in (METHOD, TARGET):
            if not pool.is_closed(pre):
                _run_branch(ctx, pre)
                ran_first.append(BRANCH_KO[pre])
    if not START[branch](pool):
        return {"status": "failed", "error": "시작 조건이 맞지 않습니다."}
    _run_branch(ctx, branch)
    memos = {b: _memo(pool, b) for b in BRANCHES}
    evs = [d for d in pool.find(f"{EVIDENCE}·{branch}") if d.doc_id not in s["judged"]]
    with ThreadPoolExecutor(max_workers=3) as ex:
        for ev, content, _meta, _out in ex.map(lambda e: _judge_one(ctx, memos, e), evs):
            s["judged"][ev.doc_id] = content
    passed = []
    all_ev = pool.find(f"{EVIDENCE}·{branch}")
    for d in all_ev:
        c = s["judged"].get(d.doc_id) or {}
        if not is_passed(c.get("paraphrase_supported"), c.get("answers_question")):
            continue
        e = d.content
        passed.append({"evidence_id": d.doc_id, "paper_id": e.get("paper_id"), "source": e.get("source"),
                       "paper": {k: (e.get("bibliography") or {}).get(k) for k in ("title", "authors", "year", "journal", "doi")},
                       "quotes": e.get("quotes"),
                       "paraphrase": e.get("paraphrase"), "proximity": e.get("proximity")})
    done = pool.done_of(branch)
    return {"status": "ok", "branch": branch, "name": BRANCH_KO[branch], "question": memos[branch].get("question"),
            "ran_first": ran_first, "evidence_found": len(all_ev), "evidence_passed": len(passed),
            "passed": passed[:max_items], "branch_status": done.content.get("status") if done else None,
            "llm_cost_usd_so_far": _cost(ctx),
            "note": "근거(quotes)는 초록에서 글자 그대로 옮긴 문장이고, 근거 확인(S3)을 통과한 것만 돌려줍니다."}
