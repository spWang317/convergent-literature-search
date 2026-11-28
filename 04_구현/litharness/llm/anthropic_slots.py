"""Anthropic SDK로 LLM 자리를 채운다(litharness.slots.LLMSlots).

- 자리마다 지시문(prompts/<자리>.md)을 system으로, 입력 자료형을 JSON 글로 바꾼 것(render)을 user로 보낸다.
- 출력은 구조화 출력(output_config.format, json_schema)으로 받고, 모델의 글을 그대로 돌려준다. 글을 dict로 읽고
  값을 검사하는 일은 litharness(call_slot의 parse_json_text와 자리의 검사 함수)가 한 곳에서 한다. 그래서
  형식 오류 때도 원 출력이 호출 기록에 남는다. 묶음을 나눠 부른 자리만 여기서 읽어 합친다.
- 출력이 max_tokens에서 잘리면 상한을 두 배로 해 한 번 더 부른다. 두 번째도 잘리면 "잘림(두 번)" 실패다.
  거절(refusal) 등 그 밖의 끝남은 다시 부르지 않는다. 두 요청 모두 비용 장부에 적는다.
- 요청 입력이 100,000 토큰을 넘지 않게 막는다(넘으면 단가가 다섯 배). 글 길이로 어림하고, 어림이 문턱을
  넘으면 count_tokens로 센다. 관련도·용어표는 어림이 크면 논문 묶음을 나눠 부르고 결과를 합친다. 답 작성(S5)은
  항마다 나누어 쓴다. 그래도 상한을 넘는 요청은 보내지 않고 실패로 돌려준다.
- 비용 장부(CostMeter)에 요청마다 한 줄(토큰, 비용, 끝난 까닭, 요청에 든 ID 등)을 적고, 이 실행의 비용이
  상한에 닿으면 더 부르지 않는다.
- 시간: SDK 요청마다 자리별 시간 상한을 주고, SDK의 자동 다시 부르기는 쓰지 않는다(클라이언트를
  max_retries=0으로 만든다. 호출 제한·일시 오류의 다시 부르기는 LLMGate 한 곳에서). 호출 하나(나눠 부르기와
  잘림 다시 부르기 포함)에는 자리별 시간 예산이 있고, 남은 시간이 모자라면 새 요청을 보내지 않는다.
  LLMGate는 이 예산보다 조금 길게 기다린다(gate_timeout).
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from ..items import ANSWER_ITEM, BRANCH_OF_ITEM, DECIDE_ITEM, EVIDENCE_ITEMS, LLM_ITEMS
from ..llm_gate import LLMReply, parse_json_text
from ..sources.redact import redact_message
from ..slots import SLOTS
from .render import render, request_branch, request_ids
from .schemas import schema_for

MODEL = "claude-haiku-5-5"
# 자리마다 모델. 적지 않은 자리는 MODEL
SLOT_MODEL = {"s6_check": "claude-sonnet-5-5"}
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
INPUT_TOKEN_LIMIT = 100_000           # 이 값을 넘는 요청은 단가가 다섯 배
INPUT_TOKEN_GUARD = 95_000            # 실제로 막는 선(여유)
SPLIT_ABOVE = 80_000                  # 관련도·용어표: 어림이 이 값을 넘으면 논문 묶음을 나눈다
COUNT_TOKENS_ABOVE = 60_000           # 어림이 이 값을 넘으면 count_tokens로 센다
SCHEMA_TOKENS = 2_500                 # 구조화 출력 스키마가 입력에 더하는 토큰
SPLIT_ABSTRACT_CHARS = 6_000          # 논문 한 편만으로 나눔 상한을 넘으면 초록을 이 글자 수로 줄인다
# 모델별 단가(100만 토큰당 달러): (입력, 출력, 입력이 100,000 토큰을 넘는 요청의 입력, 그때의 출력).
# 공식 가격표로 확인한 값만 적는다. 확인하지 못한 모델은 None으로 두고, 그 요청의 비용은 장부에 None(단가 미확인)으로 남는다.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.50, 2.50),
    "claude-sonnet-5-5": (2.00, 10.00, 2.00, 10.00),  # 긴 입력도 표준 단가
}
COUNT_TIMEOUT = 30.0                  # count_tokens 요청 시간 상한(초)
MIN_SEND_SEC = 10.0                   # 시간 예산이 이만큼도 남지 않으면 새 요청을 보내지 않는다
GATE_MARGIN = 30.0                    # LLMGate는 호출 하나의 시간 예산보다 이만큼 더 기다린다

# 자리마다 effort, max_tokens, SDK 요청 시간 상한(초), 호출 하나의 시간 예산(초)
SLOT_CONFIG = {
    "s1_split": ("medium", 8000, 120, 300),
    "s1_sources": ("low", 600, 60, 150),
    "s2_queries": ("low", 3000, 90, 210),
    "s2_relevance": ("low", 12000, 120, 300),
    "s2_extract": ("low", 3000, 90, 210),
    "s2_terms": ("low", 12000, 120, 420),
    "s3_judge": ("low", 2000, 90, 210),
    "s5_write": ("medium", 32000, 240, 540),
    "s5_revise": ("medium", 8000, 120, 270),
    "s6_check": ("low", 1500, 90, 210),
}

# S5를 나누어 쓸 때 항마다 넣는 근거의 갈래(항 구성 표를 따름)
S5_ITEM_BRANCHES = {k: (BRANCH_OF_ITEM[k],) for k in EVIDENCE_ITEMS}


class BudgetExceeded(RuntimeError):
    pass


class InputTooLarge(RuntimeError):
    pass


class OutOfTime(RuntimeError):
    """호출 하나의 시간 예산이 모자라 새 요청을 보내지 않음."""


class BadStop(RuntimeError):
    """잘림(두 번)·거절 등으로 출력이 온전하지 않음. raw_output에 받은 글을 싣는다."""

    def __init__(self, msg: str, raw_output: str | None = None):
        super().__init__(msg)
        self.raw_output = raw_output


def cost_of(input_tokens: int, output_tokens: int, model: str = MODEL) -> float | None:
    """요청 하나의 비용(달러). 단가를 확인하지 못한 모델이면 None."""
    p = PRICES.get(model)
    if p is None:
        return None
    pin, pout = (p[2], p[3]) if input_tokens > INPUT_TOKEN_LIMIT else (p[0], p[1])
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


def estimate_tokens(text: str) -> int:
    """보수적인 어림: ASCII 밖 글자(한글 등)는 글자당 1.5, ASCII는 3글자당 1."""
    non_ascii = sum(1 for c in text if ord(c) > 127)
    return int(non_ascii * 1.5 + (len(text) - non_ascii) / 3) + 50


def load_prompts(prompt_dir: Path = PROMPT_DIR) -> dict[str, str]:
    prompts = {p.stem: p.read_text(encoding="utf-8").strip() for p in sorted(Path(prompt_dir).glob("*.md"))}
    missing = set(SLOTS) - set(prompts)
    if missing:
        raise FileNotFoundError(f"지시문 없음: {sorted(missing)}")
    return prompts


@dataclass
class CostMeter:
    """요청마다 한 줄. 상한(cap_usd)은 이 실행의 비용에 건다. ledger(jsonl)가 있으면 실행을 넘어 줄을 쌓는다."""

    cap_usd: float
    ledger: Path | None = None
    on_entry: Callable[[dict], None] | None = None
    entries: list[dict] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    prior_usd: float = 0.0

    def __post_init__(self):
        if self.ledger and Path(self.ledger).exists():
            for line in Path(self.ledger).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.prior_usd += json.loads(line).get("cost_usd") or 0.0

    @property
    def spent(self) -> float:
        with self._lock:
            return sum(e.get("cost_usd") or 0.0 for e in self.entries)   # 단가 미확인 요청은 0으로 셈

    def check(self) -> None:
        if self.spent >= self.cap_usd:
            raise BudgetExceeded(f"LLM 비용 상한 {self.cap_usd}달러에 닿음")

    def add(self, entry: dict) -> None:
        with self._lock:
            self.entries.append(entry)
            entry["run_cost_usd"] = round(sum(e.get("cost_usd") or 0.0 for e in self.entries), 6)
            if self.ledger:
                Path(self.ledger).parent.mkdir(parents=True, exist_ok=True)
                with Path(self.ledger).open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if self.on_entry:
            self.on_entry(entry)

    def summary(self) -> dict:
        by: dict[str, dict] = {}
        with self._lock:
            entries = list(self.entries)
        for e in entries:
            a = by.setdefault(e["slot"], {"requests": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0,
                                          "cost_usd": 0.0, "over_100k": 0, "truncated": 0, "retry_of_truncated": 0,
                                          "max_input_tokens": 0, "unpriced": 0, "models": []})
            a["requests"] += 1
            a["unpriced"] += 1 if e.get("ok") is not None and e.get("input_tokens") and e.get("cost_usd") is None else 0
            if e.get("model") and e["model"] not in a["models"]:
                a["models"].append(e["model"])
            a["failed"] += 0 if e.get("ok") else 1
            a["input_tokens"] += e.get("input_tokens") or 0
            a["output_tokens"] += e.get("output_tokens") or 0
            a["cost_usd"] += e.get("cost_usd") or 0.0
            a["over_100k"] += 1 if (e.get("input_tokens") or 0) > INPUT_TOKEN_LIMIT else 0
            a["truncated"] += 1 if e.get("stop_reason") == "max_tokens" else 0
            a["retry_of_truncated"] += 1 if e.get("retry_of_truncated") else 0
            a["max_input_tokens"] = max(a["max_input_tokens"], e.get("input_tokens") or 0)
        for a in by.values():
            a["cost_usd"] = round(a["cost_usd"], 6)
        total = {k: sum(a[k] for a in by.values()) for k in ("requests", "failed", "input_tokens", "output_tokens",
                                                             "over_100k", "truncated", "retry_of_truncated", "unpriced")}
        total["cost_usd"] = round(sum(a["cost_usd"] for a in by.values()), 6)
        return {"by_slot": by, "total": total, "ledger_before_this_run_usd": round(self.prior_usd, 6)}


class AnthropicSlots:
    """litharness의 LLM 자리 구현. client는 anthropic.Anthropic(max_retries=0)이나 같은 꼴의 가짜."""

    def __init__(self, client: Any, meter: CostMeter, model: str = MODEL, prompt_dir: Path = PROMPT_DIR,
                 slot_config: dict | None = None, secrets: list[str] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.client = client
        self.meter = meter
        self.model = model
        self.slot_models = dict(SLOT_MODEL)
        self.prompts = load_prompts(prompt_dir)
        self.slot_config = dict(SLOT_CONFIG, **(slot_config or {}))
        self._secrets = [s for s in (secrets or []) if s]
        self.clock = clock

    def slot_model(self, slot: str) -> str:
        return self.slot_models.get(slot, self.model)

    def gate_timeout(self, slot: str) -> float:
        """LLMGate가 이 자리의 호출 하나를 기다릴 시간: 자리의 시간 예산 + 여유."""
        return self.slot_config[slot][3] + GATE_MARGIN

    # 자리 메서드 -------------------------------------------------------------
    def s1_split(self, req):
        return self._call("s1_split", req)

    def s1_sources(self, req):
        return self._call("s1_sources", req)

    def s2_queries(self, req):
        return self._call("s2_queries", req)

    def s2_relevance(self, req):
        return self._call_papers("s2_relevance", req, _merge_scores)

    def s2_extract(self, req):
        return self._call("s2_extract", req)

    def s2_terms(self, req):
        return self._call_papers("s2_terms", req, _merge_terms)

    def s3_judge(self, req):
        return self._call("s3_judge", req)

    def s5_write(self, req):
        deadline = self.clock() + self.slot_config["s5_write"][3]
        params = self.build("s5_write", req)
        n, counted = self.input_tokens(params, deadline)
        if n <= INPUT_TOKEN_GUARD:
            text, usage = self._request("s5_write", params, deadline, self._info("s5_write", req, (n, counted)))
            return LLMReply(text, usage)
        return self._s5_split(req, deadline)

    def s5_revise(self, req):
        return self._call("s5_revise", req)

    def s6_check(self, req):
        return self._call("s6_check", req)

    # 요청 ------------------------------------------------------------------
    def build(self, slot: str, req: Any, text: str | None = None) -> dict:
        effort, max_tokens, timeout, _ = self.slot_config[slot]
        return {"model": self.slot_model(slot), "max_tokens": max_tokens, "system": self.prompts[slot],
                "messages": [{"role": "user", "content": text if text is not None else render(slot, req)}],
                "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema_for(slot, req)}},
                "timeout": timeout}

    def estimate(self, params: dict) -> int:
        return estimate_tokens(params["system"] + params["messages"][0]["content"]) + SCHEMA_TOKENS

    def input_tokens(self, params: dict, deadline: float | None = None) -> tuple[int, bool]:
        """(입력 토큰 수, 실제로 셌는지)."""
        est = self.estimate(params)
        if est <= COUNT_TOKENS_ABOVE:
            return est, False
        timeout = COUNT_TIMEOUT if deadline is None else max(1.0, min(COUNT_TIMEOUT, deadline - self.clock()))
        res = self.client.messages.count_tokens(model=params["model"], system=params["system"],
                                                messages=params["messages"], output_config=params["output_config"],
                                                timeout=timeout)
        return int(res.input_tokens), True

    def _info(self, slot: str, req: Any, tokens: tuple[int, bool] | None = None) -> dict:
        return {"branch": request_branch(slot, req), "ids": request_ids(slot, req), "tokens": tokens}

    def _call(self, slot: str, req: Any) -> LLMReply:
        deadline = self.clock() + self.slot_config[slot][3]
        text, usage = self._request(slot, self.build(slot, req), deadline, self._info(slot, req))
        return LLMReply(text, usage)

    def _request(self, slot: str, params: dict, deadline: float, info: dict) -> tuple[str, dict]:
        """한 번 부르고, 출력이 max_tokens에서 잘렸으면 상한을 두 배로 해 한 번 더 부른다."""
        text, usage, stop = self._send(slot, params, deadline, info)
        if stop == "max_tokens":
            again = {**params, "max_tokens": params["max_tokens"] * 2}
            text, u2, stop = self._send(slot, again, deadline, {**info, "retry_of_truncated": True})
            usage = {"model": u2["model"], "input_tokens": usage["input_tokens"] + u2["input_tokens"],
                     "output_tokens": usage["output_tokens"] + u2["output_tokens"]}
            if stop == "max_tokens":
                raise BadStop(f"{slot} 출력이 max_tokens에서 잘림(두 번)", text)
        if stop != "end_turn":
            raise BadStop(f"stop_reason={stop}", text)
        if not text:
            raise BadStop("글 블록 없음", text)
        return text, usage

    def _send(self, slot: str, params: dict, deadline: float, info: dict) -> tuple[str, dict, str]:
        self.meter.check()
        remaining = deadline - self.clock()
        if remaining < MIN_SEND_SEC:
            raise OutOfTime(f"{slot} 호출 시간 예산이 모자라 보내지 않음(남은 {remaining:.0f}초)")
        n, counted = info.get("tokens") or self.input_tokens(params, deadline)
        if n > INPUT_TOKEN_GUARD:
            raise InputTooLarge(f"{slot} 입력 {n} 토큰({'센 값' if counted else '어림'}) > {INPUT_TOKEN_GUARD}")
        timeout = min(params["timeout"], deadline - self.clock())
        entry = {"slot": slot, "branch": info.get("branch", ""), "ids": info.get("ids", []),
                 "est_or_counted_tokens": n, "counted": counted, "max_tokens": params["max_tokens"],
                 "retry_of_truncated": bool(info.get("retry_of_truncated")), "sdk_timeout": round(timeout, 1),
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        t0 = time.monotonic()
        try:
            resp = self.client.messages.create(**{**params, "timeout": timeout})
        except Exception as e:  # noqa: BLE001 기록하고 다시 올린다(다시 부르기는 LLMGate가 정함)
            entry.update(ok=False, error=redact_message(f"{type(e).__name__}: {e}", self._secrets)[:400],
                         seconds=round(time.monotonic() - t0, 3), input_tokens=0, output_tokens=0, cost_usd=0.0,
                         stop_reason=None)
            self.meter.add(entry)
            raise
        u = resp.usage
        it, ot = int(u.input_tokens or 0), int(u.output_tokens or 0)
        blocks = [getattr(b, "type", "") for b in resp.content]
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        stop = getattr(resp, "stop_reason", "")
        model = getattr(resp, "model", None) or params["model"]
        cost = cost_of(it, ot, params["model"])
        entry.update(ok=stop == "end_turn", model=model, input_tokens=it, output_tokens=ot,
                     cost_usd=None if cost is None else round(cost, 8), stop_reason=stop, content_types=blocks,
                     text_chars=len(text), seconds=round(time.monotonic() - t0, 3),
                     over_100k=it > INPUT_TOKEN_LIMIT)
        self.meter.add(entry)
        return text, {"model": entry["model"], "input_tokens": it, "output_tokens": ot}, stop

    @staticmethod
    def _parse(text: str) -> Any:
        try:
            return parse_json_text(text)
        except ValueError as e:
            err = ValueError(f"나눠 부른 출력을 읽을 수 없음: {e}")
            err.raw_output = text
            raise err from None

    # 나눠 부르기 ---------------------------------------------------------------
    def _call_papers(self, slot: str, req: Any, merge: Callable[[list[Any]], dict]) -> LLMReply:
        """논문 묶음이 든 자리(관련도, 용어표). 어림이 SPLIT_ABOVE 이하면 한 번에, 넘으면 묶음을 나눠 부른다."""
        deadline = self.clock() + self.slot_config[slot][3]
        params = self.build(slot, req)
        if self.estimate(params) <= SPLIT_ABOVE:
            text, usage = self._request(slot, params, deadline, self._info(slot, req))
            return LLMReply(text, usage)
        outs, usage = [], {"model": self.model, "input_tokens": 0, "output_tokens": 0, "requests": 0}
        for part in self._split_papers(slot, req):
            text, u = self._request(slot, self.build(slot, part), deadline, self._info(slot, part))
            outs.append(self._parse(text))
            usage["model"] = u["model"]
            usage["input_tokens"] += u["input_tokens"]
            usage["output_tokens"] += u["output_tokens"]
            usage["requests"] += 1
        return LLMReply(merge(outs), usage)

    def _split_papers(self, slot: str, req: Any) -> list[Any]:
        def fits(ps):
            return self.estimate(self.build(slot, replace(req, papers=ps))) <= SPLIT_ABOVE
        chunks, cur = [], []
        for p in req.papers:
            if fits(cur + [p]):
                cur.append(p)
                continue
            if cur:
                chunks.append(cur)
            cur = [p] if fits([p]) else [{**p, "abstracts": {k: v[:SPLIT_ABSTRACT_CHARS]
                                                             for k, v in (p.get("abstracts") or {}).items()}}]
        if cur:
            chunks.append(cur)
        return [replace(req, papers=c) for c in chunks]

    def _s5_split(self, req, deadline: float) -> LLMReply:
        """근거가 많아 한 번에 보낼 수 없을 때: 근거 항을 항마다(근거가 넘치면 더 나누어) 쓰고, 끝에 1항과
        정할 것 항을 쓴다.
        key는 호출마다 접두어를 붙여 겹치지 않게 한다. 사용량은 모두 더한다."""
        items = {k: [] for k in LLM_ITEMS}
        usage = {"model": self.model, "input_tokens": 0, "output_tokens": 0, "requests": 0}

        def run(extra: dict, evidence: list[dict], tag: str) -> None:
            sub = replace(req, passed_evidence=evidence)
            body = json.loads(render("s5_write", sub))
            body.update(extra)
            params = self.build("s5_write", sub, text=json.dumps(body, ensure_ascii=False, indent=1))
            text, u = self._request("s5_write", params, deadline, self._info("s5_write", sub))
            usage["model"] = u["model"]
            usage["input_tokens"] += u["input_tokens"]
            usage["output_tokens"] += u["output_tokens"]
            usage["requests"] += 1
            out = self._parse(text)
            got = out.get("items") if isinstance(out, dict) and isinstance(out.get("items"), dict) else {}
            for k, sents in got.items():
                for sent in sents if isinstance(sents, list) else []:
                    if isinstance(sent, dict) and sent.get("key"):
                        sent = {**sent, "key": f"{tag}{sent['key']}"}
                    items.setdefault(k, []).append(sent)

        def write_item(k: str, evidence: list[dict], tag: str) -> None:
            n, _ = self.input_tokens(self.build("s5_write", replace(req, passed_evidence=evidence)), deadline)
            if n > INPUT_TOKEN_GUARD and len(evidence) > 1:
                half = len(evidence) // 2
                write_item(k, evidence[:half], tag + "a")
                write_item(k, evidence[half:], tag + "b")
                return
            before = {kk: len(v) for kk, v in items.items()}
            run({"이번에 쓸 항": k}, evidence, tag)
            for kk in items:                       # 이번 항이 아닌 출력은 버린다
                if kk != k:
                    items[kk] = items[kk][:before.get(kk, 0)]

        for k, branches in S5_ITEM_BRANCHES.items():
            ev = [e for e in req.passed_evidence if e.get("branch") in branches]
            if ev:
                write_item(k, ev, f"i{k}")
        written = [{"key": s.get("key"), "item": k, "text": s.get("text")}
                   for k in EVIDENCE_ITEMS for s in items[k] if s.get("key")]
        before = {kk: len(v) for kk, v in items.items()}
        run({"이번에 쓸 항": [ANSWER_ITEM, DECIDE_ITEM], "이미 쓴 근거 항 문장": written}, [], "f")
        for kk in EVIDENCE_ITEMS:
            items[kk] = items[kk][:before.get(kk, 0)]
        return LLMReply({"items": items}, usage)


def _merge_scores(outs: list[Any]) -> dict:
    return {"scores": [s for o in outs if isinstance(o, dict) for s in (o.get("scores") or [])]}


def _merge_terms(outs: list[Any]) -> dict:
    merged: dict[str, dict] = {}
    for o in outs:
        for e in (o.get("entries") or [] if isinstance(o, dict) else []):
            if not isinstance(e, dict) or not isinstance(e.get("term"), str):
                continue
            m = merged.setdefault(e["term"].strip().casefold(), {"term": e["term"].strip(), "aliases": [],
                                                                  "paper_ids": []})
            for k in ("aliases", "paper_ids"):
                for x in e.get(k) or []:
                    if isinstance(x, str) and x not in m[k]:
                        m[k].append(x)
    return {"entries": list(merged.values())}
