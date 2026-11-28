"""LLM 호출의 바깥 규칙: 글자 출력 → dict, 호출 하나의 시간 상한, 동시 호출 수 상한,
호출 제한에 걸렸을 때 기다렸다 다시 부르기, 사용량 기록.

LLM 구현(slots.LLMSlots)은 자리마다 다음 가운데 하나를 돌려준다.
- dict(또는 None): 이미 읽은 출력
- str: 모델의 글자 출력. parse_json_text가 dict로 바꾼다
- LLMReply(output, usage): 위 둘 가운데 하나와 사용량
사용량(usage)은 {"model", "input_tokens", "output_tokens"} 등이다. 걸린 시간과 다시 부른 횟수는 이 모듈이 잰다.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .sources.redact import safe_error


@dataclass
class LLMReply:
    output: Any
    usage: dict = field(default_factory=dict)


class LLMCallError(Exception):
    """호출 자체의 실패(시간 초과, 제한 초과 뒤 포기, 구현의 예외)."""


_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def parse_json_text(text: str) -> Any:
    """모델의 글자 출력을 JSON 값으로 바꾸는 한 곳. 코드 울타리를 벗기고, 앞뒤 설명이 붙으면
    첫 번째 JSON 객체·배열만 읽는다. 읽을 수 없으면 ValueError."""
    t = text.strip()
    m = _FENCE.match(t)
    if m:
        t = m.group(1)
    try:
        return json.loads(t)
    except ValueError:
        pass
    starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    if not starts:
        raise ValueError("JSON이 없음")
    try:
        value, _ = json.JSONDecoder().raw_decode(t[min(starts):])
    except ValueError as e:
        raise ValueError(f"JSON을 읽을 수 없음: {e}") from None
    return value


def default_is_retryable(e: BaseException) -> bool:
    """다시 부를 만한 일시 오류: 호출 제한·과부하(429·529), 요청 시간 초과(408), 잠금(409), 서버 오류(5xx),
    연결 오류·SDK 요청 시간 초과. SDK의 자동 다시 부르기는 끄고(max_retries=0) 이 한 곳에서만 다시 부른다."""
    status = getattr(e, "status_code", None) or getattr(e, "status", None)
    if isinstance(status, int) and (status in (408, 409, 429) or status >= 500):
        return True
    name = type(e).__name__.lower()
    return any(w in name for w in ("ratelimit", "overloaded", "apiconnection", "apitimeout", "internalserver"))


class LLMGate:
    """LLM 구현 바깥에서 호출 하나를 감싼다. 가짜 LLM으로 시험할 수 있다."""

    def __init__(self, timeout_sec: float | None = None, max_concurrent: int = 4, rate_limit_retries: int = 3,
                 backoff_sec: float = 2.0, is_retryable: Callable[[BaseException], bool] = default_is_retryable,
                 sleep: Callable[[float], None] = time.sleep, secrets: list[str] | None = None):
        self.timeout_sec = timeout_sec
        self.secrets = [s for s in (secrets or []) if s]   # 예외 메시지에서 가릴 키 값
        self._sem = threading.BoundedSemaphore(max_concurrent)
        self.max_concurrent = max_concurrent
        self.rate_limit_retries = rate_limit_retries
        self.backoff_sec = backoff_sec
        self.is_retryable = is_retryable
        self.sleep = sleep
        self._active = 0
        self._lock = threading.Lock()
        self.peak_concurrent = 0

    def _run(self, fn: Callable[[], Any], timeout: float | None) -> Any:
        if timeout is None:
            return fn()
        box: dict = {}

        def target():
            try:
                box["value"] = fn()
            except BaseException as e:  # noqa: BLE001 호출 스레드의 예외를 넘겨준다
                box["error"] = e

        t = threading.Thread(target=target, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            raise LLMCallError(f"호출 시간 상한 {timeout}초 초과")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def call(self, fn: Callable[[], Any], timeout: float | None = None) -> tuple[Any, dict]:
        """(출력, 사용량). 사용량에 seconds, retries를 더한다. 실패하면 LLMCallError(사용량은 e.usage,
        구현이 예외에 실어 보낸 원 출력은 e.raw_output). timeout은 시도 하나의 상한이고, 없으면 timeout_sec."""
        limit = self.timeout_sec if timeout is None else timeout
        retries = 0
        t0 = time.monotonic()
        with self._sem:
            with self._lock:
                self._active += 1
                self.peak_concurrent = max(self.peak_concurrent, self._active)
            try:
                while True:
                    try:
                        raw = self._run(fn, limit)
                        break
                    except LLMCallError as e:
                        e.usage = {"seconds": round(time.monotonic() - t0, 3), "retries": retries}
                        raise
                    except Exception as e:  # noqa: BLE001
                        if self.is_retryable(e) and retries < self.rate_limit_retries:
                            self.sleep(self.backoff_sec * (2 ** retries))
                            retries += 1
                            continue
                        err = LLMCallError(safe_error(e, self.secrets))
                        err.usage = {"seconds": round(time.monotonic() - t0, 3), "retries": retries}
                        err.raw_output = getattr(e, "raw_output", None)
                        raise err from None
            finally:
                with self._lock:
                    self._active -= 1
        usage = {}
        if isinstance(raw, LLMReply):
            usage, raw = dict(raw.usage or {}), raw.output
        usage.update(seconds=round(time.monotonic() - t0, 3), retries=retries)
        return raw, usage


class UsageLog:
    """LLM 호출 기록. 호출마다 ID를 주고, 기록 함수(실행 폴더의 llm_calls.jsonl)에 넘긴다."""

    def __init__(self):
        self._lock = threading.Lock()
        self.entries: list[dict] = []
        self._listeners: list[Callable[[dict], None]] = []

    def add_listener(self, fn: Callable[[dict], None]) -> None:
        self._listeners.append(fn)

    def record(self, stage: str, slot: str, usage: dict, ok: bool, error: str = "", raw_output: Any = None) -> str:
        with self._lock:
            call_id = f"llm-{len(self.entries) + 1:05d}"
            entry = {"call_id": call_id, "stage": stage, "slot": slot, "ok": ok, "error": error,
                     "model": usage.get("model", ""), "input_tokens": usage.get("input_tokens"),
                     "output_tokens": usage.get("output_tokens"), "seconds": usage.get("seconds"),
                     "retries": usage.get("retries", 0), "raw_output": raw_output,
                     "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
            self.entries.append(entry)
            listeners = list(self._listeners)
        for fn in listeners:
            fn(entry)
        return call_id

    def summary(self) -> dict:
        """단계별·실행 전체의 호출 수, 실패 수, 토큰, 시간, 다시 부른 횟수."""
        def empty():
            return {"calls": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0, "retries": 0}
        by_stage: dict[str, dict] = {}
        total = empty()
        with self._lock:
            entries = list(self.entries)
        for e in entries:
            for acc in (by_stage.setdefault(e["stage"], empty()), total):
                acc["calls"] += 1
                acc["failed"] += 0 if e["ok"] else 1
                acc["input_tokens"] += e["input_tokens"] or 0
                acc["output_tokens"] += e["output_tokens"] or 0
                acc["seconds"] = round(acc["seconds"] + (e["seconds"] or 0), 3)
                acc["retries"] += e["retries"] or 0
        models = sorted({e["model"] for e in entries if e["model"]})
        return {"by_stage": by_stage, "total": total, "models": models}
