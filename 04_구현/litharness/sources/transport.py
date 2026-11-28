"""소스 호출의 공통 부분: 전송, 재시도, 호출 상한, 원 응답 저장, 호출 기록, 키 가리기.

재시도(설계 소스 규칙의 실패 처리): 네트워크 오류, HTTP 오류, 읽을 수 없는 응답은 두 번 다시 시도한다.
소스가 요청 자체의 오류를 알린 응답은 다시 보내도 같으므로 다시 시도하지 않는다.
"""
from __future__ import annotations

import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .redact import redact_bytes, redact_message

USER_AGENT = "lit-harness/0.2"
RETRIES = 2

# 전송 함수: url → (HTTP 상태, 본문 바이트). 시험에서는 가짜 전송을 넣는다.
Transport = Callable[[str], tuple[int, bytes]]


def urllib_transport(url: str, timeout: float = 60.0) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read() if e.fp else b""


@dataclass
class Verdict:
    """응답 판정. error가 비면 정상. retry가 False면 다시 보내도 같은 오류(소스가 알린 요청 오류)."""

    error: str = ""
    retry: bool = True


Check = Callable[[int, bytes], Verdict]


class Caller:
    def __init__(self, source: str, transport: Transport | None = None, secrets: list[str] | None = None,
                 raw_dir: Path | None = None, max_calls: int | None = None, pause: float = 0.0,
                 retry_wait: float = 1.0, sleep: Callable[[float], None] = time.sleep, ext: str = ".txt"):
        self.source = source
        self.transport = transport or urllib_transport
        self._secrets = [s for s in (secrets or []) if s]
        self.raw_dir = Path(raw_dir) if raw_dir else None
        self.max_calls = max_calls
        self.pause = pause
        self.retry_wait = retry_wait
        self.sleep = sleep
        self.ext = ext
        self.calls = 0
        self.log: list[dict] = []
        self._count_lock = threading.Lock()

    def __repr__(self) -> str:
        return f"Caller(source={self.source!r}, calls={self.calls})"

    @property
    def secrets(self) -> list[str]:
        return list(self._secrets)

    def message(self, text: str) -> str:
        return redact_message(text, self._secrets)

    def get(self, url: str, tag: str, check: Check) -> tuple[bytes | None, int, str]:
        """(정상 본문 또는 None, 호출 수, 마지막 오류). 본문은 키를 가린 뒤 돌려준다."""
        calls, err = 0, ""
        for i in range(RETRIES + 1):
            with self._count_lock:
                if self.max_calls is not None and self.calls >= self.max_calls:
                    return None, calls, err or f"{self.source} 호출 상한 {self.max_calls}번에 닿음"
                self.calls += 1
            calls += 1
            try:
                status, body = self.transport(url)
                body = redact_bytes(body, self._secrets)
                v = check(status, body)
            except Exception as e:  # 네트워크 오류. 문구에 주소(키 포함)가 섞일 수 있다
                status, body, v = -1, b"", Verdict(self.message(f"{type(e).__name__}: {e}"), True)
            v = Verdict(self.message(v.error), v.retry)
            self._save(tag, calls, status, body)
            self.log.append({"source": self.source, "tag": tag, "attempt": calls, "status": status,
                             "bytes": len(body), "error": v.error, "url": self.message(url)})
            if not v.error:
                if self.pause:
                    self.sleep(self.pause)
                return body, calls, ""
            err = v.error
            if not v.retry:
                break
            if i < RETRIES:
                self.sleep(self.retry_wait * (i + 1))
        return None, calls, err

    def _save(self, tag: str, attempt: int, status: int, body: bytes) -> None:
        if self.raw_dir is None:
            return
        safe = re.sub(r"[^\w.-]+", "_", tag)[:80]
        n = _next_number(self.raw_dir)
        (self.raw_dir / f"{n:05d}_{self.source}_{safe}_a{attempt}_{status}{self.ext}").write_bytes(body)


# 원 응답 폴더마다 하나의 번호표. 여러 갈래가 같은 폴더에 동시에 저장해도 번호가 겹치지 않는다.
_NUMBERS: dict[str, int] = {}
_NUMBERS_LOCK = threading.Lock()


def _next_number(folder: Path) -> int:
    key = str(folder.resolve())
    with _NUMBERS_LOCK:
        if key not in _NUMBERS:
            folder.mkdir(parents=True, exist_ok=True)
            _NUMBERS[key] = sum(1 for _ in folder.iterdir())
        _NUMBERS[key] += 1
        return _NUMBERS[key]
