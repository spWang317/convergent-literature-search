"""소스 응답의 디스크 보관과 호출 제한 처리. 소스 연결의 전송 자리(url → (상태, 본문))에 끼운다.

보관(개발 중 되풀이 실행 때 같은 요청을 다시 보내지 않으려고):
- 열쇠는 요청 주소에서 key·api_key 매개변수를 빼고 나머지 매개변수를 정렬한 것의 SHA-256이다. 키가 달라도,
  매개변수 순서가 달라도 같은 요청이면 같은 열쇠다. 저장하는 본문은 키 값과 <key> 요소를 가린 것이다
  (KCI 응답은 요청한 키를 되돌려 준다).
- HTTP 200이고 온전히 읽히는 본문(OpenAlex는 JSON 객체, KCI는 XML)만 보관하고 다시 쓴다. 보관본이 읽히지
  않으면(잘린 응답) 지우고 다시 부른다. 실패·429는 보관하지 않는다.

호출 제한:
- 하루 예산이 다 됐다는 429(본문 reason "daily_budget" 또는 "Insufficient budget")는 다시 부르지 않는다.
  그 실행에서 그 소스는 닫고, 뒤 요청은 보내지 않고 같은 응답을 돌려준다(소스 연결이 "예산 소진" 조회 실패로 적음).
- 그 밖의 429(초당 제한)는 Retry-After 머리글이 있으면 그만큼, 없으면 1·2·4·8초 기다렸다 다시 부른다.
- 실제로 보낸 요청 수를 실행마다 소스별로 세고(CallLedger), 상한에 닿으면 보내지 않고 HTTP 599로 돌려준다.
  보관본을 다시 쓴 것은 세지 않는다.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable

from .openalex import is_daily_budget
from .redact import redact_bytes
from .transport import USER_AGENT

LIMIT_STATUS = 599
RATE_LIMIT_WAITS = (1.0, 2.0, 4.0, 8.0)
MAX_RETRY_AFTER_SEC = 60.0
KEY_PARAMS = ("key", "api_key", "apikey")


def http_get(url: str, timeout: float = 60.0) -> tuple[int, bytes, dict]:
    """(상태, 본문, 머리글). 오류 응답의 머리글(Retry-After)도 돌려준다."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, (e.read() if e.fp else b""), dict(e.headers or {})


def cache_key(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    q = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
         if k.lower() not in KEY_PARAMS]
    canon = f"{parts.netloc}{parts.path}?{urllib.parse.urlencode(sorted(q))}"
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def readable(source: str, body: bytes) -> bool:
    """보관하고 다시 써도 되는 본문인가: OpenAlex는 JSON 객체, 그 밖(KCI)은 XML."""
    try:
        if source == "OpenAlex":
            return isinstance(json.loads(body), dict)
        ET.fromstring(body)
        return True
    except (ValueError, ET.ParseError):
        return False


def _retry_after(headers: dict) -> float | None:
    v = {str(k).lower(): x for k, x in (headers or {}).items()}.get("retry-after")
    if v is None:
        return None
    try:
        return min(max(float(v), 0.5), MAX_RETRY_AFTER_SEC)
    except ValueError:
        return None


class CallLedger:
    """소스별 실제 호출 수. 상한(limits)은 이 실행에서 보낸 수에 건다. 실행을 넘은 누적 수는 파일(path)에 적어
    기록으로만 둔다."""

    def __init__(self, path: Path | None, limits: dict[str, int]):
        self.path = Path(path) if path else None
        self.limits = dict(limits)
        self._lock = threading.Lock()
        self.total: dict[str, int] = (json.loads(self.path.read_text(encoding="utf-8"))
                                      if self.path and self.path.exists() else {})
        self.this_run: dict[str, int] = {}

    def take(self, source: str) -> bool:
        with self._lock:
            if source in self.limits and self.this_run.get(source, 0) >= self.limits[source]:
                return False
            self.this_run[source] = self.this_run.get(source, 0) + 1
            self.total[source] = self.total.get(source, 0) + 1
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.total, ensure_ascii=False, indent=1), encoding="utf-8")
            return True


class CachingTransport:
    """inner는 url → (상태, 본문) 또는 (상태, 본문, 머리글)."""

    def __init__(self, source: str, cache_dir: Path, ledger: CallLedger, secrets: list[str],
                 inner: Callable[[str], tuple] = http_get, sleep: Callable[[float], None] = time.sleep):
        self.source = source
        self.dir = Path(cache_dir) / source
        self.ledger = ledger
        self.secrets = [s for s in secrets if s]
        self.inner = inner
        self.sleep = sleep
        self._lock = threading.Lock()
        self.hits = 0
        self.network_calls = 0
        self.refused = 0
        self.rate_limited_retries = 0
        self.dropped_unreadable = 0
        self.exhausted: tuple[int, bytes] | None = None     # 하루 예산이 다 됐다는 응답
        self.skipped_exhausted = 0

    def _fetch(self, url: str) -> tuple[int, bytes, dict]:
        got = self.inner(url)
        status, body = got[0], got[1]
        headers = got[2] if len(got) > 2 else {}
        return status, redact_bytes(body or b"", self.secrets), headers

    def __call__(self, url: str) -> tuple[int, bytes]:
        path = self.dir / f"{cache_key(url)}.bin"
        if path.exists():
            body = path.read_bytes()
            if readable(self.source, body):
                with self._lock:
                    self.hits += 1
                return 200, body
            path.unlink(missing_ok=True)                 # 잘린 보관본은 다시 쓰지 않는다
            with self._lock:
                self.dropped_unreadable += 1
        waits = list(RATE_LIMIT_WAITS)
        while True:
            with self._lock:
                if self.exhausted is not None:
                    self.skipped_exhausted += 1
                    return self.exhausted
            if not self.ledger.take(self.source):
                with self._lock:
                    self.refused += 1
                return LIMIT_STATUS, b""
            with self._lock:
                self.network_calls += 1
            status, body, headers = self._fetch(url)
            if is_daily_budget(status, body):
                with self._lock:
                    self.exhausted = (status, body)
                return status, body
            if status == 429 and waits:
                wait = _retry_after(headers)
                default = waits.pop(0)
                with self._lock:
                    self.rate_limited_retries += 1
                self.sleep(default if wait is None else wait)
                continue
            break
        if status == 200 and readable(self.source, body):
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_bytes(body)
            tmp.replace(path)
        return status, body

    def summary(self) -> dict:
        return {"hits": self.hits, "network_calls": self.network_calls, "refused_by_limit": self.refused,
                "skipped_budget_exhausted": self.skipped_exhausted, "budget_exhausted": self.exhausted is not None,
                "rate_limited_retries": self.rate_limited_retries, "dropped_unreadable_cache": self.dropped_unreadable}


def openalex_remaining_usd(api_key: str, inner: Callable[[str], tuple] = http_get) -> float | None:
    """키의 남은 하루 예산(달러). 무료 조회. 읽을 수 없으면 None. 키와 응답 본문은 돌려주지 않는다."""
    url = "https://api.openalex.org/rate-limit?" + urllib.parse.urlencode({"api_key": api_key})
    try:
        got = inner(url)
        if got[0] != 200:
            return None
        v = (json.loads(got[1]).get("rate_limit") or {}).get("daily_remaining_usd")
        return float(v) if v is not None else None
    except Exception:  # noqa: BLE001 네트워크 오류 문구에 주소(키)가 들 수 있어 버린다
        return None
