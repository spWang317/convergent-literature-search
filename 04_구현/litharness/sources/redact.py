"""API 키 가리기.

KCI 응답은 <inputData><key>에 요청한 키를 되돌려 준다.
- 응답 본문과 저장 파일: 알려진 키 값과 <key> 요소만 가린다. 본문 속 다른 사이트 주소의 key= 값은
  키가 아니고, 지우면 JSON이 깨질 수 있어 건드리지 않는다.
- 오류 문구와 요청 주소: 위에 더해 주소의 key·api_key 매개변수 값도 가린다.
"""
from __future__ import annotations

import re

MASK = "[KEY]"
_KEY_ELEM = re.compile(r"(<key>)(.*?)(</key>)", re.S | re.I)
_KEY_ELEM_B = re.compile(rb"(<key>)(.*?)(</key>)", re.S | re.I)
_KEY_PARAM = re.compile(r"((?:^|[?&])(?:key|api_key|apikey)=)[^&#\s\"'<>]*", re.I)


def redact(text: str, secrets=()) -> str:
    """본문용: 키 값과 <key> 요소."""
    if not text:
        return text
    for s in secrets:
        if s:
            text = text.replace(s, MASK)
    return _KEY_ELEM.sub(lambda m: m.group(1) + MASK + m.group(3), text)


def redact_bytes(body: bytes, secrets=()) -> bytes:
    for s in secrets:
        if s:
            body = body.replace(s.encode("utf-8"), MASK.encode())
    return _KEY_ELEM_B.sub(lambda m: m.group(1) + MASK.encode() + m.group(3), body)


def redact_message(text: str, secrets=()) -> str:
    """오류 문구·요청 주소용: 본문용에 더해 주소의 key 매개변수 값."""
    return _KEY_PARAM.sub(lambda m: m.group(1) + MASK, redact(text, secrets))


def safe_error(exc: BaseException, secrets=()) -> str:
    return redact_message(f"{type(exc).__name__}: {exc}", secrets)[:300]
