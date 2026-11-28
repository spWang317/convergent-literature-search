"""글자 일치 검사와 중복 제거에 쓰는 문자열 정리.

정리 순서(설계 S2 탭):
1. 문자 참조를 푼다(&#…;, &amp; 등). 두 번 감싼 참조도 풀리도록 바뀌지 않을 때까지 되풀이한다.
2. 굽은 따옴표와 가운뎃점의 변이를 한 글자로 맞춘다. 가운뎃점은 NFKC를 거치면 다른 글자로
   바뀌는 것이 있어서(ㆍ U+318D → U+119E, ･ U+FF65 → U+30FB) 정규화보다 먼저 맞춘다.
3. 유니코드 NFKC 정규화(전각 문자, 호환 한자).
4. 폭 없는 문자(무른 하이픈 포함)를 지운다.
5. 줄바꿈, 탭, 전각 공백을 포함한 모든 공백을 한 칸으로 줄이고 양끝을 자른다.
꺾쇠(< >)는 작품·자료 이름 표시라서 지우지 않는다. 목록 기호(•)는 가운뎃점으로 바꾸지 않는다.
대소문자는 바꾸지 않는다(그대로 옮겼는지 보는 검사).
"""
from __future__ import annotations

import html
import re
import unicodedata

SINGLE_QUOTES = "‘’‚‛′‵ʼ＇"
DOUBLE_QUOTES = "“”„‟″‶＂"
# 라틴 가운뎃점, 그리스 윗점, 하이픈 점, 불릿 연산자, 점 연산자, 가타카나 가운뎃점(전각·반각),
# 한글 ㆍ(U+318D)와 아래아 ᆞ(U+119E), 룬 문자 점, 단어 구분 가운뎃점
MIDDLE_DOTS = "··‧∙⋅・･ㆍᆞ᛫⸱"
ZERO_WIDTH = "​‌‍⁠﻿­"

_TRANSLATE = {ord(c): "'" for c in SINGLE_QUOTES}
_TRANSLATE.update({ord(c): '"' for c in DOUBLE_QUOTES})
_TRANSLATE.update({ord(c): "·" for c in MIDDLE_DOTS})
_ZW = {ord(c): None for c in ZERO_WIDTH}
_WS = re.compile(r"\s+")


def unescape_all(text: str, max_rounds: int = 5) -> str:
    for _ in range(max_rounds):
        new = html.unescape(text)
        if new == text:
            return new
        text = new
    return text


def normalize(text: str | None) -> str:
    """글자 일치 검사용 정리. 근거 문장과 초록에 같은 함수를 쓴다."""
    if not text:
        return ""
    t = unescape_all(text)
    t = t.translate(_TRANSLATE)
    t = unicodedata.normalize("NFKC", t)
    t = t.translate(_ZW)
    return _WS.sub(" ", t).strip()


def quote_in(quote: str, abstracts: list[str] | tuple[str, ...]) -> bool:
    """정리한 근거 문장이 정리한 초록 가운데 하나에 글자 그대로 들어 있는지."""
    q = normalize(quote)
    if not q:
        return False
    return any(q in normalize(a) for a in abstracts if a)


_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)


def title_key(title: str | None) -> str:
    """중복 제거용 제목 열쇠: 일치 정리 → 대소문자 접기 → 문장부호·공백 지우기."""
    return _NON_WORD.sub("", normalize(title).casefold())


_DOI_PREFIX = re.compile(r"^(https?://)?(dx\.)?doi\.org/|^doi:\s*", re.I)


def doi_key(doi: str | None) -> str:
    if not doi:
        return ""
    return _DOI_PREFIX.sub("", doi.strip()).strip().lower()


def term_key(term: str | None) -> str:
    """검색어끼리 같은지 볼 때 쓰는 열쇠: 일치 정리 뒤 대소문자 접기."""
    return normalize(term).casefold()


def word_count(term: str) -> int:
    return len(normalize(term).split())


_HANGUL = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")


def term_language(term: str) -> str:
    """한글이 하나라도 있으면 ko, 아니면 en."""
    return "ko" if _HANGUL.search(term or "") else "en"
