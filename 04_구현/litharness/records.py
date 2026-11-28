"""두 소스의 레코드를 같은 형식으로 맞춘 자료 구조와 조회 결과 형식."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

KCI, OPENALEX = "KCI", "OpenAlex"

# 조회 결과 상태: 0건과 조회 실패를 섞지 않는다.
OK, EMPTY, FAILED = "ok", "empty", "failed"


@dataclass
class Journal:
    name: str = ""
    publisher: str = ""
    issns: list[str] = field(default_factory=list)
    source_journal_id: str = ""      # KCI journal-id, OpenAlex 소스 ID
    registration: str = ""           # KCI 등재 구분(상세 조회에만 있음)
    categories: list[str] = field(default_factory=list)  # KCI 연구분야, OpenAlex 주 주제의 분야


@dataclass
class Reference:
    """참고문헌 한 줄. KCI 상세 조회의 referenceInfo, KCI 참고문헌 조회, OpenAlex referenced_works에서 온다."""

    title: str = ""
    authors: str = ""
    journal: str = ""
    year: str = ""
    doi: str = ""
    kci_id: str = ""                 # 참고문헌이 KCI 논문이면 그 ID(arti-id)
    openalex_id: str = ""
    type_name: str = ""
    text: str = ""                   # KCI 참고문헌 조회는 한 줄 문자열만 준다


@dataclass
class Paper:
    """논문 하나. paper_id는 "kci:ART…" 또는 "openalex:W…"."""

    paper_id: str
    source: str                      # KCI | OpenAlex
    source_id: str
    title: str = ""
    titles: dict[str, str] = field(default_factory=dict)       # KCI: original/foreign/english
    authors: list[str] = field(default_factory=list)
    year: str = ""
    volume: str = ""
    issue: str = ""
    pages: str = ""
    doi: str = ""
    url: str = ""
    abstracts: dict[str, str] = field(default_factory=dict)    # 언어 표시 → 초록
    keywords: list[str] = field(default_factory=list)
    journal: Journal = field(default_factory=Journal)
    language: str = ""
    citation_count: int | None = None
    references: list[Reference] = field(default_factory=list)  # KCI 상세 조회의 참고문헌
    referenced_ids: list[str] = field(default_factory=list)    # OpenAlex referenced_works
    detail_loaded: bool = False      # 키워드·ISSN이 채워졌는지(KCI 검색 응답은 False)
    raw: Any = None                  # 소스가 돌려준 레코드 원본(KCI는 <record> XML 문자열, OpenAlex는 dict)

    def abstract_texts(self) -> list[str]:
        return [a for a in self.abstracts.values() if a and a.strip()]

    def match_abstracts(self) -> list[str]:
        """글자 일치에 쓰는 초록: KCI는 원어·영어 초록만(설계 S2 f), OpenAlex는 있는 초록."""
        if self.source == KCI:
            return [self.abstracts[k] for k in ("original", "english") if (self.abstracts.get(k) or "").strip()]
        return self.abstract_texts()

    def has_abstract(self) -> bool:
        return bool(self.match_abstracts())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Paper":
        d = dict(d)
        d["journal"] = Journal(**d.get("journal", {}))
        d["references"] = [Reference(**r) for r in d.get("references", [])]
        return cls(**d)

    def bibliography(self) -> dict:
        """화면과 근거 문서에 싣는 서지(원자료 제외)."""
        return {"paper_id": self.paper_id, "source": self.source, "title": self.title, "titles": dict(self.titles),
                "authors": list(self.authors), "year": self.year, "journal": self.journal.name,
                "publisher": self.journal.publisher, "issns": list(self.journal.issns),
                "journal_id": self.journal.source_journal_id, "registration": self.journal.registration,
                "categories": list(self.journal.categories), "volume": self.volume, "issue": self.issue,
                "pages": self.pages, "doi": self.doi, "url": self.url}


@dataclass
class SearchResult:
    """검색 한 번(검색어 하나, 필드 하나, 쪽 하나 이상)의 결과."""

    source: str
    term: str
    field: str
    status: str = OK                 # ok / empty / failed
    total: int = 0                   # 소스가 알려 준 전체 건수
    papers: list[Paper] = field(default_factory=list)
    calls: int = 0
    error: str = ""                  # 키를 가린 오류 설명
    broken_records: int = 0          # 읽을 수 없어 버린 레코드 수

    @property
    def failed(self) -> bool:
        return self.status == FAILED


@dataclass
class LookupResult:
    """상세·참고문헌·인용·학술지 조회의 결과."""

    source: str
    kind: str
    target: str
    status: str = OK
    items: list[Any] = field(default_factory=list)
    total: int = 0
    calls: int = 0
    error: str = ""

    @property
    def failed(self) -> bool:
        return self.status == FAILED
