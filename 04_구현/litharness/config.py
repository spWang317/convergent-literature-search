"""설정값. 숫자 상한은 모두 근거 없는 초깃값이다(설계 공통 원칙 6)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Settings:
    branch_cap: int = 300                 # 갈래당 후보 상한(같은 논문을 합친 뒤의 수). 주 소스 200, 보조 100
    recheck_cap: int = 150                # 재검색 차례의 후보 상한(첫 차례와 따로)
    main_share: float = 2 / 3             # 주 소스 몫
    max_terms_per_lang: int = 5           # 검색어·재검색 새 용어의 언어별 상한(검색어 지시문에도 이 값이 들어감)
    max_term_words: int = 3               # 검색어 낱말 수 상한(넘으면 규칙이 뺌)
    query_retries: int = 1                # 검색어 만들기가 형식 실패면 같은 요청으로 더 부르는 횟수
    relevance_batch: int = 30
    relevance_keep: int = 2               # 관련도 2점 이상 남김
    recheck_min_papers: int = 3           # 근거가 붙은 논문이 이보다 적으면 재검색
    recheck_term_min_score: int = 2       # 새 용어는 관련도 2점 이상 후보의 키워드에서
    recheck_detail_max: int = 30          # KCI 키워드를 받는 상세 조회 상한(관련도 높은 순)
    # 답의 항별 문장 수 상한(지시문에 같은 값을 적는다). 규칙은 넘친 수를 세어 기록만 한다
    max_sentences_answer: int = 5         # 1항
    max_sentences_evidence: int = 6       # 근거 항마다(전제 항 제외)
    max_sentences_per_premise: int = 2    # 전제 항은 전제마다
    max_sentences_decide: int = 6         # 연구자가 정할 것
    branch_workers: int = 4               # 갈래 하나 안에서 관련도·근거 추출을 동시에 부르는 수(전체는 LLMGate가 막음)
    branch_timeout_sec: float = 600.0
    other_timeout_sec: float = 300.0
    # 답 쓰기는 출력이 길고, 규칙 검사에 걸리면 한 번 더 부른다.
    s5_timeout_sec: float = 600.0
    # 답 확인은 걸린 문장을 한 번 고쳐 쓰고 다시 판정한다.
    s6_timeout_sec: float = 600.0
    # 소스마다 그 학계를 가리키는 말. 입력 카드의 대상·대상 분야·자료와 표현 칸에 이 말이 낱말 첫머리로 있으면
    # 그 소스를 찾고, 대상 이론 갈래에서는 주 소스로 쓴다. 없으면 그 소스는 찾지 않는다.
    academy_markers: dict = field(default_factory=lambda: {"KCI": ["한국", "대한민국", "Korea", "국내", "국어", "국문"]})

    def as_dict(self) -> dict:
        return asdict(self)
