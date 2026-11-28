"""시험용 가짜 소스 응답과 가짜 LLM 자리. 네트워크를 쓰지 않는다."""
from __future__ import annotations

import json
import re
import urllib.parse
import zlib
from pathlib import Path
from xml.sax.saxutils import escape

from litharness.items import ANSWER_ITEM, DECIDE_ITEM, EVIDENCE_ITEMS, ITEM_OF_BRANCH, LLM_ITEMS
from litharness.pool import BRANCHES, BRIDGE, CRITERIA, PREMISE
from litharness.llm_gate import LLMReply
from litharness.slots import YES

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FAKE_KEY = "FAKEKEY-0123456789abcdef"

CARD = {"target": "한국어 산문시", "data_and_representation": "5,133편, 문장 임베딩의 궤적",
        "question": "작품 내부 구조를 유형화할 수 있는가", "target_field": "한국 현대문학"}


def memos(na_criteria: bool = False) -> list[dict]:
    out = []
    for b in BRANCHES:
        m = {"branch": b, "question": f"{b} 질문", "seeds_ko": ["산문시"], "seeds_en": ["prose poetry"],
             "field_natures": ["인문"]}
        if b == PREMISE:
            m["question"] = ""
            m["premises"] = ["문장 임베딩이 뜻을 담는가", "문장 단위가 구조 단위와 맞는가"]
            m["seeds_ko"], m["seeds_en"] = ["임베딩", "문장 단위"], ["embedding", "sentence unit"]
        if b == CRITERIA and na_criteria:
            m["not_applicable"] = "탐색형 물음"
        out.append(m)
    return out


def fixture_bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def query_of(url: str) -> dict:
    return dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))


def h(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def nosleep(_):
    pass


def static(body: bytes, status: int = 200):
    urls = []

    def t(url):
        urls.append(url)
        return status, body
    t.urls = urls
    return t


def kci_record(art_id: str, title: str, abstract: str = "", year: str = "2020", doi: str = "",
               eng_title: str = "", eng_abstract: str = "", journal: str = "가상학회지", foreign_abstract: str = "") -> str:
    t = f'<article-title lang="original"><![CDATA[{title}]]></article-title>'
    if eng_title:
        t += f'<article-title lang="english"><![CDATA[{eng_title}]]></article-title>'
    a = f'<abstract lang="original"><![CDATA[{abstract}]]></abstract>' if abstract else ""
    if eng_abstract:
        a += f'<abstract lang="english"><![CDATA[{eng_abstract}]]></abstract>'
    if foreign_abstract:
        a += f'<abstract lang="foreign"><![CDATA[{foreign_abstract}]]></abstract>'
    return (f"<record><journalInfo><journal-name>{escape(journal)}</journal-name><publisher-name>가상학회</publisher-name>"
            f"<pub-year>{year}</pub-year><pub-mon>01</pub-mon><volume/><issue>1</issue></journalInfo>"
            f'<articleInfo article-id="{art_id}"><article-categories>기타인문학</article-categories>'
            f"<title-group>{t}</title-group><author-group><author>홍길동(가상대학교)</author></author-group>"
            f"<abstract-group>{a}</abstract-group><fpage>1</fpage><lpage>20</lpage>"
            f"<doi><![CDATA[{doi}]]></doi><citation-count>0</citation-count><url><![CDATA[https://example.org/{art_id}]]></url>"
            f"</articleInfo></record>")


def has_fixture(name: str) -> bool:
    """실제 KCI 응답 고정 자료(kci_real_*.xml)는 공개 저장소에 없을 수 있다."""
    return (FIXTURES / name).exists()


def kci_detail_record(art_id: str, title: str, abstract: str, keywords=(), issn: str = "1234-5678",
                      registration: str = "등재", category: str = "인문학 > 문학", journal_id: str = "000001",
                      refs=()) -> str:
    """상세 조회 꼴의 가짜 레코드. refs: [(제목, KCI ID 또는 "")]."""
    rec = kci_record(art_id, title, abstract)
    rec = rec.replace("<journalInfo>", f'<journalInfo journal-id="{journal_id}"><issn>{issn}</issn>'
                                      f"<kci-registration>{registration}</kci-registration>")
    rec = rec.replace("<article-categories>기타인문학</article-categories>",
                      f"<article-categories>{escape(category)}</article-categories>")
    kw = "".join(f"<keyword><![CDATA[{k}]]></keyword>" for k in keywords)
    rec = rec.replace("</abstract-group>", f"</abstract-group><keyword-group>{kw}</keyword-group>")
    ref_xml = "".join(
        f'<reference refebibl-id="REF{i}" type-code="01" type-name="학술지(정기간행물)"'
        + (f' arti-id="{kid}"' if kid else "")
        + f"><title>{escape(t)}</title><author>저자</author><journal-name>가상지</journal-name>"
          f"<pubi-year>2001</pubi-year><doi>10.0/ref{i}</doi></reference>" for i, (t, kid) in enumerate(refs))
    return rec.replace("</record>", f"<referenceInfo>{ref_xml}</referenceInfo></record>")


def kci_reference_response(article_id: str, lines: list[str], total: int, key: str = FAKE_KEY) -> bytes:
    recs = "".join(f'<record article-id="{article_id}">{escape(x)}</record>' for x in lines)
    return (f'<?xml version="1.0" encoding="UTF-8"?><MetaData><inputData><key>{key}</key></inputData>'
            f"<outputData><result><total>{total}</total></result>{recs}</outputData></MetaData>").encode()


def kci_response(records: list[str], total: int | None, key: str = FAKE_KEY, api: str = "articleSearch",
                 msg: str | None = None) -> bytes:
    """KCI처럼 inputData에 키를 되돌려 주는 응답."""
    head = f"<inputData><key>{key}</key><apiCode>{api}</apiCode></inputData>"
    if msg is not None:
        body = f"<result><resultMsg>{msg}</resultMsg></result>"
    elif not records:
        body = "<result><resultMsg>No Data</resultMsg></result>"
    else:
        body = f"<result><total>{total}</total></result>" + "".join(records)
    return f'<?xml version="1.0" encoding="UTF-8"?><MetaData>{head}<outputData>{body}</outputData></MetaData>'.encode()


class FakeKci:
    """검색어·필드별 레코드 목록을 쪽 단위로 돌려준다. 상세 조회는 details에서."""

    def __init__(self, hits=None, details=None, fail_terms=None, error_terms=None):
        self.hits = hits or {}
        self.details = details or {}
        self.fail_terms = fail_terms or set()
        self.error_terms = error_terms or set()
        self.urls: list[str] = []

    def __call__(self, url: str):
        self.urls.append(url)
        q = query_of(url)
        api = q["apiCode"]
        if api == "articleSearch":
            field = "title" if "title" in q else "keyword"
            term = q[field]
            if term in self.fail_terms:
                return 503, b"Service Unavailable"
            if term in self.error_terms:
                return 200, kci_response([], None, key=q["key"], msg="검색 조건이 없습니다.")
            recs = self.hits.get((field, term), [])
            size, page = int(q.get("displayCount", 10)), int(q.get("page", 1))
            return 200, kci_response(recs[(page - 1) * size: page * size], len(recs), key=q["key"])
        if api == "articleDetail":
            rec = self.details.get(q["id"])
            return 200, kci_response([rec] if rec else [], 1 if rec else 0, key=q["key"], api=api)
        return 200, kci_response([], 0, key=q["key"], api=api)


def oa_work(wid: str, title: str, abstract: str = "", year: int = 2020, doi: str | None = None,
            keywords: list[str] | None = None, journal: str = "Fake Journal", landing: str = "") -> dict:
    inv: dict[str, list[int]] = {}
    for i, w in enumerate(abstract.split()):
        inv.setdefault(w, []).append(i)
    return {"id": f"https://openalex.org/{wid}", "doi": doi, "title": title, "display_name": title,
            "publication_year": year, "language": "en", "type": "article", "authorships": [],
            "primary_location": {"landing_page_url": landing or None,
                                 "source": {"id": "https://openalex.org/S1", "display_name": journal,
                                            "issn_l": "1234-5678", "issn": ["1234-5678"],
                                            "host_organization_name": "Fake Pub"}},
            "biblio": {}, "abstract_inverted_index": inv or None,
            "keywords": [{"display_name": k} for k in (keywords or [])], "topics": [], "cited_by_count": 0,
            "referenced_works": []}


class FakeOpenAlex:
    def __init__(self, hits=None, fail_terms=None):
        self.hits = hits or {}
        self.fail_terms = fail_terms or set()
        self.urls: list[str] = []

    def __call__(self, url: str):
        self.urls.append(url)
        q = query_of(url)
        term = q.get("search")
        if term in self.fail_terms:
            return 500, b'{"error":"boom"}'
        recs = self.hits.get(term, [])
        size, page = int(q.get("per-page", 25)), int(q.get("page", 1))
        return 200, json.dumps({"meta": {"count": len(recs)}, "results": recs[(page - 1) * size: page * size]}).encode()


def first_sentence(text: str) -> str:
    parts = re.split(r"(?<=[.다])\s+", text.strip())
    return parts[0] if parts else text


class FakeLLM:
    """규칙 부분을 끝까지 돌리기 위한 가짜 LLM 자리. 메서드는 입력 자료형을 받아 dict를 돌려준다.

    - 검색어: 위임메모의 씨앗 그대로, 용어표가 있으면 첫 용어 하나
    - 관련도: 제목·초록에 relevant_words 가운데 하나가 있으면 3, 아니면 1(다리는 "같은 대상")
    - 근거: 첫 초록의 첫 문장을 그대로 옮김(tamper=True면 한 글자 바꿈)
    - S3: 모두 예/예, undecidable_ids는 "초록으로 판단 불가"
    - S5: 통과한 근거마다 해당 항에 key를 붙인 문장 하나, 1항은 그 key와 규칙 문장 번호를 인용
    """

    def __init__(self, relevant_words=("산문시", "prose", "embedding", "임베딩"), tamper=False, undecidable_ids=None,
                 bad_first=False, bad_always=False, s3_raises=False, s5_raises=False, s6_bad_nos=(),
                 relevance_bad_batches=0, extra_terms=(), s6_partial_nos=(), s6_partial_always=False,
                 revise_drop_nos=(), sources_related="아니오", sources_bad=0):
        self.relevant_words = relevant_words
        self.tamper = tamper
        self.undecidable_ids = set(undecidable_ids or ())
        self.bad_first, self.bad_always = bad_first, bad_always
        self.s3_raises, self.s5_raises = s3_raises, s5_raises
        self.s6_bad_nos = set(s6_bad_nos)
        self.relevance_bad_batches = relevance_bad_batches
        self.extra_terms = list(extra_terms)
        self.s6_partial_nos, self.s6_partial_always = set(s6_partial_nos), s6_partial_always
        self.revise_drop_nos = set(revise_drop_nos)
        self.sources_related, self.sources_bad = sources_related, sources_bad   # 소스 판정 값, 형식 어긋날 횟수
        self.calls: dict[str, int] = {}

    def _count(self, k):
        self.calls[k] = self.calls.get(k, 0) + 1


    def s1_split(self, req):
        self._count("s1_split")
        return {m["branch"]: m for m in memos()}

    def s1_sources(self, req):
        self._count("s1_sources")
        if self.sources_bad > 0:
            self.sources_bad -= 1
            return {"korea_related": "모름"}
        return {"korea_related": self.sources_related, "reason": "가짜 판정"}

    def s2_queries(self, req):
        self._count("s2_queries")
        terms = [{"term": s, "lang": "ko"} for s in req.memo.get("seeds_ko", [])]
        terms += [{"term": s, "lang": "en"} for s in req.memo.get("seeds_en", [])]
        for t in req.term_tables:
            for e in t.get("entries", [])[:1]:
                terms.append({"term": e["term"], "lang": "en"})
        terms += [{"term": t, "lang": "en"} for t in self.extra_terms]
        return {"terms": terms}

    def s2_relevance(self, req):
        self._count("s2_relevance")
        if self.relevance_bad_batches > 0:
            self.relevance_bad_batches -= 1
            return {"scores": [{"paper_id": "없는-논문", "score": 3}]}
        out = []
        for p in req.papers:
            text = (p["title"] + " " + " ".join(p["abstracts"].values())).lower()
            s = 3 if any(w.lower() in text for w in self.relevant_words) else 1
            r = {"paper_id": p["paper_id"], "score": s}
            if req.branch == BRIDGE and s >= 2:
                r["proximity"] = "같은 대상"
            out.append(r)
        return {"scores": out}

    def s2_extract(self, req):
        self._count("s2_extract")
        ab = next(iter(req.paper["abstracts"].values()))
        q = first_sentence(ab)
        if self.tamper:
            q = q[:-1] + ("X" if not q.endswith("X") else "Y")
        return {"quotes": [q], "paraphrase": f"{req.paper['title']}의 요지",
                "premise_numbers": [1] if req.branch == PREMISE else []}

    def s2_terms(self, req):
        self._count("s2_terms")
        return {"entries": [{"term": f"{req.branch}-term", "aliases": [], "paper_ids": [req.papers[0]["paper_id"]]}]}

    def s3_judge(self, req):
        self._count("s3_judge")
        if self.s3_raises:
            raise RuntimeError("모델 호출 실패")
        a = "초록으로 판단 불가" if req.evidence["evidence_id"] in self.undecidable_ids else YES
        return {"paraphrase_supported": YES, "answers_question": a, "reasons": "가짜 판정"}

    def s5_write(self, req):
        self._count("s5_write")
        if self.s5_raises:
            raise RuntimeError("모델 호출 실패")
        items = {k: [] for k in LLM_ITEMS}
        for ev in req.passed_evidence:
            item = ITEM_OF_BRANCH.get(ev["branch"])
            if item:
                items[item].append({"key": f"k{ev['evidence_id']}", "text": ev["paraphrase"],
                                    "cites": [ev["evidence_id"]]})
        cites = [items[k][0]["key"] for k in EVIDENCE_ITEMS if items[k]][:1]
        cites += [s["no"] for k in EVIDENCE_ITEMS for s in req.rule_sentences.get(k, [])][:1]
        items[ANSWER_ITEM].append({"text": "조건부로 된다.", "cites": cites})
        items[DECIDE_ITEM].append({"text": "문장 단위를 정할 것"})
        if (self.bad_first and req.previous is None) or self.bad_always:
            items[ITEM_OF_BRANCH["method"]].append({"key": "bad", "text": "근거 없는 주장", "cites": ["ev-없음-999"]})
        return {"items": items}

    def s5_revise(self, req):
        """고칠 문장을 그대로 돌려준다(revise_drop_nos의 번호는 빈 글로 빼게 한다)."""
        self._count("s5_revise")
        return {"revised": [{"no": s["no"], "text": "" if s["no"] in self.revise_drop_nos else s["text"] + " (고침)",
                             "cites": s["cites"]} for s in req.sentences]}

    def s6_check(self, req):
        self._count("s6_check")
        s = req.sentence
        if s["no"] in self.s6_bad_nos:
            return {"verdict": "엉뚱한 값"}
        if s["no"] in self.s6_partial_nos and (self.s6_partial_always or not s["text"].endswith("(고침)")):
            return {"verdict": "일부만" if s["item"] != "1" else "안 따라 나옴", "reason": "근거에 없는 내용"}
        return {"verdict": "따라 나옴" if s["item"] == "1" else "받쳐짐", "reason": "가짜 대조"}


class UsageFakeLLM(FakeLLM):
    """출력과 함께 사용량을 돌려주는 가짜 LLM(LLMReply)."""

    def __getattribute__(self, name):
        attr = super().__getattribute__(name)
        if name.startswith(("s1_", "s2_", "s3_", "s5_", "s6_")) and callable(attr):
            def wrapped(req):
                return LLMReply(attr(req), {"model": "fake-model", "input_tokens": 100, "output_tokens": 10})
            return wrapped
        return attr
